// End-to-end tests of the editor (Stage 23): the real EditorPage, driven the way a person drives
// it — pointer, keyboard and drag & drop events on its own elements — with the backend replaced
// by a fake. They cover dragging from the palette, connecting by dragging, copy / paste, undo /
// redo of every kind of edit, the menu, box selection, finding, the shortcuts and switching off.
// Run:  node node_modules/@angular/cli/bin/ng.js test --watch=false
import { provideZonelessChangeDetection } from '@angular/core';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { of } from 'rxjs';

import { HttpRequest, HttpResponse } from '@angular/common/http';

import { ApiService } from '../core/api.service';
import { currentLang } from '../core/i18n';
import { langInterceptor } from '../core/lang.interceptor';
import { copyFragment, snap } from '../core/graph-edit';
import { GraphSpec, LayerInfo, ParamDef } from '../core/graph.models';
import { EditorPage } from './editor.page';

const P = (name: string, type: ParamDef['type'], dflt: unknown, extra: Partial<ParamDef> = {}): ParamDef => ({
  name,
  type,
  default: dflt,
  ...extra,
});
const L = (type: string, category: string, params: ParamDef[] = [], inputs: string[] = []): LayerInfo => ({
  type,
  category,
  label: type,
  doc: `${type} — a test layer`,
  params,
  inputs,
});
const LAYERS: LayerInfo[] = [
  L('Input', 'io', [P('shape', 'intlist', [8]), P('name', 'str', '')]),
  L('Output', 'io'),
  L('Flatten', 'shape'),
  L('Linear', 'dense', [P('out_features', 'int', 16, { min: 1 }), P('bias', 'bool', true)]),
  L('ReLU', 'activation'),
  L('Dropout', 'reg', [P('p', 'float', 0.1, { min: 0, max: 1 })]),
  L('Add', 'merge'),
  L('Repeat', 'block', [P('repeat', 'int', 2, { min: 1 })]),
  L('Similarity', 'vision', [], ['image', 'text']),
];

/** The backend, as far as the editor asks it things during these tests. */
class FakeApi {
  diagnosed: GraphSpec[] = [];
  layerCalls = 0;
  predicted: { spec: GraphSpec; run_id: string; input?: unknown[]; image?: unknown[] }[] = [];
  /** what /predict answers: run id -> probabilities */
  answers: Record<string, number[]> = {};
  predict(req: { spec: GraphSpec; run_id: string; input?: unknown[]; image?: unknown[] }) {
    this.predicted.push(req);
    const probs = this.answers[req.run_id] ?? [0.1, 0.6, 0.25, 0.05];
    const order = probs.map((_, i) => i).sort((a, b) => probs[b] - probs[a] || a - b);
    return of({
      ok: true,
      run_id: req.run_id,
      probs,
      labels: probs.map((_, i) => String(i)),
      top: order.slice(0, 3).map((i) => ({ index: i, label: String(i), prob: probs[i] })),
      prediction: order[0],
      confidence: probs[order[0]],
      input_used: null,
      note: null,
    });
  }
  health() {
    return of({ status: 'ok', version: 'test', layers: LAYERS.length, api: 23, server_projects: false, cuda_available: false });
  }
  layers() {
    this.layerCalls++;
    return of(LAYERS);
  }
  architectures() {
    return of([]);
  }
  datasets() {
    return of([{ id: 'blobs', name: 'Gaussian blobs', description: '', kind: 'synthetic', input_shape: null }]);
  }
  diagnose(spec: GraphSpec) {
    this.diagnosed.push(spec);
    return of({ ok: true, problems: [], warnings: [], build: null, train_issue: null, shapes: {} });
  }
  connectionOptions(_spec: GraphSpec, source: string, target: string) {
    return of({
      source,
      target,
      in_shape: [16],
      current: 'auto',
      current_params: {},
      auto_transform: 'none',
      auto_params: {},
      auto_out_shape: [16],
      problem: null,
      options: [],
    });
  }
}

let fixture: ComponentFixture<EditorPage>;
let ed: EditorPage;
let host: HTMLElement;
let api: FakeApi;

async function settle(): Promise<void> {
  await new Promise((r) => setTimeout(r)); // a Ctrl+V pastes once the browser's paste event had its turn
  fixture.detectChanges();
  await fixture.whenStable();
  fixture.detectChanges();
}

const Ptr: typeof MouseEvent = (globalThis as { PointerEvent?: typeof MouseEvent }).PointerEvent ?? MouseEvent;

function pointer(el: EventTarget, type: string, x = 0, y = 0, extra: MouseEventInit = {}): Event {
  const ev = new Ptr(type, { bubbles: true, cancelable: true, clientX: x, clientY: y, button: 0, ...extra });
  el.dispatchEvent(ev);
  return ev;
}

function key(code: string, k: string, mods: { ctrl?: boolean; shift?: boolean } = {}, target: EventTarget = document): Event {
  const ev = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, code, key: k, ctrlKey: !!mods.ctrl, shiftKey: !!mods.shift });
  target.dispatchEvent(ev);
  return ev;
}

/** The browser's paste event after Ctrl+V, carrying the system clipboard's text (jsdom has none). */
function pasteEvent(text: string): Event {
  const ev = new Event('paste', { bubbles: true, cancelable: true });
  Object.defineProperty(ev, 'clipboardData', { value: { getData: () => text, setData: () => undefined } });
  document.dispatchEvent(ev);
  return ev;
}

/** A drag & drop event carrying a fake DataTransfer (jsdom has none). */
function dragEvent(el: EventTarget, type: string, dt: unknown, x = 0, y = 0): Event {
  const ev = new Event(type, { bubbles: true, cancelable: true });
  Object.defineProperties(ev, { dataTransfer: { value: dt }, clientX: { value: x }, clientY: { value: y } });
  el.dispatchEvent(ev);
  return ev;
}

function fakeDataTransfer() {
  const data = new Map<string, string>();
  return {
    setData: (k: string, v: string) => void data.set(k, v),
    getData: (k: string) => data.get(k) ?? '',
    get types() {
      return [...data.keys()];
    },
    effectAllowed: 'none',
    dropEffect: 'none',
    files: [] as File[],
  };
}

const nodeEl = (id: string): HTMLElement | undefined =>
  [...host.querySelectorAll<HTMLElement>('.node')].find((n) => n.querySelector('.n-id')?.textContent?.trim() === id);
const paletteItem = (type: string): HTMLElement =>
  [...host.querySelectorAll<HTMLElement>('.layer-item')].find((b) => b.querySelector('.li-name')?.textContent?.trim() === type)!;
const button = (text: string, scope: ParentNode = host): HTMLButtonElement =>
  [...scope.querySelectorAll<HTMLButtonElement>('button')].find((b) => b.textContent?.replace(/\s+/g, ' ').trim().startsWith(text))!;
const graph = () => JSON.stringify({ n: ed.nodes(), e: ed.edges() });
/** the screen point of a canvas point */
const screen = (x: number, y: number) => ({ x: x * ed.zoom() + ed.pan().x, y: y * ed.zoom() + ed.pan().y });

/** Click a node like a person: press and release on it (Shift adds to the choice). */
function clickNode(id: string, shift = false): void {
  const el = nodeEl(id)!;
  pointer(el, 'pointerdown', 10, 10, { shiftKey: shift });
  pointer(document, 'pointerup', 10, 10);
}

beforeEach(async () => {
  localStorage.clear();
  localStorage.setItem('mlc.motion', 'off'); // animations off: arranging and fitting happen at once
  await TestBed.configureTestingModule({
    imports: [EditorPage],
    providers: [provideZonelessChangeDetection(), { provide: ApiService, useClass: FakeApi }],
  }).compileComponents();
  fixture = TestBed.createComponent(EditorPage);
  ed = fixture.componentInstance;
  host = fixture.nativeElement as HTMLElement;
  api = TestBed.inject(ApiService) as unknown as FakeApi;
  await settle();
});

afterEach(() => fixture.destroy());

describe('the editor starts with the example', () => {
  it('shows its six layers, wired in a line', () => {
    expect(ed.nodes().map((n) => n.id)).toEqual(['input_1', 'flatten_2', 'linear_3', 'relu_4', 'linear_5', 'output_6']);
    expect(host.querySelectorAll('.node').length).toBe(6);
    expect(ed.canUndo()).toBe(false);
  });
});

describe('drag & drop from the palette', () => {
  it('drops the layer where the pointer is, on the grid, and selects it', async () => {
    const dt = fakeDataTransfer();
    dragEvent(paletteItem('Dropout'), 'dragstart', dt);
    const wrap = host.querySelector('.canvas-wrap')!;
    expect(dragEvent(wrap, 'dragover', dt, 400, 300).defaultPrevented).toBe(true); // the canvas accepts it
    dragEvent(wrap, 'drop', dt, 400, 300);
    await settle();
    const added = ed.nodes().find((n) => n.type === 'Dropout')!;
    expect(added).toBeTruthy();
    const p = ed.pan();
    const z = ed.zoom();
    expect(added.x).toBe(snap((400 - p.x) / z - 87));
    expect(added.y).toBe(snap((300 - p.y) / z - 32));
    expect([...ed.selection()]).toEqual([added.id]);
    expect(nodeEl(added.id)).toBeTruthy();
  });

  it('a click in the palette still adds the layer, where you are looking', async () => {
    paletteItem('ReLU').click();
    await settle();
    expect(ed.nodes().filter((n) => n.type === 'ReLU').length).toBe(2);
  });
});

describe('connecting by dragging from port to port', () => {
  it('draws the wire, highlights where it can go, says what happens to the data, connects', async () => {
    const id = ed.addNodeAt(LAYERS[5], 600, 100); // a free Dropout to connect to
    await settle();
    pointer(nodeEl('relu_4')!.querySelector('.port.out')!, 'pointerdown', 100, 100);
    pointer(document, 'pointermove', 300, 200);
    await settle();
    expect(host.querySelector('.edges .wire')).toBeTruthy();
    expect(nodeEl(id)!.classList.contains('can')).toBe(true);
    expect(nodeEl('input_1')!.classList.contains('cannot')).toBe(true); // an Input takes no connection
    pointer(nodeEl(id)!, 'pointerenter', 600, 120);
    await settle();
    expect(host.querySelector('.wire-tip')?.textContent).toContain('Fits as it is');
    pointer(nodeEl(id)!.querySelector('.port.in')!, 'pointerup', 600, 100);
    await settle();
    expect(ed.edges()).toContainEqual({ source: 'relu_4', target: id });
    expect(host.querySelector('.edges .wire')).toBeNull();
  });

  it('refuses where the wire cannot go, and says why', async () => {
    const before = ed.edges().length;
    pointer(nodeEl('input_1')!.querySelector('.port.out')!, 'pointerdown', 10, 10);
    pointer(document, 'pointermove', 50, 300);
    pointer(nodeEl('relu_4')!, 'pointerenter', 60, 300);
    await settle();
    expect(host.querySelector('.wire-tip')?.textContent).toContain('takes one input');
    pointer(nodeEl('relu_4')!, 'pointerup', 60, 300);
    await settle();
    expect(ed.edges().length).toBe(before);
    expect(host.querySelector('.notice')?.textContent).toContain('takes one input');
  });

  it('lets a several-input layer take as many wires as it has inputs', async () => {
    const sim = ed.addNodeAt(LAYERS[8], 500, 500);
    await settle();
    expect(ed.connectNodes('flatten_2', sim)).toBe(true);
    expect(ed.connectNodes('linear_3', sim)).toBe(true); // its second input: "text"
    expect(ed.connectNodes('relu_4', sim)).toBe(false); // it has two
  });

  it('a click on a port, then on an input port, connects too', async () => {
    const id = ed.addNodeAt(LAYERS[4], 600, 300);
    await settle();
    const out = nodeEl('linear_5')!.querySelector('.port.out')!;
    pointer(out, 'pointerdown', 5, 5);
    pointer(document, 'pointerup', 5, 5); // no movement: a click
    await settle();
    (nodeEl(id)!.querySelector('.port.in') as HTMLElement).click();
    await settle();
    expect(ed.edges()).toContainEqual({ source: 'linear_5', target: id });
  });
});

describe('copy and paste', () => {
  it('copies the chosen layers with the connections between them; pastes them a little further', async () => {
    clickNode('linear_3');
    clickNode('relu_4', true);
    expect([...ed.selection()]).toEqual(['linear_3', 'relu_4']);
    key('KeyC', 'c', { ctrl: true });
    key('KeyV', 'v', { ctrl: true });
    await settle();
    expect(ed.nodes().length).toBe(8);
    const pasted = [...ed.selection()];
    expect(pasted).toEqual(['linear_1', 'relu_1']);
    expect(ed.edges()).toContainEqual({ source: 'linear_1', target: 'relu_1' });
    const orig = ed.nodes().find((n) => n.id === 'linear_3')!;
    const copy = ed.nodes().find((n) => n.id === 'linear_1')!;
    expect([copy.x - orig.x, copy.y - orig.y]).toEqual([44, 44]);
    key('KeyV', 'v', { ctrl: true }); // again: further still
    await settle();
    expect(ed.nodes().find((n) => n.id === 'linear_2')!.x - orig.x).toBe(88);
  });

  it('pastes the latest copy, once: nodes copied in another tab win over an older copy here', async () => {
    clickNode('relu_4');
    key('KeyC', 'c', { ctrl: true }); // an older copy, here
    const elsewhere = JSON.stringify(copyFragment(ed.nodes(), ed.edges(), ['linear_5'])); // copied in another tab
    key('KeyV', 'v', { ctrl: true });
    expect(pasteEvent(elsewhere).defaultPrevented).toBe(true); // the browser's paste event follows the key
    await settle();
    expect(ed.nodes().length).toBe(7); // pasted once, not twice
    expect(ed.nodes()[6]).toMatchObject({ type: 'Linear', params: { out_features: 10 } });
    key('KeyV', 'v', { ctrl: true });
    pasteEvent('some text from another app'); // no nodes on the clipboard: the copy taken over pastes again
    await settle();
    expect(ed.nodes().map((n) => n.type).slice(6)).toEqual(['Linear', 'Linear']);
  });

  it('works in another keyboard layout (the physical keys count)', async () => {
    clickNode('relu_4');
    key('KeyC', 'с', { ctrl: true }); // the Russian "с" sits on the C key
    key('KeyV', 'м', { ctrl: true });
    await settle();
    expect(ed.nodes().length).toBe(7);
  });
});

describe('undo and redo: every edit can be taken back', () => {
  // [what, the edit, a set-up before it (recorded as a step of its own first)]
  let added = '';
  const cases: [string, () => Promise<void> | void, (() => void)?][] = [
    ['adding from the palette', () => paletteItem('ReLU').click()],
    [
      'dragging a node',
      () => {
        pointer(nodeEl('linear_3')!, 'pointerdown', 100, 100);
        pointer(document, 'pointermove', 170, 160);
        pointer(document, 'pointerup', 170, 160);
      },
    ],
    [
      'deleting a node',
      () => {
        clickNode('relu_4');
        key('Delete', 'Delete');
      },
    ],
    [
      'deleting a connection',
      () => {
        pointer(host.querySelectorAll('.edge-hit')[3], 'pointerdown');
        key('Delete', 'Delete');
      },
    ],
    [
      'pasting',
      () => {
        clickNode('linear_3');
        key('KeyC', 'c', { ctrl: true });
        key('KeyV', 'v', { ctrl: true });
      },
    ],
    [
      'duplicating',
      () => {
        clickNode('linear_3');
        key('KeyD', 'd', { ctrl: true });
      },
    ],
    [
      'cutting',
      () => {
        clickNode('relu_4');
        key('KeyX', 'x', { ctrl: true });
      },
    ],
    [
      'moving with the arrow keys',
      () => {
        clickNode('linear_3');
        key('ArrowRight', 'ArrowRight');
      },
    ],
    [
      'wrapping in a Repeat block',
      () => {
        clickNode('linear_3');
        clickNode('relu_4', true);
        key('KeyG', 'g', { ctrl: true });
      },
    ],
    [
      'switching a layer off',
      () => {
        clickNode('relu_4');
        key('KeyB', 'b', { ctrl: true });
      },
    ],
    [
      'lining layers up',
      async () => {
        clickNode('linear_3');
        clickNode('output_6', true);
        await settle();
        (host.querySelector('button[title="Evenly spaced, side by side"]') as HTMLElement).click();
      },
    ],
    [
      'arranging the graph',
      () => void key('KeyL', 'l'),
      () => ed.nodes.update((ns) => ns.map((n, i) => ({ ...n, x: n.x + (i % 2) * 300, y: n.y + i * 15 }))),
    ],
    ['clearing the canvas', () => button('Clear').click()],
    [
      'editing a setting',
      async () => {
        clickNode('linear_3');
        await settle();
        const field = host.querySelector<HTMLInputElement>('input[aria-label="out_features"]')!;
        field.value = '32';
        field.dispatchEvent(new Event('input', { bubbles: true }));
      },
    ],
    [
      'connecting by a drag',
      () => {
        fixture.detectChanges();
        pointer(nodeEl('relu_4')!.querySelector('.port.out')!, 'pointerdown', 1, 1);
        pointer(document, 'pointermove', 50, 50);
        pointer(nodeEl(added)!, 'pointerup', 50, 50);
      },
      () => {
        added = ed.addNodeAt(LAYERS[3], 700, 700); // a step of its own: undo takes back the wire only
      },
    ],
  ];

  for (const [name, act, setUp] of cases) {
    it(name, async () => {
      if (setUp) {
        setUp();
        await settle();
        await new Promise((r) => setTimeout(r, 450)); // the set-up settles into a step of its own
      }
      const before = graph();
      await act();
      await settle();
      const after = graph();
      expect(after).not.toBe(before);
      key('KeyZ', 'z', { ctrl: true });
      await settle();
      expect(graph()).toBe(before);
      key('KeyZ', 'z', { ctrl: true, shift: true });
      await settle();
      expect(graph()).toBe(after);
      key('KeyY', 'y', { ctrl: true }); // nothing more to redo
      await settle();
      expect(graph()).toBe(after);
    });
  }

  it('undoes step by step, and the buttons in the top bar do it too', async () => {
    const start = graph();
    clickNode('relu_4');
    key('Delete', 'Delete');
    await settle();
    const one = graph();
    clickNode('linear_3');
    key('Delete', 'Delete');
    await settle();
    expect(ed.canUndo()).toBe(true);
    (host.querySelector('button[aria-label="Undo"]') as HTMLButtonElement).click();
    await settle();
    expect(graph()).toBe(one);
    (host.querySelector('button[aria-label="Undo"]') as HTMLButtonElement).click();
    await settle();
    expect(graph()).toBe(start);
    expect((host.querySelector('button[aria-label="Undo"]') as HTMLButtonElement).disabled).toBe(true);
  });

  it('keeps quick actions apart: two duplicates in a row, with no click between, are two steps', async () => {
    clickNode('relu_4');
    await settle();
    const start = graph();
    key('KeyD', 'd', { ctrl: true });
    const once = graph();
    key('KeyD', 'd', { ctrl: true });
    await settle();
    expect(ed.nodes().length).toBe(8);
    key('KeyZ', 'z', { ctrl: true });
    await settle();
    expect(graph()).toBe(once);
    key('KeyZ', 'z', { ctrl: true });
    await settle();
    expect(graph()).toBe(start);
  });

  it('leaves typing alone: Ctrl+Z in a field is the field\'s own undo', async () => {
    clickNode('relu_4');
    key('Delete', 'Delete');
    await settle();
    const after = graph();
    const field = host.querySelector<HTMLInputElement>('.search .input')!;
    key('KeyZ', 'z', { ctrl: true }, field);
    await settle();
    expect(graph()).toBe(after);
  });
});

describe('the right-click menu', () => {
  it('inserts a layer on a connection', async () => {
    const hit = host.querySelectorAll('.edge-hit')[3]; // relu_4 -> linear_5
    hit.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true, clientX: 200, clientY: 200 }));
    await settle();
    button('Insert a layer here', host.querySelector('.ctx')!).click();
    await settle();
    const input = host.querySelector<HTMLInputElement>('.ctx-picker input')!;
    input.value = 'drop';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    await settle();
    (host.querySelector('.ctx-picker .ctx-item') as HTMLElement).click();
    await settle();
    expect(ed.edges()).toContainEqual({ source: 'relu_4', target: 'dropout_1' });
    expect(ed.edges()).toContainEqual({ source: 'dropout_1', target: 'linear_5' });
    expect(host.querySelector('.ctx')).toBeNull();
  });

  it('switches a layer off from its menu; the built graph goes around it', async () => {
    nodeEl('relu_4')!.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true }));
    await settle();
    button('Switch off', host.querySelector('.ctx')!).click();
    await settle();
    expect(ed.nodes().find((n) => n.id === 'relu_4')!.disabled).toBe(true);
    expect(nodeEl('relu_4')!.classList.contains('off')).toBe(true);
    await new Promise((r) => setTimeout(r, 520)); // the live check runs after a pause
    const spec = api.diagnosed[api.diagnosed.length - 1];
    expect(spec.nodes.map((n) => n.id)).not.toContain('relu_4');
    expect(spec.edges).toContainEqual(['linear_3', 'linear_5']);
  });
});

describe('selecting several', () => {
  it('selects with a box (Shift+drag on the canvas) and deletes them together', async () => {
    const wrap = host.querySelector('.canvas-wrap')!;
    const a = screen(50, 230);
    const b = screen(280, 440);
    pointer(wrap, 'pointerdown', a.x, a.y, { shiftKey: true });
    pointer(document, 'pointermove', b.x, b.y);
    await settle();
    expect(host.querySelector('.sel-box')).toBeTruthy();
    pointer(document, 'pointerup', b.x, b.y);
    await settle();
    expect([...ed.selection()].sort()).toEqual(['linear_3', 'relu_4']);
    expect(host.querySelector('.multi .ih-title')?.textContent).toContain('2 layers');
    key('Delete', 'Delete');
    await settle();
    expect(ed.nodes().map((n) => n.id)).toEqual(['input_1', 'flatten_2', 'linear_5', 'output_6']);
    expect(ed.edges().some((e) => e.target === 'linear_3' || e.source === 'relu_4')).toBe(false);
  });

  it('drags the chosen layers together', async () => {
    clickNode('linear_3');
    clickNode('relu_4', true);
    const before = ed.nodes().filter((n) => ed.isSel(n.id)).map((n) => [n.x, n.y]);
    pointer(nodeEl('relu_4')!, 'pointerdown', 100, 100);
    pointer(document, 'pointermove', 210, 100);
    pointer(document, 'pointerup', 210, 100);
    await settle();
    const after = ed.nodes().filter((n) => ed.isSel(n.id)).map((n) => [n.x, n.y]);
    expect(after[0][0] - before[0][0]).toBe(after[1][0] - before[1][0]); // the same move for both
    expect(after[0][0]).not.toBe(before[0][0]);
  });
});

describe('the keyboard and finding', () => {
  it('opens the shortcuts with ?, closes them with Esc', async () => {
    key('Slash', '?', { shift: true });
    await settle();
    expect(host.querySelector('.cheat')?.textContent).toContain('Undo');
    key('Escape', 'Escape');
    await settle();
    expect(host.querySelector('.cheat')).toBeNull();
  });

  it('finds a layer by name (Ctrl+F) and selects it', async () => {
    key('KeyF', 'f', { ctrl: true });
    await settle();
    const input = host.querySelector<HTMLInputElement>('.canvas-search input')!;
    input.value = 'relu';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    await settle();
    expect([...ed.selection()]).toEqual(['relu_4']);
    expect(host.querySelector('.cs-count')?.textContent?.trim()).toBe('1 / 1');
    expect(nodeEl('relu_4')!.classList.contains('match')).toBe(true);
    key('Escape', 'Escape', {}, input);
    await settle();
    expect(host.querySelector('.canvas-search')).toBeNull();
  });

  it('selects everything with Ctrl+A and fits it to the screen with F', async () => {
    key('KeyA', 'a', { ctrl: true });
    await settle();
    expect(ed.selection().size).toBe(6);
    ed.zoom.set(2.4);
    key('KeyF', 'f');
    await settle();
    expect(ed.zoom()).toBeLessThan(1.3);
  });
});

describe('the language (Stage 24)', () => {
  const btn = (lang: string) => host.querySelector(`.lang-seg button[lang="${lang}"]`) as HTMLButtonElement;
  const text = (sel: string) => (host.querySelector(sel)?.textContent ?? '').replace(/\s+/g, ' ').trim();

  it('switches the whole page to Russian at once, remembers it, and asks the backend for its words again', async () => {
    expect(text('.tb-run .btn')).toBe('Build');
    const calls = api.layerCalls;
    btn('ru').click();
    await settle();
    expect(currentLang()).toBe('ru');
    expect(document.documentElement.lang).toBe('ru');
    expect(localStorage.getItem('mlc.lang')).toBe('ru');
    expect(text('.tb-run .btn')).toBe('Собрать');
    expect(text('.tb-file .btn .lbl')).toBe('Новый');
    expect(text('.palette .panel-h')).toBe('Слои');
    expect((host.querySelector('button[aria-label="Отменить"]') as HTMLButtonElement | null)?.disabled).toBe(true);
    expect(api.layerCalls).toBe(calls + 1); // the layer descriptions come back in Russian
    expect(text('.pg-h')).toMatch(/^[А-ЯЁ][а-яё /]+\d+$/); // the layer families are named in Russian
    const val = [...host.querySelectorAll('[aria-label="Проверка на новых данных"] button')] as HTMLButtonElement[];
    expect(val.map((b) => b.textContent!.trim()).slice(0, 2)).toEqual(['Выкл', '10 %']);
    expect([val[0].title, val[2].title]).toEqual(['Выключено — мерить на строках обучения', '20 % строк (по умолчанию)']);
    // the visible words of the page are Russian now: no English sentence is left in the side panels
    const panels = [...host.querySelectorAll('.inspector .f-label, .inspector .grp-h, .inspector .sec-h')].map((e) => e.textContent!.trim());
    expect(panels.length).toBeGreaterThan(5);
    for (const t of panels) expect(t, t).not.toMatch(/\b(the|and|of|to|Epochs|Learning|Schedule|Dataset)\b/);
    btn('en').click();
    await settle();
    expect(text('.tb-run .btn')).toBe('Build');
    expect(localStorage.getItem('mlc.lang')).toBe('en');
  });

  it('opens in the language chosen before', async () => {
    fixture.destroy();
    localStorage.setItem('mlc.lang', 'ru');
    fixture = TestBed.createComponent(EditorPage);
    ed = fixture.componentInstance;
    host = fixture.nativeElement as HTMLElement;
    await settle();
    expect(ed.lang()).toBe('ru');
    expect(text('.tb-run .btn')).toBe('Собрать');
    // the code's own messages follow: refusing a wire says why, in Russian
    expect(ed.connectNodes('relu_4', 'input_1')).toBe(false);
    await settle();
    expect(text('.notice-text')).toContain('В Input связь не входит');
  });

  it('tells the backend the language on every request', () => {
    let seen: string | null = null;
    const next = (req: HttpRequest<unknown>) => {
      seen = req.headers.get('Accept-Language');
      return of(new HttpResponse({ status: 200 }));
    };
    btn('ru').click();
    langInterceptor(new HttpRequest('GET', '/layers'), next).subscribe();
    expect(seen).toBe('ru');
    btn('en').click();
    langInterceptor(new HttpRequest('GET', '/layers'), next).subscribe();
    expect(seen).toBe('en');
  });
});

describe('try the model (Stage 25)', () => {
  type Remember = { rememberRun(r: unknown, spec: GraphSpec): void };
  const text = (sel: string) => (host.querySelector(sel)?.textContent ?? '').replace(/\s+/g, ' ').trim();
  /** a run trained as `spec`, as the stream's "done" would hand it over */
  function trained(runId: string, spec: GraphSpec, task = 'classification', acc = 0.9): void {
    const result = { run_id: runId, task, final_accuracy: acc, final_val_accuracy: acc, final_loss: 0.3, steps: 10 };
    (ed as unknown as Remember).rememberRun(result, spec);
    ed.trainResult.set(result as never);
  }
  function withInput(shape: number[], dataset = 'blobs'): GraphSpec {
    const spec = structuredClone((ed as unknown as { toSpec(): GraphSpec }).toSpec());
    spec.nodes.find((n) => n.type === 'Input')!.params = { shape };
    spec.train = { ...spec.train, dataset };
    return spec;
  }
  async function guessRow(row: string): Promise<void> {
    const input = host.querySelector('#try-row') as HTMLInputElement;
    input.value = row;
    input.dispatchEvent(new Event('input'));
    await settle();
    (host.querySelector('.try-row .btn') as HTMLButtonElement).click();
    await settle();
  }

  it('takes a row for a vector network and shows every class, the guess and the top 3', async () => {
    trained('r1', withInput([3]));
    await settle();
    expect(text('.try-box .grp-h')).toBe('Try it');
    expect(text('label[for="try-row"]')).toBe('A row of 3 numbers');
    expect(host.querySelector('.try-canvas')).toBeNull();
    await guessRow('1, 2.5 -3');
    expect(api.predicted).toHaveLength(1);
    expect(api.predicted[0].run_id).toBe('r1');
    expect(api.predicted[0].input).toEqual([1, 2.5, -3]);
    expect(api.predicted[0].spec.nodes.find((n) => n.type === 'Input')!.params).toEqual({ shape: [3] }); // the graph it was trained as
    expect(text('.try-guess')).toBe('Guess: 1 · 60.0 %');
    const bars = [...host.querySelectorAll('.try-bar')];
    expect(bars.map((b) => b.querySelector('.tb-name')!.textContent)).toEqual(['0', '1', '2', '3']);
    expect(bars.filter((b) => b.classList.contains('top')).map((b) => b.querySelector('.tb-name')!.textContent)).toEqual(['0', '1', '2']);
    expect(host.querySelector('.try-bar.best .tb-pct')!.textContent).toBe('60.0 %');
  });

  it('says so when the row holds a word, and asks the backend nothing', async () => {
    trained('r1', withInput([3]));
    await settle();
    await guessRow('1, two, 3');
    expect(api.predicted).toHaveLength(0);
    expect(text('.try-box .callout.err')).toBe('Only numbers, separated by commas or spaces.');
  });

  it('compares two runs on the same input, each with the graph it was trained as', async () => {
    trained('r1', withInput([4]), 'classification', 0.9);
    trained('r2', withInput([4]), 'classification', 0.95);
    api.answers['r1'] = [0.7, 0.1, 0.1, 0.1];
    await settle();
    const select = host.querySelector('#try-compare') as HTMLSelectElement;
    expect([...select.options].map((o) => o.textContent!.trim())).toEqual(['—', 'Run 1 · 90.0 %']);
    select.value = 'r1';
    select.dispatchEvent(new Event('change'));
    await settle();
    await guessRow('0, 0, 0, 1');
    expect(api.predicted.map((p) => p.run_id)).toEqual(['r2', 'r1']);
    expect(host.querySelectorAll('.try-results.two .try-col')).toHaveLength(2);
    expect([...host.querySelectorAll('.try-col-h')].map((e) => e.textContent!.trim())).toEqual(['This run', 'Run 1 · 90.0 %']);
    expect([...host.querySelectorAll('.try-guess')].map((e) => e.textContent!.trim())).toEqual(['Guess: 1 · 60.0 %', 'Guess: 0 · 70.0 %']);
  });

  it('draws for a picture network, and is not offered to a network that draws or writes', async () => {
    trained('r1', withInput([1, 28, 28], 'mnist'));
    await settle();
    expect(host.querySelector('canvas.try-canvas')).not.toBeNull();
    expect(text('.try-box .f-help')).toContain('Draw a digit');
    trained('r2', withInput([1, 28, 28], 'mnist'), 'reconstruction');
    await settle();
    expect(host.querySelector('.try-box')).toBeNull();
    trained('r3', withInput([16], 'text'));
    await settle();
    expect(host.querySelector('.try-box')).toBeNull();
  });

  it('speaks Russian too', async () => {
    trained('r1', withInput([3]));
    (host.querySelector('.lang-seg button[lang="ru"]') as HTMLButtonElement).click();
    await settle();
    expect(text('.try-box .grp-h')).toBe('Попробовать');
    expect(text('label[for="try-row"]')).toBe('Строка из 3 чисел');
    await guessRow('1 2 3');
    expect(text('.try-guess')).toBe('Ответ: 1 · 60.0 %');
    (host.querySelector('.lang-seg button[lang="en"]') as HTMLButtonElement).click();
    await settle();
  });
});
