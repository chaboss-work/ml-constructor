// Unit tests for editing the graph like a tool (Stage 23).
// Run alone:  node node_modules/vitest/vitest.mjs run src/app/core/graph-edit.spec.ts --globals --environment node
import {
  FRAGMENT_FORMAT,
  GRID,
  activeGraph,
  alignNodes,
  autoLayout,
  blockInputs,
  boundsOf,
  connectRefusal,
  copyFragment,
  deleteNodes,
  disableRefusal,
  fitView,
  fromMiniMap,
  insertAfter,
  miniMap,
  moveNodes,
  nodesInRect,
  parseFragment,
  pasteFragment,
  rectOf,
  snap,
  wrapInRepeat,
} from './graph-edit';
import { EditorEdge, EditorNode } from './graph.models';

const W = 174;
const H = 64;
const N = (id: string, type: string, x = 0, y = 0, params: Record<string, unknown> = {}): EditorNode => ({
  id,
  type,
  x,
  y,
  params,
});
const E = (source: string, target: string, extra: Partial<EditorEdge> = {}): EditorEdge => ({ source, target, ...extra });

// in -> fc1 -> act -> fc2 -> out
const chain = () => ({
  nodes: [
    N('in', 'Input', 0, 0, { shape: [8] }),
    N('fc1', 'Linear', 0, 112, { out_features: 16 }),
    N('act', 'ReLU', 0, 224),
    N('fc2', 'Linear', 0, 336, { out_features: 4 }),
    N('out', 'Output', 0, 448),
  ],
  edges: [E('in', 'fc1'), E('fc1', 'act'), E('act', 'fc2'), E('fc2', 'out')],
});
const CATS: Record<string, string> = { Input: 'io', Output: 'io', Linear: 'dense', ReLU: 'activation', Add: 'merge', Repeat: 'block' };
const cat = (t: string) => CATS[t];

describe('copy and paste', () => {
  it('copies the chosen nodes and only the connections between them', () => {
    const g = chain();
    const f = copyFragment(g.nodes, g.edges, ['fc1', 'act'])!;
    expect(f.format).toBe(FRAGMENT_FORMAT);
    expect(f.nodes.map((n) => n.id)).toEqual(['fc1', 'act']);
    expect(f.edges).toEqual([E('fc1', 'act')]);
    expect(copyFragment(g.nodes, g.edges, [])).toBeNull();
  });

  it('pastes with fresh ids where taken, the connections renamed alike, moved by the offset', () => {
    const g = chain();
    const f = copyFragment(g.nodes, g.edges, ['fc1', 'act'])!;
    const p = pasteFragment(f, g.nodes.map((n) => n.id), 44, 22);
    expect(p.ids).toEqual(['linear_1', 'relu_1']);
    expect(p.edges).toEqual([E('linear_1', 'relu_1')]);
    expect(p.nodes[0]).toMatchObject({ x: 44, y: 134, params: { out_features: 16 } });
    // pasting again picks the next free names
    const q = pasteFragment(f, [...g.nodes.map((n) => n.id), ...p.ids], 0, 0);
    expect(q.ids).toEqual(['linear_2', 'relu_2']);
    // into another project, free ids stay as they were
    expect(pasteFragment(f, [], 0, 0).ids).toEqual(['fc1', 'act']);
  });

  it('a pasted node is a copy: editing it leaves the original alone', () => {
    const g = chain();
    const f = copyFragment(g.nodes, g.edges, ['fc1'])!;
    const p = pasteFragment(f, ['fc1'], 0, 0);
    (p.nodes[0].params as Record<string, unknown>)['out_features'] = 99;
    expect(g.nodes[1].params['out_features']).toBe(16);
  });

  it('reads a fragment back from clipboard text, and refuses anything else', () => {
    const g = chain();
    const text = JSON.stringify(copyFragment(g.nodes, g.edges, ['fc1', 'act']));
    expect(parseFragment(text)?.nodes.length).toBe(2);
    expect(parseFragment('hello')).toBeNull();
    expect(parseFragment('{"format":"other"}')).toBeNull();
    expect(parseFragment(JSON.stringify({ ...JSON.parse(text), format: 'other' }))).toBeNull(); // all else right
    expect(parseFragment(JSON.stringify({ ...JSON.parse(text), version: 2 }))).toBeNull();
    expect(parseFragment(JSON.stringify({ format: FRAGMENT_FORMAT, version: 1, nodes: [{ id: 1 }], edges: [] }))).toBeNull();
    const many = { format: FRAGMENT_FORMAT, version: 1, nodes: Array.from({ length: 501 }, (_, i) => N(`n${i}`, 'ReLU')), edges: [] };
    expect(parseFragment(JSON.stringify(many))).toBeNull();
  });

  it('deletes nodes with every connection touching them', () => {
    const g = chain();
    const d = deleteNodes(g.nodes, g.edges, ['act']);
    expect(d.nodes.map((n) => n.id)).toEqual(['in', 'fc1', 'fc2', 'out']);
    expect(d.edges).toEqual([E('in', 'fc1'), E('fc2', 'out')]);
    expect(g.nodes.length).toBe(5); // the input is left as it was
  });
});

describe('moving, selecting, fitting', () => {
  it('snaps to the grid and moves only the chosen nodes', () => {
    expect(snap(10)).toBe(0);
    expect(snap(12)).toBe(GRID);
    expect(snap(-30)).toBe(-22);
    const g = chain();
    const m = moveNodes(g.nodes, ['fc1', 'act'], 22, -11);
    expect(m[1]).toMatchObject({ x: 22, y: 101 });
    expect(m[0]).toBe(g.nodes[0]); // untouched nodes stay the same objects
  });

  it('selects what a box touches, from either corner', () => {
    const g = chain();
    expect(rectOf(10, 300, -5, 100)).toEqual({ x: -5, y: 100, w: 15, h: 200 });
    expect(nodesInRect(g.nodes, rectOf(-5, 100, 10, 300), W, H)).toEqual(['fc1', 'act']);
    expect(nodesInRect(g.nodes, rectOf(500, 500, 600, 600), W, H)).toEqual([]);
  });

  it('fits the graph to the screen, centred, within the zoom limits', () => {
    const g = chain();
    const b = boundsOf(g.nodes, W, H)!;
    expect(b).toEqual({ x: 0, y: 0, w: W, h: 448 + H });
    const v = fitView(b, { w: 1000, h: 500 });
    expect(v.zoom).toBeCloseTo((500 - 112) / 512, 2); // the height decides, less the margins
    // the graph's centre lands on the screen's centre
    expect((b.x + b.w / 2) * v.zoom + v.pan.x).toBeCloseTo(500, 0);
    expect((b.y + b.h / 2) * v.zoom + v.pan.y).toBeCloseTo(250, 0);
    expect(fitView({ x: 0, y: 0, w: 10, h: 10 }, { w: 1000, h: 800 }).zoom).toBe(1.2); // a tiny graph is not blown up
    expect(boundsOf([], W, H)).toBeNull();
  });

  it('aligns and spaces the chosen nodes', () => {
    const nodes = [N('a', 'ReLU', 10, 0), N('b', 'ReLU', 50, 30), N('c', 'ReLU', 30, 400)];
    const left = alignNodes(nodes, ['a', 'b', 'c'], 'left', W, H);
    expect(left.map((n) => n.x)).toEqual([10, 10, 10]);
    const top = alignNodes(nodes, ['a', 'b'], 'top', W, H);
    expect(top.map((n) => n.y)).toEqual([0, 0, 400]);
    const col = alignNodes(nodes, ['a', 'b', 'c'], 'column', W, H);
    expect(col.map((n) => n.y)).toEqual([0, 200, 400]); // evenly between the first and the last
    expect(col.map((n) => n.x)).toEqual([10, 10, 10]);
    const tight = alignNodes([N('a', 'ReLU', 0, 0), N('b', 'ReLU', 0, 10)], ['a', 'b'], 'column', W, H);
    expect(tight[1].y - tight[0].y).toBe(H + 2 * GRID); // never on top of each other
    expect(alignNodes(nodes, ['a'], 'left', W, H)).toEqual(nodes); // one node: nothing to align
  });

  it('arranges the graph in rows by depth, centred, where it was', () => {
    const nodes = [N('in', 'Input', 500, 300), N('a', 'Linear', 900, 900), N('b', 'Linear', 100, 50), N('out', 'Add', 0, 0)];
    const edges = [E('in', 'a'), E('in', 'b'), E('a', 'out'), E('b', 'out')];
    const laid = autoLayout(nodes, edges, W, H);
    const at = new Map(laid.map((n) => [n.id, n]));
    expect(at.get('a')!.y).toBe(at.get('b')!.y); // one row
    expect(at.get('in')!.y).toBeLessThan(at.get('a')!.y);
    expect(at.get('out')!.y).toBeGreaterThan(at.get('a')!.y);
    expect(at.get('in')!.x).toBe((at.get('a')!.x + at.get('b')!.x) / 2); // the single node centred over the pair
    const b = boundsOf(laid, W, H)!;
    expect([b.x, b.y]).toEqual([0, 0]); // the old graph's top-left corner
  });
});

describe('connecting', () => {
  const one = () => 1;

  it('refuses with a reason: itself, twice, into an Input, a full input, a loop', () => {
    const g = chain();
    expect(connectRefusal(g.nodes, g.edges, 'fc1', 'fc1', one)).toMatch(/itself/);
    expect(connectRefusal(g.nodes, g.edges, 'in', 'fc1', one)).toMatch(/already/);
    expect(connectRefusal(g.nodes, g.edges, 'fc1', 'in', one)).toMatch(/Input/);
    expect(connectRefusal(g.nodes, g.edges, 'in', 'act', one)).toMatch(/one input/);
    const freeAct = g.edges.filter((e) => e.target !== 'act');
    expect(connectRefusal(g.nodes, freeAct, 'fc2', 'act', one)).toMatch(/loop/);
    expect(connectRefusal(g.nodes, freeAct, 'in', 'act', one)).toBeNull();
    expect(connectRefusal(g.nodes, g.edges, 'in', 'ghost', one)).toMatch(/gone/);
  });

  it('lets a merge take any number of inputs and a several-input layer its port count', () => {
    const nodes = [N('a', 'Input'), N('b', 'Input'), N('c', 'Input'), N('m', 'Add'), N('sim', 'Similarity')];
    const max = (n: EditorNode) => (n.type === 'Add' ? Infinity : n.type === 'Similarity' ? 2 : 1);
    expect(connectRefusal(nodes, [E('a', 'm'), E('b', 'm')], 'c', 'm', max)).toBeNull();
    expect(connectRefusal(nodes, [E('a', 'sim')], 'b', 'sim', max)).toBeNull();
    expect(connectRefusal(nodes, [E('a', 'sim'), E('b', 'sim')], 'c', 'sim', max)).toMatch(/takes 2 inputs/);
  });

  it('counts a block\'s inputs from its inner layers', () => {
    const ports = (t: string) => (t === 'DiTBlock' ? ['tokens', 'condition'] : t === 'CrossAttentionBlock' ? ['tokens', 'context'] : []);
    expect(blockInputs([{ type: 'Linear' }], ports)).toBe(1);
    expect(blockInputs([{ type: 'DiTBlock' }, { type: 'DiTBlock' }], ports)).toBe(2);
    expect(blockInputs([{ type: 'DiTBlock' }, { type: 'CrossAttentionBlock' }], ports)).toBe(3);
  });
});

describe('wrapping a chain in a Repeat block', () => {
  it('wraps a chain: the block takes its place and its connections', () => {
    const g = chain();
    g.edges[0] = E('in', 'fc1', { transform: 'flatten' }); // the connection in keeps its setting
    const r = wrapInRepeat(g.nodes, g.edges, ['act', 'fc1'], cat);
    if ('reason' in r) throw new Error(r.reason);
    expect(r.block).toBe('repeat_1');
    expect(r.nodes.map((n) => n.id)).toEqual(['in', 'repeat_1', 'fc2', 'out']);
    const block = r.nodes[1];
    expect(block).toMatchObject({ type: 'Repeat', x: 0, y: 112 });
    expect(block.params).toEqual({ repeat: 1, layers: [{ type: 'Linear', params: { out_features: 16 } }, { type: 'ReLU', params: {} }] });
    expect(r.edges).toEqual([E('in', 'repeat_1', { transform: 'flatten' }), E('repeat_1', 'fc2'), E('fc2', 'out')]);
  });

  it('refuses what cannot be a block, with the reason', () => {
    const g = chain();
    expect(wrapInRepeat(g.nodes, g.edges, [], cat)).toEqual({ reason: expect.stringMatching(/Choose/) });
    expect(wrapInRepeat(g.nodes, g.edges, ['in', 'fc1'], cat)).toEqual({ reason: expect.stringMatching(/Input cannot/) });
    expect(wrapInRepeat(g.nodes, g.edges, ['fc1', 'fc2'], cat)).toEqual({ reason: expect.stringMatching(/one line/) });
    const pinned = g.edges.map((e) => (e.source === 'fc1' ? { ...e, transform: 'reshape' } : e));
    expect(wrapInRepeat(g.nodes, pinned, ['fc1', 'act'], cat)).toEqual({ reason: expect.stringMatching(/transform/) });
    const off = g.nodes.map((n) => (n.id === 'act' ? { ...n, disabled: true } : n));
    expect(wrapInRepeat(off, g.edges, ['fc1', 'act'], cat)).toEqual({ reason: expect.stringMatching(/switched off/) });
    // a side branch out of the middle of the chain
    const side = [...g.edges, E('fc1', 'out')];
    expect(wrapInRepeat(g.nodes, side, ['fc1', 'act'], cat)).toEqual({ reason: expect.stringMatching(/last layer/) });
    // a connection from outside into the middle of the chain (with or without one into its head)
    const into = [...g.edges, E('in', 'act')];
    expect(wrapInRepeat(g.nodes, into, ['fc1', 'act'], cat)).toEqual({ reason: expect.stringMatching(/first layer/) });
    const onlyMiddle = [...g.edges.slice(1), E('in', 'act')];
    expect(wrapInRepeat(g.nodes, onlyMiddle, ['fc1', 'act'], cat)).toEqual({ reason: expect.stringMatching(/first layer/) });
  });
});

describe('inserting a layer, switching one off', () => {
  it('inserts after a node: it takes over the node\'s outputs, in their place', () => {
    const g = chain();
    const r = insertAfter(g.nodes, g.edges, 'fc1', { type: 'Dropout', params: { p: 0.1 } });
    expect(r.id).toBe('dropout_1');
    expect(r.edges).toEqual([E('in', 'fc1'), E('fc1', 'dropout_1'), E('dropout_1', 'act'), E('act', 'fc2'), E('fc2', 'out')]);
    expect(r.nodes.find((n) => n.id === 'dropout_1')).toMatchObject({ x: 0, y: 168 }); // between fc1 and act
    const end = insertAfter(g.nodes, g.edges, 'out', { type: 'ReLU', params: {} });
    expect(end.edges[end.edges.length - 1]).toEqual(E('out', 'relu_1'));
  });

  it('switches off only a layer with one input, never an Input or Output', () => {
    const g = chain();
    expect(disableRefusal(g.nodes[0], g.edges)).toMatch(/stay on/);
    expect(disableRefusal(g.nodes[2], g.edges)).toBeNull();
    expect(disableRefusal(N('m', 'Add'), [E('a', 'm'), E('b', 'm')])).toMatch(/one input/);
  });

  it('builds without the switched-off layers: their input passes straight on, in their place', () => {
    const g = chain();
    const off = g.nodes.map((n) => (n.id === 'act' || n.id === 'fc2' ? { ...n, disabled: true } : n));
    const a = activeGraph(off, g.edges);
    expect(a.nodes.map((n) => n.id)).toEqual(['in', 'fc1', 'out']);
    expect(a.edges).toEqual([E('in', 'fc1'), E('fc1', 'out')]); // through two switched-off layers in a row
    expect(activeGraph(g.nodes, g.edges)).toEqual({ nodes: g.nodes, edges: g.edges });
    // a target keeps its input order: the bridged connection takes the old one's place
    const nodes = [N('a', 'Input'), N('b', 'Input'), N('x', 'ReLU', 0, 0), N('m', 'Concat')];
    const edges = [E('a', 'x'), E('x', 'm'), E('b', 'm')];
    const m = activeGraph(nodes.map((n) => (n.id === 'x' ? { ...n, disabled: true } : n)), edges);
    expect(m.edges).toEqual([E('a', 'm'), E('b', 'm')]);
  });
});

describe('the mini-map', () => {
  it('shows the nodes and the visible area, and maps a click back to the canvas', () => {
    const g = chain();
    const visible = { x: -100, y: -50, w: 800, h: 400 };
    const m = miniMap(g.nodes, W, H, visible, { w: 180, h: 120 });
    expect(m.rects.length).toBe(5);
    for (const r of [...m.rects, m.view]) {
      expect(r.x).toBeGreaterThanOrEqual(-0.01);
      expect(r.y).toBeGreaterThanOrEqual(-0.01);
      expect(r.x + r.w).toBeLessThanOrEqual(180.01);
      expect(r.y + r.h).toBeLessThanOrEqual(120.01);
    }
    const p = fromMiniMap(m, m.rects[2].x, m.rects[2].y);
    expect(p.x).toBeCloseTo(g.nodes[2].x, 6);
    expect(p.y).toBeCloseTo(g.nodes[2].y, 6);
  });
});
