// End-to-end tests of the editor (Stage 23): the real EditorPage, driven the way a person drives
// it — pointer, keyboard and drag & drop events on its own elements — with the backend replaced
// by a fake. They cover dragging from the palette, connecting by dragging, copy / paste, undo /
// redo of every kind of edit, the menu, box selection, finding, the shortcuts and switching off.
// Run:  node node_modules/@angular/cli/bin/ng.js test --watch=false
import { provideZonelessChangeDetection } from '@angular/core';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { of, throwError } from 'rxjs';

import { HttpRequest, HttpResponse } from '@angular/common/http';

import { ApiService } from '../core/api.service';
import { COLAB_NOTEBOOK_URL } from '../core/colab';
import { currentLang } from '../core/i18n';
import { langInterceptor } from '../core/lang.interceptor';
import { copyFragment, snap } from '../core/graph-edit';
import { GraphSpec, LayerInfo, OptimizerInfo, ParamDef } from '../core/graph.models';
import { fromProjectFile, toProjectFile, type EditorSnapshot } from '../core/project';
import type { GrowCatalog, GrowEvent, GrowMeta, GrowRequestBody, GrowResult, GrowSaved, GrowSetting, GrowSettings, GrowSnap } from '../core/growing';
import {
  applyEvent, applyFinalEvent, type EvolveEvent, type EvolveRequestBody, type FinalEvent, type FinalRequestBody, type FinalState, type HybridState,
} from '../core/hybrids';
import { T_COPIES, T_DATA, T_PLAN, finalEvents, searchEvents } from '../core/hybrids.testing';
import { ManualNav } from '../core/manual/manual-nav';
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
  { ...L('Linear', 'dense', [P('out_features', 'int', 16, { min: 1 }), P('bias', 'bool', true)]), pros: 'Linear pros', use: 'Linear use' },
  { ...L('ReLU', 'activation'), formula: { formula: 'max(x, 0)', coeffs: [] } }, // Stage 31: an activation as a formula
  L('Dropout', 'reg', [P('p', 'float', 0.1, { min: 0, max: 1 })]),
  L('Add', 'merge'),
  L('Repeat', 'block', [P('repeat', 'int', 2, { min: 1 })]),
  L('Similarity', 'vision', [], ['image', 'text']),
  L('Embedding', 'embedding', [P('num_embeddings', 'int', 96, { min: 2 }), P('embedding_dim', 'int', 32, { min: 1 })]),
  L('LMHead', 'lm', [P('vocab', 'int', 96, { min: 2 })]),
  // Stage 31: your own activation (last: the tests above take layers by their place)
  L('Formula', 'activation', [
    P('name', 'str', ''),
    P('formula', 'formula', 'x * sigmoid(b * x)'),
    P('coeffs', 'coeffs', [{ name: 'b', value: 1, trainable: true, min: 0.1, max: 5 }]),
    // Stage 32: a slope of its own, the weights, the output size
    P('grad', 'formula', '', { label: 'Slope of its own' }),
    P('weights', 'weights', [], { label: 'Weights' }),
    P('out', 'int', 0, { min: 0, max: 4096, label: 'Output size' }),
  ]),
  // Stage 34: a growing network in the graph
  L('GrowingNet', 'growing', [
    P('algorithm', 'str', 'gng', { label: 'Algorithm', choices: ['gng', 'soinn', 'esoinn'], choice_labels: ['Growing neural gas (GNG)', 'SOINN', 'ESOINN'] }),
    P('max_nodes', 'int', 32, { min: 2, max: 512, label: 'At most nodes' }),
    P('output', 'str', 'soft', {
      label: 'Output', choices: ['soft', 'onehot', 'rbf', 'distances', 'prototype', 'cluster', 'winner'],
      choice_labels: ['Soft assignment', 'One-hot winner', 'RBF units', 'Distances to the nearest', "The winner's prototype", "The winner's cluster", "The winner's number"],
    }),
    P('schedule', 'str', 'joint', { label: 'Training order', choices: ['joint', 'grow_first', 'alternate'], choice_labels: ['Grow and learn together', 'Grow first, then learn', 'Take turns'] }),
    P('rules', 'growrules', {}, { label: 'Growth rules', help: 'The growth rules' }),
  ]),
];

/** Stage 31 (addition) — the optimizers, as GET /optimizers gives them (a few of the 16). */
const O = (id: string, name: string, family: OptimizerInfo['family'], lr: number, decay = 0, takes = true): OptimizerInfo => ({
  id, name, torch: name.replace('-', ''), family, lr, decay, takes_decay: takes,
  summary: `${id} summary`, pros: `${id} pros`, best_for: `${id} best`, watch: `${id} watch`,
});
const OPTS: OptimizerInfo[] = [
  O('sgd', 'SGD', 'sgd', 0.05),
  O('adam', 'Adam', 'adam', 0.001),
  O('adamw', 'AdamW', 'adam', 0.001, 0.01),
  O('adadelta', 'Adadelta', 'adaptive', 1),
  O('lbfgs', 'L-BFGS', 'full', 1, 0, false),
];

/** Stage 26 — a tiny picture, as the backend sends them (2 × 2, grey). */
const PIC = { label: '', w: 2, h: 2, c: 1, data: 'AP+AQA==' };

/** The backend, as far as the editor asks it things during these tests. */
/** Stage 33 — the growing networks' catalogue, as GET /growing gives it (a shortened one). */
const GS = (key: string, label: string, value: number, lo: number, hi: number, integer = false, rule: string | null = null): GrowSetting => ({
  key, symbol: key, label, help: `${label}: what it does`, lo, hi, integer, rule, value,
});
const GROW_CAT: GrowCatalog = {
  algorithms: [
    { id: 'gng', name: 'Growing neural gas (GNG)', summary: 'Starts from two nodes', rules: ['insert', 'edge_died'], limits: { steps: 20000, max_nodes: 100 },
      params: [GS('lam', 'Insert every', 100, 1, 100000, true, 'insert'), GS('eps_b', "Winner's step", 0.2, 0, 1), GS('max_age', 'Edge lifetime', 50, 1, 100000, true, 'edge_died')] },
    { id: 'soinn', name: 'SOINN', summary: 'Learns online', rules: ['insert_new', 'edge_new', 'noise_removed'], limits: { steps: 10000, max_nodes: 300 },
      params: [GS('lam', 'Clean-up every', 100, 1, 100000, true), GS('c', 'Noise bar', 1, 0, 100)] },
    { id: 'esoinn', name: 'ESOINN', summary: 'SOINN with density', rules: ['insert_new'], limits: { steps: 10000, max_nodes: 300 },
      params: [GS('k', 'Density contrast', 1, 0, 100)] },
    { id: 'ga', name: 'Genetic algorithm', summary: 'A population of genomes', rules: ['elite'], limits: { steps: 60, max_nodes: 40 },
      params: [GS('population', 'Population', 30, 2, 200, true), GS('elite', 'Elite', 2, 0, 50, true, 'elite')] },
  ],
  limits: [GS('steps', 'Steps', 20000, 1, 500000, true), GS('max_nodes', 'At most nodes', 100, 2, 2000, true), GS('min_dist', 'Minimum distance', 0, 0, 1e6)],
  shapes: [{ id: 'ring', name: 'Ring', labelled: false }, { id: 'blobs', name: 'Clusters', labelled: true }],
  presets: [
    { id: 'gng-ring', name: 'GNG covers a ring', algorithm: 'gng', shape: { kind: 'ring', points: 1500, noise: 0 }, params: {}, limits: { steps: 20000, max_nodes: 60 } },
    { id: 'soinn-noise', name: 'SOINN finds the clusters through noise', algorithm: 'soinn', shape: { kind: 'blobs', points: 1000, noise: 0.1, clusters: 4 }, params: {},
      limits: { steps: 10000, max_nodes: 300 } },
  ],
  max_rows: 10000,
  max_features: 4096,
};
const gsnap = (step: number, n: number): GrowSnap => ({
  step, n, m: n - 1, clusters: 1, qe: 1 / (1 + step / 1000), acc: null, comp: Array(n).fill(0), size: Array(n).fill(0.5), labels: null,
  nodes: Array.from({ length: n }, (_, i) => [Math.cos(i), Math.sin(i)]), edges: Array.from({ length: n - 1 }, (_, i) => [i, i + 1]),
});

class FakeApi {
  /** Stage 33 — what POST /grow/stream and /grow/export were sent, how often the catalogue was asked, a refusal to give */
  grown: GrowRequestBody[] = [];
  growExported: GrowRequestBody[] = [];
  growCatalogCalls = 0;
  growRefusal: string | null = null;
  growingCatalog() {
    this.growCatalogCalls++;
    return of(structuredClone(GROW_CAT));
  }
  async growStream(req: GrowRequestBody, onEvent: (e: GrowEvent) => void): Promise<void> {
    this.grown.push(structuredClone(req));
    if (this.growRefusal) throw { status: 422, detail: this.growRefusal };
    const project = req.source === 'project';
    const meta: GrowMeta = {
      algorithm: req.algorithm, name: 'GNG', rows: 1200, total_rows: 1500, held_out: 300, dim: project ? 8 : 2, projected: project, standardized: project,
      classes: project ? ['0', '1', '2', '3'] : null, points: [[1, 0], [0, 1], [-1, 0]], point_labels: project ? [0, 1, 2] : null,
      params: req.params, limits: req.limits, seed: req.seed,
    };
    onEvent({ type: 'start', meta });
    for (const sn of [gsnap(0, 2), gsnap(10000, 4), gsnap(20000, 6), gsnap(20000, 5)]) {
      onEvent({ type: 'snap', snap: project ? { ...sn, labels: sn.nodes.map((_, i) => i % 4) } : sn }); // the project's rows: nodes labelled
    }
    const result: GrowResult = {
      algorithm: req.algorithm, steps: 20000, seconds: 1.2, stopped: 'steps', stopped_text: 'All 20,000 steps done',
      rules: [{ code: 'insert', value: 3, text: 'Nodes inserted every λ steps: 3', params: ['lam'] },
        { code: 'edge_died', value: 2, text: 'Edges that grew too old and died: 2', params: ['max_age'] }],
      limits: [{ code: 'max_nodes', first: 5900, count: 142, limit: 60, text: 'The node limit (60) was reached at step 5,900; insertions skipped: 142' }],
      curve: [], generations: [], summary: { nodes: 5, edges: 4, clusters: 1, qe: 0.05, accuracy: null },
      network: { nodes: [[1, 0], [0, 1], [-1, 0], [0, -1], [1, 1]], edges: [[0, 1], [1, 2], [2, 3], [3, 4]], node_labels: null, components: [0, 0, 0, 0, 0],
        size: [1, 1, 1, 1, 1], dim: 2, classes: null, standardize: null },
      too_big: false, numbers: 10,
    };
    onEvent({ type: 'done', result });
  }
  growExport(req: GrowRequestBody) {
    this.growExported.push(structuredClone(req));
    return of({ ok: true, language: 'python', filename: 'growing_gng_ring.py', code: 'print("grown")\n' });
  }

  /** Stage 35 — what POST /evolve/plan and /evolve/stream were sent; a plan refused; a search that waits to be
   * stopped (after the sixth copy starts training, or between two copies: after the first generation); a search
   * that breaks off (after the third copy) */
  evolvePlanned: EvolveRequestBody[] = [];
  evolved: EvolveRequestBody[] = [];
  evolveRefusal: string | null = null;
  evolveHold = false;
  evolveGap = false;
  evolveBreak: string | null = null;
  /** the project keeps no test part */
  planNoTest = false;
  evolvePlan(req: EvolveRequestBody) {
    this.evolvePlanned.push(structuredClone(req));
    if (this.evolveRefusal) return throwError(() => ({ status: 422, error: { detail: this.evolveRefusal } }));
    const drops = req.project.nodes.filter((n) => n.type === 'Dropout').map((n) => n.id);
    const fc1 = req.project.nodes.find((n) => n.id === 'fc1')?.params['out_features'];
    const width = typeof fc1 === 'number' ? fc1 : 16; // a wider network has more parameters
    return of({
      ...structuredClone(T_PLAN), total_params: T_PLAN.total_params + (width - 16) * 10, knobs: T_PLAN.knobs.filter((k) => !k.node || drops.includes(k.node)),
      fractions: { ...T_PLAN.fractions, test: this.planNoTest ? 0 : T_PLAN.fractions.test },
    });
  }
  async evolveStream(req: EvolveRequestBody, onEvent: (e: EvolveEvent) => void, signal?: AbortSignal): Promise<void> {
    this.evolved.push(structuredClone(req));
    let events = searchEvents(this.evolveHold ? 5 : null);
    if (this.evolveBreak) events = events.slice(0, events.findIndex((x) => x.type === 'copy' && x.copy.id === 2) + 1);
    if (this.evolveGap) events = events.slice(0, events.findIndex((x) => x.type === 'generation') + 1);
    for (const e of events) onEvent(structuredClone(e));
    if (this.evolveBreak) onEvent({ type: 'error', detail: this.evolveBreak });
    else if (this.evolveHold || this.evolveGap) {
      await new Promise<void>((_, reject) => signal?.addEventListener('abort', () => reject(new DOMException('stopped', 'AbortError'))));
    }
  }

  /** Stage 35 — the final check: what POST /evolve/final was sent; a check refused; one that waits to be stopped (the
   * fifth network training); one that breaks off (after the third network) */
  finals: FinalRequestBody[] = [];
  finalRefusal: string | null = null;
  finalHold = false;
  finalBreak: string | null = null;
  async evolveFinal(req: FinalRequestBody, onEvent: (e: FinalEvent) => void, signal?: AbortSignal): Promise<void> {
    this.finals.push(structuredClone(req));
    if (this.finalRefusal) throw { status: 422, detail: this.finalRefusal };
    let events = finalEvents(this.finalHold ? 4 : null);
    if (this.finalBreak) events = events.slice(0, events.findIndex((x) => x.type === 'result' && x.contender === 'random') + 1);
    for (const e of events) onEvent(structuredClone(e));
    if (this.finalBreak) onEvent({ type: 'error', detail: this.finalBreak });
    else if (this.finalHold) {
      await new Promise<void>((_, reject) => signal?.addEventListener('abort', () => reject(new DOMException('stopped', 'AbortError'))));
    }
  }
  /** what "Export .py" was sent */
  exportedPy: GraphSpec[] = [];
  exportPytorch(spec: GraphSpec) {
    this.exportedPy.push(structuredClone(spec));
    return of({ ok: true, language: 'python', filename: 'model.py', code: '# the network\n' });
  }

  diagnosed: GraphSpec[] = [];
  layerCalls = 0;
  predicted: { spec: GraphSpec; run_id: string; input?: unknown[]; image?: unknown[]; row?: unknown[] }[] = [];
  /** what /predict answers: run id -> probabilities */
  answers: Record<string, number[]> = {};
  /** Stage 28 — a run that predicts a number: run id -> its value */
  values: Record<string, number> = {};
  predict(req: { spec: GraphSpec; run_id: string; input?: unknown[]; image?: unknown[]; row?: unknown[] }) {
    this.predicted.push(req);
    if (req.run_id in this.values) {
      return of({
        ok: true, run_id: req.run_id, task: 'regression', value: this.values[req.run_id], target: req.spec.train?.mapping?.target ?? null,
        probs: [], labels: [], top: [], prediction: 0, confidence: 0, input_used: null, note: null,
      });
    }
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
  /** Stage 26 — what /inspect and /activations were asked */
  inspected: { spec: GraphSpec; run_id: string; pair?: number[] | null }[] = [];
  activated: { spec: GraphSpec; run_id: string; index?: number | null; image?: unknown[]; input?: unknown[] }[] = [];
  /** the class names /inspect gives (CIFAR-10's, say); numbers by default */
  inspectLabels: string[] | null = null;
  inspect(req: { spec: GraphSpec; run_id: string; pair?: number[] | null }) {
    this.inspected.push(req);
    const confusion = [
      [8, 2, 0],
      [1, 6, 3],
      [0, 0, 5],
    ];
    const pair = req.pair ?? null;
    const all = [
      { index: 4, true: 1, answer: 2, prob: 0.8, true_prob: 0.1, image: PIC },
      { index: 9, true: 0, answer: 1, prob: 0.6, true_prob: 0.3, image: PIC },
      { index: 2, true: 1, answer: 2, prob: 0.55, true_prob: 0.2, image: PIC },
      { index: 7, true: 1, answer: 0, prob: 0.5, true_prob: 0.4, image: PIC },
    ];
    const mistakes = pair ? all.filter((m) => m.true === pair[0] && m.answer === pair[1]) : all;
    const cls = (index: number, count: number, correct: number, precision: number, worst: number | null, n: number) => ({
      index, label: String(index), count, correct, accuracy: correct / count, precision, confused_with: worst, confused_count: n,
    });
    return of({
      ok: true, run_id: req.run_id, part: 'validation' as const, samples: 25, accuracy: 0.76, labels: this.inspectLabels ?? ['0', '1', '2'], confusion,
      classes: [cls(0, 10, 8, 8 / 9, 1, 2), cls(1, 10, 6, 0.75, 2, 3), cls(2, 5, 5, 5 / 8, null, 0)],
      mistakes, mistakes_total: pair ? confusion[pair[0]][pair[1]] : 6, pair, same_split: true, note: null, warnings: [],
    });
  }
  activations(req: { spec: GraphSpec; run_id: string; index?: number | null; image?: unknown[]; input?: unknown[] }) {
    this.activated.push(req);
    const row = req.index != null;
    return of({
      ok: true, run_id: req.run_id, index: row ? req.index : null, true: row ? 1 : null, label: row ? '1' : null,
      prediction: 2, answer: '2', confidence: 0.8, input: PIC,
      layers: [{ id: 'conv1', type: 'Conv2d', shape: [4, 2, 2], channels: [0, 1, 2, 3], maps: [PIC, PIC, PIC, PIC], total: 4 }],
      filters: { id: 'conv1', shape: [4, 1, 3, 3], images: [PIC, PIC, PIC, PIC], total: 4 }, note: null, samples: 25,
    });
  }
  /** Stage 29 — what /generate and /text/extract were asked */
  generated: { runId: string; topK: number; topP: number; temperature: number }[] = [];
  extracted: { name: string; data: string }[] = [];
  generate(spec: GraphSpec, runId: string, prompt: string, length: number, temperature: number, seed: number, topK = 0, topP = 1) {
    this.generated.push({ runId, topK, topP, temperature });
    return of({ ok: true, run_id: runId, prompt, text: ' and then they wrote', unknown: 0, vocab_size: 96, context: 16 });
  }
  textExtract(name: string, data: string) {
    this.extracted.push({ name, data });
    const pdf = name.endsWith('.pdf');
    const text = 'The first page of the book. '.repeat(50);
    return of({ ok: true, format: pdf ? 'pdf' : 'docx', text, chars: text.length, pages: pdf ? 12 : null, truncated: false });
  }
  /** Stage 30 — what /candles/predict was asked, and what it says against the baseline */
  candlesAsked: { spec: GraphSpec; runId: string }[] = [];
  candleVerdict: 'beats' | 'chance' | 'worse' = 'beats';
  candlePredict(spec: GraphSpec, runId: string) {
    this.candlesAsked.push({ spec, runId });
    // the test part's windows (as candlePreview marks them): right, wrong, right, …
    const n = spec.train?.table?.rows.length ?? 0;
    const ends = Array.from({ length: n }, (_, k) => k).filter((k) => k >= Math.floor(n * 0.8) && k < n - 1);
    const actual = ends.map((k) => k % 2);
    const predicted = ends.map((k, i) => (i % 3 === 1 ? 1 - (k % 2) : k % 2));
    const right = predicted.filter((p, i) => p === actual[i]).length / ends.length;
    return of({
      ok: true, run_id: runId, part: 'test' as const, ends, actual, predicted, confidence: ends.map(() => 0.6), classes: ['down', 'up'],
      accuracy: right, baseline: 0.5, baseline_class: 'down', r2: null, mae: null, sign_right: null,
      note: `${Math.round(100 * right)}% right over the test period; always «down» would be right 50% of the time.`, warnings: [],
      verdict: this.candleVerdict,
    });
  }
  /** Stage 30 — your table read as candles, as the backend would tell it (60 hourly candles: the first ten
   * end no window, then training, one left out, new data, one left out, the test; the last has no label) */
  candlePreview(spec: GraphSpec) {
    const rows = (spec.train?.table?.rows ?? []) as number[][];
    const n = rows.length;
    const part = (k: number) =>
      k < 10 || k === n - 1 ? -1 : k < Math.floor(n * 0.6) ? 0 : k === Math.floor(n * 0.6) ? 3 : k < Math.floor(n * 0.8) - 1 ? 1 : k === Math.floor(n * 0.8) - 1 ? 3 : 2;
    const parts = Array.from({ length: n }, (_, k) => part(k));
    const counts = [0, 1, 2].map((p) => [parts.filter((x, k) => x === p && k % 2 === 0).length, parts.filter((x, k) => x === p && k % 2 === 1).length]);
    const span = (p: number) => {
      const ks = parts.map((x, k) => (x === p ? k : -1)).filter((k) => k >= 0);
      return ks.length ? [rows[ks[0]][0] * 1000, rows[ks.at(-1)!][0] * 1000] : null;
    };
    const c = spec.train!.candles!;
    return {
      dataset: 'candles', dataset_name: 'Candles', description: 'price candles', input_shape: [c.lookback * c.features.length], dtype: 'float32',
      num_classes: 2, num_samples: parts.filter((x) => x >= 0 && x < 3).length, feature_count: c.lookback * c.features.length, rows: [],
      train_samples: counts[0][0] + counts[0][1], val_samples: counts[1][0] + counts[1][1], test_samples: counts[2][0] + counts[2][1],
      task: c.target === 'return' ? 'regression' : 'classification', classes: c.target === 'return' ? null : ['down', 'up'],
      features: c.features, parts: null,
      candles: {
        columns: { time: c.time ?? 'time', clock: null, open: 'open', high: 'high', low: 'low', close: 'close', volume: 'volume' },
        candles: n, bad: 0, dupes: 0, unsorted: false, step_ms: 3_600_000, gaps: 1, longest_gap: 3, gap_list: [[30, 3]],
        order: rows.map((_, k) => k), targets: rows.map((_, k) => (k === n - 1 ? null : k % 2)), window_parts: parts,
        windows: 49, used: 49, gap_windows: 0, purged: 2, features: c.features, classes: ['down', 'up'], class_counts: counts,
        part_times: [span(0), span(1), span(2)], warnings: ['Gaps in time: 1, the longest 3 candles long; 0 windows across them left out.'],
        t: rows.map((r) => r[0] * 1000), o: rows.map((r) => r[1]), h: rows.map((r) => r[2]), l: rows.map((r) => r[3]), c: rows.map((r) => r[4]),
      },
    };
  }
  /** 08.12 — what /data/copy was asked: a built-in dataset copied as your own table */
  copied: GraphSpec[] = [];
  dataCopy(spec: GraphSpec, _rows: number | null = null) {
    this.copied.push(structuredClone(spec));
    const columns = [
      { name: 'x1', type: 'number' as const },
      { name: 'x2', type: 'number' as const },
      { name: 'label', type: 'category' as const },
    ];
    const rows = Array.from({ length: 30 }, (_, i) => [i / 10, -i / 10, String(i % 3)]);
    return of({
      ok: true, dataset: 'mnist', name: 'MNIST (digits) — my copy', table: { columns, rows },
      mapping: { inputs: [{ column: 'x1' }, { column: 'x2' }], target: 'label' }, total: 300, copied: 30, note: '30 of the 300 rows, as asked',
    });
  }
  /** Stage 27 — what the data preview and /data/table were asked */
  previewed: GraphSpec[] = [];
  tabled: Record<string, unknown>[] = [];
  dataPreview(spec: GraphSpec) {
    this.previewed.push(spec);
    if (spec.train?.dataset === 'candles') return of(this.candlePreview(spec)); // Stage 30
    if (spec.train?.dataset === 'text') {
      // Stage 29: the text cut as the backend would — a character each, or words with the space before them
      const text = spec.train.text ?? '';
      const bpe = spec.train.tokenizer === 'bpe';
      const pieces = bpe ? text.match(/ ?\S+|\s+/g) ?? [] : Array.from(text);
      return of({
        dataset: 'text', dataset_name: 'Your text', description: 'your text', input_shape: [16], dtype: 'float32', num_classes: 96,
        num_samples: 100, feature_count: 16, rows: [], train_samples: 70, val_samples: 20, test_samples: 10, parts: null,
        text_chars: text.length, distinct_chars: new Set(text).size, vocab_size: 96, tokenizer: bpe ? 'bpe' : 'char',
        text_tokens: pieces.length, bpe_size: bpe ? Math.min(spec.train.bpe_vocab ?? 512, 300) : null, token_pieces: pieces.slice(0, 400),
      });
    }
    const custom = spec.train?.dataset === 'custom';
    const rows = (spec.train?.table?.rows ?? spec.train?.custom_rows ?? []) as unknown[][]; // Stage 28: your table
    const parts = custom ? rows.map((_, i) => (i % 5 === 1 ? 1 : i % 5 === 3 ? 2 : 0)) : null;
    const count = (p: number) => (parts ? parts.filter((x) => x === p).length : [240, 40, 20][p]);
    // Stage 28: your table as wired — the task and the classes its target gives (the network may give more scores)
    const table = spec.train?.table;
    const tj = table ? table.columns.findIndex((c) => c.name === spec.train?.mapping?.target) : -1;
    const task = tj >= 0 ? (table!.columns[tj].type === 'number' ? 'regression' : 'classification') : null;
    const classes = task === 'classification' ? [...new Set(table!.rows.map((r) => String(r[tj])))].sort() : null;
    return of({
      dataset: custom ? 'custom' : 'mnist', dataset_name: custom ? 'Your data' : 'MNIST (digits)', description: 'the rows',
      input_shape: [2], dtype: 'float32', num_classes: custom ? 10 : 3, num_samples: custom ? rows.length : 300, feature_count: 2, rows: [],
      train_samples: count(0), val_samples: count(1), test_samples: count(2), parts, task, classes,
    });
  }
  /** a thousand MNIST-like rows: a picture and its digit, every fifth one held out */
  dataTable(req: { spec: GraphSpec; offset?: number; limit?: number; part?: number | null; label?: number | null; search?: string; stats?: boolean }) {
    const { spec: _spec, ...asked } = req;
    this.tabled.push(asked);
    const all = Array.from({ length: 1000 }, (_, i) => ({ index: i, part: i % 5 === 1 ? 1 : 0, cells: [PIC, String(i % 10)] }));
    const keep = all.filter(
      (r) => (req.part == null || r.part === req.part) && (req.label == null || r.cells[1] === String(req.label)) && (!req.search || r.cells[1] === req.search),
    );
    const off = req.offset ?? 0;
    const st = (extra: Record<string, unknown>) =>
      req.stats === false ? null : { count: 1000, missing: 0, invalid: 0, unique: 0, min: null, max: null, mean: null, std: null, hist: null, top: [], others: 0, shape: null, ...extra };
    const names = Array.from({ length: 10 }, (_, i) => String(i));
    return of({
      ok: true, dataset: 'mnist', dataset_name: 'MNIST (digits)', description: 'digits',
      columns: [
        { name: 'image', type: 'image' as const, stats: st({ shape: [1, 28, 28], min: 0.05, max: 0.3, mean: 0.13, std: 0.04, hist: { lo: 0.05, hi: 0.3, counts: [1, 4, 2], zeros: 0 } }), classes: null },
        { name: 'label', type: 'category' as const, stats: st({ unique: 10, top: [...names].reverse().map((value) => ({ value, count: 100 })) }), classes: names },
      ],
      label_column: 1, total: 1000, matched: keep.length, offset: off, rows: keep.slice(off, off + (req.limit ?? 60)),
      parts: [800, 200, 0], part_classes: [Array(10).fill(80), Array(10).fill(20), Array(10).fill(0)],
    });
  }
  health() {
    return of({ status: 'ok', version: 'test', layers: LAYERS.length, api: 23, server_projects: false, cuda_available: false });
  }
  layers() {
    this.layerCalls++;
    return of(LAYERS);
  }
  optimizerCalls = 0;
  /** Stage 31 (addition) — what /diagnose says of the training settings (null: nothing) */
  trainIssue: ((spec: GraphSpec) => unknown) | null = null;
  /** What the live check builds (null: no build — the editor then knows only the problems) */
  buildOf: ((spec: GraphSpec) => unknown) | null = null;
  /** 27.12 — what /diagnose tells of the connections when there is no build (null: nothing) */
  edgesOf: ((spec: GraphSpec) => unknown[]) | null = null;
  optimizers() {
    this.optimizerCalls++;
    return of(OPTS);
  }
  architectures() {
    return of([]);
  }
  datasets() {
    return of([{ id: 'blobs', name: 'Gaussian blobs', description: '', kind: 'synthetic', input_shape: null }]);
  }
  diagnose(spec: GraphSpec) {
    this.diagnosed.push(spec);
    // Stage 27: "your data" without rows is refused, as the backend refuses it (Stage 28: the rows of your table)
    const custom = spec.train?.dataset === 'custom';
    const noRows = custom && !spec.train?.table?.rows.length && !(spec.train?.custom_rows as unknown[] | undefined)?.length;
    const problems = noRows
      ? [{ code: 'custom_missing', severity: 'error', category: 'data', title: 'No rows yet', message: 'the custom dataset needs rows', why: '', todo: '',
           terms: {}, node_id: null, edge: null, inner: null, param: null, fixes: [] }]
      : [];
    // Stage 28: on your table, the Output's shape — what the wiring's checks compare the classes with (Stage 30: and
    // the candles' panel the outputs a direction needs)
    const shapes: Record<string, number[]> = {};
    if (custom || spec.train?.dataset === 'candles') {
      for (const out of spec.nodes.filter((n) => n.type === 'Output')) {
        const src = spec.edges.find((e) => e[1] === out.id)?.[0];
        const lin = spec.nodes.find((n) => n.id === src && n.type === 'Linear');
        if (lin) shapes[out.id] = [Number(lin.params['out_features'])];
      }
    }
    return of({ ok: !noRows, problems, warnings: [], build: this.buildOf ? this.buildOf(spec) : null,
      train_issue: this.trainIssue ? this.trainIssue(spec) : null, shapes, edges: this.edgesOf ? this.edgesOf(spec) : [] });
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

describe('the connections of a network that does not build (27.12)', () => {
  it('still say on the canvas what they do: "auto" folding a sequence into a picture', async () => {
    const page = ed as unknown as { snapshot(): EditorSnapshot; applySnapshot(s: EditorSnapshot): void };
    const told = (label: string, auto: boolean, out_shape: number[]) => ({
      source: 'fc', target: 'pe', transform: 'to_image', auto, label, params: {}, in_shape: [32, 96], out_shape, num_params: 0,
    });
    const badge = () => host.querySelector<HTMLElement>('.edge-badge.tf');
    const pause = () => new Promise((r) => setTimeout(r, 520)); // the live check runs after a pause
    async function open(features: number): Promise<void> {
      page.applySnapshot({
        ...page.snapshot(),
        nodes: [
          { id: 'in', type: 'Input', x: 40, y: 20, params: { shape: [32, 32] } },
          { id: 'fc', type: 'Linear', x: 40, y: 120, params: { out_features: features, bias: true } },
          { id: 'pe', type: 'Flatten', x: 40, y: 220, params: {} },
          { id: 'out', type: 'Output', x: 40, y: 320, params: {} },
        ],
        edges: [{ source: 'in', target: 'fc' }, { source: 'fc', target: 'pe' }, { source: 'pe', target: 'out' }],
      });
      await pause();
      await settle();
    }
    // no build: the wire says what "auto" did, and what came out of it
    api.edgesOf = () => [told('→ 1×32×96', true, [1, 32, 96])];
    await open(96);
    expect(badge()!.querySelector('.eb-tf')!.textContent!.trim()).toBe('→ 1×32×96');
    expect(badge()!.querySelector('.eb-shape')!.textContent!.trim()).toBe('1×32×96');
    expect(badge()!.classList.contains('auto')).toBe(true);
    expect(badge()!.title).toContain('fc → pe · → 1×32×96 · [32×96] → [1×32×96]');
    // a build tells it itself: its own words are shown
    api.edgesOf = () => [];
    api.buildOf = () => ({ ok: true, order: [], layers: [], total_params: 1, edges: [told('→ 3×32×32', false, [3, 32, 32])] });
    await open(97);
    expect(badge()!.querySelector('.eb-tf')!.textContent!.trim()).toBe('→ 3×32×32');
    expect(badge()!.classList.contains('auto')).toBe(false);
    // and an older backend, which tells nothing without a build: nothing to show, no crash
    api.buildOf = null;
    api.edgesOf = () => undefined as unknown as unknown[];
    await open(98);
    expect(badge()).toBeNull();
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
    expect(text('.try-guess')).toBe('Ответ: 1 · 60,0 %'); // Stage 38: a Russian decimal comma
    (host.querySelector('.lang-seg button[lang="en"]') as HTMLButtonElement).click();
    await settle();
  });
});


describe('inside the model (Stage 26)', () => {
  type Remember = { rememberRun(r: unknown, spec: GraphSpec): void };
  const text = (sel: string, scope: ParentNode = host) => (scope.querySelector(sel)?.textContent ?? '').replace(/\s+/g, ' ').trim();
  const texts = (sel: string) => [...host.querySelectorAll(sel)].map((e) => (e.textContent ?? '').replace(/\s+/g, ' ').trim());
  const hist = (counts: number[], lo = -0.5, hi = 0.5) => ({ lo, hi, counts, zeros: 0 });
  /** two layers watched over 2 epochs; fc0's gradients fade */
  const LAYERS = [
    { id: 'fc0', type: 'Linear', params: 544, epochs: [0, 1, 2], weights: [hist([1, 2, 3, 4]), hist([1, 2, 3, 4]), hist([2, 4, 4, 2])],
      grads: [null, hist([0, 5, 1, 0], -12, 2), hist([0, 6, 0, 0], -12, 2)], grad_rms: [null, 7e-9, 7.2e-9], weight_rms: [0.1, 0.1, 0.1],
      broken: [false, false, false] },
    { id: 'head', type: 'Linear', params: 132, epochs: [0, 1, 2], weights: [hist([4, 3, 2, 1]), hist([4, 3, 2, 1]), hist([3, 3, 3, 3])],
      grads: [null, hist([0, 0, 2, 9], -12, 2), hist([0, 0, 3, 8], -12, 2)], grad_rms: [null, 0.0031, 0.0028], weight_rms: [0.2, 0.2, 0.2],
      broken: [false, false, false] },
  ];
  const FADE = [{ kind: 'vanishing', ids: ['fc0'], epoch: 2, value: 2.6e-6, text: 'The gradients fade on the way back to the input.' }];
  function trained(runId: string, spec: GraphSpec, extra: Record<string, unknown> = {}): void {
    const result = { run_id: runId, task: 'classification', final_accuracy: 0.9, final_val_accuracy: 0.8, final_loss: 0.3, steps: 10, ...extra };
    (ed as unknown as Remember).rememberRun(result, spec);
    ed.trainResult.set(result as never);
  }
  function withInput(shape: number[], dataset = 'mnist'): GraphSpec {
    const spec = structuredClone((ed as unknown as { toSpec(): GraphSpec }).toSpec());
    spec.nodes.find((n) => n.type === 'Input')!.params = { shape };
    spec.train = { ...spec.train, dataset };
    return spec;
  }
  async function open(): Promise<void> {
    (host.querySelector('.inside-h') as HTMLButtonElement).click();
    await settle();
  }
  async function tab(name: string): Promise<void> {
    button(name, host.querySelector('.inside-tabs')!).click();
    await settle();
  }
  const cell = (r: number, c: number) => host.querySelectorAll<HTMLButtonElement>('.cm-cell')[r * 3 + c];
  /** each class's row: its parts' words, one space apart */
  const clsRows = () =>
    [...host.querySelectorAll('.cls-row')].map((r) => [...r.children].map((c) => c.textContent!.replace(/\s+/g, ' ').trim()).filter(Boolean).join(' '));

  it('shows the confusion matrix, every class and the surest mistakes — one cell’s on a click', async () => {
    trained('r1', withInput([3, 32, 32], 'cifar10'));
    await settle();
    expect(text('.inside-h')).toBe('Inside the model');
    expect(api.inspected).toHaveLength(0); // nothing is asked until the panel opens
    await open();
    expect(texts('.inside-tabs button')).toEqual(['Mistakes', 'Activations', 'Weights'].slice(0, 2));
    expect(api.inspected).toHaveLength(1);
    expect(api.inspected[0].run_id).toBe('r1');
    expect(api.inspected[0].pair).toBeNull();
    expect(api.inspected[0].spec.nodes.find((n) => n.type === 'Input')!.params).toEqual({ shape: [3, 32, 32] }); // the graph it was trained as
    expect(text('.inside-sum')).toBe('25 held-out rows · 76.0 % right');
    expect(host.querySelectorAll('.cm-cell')).toHaveLength(9);
    expect(texts('.cm-col')).toEqual(['0', '1', '2']);
    expect(cell(1, 2).textContent!.trim()).toBe('3');
    expect(cell(1, 2).style.getPropertyValue('--a')).toBe('1'); // the most frequent confusion: the brightest
    expect(cell(1, 0).style.getPropertyValue('--a')).toBe(String(0.1 / 0.3)); // a third as frequent: a third as bright
    expect(cell(1, 1).style.getPropertyValue('--a')).toBe('0.6'); // the diagonal: how often the class is right
    expect(cell(1, 1).disabled && cell(1, 1).classList.contains('diag')).toBe(true);
    expect(cell(0, 2).disabled).toBe(true); // nothing to show in an empty cell
    expect(clsRows()).toEqual(['0 80.0 % taken for 1 2×', '1 60.0 % taken for 2 3×', '2 100.0 % all right']);
    expect(texts('.inside-sub')[1]).toBe('The surest mistakes: 4 of 6');
    expect(texts('.mis span')).toEqual(['1 → 2 · 80.0 %', '0 → 1 · 60.0 %', '1 → 2 · 55.0 %', '1 → 0 · 50.0 %']);
    cell(1, 2).click();
    await settle();
    expect(api.inspected[1].pair).toEqual([1, 2]);
    expect(cell(1, 2).classList.contains('picked')).toBe(true);
    expect(texts('.mis span')).toEqual(['1 → 2 · 80.0 %', '1 → 2 · 55.0 %']);
    expect(texts('.inside-sub')[1]).toBe('1 taken for 2: 3 All mistakes');
    button('All mistakes', host.querySelector('.inside-box')!).click();
    await settle();
    expect(api.inspected[2].pair).toBeNull();
    expect(host.querySelectorAll('.mis')).toHaveLength(4);
    trained('r2', withInput([3, 32, 32], 'cifar10')); // a new run with the panel open: it looks at the new run
    await settle();
    expect(api.inspected.map((q) => q.run_id)).toEqual(['r1', 'r1', 'r1', 'r2']);
  });

  it('shortens long class names in the matrix’s narrow columns, the full name in the tip', async () => {
    api.inspectLabels = ['airplane', 'automobile', 'cat'];
    trained('r1', withInput([3, 32, 32], 'cifar10'));
    await settle();
    await open();
    expect(texts('.cm-col')).toEqual(['airp', 'auto', 'cat']);
    expect([...host.querySelectorAll('.cm-col')].map((e) => e.getAttribute('title'))).toEqual(['airplane', 'automobile', 'cat']);
    expect(texts('.cm-row')).toEqual(['airplane', 'automobile', 'cat']); // the rows have room for the whole name
  });

  it('a mistake shows what the convolutions see; the examples step round and round', async () => {
    trained('r1', withInput([3, 32, 32], 'cifar10'));
    await settle();
    await open();
    (host.querySelector('.mis') as HTMLButtonElement).click();
    await settle();
    expect(api.activated).toHaveLength(1);
    expect(api.activated[0].index).toBe(4);
    expect(api.activated[0].spec.nodes.find((n) => n.type === 'Input')!.params).toEqual({ shape: [3, 32, 32] }); // the graph it was trained as
    expect(host.querySelector('.inside-tabs button.on')!.textContent!.trim()).toBe('Activations');
    expect(text('.act-pos')).toBe('Example 5 of 25');
    expect(text('.act-says')).toBe('Right: 1 Answer: 2 · 80.0 %');
    expect(host.querySelector('.act-ans')!.classList.contains('bad')).toBe(true);
    expect(text('.act-layer .act-lh')).toBe('conv1 · 4×2×2 · 4 of 4 channels');
    expect(host.querySelectorAll('.act-layer .act-maps img')).toHaveLength(4);
    expect(texts('.act-lh')[1]).toBe('The first layer’s filters (conv1): 4 × 3×3');
    expect(host.querySelectorAll('.act-maps.filters img')).toHaveLength(4);
    button('›', host.querySelector('.act-nav')!).click();
    await settle();
    expect(api.activated[1].index).toBe(5);
    ed.actIndex.set(24);
    button('›', host.querySelector('.act-nav')!).click();
    await settle();
    expect(api.activated[2].index).toBe(0); // past the last example: the first
    button('‹', host.querySelector('.act-nav')!).click();
    await settle();
    expect(api.activated[3].index).toBe(24);
  });

  it('shows every layer’s weights and gradients over the epochs, and which layers fade', async () => {
    trained('r1', withInput([16], 'blobs'), { layers: LAYERS, layers_total: 2, grad_warnings: FADE });
    await settle();
    expect(text('.grad-note')).toBe('The gradients fade on the way to the input: the first layers barely learn. See the layers');
    button('See the layers', host.querySelector('.grad-note')!).click();
    await settle();
    expect(host.querySelector('.inside-tabs button.on')!.textContent!.trim()).toBe('Weights');
    expect(api.inspected).toHaveLength(0); // the layers came with the result: nothing to ask
    expect(text('.grad-w')).toBe('The gradients fade on the way back to the input.');
    expect(texts('.wl .wl-h b')).toEqual(['fc0', 'head']);
    expect(host.querySelector('.wl')!.classList.contains('vanish')).toBe(true);
    expect(host.querySelectorAll('.wl')[1].classList.contains('vanish')).toBe(false);
    expect(text('.inside-box .field .f-label')).toBe('Epoch · after epoch 2');
    const heights = [...host.querySelectorAll<HTMLElement>('.wl:first-child .wl-hist:not(.grads) .bars span')].map((s) => s.style.height);
    expect(heights).toEqual(['50%', '100%', '100%', '50%']);
    expect(texts('.wl-rms span')).toEqual(['typical gradient 7.2e-9', 'typical gradient 2.8e-3']);
    const slider = host.querySelector('.inside-box input.range') as HTMLInputElement;
    slider.value = '0';
    slider.dispatchEvent(new Event('input'));
    await settle();
    expect(text('.inside-box .field .f-label')).toBe('Epoch · before training');
    expect(texts('.wl-none')).toEqual(['no gradients yet', 'no gradients yet']);
    expect(host.querySelector('.wl-rms polyline')!.getAttribute('points')!.split(' ')).toHaveLength(2); // epochs 1 and 2
  });

  it('offers only Weights for a network that draws', async () => {
    trained('r1', withInput([1, 28, 28]), { task: 'reconstruction', layers: LAYERS, layers_total: 2 });
    await settle();
    await open();
    expect(texts('.inside-tabs button')).toEqual(['Weights']);
    expect(api.inspected).toHaveLength(0);
    expect(host.querySelectorAll('.wl')).toHaveLength(2);
  });

  it('early stopping is a training setting, sent with the graph and told in the result', async () => {
    const field = () => [...host.querySelectorAll('.field')].find((f) => f.querySelector('.f-label')?.textContent?.trim() === 'Early stopping')!;
    expect(field()).toBeTruthy();
    expect([...field().querySelectorAll('.seg button')].map((b) => b.textContent!.trim())).toEqual(['Off', '2', '3', '5']);
    button('3', field()).click();
    await settle();
    const spec = () => (ed as unknown as { toSpec(): GraphSpec }).toSpec();
    expect(spec().train.early_stop).toBe(3);
    expect(text('.f-help', field())).toBe(
      'Stops once the loss on new data has not improved for 3 epochs in a row, and keeps the best epoch’s weights.',
    );
    ed.valFraction.set(0);
    await settle();
    expect(text('.f-help', field())).toBe('Needs the check on new data: early stopping watches the loss there. Switch the check on.');
    button('Off', field()).click();
    await settle();
    expect('early_stop' in spec().train).toBe(false);
    trained('r1', withInput([16], 'blobs'), { early_stop: 2, best_epoch: 5, stopped_epoch: 7 });
    await settle();
    expect(text('.early-note')).toBe(
      'Stopped early, after epoch 7: the loss on new data had not improved for 2 epochs. The weights of epoch 5 were kept.',
    );
    trained('r2', withInput([16], 'blobs'), { early_stop: 2, best_epoch: 9 });
    await settle();
    expect(text('.early-note')).toBe('Early stopping: the loss on new data was lowest after epoch 9; those weights were kept.');
  });

  it('speaks Russian too', async () => {
    trained('r1', withInput([1, 28, 28]), { layers: LAYERS, layers_total: 2, grad_warnings: FADE, early_stop: 2, best_epoch: 2, stopped_epoch: 4 });
    (host.querySelector('.lang-seg button[lang="ru"]') as HTMLButtonElement).click();
    await settle();
    expect(text('.inside-h')).toBe('Внутри модели');
    expect(text('.early-note')).toBe(
      'Остановлено раньше, после эпохи 4: потеря на новых данных не улучшалась 2 эпохи. Оставлены веса эпохи 2.',
    );
    await open();
    expect(texts('.inside-tabs button')).toEqual(['Ошибки', 'Активации', 'Веса']);
    expect(text('.inside-sum')).toBe('25 отложенных строк · верно 76,0 %'); // Stage 38: a Russian decimal comma
    expect(clsRows()[1]).toBe('1 60,0 % путает с 2: 3');
    await tab('Веса');
    expect(text('.inside-box .field .f-label')).toBe('Эпоха · после эпохи 2');
    expect(texts('.wl-rms span')[1]).toBe('типичный градиент 2,8e-3');
    (host.querySelector('.lang-seg button[lang="en"]') as HTMLButtonElement).click();
    await settle();
  });
});

describe('datasets as tables (Stage 27)', () => {
  type Snap = { snapshot(): EditorSnapshot; applySnapshot(s: EditorSnapshot): void; toSpec(): GraphSpec };
  const page = () => ed as unknown as Snap;
  const text = (sel: string, scope: ParentNode = host) => (scope.querySelector(sel)?.textContent ?? '').replace(/\s+/g, ' ').trim();
  const texts = (sel: string, scope: ParentNode = host) =>
    [...scope.querySelectorAll(sel)].map((e) => (e.textContent ?? '').replace(/\s+/g, ' ').trim());
  const sheet = () => host.querySelector('mlc-data-sheet') as HTMLElement;
  /** an element's parts, one space apart (Angular drops the spaces between tags) */
  const parts = (sel: string, scope: ParentNode = host) =>
    [...scope.querySelectorAll(sel)].map((e) => [...e.children].map((c) => (c.textContent ?? '').trim()).filter(Boolean).join(' '));
  const headers = () => texts('.ds-th-name');
  const types = () => texts('.ds-th .ds-type');
  const rows = () => [...host.querySelectorAll('.ds-row')].map((r) => [...r.querySelectorAll('.ds-td')].map((c) => (c.textContent ?? '').trim()));
  const cellEl = (r: number, c: number) => host.querySelectorAll('.ds-row')[r].querySelectorAll<HTMLElement>('.ds-td')[c];
  function setValue(el: Element | null, value: string, ev = 'input'): void {
    (el as HTMLInputElement).value = value;
    el!.dispatchEvent(new Event(ev));
  }
  async function openCustom(): Promise<void> {
    ed.setDataset('custom');
    ed.openData();
    await settle();
  }
  async function paste(csv: string, how = 'Replace the table'): Promise<void> {
    if (!host.querySelector('.ds-paste-ta')) {
      (host.querySelector('.ds-paste-btn') as HTMLButtonElement).click();
      await settle();
    }
    setValue(host.querySelector('.ds-paste-ta'), csv);
    await settle();
    button(how, sheet()).click();
    await settle();
  }
  const PEOPLE = 'name,age,city,joined\nAnna,29,Paris,2023-05-01\nBob,35,Oslo,2022-01-15\nEve,,Paris,2024-02-01\nMax,41,Oslo,2023-11-30\n';
  const IRIS = 'sepal,petal,species\n5.1,1.4,setosa\n7.0,4.7,versicolor\n6.3,6.0,virginica\n4.9,1.4,setosa\n6.4,4.5,versicolor\n';

  it('reads a pasted CSV into typed columns, says what it read and what training cannot take', async () => {
    await openCustom();
    expect(text('.ds-empty')).toBe('No data yet: open a CSV, TSV or JSON file, or paste a table.');
    await paste(PEOPLE);
    expect(headers()).toEqual(['name', 'age', 'city', 'joined']);
    expect(types()).toEqual(['text', 'num', 'cat', 'time']);
    expect(texts('.ds-notice')).toEqual(['Read 4 rows × 4 columns (CSV).']);
    expect(rows()).toEqual([
      ['Anna', '29', 'Paris', '2023-05-01'],
      ['Bob', '35', 'Oslo', '2022-01-15'],
      ['Eve', '', 'Paris', '2024-02-01'],
      ['Max', '41', 'Oslo', '2023-11-30'],
    ]);
    expect(text('.ds-count')).toBe('4 of 4 rows');
    // Stage 28: wired by Stage 9's rule (the last column is the target, text feeds nothing) — and checked
    const WHY = '2 problems to fix before training: «age» has 1 empty cell among the rows that train.';
    expect(text('.ds-train-text')).toBe(WHY);
    expect(host.querySelector('.ds-train')!.classList.contains('bad')).toBe(true);
    ed.onTrain(); // training refuses, saying why
    await settle();
    expect(ed.runError()).toBe(WHY);
    button('Show', sheet()).click(); // the row with the empty cell, marked
    await settle();
    expect(text('.ds-row.flash .ds-td')).toBe('Eve');
    await new Promise((r) => setTimeout(r, 700)); // the live check runs once editing stops
    await settle();
    const asked = api.diagnosed.at(-1)!; // the backend checks the table as wired (and says so with its own codes)
    expect(asked.train.table).toEqual(ed.customTable());
    expect(asked.train.mapping).toEqual({ inputs: [{ column: 'age' }, { column: 'city' }], target: 'joined' });
    expect('custom_rows' in asked.train).toBe(false);
    expect(api.previewed).toHaveLength(0); // nothing to check against the network yet
  });

  it('trains on the table: the features, the class by name; the split row by row; saved with the project', async () => {
    await openCustom();
    await paste(IRIS);
    expect(types()).toEqual(['num', 'num', 'cat']);
    // the example network reads 28×28 pictures: the check offers its Input the two numbers instead
    expect(text('.ds-train-text')).toBe('1 problem to fix before training: The inputs give 2 features, but the Input takes 784.');
    expect(api.previewed).toHaveLength(0);
    button('Show the wiring', sheet()).click();
    await settle();
    button('Set the Input to 2', sheet()).click();
    await settle();
    expect(ed.nodes().find((n) => n.id === 'input_1')!.params['shape']).toEqual([2]);
    expect(ed.canUndo()).toBe(true); // a change of the network: one undo step
    expect(text('.ds-train-text')).toBe('Training takes 5 rows: 2 features → «species» (3 classes: setosa → 0, versicolor → 1, virginica → 2).');
    await new Promise((r) => setTimeout(r, 450)); // the preview follows once the wiring is fine
    await settle();
    const asked = api.previewed.at(-1)!;
    expect(asked.train.table).toEqual(ed.customTable());
    expect(asked.train.mapping).toEqual({ inputs: [{ column: 'sepal' }, { column: 'petal' }], target: 'species' });
    expect(page().toSpec().train.table).toEqual(asked.train.table);
    expect(texts('.dp-facts span')[2]).toBe('3 classes'); // the table's classes, not the network's 10 scores
    button('Table', sheet()).click();
    await settle();
    expect(texts('.ds-row .ds-chip')).toEqual(['training', 'new data', 'training', 'final test', 'training']);
    expect(texts('.ds-sp')).toEqual(['training · 3 · 60%', 'new data · 1 · 20%', 'final test · 1 · 20%']);
    // saved with the project as its table — and opened back from it
    const snap = page().snapshot();
    const file = toProjectFile(snap);
    expect(file.data!.columns).toEqual([
      { name: 'sepal', type: 'number' },
      { name: 'petal', type: 'number' },
      { name: 'species', type: 'category' },
    ]);
    expect(file.data!.rows[1]).toEqual([7, 4.7, 'versicolor']);
    expect('custom_rows' in file.train).toBe(false);
    expect('mapping' in file.train).toBe(false); // the wiring as Stage 9's rule makes it: nothing to keep
    page().applySnapshot({ ...fromProjectFile(JSON.parse(JSON.stringify(file))), table: null });
    await settle();
    expect(ed.customTable()).toBeNull();
    page().applySnapshot(fromProjectFile(JSON.parse(JSON.stringify(file))));
    await settle();
    expect(ed.customTable()).toEqual(file.data);
    expect(page().toSpec().train.mapping).toEqual(asked.train.mapping);
  });

  it('edits cells, adds and deletes rows and columns — and undoes every edit', async () => {
    await openCustom();
    await paste(PEOPLE);
    const before = ed.customTable();
    cellEl(2, 1).dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
    await settle();
    const edit = () => host.querySelector('.ds-edit') as HTMLInputElement;
    expect(document.activeElement).toBe(edit());
    setValue(edit(), 'abc');
    key('Enter', 'Enter', {}, edit());
    await settle();
    expect(edit().classList.contains('bad') && edit().title).toBe('Not a number');
    key('Escape', 'Escape', {}, edit()); // Esc gives the cell up — the window stays
    await settle();
    expect(host.querySelector('.ds-edit')).toBeNull();
    expect(ed.dataModalOpen()).toBe(true);
    cellEl(2, 1).dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
    await settle();
    setValue(edit(), '31,5');
    key('Enter', 'Enter', {}, edit());
    await settle();
    expect(rows()[2]).toEqual(['Eve', '31.5', 'Paris', '2024-02-01']);
    expect(ed.customTable()!.rows[2][1]).toBe(31.5);
    expect(before!.rows[2][1]).toBeNull(); // the table before the edit is kept as it was (undo uses it)
    button('+ Row', sheet()).click();
    await settle();
    expect(rows()).toHaveLength(5);
    const checks = host.querySelectorAll<HTMLInputElement>('.ds-row .ds-check');
    checks[0].click();
    checks[4].click();
    await settle();
    button('Delete 2 rows', sheet()).click();
    await settle();
    expect(rows().map((r) => r[0])).toEqual(['Bob', 'Eve', 'Max']);
    button('+ Column', sheet()).click();
    await settle();
    expect(headers()).toEqual(['name', 'age', 'city', 'joined', 'new column']);
    expect(text('.ds-colpanel b')).toBe('Column «new column»');
    setValue(host.querySelector('.ds-col-name'), 'age', 'change');
    await settle();
    expect(text('.ds-err')).toBe('Another column has this name');
    setValue(host.querySelector('.ds-col-name'), 'score', 'change');
    await settle();
    expect(headers()[4]).toBe('score');
    // a type that does not fit every cell: the cells are kept and counted
    (host.querySelectorAll<HTMLButtonElement>('.ds-th-name')[0]).click();
    await settle();
    setValue(host.querySelector('.ds-col-type'), 'number', 'change');
    await settle();
    expect(types()[0]).toBe('num');
    expect(texts('.ds-notice')).toEqual(['3 cells do not fit the new type: kept as they are and marked.']);
    expect(cellEl(0, 0).classList.contains('odd')).toBe(true);
    button('Delete the column', sheet()).click();
    await settle();
    expect(headers()).toEqual(['age', 'city', 'joined', 'score']);
    for (let i = 0; i < 7; i++) (host.querySelector('.ds-undo') as HTMLButtonElement).click();
    await settle();
    expect(ed.customTable()).toBe(before); // every edit taken back
    (host.querySelector('.ds-redo') as HTMLButtonElement).click();
    await settle();
    expect(ed.customTable()!.rows[2][1]).toBe(31.5);
  });

  it('finds, filters and sorts — empty cells last either way', async () => {
    await openCustom();
    await paste(PEOPLE);
    setValue(host.querySelector('.ds-search'), 'PAR');
    await settle();
    expect(rows().map((r) => r[0])).toEqual(['Anna', 'Eve']);
    expect(text('.ds-count')).toBe('2 of 4 rows');
    setValue(host.querySelector('.ds-search'), '');
    button('+ Filter', sheet()).click();
    await settle();
    setValue(host.querySelector('.ds-f-col'), '1', 'change');
    setValue(host.querySelector('.ds-f-op'), 'gt', 'change');
    await settle();
    setValue(host.querySelector('.ds-f-value'), '30');
    await settle();
    expect(rows().map((r) => r[0])).toEqual(['Bob', 'Max']);
    (host.querySelector('.ds-f-x') as HTMLButtonElement).click();
    await settle();
    const sortAge = () => host.querySelectorAll<HTMLButtonElement>('.ds-sort')[1];
    sortAge().click();
    await settle();
    expect(rows().map((r) => r[0])).toEqual(['Anna', 'Bob', 'Max', 'Eve']);
    expect(sortAge().textContent!.trim()).toBe('▲');
    sortAge().click();
    await settle();
    expect(rows().map((r) => r[0])).toEqual(['Max', 'Bob', 'Anna', 'Eve']);
    sortAge().click();
    await settle();
    expect(rows().map((r) => r[0])).toEqual(['Anna', 'Bob', 'Eve', 'Max']); // as it was
  });

  it('describes every column: counts, a histogram, the class balance, dates from … to', async () => {
    await openCustom();
    await paste(PEOPLE);
    button('Columns', sheet()).click();
    await settle();
    const cards = [...host.querySelectorAll('.ds-card')];
    expect(parts('.ds-card-h')).toEqual(['name text', 'age number', 'city category', 'joined time']);
    expect(texts('.ds-facts span', cards[1]).slice(0, 3)).toEqual(['3 values', '1 empty', '3 different']);
    expect(texts('.ds-range span', cards[1])).toEqual(['29', '41']);
    expect(texts('.ds-facts span', cards[1]).slice(3)).toEqual(['mean 35', 'σ 4.899']);
    expect(cards[1].querySelectorAll('.ds-hist span')).toHaveLength(20);
    expect(parts('.ds-bal', cards[2])).toEqual(['Oslo 2', 'Paris 2']);
    expect(texts('.ds-range span', cards[3])).toEqual(['2022-01-15', '2024-02-01']);
  });

  it('draws only the rows in view: ten thousand rows scroll as smoothly as ten', async () => {
    await openCustom();
    const csv = 'x,y,label\n' + Array.from({ length: 10_000 }, (_, i) => `${i},${(i * 7) % 13},${i % 3}`).join('\n');
    await paste(csv);
    expect(text('.ds-count')).toBe('10,000 of 10,000 rows');
    const drawn = host.querySelectorAll('.ds-row').length;
    expect(drawn).toBeGreaterThan(5);
    expect(drawn).toBeLessThan(40);
    const box = host.querySelector('.ds-scroll') as HTMLElement;
    expect(box.querySelector<HTMLElement>('.ds-inner')!.style.height).toBe(`${34 + 10_000 * 30}px`); // the whole height, for the scrollbar
    Object.defineProperty(box, 'scrollTop', { value: 150_000, configurable: true, writable: true });
    box.dispatchEvent(new Event('scroll'));
    await settle();
    const first = Number(text('.ds-row .ds-num'));
    expect(first).toBeGreaterThan(4980);
    expect(first).toBeLessThanOrEqual(5001);
    expect(host.querySelectorAll('.ds-row').length).toBeLessThan(40);
    expect(rows()[0]).toEqual([(first - 1).toLocaleString('en-US'), String(((first - 1) * 7) % 13), String((first - 1) % 3)]);
  });

  it('shows a built-in dataset a page at a time: pictures, a part, a class, a search — read only', async () => {
    ed.setDataset('mnist');
    ed.openData();
    await settle();
    expect(api.tabled[0]).toEqual({ offset: 0, limit: 100, part: null, label: null, search: '', stats: true });
    expect(headers()).toEqual(['image', 'label']);
    expect(types()).toEqual(['pic', 'cat']);
    expect(text('.ds-count')).toBe('1,000 of 1,000 rows');
    expect(host.querySelectorAll('.ds-row .ds-td.pic canvas').length).toBeGreaterThan(5); // painted straight on a canvas
    expect(host.querySelector('.ds-tools')).toBeNull(); // read only: no tools to edit
    expect(texts('.ds-sp')).toEqual(['training · 800 · 80%', 'new data · 200 · 20%']);
    button('Pictures', sheet()).click();
    await settle();
    expect(host.querySelectorAll('.ds-gcell').length).toBeGreaterThan(5);
    expect(texts('.ds-glabel').slice(0, 3)).toEqual(['0', '1', '2']);
    const box = host.querySelector('.ds-scroll') as HTMLElement;
    Object.defineProperty(box, 'scrollTop', { value: 2_000, configurable: true, writable: true });
    box.dispatchEvent(new Event('scroll'));
    await settle();
    expect(api.tabled.slice(1).map((q) => [q['offset'], q['stats']])).toEqual([[100, false], [200, false]]); // the pages coming into view
    setValue(host.querySelector('.ds-part-pick'), '1', 'change');
    await settle();
    expect(api.tabled.at(-1)).toMatchObject({ offset: 0, part: 1, stats: false });
    expect(text('.ds-count')).toBe('200 of 1,000 rows');
    setValue(host.querySelector('.ds-class-pick'), '7', 'change');
    await settle();
    expect(api.tabled.at(-1)).toMatchObject({ part: 1, label: 7 });
    setValue(host.querySelector('.ds-search'), '3');
    await new Promise((r) => setTimeout(r, 350)); // the backend is asked once typing stops
    await settle();
    expect(api.tabled.at(-1)).toMatchObject({ search: '3', label: 7 });
    button('Columns', sheet()).click();
    await settle();
    const cards = [...host.querySelectorAll('.ds-card')];
    expect(texts('.ds-facts span', cards[0]).slice(0, 2)).toEqual(['1,000 values', 'size 1×28×28']);
    expect(parts('.ds-bal', cards[1]).slice(0, 2)).toEqual(['0 100', '1 100']); // the classes in their order
    expect(parts('.ds-bp tbody tr')[7]).toBe('7 80 20 0');
  });

  it('draws a column over time, and saves the table as CSV or JSON', async () => {
    await openCustom();
    await paste(PEOPLE);
    button('Chart', sheet()).click();
    await settle();
    expect((host.querySelector('.ds-chart-y') as HTMLSelectElement).selectedOptions[0].textContent!.trim()).toBe('age');
    expect((host.querySelector('.ds-chart-x') as HTMLSelectElement).selectedOptions[0].textContent!.trim()).toBe('joined');
    expect(host.querySelector('.ds-plot polyline')!.getAttribute('points')).toBe('0,100 440.7,200 640,0'); // Bob, Anna, Max in time
    expect(texts('.ds-xaxis span')).toEqual(['2022-01-15', '2023-11-30']);
    const saved: { name: string; blob: Blob }[] = [];
    const url = URL as unknown as { createObjectURL?: (b: Blob) => string; revokeObjectURL?: (u: string) => void };
    const keep = { create: url.createObjectURL, revoke: url.revokeObjectURL, click: HTMLAnchorElement.prototype.click };
    let last: Blob | null = null;
    url.createObjectURL = (b: Blob) => ((last = b), 'blob:test');
    url.revokeObjectURL = () => undefined;
    HTMLAnchorElement.prototype.click = function (this: HTMLAnchorElement) {
      saved.push({ name: this.download, blob: last! });
    };
    try {
      button('CSV', sheet()).click();
      button('JSON', sheet()).click();
    } finally {
      url.createObjectURL = keep.create;
      url.revokeObjectURL = keep.revoke;
      HTMLAnchorElement.prototype.click = keep.click;
    }
    expect(saved.map((s) => s.name)).toEqual(['Untitled.csv', 'Untitled.json']);
    expect(await saved[0].blob.text()).toBe(PEOPLE);
    expect(JSON.parse(await saved[1].blob.text())).toEqual(ed.customTable());
  });

  it('speaks Russian', async () => {
    (host.querySelector('.lang-seg button[lang="ru"]') as HTMLButtonElement).click();
    await settle();
    await openCustom();
    await paste(PEOPLE, 'Заменить таблицу');
    expect(texts('.ds-view')).toEqual(['Таблица', 'Связи', 'График', 'Колонки']);
    expect(types()).toEqual(['текст', 'чис', 'кат', 'время']);
    expect(text('.ds-count')).toBe('4 из 4 строк');
    expect(texts('.ds-notice')).toEqual(['Прочитано: 4 строки × 4 колонки (CSV).']);
    expect((host.querySelector('.ds-search') as HTMLInputElement).placeholder).toBe('Найти в таблице…');
    expect(text('.ds-train-text')).toBe('2 проблемы нужно исправить до обучения: В «age» среди строк обучения 1 пустая ячейка.');
  });
});

describe('bigger texts: BPE, documents, top-k and top-p (Stage 29)', () => {
  type Snap = { snapshot(): EditorSnapshot; applySnapshot(s: EditorSnapshot): void; toSpec(): GraphSpec };
  type Remember = { rememberRun(r: unknown, spec: GraphSpec): void };
  const page = () => ed as unknown as Snap;
  const text = (sel: string, scope: ParentNode = host) => (scope.querySelector(sel)?.textContent ?? '').replace(/\s+/g, ' ').trim();
  const STORY = 'Once upon a time a little network read a book, and then it wrote one of its own.\nThe end.';
  const WORDS = STORY.match(/ ?\S+|\s+/g)!; // the fake backend's BPE: words with the space before them
  /** a token as the preview shows it: a line break as ↵ before the break */
  const shown = (t: string) => t.replace(/\n/g, '↵\n');
  /** a small GPT: tokens in, an embedding, scores for every token out */
  async function gpt(): Promise<void> {
    const s = page().snapshot();
    page().applySnapshot({
      ...s,
      nodes: [
        { id: 'in', type: 'Input', x: 40, y: 20, params: { shape: [16] } },
        { id: 'emb', type: 'Embedding', x: 40, y: 120, params: { num_embeddings: 96, embedding_dim: 32 } },
        { id: 'head', type: 'LMHead', x: 40, y: 220, params: { vocab: 96 } },
        { id: 'out', type: 'Output', x: 40, y: 320, params: {} },
      ],
      edges: [{ source: 'in', target: 'emb' }, { source: 'emb', target: 'head' }, { source: 'head', target: 'out' }],
      train: { ...s.train, dataset: 'text', text: STORY },
    });
    await settle();
  }
  async function openText(): Promise<void> {
    ed.openData();
    await settle();
  }
  const pieces = () => [...host.querySelectorAll('.tok-view .tk')].map((e) => e.textContent ?? '');

  it('cuts the text into tokens, coloured: a character each, or BPE words — and fits the vocabulary to the BPE', async () => {
    await gpt();
    await openText();
    expect(pieces()).toEqual(Array.from(STORY).map(shown)); // a character each — a line break shown as ↵
    expect(text('.tok-stats')).toBe(`· ${STORY.length} tokens · 1.0 characters a token`);
    expect(host.querySelector('.fit-vocab')).toBeNull(); // the network scores 96: enough for the characters
    expect(host.querySelectorAll('.tok-view .tk0').length).toBe(Math.ceil(STORY.length / 6)); // the colours cycle
    (host.querySelector('.tok-bpe') as HTMLButtonElement).click();
    await settle();
    expect(api.previewed.at(-1)!.train.tokenizer).toBe('bpe');
    expect(api.previewed.at(-1)!.train.bpe_vocab).toBe(512);
    expect(pieces().slice(0, 4)).toEqual(['Once', ' upon', ' a', ' time']); // words, each with the space before it
    expect(pieces()).toEqual(WORDS.map(shown));
    expect(text('.tok-stats')).toBe(`· ${WORDS.length} tokens · ${(STORY.length / WORDS.length).toFixed(1)} characters a token`);
    expect(text('.text-stats')).toContain('the BPE learned 300 tokens');
    const size = host.querySelector('.bpe-size') as HTMLSelectElement;
    expect([...size.options].map((o) => o.textContent!.trim())).toEqual(['256', '512', '1,024', '2,048', '4,096']);
    size.value = '1024';
    size.dispatchEvent(new Event('change'));
    await settle();
    expect(api.previewed.at(-1)!.train.bpe_vocab).toBe(1024);
    // the BPE learned 300 tokens, the network scores 96: the vocabulary is too large for it — one click fits it
    const fit = host.querySelector('.fit-vocab') as HTMLButtonElement;
    expect(fit.textContent!.trim()).toBe('Fit vocabulary (300)');
    fit.click();
    await settle();
    expect(ed.nodes().find((n) => n.id === 'emb')!.params['num_embeddings']).toBe(300);
    expect(ed.nodes().find((n) => n.id === 'head')!.params['vocab']).toBe(300);
    expect(host.querySelector('.fit-vocab')).toBeNull();
    // the tokenizer is kept with the project, and opened back from it
    const file = toProjectFile(page().snapshot());
    expect([file.train['tokenizer'], file.train['bpe_vocab']]).toEqual(['bpe', 1024]);
    page().applySnapshot({ ...fromProjectFile(JSON.parse(JSON.stringify(file))) });
    await settle();
    expect([ed.tokenizer(), ed.bpeVocab()]).toEqual(['bpe', 1024]);
    expect(page().toSpec().train.tokenizer).toBe('bpe');
  });

  it('opens a PDF or a DOCX: read on the server, its text put in place', async () => {
    await gpt();
    await openText();
    const input = host.querySelector('.text-file input[type=file]') as HTMLInputElement;
    expect(input.accept).toContain('.pdf');
    const pdf = new File([new Uint8Array([37, 80, 68, 70, 45, 49, 46, 55])], 'book.pdf', { type: 'application/pdf' }); // %PDF-1.7
    Object.defineProperty(input, 'files', { value: [pdf], configurable: true });
    input.dispatchEvent(new Event('change'));
    await new Promise((r) => setTimeout(r, 50)); // the file is read, then sent
    await settle();
    expect(api.extracted).toEqual([{ name: 'book.pdf', data: 'JVBERi0xLjc=' }]); // its bytes, as base64
    expect(ed.textData()).toBe('The first page of the book. '.repeat(50));
    expect(text('.text-notice')).toBe('Read from PDF: 12 pages, 1,400 characters.');
    expect(api.previewed.at(-1)!.train.text).toBe(ed.textData()); // and previewed at once
  });

  it('writes with the top k tokens and the top p of the chances', async () => {
    await gpt();
    const spec = page().toSpec();
    const result = { run_id: 'g1', task: 'classification', final_accuracy: 0.6, final_val_accuracy: 0.5, final_loss: 1.2, steps: 10 };
    (ed as unknown as Remember).rememberRun(result, spec);
    ed.trainResult.set(result as never);
    await settle();
    const k = host.querySelector('.gen-topk') as HTMLSelectElement;
    const p = host.querySelector('.gen-topp') as HTMLSelectElement;
    expect([...k.options].map((o) => o.textContent!.trim())).toEqual(['all', '5', '10', '20', '40', '100']);
    expect([...p.options].map((o) => o.textContent!.trim())).toEqual(['all', '0.95', '0.90', '0.80', '0.50']);
    k.value = '20';
    k.dispatchEvent(new Event('change'));
    p.value = '0.9';
    p.dispatchEvent(new Event('change'));
    await settle();
    button('Write', host.querySelector('.gen-box')!).click();
    await settle();
    expect(api.generated.at(-1)).toEqual({ runId: 'g1', topK: 20, topP: 0.9, temperature: 0.8 });
  });

  it('speaks Russian', async () => {
    (host.querySelector('.lang-seg button[lang="ru"]') as HTMLButtonElement).click();
    await settle();
    await gpt();
    await openText();
    expect(text('.tok-pick .f-label')).toBe('Токены');
    expect([text('.tok-char'), text('.tok-bpe')]).toEqual(['символы', 'BPE: слова и части слов']);
    (host.querySelector('.tok-bpe') as HTMLButtonElement).click();
    await settle();
    expect(text('.tok-stats')).toBe(`· ${WORDS.length} токен · по ${(STORY.length / WORDS.length).toFixed(1).replace('.', ',')} симв. на токен`);
    expect(text('.fit-vocab')).toBe('Подогнать словарь (300)');
    expect(text('.text-file')).toBe('Открыть .txt, PDF или DOCX');
    (host.querySelector('.lang-seg button[lang="en"]') as HTMLButtonElement).click();
    await settle();
  });
});

describe('your own activations (Stage 31)', () => {
  type Snap = { snapshot(): EditorSnapshot; applySnapshot(s: EditorSnapshot): void; toSpec(): GraphSpec };
  const page = () => ed as unknown as Snap;
  const text = (sel: string, scope: ParentNode = host) => (scope.querySelector(sel)?.textContent ?? '').replace(/\s+/g, ' ').trim();
  function type(sel: string, value: string): void {
    const el = host.querySelector(sel) as HTMLInputElement;
    el.value = value;
    el.dispatchEvent(new Event('input'));
  }
  const formulaNodes = () => ed.nodes().filter((n) => n.type === 'Formula');

  it('writes a layer of its own: f and its slope drawn, the checks, a mistake at its place, kept among My layers', async () => {
    (host.querySelector('.mine-new') as HTMLButtonElement).click();
    await settle();
    expect(host.querySelector('mlc-formula-editor')).not.toBeNull();
    expect((host.querySelector('.fe-formula') as HTMLInputElement).value).toBe('x * sigmoid(b * x)');
    expect(host.querySelectorAll('.fe-f').length).toBe(1); // f(x) in one piece
    expect(host.querySelectorAll('.fe-df').length).toBe(1);
    expect(text('.fe-ok')).toContain('Nothing to warn about');
    type('.fe-formula', 'a * x + exp(x)');
    await settle();
    expect([...host.querySelectorAll('.fe-c')].map((r) => r.getAttribute('data-coeff'))).toEqual(['a']); // b went, a came
    expect(text('.fe-check')).toContain('It reaches'); // exp(x) explodes
    type('.fe-formula', 'x.__class__');
    await settle();
    expect(text('.fe-where mark')).toBe('.');
    expect(text('.fe-issue')).toContain('«.» cannot be in a formula (at 2)');
    expect((host.querySelector('.fe-apply') as HTMLButtonElement).disabled).toBe(true);
    type('.fe-formula', 'x * eval(x)');
    await settle();
    expect(text('.fe-issue')).toContain('«eval» is not an allowed function (at 5)');
    type('.fe-formula', 'x * sigmoid(b * x)');
    await settle();
    expect([...host.querySelectorAll('.fe-c')].map((r) => r.getAttribute('data-coeff'))).toEqual(['b']); // b back as it was
    const bVal = host.querySelector('.fe-c[data-coeff="b"] .fe-cval') as HTMLInputElement;
    expect(bVal.value).toBe('1');
    bVal.value = '2.5';
    bVal.dispatchEvent(new Event('input'));
    (host.querySelector('.fe-c[data-coeff="b"] .fe-ctrain') as HTMLInputElement).click();
    await settle();
    expect((host.querySelector('.fe-save') as HTMLButtonElement).disabled).toBe(true); // a name first
    type('.fe-name input', 'Swish-β');
    await settle();
    (host.querySelector('.fe-save') as HTMLButtonElement).click();
    await settle();
    expect(host.querySelector('mlc-formula-editor')).toBeNull();
    expect([...host.querySelectorAll('.mine-item .li-name')].map((e) => e.textContent!.trim())).toEqual(['Swish-β']);
    const kept = JSON.parse(localStorage.getItem('mlc.myLayers') ?? '[]');
    expect(kept).toEqual([{ key: 'swish', name: 'Swish-β', description: '', family: 'activation', parent: null,
      formula: 'x * sigmoid(b * x)', coeffs: [{ name: 'b', value: 2.5, trainable: false, min: 0.1, max: 5 }] }]);
    expect(toProjectFile(page().snapshot()).layers?.map((l) => l.key)).toEqual(['swish']); // and with the project
    const before = ed.nodes().length;
    (host.querySelector('.mine-item') as HTMLButtonElement).click();
    await settle();
    expect(ed.nodes().length).toBe(before + 1);
    const n = formulaNodes()[0];
    expect(n.params).toEqual({ name: 'Swish-β', formula: 'x * sigmoid(b * x)', coeffs: [{ name: 'b', value: 2.5, trainable: false, min: 0.1, max: 5 }] });
    expect(text('.node.sel .n-title')).toBe('Swish-β');
    expect(page().toSpec().nodes.find((x) => x.type === 'Formula')!.params['formula']).toBe('x * sigmoid(b * x)');
  });

  it("edits a node's formula — in the inspector or in the editor — as one undo step", async () => {
    (host.querySelector('.mine-new') as HTMLButtonElement).click();
    await settle();
    (host.querySelector('.fe-apply') as HTMLButtonElement).click(); // put into the graph as it is
    await settle();
    const id = formulaNodes()[0].id;
    expect(host.querySelector('.insp-formula')).not.toBeNull();
    expect(text('.insp-coeffs')).toBe('b = 1 (learned)');
    type('.insp-formula', 'x +');
    await settle();
    expect(text('.insp-formula-issue')).toContain('found the end (at 4)');
    type('.insp-formula', 'x * sigmoid(2 * b * x)'); // typed: an undo step of its own once the editor applies
    await settle();
    expect(host.querySelector('.insp-formula-issue')).toBeNull();
    (host.querySelector('.insp-formula-edit') as HTMLButtonElement).click();
    await settle();
    expect(text('.sheet-formula .sheet-h')).toBe('The formula of this layer');
    type('.fe-formula', 'max(x, k * x)');
    await settle();
    (host.querySelector('.fe-apply') as HTMLButtonElement).click();
    await settle();
    const node = () => ed.nodes().find((x) => x.id === id)!;
    expect(node().params['formula']).toBe('max(x, k * x)');
    expect(node().params['coeffs']).toEqual([{ name: 'k', value: 1, trainable: false, min: null, max: null }]);
    key('KeyZ', 'z', { ctrl: true });
    await settle();
    expect(node().params['formula']).toBe('x * sigmoid(2 * b * x)'); // one step back: what was typed before
  });

  it('creates a layer from ReLU: the activation opens as its formula', async () => {
    clickNode('relu_4');
    await settle();
    const from = host.querySelector('.from-this') as HTMLButtonElement;
    expect(from.textContent!.trim()).toBe('Create a layer from ReLU');
    from.click();
    await settle();
    expect((host.querySelector('.fe-formula') as HTMLInputElement).value).toBe('max(x, 0)');
    expect((host.querySelector('.fe-parent') as HTMLSelectElement).value).toBe('ReLU');
    expect(host.querySelectorAll('.fe-c').length).toBe(0);
    (host.querySelector('.fe-cancel') as HTMLButtonElement).click();
    await settle();
    expect(host.querySelector('mlc-formula-editor')).toBeNull();
  });

  it('My layers come with a project, and can be taken out again', async () => {
    const s = page().snapshot();
    const mine = { key: 'gelu-ish', name: 'GELU-ish', description: 'tanh form', family: 'activation', parent: 'GELU',
      formula: 'x * sigmoid(1.702 * x)', coeffs: [] };
    page().applySnapshot({ ...fromProjectFile(JSON.parse(JSON.stringify({ ...toProjectFile(s), layers: [mine] }))) });
    await settle();
    expect([...host.querySelectorAll('.mine-item .li-name')].map((e) => e.textContent!.trim())).toEqual(['GELU-ish']);
    expect(JSON.parse(localStorage.getItem('mlc.myLayers') ?? '[]').map((l: { key: string }) => l.key)).toEqual(['gelu-ish']);
    expect(toProjectFile(page().snapshot()).layers?.map((l) => l.key)).toEqual(['gelu-ish']); // the project keeps them too
    // 23.12: Ctrl+Z cannot bring a layer of the library back, so it is asked first — "no" keeps it
    const keep = window.confirm;
    const asked: string[] = [];
    try {
      window.confirm = (m?: string) => (asked.push(m ?? ''), false);
      (host.querySelector('.mine-del') as HTMLButtonElement).click();
      await settle();
      expect(asked).toEqual(['Remove «GELU-ish» from My layers? The networks that already use it keep it, but the list cannot get it back.']);
      expect(host.querySelectorAll('.mine-item').length).toBe(1);
      window.confirm = (m?: string) => (asked.push(m ?? ''), true);
      (host.querySelector('.mine-del') as HTMLButtonElement).click();
      await settle();
    } finally {
      window.confirm = keep;
    }
    expect(asked.length).toBe(2);
    expect(host.querySelectorAll('.mine-item').length).toBe(0);
    expect(localStorage.getItem('mlc.myLayers')).toBe('[]');
  });

  it('speaks Russian', async () => {
    (host.querySelector('.lang-seg button[lang="ru"]') as HTMLButtonElement).click();
    await settle();
    expect(text('.mine-new .li-name')).toBe('Свой слой…');
    (host.querySelector('.mine-new') as HTMLButtonElement).click();
    await settle();
    expect(text('.sheet-formula .sheet-h')).toBe('Свой слой');
    type('.fe-formula', 'log(x)');
    await settle();
    expect(text('.fe-check')).toContain('Не число или бесконечность при x =');
    type('.fe-formula', '2x');
    await settle();
    expect(text('.fe-issue')).toContain('пишите 2 * x, а не 2x');
    expect(text('.fe-save')).toBe('Сохранить в «Мои слои»');
    (host.querySelector('.lang-seg button[lang="en"]') as HTMLButtonElement).click();
    await settle();
  });
});

describe('price candles (Stage 30)', () => {
  type Snap = { snapshot(): EditorSnapshot; applySnapshot(s: EditorSnapshot): void; toSpec(): GraphSpec };
  type Remember = { rememberRun(r: unknown, spec: GraphSpec): void };
  const page = () => ed as unknown as Snap;
  const text = (sel: string, scope: ParentNode = host) => (scope.querySelector(sel)?.textContent ?? '').replace(/\s+/g, ' ').trim();
  /** 60 hourly candles, as a CSV of an exchange gives them */
  const CANDLES = {
    columns: ['time', 'open', 'high', 'low', 'close', 'volume'].map((name) => ({ name, type: 'number' as const })),
    rows: Array.from({ length: 60 }, (_, k) => {
      const o = 100 + Math.sin(k / 4) * 5;
      const c = o + (k % 2 ? 1.5 : -1.5);
      return [1_704_067_200 + 3600 * k, o, Math.max(o, c) + 0.5, Math.min(o, c) - 0.5, c, 100 + k];
    }),
  };
  /** a small network on candles: a window of 32 × 4 numbers in, a score for down and up out */
  async function onCandles(width = 128): Promise<void> {
    const s = page().snapshot();
    page().applySnapshot({
      ...s,
      nodes: [
        { id: 'in', type: 'Input', x: 40, y: 20, params: { shape: [width] } },
        { id: 'fc', type: 'Linear', x: 40, y: 120, params: { out_features: 2 } },
        { id: 'out', type: 'Output', x: 40, y: 220, params: {} },
      ],
      edges: [{ source: 'in', target: 'fc' }, { source: 'fc', target: 'out' }],
      train: { ...s.train, dataset: 'candles' },
      table: structuredClone(CANDLES),
    });
    await settle();
  }
  async function openCandles(): Promise<void> {
    ed.openData();
    await settle();
  }
  const select = (sel: string) => host.querySelector(sel) as HTMLSelectElement;
  function choose(sel: string, value: string): void {
    const el = select(sel);
    el.value = value;
    el.dispatchEvent(new Event('change'));
  }

  it('reads your table as candles: the columns and the window go to the backend, the chart shows the candles and the split', async () => {
    await onCandles();
    await openCandles();
    const sent = api.previewed.at(-1)!.train;
    expect(sent.dataset).toBe('candles');
    expect(sent.table!.rows.length).toBe(60); // the same table as Your data
    expect(sent.candles).toMatchObject({ lookback: 32, features: ['ret', 'range', 'vol', 'rsi'], period: 14, horizon: 1, target: 'direction' });
    expect(text('.cp-honest')).toContain('not financial advice');
    expect(text('.cp-role[data-role="close"] option')).toBe('found: close');
    expect([text('.cp-fit span'), text('.cp-ok')]).toEqual(['A window: 32 × 4 = 128 numbers (candles × features)', 'the Input fits']);
    expect(text('.cp-facts')).toContain('60 candles');
    expect(text('.cp-facts')).toContain('one every 1 h');
    expect(text('.cp-facts')).toContain('1 gap in time (the longest: 3 candles)');
    expect(host.querySelectorAll('.cp-part').length).toBe(3);
    expect(text('.cp-part.p2')).toMatch(/^test .+ — .+ · down \d+ · up \d+$/);
    expect(text('.cp-warn')).toContain('Gaps in time');
    expect(host.querySelectorAll('.cp-body').length).toBe(60); // every candle in view (120 fit)
    expect(host.querySelectorAll('.cp-body.up').length).toBe(30);
    expect(host.querySelectorAll('.cp-band.b2').length).toBe(1);
    expect(host.querySelectorAll('.cp-band.b3').length).toBe(2); // the windows left out between the parts
    expect(host.querySelectorAll('.cp-lab').length).toBe(49); // every window's label, the left-out ones too
    // the table below is the candles' own: no wiring of Your data, each row with its part
    expect(host.querySelector('.ds-show-wiring')).toBeNull();
    expect([...host.querySelectorAll('.ds-view-btn, .ds-views button')].map((b) => b.textContent!.trim())).not.toContain('Wiring');
    expect(ed.customParts()!.filter((p) => p === 2).length).toBe(api.candlePreview(api.previewed.at(-1)!).test_samples);
    // the window under the pointer: the candles it reads, the candle its label looks at
    const svg = host.querySelector('.cp-plot') as SVGElement;
    Object.defineProperty(svg, 'getBoundingClientRect', { value: () => ({ left: 0, top: 0, width: 600, height: 230, right: 600, bottom: 230 }) });
    svg.dispatchEvent(new MouseEvent('mousemove', { bubbles: true, clientX: 455 })); // candle 45
    await settle();
    expect(text('.cp-hover')).toMatch(/^Window up to .+ → up after 1 candle$/);
    expect(host.querySelector('.cp-window')).not.toBeNull();
    expect(host.querySelector('.cp-target-line')).not.toBeNull();
    svg.dispatchEvent(new MouseEvent('mouseleave'));
    await settle();
    expect(host.querySelector('.cp-window')).toBeNull();
  });

  it('changes the window and the label — the preview follows, and one click fits the Input', async () => {
    await onCandles();
    await openCandles();
    choose('.cp-lookback', '8');
    await new Promise((r) => setTimeout(r, 450)); // the preview waits for the editing to stop
    await settle();
    expect(api.previewed.at(-1)!.train.candles!.lookback).toBe(8);
    expect(text('.cp-fit')).toContain('A window: 8 × 4 = 32 numbers');
    expect(text('.cp-fit')).toContain('the Input takes 128');
    (host.querySelector('.cp-feat[data-feature="ema"]') as HTMLButtonElement).click();
    choose('.cp-threshold', '0.2');
    choose('.cp-horizon', '3');
    await new Promise((r) => setTimeout(r, 450));
    await settle();
    expect(api.previewed.at(-1)!.train.candles).toMatchObject({ features: ['ret', 'range', 'vol', 'rsi', 'ema'], threshold: 0.2, horizon: 3 });
    expect(text('.cp-fit')).toContain('A window: 8 × 5 = 40 numbers');
    expect(text('.cp-fit-out')).toContain('The last layer gives 2 outputs, and this needs 3'); // down, flat, up
    const asked = api.previewed.length;
    (host.querySelector('.cp-fix-seq') as HTMLButtonElement).click();
    await settle();
    expect(ed.nodes().find((n) => n.id === 'in')!.params['shape']).toEqual([8, 5]);
    await new Promise((r) => setTimeout(r, 450)); // the facts are the network's: the preview follows its Input
    await settle();
    expect(api.previewed.length).toBeGreaterThan(asked);
    (host.querySelector('.cp-fix-out') as HTMLButtonElement).click();
    await settle();
    expect(ed.nodes().find((n) => n.id === 'fc')!.params['out_features']).toBe(3);
    (host.querySelector('.cp-ret') as HTMLButtonElement).click();
    await settle();
    expect(host.querySelector('.cp-threshold')).toBeNull(); // a return has no flat, but an error to learn by
    expect([...host.querySelectorAll('.cp-loss button')].map((b) => b.textContent!.trim())).toEqual(['squared (MSE)', 'absolute (MAE)']);
    // the candles are kept with the project, and opened back from it
    const file = toProjectFile(page().snapshot());
    expect(file.train['candles']).toMatchObject({ lookback: 8, horizon: 3, threshold: 0.2, target: 'return' });
    page().applySnapshot({ ...fromProjectFile(JSON.parse(JSON.stringify(file))) });
    await settle();
    expect(ed.candleSettings()).toMatchObject({ lookback: 8, horizon: 3, target: 'return' });
    expect(page().toSpec().train.candles!.target).toBe('return');
    ed.setDataset('blobs');
    expect(page().toSpec().train.candles).toBeUndefined(); // only the candles' own setting
  });

  it('predicts the held-out period after training: right and wrong on the chart, the note, the matrix — Try it stays off', async () => {
    await onCandles();
    await openCandles();
    expect((host.querySelector('.cp-predict') as HTMLButtonElement).disabled).toBe(true); // nothing trained yet
    ed.closeData();
    const spec = page().toSpec();
    const result = { run_id: 'c1', task: 'classification', final_accuracy: 0.7, final_val_accuracy: 0.6, final_loss: 0.6, steps: 10 };
    (ed as unknown as Remember).rememberRun(result, spec);
    ed.trainResult.set(result as never);
    await settle();
    expect(host.querySelector('.try-box')).toBeNull(); // a window of scaled candles is no row to type in
    (host.querySelector('.candle-show') as HTMLButtonElement).click();
    await settle();
    expect(api.candlesAsked.at(-1)!.runId).toBe('c1');
    expect(api.candlesAsked.at(-1)!.spec.train.candles!.lookback).toBe(32);
    const marks = host.querySelectorAll('.cp-mark');
    expect(marks.length).toBe(11); // the test windows in view
    expect(host.querySelectorAll('.cp-mark.right').length).toBe(7);
    expect(text('.cp-note')).toBe('64% right over the test period; always «down» would be right 50% of the time.');
    expect(host.querySelector('.cp-note')!.classList.contains('ok')).toBe(true);
    expect([...host.querySelectorAll('.cp-matrix td')].map((td) => td.textContent!.trim())).toEqual(['4', '2', '2', '3']);
    expect(text('.cp-legend')).toContain('right');
    api.candleVerdict = 'chance'; // a gap within chance is no success: told in yellow, not green
    (host.querySelector('.cp-predict') as HTMLButtonElement).click();
    await settle();
    expect(host.querySelector('.cp-note')!.classList.contains('warn')).toBe(true);
    expect(host.querySelector('.cp-note')!.classList.contains('ok')).toBe(false);
    // a change of the candles makes them speak of other windows: they go
    choose('.cp-horizon', '2');
    await settle();
    expect(host.querySelector('.cp-note')).toBeNull();
  });

  it('speaks Russian', async () => {
    (host.querySelector('.lang-seg button[lang="ru"]') as HTMLButtonElement).click();
    await settle();
    await onCandles();
    await openCandles();
    expect(text('.cp-honest')).toContain('не финансовый совет');
    expect([text('.cp-fit span'), text('.cp-ok')]).toEqual(['Окно: 32 × 4 = 128 чисел (свечи × признаки)', 'вход подходит']);
    expect(text('.cp-facts')).toContain('60 свечей');
    expect(text('.cp-facts')).toContain('по одной каждые 1 ч');
    expect(text('.cp-feat[data-feature="ret"]')).toBe('доходность');
    expect([text('.cp-dir'), text('.cp-ret')]).toEqual(['направление', 'доходность, %']);
    expect(text('.cp-predict')).toBe('Предсказать отложенный период');
    (host.querySelector('.lang-seg button[lang="en"]') as HTMLButtonElement).click();
    await settle();
  });
});

describe('your table wired to the network (Stage 28)', () => {
  type Snap = { snapshot(): EditorSnapshot; applySnapshot(s: EditorSnapshot): void; toSpec(): GraphSpec };
  type Remember = { rememberRun(r: unknown, spec: GraphSpec): void };
  const page = () => ed as unknown as Snap;
  const text = (sel: string, scope: ParentNode = host) => (scope.querySelector(sel)?.textContent ?? '').replace(/\s+/g, ' ').trim();
  const texts = (sel: string, scope: ParentNode = host) =>
    [...scope.querySelectorAll(sel)].map((e) => (e.textContent ?? '').replace(/\s+/g, ' ').trim());
  const sheet = () => host.querySelector('mlc-data-sheet') as HTMLElement;
  function setValue(el: Element | null, value: string, ev = 'input'): void {
    (el as HTMLInputElement).value = value;
    el!.dispatchEvent(new Event(ev));
  }
  async function openWith(csv: string): Promise<void> {
    ed.setDataset('custom');
    ed.openData();
    await settle();
    (host.querySelector('.ds-paste-btn') as HTMLButtonElement).click();
    await settle();
    setValue(host.querySelector('.ds-paste-ta'), csv);
    await settle();
    button('Replace the table', sheet()).click();
    await settle();
    button('Wiring', sheet()).click();
    await settle();
  }
  /** the live check, once editing stops: the Output's shape comes back with it */
  async function checked(): Promise<void> {
    await new Promise((r) => setTimeout(r, 700));
    await settle();
  }
  /** an issue's line: its level, then its words */
  const issues = () => texts('.wr-issue .wr-level').map((lv, i) => `${lv}: ${texts('.wr-issue .wr-text')[i]}`);
  const fixButtons = () => texts('.wr-fix');
  /** a row's parts, one space apart (Angular drops the spaces between tags) */
  const kv = (sel: string) =>
    [...host.querySelectorAll(sel)].map((e) => [...e.children].map((c) => (c.textContent ?? '').trim()).filter(Boolean).join(' '));
  const IRIS = 'sepal,petal,species\n5.1,1.4,setosa\n7.0,4.7,versicolor\n6.3,6.0,virginica\n4.9,1.4,setosa\n6.4,4.5,versicolor\n';
  const PRICES = 'size,city,price\n50,north,150.5\n70,south,210\n65,north,190\n90,south,280\n40,north,120\n80,south,240\n';

  it('wires the columns by dragging them — or with their buttons — and how each becomes numbers', async () => {
    await openWith(IRIS);
    expect(texts('.ds-view')).toEqual(['Table', 'Wiring', 'Chart', 'Columns']);
    expect(text('.wr-input .wr-h')).toBe('Input «input_1» 2 features of 784');
    expect(host.querySelector('.wr-input .wr-width')!.classList.contains('bad')).toBe(true);
    expect(texts('.wr-input .wr-row .wr-name')).toEqual(['sepal', 'petal']);
    expect(text('.wr-target .wr-name')).toBe('species');
    expect(text('.wr-all')).toBe('Every column is wired.');
    expect(text('.wr-what')).toBe('3 classes: setosa → 0, versicolor → 1, virginica → 2');
    // petal dragged off the Input, back among the columns
    const dt = fakeDataTransfer();
    dragEvent(host.querySelectorAll('.wr-input .wr-row')[1], 'dragstart', dt);
    const cols = host.querySelector('.wr-cols')!;
    expect(dragEvent(cols, 'dragover', dt).defaultPrevented).toBe(true); // the zone takes it
    await settle();
    expect(cols.classList.contains('over')).toBe(true);
    dragEvent(cols, 'drop', dt);
    await settle();
    expect(ed.customMapping()).toEqual({ inputs: [{ column: 'sepal' }], target: 'species' });
    expect(texts('.wr-cols .wr-chip .wr-name')).toEqual(['petal']);
    expect(cols.classList.contains('over')).toBe(false);
    // …and dropped on the Input's first row: it goes before it
    const dt2 = fakeDataTransfer();
    dragEvent(host.querySelector('.wr-cols .wr-chip')!, 'dragstart', dt2);
    dragEvent(host.querySelector('.wr-input')!, 'dragover', dt2);
    dragEvent(host.querySelector('.wr-input .wr-row')!, 'drop', dt2);
    await settle();
    expect(ed.customMapping()!.inputs.map((x) => x.column)).toEqual(['petal', 'sepal']);
    // how each becomes numbers: sepal on the z-score, petal through log(1 + x)
    setValue(host.querySelectorAll('.wr-input .wr-scale')[1], 'zscore', 'change');
    await settle();
    const log = host.querySelectorAll<HTMLInputElement>('.wr-input .wr-log input')[0];
    log.checked = true;
    log.dispatchEvent(new Event('change'));
    await settle();
    expect(ed.customMapping()!.inputs).toEqual([{ column: 'petal', log: true }, { column: 'sepal', scale: 'zscore' }]);
    // the buttons: petal made the target (it leaves the Input), then species back as the target
    (host.querySelector('.wr-input .wr-row .wr-out') as HTMLButtonElement).click(); // petal left out
    await settle();
    (host.querySelector('.wr-cols .wr-chip .wr-to-target') as HTMLButtonElement).click(); // petal the target
    await settle();
    expect(ed.customMapping()).toEqual({ inputs: [{ column: 'sepal', scale: 'zscore' }], target: 'petal' });
    expect(text('.wr-what')).toBe('a number to predict — regression'); // a number: the task follows the target
    expect(texts('.wr-cols .wr-chip .wr-name')).toEqual(['species']);
    (host.querySelector('.wr-cols .wr-chip .wr-to-target') as HTMLButtonElement).click(); // species again
    await settle();
    (host.querySelector('.wr-cols .wr-chip .wr-to-input') as HTMLButtonElement).click(); // petal to the Input
    await settle();
    expect(ed.customMapping()).toEqual({ inputs: [{ column: 'sepal', scale: 'zscore' }, { column: 'petal' }], target: 'species' });
    // renamed in the table, a column stays wired
    button('Table', sheet()).click();
    await settle();
    (host.querySelectorAll<HTMLButtonElement>('.ds-th-name')[1]).click();
    await settle();
    setValue(host.querySelector('.ds-col-name'), 'petal_cm', 'change');
    await settle();
    expect(ed.customMapping()!.inputs.map((x) => x.column)).toEqual(['sepal', 'petal_cm']);
    // the wiring is kept with the project, and opened back from it
    const file = toProjectFile(page().snapshot());
    expect(file.train['mapping']).toEqual(ed.customMapping());
    page().applySnapshot({ ...fromProjectFile(JSON.parse(JSON.stringify(file))) });
    await settle();
    expect(ed.customMapping()).toEqual(file.train['mapping']);
    expect(page().toSpec().train.mapping).toEqual(file.train['mapping']);
  });

  it('a new table starts the wiring over — unless it has the wired columns', async () => {
    await openWith(IRIS);
    (host.querySelector('.wr-input .wr-row .wr-out') as HTMLButtonElement).click(); // sepal left out
    await settle();
    expect(ed.customMapping()).toEqual({ inputs: [{ column: 'petal' }], target: 'species' });
    async function replace(csv: string): Promise<void> {
      (host.querySelector('.ds-paste-btn') as HTMLButtonElement).click();
      await settle();
      setValue(host.querySelector('.ds-paste-ta'), csv);
      await settle();
      button('Replace the table', sheet()).click();
      await settle();
    }
    await replace(IRIS + '5.0,1.5,setosa\n'); // the same columns, one more row: the wiring stays
    expect(ed.customMapping()).toEqual({ inputs: [{ column: 'petal' }], target: 'species' });
    await replace(PRICES); // other columns: Stage 9's rule again, nothing named that is gone
    expect(ed.customMapping()).toBeNull();
    expect(texts('.wr-input .wr-row .wr-name')).toEqual(['size', 'city']);
    expect(text('.wr-target .wr-name')).toBe('price');
    // 23.12: a category's "How" offers each way once (Auto is the same one-hot, so it is not listed)
    expect(texts('.wr-input .wr-encode option')).toEqual(['one-hot', 'a number']);
    expect(issues().filter((i) => i.includes('no such column'))).toEqual([]);
  });

  it('checks the wiring: errors, warnings and notes, each fixed with one click — the network too', async () => {
    await openWith('a,copy,one,big,y\n1,1,7,1000,no\n2,2,7,5000,yes\n3,3,7,2000,no\n4,4,7,,yes\n');
    await checked();
    expect(issues()).toEqual([
      'error: «big» has 1 empty cell among the rows that train.',
      'error: The inputs give 4 features, but the Input takes 784.',
      'warning: «one» holds one value only: it tells the network nothing.',
      'warning: «copy» repeats «a» cell by cell.',
      'warning: The numbers’ scales differ 1,155 times: without scaling, training learns poorly.',
      'note: Class «no» has only 2 rows: the validation and test parts may get none.',
      'note: Class «yes» has only 2 rows: the validation and test parts may get none.',
    ]);
    expect(fixButtons()).toEqual([
      'Fill with the mean', 'Drop those rows', 'Set the Input to 4', 'Take «one» off', 'Take «copy» off', 'Scale every number (z-score)',
    ]);
    ed.onTrain(); // training refuses while there are errors
    await settle();
    expect(ed.runError()).toBe('2 problems to fix before training: «big» has 1 empty cell among the rows that train.');
    button('Fill with the mean', sheet()).click();
    await settle();
    button('Take «one» off', sheet()).click();
    await settle();
    button('Take «copy» off', sheet()).click();
    await settle();
    button('Scale every number (z-score)', sheet()).click();
    await settle();
    expect(ed.customMapping()).toEqual({
      inputs: [{ column: 'a', scale: 'zscore' }, { column: 'big', fill: 'mean', scale: 'zscore' }],
      target: 'y',
    });
    expect(issues()).toEqual([
      'error: The inputs give 2 features, but the Input takes 784.',
      'note: Class «no» has only 2 rows: the validation and test parts may get none.',
      'note: Class «yes» has only 2 rows: the validation and test parts may get none.',
    ]);
    button('Set the Input to 2', sheet()).click();
    await settle();
    expect(ed.nodes().find((n) => n.id === 'input_1')!.params['shape']).toEqual([2]);
    expect(host.querySelectorAll('.wr-issue.error')).toHaveLength(0);
    expect(text('.ds-train-text')).toBe('Training takes 4 rows: 2 features → «y» (2 classes: no → 0, yes → 1).');
    ed.undo(); // the network's change is undone like any other edit
    await settle();
    expect(ed.nodes().find((n) => n.id === 'input_1')!.params['shape']).toEqual([1, 28, 28]);
    // an empty cell again: this time its row leaves training
    setValue(host.querySelectorAll('.wr-input .wr-fill')[1], 'none', 'change'); // big's empty cell is an error again…
    await settle();
    button('Drop those rows', sheet()).click(); // …and its row leaves training
    await settle();
    expect(issues()).toContain('note: 1 row does not train: no target, or an empty cell in a column whose rows are dropped.');
  });

  it('tells the classes the network cannot score, and gives its last layer one each', async () => {
    const many = 'x,label\n' + Array.from({ length: 24 }, (_, i) => `${i},c${i % 12}`).join('\n');
    await openWith(many);
    button('Set the Input to 1', sheet()).click();
    await settle();
    await checked();
    expect(issues()[0]).toBe('error: The target has 12 classes, but the network gives 10 scores.');
    button('Give the last layer 12 outputs', sheet()).click();
    await settle();
    expect(ed.nodes().find((n) => n.id === 'linear_5')!.params['out_features']).toBe(12);
    await checked();
    expect(host.querySelectorAll('.wr-issue.error')).toHaveLength(0);
  });

  it('predicts a number: one output, R² and the average error, Try it with a row of the table', async () => {
    await openWith(PRICES);
    expect(text('.wr-what')).toBe('a number to predict — regression');
    expect(texts('.wr-loss option')).toEqual(['squared (MSE)', 'absolute (MAE)']); // the error to learn by
    button('Set the Input to 3', sheet()).click();
    await settle();
    await checked();
    expect(issues()[0]).toBe('error: A number to predict needs one output, but the network gives 10.');
    button('Give the last layer 1 output', sheet()).click();
    await settle();
    expect(ed.nodes().find((n) => n.id === 'linear_5')!.params['out_features']).toBe(1);
    await checked();
    expect(text('.ds-train-text')).toBe('Training takes 6 rows: 3 features → «price» (a number to predict — regression).');
    await new Promise((r) => setTimeout(r, 450)); // the preview follows the live check once the wiring is fine
    await settle();
    expect(texts('.dp-facts span')[2]).toBe('a number to predict — regression');
    setValue(host.querySelector('.wr-loss'), 'mae', 'change');
    await settle();
    expect(ed.customMapping()!.loss).toBe('mae');
    ed.closeData();
    await settle();
    // trained: R² on the new rows, the average error in the target's units
    const spec = page().toSpec();
    expect(spec.train.mapping!.target).toBe('price');
    const result = {
      run_id: 'r1', task: 'regression', metric: 'r2', final_accuracy: 0.97, final_val_accuracy: 0.912, final_loss: 0.05, final_val_loss: 0.1,
      final_mae: 4.25, final_val_mae: 9.125, fit: 'generalises', steps: 12, train_samples: 4, val_samples: 1, test_samples: 1,
    };
    (ed as unknown as Remember).rememberRun(result, spec);
    ed.trainResult.set(result as never);
    await settle();
    expect(kv('.r2-main')).toEqual(['R² on new data 0.912']);
    expect(kv('.r2-mae')).toEqual(['Off by on average, new / training 9.125 / 4.25']);
    expect(text('.node .b-result')).toBe('R² 0.91');
    expect(host.querySelector('.node .b-result')!.getAttribute('title')).toBe('R² 0.912; off by 9.125 on average');
    // Try it: one value per input column, as in the table
    expect(text('label[for="try-row"]')).toBe('One value per input column, as in the table, separated by “;”: size, city');
    const input = host.querySelector('#try-row') as HTMLInputElement;
    expect(input.placeholder).toBe('50; north');
    api.values['r1'] = 181.2549;
    input.value = '60; south';
    input.dispatchEvent(new Event('input'));
    await settle();
    (host.querySelector('.try-row .btn') as HTMLButtonElement).click();
    await settle();
    expect(api.predicted.at(-1)!.row).toEqual(['60', 'south']);
    expect(text('.try-value')).toBe('The network predicts: price ≈ 181.3');
    expect(host.querySelector('.try-bar')).toBeNull();
    expect(host.querySelector('.inside-box')).toBeNull(); // no classes to mix up: no Mistakes, no Activations
    // the final test: R² on the test rows
    ed.testResult.set({ run_id: 'r1', metric: 'r2', accuracy: 0.881, val_accuracy: 0.912, mae: 10.5, loss: 0.2, samples: 1 } as never);
    await settle();
    expect(kv('.final-test .kv')).toEqual(['R² on the test rows 0.881', 'R² on validation 0.912', 'Off by on average, test rows 10.5']);
  });

  it('speaks Russian', async () => {
    (host.querySelector('.lang-seg button[lang="ru"]') as HTMLButtonElement).click();
    await settle();
    ed.setDataset('custom');
    ed.openData();
    await settle();
    (host.querySelector('.ds-paste-btn') as HTMLButtonElement).click();
    await settle();
    setValue(host.querySelector('.ds-paste-ta'), PRICES);
    await settle();
    button('Заменить таблицу', sheet()).click();
    await settle();
    button('Связи', sheet()).click();
    await settle();
    expect(text('.wr-cols .wr-h')).toBe('Колонки таблицы');
    expect(text('.wr-input .wr-h')).toBe('Вход «input_1» 3 признака из 784');
    expect(text('.wr-target .wr-h')).toBe('Цель');
    expect(text('.wr-what')).toBe('число для предсказания — регрессия');
    expect(issues()[0]).toBe('ошибка: Входы дают 3 признака, а Input принимает 784.');
    expect(fixButtons()[0]).toBe('Задать Input 3');
    expect(text('.ds-train-text')).toBe('1 проблему нужно исправить до обучения: Входы дают 3 признака, а Input принимает 784.');
    (host.querySelector('.lang-seg button[lang="en"]') as HTMLButtonElement).click();
    await settle();
  });
});


describe('optimizers and hint cards (Stage 31 addition)', () => {
  type Snap = { snapshot(): EditorSnapshot; applySnapshot(s: EditorSnapshot): void; toSpec(): GraphSpec };
  const page = () => ed as unknown as Snap;
  const text = (sel: string, scope: ParentNode = host) => (scope.querySelector(sel)?.textContent ?? '').replace(/\s+/g, ' ').trim();
  const texts = (sel: string, scope: ParentNode = host) =>
    [...scope.querySelectorAll(sel)].map((e) => (e.textContent ?? '').replace(/\s+/g, ' ').trim());
  const field = (label: string) =>
    [...host.querySelectorAll('.field')].find((f) => f.querySelector('.f-label')?.textContent?.trim() === label) as HTMLElement | undefined;
  const optItem = (name: string) =>
    [...host.querySelectorAll<HTMLButtonElement>('.opt-item')].find((b) => b.querySelector('.oi-name')!.textContent!.trim() === name)!;
  async function pick(name: string): Promise<void> {
    if (!host.querySelector('.opt-list')) {
      (host.querySelector('.opt-pick') as HTMLButtonElement).click();
      await settle();
    }
    optItem(name).click();
    await settle();
  }

  it('picks the optimizer from every one by family, shows its card on hover, sends it and keeps it with the project', async () => {
    ed.hintDelay = 0;
    const opt = field('Optimizer')!;
    expect(text('.op-name', opt)).toBe('Adam'); // the backend's default, before anything is chosen
    expect(text('.f-help', opt)).toBe('adam summary More about it');
    expect(host.querySelector('.opt-lr')).toBeNull(); // the default 0.01 is ten times Adam's 0.001: no advice
    (opt.querySelector('.opt-pick') as HTMLButtonElement).click();
    await settle();
    expect(texts('.opt-fam')).toEqual(['The Adam family', 'SGD and momentum', 'Adaptive steps', 'All the rows at once']);
    expect(texts('.opt-item .oi-name')).toEqual(['Adam', 'AdamW', 'SGD', 'Adadelta', 'L-BFGS']);
    expect(texts('.opt-item .oi-lr')).toEqual(['0.001', '0.001', '0.05', '1', '1']);
    expect(optItem('Adam').getAttribute('aria-selected')).toBe('true');
    optItem('AdamW').dispatchEvent(new MouseEvent('mouseenter'));
    await settle();
    expect(text('.hint-card .hc-title')).toBe('AdamW');
    expect(text('.hint-card .hc-sub')).toBe('torch.optim.AdamW');
    expect(texts('.hint-card .hc-label')).toEqual(['Strengths', 'When to take it', 'Watch out', 'Usual learning rate']);
    expect(texts('.hint-card .hc-text')).toEqual(['adamw summary', 'adamw pros', 'adamw best', 'adamw watch', '0.001']);
    expect(text('.hint-card .hc-foot')).toBe('Click to train with it');
    optItem('AdamW').dispatchEvent(new MouseEvent('mouseleave'));
    await settle();
    expect(host.querySelector('.hint-card')).toBeNull();
    optItem('AdamW').click();
    await settle();
    expect(host.querySelector('.opt-list')).toBeNull();
    expect(text('.op-name')).toBe('AdamW');
    expect(page().toSpec().train.optimizer).toBe('adamw');
    expect('weight_decay' in page().toSpec().train).toBe(false); // AdamW's own 0.01
    const decay = () => field('Weight decay')!;
    expect(text('.seg button.on', decay())).toBe('0.01');
    expect(button('0.01', decay()).title).toBe("0.01 — this optimizer's own");
    button('0.1', decay()).click();
    await settle();
    expect(page().toSpec().train.weight_decay).toBe(0.1);
    ed.setWeightDecay(0.0000217); // a value outside the choices (one the Hybrids search found): every digit, not a rounded 0
    await settle();
    expect([text('.seg button.on', decay()), host.querySelector('.decay-own')?.getAttribute('title')]).toEqual(['0.0000217', '0.0000217']);
    button('0', decay()).click();
    await settle();
    expect(host.querySelector('.decay-own')).toBeNull();
    expect(page().toSpec().train.weight_decay).toBe(0); // a 0 is said, AdamW would take 0.01 otherwise
    const file = toProjectFile(page().snapshot());
    expect([file.train.optimizer, file.train.weight_decay]).toEqual(['adamw', 0]);
    // the chosen one's full card in the panel, without hovering (a touch screen)
    button('More about it', field('Optimizer')!).click();
    await settle();
    expect(texts('.opt-more .doc-line')).toEqual(['Strengths. adamw pros', 'When to take it. adamw best', 'Watch out. adamw watch']);
    // L-BFGS: no weight decay; its usual rate is 1, far from 0.01 — one click sets it
    await pick('L-BFGS');
    expect(field('Weight decay')).toBeUndefined();
    expect('weight_decay' in page().toSpec().train).toBe(false); // the decay goes back to the new one's own
    expect(text('.opt-lr')).toBe('It usually starts well at a learning rate of 1. Set 1');
    (host.querySelector('.opt-set-lr') as HTMLButtonElement).click();
    await settle();
    expect(ed.lr()).toBe(1);
    expect(host.querySelector('.opt-lr')).toBeNull();
    // a project names its optimizer: it opens with it
    page().applySnapshot(fromProjectFile(JSON.parse(JSON.stringify({ ...file, train: { ...file.train, optimizer: 'sgd', weight_decay: 0.05 } }))));
    await settle();
    expect(text('.op-name')).toBe('SGD');
    expect(text('.seg button.on', decay())).toBe('0.05');
    expect(page().toSpec().train.weight_decay).toBe(0.05);
  });

  it('checks the graph again when the optimizer changes, and tells a refusal before training with its fix', async () => {
    const ISSUE = {
      code: 'optimizer_full_loss', severity: 'error', category: 'training', title: 'L-BFGS cannot train a generative network',
      message: 'it needs the same loss at every evaluation', why: '', todo: '', terms: {}, node_id: null, edge: null, inner: null,
      param: null, fixes: [{ label: 'Train with AdamW', ops: [{ op: 'set_train', name: 'optimizer', value: 'adamw' }] }],
    };
    api.trainIssue = (spec) => (spec.train?.optimizer === 'lbfgs' ? ISSUE : null);
    await new Promise((r) => setTimeout(r, 520));
    await pick('L-BFGS');
    await new Promise((r) => setTimeout(r, 520)); // the live check runs after a pause
    await settle();
    expect(api.diagnosed.at(-1)!.train.optimizer).toBe('lbfgs'); // asked again with the new optimizer
    expect(text('.train-issue')).toBe('L-BFGS cannot train a generative network. it needs the same loss at every evaluation');
    button('Train with AdamW').click();
    await settle();
    expect(text('.op-name')).toBe('AdamW');
    await new Promise((r) => setTimeout(r, 520));
    await settle();
    expect(host.querySelector('.train-issue')).toBeNull();
    // a project with L-BFGS and a weight decay: the fix chooses AdamW as a click does — its own decay
    const file = toProjectFile(page().snapshot());
    page().applySnapshot(fromProjectFile(JSON.parse(JSON.stringify({ ...file, train: { ...file.train, optimizer: 'lbfgs', weight_decay: 0.05 } }))));
    await new Promise((r) => setTimeout(r, 520));
    await settle();
    button('Train with AdamW').click();
    await settle();
    expect(page().toSpec().train.optimizer).toBe('adamw');
    expect('weight_decay' in page().toSpec().train).toBe(false);
  });

  it('shows a layer\'s card on hover in the palette, after a rest, at once for the keyboard, and in the inspector', async () => {
    ed.hintDelay = 0;
    const item = paletteItem('Linear');
    expect(item.getAttribute('title')).toBeNull(); // the card instead of the browser's title
    item.dispatchEvent(new MouseEvent('mouseenter'));
    await settle();
    expect(text('.hint-card .hc-title')).toBe('Linear');
    expect(text('.hint-card .hc-sub')).toBe('Dense');
    expect(texts('.hint-card .hc-label')).toEqual(['Strengths', 'When to take it']);
    expect(texts('.hint-card .hc-text')).toEqual(['Linear — a test layer', 'Linear pros', 'Linear use']);
    expect(text('.hint-card .hc-foot')).toBe('Click to add it, or drag it onto the canvas');
    const card = host.querySelector('.hint-card') as HTMLElement;
    expect(card.getAttribute('role')).toBe('tooltip');
    expect(card.style.left).toMatch(/px$/);
    item.dispatchEvent(new MouseEvent('mouseleave'));
    await settle();
    expect(host.querySelector('.hint-card')).toBeNull();
    // a layer without hints shows what it has
    paletteItem('Dropout').dispatchEvent(new MouseEvent('mouseenter'));
    await settle();
    expect(texts('.hint-card .hc-text')).toEqual(['Dropout — a test layer']);
    paletteItem('Dropout').dispatchEvent(new MouseEvent('mouseleave'));
    // with a delay the card waits for the pointer to rest, and a quick pass shows none
    ed.hintDelay = 40;
    item.dispatchEvent(new MouseEvent('mouseenter'));
    await settle();
    expect(host.querySelector('.hint-card')).toBeNull();
    item.dispatchEvent(new MouseEvent('mouseleave'));
    await new Promise((r) => setTimeout(r, 60));
    await settle();
    expect(host.querySelector('.hint-card')).toBeNull();
    item.dispatchEvent(new MouseEvent('mouseenter'));
    await new Promise((r) => setTimeout(r, 60));
    await settle();
    expect(text('.hint-card .hc-title')).toBe('Linear');
    const before = ed.nodes().length;
    item.click(); // adding it puts the card away
    await settle();
    expect(ed.nodes().length).toBe(before + 1);
    expect(host.querySelector('.hint-card')).toBeNull();
    item.dispatchEvent(new FocusEvent('focus')); // the keyboard: at once
    await settle();
    expect(text('.hint-card .hc-title')).toBe('Linear');
    item.dispatchEvent(new FocusEvent('blur'));
    await settle();
    expect(host.querySelector('.hint-card')).toBeNull();
    // one of My layers: its formula and description
    ed.hintDelay = 0;
    ed.myLibrary.set([{ key: 'swish', name: 'Swish-β', description: 'a smooth ReLU', family: 'activation', parent: 'SiLU',
      formula: 'x * sigmoid(b * x)', coeffs: [{ name: 'b', value: 1, trainable: true, min: 0.1, max: 5 }] }]);
    await settle();
    const mine = host.querySelector('.mine-item') as HTMLButtonElement;
    expect(mine.getAttribute('title')).toBeNull();
    mine.dispatchEvent(new MouseEvent('mouseenter'));
    await settle();
    expect([text('.hint-card .hc-title'), text('.hint-card .hc-sub')]).toEqual(['Swish-β', 'One of My layers']);
    expect(texts('.hint-card .hc-text')).toEqual(['f(x) = x * sigmoid(b * x)', 'a smooth ReLU']);
    mine.dispatchEvent(new MouseEvent('mouseleave'));
    await settle();
    // the inspector: the strengths and when to take it, under what the layer does
    (host.querySelector('.insp-head button[title="What does this layer do?"]') as HTMLButtonElement).click();
    await settle();
    expect(texts('.doc .doc-line')).toEqual(['Strengths. Linear pros', 'When to take it. Linear use']);
  });

  it('says it in Russian: the families, the card, the decay — and asks the backend for the optimizers again', async () => {
    ed.hintDelay = 0;
    const calls = api.optimizerCalls;
    (host.querySelector('.lang-seg button[lang="ru"]') as HTMLButtonElement).click();
    await settle();
    expect(api.optimizerCalls).toBe(calls + 1); // their texts in the new language
    expect(field('Оптимизатор')).toBeTruthy();
    (host.querySelector('.opt-pick') as HTMLButtonElement).click();
    await settle();
    expect(texts('.opt-fam')).toEqual(['Семейство Adam', 'SGD и импульс', 'Адаптивный шаг', 'Все строки сразу']);
    expect(texts('.opt-item .oi-lr')).toEqual(['0,001', '0,001', '0,05', '1', '1']);
    optItem('AdamW').dispatchEvent(new MouseEvent('mouseenter'));
    await settle();
    expect(texts('.hint-card .hc-label')).toEqual(['Плюсы', 'Когда брать', 'На что смотреть', 'Обычная скорость обучения']);
    expect(text('.hint-card .hc-foot')).toBe('Щелчок — учить с ним');
    optItem('AdamW').click();
    await settle();
    expect(text('.seg button.on', field('Затухание весов')!)).toBe('0,01');
    paletteItem('Linear').dispatchEvent(new MouseEvent('mouseenter'));
    await settle();
    expect(text('.hint-card .hc-foot')).toBe('Щелчок — добавить, или перетащите на холст');
    paletteItem('Linear').dispatchEvent(new MouseEvent('mouseleave'));
    (host.querySelector('.lang-seg button[lang="en"]') as HTMLButtonElement).click();
    await settle();
  });
});


describe('your own gradients, layers with weights, a chain as a layer of yours (Stage 32)', () => {
  type Snap = { snapshot(): EditorSnapshot; applySnapshot(s: EditorSnapshot): void; toSpec(): GraphSpec };
  const page = () => ed as unknown as Snap;
  const text = (sel: string, scope: ParentNode = host) => (scope.querySelector(sel)?.textContent ?? '').replace(/\s+/g, ' ').trim();
  const texts = (sel: string, scope: ParentNode = host) =>
    [...scope.querySelectorAll(sel)].map((e) => (e.textContent ?? '').replace(/\s+/g, ' ').trim());
  function type(sel: string, value: string, ev = 'input'): void {
    const el = host.querySelector(sel) as HTMLInputElement;
    el.value = value;
    el.dispatchEvent(new Event(ev));
  }
  function choose(sel: string, value: string, scope: ParentNode = host): void {
    const el = scope.querySelector(sel) as HTMLSelectElement;
    el.value = value;
    el.dispatchEvent(new Event('change'));
  }
  const kept = () => JSON.parse(localStorage.getItem('mlc.myLayers') ?? '[]') as Record<string, unknown>[];
  async function newLayer(): Promise<void> {
    (host.querySelector('.mine-new') as HTMLButtonElement).click();
    await settle();
  }

  it('a slope of its own: ready-made or written, drawn beside the true one, compared, kept and given to the node', async () => {
    await newLayer();
    type('.fe-formula', 'step(x)');
    await settle();
    expect(host.querySelectorAll('.fe-s').length).toBe(0);
    expect(text('.fe-check')).toContain('slope is zero on 100%'); // the step alone is dead
    choose('.fe-gpreset', 'fast');
    await settle();
    expect((host.querySelector('.fe-grad') as HTMLInputElement).value).toBe('1 / (1 + abs(k * x))^2');
    expect((host.querySelector('.fe-c[data-coeff="k"] .fe-cval') as HTMLInputElement).value).toBe('4');
    expect(host.querySelectorAll('.fe-s').length).toBe(1); // its own slope, drawn
    expect(texts('.fe-key')).toEqual(['f(x)', "slope f'(x)", 's(x): its own slope']);
    expect(text('.fe-compare')).toBe('Between x = -10 and 10 the true slope is zero on 100% of x, your own on 0%.');
    expect(host.querySelector('.fe-check')).toBeNull(); // not dead with its own slope
    type('.fe-grad', '2x');
    await settle();
    expect(host.querySelector('.fe-grad')!.classList.contains('bad')).toBe(true);
    expect(host.querySelector('.fe-formula')!.classList.contains('bad')).toBe(false);
    expect(text('.fe-where')).toBe('2x');
    expect(text('.fe-where mark')).toBe('x');
    expect((host.querySelector('.fe-apply') as HTMLButtonElement).disabled).toBe(true);
    type('.fe-grad', '1 / (1 + abs(k * x))^2');
    type('.fe-name input', 'Spike');
    await settle();
    (host.querySelector('.fe-save') as HTMLButtonElement).click();
    await settle();
    expect(kept()[0]).toMatchObject({ name: 'Spike', formula: 'step(x)', grad: '1 / (1 + abs(k * x))^2' });
    ed.hintDelay = 0;
    const mine = host.querySelector('.mine-item') as HTMLButtonElement;
    mine.dispatchEvent(new MouseEvent('mouseenter'));
    await settle();
    expect(texts('.hint-card .hc-text')).toEqual(['f(x) = step(x)', "f'(x) := 1 / (1 + abs(k * x))^2"]);
    mine.dispatchEvent(new MouseEvent('mouseleave'));
    mine.click();
    await settle();
    const node = ed.nodes().find((n) => n.type === 'Formula')!;
    expect(node.params['grad']).toBe('1 / (1 + abs(k * x))^2');
    expect(page().toSpec().nodes.find((n) => n.type === 'Formula')!.params['grad']).toBe('1 / (1 + abs(k * x))^2');
    // the inspector: the slope's mistake under the slope's field, not under the formula's
    const field = (label: string) =>
      [...host.querySelectorAll('.field')].find((f) => f.querySelector('.f-label')?.textContent?.trim() === label) as HTMLElement;
    const gradInput = field('Slope of its own').querySelector('input') as HTMLInputElement;
    gradInput.value = 'k *';
    gradInput.dispatchEvent(new Event('input'));
    await settle();
    expect(field('Slope of its own').querySelector('.insp-formula-issue')).not.toBeNull();
    expect(field('formula').querySelector('.insp-formula-issue')).toBeNull(); // (the test catalogue labels it by name)
    expect(field('Slope of its own').querySelector('.insp-formula-edit')).toBeNull(); // the editor's button sits under f(x)
  });

  it('a layer with weights: ready-made, its sizes instead of a plot, sizes that do not fit, a coefficient made a weight', async () => {
    await newLayer();
    choose('.fe-wpreset', 'linear');
    await settle();
    expect((host.querySelector('.fe-formula') as HTMLInputElement).value).toBe('relu(W @ x + b)');
    expect([...host.querySelectorAll('.fe-w')].map((w) => w.getAttribute('data-weight'))).toEqual(['W', 'b']);
    expect((host.querySelector('.fe-outnum') as HTMLInputElement).value).toBe('16');
    expect(host.querySelector('.fe-plot')).toBeNull(); // no f(x) to draw
    expect(host.querySelector('.fe-grad')).toBeNull(); // nor a slope of its own
    expect(texts('.fe-size')).toEqual(['W: 16 × 8', 'b: 16']);
    expect(text('.fe-outis')).toBe('Output: 16 features (from 8 at the input)');
    expect(text('.fe-numbers')).toBe('144 numbers in the weights');
    // the first size of W: a number, 9 — W @ x gives 9 features, b has 16
    const w = host.querySelector('.fe-w[data-weight="W"]')!;
    choose('.fe-wdim', 'n', w);
    await settle();
    const num = host.querySelector('.fe-w[data-weight="W"] .fe-wnum') as HTMLInputElement;
    num.value = '9';
    num.dispatchEvent(new Event('change'));
    await settle();
    expect(text('.fe-issue')).toBe('The sizes do not fit: 9 features and 16 features combine number by number only when they agree');
    expect((host.querySelector('.fe-apply') as HTMLButtonElement).disabled).toBe(true);
    choose('.fe-wdim', 'out', host.querySelector('.fe-w[data-weight="W"]')!);
    await settle();
    expect(host.querySelector('.fe-issue')).toBeNull();
    // a coefficient made a weight (a matrix out × in): a matrix times a vector, number by number, does not fit
    type('.fe-formula', 'relu(W @ x + b) * c');
    await settle();
    expect([...host.querySelectorAll('.fe-c')].map((r) => r.getAttribute('data-coeff'))).toEqual(['c']);
    (host.querySelector('.fe-c[data-coeff="c"] .fe-toweight') as HTMLButtonElement).click();
    await settle();
    expect(host.querySelectorAll('.fe-c').length).toBe(0);
    expect(text('.fe-issue')).toContain('A matrix only multiplies a vector, with @');
    (host.querySelectorAll('.fe-wdel')[2] as HTMLButtonElement).click(); // c back as a coefficient
    await settle();
    expect([...host.querySelectorAll('.fe-c')].map((r) => r.getAttribute('data-coeff'))).toEqual(['c']);
    type('.fe-name input', 'My linear');
    await settle();
    (host.querySelector('.fe-save') as HTMLButtonElement).click();
    await settle();
    expect(kept()[0]).toMatchObject({ name: 'My linear', out: 16, weights: [{ name: 'W', shape: ['out', 'in'] }, { name: 'b', shape: ['out'] }] });
    (host.querySelector('.mine-item') as HTMLButtonElement).click();
    await settle();
    const node = ed.nodes().find((n) => n.type === 'Formula')!;
    expect([node.params['out'], (node.params['weights'] as unknown[]).length]).toEqual([16, 2]);
    expect(text('.insp-weights')).toBe('W: out × in · b: out');
  });

  it('a chain saved as a layer: named, in the graph as one block (one undo step), from My layers again, renamed', async () => {
    clickNode('linear_3');
    clickNode('relu_4', true);
    await settle();
    nodeEl('relu_4')!.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true }));
    await settle();
    const item = host.querySelector('.ctx-save-layer') as HTMLButtonElement;
    expect(item.disabled).toBe(false);
    item.click();
    await settle();
    expect(text('.block-chain')).toBe('The chain: Linear → ReLU');
    expect(ed.chainText([{ type: 'Formula', params: { name: 'MyNorm' } }, { type: 'ReLU', params: {} }])).toBe('MyNorm → ReLU');
    expect((host.querySelector('.block-keep') as HTMLButtonElement).disabled).toBe(true); // a name first
    type('.block-name', 'My pair');
    type('.block-desc', 'a layer and its activation');
    await settle();
    (host.querySelector('.block-keep') as HTMLButtonElement).click();
    await settle();
    expect(host.querySelector('.sheet-block')).toBeNull();
    const ids = ed.nodes().map((n) => n.id);
    expect(ids).not.toContain('linear_3');
    expect(ids).not.toContain('relu_4');
    const block = ed.nodes().find((n) => n.type === 'Repeat')!;
    expect(block.params).toEqual({ repeat: 1, name: 'My pair', layers: [{ type: 'Linear', params: { out_features: 64, bias: true } }, { type: 'ReLU', params: {} }] });
    expect(text('.node.sel .n-title')).toBe('My pair');
    expect(ed.edges()).toContainEqual({ source: 'flatten_2', target: block.id });
    expect(kept()[0]).toMatchObject({ name: 'My pair', kind: 'block', description: 'a layer and its activation' });
    expect(text('.mine-notice')).toContain('«My pair» is among My layers');
    ed.undo();
    await settle();
    expect(ed.nodes().map((n) => n.id)).toContain('linear_3'); // one undo step brings the chain back
    expect(ed.nodes().some((n) => n.type === 'Repeat')).toBe(false);
    // from My layers: one block; its card names the chain
    ed.hintDelay = 0;
    const mine = host.querySelector('.mine-item') as HTMLButtonElement;
    expect(mine.querySelector('use')!.getAttribute('href')).toBe('#i-block');
    mine.dispatchEvent(new MouseEvent('mouseenter'));
    await settle();
    expect([text('.hint-card .hc-sub'), ...texts('.hint-card .hc-label'), ...texts('.hint-card .hc-text')]).toEqual([
      'One of My layers · a block', 'A block of 2 layers', 'Linear → ReLU', 'a layer and its activation',
    ]);
    mine.dispatchEvent(new MouseEvent('mouseleave'));
    mine.click();
    await settle();
    const again = ed.nodes().find((n) => n.type === 'Repeat')!;
    expect([again.params['name'], (again.params['layers'] as unknown[]).length]).toEqual(['My pair', 2]);
    // renamed in its sheet: My layers change, the graph does not
    (host.querySelector('.mine-edit') as HTMLButtonElement).click();
    await settle();
    expect(host.querySelector('.block-replace')).toBeNull();
    type('.block-name', 'Pair');
    await settle();
    (host.querySelector('.block-keep') as HTMLButtonElement).click();
    await settle();
    expect(kept().map((l) => l['name'])).toEqual(['Pair']);
    expect(again.params['name']).toBe('My pair');
    // a choice that is not a chain cannot be saved
    clickNode('input_1');
    clickNode('linear_5', true);
    await settle();
    expect(ed.wrapReasonText()).toBeTruthy();
  });

  it('My layers go to a file and come back: its version checked, what cannot be used told and left out', async () => {
    ed.exportLibrary(); // nothing to save yet
    await settle();
    expect(text('.mine-notice')).toBe('No layers of yours to save yet.');
    await newLayer();
    type('.fe-name input', 'Swish-β');
    await settle();
    (host.querySelector('.fe-save') as HTMLButtonElement).click();
    await settle();
    const made: Blob[] = [];
    const urls = URL as unknown as { createObjectURL: (b: Blob) => string; revokeObjectURL: (u: string) => void };
    const [create, revoke, click] = [urls.createObjectURL, urls.revokeObjectURL, HTMLAnchorElement.prototype.click];
    urls.createObjectURL = (b: Blob) => {
      made.push(b);
      return 'blob:my-layers';
    };
    urls.revokeObjectURL = () => undefined;
    HTMLAnchorElement.prototype.click = () => undefined;
    try {
      ed.exportLibrary();
    } finally {
      urls.createObjectURL = create;
      urls.revokeObjectURL = revoke;
      HTMLAnchorElement.prototype.click = click;
    }
    const file = JSON.parse(await made[0].text());
    expect([file.format, file.version, file.layers.map((l: { name: string }) => l.name)]).toEqual(['mlc-my-layers', 1, ['Swish-β']]);
    // back in: the same layer is not doubled; a new one comes in; one that cannot be used is left out, saying why
    const incoming = { ...file, layers: [
      ...file.layers,
      { key: 'spike', name: 'Spike', description: '', family: 'activation', parent: null, formula: 'step(x)', coeffs: [], grad: '1' },
      { key: 'bad', name: 'Broken', description: '', family: 'activation', parent: null, formula: 'x.__class__', coeffs: [] },
      { key: 'alien', name: 'Alien', description: '', family: 'block', parent: null, formula: '', coeffs: [], kind: 'block', layers: [{ type: 'Teleport', params: {} }] },
    ] };
    ed.importLibrary(JSON.stringify(incoming));
    await settle();
    expect(text('.mine-notice')).toBe('Added 1 layer; 1 was already there. Left out: Broken (its formula cannot be read), Alien (a layer this app does not have)');
    expect(texts('.mine-item .li-name')).toEqual(['Swish-β', 'Spike']);
    ed.importLibrary(JSON.stringify({ ...file, version: 7 }));
    await settle();
    expect(text('.mine-notice')).toBe('This file comes from a newer version (format 7): update the app to read it.');
    ed.importLibrary('{oops');
    await settle();
    expect(text('.mine-notice')).toBe('This file is not a file of layers (not JSON).');
    expect(texts('.mine-tools .btn')).toEqual(['To a file', 'From a file…']);
  });

  it('says it in Russian: the sizes, the block, the file', async () => {
    (host.querySelector('.lang-seg button[lang="ru"]') as HTMLButtonElement).click();
    await settle();
    await newLayer();
    choose('.fe-wpreset', 'linear');
    await settle();
    expect(text('.fe-outis')).toBe('На выходе: 16 признаков (на входе 8)');
    expect(texts('.fe-wh span')[0]).toBe('Вес');
    (host.querySelector('.fe-cancel') as HTMLButtonElement).click();
    await settle();
    clickNode('linear_3');
    clickNode('relu_4', true);
    ed.saveAsLayer();
    await settle();
    expect(text('.sheet-block .sheet-h')).toBe('Сохранить как слой');
    expect(text('.block-chain')).toBe('Цепочка: Linear → ReLU');
    (host.querySelector('.block-cancel') as HTMLButtonElement).click();
    await settle();
    expect(texts('.mine-tools .btn')).toEqual(['В файл', 'Из файла…']);
    (host.querySelector('.lang-seg button[lang="en"]') as HTMLButtonElement).click();
    await settle();
  });
});

describe('a growing network (Stage 33)', () => {
  type Snap = { snapshot(): EditorSnapshot; applySnapshot(s: EditorSnapshot): void };
  const page = () => ed as unknown as Snap;
  const text = (sel: string, scope: ParentNode = host) => (scope.querySelector(sel)?.textContent ?? '').replace(/\s+/g, ' ').trim();
  const texts = (sel: string, scope: ParentNode = host) =>
    [...scope.querySelectorAll(sel)].map((e) => (e.textContent ?? '').replace(/\s+/g, ' ').trim());
  const btn = (sel: string) => host.querySelector(sel) as HTMLButtonElement;
  function change(sel: string, value: string): HTMLInputElement {
    const el = host.querySelector(sel) as HTMLInputElement;
    el.value = value;
    el.dispatchEvent(new Event('change'));
    return el;
  }
  async function openGrowing(): Promise<void> {
    btn('.grow-btn').click();
    await settle();
  }
  async function grow(): Promise<void> {
    btn('.gp-grow').click();
    await settle();
    await settle();
  }

  it('opens from the top bar on the first preset, grows live over the data, replays it, tells what each rule and limit did', async () => {
    await openGrowing();
    expect(text('.sheet-grow .sheet-h')).toBe('Growing network');
    expect(texts('.gp-algos button')).toEqual(['Growing neural gas (GNG)', 'SOINN', 'ESOINN', 'Genetic algorithm']);
    expect(host.querySelector('.gp-algos button.on')?.getAttribute('data-algo')).toBe('gng');
    expect(texts('.gp-rules-set .gp-lab')).toEqual(['Insert every', "Winner's step", 'Edge lifetime']);
    expect(text('.gp-rules-set .gp-set[data-key="lam"] .gp-help')).toBe('Insert every: what it does');
    expect((host.querySelector('.gp-limits-set .gp-set[data-key="max_nodes"] input') as HTMLInputElement).value).toBe('60'); // the preset's
    expect(host.querySelector('.gp-empty')).toBeTruthy();
    await grow();
    expect(api.grown.length).toBe(1);
    expect(api.grown[0]).toMatchObject({ algorithm: 'gng', source: 'shape', shape: { kind: 'ring', points: 1500 }, project: null, seed: 0, snapshots: 60 });
    const slider = host.querySelector('.gp-slider') as HTMLInputElement;
    expect([slider.max, slider.value]).toEqual(['2', '2']); // three snapshots: the last one replaced by the final clean-up
    expect(text('.gp-step')).toBe('Step 20,000 of 20,000');
    expect([text('.gp-n b'), text('.gp-m b'), text('.gp-k b')]).toEqual(['5', '4', '1']);
    expect(host.querySelectorAll('.gp-canvas .gp-nodes').length).toBe(1); // one cluster, one colour
    expect(host.querySelector('.gp-canvas .gp-edges')?.getAttribute('d')).toMatch(/^M/);
    expect(text('.gp-set[data-key="lam"] .gp-eff')).toBe('Nodes inserted every λ steps: 3');
    expect(text('.gp-set[data-key="max_age"] .gp-eff')).toBe('Edges that grew too old and died: 2');
    expect(host.querySelector('.gp-limits-set .gp-set[data-key="max_nodes"]')?.classList.contains('hit')).toBe(true);
    expect(text('.gp-set[data-key="max_nodes"] .gp-hit')).toBe('The node limit (60) was reached at step 5,900; insertions skipped: 142');
    expect(texts('.gp-rules li')).toEqual(['Nodes inserted every λ steps: 3', 'Edges that grew too old and died: 2']);
    expect(text('.gp-status')).toBe('All 20,000 steps done · 1.2 s');
    expect(texts('.gp-chart figcaption')).toEqual(['Nodes and edges', 'Quantization error']);
    expect(text('.gp-notes')).toBe('Points to grow on: 1,200, held out: 300');
    slider.value = '0';
    slider.dispatchEvent(new Event('input'));
    await settle();
    expect([text('.gp-step'), text('.gp-n b')]).toEqual(['Step 0 of 20,000', '2']);
    btn('.gp-play').click();
    await new Promise((r) => setTimeout(r, 400));
    await settle();
    expect([text('.gp-step'), text('.gp-play')]).toEqual(['Step 20,000 of 20,000', 'Play']); // played to the end, and stopped
  });

  it('keeps rules and limits in their ranges, switches algorithms and presets, grows on the project rows', async () => {
    await openGrowing();
    expect(change('.gp-set[data-key="lam"] input', '0').value).toBe('1');
    expect(change('.gp-set[data-key="max_nodes"] input', '5000').value).toBe('2000');
    expect(change('.gp-noise', '80').value).toBe('50');
    await settle(); // the page drawn with the kept values (a field's own value is not the proof)
    btn('.gp-algos button[data-algo="ga"]').click();
    await settle();
    expect(texts('.gp-rules-set .gp-lab')).toEqual(['Population', 'Elite']);
    expect((host.querySelector('.gp-set[data-key="steps"] input') as HTMLInputElement).value).toBe('60'); // its own limits
    expect((host.querySelector('.gp-noise') as HTMLInputElement).value).toBe('50'); // the data stays as it was
    await grow();
    expect([api.grown[api.grown.length - 1].algorithm, api.grown[api.grown.length - 1].shape.noise]).toEqual(['ga', 0.5]);
    const preset = host.querySelector('.gp-preset') as HTMLSelectElement;
    preset.value = 'soinn-noise';
    preset.dispatchEvent(new Event('change'));
    await settle();
    expect(host.querySelector('.gp-algos button.on')?.getAttribute('data-algo')).toBe('soinn');
    expect([(host.querySelector('.gp-noise') as HTMLInputElement).value, (host.querySelector('.gp-clusters') as HTMLInputElement).value]).toEqual(['10', '4']);
    expect((host.querySelector('.gp-labels input') as HTMLInputElement).disabled).toBe(false); // clusters can label nodes
    btn('.gp-src-project').click();
    await settle();
    expect(text('.gp-project-note')).toContain('The rows training sees');
    await grow();
    const sent = api.grown[api.grown.length - 1];
    expect([sent.source, sent.algorithm, sent.project?.nodes.length, sent.params['c']]).toEqual(['project', 'soinn', 6, 1]);
    expect(text('.gp-dim')).toBe('Numbers per row: 8 — drawn in the plane they spread most in');
    expect(texts('.gp-colour button')).toEqual(['Cluster', 'Label']);
    expect([host.querySelector('.gp-legend'), host.querySelectorAll('.gp-canvas .gp-pts').length]).toEqual([null, 1]); // by cluster: plain points
    btn('.gp-by-label').click();
    await settle();
    expect(texts('.gp-legend .gp-key')).toEqual(['0', '1', '2', '3']);
    expect(host.querySelectorAll('.gp-canvas .gp-pts').length).toBe(3); // by label: the points by their class too
  });

  it('keeps the grown network with the project, shows it when the project opens again, and exports Python', async () => {
    await openGrowing();
    expect(btn('.gp-keep').disabled).toBe(true); // nothing grown yet
    await grow();
    btn('.gp-keep').click();
    await settle();
    expect([text('.gp-keep'), btn('.gp-keep').disabled]).toEqual(['Kept in the project', true]);
    const file = toProjectFile(page().snapshot());
    const kept = file.growing as GrowSaved;
    expect([kept.version, kept.settings.algorithm, kept.summary.nodes, kept.snap.n, kept.rules.length]).toEqual([1, 'gng', 5, 5, 2]);
    ed.closeGrowing();
    await settle();
    page().applySnapshot(fromProjectFile(JSON.parse(JSON.stringify(file))));
    await settle();
    await openGrowing();
    expect(host.querySelector('.gp-saved-note')).toBeTruthy();
    expect([text('.gp-n b'), btn('.gp-keep').disabled, text('.gp-set[data-key="lam"] .gp-eff')]).toEqual(['5', true, 'Nodes inserted every λ steps: 3']);
    expect([host.querySelector('.gp-slider'), text('.gp-step'), text('.gp-status')]).toEqual([null, 'Step 20,000 of 20,000', 'All 20,000 steps done']);
    const url = URL as unknown as { createObjectURL?: (b: Blob) => string; revokeObjectURL?: (u: string) => void };
    const keep = { create: url.createObjectURL, revoke: url.revokeObjectURL, click: HTMLAnchorElement.prototype.click };
    let name = '';
    url.createObjectURL = () => 'blob:test';
    url.revokeObjectURL = () => undefined;
    HTMLAnchorElement.prototype.click = function (this: HTMLAnchorElement) {
      name = this.download;
    };
    try {
      btn('.gp-export').click();
      await settle();
    } finally {
      url.createObjectURL = keep.create;
      url.revokeObjectURL = keep.revoke;
      HTMLAnchorElement.prototype.click = keep.click;
    }
    expect([api.growExported.length, api.growExported[0].algorithm, name]).toEqual([1, 'gng', 'growing_gng_ring.py']);
  });

  it('tells a refused growth in words, and speaks Russian', async () => {
    api.growRefusal = "Winner's step must be from 0 to 1, not 2";
    await openGrowing();
    await grow();
    expect(text('.gp-error')).toBe("Did not grow: Winner's step must be from 0 to 1, not 2");
    api.growRefusal = null;
    btn('.lang-seg button[lang="ru"]').click();
    await settle();
    expect(api.growCatalogCalls).toBe(2); // the growth rules' texts asked again in the new language
    expect([text('.sheet-grow .sheet-h'), text('.gp-grow'), texts('.gp-h')[0]]).toEqual(['Растущая сеть', 'Растить', 'Алгоритм']);
    await grow();
    expect([text('.gp-step'), text('.gp-keep'), text('.gp-export')]).toEqual(['Шаг 20 000 из 20 000', 'Сохранить в проект', 'В Python']);
    // what the rules and limits did comes from the page's words (the backend's texts were in English here)
    expect(text('.gp-set[data-key="lam"] .gp-eff')).toBe('Узлов вставлено по правилу «каждые λ шагов»: 3');
    expect(texts('.gp-limits li')).toEqual(['Лимит узлов (60) достигнут на шаге 5 900; пропущено вставок: 142']);
    expect(text('.gp-status')).toBe('Пройдены все шаги: 20 000 · 1,2 с');
    expect(text('.gp-notes')).toBe('Точек для роста: 1 200, отложено: 300');
    btn('.lang-seg button[lang="en"]').click();
    await settle();
  });
});

describe('a growing network node in the graph (Stage 34)', () => {
  const text = (sel: string, scope: ParentNode = host) => (scope.querySelector(sel)?.textContent ?? '').replace(/\s+/g, ' ').trim();
  const texts = (sel: string, scope: ParentNode = host) =>
    [...scope.querySelectorAll(sel)].map((e) => (e.textContent ?? '').replace(/\s+/g, ' ').trim());
  const select = (label: string) => host.querySelector(`select[aria-label="${label}"]`) as HTMLSelectElement;

  it('takes its outputs and orders by name, its growth rules from the catalogue (another algorithm, other rules), and tells what it grew', async () => {
    const id = ed.addNodeAt(LAYERS.find((l) => l.type === 'GrowingNet')!, 600, 100);
    await settle();
    clickNode(id);
    await settle();
    expect([...select('Output').options].map((o) => o.textContent!.trim())).toEqual([
      'Soft assignment', 'One-hot winner', 'RBF units', 'Distances to the nearest', "The winner's prototype", "The winner's cluster", "The winner's number",
    ]);
    expect([...select('Training order').options].map((o) => o.textContent!.trim())).toEqual(['Grow and learn together', 'Grow first, then learn', 'Take turns']);
    expect(api.growCatalogCalls).toBe(1); // asked once a growing network is in the graph
    expect(texts('.insp-growrules .insp-rule-lab')).toEqual(['Insert every', "Winner's step", 'Edge lifetime']);
    const lam = host.querySelector('.insp-growrules input') as HTMLInputElement;
    lam.value = '0';
    lam.dispatchEvent(new Event('change'));
    await settle();
    expect([lam.value, ed.nodes().find((n) => n.id === id)!.params['rules']]).toEqual(['1', { lam: 1 }]); // kept in range
    const algo = select('Algorithm');
    algo.value = 'soinn';
    algo.dispatchEvent(new Event('change'));
    await settle();
    expect(ed.nodes().find((n) => n.id === id)!.params['rules']).toEqual({}); // another algorithm: the old rules go
    expect(texts('.insp-growrules .insp-rule-lab')).toEqual(['Clean-up every', 'Noise bar']);
    expect(text('.insp-grow-hint')).toContain('grows while the graph trains');
    ed.trainResult.set({
      ok: true, task: 'classification', final_accuracy: 0.9, final_val_accuracy: 0.9, final_loss: 0.3, steps: 10, loss_curve: [0.5], accuracy_curve: [0.9],
      growing: [{ id, module: 'x', algorithm: 'soinn', output: 'soft', schedule: 'joint', max_nodes: 32, nodes: 12, edges: 20, clusters: 3,
        rows: 3360, rules: { insert_new: 40, edge_new: 25, noise_removed: 28 }, limits: { max_nodes: { first: 1200, count: 7 } } }],
    } as never);
    await settle();
    expect(text('.insp-grow-line')).toBe('Nodes: 12, edges: 20, clusters: 3; rows it grew on: 3,360');
    expect(texts('.insp-grow-effects li')).toEqual([
      'Inputs beyond the thresholds that became nodes: 40', 'Edges made: 25', 'Nodes removed as noise: 28',
      'The node limit (32) was reached at step 1,200; insertions skipped: 7',
    ]);
    (host.querySelector('.lang-seg button[lang="ru"]') as HTMLButtonElement).click();
    await settle();
    expect(text('.insp-grow-line')).toBe('Узлов: 12, рёбер: 20, кластеров: 3; строк роста: 3 360');
    expect(texts('.insp-grow-effects li')[3]).toBe('Лимит узлов (32) достигнут на шаге 1 200; пропущено вставок: 7');
    (host.querySelector('.lang-seg button[lang="en"]') as HTMLButtonElement).click();
    await settle();
  });
});

describe('the fix-ups of 08.12: the inputs of a growing network, settings kept and reset, a built-in dataset as yours', () => {
  type Snap = { snapshot(): EditorSnapshot; applySnapshot(s: EditorSnapshot): void };
  const page = () => ed as unknown as Snap;
  const text = (sel: string, scope: ParentNode = host) => (scope.querySelector(sel)?.textContent ?? '').replace(/\s+/g, ' ').trim();
  const texts = (sel: string, scope: ParentNode = host) =>
    [...scope.querySelectorAll(sel)].map((e) => (e.textContent ?? '').replace(/\s+/g, ' ').trim());
  const btn = (sel: string) => host.querySelector(sel) as HTMLButtonElement;
  const value = (sel: string) => (host.querySelector(sel) as HTMLInputElement).value;
  function change(sel: string, v: string): HTMLInputElement {
    const el = host.querySelector(sel) as HTMLInputElement;
    el.value = v;
    el.dispatchEvent(new Event('change'));
    return el;
  }
  function tick(sel: string, on: boolean): void {
    const el = host.querySelector(sel) as HTMLInputElement;
    el.checked = on;
    el.dispatchEvent(new Event('change'));
  }
  async function openGrowing(): Promise<void> {
    btn('.grow-btn').click();
    await settle();
  }
  async function grow(): Promise<void> {
    btn('.gp-grow').click();
    await settle();
    await settle();
  }

  it("keeps the growing window's settings with the project as they change; Defaults and its undo", async () => {
    await openGrowing();
    change('.gp-set[data-key="lam"] input', '250');
    await settle();
    expect(page().snapshot().settings?.grow?.params['lam']).toBe(250);
    ed.closeGrowing();
    await settle();
    await openGrowing();
    expect(value('.gp-set[data-key="lam"] input')).toBe('250'); // kept while the window was closed
    const file = toProjectFile(page().snapshot());
    expect((file.editor?.settings?.['grow'] as GrowSettings).params['lam']).toBe(250);
    ed.closeGrowing();
    await settle();
    page().applySnapshot(fromProjectFile(JSON.parse(JSON.stringify(file))));
    await settle();
    await openGrowing();
    expect(value('.gp-set[data-key="lam"] input')).toBe('250'); // and in the project file
    btn('.gp-reset').click();
    await settle();
    expect([value('.gp-set[data-key="lam"] input'), value('.gp-set[data-key="max_nodes"] input'), btn('.gp-reset').disabled]).toEqual(['100', '60', true]);
    expect(page().snapshot().settings?.grow?.params['lam']).toBe(100);
    btn('.gp-undo-reset').click();
    await settle();
    expect([value('.gp-set[data-key="lam"] input'), host.querySelector('.gp-undo-reset')]).toEqual(['250', null]);
  });

  it('grows on the columns of your table chosen in the window, its nodes labelled by the target chosen (or none)', async () => {
    ed.customTable.set({
      columns: [
        { name: 'a', type: 'number' },
        { name: 'note', type: 'text' },
        { name: 'b', type: 'number' },
        { name: 'kind', type: 'category' },
      ],
      rows: [
        [1, 'x', 2, 'p'],
        [3, 'y', 4, 'q'],
      ],
    });
    ed.setDataset('custom');
    await settle();
    await openGrowing();
    btn('.gp-src-project').click();
    await settle();
    expect(text('.gp-cols-note')).toBe('Grows on: a, b. Labels the nodes: kind.');
    expect(host.querySelector('.gp-features')).toBeNull(); // your table: columns, not feature numbers
    btn('.gp-cols-choose').click();
    await settle();
    expect(texts('.gp-col[data-col] .gp-col-name')).toEqual(['a num', 'note text', 'b num', 'kind cat']);
    expect((host.querySelector('.gp-col[data-col="note"] .gp-col-in') as HTMLInputElement).disabled).toBe(true); // free text
    tick('.gp-col[data-col="a"] .gp-col-in', false);
    await settle();
    await grow();
    expect(api.grown[api.grown.length - 1]).toMatchObject({ source: 'project', columns: { inputs: ['b'], target: 'kind' } });
    tick('.gp-no-target', true);
    await settle();
    expect((host.querySelector('.gp-labels input') as HTMLInputElement).disabled).toBe(true); // nothing to label the nodes by
    btn('.gp-cols-none').click();
    await settle();
    expect([text('.gp-cols-empty'), btn('.gp-grow').disabled]).toEqual(['Mark at least one column as an input to grow on.', true]);
    btn('.gp-cols-all').click();
    await settle();
    await grow();
    expect(api.grown[api.grown.length - 1].columns).toEqual({ inputs: ['a', 'b', 'kind'], target: null });
    expect(page().snapshot().settings?.grow?.columns).toEqual({ inputs: ['a', 'b', 'kind'], target: null });
    btn('.gp-cols-project').click();
    await settle();
    await grow();
    expect(api.grown[api.grown.length - 1]).not.toHaveProperty('columns'); // as the project wires it
  });

  it('grows on the features asked of another dataset, and says when the numbers cannot be read', async () => {
    ed.setDataset('blobs');
    await settle();
    await openGrowing();
    btn('.gp-src-project').click();
    await settle();
    expect(host.querySelector('.gp-cols')).toBeNull();
    expect(text('.gp-features-note')).toMatch(/^All [\d,]+ features of a row$/);
    expect(change('.gp-features', '2-3, 1').value).toBe('2, 3, 1');
    await settle();
    expect(text('.gp-features-note')).toMatch(/^3 of the [\d,]+ features$/);
    await grow();
    expect(api.grown[api.grown.length - 1].features).toEqual([1, 2, 0]);
    change('.gp-features', 'one');
    await settle();
    expect(text('.gp-features-error')).toBe('Not feature numbers: “one”. Write them from 1, like 1-4, 7');
    change('.gp-features', '');
    await settle();
    expect(host.querySelector('.gp-features-error')).toBeNull();
    await grow();
    expect(api.grown[api.grown.length - 1]).not.toHaveProperty('features');
  });

  it("brings the training settings back to a new project's in one click; Ctrl+Z takes it back", async () => {
    ed.epochs.set(9);
    ed.lr.set(0.5);
    ed.setEarlyStop(3);
    ed.setOptimizer(OPTS[0]); // SGD
    await settle();
    expect(btn('.train-reset').disabled).toBe(false);
    btn('.train-reset').click();
    await settle();
    expect([ed.epochs(), ed.lr(), ed.earlyStop(), ed.optimizer(), btn('.train-reset').disabled]).toEqual([3, 0.01, 0, 'adam', true]);
    expect(text('.notice-text')).toBe('Training settings are back to their defaults. Undo: Ctrl+Z');
    ed.undo();
    await settle();
    expect([ed.epochs(), ed.lr(), ed.earlyStop(), ed.optimizer()]).toEqual([9, 0.5, 3, 'sgd']);
  });

  it("keeps text generation's settings with the project; Defaults and its undo", async () => {
    ed.genPrompt.set('Once upon');
    ed.genTopK.set(40);
    expect(page().snapshot().settings?.gen).toEqual({ prompt: 'Once upon', length: 200, temperature: 0.8, top_k: 40, top_p: 1 });
    const file = toProjectFile(page().snapshot());
    ed.resetGen();
    expect([ed.genPrompt(), ed.genTopK(), ed.genUndoable(), page().snapshot().settings]).toEqual(['', 0, true, undefined]);
    ed.undoGenReset();
    expect([ed.genPrompt(), ed.genTopK(), ed.genUndoable()]).toEqual(['Once upon', 40, false]);
    ed.resetGen();
    ed.genLength.set(300); // changed again: the undo is gone
    expect(ed.genUndoable()).toBe(false);
    page().applySnapshot(fromProjectFile(JSON.parse(JSON.stringify(file))));
    expect([ed.genPrompt(), ed.genTopK(), ed.genLength()]).toEqual(['Once upon', 40, 200]);
  });

  it("puts a layer's settings back at their defaults as one undo step; a block keeps its inner layers", async () => {
    const lin = LAYERS.find((l) => l.type === 'Linear')!;
    const id = ed.addNodeAt(lin, 600, 600);
    await settle();
    clickNode(id);
    await settle();
    expect(btn('.insp-reset').disabled).toBe(true); // at its defaults already
    ed.setParam(id, lin.params[0], 64);
    await settle();
    expect(btn('.insp-reset').disabled).toBe(false);
    btn('.insp-reset').click();
    await settle();
    expect(ed.nodes().find((n) => n.id === id)!.params).toEqual({ out_features: 16, bias: true });
    ed.undo();
    await settle();
    expect(ed.nodes().find((n) => n.id === id)!.params['out_features']).toBe(64);
    const blk = ed.addNodeAt(LAYERS.find((l) => l.type === 'Repeat')!, 900, 600);
    ed.nodes.update((ns) => ns.map((n) => (n.id === blk ? { ...n, params: { repeat: 4, layers: [{ type: 'ReLU', params: {} }] } } : n)));
    await settle();
    clickNode(blk);
    await settle();
    btn('.insp-reset').click();
    await settle();
    expect(ed.nodes().find((n) => n.id === blk)!.params).toEqual({ repeat: 2, layers: [{ type: 'ReLU', params: {} }] });
  });

  it('copies a built-in dataset as your own table: edited freely, the built-in one untouched, asked before your table is replaced', async () => {
    const before = ed.dataset();
    ed.openData();
    await settle();
    await settle();
    expect(text('.ds-readonly')).toContain('make them your own table');
    expect(text('.ds-copy-mine')).toBe('Edit as my dataset');
    btn('.ds-copy-mine').click();
    await settle();
    await settle();
    expect([api.copied.length, api.copied[0].train?.dataset]).toEqual([1, before]);
    expect([ed.dataset(), ed.customTable()?.rows.length, ed.customMapping()?.target]).toEqual(['custom', 30, 'label']);
    expect(host.querySelector('.ds-copy-mine')).toBeNull(); // yours now: edited right here
    expect(host.querySelector('.ds-add-row')).toBeTruthy();
    expect(text('.notice-text')).toBe('“MNIST (digits) — my copy” is your table now: edit it in Data. The built-in dataset is unchanged.');
    expect(texts('.notice-d')).toEqual(['• 30 of the 300 rows, as asked']);
    ed.undo(); // back to the built-in dataset; the copy stays as your table
    await settle();
    expect([ed.dataset(), ed.customTable()?.rows.length]).toEqual([before, 30]);
    ed.closeData();
    const keep = window.confirm;
    let asked = '';
    window.confirm = (m?: string) => {
      asked = String(m);
      return false;
    };
    try {
      ed.copyAsMine();
      await settle();
    } finally {
      window.confirm = keep;
    }
    expect(asked).toContain('Replace your table with a copy of');
    expect(api.copied.length).toBe(1); // not asked again: you said no
  });
});

describe('Hybrids: evolution tunes how the network trains (Stage 35)', () => {
  type Snap = { snapshot(): EditorSnapshot; applySnapshot(s: EditorSnapshot): void };
  const page = () => ed as unknown as Snap;
  const text = (sel: string, scope: ParentNode = host) => (scope.querySelector(sel)?.textContent ?? '').replace(/\s+/g, ' ').trim();
  const texts = (sel: string, scope: ParentNode = host) =>
    [...scope.querySelectorAll(sel)].map((e) => (e.textContent ?? '').replace(/\s+/g, ' ').trim());
  const btn = (sel: string) => host.querySelector(sel) as HTMLButtonElement;
  const cards = () => [...host.querySelectorAll('.hp-card')].map((c) => c.getAttribute('data-copy'));
  const rows = () => host.querySelectorAll('.hp-table tbody tr').length;
  function change(sel: string, v: string): HTMLInputElement {
    const el = host.querySelector(sel) as HTMLInputElement;
    el.value = v;
    el.dispatchEvent(new Event('change'));
    return el;
  }
  function tick(sel: string, on: boolean): void {
    const el = host.querySelector(sel) as HTMLInputElement;
    el.checked = on;
    el.dispatchEvent(new Event('change'));
  }
  /** a small network with a Dropout: what the search can tune */
  async function withDropout(): Promise<void> {
    const s = page().snapshot();
    page().applySnapshot({
      ...s,
      nodes: [
        { id: 'in', type: 'Input', x: 40, y: 20, params: { shape: [8] } },
        { id: 'fc1', type: 'Linear', x: 40, y: 120, params: { out_features: 16, bias: true } },
        { id: 'act', type: 'ReLU', x: 40, y: 220, params: {} },
        { id: 'drop', type: 'Dropout', x: 40, y: 320, params: { p: 0.3 } },
        { id: 'fc2', type: 'Linear', x: 40, y: 420, params: { out_features: 4, bias: true } },
        { id: 'out', type: 'Output', x: 40, y: 520, params: {} },
      ],
      edges: [
        { source: 'in', target: 'fc1' },
        { source: 'fc1', target: 'act' },
        { source: 'act', target: 'drop' },
        { source: 'drop', target: 'fc2' },
        { source: 'fc2', target: 'out' },
      ],
    });
    await settle();
  }
  async function open(): Promise<void> {
    btn('.hy-btn').click();
    await settle();
    await settle();
  }
  async function small(): Promise<void> {
    change('.hp-population', '3');
    change('.hp-generations', '2');
    change('.hp-elite', '1');
    await settle();
  }

  it('opens from the top bar: what is tuned (a Dropout too), the budget, the honesty; the search; Apply is one undo step', async () => {
    await withDropout();
    await open();
    expect(text('.sheet-hybrids .sheet-h')).toBe('Hybrids: evolution tunes the training');
    expect(api.evolvePlanned.map((r) => r.knobs)).toEqual([[]]); // the plan: every knob as the backend has it
    expect(texts('.hp-knob .hp-lab')).toEqual(['Learning rate', 'Batch size', 'Optimizer', 'Weight decay', 'Dropout: drop probability']);
    expect(text('.hp-knob[data-key="dropout:drop"] .hp-node')).toBe('drop');
    expect(text('.hp-knob[data-key="lr"] .hp-in-project')).toBe('In the project: 0.01');
    expect(text('.hp-knob[data-key="weight_decay"] .hp-in-project')).toBe('In the project: none');
    expect(text('.hp-knob[data-key="batch_size"] .hp-powers')).toBe('Tried: 16, 32, 64, 128, 256, 512');
    expect(text('.hp-knob[data-key="lr"] .hp-limits')).toBe('Can be set from 0.000001 to 10');
    expect(texts('.hp-knob[data-key="optimizer"] .hp-opt').slice(0, 4)).toEqual(['SGD', 'momentum', 'nesterov', 'Adam']);
    expect(text('.hp-planned')).toBe('Copies to train: the evolution 38, the random search 38, in all 75 (the copy with the project’s settings is shared).');
    expect(text('.hp-split-plan')).toContain('(«Check on new data», 20% of the rows)');
    expect(text('.hp-score-by')).toBe('Each copy is judged by its accuracy on the validation part.');
    expect(text('.hp-empty')).toContain('press «Start the search»');
    await small();
    tick('.hp-knob[data-key="optimizer"] .hp-on', false);
    await settle();
    expect(text('.hp-planned')).toContain('the evolution 5, the random search 5, in all 9');
    expect(host.querySelector('.hp-knob[data-key="optimizer"] .hp-opts')).toBeNull();
    btn('.hp-start').click();
    await settle();
    await settle();
    expect(api.evolved.length).toBe(1);
    expect(api.evolved[0]).toMatchObject({ population: 3, generations: 2, elite: 1, knobs: [{ key: 'optimizer', on: false }], seed: 0 });
    expect(api.evolved[0].project.nodes.map((n) => n.id)).toEqual(['in', 'fc1', 'act', 'drop', 'fc2', 'out']);
    // the search as it ended: the best of both searches, the last generation as cards, the journal
    expect(text('.hp-status')).toBe('Done in 1.2 s');
    expect(texts('.hp-summary span')).toEqual(['The evolution’s best: #5 — 88.0%', 'the random search’s best: #8 — 86.0%', 'the project’s settings: 80.0%']);
    expect(text('.hp-gen .hp-h')).toBe('Generation 2 of 2');
    expect(cards()).toEqual(['1', '5', '6']);
    expect(host.querySelector('.hp-card[data-copy="5"]')!.classList.contains('best')).toBe(true);
    expect(text('.hp-card[data-copy="1"] .hp-badge')).toBe('went on');
    expect(text('.hp-card[data-copy="5"] .hp-op')).toBe('child of #1 and #0');
    expect(texts('.hp-card[data-copy="5"] .hp-val.mut')).toEqual(['lr 0.006']);
    expect(text('.hp-random-line')).toBe('Random search in this generation: copies 2 of 2 · the random search’s best: #8 — 86.0%');
    expect(text('.hp-split-rows')).toBe('Rows: training 280, validation 80, test 40.');
    expect(rows()).toBe(9);
    expect(texts('.hp-table tbody tr[data-copy="5"] td')).toEqual(['5', 'evolution', '2', 'child of #1 and #0', '0.006', '32', 'Adam', '0.0001', '0.1', '88.0%', '93.0%', '0.2', 'trained']);
    expect(host.querySelector('.hp-chart-best .l-evo')!.getAttribute('points')).toMatch(/^0,/);
    expect(text('.hp-chart-best .hp-x')).toBe('copies trained by each search: 5 of 5');
    expect(text('.hp-chart-gens .hp-x')).toBe('generations: 2 of 2');
    // where the winner's settings came from; any copy can be picked
    expect(text('.hp-lineage .hp-h')).toBe('Lineage of #5');
    expect(texts('.hp-lineage .hp-how')).toEqual([
      'changed by a mutation in #5', 'drawn at random in #1', 'the project’s own', 'drawn at random in #1', 'drawn at random in #1',
    ]);
    expect(texts('.hp-anc .hp-chip')).toEqual(['#0', '#1']);
    (host.querySelector('.hp-anc .hp-chip') as HTMLButtonElement).click();
    await settle();
    expect([text('.hp-lineage .hp-h'), text('.hp-no-anc')]).toEqual(['Lineage of #0', 'none: a copy of the first generation']);
    // Apply goes with the copy on show: #0 holds the project's own settings, nothing to apply
    expect([text('.hp-apply'), btn('.hp-apply').disabled]).toEqual(['Apply the best settings', true]);
    (host.querySelector('.hp-card[data-copy="5"]') as HTMLElement).click();
    await settle();
    expect(text('.hp-lineage .hp-h')).toBe('Lineage of #5');
    // the project keeps the window's settings and the journal
    expect(page().snapshot().settings?.hybrids).toMatchObject({ population: 3, generations: 2, elite: 1, knobs: { optimizer: { on: false } } });
    expect(page().snapshot().hybrids?.copies.length).toBe(9);
    // Apply: the winner's settings in the project, one undo step
    const before = [ed.lr(), ed.batchSize(), ed.optimizer(), ed.weightDecay(), ed.nodes().find((n) => n.id === 'drop')!.params['p']];
    expect(text('.hp-apply')).toBe('Apply the settings of #5'); // the copy whose lineage is on show: the evolution's best
    ed.epochs.set(5); // an edit just before Apply (not recorded yet): a step of its own, not merged with Apply
    btn('.hp-apply').click();
    await settle();
    expect([ed.lr(), ed.batchSize(), ed.optimizer(), ed.weightDecay(), ed.nodes().find((n) => n.id === 'drop')!.params['p']]).toEqual([
      0.006, 32, 'adam', 0.0001, 0.1,
    ]);
    expect([text('.hp-apply'), btn('.hp-apply').disabled]).toEqual(['Applied', true]);
    expect(text('.hp-applied-note')).toBe('The settings of #5 are in the project now. «Undo» here or Ctrl+Z in the editor takes them back.');
    btn('.hp-undo-apply').click();
    await settle();
    expect([ed.lr(), ed.batchSize(), ed.optimizer(), ed.weightDecay(), ed.nodes().find((n) => n.id === 'drop')!.params['p']]).toEqual(before);
    expect(ed.epochs()).toBe(5); // only Apply went back
    expect([text('.hp-apply'), host.querySelector('.hp-undo-apply')]).toEqual(['Apply the settings of #5', null]);
    // any copy can go into the project: a row of the journal picks it
    (host.querySelector('.hp-table tbody tr[data-copy="4"]') as HTMLElement).click();
    await settle();
    expect([text('.hp-lineage .hp-h'), text('.hp-apply')]).toEqual(['Lineage of #4', 'Apply the settings of #4']);
    btn('.hp-apply').click();
    await settle();
    expect([ed.lr(), ed.batchSize(), ed.optimizer(), ed.nodes().find((n) => n.id === 'drop')!.params['p']]).toEqual([0.02, 128, 'adamw', 0.05]);
    expect(text('.hp-applied-note')).toContain('The settings of #4 are in the project now.');
  });

  it('stops in the middle of a copy: what was trained stays, the copy in training as stopped; the project keeps it; Replay', async () => {
    await withDropout();
    await open();
    await small();
    api.evolveHold = true;
    btn('.hp-start').click();
    await settle();
    await settle();
    expect(text('.hp-status')).toContain('Copy 6 of 9 · generation 2 of 2');
    expect(cards()).toEqual(['1', '5']); // the best of the first generation went on; the first child is training
    expect(host.querySelector('.hp-card[data-copy="5"]')!.classList.contains('training')).toBe(true);
    expect(text('.hp-card[data-copy="5"] .hp-st')).toBe('training…');
    // by the copies trained so far (0.10…0.14 s): 0.12 s a copy, 1.08 s for all nine
    expect(text('.hp-estimate')).toBe('A copy trains in about 0.1 s; the whole search takes about 1.1 s.');
    expect([btn('.hp-apply').disabled, btn('.hp-play').disabled, btn('.hp-csv').disabled]).toEqual([true, true, true]);
    btn('.hp-stop').click();
    await settle();
    await settle();
    expect(text('.hp-status')).toBe('Stopped: copies trained — 5 of 9');
    expect(rows()).toBe(6);
    expect(text('.hp-table tbody tr[data-copy="5"] td:last-child')).toBe('stopped');
    expect(page().snapshot().hybrids?.copies.map((c) => c.status)).toEqual(['trained', 'trained', 'trained', 'trained', 'trained', 'stopped']);
    expect([text('.hp-apply'), btn('.hp-apply').disabled]).toEqual(['Apply the settings of #1', false]); // the best so far
    // saved and opened again: the journal comes back with the project
    const file = toProjectFile(page().snapshot());
    ed.closeHybrids();
    await settle();
    page().applySnapshot(fromProjectFile(JSON.parse(JSON.stringify(file))));
    await settle();
    expect(page().snapshot().hybrids?.copies.length).toBe(6);
    await open();
    expect(text('.hp-saved-note')).toBe('The journal of the project’s last search. Replay it, or start a new search.');
    expect((host.querySelector('.hp-population') as HTMLInputElement).value).toBe('3');
    // Replay: the same view at an earlier moment
    const slider = host.querySelector('.hp-slider') as HTMLInputElement;
    expect([slider.max, slider.value]).toEqual(['6', '6']);
    slider.value = '2';
    slider.dispatchEvent(new Event('input'));
    await settle();
    expect([text('.hp-pos'), text('.hp-gen .hp-h'), rows()]).toEqual(['2 of 6', 'Generation 1 of 2', 2]);
    expect(cards()).toEqual(['0', '1']);
    btn('.hp-play').click();
    await new Promise((r) => setTimeout(r, 1400));
    await settle();
    expect([text('.hp-pos'), text('.hp-play'), rows()]).toEqual(['6 of 6', 'Replay the search', 6]);
  });

  it('says what stands in the way: no Input, a refused project, a range with nothing to try, nothing ticked, a search that broke off', async () => {
    await withDropout();
    const s = page().snapshot();
    page().applySnapshot({ ...s, nodes: s.nodes.filter((n) => n.type !== 'Input'), edges: s.edges.filter((e) => e.source !== 'in') });
    await settle();
    await open();
    expect(text('.hp-no-project')).toBe('Put an Input into the graph first: the search trains copies of the project’s network.');
    expect([btn('.hp-start').disabled, api.evolvePlanned.length]).toEqual([true, 0]);
    ed.closeHybrids();
    page().applySnapshot(s);
    await settle();
    api.evolveRefusal = 'the search compares the copies on rows they never trained on: set «Check on new data» above 0 % and start again';
    await open();
    expect([text('.hp-plan-error'), btn('.hp-start').disabled]).toEqual([api.evolveRefusal, true]);
    ed.closeHybrids();
    await settle();
    api.evolveRefusal = null;
    await open();
    expect(btn('.hp-start').disabled).toBe(false);
    change('.hp-knob[data-key="batch_size"] .hp-hi', '1000');
    expect(change('.hp-knob[data-key="batch_size"] .hp-lo', '600').value).toBe('600');
    await settle();
    expect([text('.hp-knob[data-key="batch_size"] .hp-bad'), btn('.hp-start').disabled]).toEqual(['No power of two in this range: nothing to try', true]);
    expect(change('.hp-knob[data-key="lr"] .hp-hi', '50').value).toBe('10'); // as far as it may go
    for (const k of ['lr', 'batch_size', 'optimizer', 'weight_decay', 'dropout:drop']) tick(`.hp-knob[data-key="${k}"] .hp-on`, false);
    await settle();
    expect(btn('.hp-start').disabled).toBe(true); // nothing to tune
    btn('.hp-reset').click();
    await settle();
    expect([btn('.hp-start').disabled, text('.hp-undo-reset')]).toEqual([false, 'Undo the reset']);
    btn('.hp-undo-reset').click();
    await settle();
    expect(btn('.hp-start').disabled).toBe(true);
    btn('.hp-reset').click();
    await settle();
    api.evolveBreak = 'out of memory';
    btn('.hp-start').click();
    await settle();
    await settle();
    expect([text('.hp-error'), text('.hp-status'), rows()]).toEqual(['The search broke off: out of memory', 'Stopped: copies trained — 3 of 9', 3]);
  });

  it('between two copies tells the generation the next copy belongs to', async () => {
    await withDropout();
    await open();
    await small();
    api.evolveGap = true; // the first generation is done, the next copy has not started
    btn('.hp-start').click();
    await settle();
    await settle();
    expect(text('.hp-status')).toBe('Copy 6 of 9 · generation 2 of 2 · about 0.5 s left');
    btn('.hp-stop').click();
    await settle();
    await settle();
    expect([text('.hp-status'), rows()]).toEqual(['Stopped: copies trained — 5 of 9', 5]);
  });

  it('when the project’s own settings come out best of the evolution, points at a better copy of the random search', async () => {
    await withDropout();
    const st = searchEvents().reduce<HybridState>((s, e) => applyEvent(s, e), { journal: null, live: null });
    const low: Record<number, number> = { 1: 0.75, 2: 0.7, 5: 0.78, 6: 0.74 }; // the evolution's own copies, below the project's 0.8
    const journal = { ...st.journal!, copies: st.journal!.copies.map((c) => (c.id in low ? { ...c, score: low[c.id] } : c)) };
    page().applySnapshot({ ...page().snapshot(), hybrids: journal });
    await settle();
    await open();
    expect(text('.hp-project-best')).toBe('The evolution found nothing better than the project’s own settings, but the random search did: #8, 86.0%. Pick #8');
    expect([text('.hp-apply'), btn('.hp-apply').disabled]).toEqual(['Apply the best settings', true]);
    btn('.hp-pick').click();
    await settle();
    expect([text('.hp-lineage .hp-h'), host.querySelector('.hp-project-best'), text('.hp-apply'), btn('.hp-apply').disabled]).toEqual([
      'Lineage of #8', null, 'Apply the settings of #8', false,
    ]);
    btn('.hp-apply').click();
    await settle();
    expect([ed.lr(), ed.batchSize(), ed.nodes().find((n) => n.id === 'drop')!.params['p']]).toEqual([0.008, 64, 0.15]);
  });

  it('checks on the test once, at the end: the three settings trained anew on new seeds, the table, the verdicts; kept; .py', async () => {
    await withDropout();
    await open();
    await small();
    expect([host.querySelector('.hp-final-sec'), btn('.hp-final').disabled]).toEqual([null, true]); // no search yet
    btn('.hp-start').click();
    await settle();
    await settle();
    expect([text('.hp-final'), btn('.hp-final').disabled]).toEqual(['Final check on the test', false]);
    // «Apply» first: the project's own settings are the winner's now — the check still starts from the search's
    btn('.hp-apply').click();
    await settle();
    btn('.hp-final').click();
    await settle();
    await settle();
    expect(api.finals.length).toBe(1);
    const req = api.finals[0];
    expect([req.baseline, req.evolution, req.random, req.seeds, req.seed, req.data]).toEqual([
      T_COPIES[0].genome, T_COPIES[5].genome, T_COPIES[8].genome, 3, 0, T_DATA,
    ]);
    expect(req.project.train.lr).toBe(0.006); // the project as it is now
    expect([text('.hp-final-sec .hp-h'), text('.hp-final-status')]).toEqual(['Final check on the test', 'Checked in 1.8 s']);
    expect(text('.hp-final-how')).toBe(
      'Each network trained anew with the project’s budget (epochs: 2), on new seeds (3): a seed changes the starting weights and the order of the batches; the rows and the split stay the search’s. Scored on the test rows the search never read (rows: 40).',
    );
    expect(texts('.hp-final-table th')).toEqual(['', 'Seed 1', 'Seed 2', 'Seed 3', 'Mean', 'Spread']);
    expect(host.querySelectorAll('.hp-final-table th')[1].getAttribute('title')).toBe('the seed: 11');
    expect(texts('.hp-final-table tr[data-contender="project"] td')).toEqual(['The project’s settings', '80.0%', '82.0%', '81.0%', '81.0%', '2.0 pp']);
    expect(texts('.hp-final-table tr[data-contender="evolution"] td')).toEqual(['The evolution’s best, #5', '86.0%', '87.0%', '85.0%', '86.0%', '2.0 pp']);
    expect(texts('.hp-final-table tr[data-contender="random"] td')).toEqual(['The random search’s best, #8', '83.0%', '85.0%', '82.0%', '83.3%', '3.0 pp']);
    expect(texts('.hp-verdict')).toEqual([
      'The evolution (#5) beats the project on the test: +5.0 points on average, more than the spread between the seeds (2.0 points).',
      'The random search (#8) and the project are within the spread between the seeds: the difference (+2.3 points) is not more than 3.0 points — it may be the luck of a seed.',
      'The evolution (#5) and the random search (#8) are within the spread between the seeds: the difference (+2.7 points) is not more than 3.0 points — it may be the luck of a seed.',
    ]);
    expect(host.querySelector('.hp-verdict')!.getAttribute('data-verdict')).toBe('better');
    expect(text('.hp-final-once')).toContain('The test rows are opened once, at the end.');
    expect(text('.hp-final')).toBe('Check on the test again');
    // the project keeps the check with the journal: saved and opened again, the same table
    expect(page().snapshot().hybrids?.final).toMatchObject({ finished: true, seeds: [11, 22, 33], copies: { evolution: 5, random: 8 } });
    const file = toProjectFile(page().snapshot());
    ed.closeHybrids();
    await settle();
    page().applySnapshot(fromProjectFile(JSON.parse(JSON.stringify(file))));
    await settle();
    await open();
    expect([text('.hp-final-status'), texts('.hp-verdict').length, texts('.hp-final-table tr[data-contender="random"] td')[4]]).toEqual([
      'Checked in 1.8 s', 3, '83.3%',
    ]);
    // Export .py: the network with the settings of the copy on show, as a file
    (host.querySelector('.hp-table tbody tr[data-copy="4"]') as HTMLElement).click();
    await settle();
    expect(btn('.hp-py').getAttribute('title')).toContain('The network with the settings of #4 as a PyTorch file');
    const saved: { name: string; blob: Blob }[] = [];
    const url = URL as unknown as { createObjectURL?: (b: Blob) => string; revokeObjectURL?: (u: string) => void };
    const keep = { create: url.createObjectURL, revoke: url.revokeObjectURL, click: HTMLAnchorElement.prototype.click };
    let last: Blob | null = null;
    url.createObjectURL = (b: Blob) => ((last = b), 'blob:test');
    url.revokeObjectURL = () => undefined;
    HTMLAnchorElement.prototype.click = function (this: HTMLAnchorElement) {
      saved.push({ name: this.download, blob: last! });
    };
    try {
      btn('.hp-py').click();
      await settle();
      await new Promise((r) => setTimeout(r, 5));
    } finally {
      url.createObjectURL = keep.create;
      url.revokeObjectURL = keep.revoke;
      HTMLAnchorElement.prototype.click = keep.click;
    }
    const sent = api.exportedPy[0];
    expect([sent.train.lr, sent.train.batch_size, sent.train.optimizer, sent.train.weight_decay, sent.nodes.find((n) => n.id === 'drop')!.params['p']]).toEqual([
      0.02, 128, 'adamw', 0, 0.05,
    ]);
    expect(saved.map((s) => s.name)).toEqual(['model-hybrid-4.py']);
    expect(await saved[0].blob.text()).toBe('# the network\n');
    expect(ed.lr()).toBe(0.006); // the project itself is not touched
  });

  it('stops the final check halfway: the networks trained stay, kept with the project; a refused check, one that broke off', async () => {
    await withDropout();
    await open();
    await small();
    btn('.hp-start').click();
    await settle();
    await settle();
    api.finalHold = true;
    btn('.hp-final').click();
    await settle();
    await settle();
    expect(text('.hp-final-status')).toBe('Network 5 of 9 · seed 2 of 3 · about 1 s left');
    expect(texts('.hp-final-table tr[data-contender="evolution"] td').slice(1, 4)).toEqual(['86.0%', '…', '']);
    expect([btn('.hp-start').disabled, btn('.hp-apply').disabled, host.querySelector('.hp-final')]).toEqual([true, true, null]);
    btn('.hp-final-stop').click();
    await settle();
    await settle();
    expect(text('.hp-final-status')).toBe('Stopped: networks trained — 4 of 9');
    expect(texts('.hp-final-table tr[data-contender="project"] td')).toEqual(['The project’s settings', '80.0%', '82.0%', '', '81.0%', '2.0 pp']);
    expect(texts('.hp-final-table tr[data-contender="evolution"] td').slice(1)).toEqual(['86.0%', '', '', '86.0%', '—']);
    expect(texts('.hp-verdict')).toEqual([]);
    expect(page().snapshot().hybrids?.final?.finished).toBe(false);
    expect(page().snapshot().hybrids?.final?.contenders.map((c) => c.results.length)).toEqual([2, 1, 1]);
    expect([text('.hp-final'), btn('.hp-final').disabled, btn('.hp-start').disabled]).toEqual(['Check on the test again', false, false]);
    // refused before it starts: the check on show stays
    api.finalHold = false;
    api.finalRefusal = 'there is no test part to check on';
    btn('.hp-final').click();
    await settle();
    await settle();
    expect([text('.hp-final-error'), text('.hp-final-status')]).toEqual([
      'The final check did not start: there is no test part to check on', 'Stopped: networks trained — 4 of 9',
    ]);
    // broke off after the third network
    api.finalRefusal = null;
    api.finalBreak = 'out of memory';
    btn('.hp-final').click();
    await settle();
    await settle();
    expect([text('.hp-final-error'), text('.hp-final-status')]).toEqual(['The final check broke off: out of memory', 'Stopped: networks trained — 3 of 9']);
    expect(page().snapshot().hybrids?.final?.contenders.map((c) => c.results.length)).toEqual([1, 1, 1]);
    // the window closed in the middle of a check: it stops, the project keeps the networks trained so far
    api.finalBreak = null;
    api.finalHold = true;
    btn('.hp-final').click();
    await settle();
    await settle();
    ed.closeHybrids();
    await settle();
    await settle();
    expect(page().snapshot().hybrids?.final?.contenders.map((c) => c.results.length)).toEqual([2, 1, 1]);
  });

  it('warns when the network changed since the search; a contestant with the very settings of another says so', async () => {
    await withDropout();
    await open();
    await small();
    btn('.hp-start').click();
    await settle();
    await settle();
    expect(host.querySelector('.hp-graph-changed')).toBeNull();
    api.planNoTest = true; // the project keeps no test part any more: nothing to check on
    ed.nodes.update((ns) => ns.map((n) => (n.id === 'fc1' ? { ...n, params: { ...n.params, out_features: 32 } } : n)));
    await settle();
    await settle();
    expect(text('.hp-graph-changed')).toBe('The network changed since the search (parameters: 210 then, 370 now): the check trains the network as it is now.');
    expect(btn('.hp-final').disabled).toBe(true);
    // a check kept by the project where the evolution's best was the project's own copy: its numbers, nothing trained
    const fin = finalEvents().reduce<FinalState>((s, e) => applyFinalEvent(s, e, { evolution: 0, random: 8 }), { final: null, live: null }).final!;
    const own = fin.contenders[0];
    fin.contenders[1] = {
      ...own, name: 'evolution', same_as: 'project', results: own.results.map((r) => ({ ...r, contender: 'evolution' as const, same_as: 'project' as const, seconds: 0 })),
    };
    fin.verdicts = [{ a: 'evolution', b: 'project', seeds: 3, gap: null, margin: null, verdict: 'same' }];
    ed.closeHybrids();
    await settle();
    page().applySnapshot({ ...page().snapshot(), hybrids: { ...page().snapshot().hybrids!, final: fin } });
    await settle();
    await open();
    expect(text('.hp-final-table tr[data-contender="evolution"] .hp-final-same')).toBe('the very settings of the project: not trained again');
    expect(texts('.hp-final-table tr[data-contender="evolution"] td').slice(1)).toEqual(['80.0%', '82.0%', '81.0%', '81.0%', '2.0 pp']);
    expect(texts('.hp-verdict')).toEqual(['The evolution (#0) has the very settings of the project: the same network, the same numbers.']);
  });

  it('speaks Russian', async () => {
    (host.querySelector('.lang-seg button[lang="ru"]') as HTMLButtonElement).click();
    await settle();
    await withDropout();
    expect(text('.hy-btn .lbl')).toBe('Гибриды');
    await open();
    expect(text('.sheet-hybrids .sheet-h')).toBe('Гибриды: эволюция настраивает обучение');
    expect(text('.hp-planned')).toBe('Обучится копий: у эволюции 38, у случайного перебора 38, всего 75 (копия с настройками проекта общая).');
    expect(text('.hp-knob[data-key="weight_decay"] .hp-in-project')).toBe('В проекте: нет');
    expect((host.querySelector('.hp-knob[data-key="lr"] .hp-lo') as HTMLInputElement).value).toBe('0,0001'); // as the page writes numbers
    await small();
    btn('.hp-start').click();
    await settle();
    await settle();
    expect(texts('.hp-summary span')[0]).toBe('Лучшая у эволюции: №5 — 88,0 %');
    expect(text('.hp-card[data-copy="5"] .hp-op')).toBe('потомок №1 и №0');
    expect(text('.hp-status')).toBe('Готово за 1,2 с');
    expect(text('.hp-apply')).toBe('Применить настройки №5');
    expect(text('.hp-final')).toBe('Финальная проверка на тесте');
    btn('.hp-final').click();
    await settle();
    await settle();
    expect([text('.hp-final-sec .hp-h'), text('.hp-final-status')]).toEqual(['Финальная проверка на тесте', 'Проверено за 1,8 с']);
    expect(texts('.hp-final-table th')).toEqual(['', 'Зерно 1', 'Зерно 2', 'Зерно 3', 'Среднее', 'Разброс']);
    expect(texts('.hp-final-table tr[data-contender="project"] td')).toEqual(['Настройки проекта', '80,0 %', '82,0 %', '81,0 %', '81,0 %', '2,0 п. п.']);
    expect(texts('.hp-final-table tr[data-contender="evolution"] td')[0]).toBe('Лучшая у эволюции, №5');
    expect(texts('.hp-verdict').slice(0, 2)).toEqual([
      'Эволюция (№5) лучше проекта на тесте: в среднем +5,0 пункта, это больше разброса между зёрнами (2,0 пункта).',
      'Перебор (№8) и проект — в пределах разброса между зёрнами: разница +2,3 пункта не больше 3,0 пункта, это может быть удача зерна.',
    ]);
    expect(text('.hp-final')).toBe('Проверить на тесте снова');
    (host.querySelector('.lang-seg button[lang="en"]') as HTMLButtonElement).click();
    await settle();
  });
});

describe('train in Google Colab (Stage 36.1)', () => {
  type Page = { snapshot(): EditorSnapshot; applySnapshot(s: EditorSnapshot): void; toSpec(): GraphSpec };
  const page = () => ed as unknown as Page;
  const priv = () => ed as unknown as {
    dataset: { set(v: string): void };
    runError(): string | null;
    showNotice(...a: unknown[]): void;
  };
  const colab = () => host.querySelector('.colab-btn') as HTMLButtonElement;
  const notice = () => (host.querySelector('.notice')?.textContent ?? '').replace(/\s+/g, ' ').trim();
  async function smallNet(): Promise<void> {
    const s = page().snapshot();
    page().applySnapshot({
      ...s,
      nodes: [
        { id: 'in', type: 'Input', x: 40, y: 20, params: { shape: [8] } },
        { id: 'fc', type: 'Linear', x: 40, y: 120, params: { out_features: 3, bias: true } },
        { id: 'out', type: 'Output', x: 40, y: 220, params: {} },
      ],
      edges: [
        { source: 'in', target: 'fc' },
        { source: 'fc', target: 'out' },
      ],
    });
    await settle();
  }
  /** Click Colab, catching the file it saves and the tab it opens (or a pop-up the browser blocks). */
  async function clickColab(blocked = false): Promise<{ saved: { name: string; blob: Blob }[]; opened: string[] }> {
    const saved: { name: string; blob: Blob }[] = [];
    const opened: string[] = [];
    const url = URL as unknown as { createObjectURL?: (b: Blob) => string; revokeObjectURL?: (u: string) => void };
    const keep = { create: url.createObjectURL, revoke: url.revokeObjectURL, click: HTMLAnchorElement.prototype.click, open: window.open };
    let last: Blob | null = null;
    url.createObjectURL = (b: Blob) => ((last = b), 'blob:test');
    url.revokeObjectURL = () => undefined;
    HTMLAnchorElement.prototype.click = function (this: HTMLAnchorElement) {
      saved.push({ name: this.download, blob: last! });
    };
    window.open = ((u?: string | URL) => (opened.push(String(u)), blocked ? null : ({ opener: window } as unknown as Window))) as typeof window.open;
    try {
      colab().click();
      await settle();
    } finally {
      url.createObjectURL = keep.create;
      url.revokeObjectURL = keep.revoke;
      HTMLAnchorElement.prototype.click = keep.click;
      window.open = keep.open;
    }
    return { saved, opened };
  }

  it('saves the task — this graph as Train sends it — and opens the notebook, with steps that stay', async () => {
    await smallNet();
    const shown = vi.spyOn(priv(), 'showNotice');
    const { saved, opened } = await clickColab();
    expect(saved.map((f) => f.name)).toEqual(['Untitled.colab.json']);
    const task = JSON.parse(await saved[0].blob.text());
    expect([task.format, task.version, task.name, task.lang]).toEqual(['mlconstructor.colab', 1, 'Untitled', 'en']);
    expect(task.spec).toEqual(JSON.parse(JSON.stringify(page().toSpec())));
    expect(task.spec.edges).toEqual([
      ['in', 'fc'],
      ['fc', 'out'],
    ]);
    expect(opened).toEqual([COLAB_NOTEBOOK_URL]);
    expect(notice()).toContain('Saved the task Untitled.colab.json and opened the notebook in Colab, in a new tab.');
    expect(notice()).toContain('When Choose files appears, pick Untitled.colab.json.');
    expect(notice()).not.toContain(COLAB_NOTEBOOK_URL);
    expect(shown.mock.calls.at(-1)?.[3]).toBe(true); // stays until closed: the steps are read in the other tab
    shown.mockRestore();
  });

  it('gives the link in words when the browser keeps the new tab closed', async () => {
    await smallNet();
    const { saved, opened } = await clickColab(true);
    expect(saved.length).toBe(1);
    expect(opened).toEqual([COLAB_NOTEBOOK_URL]);
    expect(notice()).toContain(`The browser kept the new tab closed — open the notebook yourself: ${COLAB_NOTEBOOK_URL}`);
  });

  it('asks for the data first, as Train does, and is off with nothing to train', async () => {
    await smallNet();
    priv().dataset.set('custom');
    await settle();
    const { saved, opened } = await clickColab();
    expect(saved).toEqual([]);
    expect(opened).toEqual([]);
    expect(priv().runError()).toBe('Select some data first: open “Data”, paste your rows, and Apply.');
    priv().dataset.set('synthetic');
    page().applySnapshot({ ...page().snapshot(), nodes: [], edges: [] });
    await settle();
    expect(colab().disabled).toBe(true);
  });

  it('speaks Russian', async () => {
    await smallNet();
    (host.querySelector('.lang-seg button[lang="ru"]') as HTMLButtonElement).click();
    await settle();
    expect(colab().title).toContain('Обучить в Google Colab');
    ed.projectName.set('Моя сеть: MNIST'); // the project's name is the user's own: a language switch keeps it
    const { saved } = await clickColab();
    const task = JSON.parse(await saved[0].blob.text());
    expect([task.lang, task.name]).toEqual(['ru', 'Моя сеть: MNIST']);
    expect(saved[0].name).toBe('Моя сеть MNIST.colab.json');
    expect(notice()).toContain('Задание сохранено: Моя сеть MNIST.colab.json.');
    expect(notice()).toContain('«Среда выполнения → Выполнить все»');
    (host.querySelector('.lang-seg button[lang="en"]') as HTMLButtonElement).click();
    await settle();
  });

  it('names why it is greyed out, as Train does (asked on 2026-12-24)', async () => {
    const NOTE = 'PredictClean right before the Output: training would fit a clean picture to the noise';
    // what the live check builds, by the Linear's width: 3 — a reason, 4 — a real-size flagship, else trainable
    api.buildOf = (spec) => {
      const width = Number(spec.nodes.find((n) => n.id === 'fc')?.params['out_features']);
      const build = { ok: true, order: ['in', 'fc', 'out'], layers: [], total_params: 27 };
      if (width === 3) return { ...build, runnable: true, trainable: false, train_note: NOTE };
      if (width === 4) return { ...build, runnable: false, trainable: false, train_note: null };
      return { ...build, runnable: true, trainable: true, train_note: null };
    };
    const train = () => host.querySelector('.train-btn') as HTMLButtonElement;
    const pause = () => new Promise((r) => setTimeout(r, 520)); // the live check runs after a pause
    async function width(n: number): Promise<void> {
      const s = page().snapshot();
      page().applySnapshot({ ...s, nodes: s.nodes.map((x) => (x.id === 'fc' ? { ...x, params: { ...x.params, out_features: n } } : x)) });
      await pause();
      await settle();
    }
    await smallNet();
    await width(3);
    expect([colab().disabled, colab().title, train().title]).toEqual([true, NOTE, NOTE]);
    await width(4);
    expect([colab().disabled, colab().title]).toEqual([
      true,
      'Too big to train in Colab: over 25 million parameters. A library flagship trains as its mini version; a network of your own can be made smaller',
    ]);
    (host.querySelector('.lang-seg button[lang="ru"]') as HTMLButtonElement).click();
    await pause();
    await settle();
    expect(colab().title).toBe(
      'Слишком большая для обучения в Colab: больше 25 миллионов параметров. У флагманов библиотеки учится мини-версия, а свою сеть можно уменьшить',
    );
    (host.querySelector('.lang-seg button[lang="en"]') as HTMLButtonElement).click();
    await pause();
    await settle();
    await width(5);
    expect(colab().disabled).toBe(false);
    expect(colab().title).toContain('Train in Google Colab');
    // the online version (no server): its own hint when it can train, the reason when it cannot
    (ed as unknown as { staticSite: boolean }).staticSite = true;
    await width(6);
    expect([colab().disabled, colab().title]).toEqual([
      false,
      'The online version: networks train in your own Google Colab. The full version, which also trains on your own computer, is on GitHub.',
    ]);
    await width(3);
    expect([colab().disabled, colab().title]).toEqual([true, NOTE]);
    api.buildOf = null;
  });
});

describe('the manual and the "?" next to every field (Stage 37)', () => {
  const nav = () => TestBed.inject(ManualNav);
  const helps = (scope = '') => [...host.querySelectorAll<HTMLAnchorElement>(`${scope} mlc-help a.help-q`)];
  const help = (topic: string) => helps().find((a) => a.dataset['topic'] === topic);
  const click = (el: Element, init: MouseEventInit = {}) => {
    const ev = new MouseEvent('click', { bubbles: true, cancelable: true, button: 0, ...init });
    el.dispatchEvent(ev);
    return ev;
  };
  type Page = { snapshot(): EditorSnapshot; applySnapshot(s: EditorSnapshot): void };
  type Num = { (): number; set(v: number): void };
  const priv = () =>
    ed as unknown as { dataset(): string; trainExtra(): Record<string, unknown>; epochs: Num; lr: Num; batchSize: Num; valFraction: Num; testFraction: Num };

  it("a layer's setting: its \"?\" opens the manual tab at that very setting, and the editor stays as it was", async () => {
    clickNode('linear_3');
    await settle();
    const a = help('layer/Linear#out_features')!;
    expect(a).toBeTruthy();
    expect(a.getAttribute('href')).toBe('?doc=layer%2FLinear%23out_features'); // Ctrl-click: the same place in a new tab
    expect(help('layer/Linear#bias')).toBeTruthy(); // a switch has its own
    expect(help('layer/Linear')).toBeTruthy(); // and the layer's title: the whole topic
    expect(click(a).defaultPrevented).toBe(true);
    await settle();
    expect(nav().tab()).toBe('manual');
    expect(nav().target()).toMatchObject({ topic: 'layer/Linear', anchor: 'out_features' });
    expect(host.querySelector('.layout')!.classList.contains('hidden-tab')).toBe(true); // hidden, not gone
    expect(host.querySelector('.topbar')!.classList.contains('manual-on')).toBe(true);
    expect(ed.nodes().length).toBe(6);
    expect([...ed.selection()]).toEqual(['linear_3']);
    (host.querySelector('.tab-seg button') as HTMLButtonElement).click(); // back to the editor
    await settle();
    expect(nav().tab()).toBe('editor');
    expect(host.querySelector('.layout')!.classList.contains('hidden-tab')).toBe(false);
  });

  it("a window's \"?\": the window is put aside with the editor while the manual is open, and is back as it was", async () => {
    ed.openData();
    await settle();
    const a = helps('.sheet-data')[0];
    expect(a).toBeTruthy();
    click(a);
    await settle();
    expect(nav().tab()).toBe('manual');
    expect(host.classList.contains('on-manual')).toBe(true); // editor.page.scss hides the editor's windows then
    expect(host.querySelector('.sheet-data')).toBeTruthy(); // hidden, not closed
    (host.querySelector('.tab-seg button') as HTMLButtonElement).click();
    await settle();
    expect(host.classList.contains('on-manual')).toBe(false);
    expect(host.querySelector('.sheet-data')).toBeTruthy();
  });

  it("keeps the editor's keys off the hidden canvas while the manual is open; Ctrl+S still saves", async () => {
    clickNode('relu_4');
    key('KeyC', 'c', { ctrl: true }); // a copy, taken in the editor
    const copied = JSON.stringify(copyFragment(ed.nodes(), ed.edges(), ['relu_4']));
    ed.deleteSelected();
    clickNode('linear_3');
    await settle();
    nav().open('layer/Linear');
    await settle();
    key('Delete', 'Delete');
    key('KeyZ', 'z', { ctrl: true });
    key('KeyD', 'd', { ctrl: true });
    key('Escape', 'Escape');
    key('KeyV', 'v', { ctrl: true });
    expect(pasteEvent(copied).defaultPrevented).toBe(false); // a paste on the manual is the browser's
    await settle();
    expect(ed.nodes().length).toBe(5); // nothing deleted, undone, duplicated or pasted unseen
    expect([...ed.selection()]).toEqual(['linear_3']);
    expect(key('KeyS', 's', { ctrl: true }).defaultPrevented).toBe(true); // not the browser's "Save page"
    await settle();
    expect(host.querySelector('.notice')?.textContent).toContain('in this browser');
    expect(nav().tab()).toBe('manual');
  });

  it('leaves a Ctrl-click or a middle click on a "?" to the browser', async () => {
    const a = help('train/epochs')!;
    // what the "?" left to the browser, seen right after its own handler (then held back: jsdom does not navigate)
    const left: boolean[] = [];
    const watch = (e: Event) => (left.push(!e.defaultPrevented), e.preventDefault());
    a.addEventListener('click', watch);
    try {
      click(a, { ctrlKey: true });
      click(a, { button: 1 });
      click(a);
    } finally {
      a.removeEventListener('click', watch);
    }
    expect(left).toEqual([true, true, false]);
    await settle();
    expect(nav().tab()).toBe('manual'); // only the plain click opened the manual here
  });

  it("every training setting has its \"?\"; the dataset's and the optimizer's follow what is chosen", async () => {
    const topics = helps('.train-cfg').map((a) => a.dataset['topic']);
    for (const t of ['train/epochs', 'train/lr', 'train/batch', 'train/samples', 'train/validation', 'train/final-test', 'train/early-stop'])
      expect(topics).toContain(t);
    expect(topics).toContain(`data/${priv().dataset()}`);
    expect(topics.some((t) => t?.startsWith('opt/'))).toBe(true);
    ed.setOptimizer(OPTS[0]); // SGD
    await settle();
    expect(helps('.train-cfg').map((a) => a.dataset['topic'])).toContain('opt/sgd');
  });

  it("opens a manual's example as a new project, with its data and its schedule; asks first when the project has changes", async () => {
    const graph = {
      nodes: [
        { id: 'in', type: 'Input', params: { shape: [1, 28, 28] } },
        { id: 'fc', type: 'Linear', params: { out_features: 10 } },
        { id: 'out', type: 'Output', params: {} },
      ],
      edges: [
        ['in', 'fc'],
        ['fc', 'out'],
      ],
      edge_settings: [{ source: 'in', target: 'fc', transform: 'flatten', params: {} }],
      train: { dataset: 'mnist', epochs: 3, lr: 0.05, optimizer: 'sgd', test_fraction: 0.2 },
    };
    priv().batchSize.set(128); // settings of the project before: the example does not keep them
    priv().valFraction.set(0);
    clickNode('relu_4'); // a change: the project is not as it was opened
    ed.deleteSelected();
    await settle();
    const keep = window.confirm;
    let asked = 0;
    window.confirm = () => (asked++, false);
    try {
      ed.openManualExample({ graph, title: 'Linear — Simple example' });
      await settle();
      expect(asked).toBe(1);
      expect(ed.nodes().length).toBe(5); // you said no: nothing changes
      window.confirm = () => (asked++, true);
      nav().open('layer/Linear');
      ed.openManualExample({ graph, title: 'Linear — Simple example' });
      await settle();
    } finally {
      window.confirm = keep;
    }
    expect(asked).toBe(2);
    expect(ed.nodes().map((n) => [n.id, n.type])).toEqual([
      ['in', 'Input'],
      ['fc', 'Linear'],
      ['out', 'Output'],
    ]);
    expect(ed.edges()).toContainEqual({ source: 'in', target: 'fc', transform: 'flatten', params: {} });
    expect(ed.projectName()).toBe('Linear — Simple example');
    expect([priv().dataset(), priv().epochs(), priv().lr(), priv().trainExtra()['optimizer']]).toEqual(['mnist', 3, 0.05, 'sgd']);
    expect([priv().batchSize(), priv().valFraction(), priv().testFraction()]).toEqual([64, 0.2, 0.2]); // a new project's, and the example's own
    expect(nav().tab()).toBe('editor'); // the example is shown where it opened
    expect(host.querySelector('.notice')?.textContent).toContain('Opened the manual’s example: Linear — Simple example');
  });

  it('speaks Russian: the tabs, the "?" and what the example says', async () => {
    (host.querySelector('.lang-seg button[lang="ru"]') as HTMLButtonElement).click();
    await settle();
    expect([...host.querySelectorAll('.tab-seg button')].map((b) => b.textContent!.trim())).toEqual(['Редактор', 'Документация']);
    expect(nav().lang()).toBe('ru');
    expect(help('train/epochs')!.title).toBe('«Эпохи» в документации');
    (host.querySelector('.lang-seg button[lang="en"]') as HTMLButtonElement).click();
    await settle();
    expect(nav().lang()).toBe('en');
    expect(help('train/epochs')!.title).toBe('“Epochs” in the manual');
  });
});
