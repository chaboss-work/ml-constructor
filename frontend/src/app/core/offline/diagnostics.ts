/**
 * Stage 36.2 — every problem of a graph, explained, with one-click fixes (mlconstructor/diagnostics.py).
 *
 * diagnose() is what the editor calls after each edit: every problem at once (the tolerant plan, then the build,
 * then whether the chosen data would refuse the network), warnings for graphs that build but are probably wrong,
 * and for each the catalogue's words and ready fixes. A fix is only offered once it has been tried on a copy of
 * the graph and removed the problem; those leaving no problem at all come first, the editor-only ones last.
 */
import { entry, glossary, layerDefaults, maxFixes, maxTrainParams, optimizerById } from './catalog';
import { AUTO, MAX_AUTO_PARAMS, TRANSFORMS, makeTransform, projectionParams, resolveSingle } from './connections';
import {
  PortTarget, buildModel, connectionOptions, edgeSettingsMap, edgeSummary, ekey, planGraph, type BuildResult, type EdgeSummary, type GraphPlan,
} from './builder';
import { canonicalDatasetId, checkDataset, getDataset } from './datasets';
import { formulaFindings } from './formula-check';
import * as fx from './fx';
import { resolveTask, type TaskPlan } from './generative';
import { N_, plural, tr } from './i18n';
import { PyError, PyFloat, PyTuple, eq, f, float, floatRepr, floordiv, int, mod, num, prod, pyRound, str, truthy, type PyVal } from './py';
import { GraphError, fmt, type Fix, type Op, type Shape } from './shapes';
import type { GraphSpec, NodeSpec, Params } from './spec';
import type { LayerClass } from './layers/base';
import { getLayerCls } from './layers/registry';

/** problems found only when the modules are made (the plan cannot see them) */
const BUILD_CODES = new Set(['tie_no_embedding', 'tie_size']);
/** problems that concern the whole graph, not one node */
export const GLOBAL_CODES = new Set(['no_input', 'several_outputs', 'cycle', 'duplicate_id']);
/** what training on the chosen data would say */
const DATA_CODES = new Set([
  'dataset_shape', 'dataset_classes', 'dataset_needs_tokens', 'tokens_too_short', 'text_missing', 'text_too_short',
  'custom_missing', 'custom_too_many', 'custom_row_length', 'custom_value', 'custom_label', 'custom_label_range',
  'unknown_dataset', 'every_position', 'class_rows',
  'mapping_no_target', 'mapping_unknown_column', 'mapping_no_inputs', 'mapping_target_input', 'mapping_not_numeric',
  'mapping_missing', 'mapping_log_negative', 'regression_output',
  'candles_missing', 'candles_columns', 'candles_too_short',
]);
/** shape-preserving layers a class count passes through unchanged (walking back from the Output) */
const PASS_THROUGH = new Set(['ReLU', 'LeakyReLU', 'GELU', 'SiLU', 'Sigmoid', 'Tanh', 'Softmax', 'Dropout', 'LayerNorm', 'RMSNorm', 'BatchNorm1d']);
const RESET_CODES = new Set(['not_divisible', 'param_range', 'param_choice', 'param_list', 'settings_conflict']);

// Stage 34 — a growing network's outputs and the families whose layers learn (layers/growing.py)
const GRADIENT_OUTPUTS = new Set(['soft', 'rbf', 'distances', 'prototype']);
const OUTPUT_LABELS: Readonly<Record<string, string>> = {
  soft: 'Soft assignment',
  onehot: 'One-hot winner',
  rbf: 'RBF units',
  distances: 'Distances to the nearest',
  prototype: "The winner's prototype",
  cluster: "The winner's cluster",
  winner: "The winner's number",
};
const LEARNING_FAMILIES = new Set(['dense', 'conv', 'sequence', 'attention', 'norm', 'llm', 'diffusion', 'vision', '3d']);

// --------------------------------------------------------------------------- //
// What a fixer swallows (as the backend does) — told to a hook, for the tests
// --------------------------------------------------------------------------- //
let swallowHook: ((where: string, e: unknown) => void) | null = null;
export function onSwallowed(hook: ((where: string, e: unknown) => void) | null): void {
  swallowHook = hook;
}
function swallowed(where: string, e: unknown): void {
  swallowHook?.(where, e);
}
const pyErr = (e: unknown, ...types: string[]): boolean => e instanceof PyError && types.includes(e.pyType);
/** GraphError, or a PyError of one of `types` (what an `except (GraphError, …)` catches). */
const caught = (e: unknown, ...types: string[]): boolean => e instanceof GraphError || pyErr(e, ...types);

const get = (params: Params, name: string, def: PyVal = null): PyVal =>
  Object.prototype.hasOwnProperty.call(params, name) ? params[name] : def;
/** isinstance(v, int) — a bool is one too */
const isInt = (v: PyVal): v is number | boolean => (typeof v === 'number' && Number.isInteger(v)) || typeof v === 'boolean';
const isNumber = (v: PyVal): boolean => typeof v === 'number' || v instanceof PyFloat;
const sameList = (a: readonly PyVal[], b: readonly PyVal[]) => a.length === b.length && a.every((x, i) => x === b[i]);

// --------------------------------------------------------------------------- //
// The graph, as a fixer sees it
// --------------------------------------------------------------------------- //
class Ctx {
  readonly byId: Map<string, NodeSpec>;
  constructor(
    readonly spec: GraphSpec,
    readonly plan: GraphPlan | null = null,
  ) {
    this.byId = new Map(spec.nodes.map((n) => [n.id, n]));
  }
  type(nid: string | null | undefined): string {
    return this.byId.get(nid ?? '')?.type ?? '';
  }
  params(nid: string): Params {
    const n = this.byId.get(nid);
    return n ? { ...n.params } : {};
  }
  cls(nid: string | null | undefined): LayerClass | null {
    try {
      return getLayerCls(this.type(nid));
    } catch (e) {
      if (pyErr(e, 'KeyError')) return null;
      throw e;
    }
  }
  isSource(nid: string): boolean {
    const cls = this.cls(nid);
    return cls !== null && !cls.needsInput;
  }
  preds(nid: string | null | undefined): string[] {
    return this.spec.edges.filter(([, d]) => d === nid).map(([s]) => s);
  }
  succs(nid: string | null | undefined): string[] {
    return this.spec.edges.filter(([s]) => s === nid).map(([, d]) => d);
  }
  walk(start: string, step: (n: string) => string[]): Set<string> {
    const seen = new Set<string>();
    const queue = [...step(start)];
    while (queue.length) {
      const n = queue.shift()!;
      if (!seen.has(n)) {
        seen.add(n);
        queue.push(...step(n));
      }
    }
    return seen;
  }
  descendants(nid: string): Set<string> {
    return this.walk(nid, (n) => this.succs(n));
  }
  ancestors(nid: string): Set<string> {
    return this.walk(nid, (n) => this.preds(n));
  }
  newId(typeName: string, taken: Iterable<string> = []): string {
    return fx.freshId([...this.spec.nodes.map((n) => n.id), ...taken], typeName);
  }
  shape(nid: string | null | undefined): Shape | null {
    if (this.plan === null || nid === null || nid === undefined) return null;
    return this.plan.out_shapes.get(nid) ?? null;
  }
  outputNode(): string | null {
    const outs = this.spec.nodes.filter((n) => n.type === 'Output').map((n) => n.id);
    return outs.length === 1 ? outs[0] : null;
  }
  inputs(): string[] {
    return this.spec.nodes.filter((n) => this.isSource(n.id)).map((n) => n.id);
  }
  defaults(nid: string): Record<string, PyVal> {
    return this.cls(nid) !== null ? layerDefaults(this.type(nid)) : {};
  }
  /** The layer that sets how many scores the network gives: back from the Output to a Linear or an LM head. */
  widthLayer(): [string, string] | null {
    let node = this.outputNode();
    const seen = new Set<string>();
    while (node !== null && !seen.has(node)) {
      seen.add(node);
      const t = this.type(node);
      if (t === 'Linear') return [node, 'out_features'];
      if (t === 'LMHead') return [node, 'vocab'];
      const ps = this.preds(node);
      if (ps.length !== 1 || (!PASS_THROUGH.has(t) && t !== 'Output')) return null;
      node = ps[0];
    }
    return null;
  }
  widthFixes(k: number, why: string): Fix[] {
    const found = this.widthLayer();
    if (found === null) return [];
    const [nid, param] = found;
    return [fx.setParam(nid, param, int(k), tr('Give “{nid}” {k} outputs ({why})', { nid, k, why }))];
  }
}

type Key = readonly PyVal[];
function keyOf(exc: GraphError): Key {
  if (exc.code !== null && GLOBAL_CODES.has(exc.code)) return [exc.code];
  return [exc.code, exc.node_id, exc.edge ? [...exc.edge] : null, exc.inner];
}
const keyText = (k: Key): string => JSON.stringify(k);

// --------------------------------------------------------------------------- //
// Fixers: the fixes a problem's code calls for, made for the very graph
// --------------------------------------------------------------------------- //
type Fixer = (exc: GraphError, c: Ctx) => Fix[];

function inputShapeGuess(c: Ctx, root: string | null): number[] {
  const d = canonicalDatasetId(c.spec.train.dataset);
  if (d === 'mnist') return [1, 28, 28];
  if (d === 'cifar10') return [3, 32, 32];
  if (d === 'tokens' || d === 'text') return [16];
  const cls = root ? c.cls(root) : null;
  const category = cls !== null ? cls.category : '';
  if (c.type(root || '') === 'Embedding') return [16];
  if (category === 'conv' || category === 'pool' || ['BatchNorm2d', 'PatchEmbed'].includes(c.type(root || ''))) return [1, 28, 28];
  if (category === 'sequence' || category === 'attention' || category === 'llm') return [16, 32];
  return [784];
}

const fixNoInput: Fixer = (_exc, c) => {
  const roots = c.spec.nodes.filter((n) => !c.isSource(n.id) && !c.preds(n.id).length && n.type !== 'Output').map((n) => n.id);
  const root = roots.length ? roots[0] : null;
  const shape = inputShapeGuess(c, root);
  const nid = c.newId('Input');
  const ops: Op[] = [fx.opAddNode(nid, 'Input', { shape }, root)];
  if (root) ops.push(fx.opAddEdge(nid, root));
  return [fx.fix(tr('Add an Input ({shape})', { shape: fmt(shape) }) + (root ? tr(' before “{root}”', { root }) : ''), ...ops)];
};

function branchOf(c: Ctx, end: string, ends: string[]): string[] {
  const mine = new Set([...c.ancestors(end), end]);
  const others = new Set<string>();
  for (const e of ends) if (e !== end) for (const x of [...c.ancestors(e), e]) others.add(x);
  return c.spec.nodes.filter((n) => mine.has(n.id) && !others.has(n.id)).map((n) => n.id);
}

const fixSeveralOutputs: Fixer = (exc, c) => {
  const ends = ((exc.facts['ends'] as string[] | null) ?? []).map(String);
  if (ends.length < 2) return [];
  const outputs = ends.filter((e) => c.type(e) === 'Output');
  const keep = outputs.length ? outputs[0] : null;
  const cid = c.newId('Concat');
  const ops: Op[] = [fx.opAddNode(cid, 'Concat', { dim: 0 }, ends[0])];
  for (const e of ends) {
    if (c.type(e) === 'Output') for (const p of c.preds(e)) ops.push(fx.opRemoveEdge(p, e), fx.opAddEdge(p, cid));
    else ops.push(fx.opAddEdge(e, cid));
  }
  ops.push(...outputs.slice(1).map((e) => fx.opRemoveNode(e)));
  if (keep) ops.push(fx.opAddEdge(cid, keep));
  else {
    const oid = c.newId('Output', [cid]);
    ops.push(fx.opAddNode(oid, 'Output', {}, cid), fx.opAddEdge(cid, oid));
  }
  const join = fx.fix(tr('Join the ends with a Concat into one Output'), ...ops);
  const removals: Fix[] = [];
  for (const e of [...ends].reverse()) {
    const branch = branchOf(c, e, ends);
    if (branch.length)
      removals.push(
        fx.fix(tr('Remove the branch ending at “{e}” ({plural})', { e, plural: plural(branch.length, 'node') }), ...branch.map((b) => fx.opRemoveNode(b))),
      );
  }
  return outputs.length >= 2 ? [...removals.slice(0, 2), join] : [join, ...removals.slice(0, 2)];
};

const fixNoConnection: Fixer = (exc, c) => {
  const x = exc.node_id;
  if (!x || !c.byId.has(x)) return [];
  const below = new Set([...c.descendants(x), x]);
  const ends = c.spec.nodes
    .filter((n) => !below.has(n.id) && !c.succs(n.id).length && n.type !== 'Output' && !c.isSource(n.id))
    .map((n) => n.id);
  const inputs = c.inputs().filter((i) => !below.has(i));
  const candidates = [...[...ends].reverse(), ...inputs.filter((i) => !ends.includes(i))];
  const out = candidates.slice(0, 3).map((a) => fx.fix(tr('Connect “{a}” → “{x}”', { a, x }), fx.opAddEdge(a, x)));
  if (!c.succs(x).length && c.type(x) !== 'Output') out.unshift(fx.fix(tr('Delete “{x}”', { x }), fx.opRemoveNode(x)));
  return out;
};

const fixTooManyInputs: Fixer = (exc, c) => {
  const x = exc.node_id!;
  const ps = c.preds(x);
  if (ps.length < 2) return [];
  const out: Fix[] = [];
  for (const [merge, how] of [
    ['Add', tr('sum them')],
    ['Concat', tr('put them side by side')],
  ]) {
    const mid = c.newId(merge);
    const ops: Op[] = [fx.opAddNode(mid, merge, {}, x)];
    for (const p of ps) ops.push(fx.opRemoveEdge(p, x), fx.opAddEdge(p, mid));
    ops.push(fx.opAddEdge(mid, x));
    out.push(fx.fix(tr('Join them with {merge} ({how}), then into “{x}”', { merge, how, x }), ...ops));
  }
  out.push(fx.fix(tr('Keep only “{ps}” → “{x}”', { ps: ps[0], x }), ...ps.slice(1).map((p) => fx.opRemoveEdge(p, x))));
  return out;
};

const fixMergeNeedsTwo: Fixer = (exc, c) => {
  const m = exc.node_id;
  const ps = c.preds(m);
  if (!m || !c.byId.has(m)) return [];
  if (!ps.length) return [fx.fix(tr('Delete “{m}”', { m }), fx.opRemoveNode(m))];
  const p = ps[0];
  const below = new Set([...c.descendants(m), m]);
  const out: Fix[] = [];
  const back = c.preds(p).filter((q) => !below.has(q));
  if (back.length)
    out.push(fx.fix(tr('Connect “{back}” into “{m}” too (a skip connection around “{p}”)', { back: back[0], m, p }), fx.opAddEdge(back[0], m)));
  out.push(fx.fix(tr('Remove “{m}” and connect “{p}” straight on', { m, p }), fx.opRemoveNode(m, true)));
  return out;
};

function* permutations<T>(pool: readonly T[], r: number = pool.length): Generator<T[]> {
  const n = pool.length;
  if (r > n) return;
  const indices = [...Array(n).keys()];
  const cycles = Array.from({ length: r }, (_, i) => n - i);
  yield indices.slice(0, r).map((i) => pool[i]);
  while (n) {
    let i = r - 1;
    for (; i >= 0; i--) {
      cycles[i]--;
      if (cycles[i] === 0) {
        indices.push(...indices.splice(i, 1));
        cycles[i] = n - i;
      } else {
        const j = cycles[i];
        [indices[i], indices[n - j]] = [indices[n - j], indices[i]];
        yield indices.slice(0, r).map((k) => pool[k]);
        break;
      }
    }
    if (i < 0) return;
  }
}

function product<T>(lists: readonly (readonly T[])[]): T[][] {
  let out: T[][] = [[]];
  for (const l of lists) {
    const next: T[][] = [];
    for (const prefix of out) for (const x of l) next.push([...prefix, x]);
    out = next;
  }
  return out;
}

/** Shapes to try on the index-th input of x: the layer's own examples, then the usual ones — each once. */
function portTries(c: Ctx, x: string, index: number): number[][] {
  const plan = c.plan!;
  const node = plan.nodes.get(x)!;
  const ps = c.preds(x);
  const first = ps.length ? (plan.out_shapes.get(ps[0]) ?? null) : null;
  const tries: (readonly number[])[] = [...node.portExamples(index)];
  tries.push([1], ...c.inputs().filter((i) => plan.out_shapes.has(i)).map((i) => plan.out_shapes.get(i)!));
  if (first !== null) tries.push(first);
  tries.push([77, 768], [16, 64], [1, 64], [64]);
  const out: number[][] = [];
  for (const t of tries) {
    const s = t.map((d) => int(d));
    if (!out.some((o) => sameList(o, s))) out.push(s);
  }
  return out;
}

function portShape(c: Ctx, x: string, index: number): number[] | null {
  if (c.plan === null || !c.plan.nodes.has(x)) return null;
  const node = c.plan.nodes.get(x)!;
  for (const shape of portTries(c, x, index)) {
    try {
      node.checkPort(index, shape);
      return shape.map((d) => int(d));
    } catch (e) {
      if (caught(e, 'IndexError', 'ValueError', 'TypeError')) continue;
      throw e;
    }
  }
  return null;
}

/** 36.3 — the inputs training fills itself (the diffusion step, random noise): a new Input is how they get data. */
const MADE_PORTS = ['timestep', 'noise'];
/** 36.3 — converters on a connection into a free input, simplest first (diagnostics.py `_FEEDS`). */
const FEEDS: [string, Params][] = [
  ['none', {}],
  ['seq_pool', { mode: 'mean' }],
  ['to_sequence', { length: 1 }],
  ['image_to_sequence', { mode: 'rows' }],
  ['global_pool', { mode: 'avg' }],
  ['flatten', {}],
];

type PortNode = NonNullable<GraphPlan['nodes'] extends Map<string, infer N> ? N : never>;

/** Whether the i-th input of node takes shape as it is. */
function takes(node: PortNode, i: number, shape: readonly number[]): boolean {
  try {
    node.checkPort(i, shape);
    return true;
  } catch (e) {
    if (caught(e, 'ValueError', 'TypeError', 'IndexError')) return false;
    throw e;
  }
}

/** Where the connections a several-input layer has can go, best first: the inputs they take and the shapes they
 *  arrive with (diagnostics.py `_placements`). */
function placements(c: Ctx, x: string, ports: string[], ps: string[]): [number[], number[][]][] {
  const plan = c.plan!;
  const node = plan.nodes.get(x)!;
  const settings = new Map(c.spec.edge_settings.map((s) => [`${s.source}\u0000${s.target}`, [s.transform, { ...(s.params ?? {}) }] as [string, Params]]));
  const arrives = (i: number, p: string): number[] | null => {
    const [kind, params] = settings.get(`${p}\u0000${x}`) ?? [AUTO, {}];
    try {
      return [...resolveSingle(kind, params, plan.out_shapes.get(p)!, new PortTarget(node, i), [p, x]).out_shape];
    } catch (e) {
      if (caught(e, 'ValueError', 'TypeError', 'IndexError')) return null;
      throw e;
    }
  };
  const out: [number, boolean, number[], number[][]][] = [];
  for (const slots of permutations([...Array(ports.length).keys()], ps.length)) {
    const shapes = slots.map((i, k) => arrives(i, ps[k]));
    if (shapes.some((s) => s === null)) continue;
    const fit = slots.reduce((a, i, k) => a + (takes(node, i, plan.out_shapes.get(ps[k])!) ? 1 : 0), 0);
    const sortedSlots = [...slots].sort((a, b) => a - b);
    out.push([-fit, !sameList(slots, sortedSlots), slots, shapes as number[][]]);
  }
  out.sort((a, b) => {
    if (a[0] !== b[0]) return a[0] - b[0];
    if (a[1] !== b[1]) return a[1] ? 1 : -1;
    for (let i = 0; i < Math.min(a[2].length, b[2].length); i++) if (a[2][i] !== b[2][i]) return a[2][i] - b[2][i];
    return a[2].length - b[2].length;
  });
  return out.map(([, , slots, shapes]) => [slots, shapes]);
}

/** When the connections a layer has move to other inputs: the edit that puts them there, and the words for it. */
function reordered(x: string, ports: string[], ps: string[], slots: number[], source: string[]): [Op[], string] {
  if (sameList(source, [...ps, ...source.filter((s) => !ps.includes(s))])) return [[], ''];
  const pairs = slots.map((i, k) => [i, ps[k]] as [number, string]).sort((a, b) => a[0] - b[0] || (a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0));
  const words = pairs
    .filter(([i, p]) => i !== ps.indexOf(p))
    .map(([i, p]) => tr(' (“{src}” stays on “{port}”)', { src: p, port: ports[i] }))
    .join('');
  return [[fx.opReorderInputs(x, source)], words];
}

/** The missing inputs of a several-input layer, connected so that the layer builds (08.12 fix-up). Without
 *  newInputs (36.3) only the inputs training fills itself get a new Input; the others, a loose one. */
function portsFitted(c: Ctx, x: string, ports: string[], ps: string[], newInputs = true): Fix[] {
  const plan = c.plan;
  if (plan === null || !plan.nodes.has(x) || ports.length > 4 || ps.some((p) => !plan.out_shapes.has(p))) return [];
  const node = plan.nodes.get(x)!;
  const n = ports.length;
  const below = new Set([...c.descendants(x), x]);
  const loose = c.inputs().filter((i) => !c.succs(i).length && !below.has(i) && plan.out_shapes.has(i));
  for (const [slots, shapes] of placements(c, x, ports, ps)) {
    const free = [...Array(n).keys()].filter((i) => !slots.includes(i));
    const options: [string | null, number[]][][] = [];
    for (const i of free) {
      const opts: [string | null, number[]][] = loose
        .filter((src) => takes(node, i, plan.out_shapes.get(src)!))
        .map((src) => [src, [...plan.out_shapes.get(src)!]] as [string, number[]]);
      if (newInputs || MADE_PORTS.includes(ports[i]))
        opts.push(...portTries(c, x, i).filter((sh) => takes(node, i, sh)).map((sh) => [null, sh] as [null, number[]]));
      options.push(opts.slice(0, 6));
    }
    for (const combo of product(options)) {
      const used = combo.map(([src]) => src).filter((s): s is string => !!s);
      if (used.length !== new Set(used).size) continue;
      const full: number[][] = new Array(n).fill(null);
      slots.forEach((i, k) => (full[i] = shapes[k]));
      free.forEach((i, k) => (full[i] = combo[k][1]));
      try {
        node.outShapePorts(full);
      } catch (e) {
        if (caught(e, 'ValueError', 'TypeError', 'IndexError', 'ZeroDivisionError')) continue;
        throw e;
      }
      const ops: Op[] = [];
      const names: string[] = [];
      const taken = new Set<string>();
      const source: string[] = new Array(n).fill('');
      slots.forEach((i, k) => (source[i] = ps[k]));
      free.forEach((i, k) => {
        let [src] = combo[k];
        const sh = combo[k][1];
        if (src === null) {
          src = c.newId('Input', taken);
          taken.add(src);
          ops.push(fx.opAddNode(src, 'Input', { shape: sh.map((d) => int(d)), name: ports[i] }, x));
          names.push(tr('a new Input for “{port}” ({shape})', { port: ports[i], shape: fmt(sh) }));
        } else names.push(tr('“{src}” as “{port}”', { src, port: ports[i] }));
        ops.push(fx.opAddEdge(src, x));
        source[i] = src;
      });
      const [more, words] = reordered(x, ports, ps, slots, source);
      return [fx.fix(tr('Connect ') + names.join(', ') + words, ...ops, ...more)];
    }
  }
  return [];
}

/** The nodes joined to x, nearest first: by how many connections (either way) lead from it to them. */
function near(c: Ctx, x: string): string[] {
  const seen = new Set([x]);
  const order: string[] = [];
  const queue = [x];
  while (queue.length) {
    const n = queue.shift()!;
    for (const m of [...c.preds(n), ...c.succs(n)]) {
      if (!seen.has(m)) {
        seen.add(m);
        order.push(m);
        queue.push(m);
      }
    }
  }
  return order;
}

/** The simplest converter that makes shape fit the i-th input of node: its place in FEEDS, the transform and its
 *  parameters, and the shape it gives — or null. */
function feed(node: PortNode, i: number, shape: readonly number[]): [number, string, Params, number[]] | null {
  for (let k = 0; k < FEEDS.length; k++) {
    const [kind, params] = FEEDS[k];
    let out: number[];
    try {
      if (!TRANSFORMS.get(kind)!.accepts([...shape])) continue;
      out = makeTransform(kind, params).outShape([...shape]).map((d) => int(d));
    } catch (e) {
      if (caught(e, 'ValueError', 'TypeError', 'IndexError', 'ZeroDivisionError')) continue;
      throw e;
    }
    if (takes(node, i, out)) return [k, kind, { ...params }, out];
  }
  return null;
}

/** 36.3 (the author, 21.12: a converter between the layers, not Inputs with no data in them) — the free inputs of a
 *  several-input layer fed with data the network already has (diagnostics.py `_fed`). */
function fed(c: Ctx, x: string, ports: string[], ps: string[]): Fix[] {
  const plan = c.plan;
  if (plan === null || !plan.nodes.has(x) || ports.length > 4 || !ps.length || ps.length >= ports.length) return [];
  const node = plan.nodes.get(x)!;
  const n = ports.length;
  let slots: number[];
  let shapes: (number[] | null)[];
  if (ps.every((p) => plan.out_shapes.has(p))) {
    const placed = placements(c, x, ports, ps);
    if (!placed.length) return [];
    [slots, shapes] = placed[0];
  } else {
    // a connection broken upstream (its shape unknown): the connections keep their order
    slots = [...Array(ps.length).keys()];
    shapes = new Array(ps.length).fill(null);
  }
  const free = [...Array(n).keys()].filter((i) => !slots.includes(i));
  const data = free.filter((i) => !MADE_PORTS.includes(ports[i]));
  if (!data.length) return []; // only inputs training fills itself are free: a new Input each (the fix-up's)
  const made = new Map<number, number[]>();
  for (const i of free) {
    if (data.includes(i)) continue;
    const sh = portTries(c, x, i).find((s) => takes(node, i, s));
    if (sh === undefined) return [];
    made.set(i, sh.map((d) => int(d)));
  }
  const base: (number[] | null)[] = new Array(n).fill(null);
  const source: string[] = new Array(n).fill('');
  slots.forEach((i, k) => {
    base[i] = shapes[k];
    source[i] = ps[k];
  });
  for (const [i, sh] of made) base[i] = sh;

  const builds = (fills: Map<number, number[]>): boolean => {
    const full = base.map((b, i) => fills.get(i) ?? b);
    if (full.some((s) => s === null)) return true; // each input takes what it gets; the whole layer is tried later
    try {
      node.outShapePorts(full as number[][]);
      return true;
    } catch (e) {
      if (caught(e, 'ValueError', 'TypeError', 'IndexError', 'ZeroDivisionError')) return false;
      throw e;
    }
  };
  const fix = (fills: Map<number, [string, Op[], string]>): Fix => {
    const ops: Op[] = [];
    const names: string[] = [];
    const src = [...source];
    const taken = new Set<string>();
    for (const i of free) {
      const sh = made.get(i);
      if (sh !== undefined) {
        const nid = c.newId('Input', taken);
        taken.add(nid);
        ops.push(fx.opAddNode(nid, 'Input', { shape: sh, name: ports[i] }, x), fx.opAddEdge(nid, x));
        names.push(tr('a new Input for “{port}” ({shape})', { port: ports[i], shape: fmt(sh) }));
        src[i] = nid;
      } else {
        const [s, more, words] = fills.get(i)!;
        src[i] = s;
        ops.push(...more);
        names.push(words);
      }
    }
    const [more, words] = reordered(x, ports, ps, slots, src);
    return fx.fix(tr('Connect ') + names.join(', ') + words, ...ops, ...more);
  };

  const out: Fix[] = [];
  // 1) a layer nearby (not after this one, not connected to it yet): its output through a converter on the connection
  const below = new Set([...c.descendants(x), x]);
  const nearby = near(c, x).filter(
    (s) => !below.has(s) && !ps.includes(s) && plan.out_shapes.has(s) && c.type(s) !== 'Output' && (c.succs(s).length > 0 || !c.isSource(s)),
  );
  // (its output in use, converter's place, nearness, source) for the first input: a branch whose output goes
  // nowhere comes first — its data waits for a use (the author's graph, 21.12: an MLP beside the attention)
  const ranked: [number, number, number, string][] = [];
  nearby.forEach((s, k) => {
    const f = feed(node, data[0], plan.out_shapes.get(s)!);
    if (f !== null) ranked.push([c.succs(s).length ? 1 : 0, f[0], k, s]);
  });
  ranked.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  const rankedIds = new Set(ranked.map((r) => r[3]));
  const shown: number[][] = [];
  for (const [, , , s0] of ranked) {
    if (shown.length >= 2) break;
    const s0Shape = [...plan.out_shapes.get(s0)!];
    if (shown.some((sh) => sameList(sh, s0Shape))) continue;
    const fills = new Map<number, number[]>();
    const words = new Map<number, [string, Op[], string]>();
    const used = new Set<string>();
    for (const i of data) {
      let pick: [string, [number, string, Params, number[]]] | null = null;
      const tries = i === data[0] ? [s0] : [...ranked.map((r) => r[3]), ...nearby.filter((t) => !rankedIds.has(t))];
      for (const s of tries) {
        if (used.has(s)) continue;
        const f = feed(node, i, plan.out_shapes.get(s)!);
        if (f !== null) {
          pick = [s, f];
          break;
        }
      }
      if (pick === null) break;
      const [s, [, kind, params, sh]] = pick;
      used.add(s);
      fills.set(i, sh);
      const edits = [fx.opAddEdge(s, x), ...(kind !== 'none' ? [fx.opSetTransform(s, x, kind, params)] : [])];
      const said =
        kind === 'none'
          ? tr('“{src}” as “{port}”', { src: s, port: ports[i] })
          : tr('“{src}” as “{port}” through “{label}” ({shape})', { src: s, port: ports[i], label: tr(TRANSFORMS.get(kind)!.label), shape: fmt(sh) });
      words.set(i, [s, edits, said]);
    }
    if (words.size !== data.length || !builds(fills)) continue;
    shown.push(s0Shape);
    out.push(fix(words));
  }
  // 2) the data its first input gets, through a converter and a new Linear — for the inputs after the first
  const m = slots.includes(0) ? source[0] : '';
  const fills = new Map<number, number[]>();
  const words = new Map<number, [string, Op[], string]>();
  const taken = new Set<string>();
  for (const i of plan.out_shapes.has(m) && data[0] > 0 ? data : []) {
    const f = feed(node, i, plan.out_shapes.get(m)!);
    if (f === null || f[3].length > 2) break; // no picture through a Linear: its last axis is the picture's width
    const [, kind, params, sh] = f;
    const conv = c.newId('Linear', taken);
    taken.add(conv);
    const lin: Params = { out_features: int(sh[sh.length - 1]), ...(sh.length > 1 ? { per_token: true } : {}) };
    const edits = [
      fx.opAddNode(conv, 'Linear', lin, x),
      fx.opAddEdge(m, conv),
      ...(kind !== 'none' ? [fx.opSetTransform(m, conv, kind, params)] : []),
      fx.opAddEdge(conv, x),
    ];
    const said =
      kind === 'none'
        ? tr('“{src}” as “{port}” too, through a new Linear ({shape})', { src: m, port: ports[i], shape: fmt(sh) })
        : tr('“{src}” as “{port}” too, through “{label}” and a new Linear ({shape})', {
            src: m,
            port: ports[i],
            label: tr(TRANSFORMS.get(kind)!.label),
            shape: fmt(sh),
          });
    fills.set(i, sh);
    words.set(i, [conv, edits, said]);
  }
  if (words.size && words.size === data.length && builds(fills)) out.push(fix(words));
  return out;
}

const fixPorts: Fixer = (exc, c) => {
  const x = exc.node_id;
  if (!x || !c.byId.has(x)) return [];
  const ports = ((exc.facts['ports'] as string[] | null) ?? []).map(String);
  const ps = c.preds(x);
  if (!ports.length) return [];
  if (ps.length > ports.length) {
    const extra = ps.slice(ports.length);
    return [
      fx.fix(
        (extra.length > 1 ? tr('Remove the extra connections from ') : tr('Remove the extra connection from ')) + extra.map((e) => `“${e}”`).join(', '),
        ...extra.map((e) => fx.opRemoveEdge(e, x)),
      ),
    ];
  }
  // 36.3: the network's own data first (an Input of yours that fits, then other layers' outputs and the first
  // input's data through converters); new Inputs only for what training fills, or when nothing else fits
  const fromData = fed(c, x, ports, ps);
  if (fromData.length) return [...portsFitted(c, x, ports, ps, false), ...fromData];
  const fitted = portsFitted(c, x, ports, ps);
  if (fitted.length) return fitted;
  const below = new Set([...c.descendants(x), x]);
  const loose = c.inputs().filter((i) => !c.succs(i).length && !below.has(i));
  const ops: Op[] = [];
  const names: string[] = [];
  const taken = new Set<string>();
  const missing = ports.slice(ps.length);
  for (let k = 0; k < missing.length; k++) {
    const port = missing[k];
    if (loose.length) {
      const src = loose.shift()!;
      ops.push(fx.opAddEdge(src, x));
      names.push(tr('“{src}” as “{port}”', { src, port }));
      continue;
    }
    const shape = portShape(c, x, ps.length + k);
    if (shape === null) return [];
    const nid = c.newId('Input', taken);
    taken.add(nid);
    ops.push(fx.opAddNode(nid, 'Input', { shape, name: port }, x), fx.opAddEdge(nid, x));
    names.push(tr('a new Input for “{port}” ({shape})', { port, shape: fmt(shape) }));
  }
  return ops.length ? [fx.fix(tr('Connect ') + names.join(', '), ...ops)] : [];
};

function presetText(params: Params): string {
  const keys = Object.keys(params);
  if (!keys.length) return '';
  if ('shape' in params) return fmt((params['shape'] as number[]).map((d) => num(d)));
  if ('channels' in params) return `${str(params['channels'])}×${str(params['height'] ?? null)}×${str(params['width'] ?? null)}`;
  return keys.map((k) => `${k} ${str(params[k])}`).join(', ');
}

function setTransformFix(s: string, t: string, kind: string, label: string, params: Params): Fix {
  const extra = presetText(params);
  return fx.fix(tr('Set the connection {s} → {t} to “{label}”', { s, t, label }) + (extra ? ` (${extra})` : ''), fx.opSetTransform(s, t, kind, params));
}

/** The connection inspector's transforms that make s -> t fit. */
function edgeOptions(c: Ctx, s: string, t: string, limit = 3): Fix[] {
  let opts;
  try {
    opts = connectionOptions(c.spec, s, t);
  } catch (e) {
    swallowed('edge options', e);
    return [];
  }
  const out: Fix[] = [];
  for (const o of opts.options) {
    if (!o.fits || o.transform === opts.current) continue;
    const params: Params = o.presets.length ? { ...o.presets[0] } : {};
    const shape = params['shape'];
    if (o.transform === 'project' && opts.in_shape && truthy(shape ?? null) && projectionParams(opts.in_shape, (shape as number[]).map((d) => num(d))) > MAX_AUTO_PARAMS)
      continue;
    out.push(setTransformFix(s, t, o.transform, o.label, params));
  }
  return out.slice(0, limit);
}

/** 27.12 — the transforms that lay the same numbers out another way: no weights, nothing dropped */
const REFOLDS = new Set(['to_image', 'image_to_sequence', 'to_sequence']);

/** 27.12 — the size that does not fit `x` was often set further up, by a connection that folded the numbers: a 32×96
 * sequence read as a 1×32×96 picture gives 2×6 patches, and no patch size makes them a square. Going up through
 * single-input layers, the nearest such connection, with the first other way to fold the same numbers after which `x`
 * works. */
function refoldAbove(c: Ctx, x: string, links = 3): Fix[] {
  let cur = x;
  for (let above = 0; above <= links; above++) {
    const ps = c.preds(cur);
    const node = c.plan?.nodes.get(cur);
    if (!node || ps.length !== 1 || node.inputPorts().length) return [];
    const r = c.plan!.edges.get(ekey(ps[0], cur));
    if (above && r && REFOLDS.has(r.transform.kind)) {
      // (its own connection: edgeOptions)
      const now = r.transform.resolvedParams(r.in_shape);
      const cls = TRANSFORMS.get(r.transform.kind)!;
      for (const params of cls.presets(r.in_shape)) {
        if (eq(params, now)) continue;
        const f = setTransformFix(ps[0], cur, r.transform.kind, tr(cls.label), { ...params });
        try {
          if (planGraph(fx.applyFix(c.spec, f), true).out_shapes.has(x)) return [f];
        } catch (e) {
          if (!caught(e, 'ValueError', 'TypeError')) throw e;
        }
      }
    }
    cur = ps[0];
  }
  return [];
}

/** 27.12 — the Patch embedding whose tokens reach `x` one for one: its id, its rows and columns of patches, and whether
 * it puts a class token in front. null when a layer on the way changes how many there are. */
function patchSource(c: Ctx, x: string): [cut: string, rows: number, columns: number, classToken: boolean] | null {
  let cur = x;
  let count: number | null = null;
  for (;;) {
    const at = c.plan?.nodes.get(cur);
    if (!at || at.isMerge || !c.preds(cur).length) return null;
    cur = c.preds(cur)[0]; // a several-input layer's tokens come first
    const shape = c.shape(cur);
    if (shape === null || shape.length !== 2 || (count !== null && count !== shape[0])) return null;
    count = shape[0];
    if (c.type(cur) === 'PatchEmbed') {
      const node = c.plan!.nodes.get(cur)!;
      const picture = c.plan!.node_in.get(cur)!;
      const patch = int(node.p('patch_size', 16));
      return [cur, floordiv(picture[1], patch), floordiv(picture[2], patch), truthy(node.p('cls_token', false))];
    }
  }
}

/** 27.12 — an Unpatchify that cannot put its tokens together: the fixes to offer first, and those to offer last. */
function fixPatches(c: Ctx, x: string): [first: Fix[], last: Fix[]] {
  /** 27.12 — the most square rectangle n patches make: 12 -> 3×4. null when they only make a strip. */
  const rectangle = (n: number): [rows: number, columns: number] | null => {
    for (let r = Math.floor(Math.sqrt(n)); r > 1; r--) if (mod(n, r) === 0) return [r, floordiv(n, r)];
    return null;
  };
  if (c.plan === null || c.type(x) !== 'Unpatchify' || c.preds(x).length !== 1) return [[], []];
  const before = c.preds(x)[0];
  const got = c.shape(before);
  if (got === null || (got.length !== 2 && got.length !== 3)) return [[], []];
  const node = c.plan.nodes.get(x)!;
  const patch = int(node.p('patch_size', 2));
  const want = patch * patch * int(node.p('channels', 4));
  let given = 0;
  try {
    const rowsGiven = node.p('rows', 0);
    given = int(truthy(rowsGiven) ? rowsGiven : 0);
  } catch (e) {
    if (!pyErr(e, 'TypeError', 'ValueError')) throw e; // not a number: told once the tokens fit
  }
  if (got.length === 3) {
    // a whole picture: cut it into patches first
    if (mod(got[1], patch) || mod(got[2], patch)) return [[], []];
    const rows = got[1] !== got[2] ? floordiv(got[1], patch) : 0;
    return [
      [
        fx.fix(
          tr('Insert a PatchEmbed between “{s}” and “{x}”: it cuts the picture into {p}×{p} patches', { s: before, x, p: patch }),
          fx.opInsertNode(before, x, c.newId('PatchEmbed'), 'PatchEmbed', { patch_size: patch, dim: want, position: 'none' }),
          ...(rows !== given ? [fx.opSetParam(x, 'rows', rows)] : []),
        ),
      ],
      [],
    ];
  }
  const source = patchSource(c, x);
  if (got[1] !== want) {
    // the tokens hold another number of numbers: the layer before it can make them so
    const also: Op[] = [];
    let tail = '';
    const whole = given ? mod(got[0], given) === 0 : Math.floor(Math.sqrt(got[0])) ** 2 === got[0];
    const lie = source === null ? rectangle(got[0]) : source[3] ? null : [source[1], source[2]];
    if (!whole && lie !== null) {
      // and there are not as many as it takes: both at once
      also.push(fx.opSetParam(x, 'rows', lie[0]));
      tail = tr(', and put the patches together as {rows}×{columns}', { rows: lie[0], columns: lie[1] });
    }
    const first: Fix[] = [];
    const last: Fix[] = [];
    const width = c.type(before) === 'PatchEmbed' ? 'dim' : c.type(before) === 'Linear' ? 'out_features' : null;
    if (width !== null)
      first.push(fx.fix(tr('Make the tokens of “{p}” {d} numbers long', { p: before, d: want }) + tail, fx.opSetParam(before, width, want), ...also));
    if (mod(got[1], patch * patch) === 0) {
      const value = floordiv(got[1], patch * patch);
      last.push(fx.fix(tr('Set “{label}” to {value}', { label: tr('Image channels'), value }) + tail, fx.opSetParam(x, 'channels', value), ...also));
    }
    return [first, last];
  }
  const others = given ? fx.divisorFixes(node, 'rows', got[0], given, ['patch', N_(' a row')]) : [];
  if (source === null) {
    const lie = given ? null : rectangle(got[0]);
    const put = lie && fx.fix(tr('Put the patches together as {rows}×{columns}', { rows: lie[0], columns: lie[1] }), fx.opSetParam(x, 'rows', lie[0]));
    return [[...others, ...(put ? [put] : [])], []];
  }
  const [cut, rows, columns, classToken] = source;
  const ops: Op[] = classToken ? [fx.opSetParam(cut, 'cls_token', false)] : [];
  let label: string;
  if (rows !== columns) {
    ops.push(fx.opSetParam(x, 'rows', rows));
    label = classToken
      ? tr('Leave out the class token of “{p}” and put the patches together as {rows}×{columns}, the way it cut them', { p: cut, rows, columns })
      : tr('Put the patches together as {rows}×{columns}, the way “{p}” cut them', { p: cut, rows, columns });
  } else {
    if (given) ops.push(fx.opSetParam(x, 'rows', 0));
    label = classToken ? tr('Leave out the class token of “{p}”', { p: cut }) : tr('Set “{label}” to {value}', { label: tr('Rows of patches'), value: 0 });
  }
  return [[...(ops.length ? [fx.fix(label, ...ops)] : []), ...others], []];
}

/** Stage 39 — what a layer's output usually is, in the words of the inputs it goes to. */
const SENDS: Readonly<Record<string, readonly string[]>> = {
  AddNoise: ['noisy', 'latent'],
  VAEEncoder: ['clean', 'latent'],
  UNet2D: ['predicted', 'noise'],
  TimestepEmbedding: ['condition'],
  TriplaneTokens: ['triplane'],
  TriplaneTransformer: ['triplane'],
  TriplaneUpsample: ['triplane'],
};

const wordsOf = (text: string): Set<string> => new Set(text.toLowerCase().split(/[^0-9a-zа-яё]+/).filter((w) => w));

/** Stage 39 — does what `src` sends look like the input `port`: its id (an Input: or its name) says so — a word of
 * the port, the start of one, or one with an ending — or its layer's output usually goes there. */
function looksLike(c: Ctx, src: string, port: string): boolean {
  const want = wordsOf(port);
  const node = c.byId.get(src);
  const said = wordsOf(src);
  if (node !== undefined && node.type === 'Input') {
    const name = (node.params ?? {})['name'];
    for (const w of wordsOf(name !== undefined && name !== null && truthy(name) ? str(name) : '')) said.add(w);
  }
  for (const w of said)
    for (const p of want) if (w === p || (w.length >= 4 && p.startsWith(w)) || (p.length >= 4 && w.startsWith(p))) return true;
  const sends = node !== undefined && Object.prototype.hasOwnProperty.call(SENDS, node.type) ? SENDS[node.type] : [];
  return sends.some((w) => want.has(w));
}

type PortOrder = [number, number, string[]];

/** Stage 39 — every order of a several-input layer's connections that fits (each connection keeps its own
 * transform), best first: the most inputs that look like their port, then the most connections left where they are. */
function portOrders(c: Ctx, x: string): PortOrder[] {
  const plan = c.plan;
  if (plan === null || !plan.nodes.has(x)) return [];
  const node = plan.nodes.get(x)!;
  const ports = node.inputPorts();
  const ps = c.preds(x);
  if (!ports.length || ps.length !== ports.length || ps.length > 4 || ps.some((p) => !plan.out_shapes.has(p))) return [];
  const settings = edgeSettingsMap(c.spec);
  const out: PortOrder[] = [];
  for (const order of permutations(ps)) {
    try {
      const shapes = order.map((p, i) => {
        const [kind, params] = settings.get(ekey(p, x)) ?? [AUTO, {}];
        return resolveSingle(kind, params, plan.out_shapes.get(p)!, new PortTarget(node, i), [p, x]).out_shape;
      });
      node.outShapePorts(shapes);
    } catch (e) {
      if (caught(e, 'ValueError', 'TypeError', 'IndexError')) continue;
      throw e;
    }
    let meaning = 0;
    let kept = 0;
    order.forEach((p, i) => {
      if (looksLike(c, p, ports[i])) meaning += 1;
      if (p === ps[i]) kept += 1;
    });
    out.push([meaning, kept, order]);
  }
  return out.sort((a, b) => b[0] - a[0] || b[1] - a[1]);
}

function orderText(order: readonly string[], ports: readonly string[]): string {
  return order.map((p, i) => tr('{p} as “{port}”', { p, port: ports[i] })).join(' → ');
}

function reorderFix(c: Ctx, x: string, order: readonly string[]): Fix {
  const ports = c.plan!.nodes.get(x)!.inputPorts();
  return fx.fix(tr('Reconnect its inputs in this order: ') + orderText(order, ports), fx.opReorderInputs(x, [...order]));
}

/** A several-input layer whose inputs fit in another order: reconnect them so — the order whose inputs look most
 * like their ports (Stage 39); when two orders look alike, both, to choose from. */
function fixPortOrder(c: Ctx, x: string): Fix[] {
  const ps = c.preds(x);
  const orders = portOrders(c, x).filter((t) => !sameList(t[2], ps));
  const picks = [...orders.slice(0, 1), ...orders.slice(1, 2).filter((t) => t[0] === orders[0][0])];
  return picks.map(([, , order]) => reorderFix(c, x, order));
}

/** wrong_rank / wrong_shape / pinned_transform / no_auto_transform / transform_param */
const fixShape: Fixer = (exc, c) => {
  const out: Fix[] = [];
  const x = exc.node_id;
  if (x && exc.inner === null) out.push(...fixPortOrder(c, x));
  const single =
    x !== null && exc.inner === null && c.plan !== null && c.plan.nodes.has(x) && c.preds(x).length === 1 && !c.plan.nodes.get(x)!.inputPorts().length;
  if (exc.edge) {
    const [first, last] = single && exc.code === 'no_auto_transform' ? fixPatches(c, x!) : [[], []];
    out.push(...first, ...edgeOptions(c, exc.edge[0], exc.edge[1]), ...last);
  } else if (single) {
    const own = edgeOptions(c, c.preds(x)[0], x!);
    const [first, last] = exc.code === 'wrong_shape' ? fixPatches(c, x!) : [[], []];
    const above = exc.code === 'wrong_shape' ? refoldAbove(c, x!) : [];
    const learned = (g: Fix): boolean => g.ops.some((o) => o['transform'] === 'project'); // adds weights: after the rest
    out.push(...first, ...own.filter((g) => !learned(g)), ...above, ...own.filter(learned), ...last);
  }
  if (exc.inner !== null && exc.code === 'wrong_rank') {
    const i = exc.inner;
    out.push(fx.fix(tr('Insert a Flatten inside the block, before layer {v}', { v: i + 1 }), fx.opAddInner(x!, 'Flatten', {}, i)));
  }
  return out;
};

function tooBigProjection(f: Fix, shape: Shape | null | undefined): boolean {
  for (const o of f.ops) {
    if (o['op'] === 'set_transform' && o['transform'] === 'project' && shape && shape.length) {
      const params = (o['params'] as Params | null) || {};
      const target = ((params['shape'] as number[] | null) || []).map((d) => num(d));
      if (target.length && projectionParams(shape, target) > MAX_AUTO_PARAMS) return true;
    }
  }
  return false;
}

const fixMergeShapes: Fixer = (exc, c) => {
  const m = exc.node_id!;
  const ps = c.preds(m);
  const shapes = new Map(ps.map((p) => [p, c.shape(p)]));
  const out: Fix[] = [];
  if (c.type(m) === 'Add' && ps.length >= 2 && [...shapes.values()].every((s) => s !== null && s.length > 0)) {
    const ref = shapes.get(ps[0])!;
    for (const p of ps.slice(1)) {
      const sh = shapes.get(p)!;
      if (sameList(sh, ref)) continue;
      if (prod(sh) === prod(ref))
        out.push(
          fx.fix(tr('Reshape “{p}” to {ref} on its way into “{m}”', { p, ref: fmt(ref), m }), fx.opSetTransform(p, m, 'reshape', { shape: [...ref] })),
        );
      else if (projectionParams(sh, ref) <= MAX_AUTO_PARAMS)
        out.push(
          fx.fix(tr('Project “{p}” to {ref} on its way into “{m}” (learns a Linear)', { p, ref: fmt(ref), m }), fx.opSetTransform(p, m, 'project', { shape: [...ref] })),
        );
    }
    const cid = c.newId('Concat');
    const ops: Op[] = [fx.opAddNode(cid, 'Concat', {}, m), ...ps.map((p) => fx.opAddEdge(p, cid))];
    ops.push(...c.succs(m).map((s) => fx.opAddEdge(cid, s)), fx.opRemoveNode(m));
    out.push(fx.fix(tr('Use a Concat instead of “{m}” (put the branches side by side)', { m }), ...ops));
  }
  for (const p of ps) out.push(...edgeOptions(c, p, m, 2).filter((f) => !tooBigProjection(f, shapes.get(p))).slice(0, 1));
  return out;
};

const fixTooSmall: Fixer = (exc, c) => {
  const x = exc.node_id;
  if (!x || exc.inner !== null || c.preds(x).length !== 1 || !c.succs(x).length) return [];
  return [fx.fix(tr('Delete “{x}” (connect straight through)', { x }), fx.opRemoveNode(x, true))];
};

const fixOutputNotClasses: Fixer = (_exc, c) => {
  const outId = c.outputNode();
  const ps = outId ? c.preds(outId) : [];
  if (!ps.length) return [];
  const k = getDataset(c.spec.train.dataset).fixed_classes || 10;
  const fid = c.newId('Flatten');
  const lid = c.newId('Linear', [fid]);
  return [
    fx.fix(
      tr('End with a Flatten and a Linear of {k} outputs', { k }),
      fx.opInsertNode(ps[0], outId!, fid, 'Flatten'),
      fx.opInsertNode(fid, outId!, lid, 'Linear', { out_features: k }),
    ),
  ];
};

/** The last resort for a setting gone wrong: the layer's default settings. */
const fixReset: Fixer = (exc, c) => {
  const x = exc.node_id;
  if (!x || exc.inner !== null || !c.byId.has(x)) return [];
  const current = c.params(x);
  const ops = Object.entries(c.defaults(x))
    .filter(([k, v]) => k !== 'name' && !pyEq(get(current, k), v))
    .map(([k, v]) => fx.opSetParam(x, k, v));
  return ops.length ? [fx.fix(tr('Reset “{x}” to its default settings', { x }), ...ops)] : [];
};

/** Python's == of two plain values (a list never equals a tuple). */
function pyEq(a: PyVal, b: PyVal): boolean {
  const scalar = (v: PyVal) => typeof v === 'number' || typeof v === 'boolean' || v instanceof PyFloat;
  if (scalar(a) && scalar(b)) return num(a) === num(b);
  if ((a === null || a === undefined) && (b === null || b === undefined)) return true;
  if (a instanceof PyTuple || b instanceof PyTuple) {
    if (!(a instanceof PyTuple && b instanceof PyTuple)) return false;
    return a.items.length === b.items.length && a.items.every((x, i) => pyEq(x, b.items[i]));
  }
  if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((x, i) => pyEq(x, (b as PyVal[])[i]));
  if (a && b && typeof a === 'object' && typeof b === 'object' && !Array.isArray(a) && !Array.isArray(b) && !(a instanceof PyFloat) && !(b instanceof PyFloat)) {
    const oa = a as Params;
    const ob = b as Params;
    const ka = Object.keys(oa);
    return ka.length === Object.keys(ob).length && ka.every((k) => k in ob && pyEq(oa[k], ob[k]));
  }
  return a === b;
}

const fixBlockEmpty: Fixer = (exc, c) => {
  const b = exc.node_id!;
  const ps = c.preds(b);
  const shape = ps.length ? c.shape(ps[0]) : null;
  const rank = shape && shape.length ? shape.length : 1;
  let layers: [string, Params][];
  if (rank === 3)
    layers = [
      ['Conv2d', { out_channels: int(shape![0]), kernel_size: 3, padding: 1 }],
      ['ReLU', {}],
    ];
  else if (rank === 2)
    layers = [
      ['LayerNorm', {}],
      ['GELU', {}],
    ];
  else
    layers = [
      ['Linear', { out_features: shape && shape.length ? int(shape[0]) : 64 }],
      ['ReLU', {}],
    ];
  const out = [fx.fix(tr('Put {v} inside the block', { v: layers.map(([t]) => t).join(' + ') }), ...layers.map(([t, p]) => fx.opAddInner(b, t, p)))];
  if (ps.length === 1) out.push(fx.fix(tr('Delete the block “{b}” (connect straight through)', { b }), fx.opRemoveNode(b, true)));
  return out;
};

function singleInput(c: Ctx): string | null {
  const ins = c.inputs();
  return ins.length === 1 ? ins[0] : null;
}

const fixDatasetShape: Fixer = (exc, c) => {
  const want = exc.facts['want'] as number[] | null | undefined;
  const inp = singleInput(c);
  const out: Fix[] = [];
  if (want && want.length && inp)
    out.push(
      fx.setParam(inp, 'shape', [...want], tr('Set the Input to {want}, as {v} needs', { want: fmt(want), v: 'dataset' in exc.facts ? exc.facts['dataset'] : 'the data' })),
    );
  out.push(fx.setTrain('dataset', 'blobs', tr('Use Gaussian blobs instead (they fit any shape)')));
  return out;
};

const fixDatasetClasses: Fixer = (exc, c) => c.widthFixes(int(exc.facts['classes'] || 10), tr('one per class'));

const fixNeedsTokens: Fixer = () => [
  fx.ui('open_library', tr('Take a language model from the library')),
  fx.setTrain('dataset', 'blobs', tr('Use Gaussian blobs instead (they fit this network)')),
];

const fixTokensShort: Fixer = (_exc, c) => {
  const inp = singleInput(c);
  return inp ? [fx.setParam(inp, 'shape', [16], tr('Make the Input 16 tokens long'))] : [];
};

const fixTextShort: Fixer = (exc, c) => {
  const inp = singleInput(c);
  const chars = int(exc.facts['chars'] || 0);
  const length = Math.max(3, Math.floor(chars / 8) - 1);
  if (inp && length < int(exc.facts['length'] || 0))
    return [fx.setParam(inp, 'shape', [length], tr('Make the Input {length} characters long', { length }))];
  return [];
};

const fixRowLength: Fixer = (exc, c) => {
  const rf = exc.facts['row_features'];
  const inp = singleInput(c);
  if (!(truthy(rf ?? null) && inp)) return [];
  const window = exc.facts['window'] as number[] | null | undefined;
  if (window && window.length) {
    const [lookback, k] = window.map((v) => int(v));
    return [
      fx.setParam(inp, 'shape', [int(rf)], tr('Set the Input to {rf}: {lookback} candles × {k} features in one row', { rf, lookback, k })),
      fx.setParam(inp, 'shape', [lookback, k], tr('Set the Input to [{lookback}, {k}]: a sequence of candles', { lookback, k })),
    ];
  }
  return [fx.setParam(inp, 'shape', [int(rf)], tr('Set the Input to {rf} features, as your rows have', { rf }))];
};

const fixLabelRange: Fixer = (exc, c) => {
  const need = int(exc.facts['needed'] || 0);
  return need ? c.widthFixes(need, tr('one per class in your rows')) : [];
};

const fixRegressionOutput: Fixer = (_exc, c) => {
  const found = c.widthLayer();
  if (found === null) return [];
  const [nid, param] = found;
  return [fx.setParam(nid, param, 1, tr('Give “{nid}” one output: one number per row', { nid }))];
};

const fixUnknownDataset: Fixer = () => [fx.setTrain('dataset', 'blobs', tr('Use Gaussian blobs'))];

const fixEveryPosition: Fixer = (_exc, c) => {
  const outId = c.outputNode();
  const out = outId ? [fx.setParam(outId, 'per_token', false, tr("Switch the Output's “Every position” off"))] : [];
  return [...out, fx.setTrain('dataset', 'text', tr('Train on Your text instead'))];
};

const fixClassRows: Fixer = (exc, c) => {
  const k = int(exc.facts['classes'] || 0);
  const inp = exc.facts['input'];
  const emb = c.spec.edges.find(([s, d]) => s === inp && c.type(d) === 'Embedding')?.[1] ?? null;
  if (!emb || !k) return [];
  return [fx.setParam(emb, 'num_embeddings', k + 1, tr('Give “{emb}” {v} rows (one per class, plus “no class”)', { emb, v: k + 1 }))];
};

const fixTask: Fixer = (exc, c) => {
  const outId = c.outputNode();
  if (!outId) return [];
  if (exc.code === 'task_needs_any_shape') return [fx.setParam(outId, 'any_shape', true, tr("Switch the Output's “Any shape” on"))];
  return [fx.setParam(outId, 'any_shape', false, tr("Switch the Output's “Any shape” off (classify)"))];
};

const fixFewRows: Fixer = (_exc, c) => {
  const n = Math.min(100_000, Math.max(int(c.spec.train.samples) * 2, 1024));
  return [fx.setTrain('samples', n, tr('Use {n:,} rows', { n }))];
};

const fixWeightsMismatch: Fixer = (exc, c) => {
  const ops: Op[] = [];
  for (const [name, inFile, here] of (exc.facts['sizes'] as [string, number[], number[]][] | null) ?? []) {
    const full = String(name);
    const dot = full.lastIndexOf('.');
    const node = dot >= 0 ? full.slice(0, dot) : '';
    const what = dot >= 0 ? full.slice(dot + 1) : full;
    const t = c.type(node);
    if (what !== 'weight' || inFile.length !== here.length) continue;
    if (t === 'Linear' && inFile.length === 2 && inFile[1] === here[1]) ops.push(fx.opSetParam(node, 'out_features', int(inFile[0])));
    else if (t === 'Conv2d' && inFile.length === 4 && sameList(inFile.slice(1), here.slice(1))) ops.push(fx.opSetParam(node, 'out_channels', int(inFile[0])));
  }
  return ops.length ? [fx.fix(tr('Set the layers back to the sizes in the file'), ...ops)] : [];
};

/** Stage 39 — a PredictClean before the Output of a network that learns by diffusion: take it out and put its
 * predicted noise in its place (the input that looks most like it, should two be swapped), with that connection's transform. */
const fixPredictClean: Fixer = (exc, c) => {
  const x = exc.node_id;
  const ps = x && c.byId.has(x) ? c.preds(x) : [];
  if (x === null || ps.length !== 3 || new Set(ps).size !== 3) return [];
  const orders = portOrders(c, x);
  const [noisy, noise, step] = orders.length ? orders[0][2] : ps;
  const settings = edgeSettingsMap(c.spec);
  const own = settings.get(ekey(noise, x));
  const carry =
    own !== undefined && own[0] !== AUTO
      ? c
          .succs(x)
          .filter((d) => !settings.has(ekey(x, d)))
          .map((d) => fx.opSetTransform(noise, d, own[0], own[1]))
      : [];
  return [
    fx.fix(
      tr('Remove “{id}” and connect “{src}” in its place', { id: x, src: noise }),
      fx.opRemoveEdge(noisy, x),
      fx.opRemoveEdge(step, x),
      fx.opRemoveNode(x, true),
      ...carry,
    ),
  ];
};

const FIXERS: Readonly<Record<string, Fixer>> = {
  no_input: fixNoInput,
  several_outputs: fixSeveralOutputs,
  no_connection: fixNoConnection,
  too_many_inputs: fixTooManyInputs,
  merge_needs_two: fixMergeNeedsTwo,
  ports_count: fixPorts,
  block_needs_input: fixPorts,
  wrong_rank: fixShape,
  wrong_shape: fixShape,
  pinned_transform: fixShape,
  no_auto_transform: fixShape,
  transform_param: fixShape,
  merge_shapes: fixMergeShapes,
  too_small: fixTooSmall,
  output_not_classes: fixOutputNotClasses,
  not_divisible: fixReset,
  param_range: fixReset,
  param_choice: fixReset,
  param_list: fixReset,
  settings_conflict: fixReset,
  block_empty: fixBlockEmpty,
  dataset_shape: fixDatasetShape,
  dataset_classes: fixDatasetClasses,
  dataset_needs_tokens: fixNeedsTokens,
  tokens_too_short: fixTokensShort,
  text_too_short: fixTextShort,
  custom_row_length: fixRowLength,
  custom_label_range: fixLabelRange,
  regression_output: fixRegressionOutput,
  unknown_dataset: fixUnknownDataset,
  every_position: fixEveryPosition,
  class_rows: fixClassRows,
  task_output_shape: fixTask,
  task_needs_any_shape: fixTask,
  task_any_shape_on: fixTask,
  task_predict_clean: fixPredictClean,
  few_rows: fixFewRows,
  weights_mismatch: fixWeightsMismatch,
};

// --------------------------------------------------------------------------- //
// Checking a fix on a copy of the graph
// --------------------------------------------------------------------------- //
/** Every problem of spec, as keys: the plan's, then (deep) the build's, then (data) what its data would say. */
function keysOf(spec: GraphSpec, deep: boolean, data: boolean): Map<string, Key> {
  const keys = new Map<string, Key>();
  const add = (e: GraphError) => {
    const k = keyOf(e);
    keys.set(keyText(k), k);
  };
  let plan: GraphPlan;
  try {
    plan = planGraph(spec, true);
  } catch (e) {
    if (e instanceof GraphError) {
      add(e);
      return keys;
    }
    throw e;
  }
  plan.errors.forEach(add);
  if (keys.size || !(deep || data)) return keys;
  let build: BuildResult;
  try {
    build = buildModel(spec, plan);
  } catch (e) {
    if (e instanceof GraphError) {
      add(e);
      return keys;
    }
    throw e;
  }
  if (data) dataErrors(spec, build, resolveTask(spec, build)).forEach(add);
  return keys;
}

/** json.dumps(ops, sort_keys=True): the same edits tell the same text. */
function signature(v: PyVal): string {
  if (v instanceof PyFloat) return floatRepr(v.v);
  if (v instanceof PyTuple) return `[${v.items.map(signature).join(', ')}]`;
  if (Array.isArray(v)) return `[${(v as PyVal[]).map(signature).join(', ')}]`;
  if (v !== null && v !== undefined && typeof v === 'object') {
    const o = v as Params;
    return `{${Object.keys(o)
      .sort()
      .map((k) => `${JSON.stringify(k)}: ${signature(o[k])}`)
      .join(', ')}}`;
  }
  return JSON.stringify(v ?? null);
}

function checked(problem: GraphError, fixes: Fix[], spec: GraphSpec | null, warning = false): Fix[] {
  const unique: Fix[] = [];
  const seen = new Set<string>();
  for (const f of fixes) {
    const sig = signature(f.ops as unknown as PyVal);
    if (f.ops && f.ops.length && !seen.has(sig)) {
      seen.add(sig);
      unique.push(f);
    }
  }
  if (spec === null) return unique.slice(0, maxFixes());
  const deep = problem.code !== null && BUILD_CODES.has(problem.code);
  const data = problem.code !== null && DATA_CODES.has(problem.code);
  const key = keyText(keyOf(problem));
  let ranked: [number, number, Fix][] = [];
  unique.forEach((f, i) => {
    if (f.ops.some((o) => o['op'] === 'ui')) {
      ranked.push([3, i, f]);
      return;
    }
    let after: GraphSpec;
    try {
      after = fx.applyFix(spec, f);
    } catch (e) {
      if (caught(e, 'ValueError', 'KeyError', 'IndexError', 'TypeError')) return; // it does not even apply to this graph
      throw e;
    }
    let left: Map<string, Key>;
    try {
      if (warning) {
        left = keysOf(after, false, false);
        if (left.size || lint(after).some((w) => keyText(keyOf(w)) === key)) return;
        ranked.push([0, i, f]);
        return;
      }
      left = keysOf(after, deep, data);
    } catch (e) {
      swallowed('checking a fix', e); // a fix that breaks the check is no fix
      return;
    }
    if (left.has(key)) return;
    const here = problem.node_id !== null && [...left.values()].some((k) => k.length > 1 && k[1] === problem.node_id);
    ranked.push([!left.size ? 0 : here ? 2 : 1, i, f]);
  });
  if (ranked.some((r) => r[0] < 2)) ranked = ranked.filter((r) => r[0] !== 2);
  else ranked = ranked.map((r) => (r[0] === 2 ? [r[0], r[1], { ...r[2], label: r[2].label + tr(' — then this layer still has one problem to fix') }] : r));
  ranked.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return ranked.map((r) => r[2]).slice(0, maxFixes());
}

// --------------------------------------------------------------------------- //
// Problems in the editor's words
// --------------------------------------------------------------------------- //
/** error_codes.terms_in: the glossary words a text marks [[like this]] (or [[the words shown|its key]]). */
export function termsIn(text: string): string[] {
  const g = glossary();
  const out: string[] = [];
  let rest = text;
  while (rest.includes('[[')) {
    const start = rest.indexOf('[[') + 2;
    const end = rest.indexOf(']]', start);
    if (end < 0) break;
    let word = rest.slice(start, end);
    if (word.includes('|')) word = word.slice(word.indexOf('|') + 1);
    const base = word.endsWith('s') && Object.prototype.hasOwnProperty.call(g, word.slice(0, -1)) ? word.slice(0, -1) : word;
    if (!out.includes(base)) out.push(base);
    rest = rest.slice(end + 2);
  }
  return out;
}

function terms(...texts: string[]): Record<string, string> {
  const g = glossary();
  const out: Record<string, string> = {};
  for (const t of texts) for (const w of termsIn(t)) if (Object.prototype.hasOwnProperty.call(g, w)) out[w] = tr(g[w]);
  return out;
}

export interface FixInfo {
  label: string;
  ops: Op[];
}

export interface Problem {
  code: string;
  severity: string;
  category: string;
  title: string;
  message: string;
  why: string;
  todo: string;
  terms: Record<string, string>;
  node_id: string | null;
  edge: string[] | null;
  inner: number | null;
  param: string | null;
  fixes: FixInfo[];
}

export function problemOf(exc: GraphError, spec: GraphSpec | null = null, plan: GraphPlan | null = null, severity: string | null = null, check = true): Problem {
  const code = exc.code;
  const e = entry(code);
  let fixes: Fix[] = [...exc.fixes];
  if (spec !== null) {
    const c = new Ctx(spec, plan);
    const fixer = FIXERS[code ?? ''];
    if (fixer) {
      try {
        fixes.push(...fixer(exc, c));
      } catch (err) {
        swallowed(`fixer ${code}`, err); // a fixer never breaks the diagnosis
      }
    }
    if (!fixes.length && code !== null && RESET_CODES.has(code)) fixes.push(...fixReset(exc, c));
  }
  fixes.push(...e.fixes.map((f) => ({ ...f })));
  const sev = severity || e.severity;
  fixes = check ? checked(exc, fixes, spec, sev === 'warning') : fixes.slice(0, maxFixes());
  const todo = exc.hint || e.todo;
  return {
    code: e.code,
    severity: sev,
    category: e.category,
    title: tr(e.title),
    message: exc.message,
    why: tr(e.why),
    todo: tr(todo),
    terms: terms(tr(e.why), tr(todo)),
    node_id: exc.node_id,
    edge: exc.edge ? [...exc.edge] : null,
    inner: exc.inner,
    param: exc.param,
    fixes: fixes.map((x) => ({ label: tr(x.label), ops: x.ops })),
  };
}

// --------------------------------------------------------------------------- //
// Would the data refuse this network?
// --------------------------------------------------------------------------- //
function dataErrors(spec: GraphSpec, build: BuildResult, taskPlan: TaskPlan | null): GraphError[] {
  const t = spec.train;
  let d;
  try {
    d = getDataset(t.dataset);
  } catch (e) {
    if (e instanceof GraphError) return [e];
    throw e;
  }
  const task = taskPlan !== null ? taskPlan.task : null;
  if (task === null || !build.trainable) return [];
  const errs: GraphError[] = [];
  if (task === 'classification' || task === 'regression') {
    if (build.inputs.length !== 1) return [];
    const inp = build.inputs[0];
    const outNode = spec.nodes.find((n) => n.type === 'Output') ?? null;
    const outShape = outNode !== null ? (build.layers.find((s) => s.id === outNode.id)?.out_shape ?? null) : null;
    if (!outShape || !outShape.length) return [];
    const perToken = outNode !== null ? truthy(get(outNode.params, 'per_token', false)) : false;
    const classes = int(outShape[outShape.length - 1]);
    try {
      checkDataset(t.dataset, inp.shape, classes, t);
    } catch (e) {
      if (!(e instanceof GraphError)) throw e;
      if (['dataset_shape', 'tokens_too_short', 'text_too_short', 'custom_row_length'].includes(e.code ?? '')) e.node_id = e.node_id || inp.id;
      else if (['dataset_classes', 'custom_label_range', 'regression_output'].includes(e.code ?? '')) {
        const found = new Ctx(spec).widthLayer();
        e.node_id = e.node_id || (found ? found[0] : outNode ? outNode.id : null);
      } else if (e.code === 'dataset_needs_tokens') e.node_id = e.node_id || inp.id;
      errs.push(e);
    }
    if (perToken && d.id !== 'text' && !errs.length)
      errs.push(
        new GraphError(
          tr(
            'the network scores every position, but this dataset gives one label per row: switch the Output\'s "Every position" off, or train on Your text',
          ),
          { code: 'every_position', node_id: outNode !== null ? outNode.id : null },
        ),
      );
    return errs;
  }
  // generative: the pictures come from the dataset, with its own classes
  const shape = taskPlan!.image_input ? taskPlan!.in_shapes[taskPlan!.image_input] : undefined;
  if (shape === undefined) return [];
  try {
    checkDataset(t.dataset, shape, int(t.num_classes), t);
  } catch (e) {
    if (!(e instanceof GraphError)) throw e;
    if (e.code === 'dataset_shape' || e.code === 'custom_row_length') e.node_id = e.node_id || taskPlan!.image_input;
    errs.push(e);
  }
  if (task === 'diffusion' && taskPlan!.class_input && d.fixed_classes && taskPlan!.class_rows < d.fixed_classes) {
    const k = d.fixed_classes;

    const emb = spec.edges.find(([s, dd]) => s === taskPlan!.class_input && (spec.nodes.find((n) => n.id === dd)?.type ?? '') === 'Embedding')?.[1] ?? null;

    errs.push(
      new GraphError(
        tr(
          'the class embedding has {class_rows} rows, but the data has {k} classes: give it at least {k} (one more, {v}, lets it also draw without a class, which makes the pictures sharper)',
          { class_rows: taskPlan!.class_rows, k, v: k + 1 },
        ),
        { code: 'class_rows', node_id: emb, facts: { classes: k, input: taskPlan!.class_input } },
      ),
    );
  }
  return errs;
}

// --------------------------------------------------------------------------- //
// Warnings: graphs that build, but are probably not what was meant
// --------------------------------------------------------------------------- //
export function lint(spec: GraphSpec, plan: GraphPlan | null = null, build: BuildResult | null = null, task: string | null = null): GraphError[] {
  const c = new Ctx(spec, plan);
  const out: GraphError[] = [];
  const warn = (code: string, message: string, node: string | null = null, fixes: Fix[] = [], param: string | null = null, edge: [string, string] | null = null) =>
    out.push(new GraphError(message, { code, node_id: node, edge, param, fixes }));

  // a very high dropout
  for (const n of spec.nodes) {
    for (const param of ['p', 'dropout']) {
      if (param === 'p' && n.type !== 'Dropout') continue;
      const v = get(n.params, param);
      if (isNumber(v) && 0.7 <= num(v) && num(v) < 1.0 + 1e-9)
        warn(
          'dropout_high',
          tr('“{id}” drops {v:.0%} of its numbers at every training step', { id: n.id, v: f(num(v)) }),
          n.id,
          [fx.setParam(n.id, param, param === 'p' ? f(0.5) : f(0.1)), fx.setParam(n.id, param, param === 'p' ? f(0.2) : f(0.0))],
          param,
        );
    }
  }

  // Stage 31/32 — your activation: where it breaks, a dead one, explosive growth
  for (const n of spec.nodes) {
    if (n.type !== 'Formula') continue;
    const preds = c.preds(n.id);
    for (const [code, message] of formulaFindings(n.params, preds.length === 1 ? c.shape(preds[0]) : null))
      warn(code, `“${n.id}”: ` + message, n.id, [fx.ui('edit_formula', tr('Open the formula editor'))], 'formula');
  }

  // Stage 34 — a growing network: an output no gradient flows back through, and «grow first» longer than training
  const learnsByBuild = new Map((build !== null ? build.layers : []).map((s) => [s.id, (s.num_params || 0) > 0]));
  const learns = (nid: string): boolean => {
    if (learnsByBuild.has(nid)) return learnsByBuild.get(nid)!;
    const cls = c.cls(nid);
    return cls !== null && LEARNING_FAMILIES.has(cls.category);
  };
  for (const n of spec.nodes) {
    if (n.type !== 'GrowingNet') continue;
    const output = str(get(n.params, 'output', 'soft'));
    if (output in OUTPUT_LABELS && !GRADIENT_OUTPUTS.has(output)) {
      const before = [...c.walk(n.id, (x) => c.preds(x))].filter(learns).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
      if (before.length)
        warn(
          'growing_no_gradient',
          tr(
            'No gradient flows back through the output «{output}» of growing network “{id}”: the layers before it ({layers}) learn nothing from the loss',
            { output: tr(OUTPUT_LABELS[output]), id: n.id, layers: before.slice(0, 3).map((b) => `“${b}”`).join(', ') + (before.length > 3 ? '…' : '') },
          ),
          n.id,
          [
            fx.setParam(n.id, 'output', 'soft', tr('Make its output a soft assignment')),
            fx.setParam(n.id, 'output', 'prototype', tr("Give the winner's prototype (the gradient goes straight through)")),
          ],
          'output',
        );
    }
    const grow = get(n.params, 'grow_epochs', 1);
    if (str(get(n.params, 'schedule', 'joint')) === 'grow_first' && typeof grow === 'number' && Number.isInteger(grow)) {
      const epochs = int(spec.train.epochs);
      if (grow >= epochs) {
        const third = Math.max(1, Math.floor(epochs / 3));
        warn(
          'growing_order',
          tr(
            'Growing network “{id}” grows for its first {grow} epochs, and training has {epochs}: no epoch is left for the gradient steps',
            { id: n.id, grow, epochs },
          ),
          n.id,
          [
            fx.setParam(n.id, 'grow_epochs', third, tr('Give growth {n} of the {epochs} epochs', { n: third, epochs })),
            fx.setParam(n.id, 'schedule', 'joint', tr('Grow and learn together')),
          ],
          'grow_epochs',
        );
      }
    }
  }

  const outId = c.outputNode();
  let classes: number | null = null;
  if (build !== null && outId && task === 'classification') {
    const shape = build.layers.find((s) => s.id === outId)?.out_shape ?? null;
    classes = shape && shape.length ? int(shape[shape.length - 1]) : null;
  }

  // a narrow hidden Linear, smaller than the answer it must give
  if (classes) {
    const last = c.widthLayer();
    for (const n of spec.nodes) {
      if (n.type !== 'Linear' || (last && n.id === last[0])) continue;
      const width = get(n.params, 'out_features');
      if (
        isInt(width) &&
        num(width) < Math.min(classes, 8) &&
        [...c.descendants(n.id)].some((d) => ['Linear', 'LMHead'].includes(c.type(d)))
      )
        warn(
          'tiny_hidden',
          tr('“{id}” squeezes everything into {numbers}, fewer than the {classes} classes the network must tell apart', {
            id: n.id,
            numbers: plural(num(width), 'number'),
            classes,
          }),
          n.id,
          [fx.setParam(n.id, 'out_features', 64), fx.setParam(n.id, 'out_features', Math.max(16, classes * 2))],
          'out_features',
        );
    }
  }

  // layers after the Output
  const outs = spec.nodes.filter((n) => n.type === 'Output').map((n) => n.id);
  for (const o of outs) {
    const after = c.descendants(o);
    if (!after.size) continue;
    const ps = c.preds(o);
    const fixes: Fix[] = [];
    if (ps.length === 1) {
      const ends = [...after].filter((d) => !c.succs(d).length);
      if (ends.length === 1) {
        const ops: Op[] = [];
        for (const f2 of c.succs(o)) ops.push(fx.opRemoveEdge(o, f2), fx.opAddEdge(ps[0], f2));
        ops.push(fx.opRemoveEdge(ps[0], o), fx.opAddEdge(ends[0], o));
        fixes.push(fx.fix(tr('Move the Output to the end (after “{ends}”)', { ends: ends[0] }), ...ops));
      }
    }
    fixes.push(fx.fix(tr('Remove the {plural} after the Output', { plural: plural(after.size, 'node') }), ...[...after].map((d) => fx.opRemoveNode(d))));
    warn(
      'after_output',
      tr('the Output “{o}” is followed by {plural}: ', { o, plural: plural(after.size, 'more node') }) +
        [...after]
          .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0))
          .map((d) => `“${d}”`)
          .join(', '),
      o,
      fixes,
    );
  }

  // branches that never reach the end (while the graph has errors, a cut-off branch is their consequence)
  if (plan !== null && plan.output_id && !plan.errors.length) {
    const feeds = new Set([...c.ancestors(plan.output_id), plan.output_id]);
    const afterFirst = outs.length ? c.descendants(outs[0]) : new Set<string>();
    const loose = spec.nodes.filter((n) => !feeds.has(n.id) && !(outs.length && afterFirst.has(n.id))).map((n) => n.id);
    if (loose.length && loose.length < spec.nodes.length)
      warn(
        'unused_branch',
        tr('{plural} never reach the Output: ', { plural: plural(loose.length, 'node') }) + loose.map((n) => `“${n}”`).join(', '),
        loose[0],
        [
          fx.fix(
            (loose.length === 1 ? tr('Remove the unused node (') : tr('Remove the unused branch (')) + loose.join(', ') + ')',
            ...loose.map((n) => fx.opRemoveNode(n)),
          ),
        ],
      );
  }

  // Softmax right before the Output of a classifier
  if (outId && task === 'classification')
    for (const p of c.preds(outId))
      if (c.type(p) === 'Softmax' && c.preds(p).length === 1)
        warn(
          'softmax_before_loss',
          tr('“{p}” turns the class scores into probabilities, and training does it again inside its loss', { p }),
          p,
          [fx.fix(tr('Remove “{p}”', { p }), fx.opRemoveNode(p, true))],
        );

  // two Linear layers in a row
  for (const [s, d] of spec.edges)
    if (c.type(s) === 'Linear' && c.type(d) === 'Linear' && sameList(c.succs(s), [d]) && sameList(c.preds(d), [s])) {
      const rid = c.newId('ReLU');
      warn(
        'linear_linear',
        tr('“{s}” feeds “{d}” directly: two Linear layers in a row act as one', { s, d }),
        d,
        [fx.fix(tr('Insert a ReLU between “{s}” and “{d}”', { s, d }), fx.opInsertNode(s, d, rid, 'ReLU'))],
        null,
        [s, d],
      );
    }

  // no Output node
  if (!outs.length && plan !== null && plan.output_id && !plan.errors.length) {
    const oid = c.newId('Output');
    const shape = c.shape(plan.output_id);
    const params: Params = shape !== null && shape.length === 1 ? {} : { any_shape: true };
    warn(
      'no_output_node',
      tr('the network ends at “{output_id}”, with no Output node', { output_id: plan.output_id }),
      plan.output_id,
      [
        fx.fix(
          tr('Add an Output after “{output_id}”', { output_id: plan.output_id }),
          fx.opAddNode(oid, 'Output', params, plan.output_id),
          fx.opAddEdge(plan.output_id, oid),
        ),
      ],
    );
  }

  // Stage 39 — a mixture of experts that sends each token to one expert and renormalizes its weight
  for (const [nid, index, experts] of oneExpertMoes(spec)) {
    const where = index === null ? `“${nid}”` : tr('the MoE in layer {n} of “{id}”', { n: index + 1, id: nid });
    const off = tr('Turn renormalization off');
    const fixes = [index === null ? fx.setParam(nid, 'norm_topk', false, off) : fx.setInnerParam(nid, index, 'norm_topk', false, off)];
    if (experts >= 2) {
      const label = tr('Send each token to {experts}', { experts: plural(2, 'expert') });
      fixes.push(index === null ? fx.setParam(nid, 'top_k', 2, label) : fx.setInnerParam(nid, index, 'top_k', 2, label));
    }
    warn(
      'moe_one_expert',
      tr(
        '{where} sends each token to one expert and renormalizes its weight: the weight is then always the same, so the router learns nothing about which expert to choose',
        { where },
      ),
      nid,
      fixes,
      index === null ? 'norm_topk' : null,
    );
    out[out.length - 1].inner = index; // inside a Repeat block: that layer (Stage 21)
  }

  // Stage 39 — a several-input layer whose inputs fit, but by their names and layers belong in another order
  if (plan !== null && !plan.errors.length) {
    for (const x of plan.order) {
      const node = plan.nodes.get(x);
      const orders = node !== undefined && node.inputPorts().length ? portOrders(c, x) : [];
      const ps = c.preds(x);
      const here = orders.find((t) => sameList(t[2], ps));
      if (here !== undefined && orders[0][0] > here[0])
        warn(
          'ports_order',
          tr('the inputs of “{id}” seem to be in the wrong order: by their names and layers, {order}', {
            id: x,
            order: orderText(orders[0][2], node!.inputPorts()),
          }),
          x,
          [reorderFix(c, x, orders[0][2])],
        );
    }
  }

  // training settings
  const t = spec.train;
  const opt = optimizerById(t.optimizer);
  const lr = float(t.lr as PyVal);
  if (lr > (opt.lr < 0.1 ? 0.1 : 10 * opt.lr) || lr < 1e-5) {
    const good = opt.lr;
    warn('lr_extreme', tr('the learning rate is {lr:g}', { lr: f(lr) }), null, [fx.setTrain('lr', good, tr('Set the learning rate to {good:g}', { good: f(good) }))]);
  }
  const trainRows = trainRowsOf(int(t.samples as PyVal), float(t.val_fraction as PyVal), float(t.test_fraction as PyVal));
  const batch = num(t.batch_size as PyVal);
  const full = opt['family'] === 'full'; // Rprop, L-BFGS: every step on the whole data
  if (task !== null && !full && batch > trainRows && trainRows > 0) {
    const good = Math.max(1, Math.min(64, trainRows));
    warn(
      'batch_too_big',
      tr('the batch of {batch_size} is bigger than the {train_rows:,} training rows', { batch_size: t.batch_size as PyVal, train_rows: trainRows }),
      null,
      [fx.setTrain('batch_size', good, tr('Use batches of {good}', { good }))],
    );
  }
  // Stage 38: a batch bigger than the rows is just what they want (training takes all the rows); a smaller one is not
  if (task !== null && full && batch > 0 && batch < trainRows) {
    const fixes = trainRows <= BATCH_MAX ? [fx.setTrain('batch_size', trainRows, tr('Use one batch of all {n:,} rows', { n: trainRows }))] : [];
    warn(
      'full_batch_small',
      tr('{name} takes every step on the whole data, but the batch is {batch_size} of the {train_rows:,} training rows', {
        name: tr(String(opt['name'])),
        batch_size: t.batch_size as PyVal,
        train_rows: trainRows,
      }),
      null,
      [...fixes, toAdam()],
    );
  }
  if (task !== null && needsClosure(spec)) {
    const dropping = droppingOf(spec);
    if (dropping.length) {
      const nodes = dropping.map(([nid]) => `“${nid}”`).join(', ');
      warn(
        'lbfgs_dropout',
        tr('L-BFGS measures the loss several times per step, but the dropout in {nodes} switches off different numbers every time', { nodes }),
        dropping[0][0],
        [fx.fix(tr('Turn the dropout off in {nodes}', { nodes }), ...dropping.map(([nid, p]) => fx.opSetParam(nid, p, f(0)))), toAdam()],
      );
    }
  }
  return out;
}

/** The largest batch the backend takes (schema.TrainSpec). */
const BATCH_MAX = 4096;

/** How many of n rows training keeps to learn on — as datasets.split_parts counts its parts (diagnostics.py's _train_rows). */
export function trainRowsOf(n: number, valFraction: number, testFraction: number): number {
  const share = (fraction: number) => (n >= 2 && fraction > 0 ? Math.min(Math.max(1, pyRound(n * fraction)), n - 1) : 0);
  const held = (m: number, want: number) => (m < 2 || want <= 0 ? 0 : Math.min(want, m - 1));
  const test = held(n, share(testFraction));
  const val = held(n - test, share(valFraction));
  return n - test - val;
}

/** Stage 38: switch to Adam, with its own learning rate. */
function toAdam(): Fix {
  const adam = optimizerById('adam');
  return fx.fix(tr('Switch to Adam (learning rate {lr:g})', { lr: f(adam.lr) }), fx.opSetTrain('optimizer', 'adam'), fx.opSetTrain('lr', f(adam.lr)));
}

/** Stage 39 — the mixtures of experts, on the canvas or inside a Repeat block, that send each token to one expert and
 * renormalize its weight: (the node, the layer's place in the block or null, how many experts). */
function oneExpertMoes(spec: GraphSpec): [string, number | null, number][] {
  const pget = (p: Params, name: string, def: PyVal): PyVal => (Object.prototype.hasOwnProperty.call(p, name) ? p[name] : def);
  const out: [string, number | null, number][] = [];
  for (const n of spec.nodes) {
    const layers: [number | null, Params][] = [];
    if (n.type === 'MoE') layers.push([null, n.params ?? {}]);
    else if (n.type === 'Repeat') {
      const inner = pget(n.params ?? {}, 'layers', null);
      (Array.isArray(inner) ? inner : []).forEach((l, i) => {
        const o = (l ?? {}) as Params;
        if (o['type'] === 'MoE') layers.push([i, (truthy(o['params'] ?? null) ? o['params'] : {}) as Params]);
      });
    } else continue;
    for (const [i, p] of layers) {
      const k = pget(p, 'top_k', 2);
      const e = pget(p, 'experts', 8);
      if (isNumber(k) && num(k) === 1 && pget(p, 'norm_topk', true) !== false) out.push([n.id, i, isNumber(e) ? int(e) : 8]);
    }
  }
  return out;
}

/** The layers that drop numbers at random while training: a Dropout, or a layer whose own dropout is above 0. */
function droppingOf(spec: GraphSpec): [string, string][] {
  const out: [string, string][] = [];
  for (const n of spec.nodes) {
    const param = n.type === 'Dropout' ? 'p' : 'dropout';
    const defs = layerDefaults(n.type);
    if (!Object.prototype.hasOwnProperty.call(defs, param)) continue;
    const v = Object.prototype.hasOwnProperty.call(n.params ?? {}, param) ? (n.params as Params)[param] : defs[param];
    if (isNumber(v) && num(v) > 0) out.push([n.id, param]);
  }
  return out;
}

// --------------------------------------------------------------------------- //
// The editor's live check
// --------------------------------------------------------------------------- //
export interface Diagnosis {
  ok: boolean;
  problems: Problem[];
  warnings: Problem[];
  build: BuildResult | null;
  train_issue: Problem | null;
  shapes: Record<string, number[]>;
  /** 27.12 — what each connection does, as far as the graph could be worked out, when there is no build to tell it */
  edges: EdgeSummary[];
}

/** trainer.full_loss_error: L-BFGS cannot train a generative network. */
function fullLossError(): GraphError {
  return new GraphError(
    tr(
      'L-BFGS evaluates the loss several times per step and needs the same loss every time, but a generative network draws new noise at every evaluation: choose another optimizer, e.g. AdamW',
    ),
    { code: 'optimizer_full_loss' },
  );
}

const needsClosure = (spec: GraphSpec): boolean => optimizerById(spec.train.optimizer).torch === 'LBFGS';

/** Every problem and warning of spec, explained, with checked fixes — plus the build when it builds. */
export function diagnose(spec: GraphSpec): Diagnosis {
  let plan: GraphPlan;
  try {
    plan = planGraph(spec, true);
  } catch (e) {
    if (e instanceof GraphError)
      return { ok: false, problems: [problemOf(e, spec, null)], warnings: [], build: null, train_issue: null, shapes: {}, edges: [] };
    throw e;
  }
  const problems = plan.errors.map((e) => problemOf(e, spec, plan));
  const shapes: Record<string, number[]> = {};
  for (const [nid, sh] of plan.out_shapes) if (sh !== null && sh !== undefined) shapes[nid] = sh.map((d) => int(d));
  let build: BuildResult | null = null;
  let taskPlan: TaskPlan | null = null;
  let trainIssue: Problem | null = null;
  if (!plan.errors.length) {
    try {
      build = buildModel(spec, plan);
      taskPlan = resolveTask(spec, build);
      build.task = taskPlan.task;
      build.runnable = build.total_params <= maxTrainParams();
      build.train_note = build.runnable ? taskPlan.reason : null;
      build.trainable = build.runnable && build.train_note === null;
      build.max_train_params = maxTrainParams();
    } catch (e) {
      if (!(e instanceof GraphError)) throw e;
      problems.push(problemOf(e, spec, plan));
      build = null;
    }
  }
  if (build !== null) {
    problems.push(...dataErrors(spec, build, taskPlan).map((e) => problemOf(e, spec, plan)));
    if (build.train_note && taskPlan !== null && taskPlan.code)
      trainIssue = problemOf(new GraphError(build.train_note, { code: taskPlan.code, node_id: taskPlan.node }), spec, plan);
    else if (build.trainable && taskPlan !== null && (taskPlan.task === 'reconstruction' || taskPlan.task === 'diffusion') && needsClosure(spec))
      trainIssue = problemOf(fullLossError(), spec, plan);
  }
  let warnings: Problem[] = [];
  if (!problems.some((p) => GLOBAL_CODES.has(p.code))) {
    const task = taskPlan !== null ? taskPlan.task : null;
    warnings = lint(spec, plan, build, task).map((w) => problemOf(w, spec, plan, 'warning'));
  }
  const edges = build !== null ? [] : spec.edges.map(([a, b]) => edgeSummary(plan, a, b)).filter((s): s is EdgeSummary => s !== null);
  return { ok: !problems.length, problems, warnings, build, train_issue: trainIssue, shapes, edges };
}
