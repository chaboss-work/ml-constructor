/**
 * Stage 33 — growing networks: GNG, SOINN, ESOINN and a genetic algorithm. The growing itself is the backend's
 * (backend/mlconstructor/growing_core.py); here are the catalogue's shapes, the settings and the request they make, a
 * growth's snapshots as they come in (a later one for the same step replaces the earlier: the final clean-up), the
 * plane they are drawn in and the curves, the effect each growth rule and limit had, and what a project keeps of a
 * grown network.
 *
 * Framework-free, so it is unit-tested without Angular (growing.spec.ts).
 */
import type { DataTable, GraphErrorInfo, GraphSpec } from './graph.models';

export type GrowAlgorithm = 'gng' | 'soinn' | 'esoinn' | 'ga';
export const GROW_ALGORITHMS: readonly GrowAlgorithm[] = ['gng', 'soinn', 'esoinn', 'ga'];
export type GrowShapeKind = 'ring' | 'rings' | 'moons' | 'spiral' | 'blobs' | 'overlap' | 'square';
export type GrowSource = 'shape' | 'project';
export type ColourBy = 'cluster' | 'label';

/** A growth rule or a limit, as GET /growing gives it: what it does, its range and its starting value. */
export interface GrowSetting {
  key: string;
  symbol: string;
  label: string;
  help: string;
  lo: number;
  hi: number;
  integer: boolean;
  /** the counted rule whose effect this setting moves (null: none) */
  rule: string | null;
  value: number;
}

export interface GrowAlgoInfo {
  id: GrowAlgorithm;
  name: string;
  summary: string;
  params: GrowSetting[];
  /** the limits it starts with */
  limits: Record<string, number>;
  /** the rules it counts, in order */
  rules: string[];
}

export interface GrowShapeInfo {
  id: GrowShapeKind;
  name: string;
  /** its points come in parts (rings, moons, clusters): nodes can be labelled */
  labelled: boolean;
}

export interface GrowShape {
  kind: GrowShapeKind;
  points: number;
  /** the share of the points that is uniform noise (0…0.5) */
  noise: number;
  clusters: number;
  seed: number;
}

export interface GrowPreset {
  id: string;
  name: string;
  algorithm: GrowAlgorithm;
  shape: Partial<GrowShape>;
  params: Record<string, number>;
  limits: Record<string, number>;
  /** whether its nodes are labelled (missing: as the settings were) */
  labels?: boolean;
}

export interface GrowCatalog {
  algorithms: GrowAlgoInfo[];
  limits: GrowSetting[];
  shapes: GrowShapeInfo[];
  presets: GrowPreset[];
  max_rows: number;
  max_features: number;
}

/** 08.12 — your table's columns a growing network grows on (in the table's order) and the one that labels its nodes
 * (null: none — the network only learns the rows' shape). */
export interface GrowColumns {
  inputs: string[];
  target: string | null;
}

/** Everything one growth is set up with. */
export interface GrowSettings {
  algorithm: GrowAlgorithm;
  params: Record<string, number>;
  limits: Record<string, number>;
  source: GrowSource;
  shape: GrowShape;
  labels: boolean;
  /** standardize the features (null: yes for the project's rows, no for a shape) */
  standardize: boolean | null;
  seed: number;
  snapshots: number;
  /** 08.12 — your table: the columns to grow on and the one that labels the nodes (missing: as the project wires it) */
  columns?: GrowColumns;
  /** 08.12 — another dataset: the features to grow on, by number from 0 (missing: every one) */
  features?: number[];
}

/** What POST /grow[/stream|/export] is sent. */
export interface GrowRequestBody extends GrowSettings {
  project: GraphSpec | null;
}

/** One picture of the growth: the nodes in the plane, the edges, each node's cluster, size and label. */
export interface GrowSnap {
  step: number;
  nodes: number[][];
  edges: number[][];
  comp: number[];
  size: number[];
  labels: number[] | null;
  n: number;
  m: number;
  clusters: number;
  qe: number;
  acc: number | null;
  best?: number;
  mean?: number;
  diversity?: number;
}

/** The numbers of a snapshot (the curves). */
export type GrowPoint = Pick<GrowSnap, 'step' | 'n' | 'm' | 'clusters' | 'qe' | 'acc' | 'best' | 'mean' | 'diversity'>;

/** The data as the window draws it: its points in the plane, their parts, the sizes. */
export interface GrowMeta {
  algorithm: GrowAlgorithm;
  name: string;
  rows: number;
  total_rows: number;
  held_out: number;
  dim: number;
  projected: boolean;
  standardized: boolean;
  classes: string[] | null;
  points: number[][];
  point_labels: number[] | null;
  params: Record<string, number>;
  limits: Record<string, number>;
  seed: number;
}

export interface GrowRule {
  code: string;
  value: number;
  text: string;
  /** the settings that move it */
  params: string[];
}

export interface GrowLimitHit {
  code: string;
  first: number;
  count: number;
  limit: number;
  text: string;
}

export interface GrowSummary {
  nodes: number;
  edges: number;
  clusters: number;
  qe: number;
  accuracy: number | null;
}

export interface GrowNetwork {
  /** every node in the data's own space (null: too many numbers to keep) */
  nodes: number[][] | null;
  edges: number[][];
  node_labels: number[] | null;
  components: number[];
  size: number[];
  dim: number;
  classes: string[] | null;
  standardize: { mean: number[]; std: number[] } | null;
}

export interface GrowResult {
  algorithm: GrowAlgorithm;
  steps: number;
  seconds: number;
  stopped: string;
  stopped_text: string;
  rules: GrowRule[];
  limits: GrowLimitHit[];
  curve: GrowPoint[];
  generations: { generation: number; best: number; mean: number; diversity: number; nodes: number }[];
  summary: GrowSummary;
  network: GrowNetwork;
  too_big: boolean;
  numbers: number;
  history?: GrowSnap[];
  meta?: GrowMeta;
}

export type GrowEvent =
  | { type: 'start'; meta: GrowMeta }
  | { type: 'snap'; snap: GrowSnap }
  | { type: 'done'; result: GrowResult }
  | { type: 'error'; detail: string; error?: GraphErrorInfo };

/** The data's picture a project keeps with a grown network (its points, their parts, the sizes). */
export type GrowPicture = Omit<GrowMeta, 'params' | 'limits' | 'seed' | 'algorithm'>;

/** What a project keeps of a grown network: the settings, the network, its last picture and what its rules did. */
export interface GrowSaved {
  version: 1;
  settings: GrowSettings;
  network: GrowNetwork;
  summary: GrowSummary;
  snap: GrowSnap;
  picture: GrowPicture;
  rules: GrowRule[];
  limits: GrowLimitHit[];
  /** why it stopped: "steps", or the limit that stopped it */
  stopped: string;
  stopped_text: string;
  steps: number;
}

/** The words the window tells a growth's effects with — the page's dictionary (grow.rule, grow.hit, …), so they speak
 * the page's language (a kept network's too) with its numbers. */
export interface EffectWords {
  rule: Record<string, (n: string) => string>;
  hit: Record<string, (limit: string, at: string, count: string) => string>;
  atStep: (n: string) => string;
  atGen: (n: string) => string;
  allSteps: (n: string) => string;
  allGens: (n: string) => string;
}

export const DEFAULT_SHAPE: GrowShape = { kind: 'ring', points: 1500, noise: 0, clusters: 4, seed: 0 };
export const DEFAULT_SNAPSHOTS = 60;
/** the limit a "reached" code stands for */
export const LIMIT_OF: Readonly<Record<string, string>> = { memory: 'memory_mb' };
/** how many colours the clusters cycle through */
export const COLOURS = 8;

/** The settings an algorithm starts with: its rules' starting values and its limits; the data kept as it was. */
export function settingsFor(cat: GrowCatalog, algorithm: GrowAlgorithm, keep?: Partial<GrowSettings> | null): GrowSettings {
  const a = cat.algorithms.find((x) => x.id === algorithm) ?? cat.algorithms[0];
  const limits: Record<string, number> = {};
  for (const d of cat.limits) limits[d.key] = d.value;
  Object.assign(limits, a.limits);
  return {
    algorithm: a.id,
    params: Object.fromEntries(a.params.map((p) => [p.key, p.value])),
    limits,
    source: keep?.source ?? 'shape',
    shape: { ...DEFAULT_SHAPE, ...(keep?.shape ?? {}) },
    labels: keep?.labels ?? true,
    standardize: keep?.standardize ?? null,
    seed: keep?.seed ?? 0,
    snapshots: keep?.snapshots ?? DEFAULT_SNAPSHOTS,
    ...(keep?.columns ? { columns: { inputs: [...keep.columns.inputs], target: keep.columns.target ?? null } } : {}),
    ...(keep?.features?.length ? { features: [...keep.features] } : {}),
  };
}

/** A preset's settings: its algorithm, shape, rules and limits (on a shape). */
export function presetSettings(cat: GrowCatalog, preset: GrowPreset, keep?: Partial<GrowSettings> | null): GrowSettings {
  const s = settingsFor(cat, preset.algorithm, keep);
  return {
    ...s,
    source: 'shape',
    shape: { ...DEFAULT_SHAPE, ...preset.shape },
    params: { ...s.params, ...preset.params },
    limits: { ...s.limits, ...preset.limits },
    labels: preset.labels ?? s.labels,
  };
}

/** A typed value kept inside its setting's range (whole where it counts). */
export function clampTo(def: Pick<GrowSetting, 'lo' | 'hi' | 'integer' | 'value'>, v: number): number {
  if (!Number.isFinite(v)) return def.value;
  const x = Math.min(def.hi, Math.max(def.lo, v));
  return def.integer ? Math.round(x) : x;
}

/** What the backend is sent: the settings, and the graph when it grows on the project's rows (08.12: the columns of
 * your table chosen to grow on and to label the nodes, or the features of another dataset). */
export function requestOf(s: GrowSettings, project: GraphSpec | null): GrowRequestBody {
  const body: GrowRequestBody = {
    algorithm: s.algorithm,
    params: { ...s.params },
    limits: { ...s.limits },
    source: s.source,
    shape: { ...s.shape },
    labels: s.labels,
    standardize: s.standardize,
    seed: s.seed,
    snapshots: s.snapshots,
    project: s.source === 'project' ? project : null,
  };
  if (s.source === 'project' && project) {
    const table = tableOf(project);
    const cols = table ? liveColumns(s.columns ?? null, table) : null;
    if (cols) body.columns = cols;
    else if (!table && s.features?.length) body.features = [...s.features];
  }
  return body;
}

// --------------------------------------------------------------------------- 08.12: inputs and target
/** Column kinds a growing network cannot grow on: free text and pictures do not become numbers here. */
export const NOT_GROWABLE: readonly string[] = ['text', 'image'];

/** Your table, when the project trains on it (its columns can be chosen); null: another dataset. */
export function tableOf(project: GraphSpec | null): DataTable | null {
  const t = project?.train;
  return t?.dataset === 'custom' && t.table?.columns?.length ? t.table : null;
}

/** The project's own wiring of your table as columns: its inputs that can grow a network, and its target. */
export function columnsOf(table: DataTable, wiring: { inputs: { column: string }[]; target: string | null } | null | undefined): GrowColumns {
  const kinds = new Map(table.columns.map((c) => [c.name, c.type]));
  const ok = (n: string) => kinds.has(n) && !NOT_GROWABLE.includes(kinds.get(n)!);
  if (wiring) {
    const target = wiring.target != null && kinds.has(wiring.target) ? wiring.target : null;
    return { inputs: [...new Set(wiring.inputs.map((c) => c.column))].filter((n) => ok(n) && n !== target), target };
  }
  const names = table.columns.map((c) => c.name);
  const target = names.length > 1 ? names[names.length - 1] : null;
  return { inputs: names.filter((n) => ok(n) && n !== target), target };
}

/** The chosen columns still in the table (a renamed or removed one drops out; the target is never an input);
 * none left to grow on — null. */
export function liveColumns(c: GrowColumns | null, table: DataTable | null): GrowColumns | null {
  if (!c || !table) return null;
  const kinds = new Map(table.columns.map((x) => [x.name, x.type]));
  const target = c.target != null && kinds.has(c.target) ? c.target : null;
  const order = table.columns.map((x) => x.name);
  const chosen = new Set(c.inputs);
  const inputs = order.filter((n) => chosen.has(n) && n !== target && !NOT_GROWABLE.includes(kinds.get(n)!));
  return inputs.length ? { inputs, target } : null;
}

/** A column switched into or out of the inputs (kept in the table's order); a target switched in is a target no more. */
export function toggleInput(c: GrowColumns, name: string, on: boolean, order: readonly string[]): GrowColumns {
  const set = new Set(c.inputs);
  if (on) set.add(name);
  else set.delete(name);
  return { inputs: order.filter((n) => set.has(n)), target: on && c.target === name ? null : c.target };
}

/** The column that labels the nodes (null: none) — an input no more. */
export function withTarget(c: GrowColumns, name: string | null): GrowColumns {
  return { inputs: c.inputs.filter((n) => n !== name), target: name };
}

/** Feature numbers typed from 1 ("1-4, 7", "3 5 9") as numbers from 0, in the order given, each once. Empty — every
 * feature (null); a mistake (a word, a range backwards, past `count` when it is known, more than 4096) — undefined. */
export function parseFeatures(text: string, count?: number | null): number[] | null | undefined {
  if (!text.trim()) return null;
  const out: number[] = [];
  for (const raw of text.split(/[,;]+/)) {
    const part = raw.trim();
    if (!part) continue;
    const m = /^(\d+)\s*[-–—…]\s*(\d+)$/.exec(part);
    const runs = m ? [[+m[1], +m[2]]] : part.split(/\s+/).map((x) => (/^\d+$/.test(x) ? [+x, +x] : [NaN, NaN]));
    for (const [a, b] of runs) {
      if (!Number.isFinite(a) || a < 1 || b < a || (count && b > count) || b - a >= 4096) return undefined;
      for (let k = a; k <= b; k++) out.push(k - 1);
      if (out.length > 4096 * 4) return undefined;
    }
  }
  const once = [...new Set(out)];
  return once.length && once.length <= 4096 ? once : undefined;
}

/** Feature numbers back as text from 1, runs as ranges: [0, 1, 2, 3, 6] -> "1-4, 7". */
export function featuresText(f: readonly number[] | null | undefined): string {
  if (!f?.length) return '';
  const parts: string[] = [];
  let i = 0;
  while (i < f.length) {
    let j = i;
    while (j + 1 < f.length && f[j + 1] === f[j] + 1) j++;
    parts.push(j > i + 1 ? `${f[i] + 1}-${f[j] + 1}` : j === i + 1 ? `${f[i] + 1}, ${f[j] + 1}` : `${f[i] + 1}`);
    i = j + 1;
  }
  return parts.join(', ');
}

// --------------------------------------------------------------------------- 08.12: settings kept with the project
function canon(v: unknown): unknown {
  if (Array.isArray(v)) return v.map(canon);
  if (v && typeof v === 'object') {
    const o = v as Record<string, unknown>;
    return Object.fromEntries(Object.keys(o).filter((k) => o[k] !== undefined).sort().map((k) => [k, canon(o[k])]));
  }
  return v;
}

/** The same settings, whatever order their keys came in. */
export function sameSettings(a: unknown, b: unknown): boolean {
  return JSON.stringify(canon(a)) === JSON.stringify(canon(b));
}

/** The settings the window starts with: the first ready settings (none: GNG's own). */
export function defaultGrowSettings(cat: GrowCatalog): GrowSettings {
  return cat.presets.length ? presetSettings(cat, cat.presets[0]) : settingsFor(cat, 'gng');
}

const numbers = (raw: unknown): Record<string, number> =>
  raw && typeof raw === 'object' && !Array.isArray(raw)
    ? Object.fromEntries(Object.entries(raw as Record<string, unknown>).filter(([, v]) => typeof v === 'number' && Number.isFinite(v)) as [string, number][])
    : {};

/** The window's settings read back from a project file (anything else: null). Only their form is checked here; the
 * catalogue fits them to its rules and ranges when the window opens (fitSettings). */
export function readGrowSettings(raw: unknown): GrowSettings | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const g = raw as Record<string, unknown>;
  if (!GROW_ALGORITHMS.includes(g['algorithm'] as GrowAlgorithm)) return null;
  const shape = (g['shape'] && typeof g['shape'] === 'object' ? g['shape'] : {}) as Partial<GrowShape>;
  const int = (v: unknown, lo: number, hi: number, d: number) => (typeof v === 'number' && Number.isInteger(v) && v >= lo && v <= hi ? v : d);
  const out: GrowSettings = {
    algorithm: g['algorithm'] as GrowAlgorithm,
    params: numbers(g['params']),
    limits: numbers(g['limits']),
    source: g['source'] === 'project' ? 'project' : 'shape',
    shape: {
      kind: typeof shape.kind === 'string' ? shape.kind : DEFAULT_SHAPE.kind,
      points: int(shape.points, 50, 10000, DEFAULT_SHAPE.points),
      noise: typeof shape.noise === 'number' && shape.noise >= 0 && shape.noise <= 0.5 ? shape.noise : DEFAULT_SHAPE.noise,
      clusters: int(shape.clusters, 1, 12, DEFAULT_SHAPE.clusters),
      seed: int(shape.seed, 0, 2 ** 31 - 1, DEFAULT_SHAPE.seed),
    },
    labels: g['labels'] !== false,
    standardize: typeof g['standardize'] === 'boolean' ? g['standardize'] : null,
    seed: int(g['seed'], 0, 2 ** 31 - 1, 0),
    snapshots: int(g['snapshots'], 2, 200, DEFAULT_SNAPSHOTS),
  };
  const c = g['columns'] as Partial<GrowColumns> | undefined;
  if (c && Array.isArray(c.inputs) && c.inputs.every((x) => typeof x === 'string')) {
    out.columns = { inputs: [...c.inputs], target: typeof c.target === 'string' ? c.target : null };
  }
  const f = g['features'];
  if (Array.isArray(f) && f.length && f.length <= 4096 && f.every((x) => Number.isInteger(x) && x >= 0)) out.features = [...(f as number[])];
  return out;
}

/** Saved settings fitted to the catalogue: its algorithm's rules (missing: their starting values; unknown: dropped),
 * its limits, each kept in its range; the data's settings as they were. */
export function fitSettings(cat: GrowCatalog, s: GrowSettings): GrowSettings {
  const base = settingsFor(cat, s.algorithm, s);
  const a = cat.algorithms.find((x) => x.id === base.algorithm);
  const params: Record<string, number> = {};
  for (const d of a?.params ?? []) params[d.key] = typeof s.params[d.key] === 'number' ? clampTo(d, s.params[d.key]) : base.params[d.key];
  const limits: Record<string, number> = { ...base.limits };
  for (const d of cat.limits) {
    if (typeof s.limits[d.key] === 'number') limits[d.key] = clampTo({ ...d, value: base.limits[d.key] ?? d.value }, s.limits[d.key]);
  }
  const shape = cat.shapes.some((x) => x.id === base.shape.kind) ? base.shape : { ...base.shape, kind: DEFAULT_SHAPE.kind };
  return { ...base, params, limits, shape };
}

/** A snapshot added to the history — or, for the step the last one has (the final clean-up), put in its place. */
export function mergeSnap(history: readonly GrowSnap[], snap: GrowSnap): GrowSnap[] {
  const last = history[history.length - 1];
  return last && last.step === snap.step ? [...history.slice(0, -1), snap] : [...history, snap];
}

export interface Box {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/** The square the whole growth is drawn in — the points and every snapshot's nodes, so the replay never jumps. */
export function boxOf(points: readonly number[][], snaps: readonly GrowSnap[]): Box {
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  const take = (p: readonly number[]) => {
    const x = p[0];
    const y = p[1] ?? 0;
    if (!Number.isFinite(x) || !Number.isFinite(y)) return;
    x0 = Math.min(x0, x);
    x1 = Math.max(x1, x);
    y0 = Math.min(y0, y);
    y1 = Math.max(y1, y);
  };
  points.forEach(take);
  for (const s of snaps) s.nodes.forEach(take);
  if (!Number.isFinite(x0)) return { x0: -1, y0: -1, x1: 1, y1: 1 };
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;
  const half = (Math.max(x1 - x0, y1 - y0, 1e-6) / 2) * 1.08;
  return { x0: cx - half, y0: cy - half, x1: cx + half, y1: cy + half };
}

/** Where a point of the plane falls in a square picture `size` wide (y up, as in the data). */
export function place(b: Box, size: number): (p: readonly number[]) => [number, number] {
  const k = size / (b.x1 - b.x0 || 1);
  return (p) => [(p[0] - b.x0) * k, (b.y1 - (p[1] ?? 0)) * k];
}

const f1 = (v: number): string => String(Math.round(v * 10) / 10);

/** Circles as one SVG path (two arcs each); `r` one radius or one per circle. */
export function dotsPath(xy: readonly (readonly [number, number])[], r: number | readonly number[]): string {
  let d = '';
  xy.forEach(([x, y], i) => {
    const rr = typeof r === 'number' ? r : r[i];
    d += `M${f1(x - rr)} ${f1(y)}a${f1(rr)} ${f1(rr)} 0 1 0 ${f1(2 * rr)} 0a${f1(rr)} ${f1(rr)} 0 1 0 ${f1(-2 * rr)} 0`;
  });
  return d;
}

/** Edges as one SVG path. */
export function edgesPath(xy: readonly (readonly [number, number])[], edges: readonly number[][]): string {
  let d = '';
  for (const [i, j] of edges) {
    const a = xy[i];
    const b = xy[j];
    if (a && b) d += `M${f1(a[0])} ${f1(a[1])}L${f1(b[0])} ${f1(b[1])}`;
  }
  return d;
}

/** Each node's colour: its cluster (connected part) or its label (-1: none). */
export function colourOf(snap: GrowSnap, by: ColourBy): number[] {
  if (by === 'label' && snap.labels) return snap.labels.map((l) => (l < 0 ? -1 : l % COLOURS));
  return snap.comp.map((c) => c % COLOURS);
}

/** A node's radius in the picture: larger as it wins more (or its density grows). */
export function radiusOf(size: number): number {
  return 2.5 + 3.5 * Math.sqrt(Math.max(0, Math.min(1, size)));
}

/** A curve as SVG polyline points over w × h (`lo`…`hi` the range; missing values skipped). */
export function polyline(values: readonly (number | null | undefined)[], w: number, h: number, lo?: number, hi?: number): string {
  const vs = values.map((v) => (v == null || !Number.isFinite(v) ? null : v));
  const real = vs.filter((v): v is number => v != null);
  if (!real.length) return '';
  const a = lo ?? Math.min(...real);
  const b = hi ?? Math.max(...real);
  const span = b - a || 1;
  const n = vs.length;
  const out: string[] = [];
  vs.forEach((v, i) => {
    if (v == null) return;
    const x = n > 1 ? (i / (n - 1)) * w : w / 2;
    out.push(`${f1(x)},${f1(h - ((v - a) / span) * h)}`);
  });
  return out.join(' ');
}

/** The effect of the rule a setting moves, after a growth. */
export function ruleOf(result: Pick<GrowResult, 'rules'> | null, key: string): GrowRule | null {
  return result?.rules.find((r) => r.params.includes(key)) ?? null;
}

/** A limit reached, by its setting's key. */
export function limitOf(result: Pick<GrowResult, 'limits'> | null, key: string): GrowLimitHit | null {
  return result?.limits.find((l) => (LIMIT_OF[l.code] ?? l.code) === key) ?? null;
}

/** What a project keeps of a grown network. */
export function savedOf(s: GrowSettings, result: GrowResult, snap: GrowSnap, meta: GrowMeta): GrowSaved {
  const { params: _p, limits: _l, seed: _s, algorithm: _a, ...picture } = meta;
  return {
    version: 1,
    settings: structuredClone(s),
    network: structuredClone(result.network),
    summary: { ...result.summary },
    snap: structuredClone(snap),
    picture: structuredClone(picture),
    rules: structuredClone(result.rules),
    limits: structuredClone(result.limits),
    stopped: result.stopped,
    stopped_text: result.stopped_text,
    steps: result.steps,
  };
}

/** A kept network read back from a project file (anything else: null). */
export function readSaved(raw: unknown): GrowSaved | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const g = raw as Partial<GrowSaved>;
  if (g.version !== 1 || !g.settings || !GROW_ALGORITHMS.includes(g.settings.algorithm)) return null;
  if (!g.snap || !Array.isArray(g.snap.nodes) || !Array.isArray(g.snap.edges) || !Array.isArray(g.snap.comp)) return null;
  if (!g.network || !Array.isArray(g.network.edges) || !g.summary || !g.picture || !Array.isArray(g.picture.points)) return null;
  if (!Array.isArray(g.rules) || !Array.isArray(g.limits)) return null;
  return g as GrowSaved;
}

/** A number for an effect in the page's language: whole numbers grouped, small ones as decimals (never 3.9e-5). */
export function effectNumber(v: number, loc: string): string {
  if (!Number.isFinite(v)) return String(v);
  const a = Math.abs(v);
  const digits = Number.isInteger(v) || a >= 100 ? 0 : a >= 1 ? 2 : Math.min(12, 2 - Math.floor(Math.log10(a)));
  return new Intl.NumberFormat(loc, { maximumFractionDigits: digits }).format(v);
}

/** What a growth rule did, in the page's words (a code it does not know: the backend's text). */
export function ruleWords(w: EffectWords, r: GrowRule, loc: string): string {
  const f = w.rule[r.code];
  return f ? f(effectNumber(r.value, loc)) : r.text;
}

/** A limit reached, in the page's words: which, when first (a step, or a generation of evolution), how often. */
export function hitWords(w: EffectWords, h: GrowLimitHit, ga: boolean, loc: string): string {
  const f = w.hit[ga && h.code === 'patience' ? 'patienceGa' : h.code];
  if (!f) return h.text;
  const at = (ga ? w.atGen : w.atStep)(effectNumber(h.first, loc));
  return f(effectNumber(h.limit, loc), at, effectNumber(h.count, loc));
}

/** Why the growth stopped, in the page's words: every step done, or the limit that stopped it. */
export function stoppedWords(w: EffectWords, r: Pick<GrowResult, 'stopped' | 'steps' | 'limits' | 'stopped_text'>, ga: boolean, loc: string): string {
  if (r.stopped === 'steps') return (ga ? w.allGens : w.allSteps)(effectNumber(r.steps, loc));
  const hit = r.limits.find((l) => l.code === r.stopped);
  return hit ? hitWords(w, hit, ga, loc) : r.stopped_text;
}

/** A kept network as the window shows it: its data's picture, its last snapshot and what its rules did. */
export function openSaved(g: GrowSaved): { meta: GrowMeta; history: GrowSnap[]; result: GrowResult } {
  const meta: GrowMeta = {
    ...g.picture,
    algorithm: g.settings.algorithm,
    params: { ...g.settings.params },
    limits: { ...g.settings.limits },
    seed: g.settings.seed,
  };
  const s = g.snap;
  const point: GrowPoint = { step: s.step, n: s.n, m: s.m, clusters: s.clusters, qe: s.qe, acc: s.acc, best: s.best, mean: s.mean, diversity: s.diversity };
  const result: GrowResult = {
    algorithm: g.settings.algorithm,
    steps: g.steps,
    seconds: 0,
    stopped: g.stopped ?? '',
    stopped_text: g.stopped_text,
    rules: g.rules,
    limits: g.limits,
    curve: [point],
    generations: [],
    summary: g.summary,
    network: g.network,
    too_big: g.network.nodes == null,
    numbers: g.network.nodes ? g.network.nodes.length * g.network.dim : 0,
  };
  return { meta, history: [s], result };
}
