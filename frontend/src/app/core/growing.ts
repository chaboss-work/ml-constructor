/**
 * Stage 33 — growing networks: GNG, SOINN, ESOINN and a genetic algorithm. The growing itself is the backend's
 * (backend/mlconstructor/growing_core.py); here are the catalogue's shapes, the settings and the request they make, a
 * growth's snapshots as they come in (a later one for the same step replaces the earlier: the final clean-up), the
 * plane they are drawn in and the curves, the effect each growth rule and limit had, and what a project keeps of a
 * grown network.
 *
 * Framework-free, so it is unit-tested without Angular (growing.spec.ts).
 */
import type { GraphErrorInfo, GraphSpec } from './graph.models';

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

/** What the backend is sent: the settings, and the graph when it grows on the project's rows. */
export function requestOf(s: GrowSettings, project: GraphSpec | null): GrowRequestBody {
  return {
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
