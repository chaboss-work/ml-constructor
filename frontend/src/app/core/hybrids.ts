/**
 * Stage 35 — Hybrids: evolution tunes how the project's network trains (the learning rate, the batch size, the
 * optimizer, the weight decay and the share of every Dropout) while the network itself stays as it is — the search is
 * the backend's (backend/mlconstructor/evolve.py), and a random search of the same size always runs beside it.
 *
 * Here: the window's settings (kept with the project) and the request they make; the search's journal as its events
 * build it, live, or as a project keeps it; any moment of it — the generation on show, the best so far of both
 * searches (the replay is the same view at an earlier moment); where each setting of a copy came from; what "Apply"
 * changes in the project; the journal as CSV; the final check on the test rows (the project's settings, the
 * evolution's best and the random search's best trained anew on new seeds) as its events build it.
 *
 * Framework-free, so it is unit-tested without Angular (hybrids.spec.ts).
 */
import type { GraphSpec } from './graph.models';

export type KnobKind = 'log' | 'pow2' | 'choice' | 'decay' | 'share';
export type KnobValue = number | string;
export type SearchName = 'both' | 'evolution' | 'random';
export type CopyOp = 'project' | 'random' | 'child';
export type CopyStatus = 'trained' | 'broke_down' | 'failed' | 'stopped';
export type SettingOrigin = 'project' | 'drawn' | 'mutated';

/** A setting the search may change (a knob), as the backend describes it. */
export interface HybridKnob {
  /** lr, batch_size, optimizer, weight_decay, dropout:<node id> */
  key: string;
  kind: KnobKind;
  /** in the page's language (the backend says it so) */
  label: string;
  /** the project's own value */
  start: KnobValue;
  /** the range tried (a number's) */
  lo: number;
  hi: number;
  /** how far the window may move the range (null: the optimizer) */
  min: number | null;
  max: number | null;
  /** the batch sizes or the optimizers tried */
  options: KnobValue[];
  /** the Dropout node it belongs to (null: a setting of training) */
  node: string | null;
  on: boolean;
}

/** What the window changed in a knob (each left out: as the backend has it). */
export interface KnobSetting {
  on?: boolean;
  lo?: number;
  hi?: number;
  options?: string[];
}

/** The window's settings, kept with the project as they change (editor.settings.hybrids). */
export interface HybridSettings {
  /** the knobs changed in the window, by key */
  knobs: Record<string, KnobSetting>;
  population: number;
  generations: number;
  elite: number;
  tournament: number;
  crossover: number;
  mutation: number;
  /** a copy's epochs (null: the project's) */
  epochs: number | null;
  /** a cap on a copy's steps (null: the project's) */
  steps: number | null;
  seed: number;
}

/** The design note's search: 8 copies a generation, 6 generations, the 2 best go on unchanged. */
export const DEFAULT_HYBRIDS: HybridSettings = {
  knobs: {},
  population: 8,
  generations: 6,
  elite: 2,
  tournament: 3,
  crossover: 0.7,
  mutation: 0.3,
  epochs: null,
  steps: null,
  seed: 0,
};

/** Every number's range, as the backend takes it (EvolveRequest). */
export const BOUNDS = {
  population: [2, 32],
  generations: [1, 30],
  elite: [0, 31],
  tournament: [1, 32],
  crossover: [0, 1],
  mutation: [0, 1],
  epochs: [1, 100],
  steps: [1, 10_000_000],
  seed: [0, 2 ** 31 - 1],
} as const;
export type BudgetKey = keyof typeof BOUNDS;

export interface HybridBudget {
  population: number;
  generations: number;
  elite: number;
  tournament: number;
  crossover: number;
  mutation: number;
  epochs: number;
  steps: number | null;
}

/** How many copies each search trains (the project's copy is shared, so the total is one less). */
export interface Planned {
  evolution: number;
  random: number;
  total: number;
}

/** How the rows are split: training, validation (the copies are compared on it), test (never read). */
export interface Split {
  train: number;
  validation: number;
  test: number;
}

/** POST /evolve/plan — what a search would do, before it starts. */
export interface HybridPlan {
  knobs: HybridKnob[];
  budget: HybridBudget;
  planned: Planned;
  seed: number;
  task: string;
  /** accuracy (a class) or r2 (a number) */
  metric: string;
  total_params: number;
  fractions: { validation: number; test: number };
  /** the optimizers the search may try (those that take every row at once left out) */
  optimizers: string[];
  warnings: string[];
}

/** A copy of the network with its settings, trained: a row of the journal. */
export interface HybridCopy {
  id: number;
  search: SearchName;
  generation: number;
  op: CopyOp;
  parents: number[];
  genome: Record<string, KnobValue>;
  /** the copy each setting came from */
  origin: Record<string, number>;
  /** the settings a mutation changed in this copy */
  changed: string[];
  /** on the validation part (null: none) */
  score: number | null;
  train_score: number | null;
  val_loss: number | null;
  steps: number;
  seconds: number | null;
  status: CopyStatus;
  note: string | null;
}

/** A generation of the evolution, when it is complete (and the random search's copies of it trained). */
export interface HybridGeneration {
  generation: number;
  population: number[];
  best: number;
  best_score: number | null;
  mean_score: number | null;
  diversity: number;
  best_ever: number;
  best_ever_score: number | null;
  random_best: number;
  random_best_score: number | null;
  trained: number;
  random_trained: number;
}

/** The copy in training (its `training` event), and how far it got. */
export interface HybridLive {
  copy: number;
  search: SearchName;
  generation: number;
  op: CopyOp;
  parents: number[];
  genome: Record<string, KnobValue>;
  origin: Record<string, number>;
  changed: string[];
  step: number;
  total: number | null;
}

/** A search as the window shows it and the project keeps it (the top-level `hybrids` of the project file). */
export interface HybridJournal {
  task: string;
  metric: string;
  seed: number;
  knobs: HybridKnob[];
  budget: HybridBudget;
  planned: Planned;
  total_params: number;
  warnings: string[];
  split: Split | null;
  /** how long the whole search should take, by the project's copy (seconds; null: not known yet) */
  estimate: number | null;
  copies: HybridCopy[];
  generations: HybridGeneration[];
  /** how long it took (null: it did not come to its end) */
  seconds: number | null;
  /** the search came to its end (false: stopped) */
  finished: boolean;
  /** what the rows and their split depend on (the backend's key): the final check refuses another split */
  data: string | null;
  /** the final check on the test rows, once the search is over (null: not done) */
  final: HybridFinal | null;
}

export interface EvolveResult {
  task: string;
  metric: string;
  seed: number;
  knobs: HybridKnob[];
  budget: HybridBudget;
  planned: Planned;
  split: Split | null;
  total_params: number;
  copies: HybridCopy[];
  generations: HybridGeneration[];
  curves: { evolution: (number | null)[]; random: (number | null)[] };
  project: number;
  winner: number;
  random_best: number;
  seconds: number;
  data?: string;
  warnings: string[];
}

/** POST /evolve/stream — the search's events, one a line. */
export type EvolveEvent =
  | { type: 'start'; knobs: HybridKnob[]; budget: HybridBudget; planned: Planned; seed: number; task: string; metric: string; total_params: number; data?: string; warnings: string[] }
  | { type: 'estimate'; seconds_per_copy: number; copies: number; seconds: number; split?: Split | null }
  | ({ type: 'training' } & Omit<HybridLive, 'step' | 'total'>)
  | { type: 'tick'; copy: number; step: number; total: number | null }
  | { type: 'copy'; copy: HybridCopy; trained: number; planned: number }
  | ({ type: 'generation' } & HybridGeneration)
  | { type: 'done'; result: EvolveResult }
  | { type: 'error'; detail: string };

/** The body of POST /evolve/plan and /evolve/stream. */
export interface EvolveRequestBody {
  project: GraphSpec;
  knobs: { key: string; on: boolean; lo?: number; hi?: number; options?: string[] }[];
  population: number;
  generations: number;
  elite: number;
  tournament: number;
  crossover: number;
  mutation: number;
  epochs: number | null;
  steps: number | null;
  seed: number;
}

// ------------------------------------------------------------------------------------------------ the settings
/** A number kept in its range (an integer where the backend takes one). */
export function clampBudget(key: BudgetKey, v: number): number {
  const [lo, hi] = BOUNDS[key];
  const n = key === 'crossover' || key === 'mutation' ? Math.round(v * 100) / 100 : Math.round(v);
  return Math.min(hi, Math.max(lo, Number.isFinite(n) ? n : lo));
}

/** The settings after a number of the search changed: the elite stays below the population, a tournament within it. */
export function withBudget(s: HybridSettings, key: BudgetKey, v: number | null): HybridSettings {
  const next: HybridSettings = { ...s, knobs: s.knobs };
  if (key === 'epochs' || key === 'steps') next[key] = v == null ? null : clampBudget(key, v);
  else next[key] = clampBudget(key, v ?? DEFAULT_HYBRIDS[key]);
  next.elite = Math.min(next.elite, next.population - 1);
  next.tournament = Math.min(next.tournament, next.population);
  return next;
}

/** How many copies the search trains with these settings (if no child repeats a copy) — the backend's count. */
export function plannedOf(s: Pick<HybridSettings, 'population' | 'generations' | 'elite'>): Planned {
  const ev = s.population + (s.generations - 1) * (s.population - s.elite);
  return { evolution: ev, random: ev, total: 2 * ev - 1 };
}

/** A knob as the window shows it: on or off, the range tried, the options. */
export function knobView(k: HybridKnob, set: KnobSetting | undefined): { on: boolean; lo: number; hi: number; options: string[] } {
  return {
    on: set?.on ?? true,
    lo: set?.lo ?? k.lo,
    hi: set?.hi ?? k.hi,
    options: set?.options ?? k.options.map(String),
  };
}

/** The powers of two from lo to hi (the batch sizes tried). */
export function powersIn(lo: number, hi: number): number[] {
  const out: number[] = [];
  for (let p = 1; p <= hi && p <= 4096; p *= 2) if (p >= lo) out.push(p);
  return out;
}

/** The settings after a knob changed in the window; what equals the backend's default is not written down. */
export function withKnob(s: HybridSettings, k: HybridKnob, change: KnobSetting): HybridSettings {
  const cur = knobView(k, s.knobs[k.key]);
  const next = { ...cur, ...change };
  const own: KnobSetting = {};
  if (!next.on) own.on = false;
  if (k.kind === 'choice') {
    const keep = k.options.map(String);
    const opts = next.options.filter((o, i, a) => a.indexOf(o) === i);
    if (opts.length && (opts.length !== keep.length || opts.some((o) => !keep.includes(o)))) own.options = opts;
  } else {
    let lo = next.lo;
    let hi = next.hi;
    if (k.min != null) lo = Math.max(k.min, lo);
    if (k.max != null) hi = Math.min(k.max, hi);
    if (lo > hi) [lo, hi] = [hi, lo];
    if (lo !== k.lo) own.lo = lo;
    if (hi !== k.hi) own.hi = hi;
  }
  const knobs = { ...s.knobs };
  if (Object.keys(own).length) knobs[k.key] = own;
  else delete knobs[k.key];
  return { ...s, knobs };
}

/** The knobs the search will change (ticked and with something to try). */
export function knobsOn(s: HybridSettings, knobs: readonly HybridKnob[]): HybridKnob[] {
  return knobs.filter((k) => knobView(k, s.knobs[k.key]).on);
}

/** The request: the project, the knobs changed in the window (only this project's), the search's settings. */
export function requestOf(s: HybridSettings, project: GraphSpec, knobs: readonly HybridKnob[]): EvolveRequestBody {
  const out: EvolveRequestBody['knobs'] = [];
  for (const k of knobs) {
    const set = s.knobs[k.key];
    if (!set) continue;
    const v = knobView(k, set);
    out.push({
      key: k.key,
      on: v.on,
      ...(k.kind !== 'choice' && set.lo != null ? { lo: v.lo } : {}),
      ...(k.kind !== 'choice' && set.hi != null ? { hi: v.hi } : {}),
      ...(k.kind === 'choice' && set.options ? { options: [...v.options] } : {}),
    });
  }
  return {
    project,
    knobs: out,
    population: s.population,
    generations: s.generations,
    elite: Math.min(s.elite, s.population - 1),
    tournament: Math.min(s.tournament, s.population),
    crossover: s.crossover,
    mutation: s.mutation,
    epochs: s.epochs,
    steps: s.steps,
    seed: s.seed,
  };
}

const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);
const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

/** The window's settings read back from a project file (nothing valid: null); each number kept in its range. */
export function readHybridSettings(raw: unknown): HybridSettings | null {
  if (!isObj(raw)) return null;
  let s: HybridSettings = { ...DEFAULT_HYBRIDS, knobs: {} };
  for (const key of ['population', 'generations', 'elite', 'tournament', 'crossover', 'mutation', 'seed'] as const) {
    if (isNum(raw[key])) s = withBudget(s, key, raw[key] as number);
  }
  for (const key of ['epochs', 'steps'] as const) {
    if (isNum(raw[key])) s = withBudget(s, key, raw[key] as number);
  }
  if (isObj(raw['knobs'])) {
    for (const [key, v] of Object.entries(raw['knobs'])) {
      if (!isObj(v) || key.length > 200) continue;
      const own: KnobSetting = {};
      if (v['on'] === false) own.on = false;
      if (isNum(v['lo'])) own.lo = v['lo'];
      if (isNum(v['hi'])) own.hi = v['hi'];
      const o = v['options'];
      if (Array.isArray(o) && o.length && o.length <= 32 && o.every((x) => typeof x === 'string')) own.options = [...o];
      if (Object.keys(own).length) s.knobs[key] = own;
    }
  }
  return s;
}

// ------------------------------------------------------------------------------------------------ the journal
export interface HybridState {
  journal: HybridJournal | null;
  live: HybridLive | null;
}

/** The journal after one event of the search (a new object each time: the view redraws on it). */
export function applyEvent(st: HybridState, e: EvolveEvent): HybridState {
  const j = st.journal;
  switch (e.type) {
    case 'start':
      return {
        journal: {
          task: e.task, metric: e.metric, seed: e.seed, knobs: e.knobs, budget: e.budget, planned: e.planned,
          total_params: e.total_params, warnings: e.warnings ?? [], split: null, estimate: null, copies: [], generations: [],
          seconds: null, finished: false, data: e.data ?? null, final: null,
        },
        live: null,
      };
    case 'estimate':
      return j ? { ...st, journal: { ...j, estimate: e.seconds, split: e.split ?? j.split } } : st;
    case 'training': {
      const { type: _t, ...live } = e;
      return { ...st, live: { ...live, step: 0, total: null } };
    }
    case 'tick':
      return st.live && st.live.copy === e.copy ? { ...st, live: { ...st.live, step: e.step, total: e.total } } : st;
    case 'copy':
      if (!j) return st;
      return {
        journal: { ...j, copies: [...j.copies.filter((c) => c.id !== e.copy.id), e.copy] },
        live: st.live && st.live.copy === e.copy.id ? null : st.live,
      };
    case 'generation': {
      if (!j) return st;
      const { type: _t, ...g } = e;
      return { ...st, journal: { ...j, generations: [...j.generations.filter((x) => x.generation !== g.generation), g] } };
    }
    case 'done': {
      if (!j) return st;
      const r = e.result;
      return {
        journal: {
          ...j, copies: r.copies, generations: r.generations, split: r.split, seconds: r.seconds, warnings: r.warnings, finished: true,
          data: r.data ?? j.data,
        },
        live: null,
      };
    }
    default:
      return st;
  }
}

/** The journal of a search stopped by hand: the copy that was in training goes in as "stopped" (no score). */
export function stoppedJournal(st: HybridState): HybridJournal | null {
  const j = st.journal;
  if (!j || j.finished) return j;
  const l = st.live;
  if (!l || j.copies.some((c) => c.id === l.copy)) return j;
  const row: HybridCopy = {
    id: l.copy, search: l.search, generation: l.generation, op: l.op, parents: [...l.parents], genome: { ...l.genome },
    origin: { ...l.origin }, changed: [...l.changed], score: null, train_score: null, val_loss: null, steps: l.step,
    seconds: null, status: 'stopped', note: null,
  };
  return { ...j, copies: [...j.copies, row] };
}

const SEARCHES: readonly SearchName[] = ['both', 'evolution', 'random'];
const OPS: readonly CopyOp[] = ['project', 'random', 'child'];
const STATUSES: readonly CopyStatus[] = ['trained', 'broke_down', 'failed', 'stopped'];
const KINDS: readonly KnobKind[] = ['log', 'pow2', 'choice', 'decay', 'share'];
const ints = (v: unknown): v is number[] => Array.isArray(v) && v.every((x) => Number.isInteger(x));
const numOrNull = (v: unknown): number | null => (isNum(v) ? v : null);
const values = (v: unknown): v is Record<string, KnobValue> =>
  isObj(v) && Object.values(v).every((x) => isNum(x) || typeof x === 'string');

function readCopy(raw: unknown): HybridCopy | null {
  if (!isObj(raw)) return null;
  const c = raw;
  if (!Number.isInteger(c['id']) || !Number.isInteger(c['generation'])) return null;
  if (!SEARCHES.includes(c['search'] as SearchName) || !OPS.includes(c['op'] as CopyOp)) return null;
  if (!ints(c['parents']) || !values(c['genome']) || !isObj(c['origin'])) return null;
  if (!Object.values(c['origin']).every((x) => Number.isInteger(x))) return null;
  return {
    id: c['id'] as number,
    search: c['search'] as SearchName,
    generation: c['generation'] as number,
    op: c['op'] as CopyOp,
    parents: [...(c['parents'] as number[])],
    genome: { ...(c['genome'] as Record<string, KnobValue>) },
    origin: { ...(c['origin'] as Record<string, number>) },
    changed: Array.isArray(c['changed']) ? c['changed'].filter((x): x is string => typeof x === 'string') : [],
    score: numOrNull(c['score']),
    train_score: numOrNull(c['train_score']),
    val_loss: numOrNull(c['val_loss']),
    steps: isNum(c['steps']) ? c['steps'] : 0,
    seconds: numOrNull(c['seconds']),
    status: STATUSES.includes(c['status'] as CopyStatus) ? (c['status'] as CopyStatus) : 'trained',
    note: typeof c['note'] === 'string' ? c['note'] : null,
  };
}

function readKnob(raw: unknown): HybridKnob | null {
  if (!isObj(raw) || typeof raw['key'] !== 'string' || typeof raw['label'] !== 'string') return null;
  if (!KINDS.includes(raw['kind'] as KnobKind)) return null;
  const start = raw['start'];
  if (!isNum(start) && typeof start !== 'string') return null;
  const opts = Array.isArray(raw['options']) ? raw['options'].filter((x): x is KnobValue => isNum(x) || typeof x === 'string') : [];
  return {
    key: raw['key'], kind: raw['kind'] as KnobKind, label: raw['label'], start,
    lo: isNum(raw['lo']) ? raw['lo'] : 0, hi: isNum(raw['hi']) ? raw['hi'] : 0,
    min: numOrNull(raw['min']), max: numOrNull(raw['max']), options: opts,
    node: typeof raw['node'] === 'string' ? raw['node'] : null, on: raw['on'] !== false,
  };
}

function readGeneration(raw: unknown): HybridGeneration | null {
  if (!isObj(raw) || !Number.isInteger(raw['generation']) || !ints(raw['population'])) return null;
  const int = (k: string) => (Number.isInteger(raw[k]) ? (raw[k] as number) : 0);
  return {
    generation: raw['generation'] as number, population: [...(raw['population'] as number[])], best: int('best'),
    best_score: numOrNull(raw['best_score']), mean_score: numOrNull(raw['mean_score']),
    diversity: isNum(raw['diversity']) ? raw['diversity'] : 0, best_ever: int('best_ever'),
    best_ever_score: numOrNull(raw['best_ever_score']), random_best: int('random_best'),
    random_best_score: numOrNull(raw['random_best_score']), trained: int('trained'), random_trained: int('random_trained'),
  };
}

/** The journal a project keeps, read back (anything broken: null — the window starts empty). At most 4 000 copies. */
export function readJournal(raw: unknown): HybridJournal | null {
  if (!isObj(raw) || !Array.isArray(raw['copies']) || !Array.isArray(raw['knobs']) || !Array.isArray(raw['generations'])) return null;
  if (raw['copies'].length > 4000 || raw['generations'].length > 64 || raw['knobs'].length > 256) return null;
  const copies = raw['copies'].map(readCopy);
  const knobs = raw['knobs'].map(readKnob);
  const gens = raw['generations'].map(readGeneration);
  if (copies.some((c) => !c) || knobs.some((k) => !k) || gens.some((g) => !g)) return null;
  const b = isObj(raw['budget']) ? raw['budget'] : {};
  const p = isObj(raw['planned']) ? raw['planned'] : {};
  const num = (o: Record<string, unknown>, k: string, d: number) => (isNum(o[k]) ? (o[k] as number) : d);
  return {
    task: typeof raw['task'] === 'string' ? raw['task'] : 'classification',
    metric: typeof raw['metric'] === 'string' ? raw['metric'] : 'accuracy',
    seed: num(raw, 'seed', 0),
    knobs: knobs as HybridKnob[],
    budget: {
      population: num(b, 'population', 8), generations: num(b, 'generations', 6), elite: num(b, 'elite', 2),
      tournament: num(b, 'tournament', 3), crossover: num(b, 'crossover', 0.7), mutation: num(b, 'mutation', 0.3),
      epochs: num(b, 'epochs', 1), steps: isNum(b['steps']) ? b['steps'] : null,
    },
    planned: { evolution: num(p, 'evolution', 0), random: num(p, 'random', 0), total: num(p, 'total', 0) },
    total_params: num(raw, 'total_params', 0),
    warnings: Array.isArray(raw['warnings']) ? raw['warnings'].filter((x): x is string => typeof x === 'string') : [],
    split: readSplit(raw['split']),
    estimate: numOrNull(raw['estimate']),
    copies: copies as HybridCopy[],
    generations: gens as HybridGeneration[],
    seconds: numOrNull(raw['seconds']),
    finished: raw['finished'] === true,
    data: typeof raw['data'] === 'string' && raw['data'].length <= 64 ? raw['data'] : null,
    final: readFinal(raw['final']),
  };
}

function readSplit(raw: unknown): Split | null {
  return isObj(raw) && isNum(raw['train']) && isNum(raw['validation']) && isNum(raw['test'])
    ? { train: raw['train'], validation: raw['validation'], test: raw['test'] }
    : null;
}

// ------------------------------------------------------------------------------------------------ any moment of it
type Ranked = Pick<HybridCopy, 'id' | 'score'>;
const scoreOf = (c: Ranked): number => (c.score == null ? -Infinity : c.score);

/** Best first; of two equal, the one trained earlier (the backend's order). */
export function byRank(a: Ranked, b: Ranked): number {
  const x = scoreOf(a);
  const y = scoreOf(b);
  return x !== y ? (x > y ? -1 : 1) : a.id - b.id;
}

const ofSearch = (c: HybridCopy, search: 'evolution' | 'random') => c.status !== 'stopped' && (c.search === search || c.search === 'both');

/** The best copy a search trained among these (the project's copy counts for both; null: none yet). */
export function bestOf(copies: readonly HybridCopy[], search: 'evolution' | 'random'): HybridCopy | null {
  const own = copies.filter((c) => ofSearch(c, search));
  return own.length ? [...own].sort(byRank)[0] : null;
}

/** The best score so far after each copy a search trained (the project's copy first) — the backend's curves. */
export function curvesOf(copies: readonly HybridCopy[]): { evolution: (number | null)[]; random: (number | null)[] } {
  const curve = (search: 'evolution' | 'random') => {
    const out: (number | null)[] = [];
    let best: number | null = null;
    for (const c of copies) {
      if (!ofSearch(c, search)) continue;
      if (c.score != null && (best == null || c.score > best)) best = c.score;
      out.push(best);
    }
    return out;
  };
  return { evolution: curve('evolution'), random: curve('random') };
}

/** The moment `shown` rows into the journal: the evolution's generation on show (its copies so far, the best that
 * went on unchanged first) and the random search's copies of that generation. */
export function populationAt(j: HybridJournal, shown: number): { generation: number; ids: number[]; random: number[] } {
  const rows = j.copies.slice(0, Math.max(0, shown));
  if (!rows.length) return { generation: 0, ids: [], random: [] };
  const g = rows[rows.length - 1].generation;
  const seen = new Set(rows.map((c) => c.id));
  const random = rows.filter((c) => c.search === 'random' && c.generation === g).map((c) => c.id);
  const known = j.generations.find((x) => x.generation === g);
  if (known) return { generation: g, ids: known.population.filter((id) => seen.has(id)), random };
  const byId = new Map(j.copies.map((c) => [c.id, c]));
  const prev = j.generations.find((x) => x.generation === g - 1);
  const elite = prev
    ? prev.population.map((id) => byId.get(id)).filter((c): c is HybridCopy => !!c).sort(byRank).slice(0, j.budget.elite).map((c) => c.id)
    : [];
  const own = rows.filter((c) => c.generation === g && c.search !== 'random' && !elite.includes(c.id)).map((c) => c.id);
  return { generation: g, ids: [...elite, ...own], random };
}

/** The best that go on unchanged from a generation (its elite). */
export function eliteOf(j: HybridJournal, g: HybridGeneration): number[] {
  const byId = new Map(j.copies.map((c) => [c.id, c]));
  return g.population.map((id) => byId.get(id)).filter((c): c is HybridCopy => !!c).sort(byRank).slice(0, j.budget.elite).map((c) => c.id);
}

export interface Lineage {
  copy: number;
  /** each setting: its value, the copy it came from and how it got there */
  knobs: { key: string; value: KnobValue; from: number; how: SettingOrigin }[];
  /** every ancestor, by generation (the oldest first) */
  ancestors: { generation: number; ids: number[] }[];
}

/** Where each setting of a copy came from (the project, a draw of the first generation or a mutation, and in which
 * copy), and its ancestors back to the first generation — computed from the journal, for any copy. */
export function lineageOf(j: HybridJournal, id: number): Lineage | null {
  const byId = new Map(j.copies.map((c) => [c.id, c]));
  const c = byId.get(id);
  if (!c) return null;
  const how: Record<CopyOp, SettingOrigin> = { project: 'project', random: 'drawn', child: 'mutated' };
  const knobs = Object.entries(c.genome).map(([key, value]) => {
    const from = c.origin[key] ?? c.id;
    return { key, value, from, how: how[byId.get(from)?.op ?? c.op] };
  });
  const seen = new Set<number>();
  const todo = [...c.parents];
  while (todo.length) {
    const a = todo.pop()!;
    if (seen.has(a)) continue;
    seen.add(a);
    todo.push(...(byId.get(a)?.parents ?? []));
  }
  const gens = new Map<number, number[]>();
  for (const a of [...seen].sort((x, y) => x - y)) {
    const g = byId.get(a)?.generation ?? 0;
    gens.set(g, [...(gens.get(g) ?? []), a]);
  }
  return {
    copy: id,
    knobs,
    ancestors: [...gens.entries()].sort((a, b) => a[0] - b[0]).map(([generation, ids]) => ({ generation, ids })),
  };
}

// ------------------------------------------------------------------------------------------------ the final check
export type FinalName = 'project' | 'evolution' | 'random';
export type FinalVerdictKind = 'better' | 'worse' | 'within' | 'same' | 'few_seeds';

/** A network of the final check: a contestant trained anew on a seed, measured on the parts of the split. */
export interface FinalResult {
  contender: FinalName;
  seed: number;
  /** on the test rows (null: none — it did not train) */
  test: number | null;
  validation: number | null;
  train: number | null;
  steps: number;
  seconds: number | null;
  status: CopyStatus;
  note: string | null;
  /** the contestant with the very same settings, whose numbers these are (nothing trained) */
  same_as: FinalName | null;
}

/** A contestant of the final check: its settings, its networks, the mean and the spread of its test scores. */
export interface FinalContender {
  name: FinalName;
  genome: Record<string, KnobValue>;
  same_as: FinalName | null;
  results: FinalResult[];
  /** over the seeds it finished (null: none yet) */
  mean: number | null;
  /** the highest minus the lowest, over those seeds */
  spread: number | null;
}

/** Is `a` better than `b` on the test rows — by more than the spread between the seeds (the backend decides). */
export interface FinalVerdict {
  a: FinalName;
  b: FinalName;
  seeds: number;
  gap: number | null;
  margin: number | null;
  verdict: FinalVerdictKind;
}

/** The final check as the window shows it and the journal keeps it (journal.final). */
export interface HybridFinal {
  metric: string;
  seed: number;
  seeds: number[];
  epochs: number;
  steps: number | null;
  /** how many networks train (a contestant with the very settings of another trains none) */
  planned: number;
  /** the copies of the journal whose settings were checked */
  copies: { evolution: number | null; random: number | null };
  contenders: FinalContender[];
  verdicts: FinalVerdict[];
  rows: Split | null;
  seconds: number | null;
  /** the check came to its end (false: stopped) */
  finished: boolean;
}

/** The network of the final check in training, and how far it got. */
export interface FinalLive {
  contender: FinalName;
  seed: number;
  step: number;
  total: number | null;
}

export interface FinalState {
  final: HybridFinal | null;
  live: FinalLive | null;
}

/** POST /evolve/final — the final check's events, one a line. */
export type FinalEvent =
  | {
    type: 'start'; contenders: Pick<FinalContender, 'name' | 'genome' | 'same_as'>[]; seeds: number[]; planned: number; seed: number;
    task: string; metric: string; epochs: number; steps: number | null;
  }
  | { type: 'training'; contender: FinalName; seed: number }
  | { type: 'tick'; contender: FinalName; seed: number; step: number; total: number | null }
  | ({ type: 'result' } & FinalResult)
  | {
    type: 'done';
    result: { metric: string; seeds: number[]; rows: Split | null; epochs: number; steps: number | null; contenders: FinalContender[]; verdicts: FinalVerdict[]; seconds: number };
  }
  | { type: 'error'; detail: string };

/** The body of POST /evolve/final. */
export interface FinalRequestBody {
  project: GraphSpec;
  /** the project's settings the search started from (its copy of the project) */
  baseline: Record<string, KnobValue> | null;
  evolution: Record<string, KnobValue> | null;
  random: Record<string, KnobValue> | null;
  seeds: number;
  seed: number;
  data: string | null;
}

/** The final check by default: three new seeds (the backend's FINAL_SEEDS). */
export const FINAL_SEEDS = 3;

/** The final check of a search: the project's settings as the search started from them (the journal's copy of the
 * project — after "Apply" the project's own are the winner's), the best copy each search trained, the search's seed
 * (the new seeds come from it) and the key of its split (null: no copy trained). */
export function finalRequestOf(j: HybridJournal, project: GraphSpec, seeds = FINAL_SEEDS): { body: FinalRequestBody; copies: HybridFinal['copies'] } | null {
  const trained = j.copies.filter((c) => c.status === 'trained');
  const evo = bestOf(trained, 'evolution');
  if (!evo) return null;
  const rnd = bestOf(trained, 'random');
  const own = j.copies.find((c) => c.op === 'project');
  return {
    body: {
      project, baseline: own ? { ...own.genome } : null, evolution: { ...evo.genome }, random: rnd ? { ...rnd.genome } : null,
      seeds, seed: j.seed, data: j.data,
    },
    copies: { evolution: evo.id, random: rnd?.id ?? null },
  };
}

const meanOf = (xs: readonly number[]): number | null => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);

/** A contestant with the mean and the spread of the test scores it has (the backend's numbers, recounted as they come). */
export function summed(c: FinalContender): FinalContender {
  const t = c.results.map((r) => r.test).filter((v): v is number => v != null && Number.isFinite(v));
  return { ...c, mean: meanOf(t), spread: t.length ? Math.max(...t) - Math.min(...t) : null };
}

const contenderOf = (c: Pick<FinalContender, 'name' | 'genome' | 'same_as'> & { results?: FinalResult[] }): FinalContender =>
  summed({ name: c.name, genome: { ...c.genome }, same_as: c.same_as ?? null, results: (c.results ?? []).map((r) => ({ ...r })), mean: null, spread: null });

/** The final check after one of its events (a new object each time). `copies`: the copies of the journal checked. */
export function applyFinalEvent(st: FinalState, e: FinalEvent, copies: HybridFinal['copies'] = { evolution: null, random: null }): FinalState {
  const f = st.final;
  switch (e.type) {
    case 'start':
      return {
        final: {
          metric: e.metric, seed: e.seed, seeds: [...e.seeds], epochs: e.epochs, steps: e.steps, planned: e.planned, copies: { ...copies },
          contenders: e.contenders.map(contenderOf), verdicts: [], rows: null, seconds: null, finished: false,
        },
        live: null,
      };
    case 'training':
      return { ...st, live: { contender: e.contender, seed: e.seed, step: 0, total: null } };
    case 'tick':
      return st.live && st.live.contender === e.contender && st.live.seed === e.seed ? { ...st, live: { ...st.live, step: e.step, total: e.total } } : st;
    case 'result': {
      if (!f) return st;
      const { type: _t, ...r } = e;
      const contenders = f.contenders.map((c) => (c.name === r.contender ? summed({ ...c, results: [...c.results.filter((x) => x.seed !== r.seed), r] }) : c));
      const live = st.live && st.live.contender === r.contender && st.live.seed === r.seed ? null : st.live;
      return { final: { ...f, contenders }, live };
    }
    case 'done': {
      if (!f) return st;
      const r = e.result;
      return {
        final: {
          ...f, seeds: [...r.seeds], rows: r.rows, epochs: r.epochs, steps: r.steps, contenders: r.contenders.map(contenderOf),
          verdicts: r.verdicts.map((v) => ({ ...v })), seconds: r.seconds, finished: true,
        },
        live: null,
      };
    }
    default:
      return st;
  }
}

const NAMES: readonly FinalName[] = ['project', 'evolution', 'random'];
const VERDICTS: readonly FinalVerdictKind[] = ['better', 'worse', 'within', 'same', 'few_seeds'];
const nameOrNull = (v: unknown): FinalName | null => (NAMES.includes(v as FinalName) ? (v as FinalName) : null);
const idOrNull = (v: unknown): number | null => (Number.isInteger(v) ? (v as number) : null);

function readFinalResult(raw: unknown): FinalResult | null {
  if (!isObj(raw) || !nameOrNull(raw['contender']) || !Number.isInteger(raw['seed'])) return null;
  return {
    contender: raw['contender'] as FinalName, seed: raw['seed'] as number, test: numOrNull(raw['test']), validation: numOrNull(raw['validation']),
    train: numOrNull(raw['train']), steps: isNum(raw['steps']) ? raw['steps'] : 0, seconds: numOrNull(raw['seconds']),
    status: STATUSES.includes(raw['status'] as CopyStatus) ? (raw['status'] as CopyStatus) : 'trained',
    note: typeof raw['note'] === 'string' ? raw['note'] : null, same_as: nameOrNull(raw['same_as']),
  };
}

function readVerdict(raw: unknown): FinalVerdict | null {
  if (!isObj(raw) || !nameOrNull(raw['a']) || !nameOrNull(raw['b']) || !VERDICTS.includes(raw['verdict'] as FinalVerdictKind)) return null;
  return {
    a: raw['a'] as FinalName, b: raw['b'] as FinalName, seeds: isNum(raw['seeds']) ? raw['seeds'] : 0, gap: numOrNull(raw['gap']),
    margin: numOrNull(raw['margin']), verdict: raw['verdict'] as FinalVerdictKind,
  };
}

/** The final check a journal keeps, read back (anything broken: null); the means and spreads recounted from the scores. */
export function readFinal(raw: unknown): HybridFinal | null {
  if (!isObj(raw) || !Array.isArray(raw['contenders']) || !ints(raw['seeds']) || !Array.isArray(raw['verdicts'])) return null;
  if (raw['contenders'].length > 3 || (raw['seeds'] as number[]).length > 10 || raw['verdicts'].length > 3) return null;
  const contenders: FinalContender[] = [];
  for (const c of raw['contenders']) {
    if (!isObj(c) || !nameOrNull(c['name']) || !values(c['genome']) || !Array.isArray(c['results']) || c['results'].length > 10) return null;
    const results = c['results'].map(readFinalResult);
    if (results.some((r) => !r)) return null;
    contenders.push(contenderOf({ name: c['name'] as FinalName, genome: c['genome'], same_as: nameOrNull(c['same_as']), results: results as FinalResult[] }));
  }
  const verdicts = raw['verdicts'].map(readVerdict);
  if (verdicts.some((v) => !v)) return null;
  const cp = isObj(raw['copies']) ? raw['copies'] : {};
  return {
    metric: typeof raw['metric'] === 'string' ? raw['metric'] : 'accuracy',
    seed: isNum(raw['seed']) ? raw['seed'] : 0,
    seeds: [...(raw['seeds'] as number[])],
    epochs: isNum(raw['epochs']) ? raw['epochs'] : 1,
    steps: numOrNull(raw['steps']),
    planned: isNum(raw['planned']) ? raw['planned'] : 0,
    copies: { evolution: idOrNull(cp['evolution']), random: idOrNull(cp['random']) },
    contenders,
    verdicts: verdicts as FinalVerdict[],
    rows: readSplit(raw['rows']),
    seconds: numOrNull(raw['seconds']),
    finished: raw['finished'] === true,
  };
}

// ------------------------------------------------------------------------------------------------ apply, export
/** What "Apply" changes in the project: the settings of training a copy had, and its Dropout shares by node. */
export interface HybridPatch {
  lr?: number;
  batch_size?: number;
  optimizer?: string;
  weight_decay?: number;
  dropout: Record<string, number>;
}

export function patchOf(c: Pick<HybridCopy, 'genome'>): HybridPatch {
  const g = c.genome;
  const out: HybridPatch = { dropout: {} };
  if (isNum(g['lr'])) out.lr = g['lr'];
  if (isNum(g['batch_size'])) out.batch_size = g['batch_size'];
  if (typeof g['optimizer'] === 'string') out.optimizer = g['optimizer'];
  if (isNum(g['weight_decay'])) out.weight_decay = g['weight_decay'];
  for (const [k, v] of Object.entries(g)) if (k.startsWith('dropout:') && isNum(v)) out.dropout[k.slice(8)] = v;
  return out;
}

/** The project with a copy's settings, as the backend trains it (its apply_genome): "Export .py" writes this network. */
export function specWith(spec: GraphSpec, p: HybridPatch): GraphSpec {
  const train = { ...spec.train };
  if (p.lr != null) train.lr = p.lr;
  if (p.batch_size != null) train.batch_size = p.batch_size;
  if (p.optimizer != null) train.optimizer = p.optimizer;
  if (p.weight_decay != null) train.weight_decay = p.weight_decay;
  const own = (id: string) => Object.prototype.hasOwnProperty.call(p.dropout, id);
  const nodes = spec.nodes.map((n) => (own(n.id) ? { ...n, params: { ...n.params, p: p.dropout[n.id] } } : n));
  return { ...spec, train, nodes };
}

/** The column names and words of the CSV, in the page's language. */
export interface CsvWords {
  head: { id: string; search: string; generation: string; op: string; parents: string; score: string; train: string; loss: string; steps: string; seconds: string; status: string; note: string };
  search: Record<SearchName, string>;
  op: Record<CopyOp, string>;
  status: Record<CopyStatus, string>;
}

const cell = (v: unknown): string => {
  const s = v == null ? '' : String(v);
  return /[",\n;]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};

/** The journal as CSV: a row a copy; the knobs' columns by their names; numbers as they are (a dot for decimals). */
export function csvOf(j: HybridJournal, w: CsvWords): string {
  const keys = j.knobs.filter((k) => k.on).map((k) => k.key);
  const label = new Map(j.knobs.map((k) => [k.key, k.label]));
  const h = w.head;
  const rows = [[h.id, h.search, h.generation, h.op, h.parents, ...keys.map((k) => label.get(k) ?? k), h.score, h.train, h.loss, h.steps, h.seconds, h.status, h.note]];
  for (const c of j.copies) {
    rows.push([
      String(c.id), w.search[c.search], String(c.generation + 1), w.op[c.op], c.parents.join(' '),
      ...keys.map((k) => (c.genome[k] == null ? '' : String(c.genome[k]))),
      c.score == null ? '' : String(c.score), c.train_score == null ? '' : String(c.train_score), c.val_loss == null ? '' : String(c.val_loss),
      String(c.steps), c.seconds == null ? '' : String(c.seconds), w.status[c.status], c.note ?? '',
    ]);
  }
  return rows.map((r) => r.map(cell).join(',')).join('\n') + '\n';
}

/** A curve over a fixed axis: n points across the width (a search not finished yet stops short of the end). */
export function curvePoints(values: readonly (number | null)[], n: number, w: number, h: number, lo: number, hi: number): string {
  const span = hi - lo || 1;
  const out: string[] = [];
  values.forEach((v, i) => {
    if (v == null || !Number.isFinite(v)) return;
    const x = n > 1 ? (i / (n - 1)) * w : w / 2;
    const y = h - ((Math.min(hi, Math.max(lo, v)) - lo) / span) * h;
    out.push(`${Math.round(x * 10) / 10},${Math.round(y * 10) / 10}`);
  });
  return out.join(' ');
}
