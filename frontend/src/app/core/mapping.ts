/**
 * Stage 28 — your table wired to the network.
 *
 * Which columns feed the network's Input (in order, and how each becomes numbers), which one is the target —
 * and the checks the editor runs on that wiring before anything trains: errors (training would refuse),
 * warnings (it would train, but probably not as meant) and hints, each with a fix where one helps. The backend
 * makes the numbers (mlconstructor/mapping.py); this module follows its rules for what the network will see —
 * the features and their names, the classes, the task — and both sides are tested on the same cases
 * (table-cases.json, written by the backend's tests).
 *
 * Framework-free on purpose: unit-tested without Angular (mapping.spec.ts).
 */
import type { ColumnMapping, DataTable, MappedColumn, TableCell } from './graph.models';
import { cellText, isMissing, parseNumber, timeValue } from './table';
import type { Dict } from './i18n/en';

export type { ColumnMapping, MappedColumn };
export type Task = 'classification' | 'regression';

export const SCALES: readonly NonNullable<MappedColumn['scale']>[] = ['none', 'minmax', 'zscore'];
export const ENCODES: readonly NonNullable<MappedColumn['encode']>[] = ['auto', 'onehot', 'label'];
export const FILLS: readonly NonNullable<MappedColumn['fill']>[] = ['none', 'mean', 'median', 'mode', 'zero', 'drop'];
/** a correlation this strong with the target is suspicious: a copy of the answer, or a peek into the future */
export const LEAK_R = 0.98;
/** the largest class this many times the smallest: imbalanced */
export const IMBALANCE = 5;
/** fewer rows than this in a class: the validation and test parts may get none */
export const FEW_PER_CLASS = 5;
/** typical sizes this many times apart (a one-hot flag or a scaled number is about 1): a network learns poorly
 * without scaling — a table of 400 customers trained to 61 % with its numbers as they were (up to ~66 next to the
 * flags), to 84 % with them on the z-score */
export const SCALE_GAP = 10;
const DAY_MS = 86_400_000;

// --------------------------------------------------------------------------- //
// The wiring
// --------------------------------------------------------------------------- //
/** Stage 9's rule, typed: the last column is the target; the number and category columns before it feed the
 * Input (text cannot; a point in time can, wired by hand). */
export function defaultMapping(t: DataTable | null): ColumnMapping {
  if (!t || t.columns.length < 2) return { inputs: [], target: null };
  return {
    inputs: t.columns
      .slice(0, -1)
      .filter((c) => c.type === 'number' || c.type === 'category')
      .map((c) => ({ column: c.name })),
    target: t.columns[t.columns.length - 1].name,
  };
}

const colIndex = (t: DataTable, name: string | null) => (name === null ? -1 : t.columns.findIndex((c) => c.name === name));

/** What the network learns: classes for a target of categories, a number to predict for a number column
 * (unless the wiring says otherwise); null without a target. */
export function targetTask(t: DataTable | null, m: ColumnMapping | null): Task | null {
  if (!t || !m || m.target === null) return null;
  if (m.task && m.task !== 'auto') return m.task;
  const j = colIndex(t, m.target);
  if (j < 0) return null;
  return t.columns[j].type === 'number' ? 'regression' : 'classification';
}

// --------------------------------------------------------------------------- //
// Classes and categories, in the backend's order
// --------------------------------------------------------------------------- //
function orderKey(text: string): [number, number, string] {
  const x = text && text.trim() === text ? parseNumber(text) : null;
  return x !== null ? [0, x, ''] : [1, 0, text];
}

function byKey(a: string, b: string): number {
  const ka = orderKey(a);
  const kb = orderKey(b);
  if (ka[0] !== kb[0]) return ka[0] - kb[0];
  if (ka[1] !== kb[1]) return ka[1] - kb[1];
  return ka[2] < kb[2] ? -1 : ka[2] > kb[2] ? 1 : 0;
}

/** A column's different values as text, in order: numbers first (smallest first), then words. */
export function orderedValues(values: readonly TableCell[]): string[] {
  return [...new Set(values.filter((v) => !isMissing(v)).map(cellText))].sort(byKey);
}

/** The classes of a target: whole numbers from 0 are the classes as they are (Stage 9: 0, 1, 2…), any other
 * values are named, numbered in order (setosa → 0, versicolor → 1 …). */
export function classNames(values: readonly TableCell[]): string[] {
  const present = values.filter((v) => !isMissing(v));
  const nums = present.filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
  if (present.length && nums.length === present.length && nums.every((v) => Number.isInteger(v) && v >= 0)) {
    return Array.from({ length: Math.max(...nums) + 1 }, (_, i) => String(i));
  }
  return orderedValues(present);
}

// --------------------------------------------------------------------------- //
// What the network sees
// --------------------------------------------------------------------------- //
const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

/** A cell as a number for its column (null: empty, or not fitting): a time as days. */
function asNumber(v: TableCell, type: string): number | null {
  if (type === 'time') {
    const ms = timeValue(v);
    return ms === null ? null : ms / DAY_MS;
  }
  return isNum(v) ? v : null;
}

function present(v: TableCell, type: string): boolean {
  if (isMissing(v)) return false;
  return type === 'category' || asNumber(v, type) !== null;
}

export interface WiringSummary {
  task: Task | null;
  /** the network's input features by name: a one-hot category gives one per value (`city=B`) */
  features: string[];
  /** the classes (classification), in the order of their numbers */
  classes: string[] | null;
  /** the table rows that train: a target, and a value in every "drop" column */
  rows: number[];
  /** the rows left out */
  dropped: number;
}

/** What your table gives the network, as wired — the backend's rules (its classes come from the same rows). */
export function wiringSummary(t: DataTable, m: ColumnMapping): WiringSummary {
  const task = targetTask(t, m);
  const features: string[] = [];
  for (const mc of m.inputs) {
    const j = colIndex(t, mc.column);
    if (j < 0) continue;
    const c = t.columns[j];
    if (c.type === 'category' && mc.encode !== 'label') {
      for (const v of orderedValues(t.rows.map((r) => r[j]))) features.push(`${c.name}=${v}`);
    } else features.push(c.name);
  }
  const tj = colIndex(t, m.target);
  const drops = m.inputs.filter((mc) => mc.fill === 'drop').map((mc) => colIndex(t, mc.column)).filter((j) => j >= 0);
  const rows: number[] = [];
  if (tj >= 0) {
    t.rows.forEach((r, i) => {
      const y = r[tj] ?? null;
      const ok = !isMissing(y) && (task !== 'regression' || isNum(y));
      if (ok && drops.every((j) => present(r[j] ?? null, t.columns[j].type))) rows.push(i);
    });
  }
  const classes = task === 'classification' && tj >= 0 ? classNames(rows.map((i) => t.rows[i][tj] ?? null)) : null;
  return { task, features, classes, rows, dropped: t.rows.length - rows.length };
}

// --------------------------------------------------------------------------- //
// The checks
// --------------------------------------------------------------------------- //
export type IssueLevel = 'error' | 'warning' | 'hint';
export type IssueCode =
  | 'no_target'
  | 'no_inputs'
  | 'unknown_column'
  | 'target_input'
  | 'not_numeric'
  | 'missing'
  | 'log_negative'
  | 'width'
  | 'classes'
  | 'one_output'
  | 'constant'
  | 'duplicate_input'
  | 'identical'
  | 'leak'
  | 'future'
  | 'scales'
  | 'imbalance'
  | 'few_per_class'
  | 'rows_left_out';

export type FixId =
  | 'target_last'
  | 'wire_all'
  | 'remove'
  | 'keep_one'
  | 'fill_mean'
  | 'fill_mode'
  | 'drop_rows'
  | 'log_off'
  | 'scale_all'
  | 'set_input'
  | 'set_outputs';

/** A fix: a change to the wiring (applied by `applyFix`), or to the graph (`node`'s `param` set to `value`). */
export interface WiringFix {
  id: FixId;
  column?: string;
  node?: string;
  param?: string;
  value?: unknown;
}

export interface WiringIssue {
  code: IssueCode;
  level: IssueLevel;
  column?: string;
  /** the other column (identical columns), or the class named (imbalance, few rows) */
  other?: string;
  /** how many: empty cells, rows, a class's rows, features, the lag in rows */
  count?: number;
  /** a second number: the Input's width, the largest class's rows, the network's outputs, a correlation */
  value?: number;
  fixes: WiringFix[];
}

/** What the editor knows of the network: its Input (and width) and the layer that gives its outputs. */
export interface NetInfo {
  inputId: string | null;
  inputWidth: number | null;
  outputWidth: number | null;
  outputLayer: { node: string; param: string } | null;
}

function pearson(xs: readonly number[], ys: readonly number[]): number | null {
  const n = Math.min(xs.length, ys.length);
  if (n < 3) return null;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mx += xs[i];
    my += ys[i];
  }
  mx /= n;
  my /= n;
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  for (let i = 0; i < n; i++) {
    const a = xs[i] - mx;
    const b = ys[i] - my;
    sxy += a * b;
    sxx += a * a;
    syy += b * b;
  }
  return sxx > 0 && syy > 0 ? sxy / Math.sqrt(sxx * syy) : null;
}

/** The pairs of numbers (input, target) of the rows given, both present. */
function pairs(t: DataTable, rows: readonly number[], j: number, tj: number): [number[], number[]] {
  const xs: number[] = [];
  const ys: number[] = [];
  for (const i of rows) {
    const x = asNumber(t.rows[i][j] ?? null, t.columns[j].type);
    const y = asNumber(t.rows[i][tj] ?? null, 'number');
    if (x !== null && y !== null) {
      xs.push(x);
      ys.push(y);
    }
  }
  return [xs, ys];
}

/** A number column's typical size: the root mean square of its values. */
function rms(xs: readonly number[]): number {
  return xs.length ? Math.sqrt(xs.reduce((a, b) => a + b * b, 0) / xs.length) : 0;
}

/** Each wired column once, as first wired. */
function uniqueInputs(m: ColumnMapping): MappedColumn[] {
  const seen = new Set<string>();
  return m.inputs.filter((x) => !seen.has(x.column) && seen.add(x.column));
}

const RANK: Record<IssueLevel, number> = { error: 0, warning: 1, hint: 2 };

/** Every problem of a wiring, errors first: what training would refuse, what would train but not as meant,
 * and what is worth knowing — with the fixes that help. `net` (the network's Input and outputs) adds the
 * checks against the graph: the Input's width, the classes, one output for a number. */
export function checkWiring(t: DataTable, m: ColumnMapping, net: NetInfo | null = null): WiringIssue[] {
  const out: WiringIssue[] = [];
  const add = (issue: WiringIssue) => out.push(issue);
  const last = t.columns.length ? t.columns[t.columns.length - 1].name : null;
  const tj = colIndex(t, m.target);
  if (m.target === null) add({ code: 'no_target', level: 'error', fixes: last && t.columns.length > 1 ? [{ id: 'target_last' }] : [] });
  else if (tj < 0) add({ code: 'unknown_column', level: 'error', column: m.target, fixes: last ? [{ id: 'target_last' }] : [] });
  const wireable = t.columns.some((c, j) => j !== tj && (c.type === 'number' || c.type === 'category'));
  if (!m.inputs.length) add({ code: 'no_inputs', level: 'error', fixes: wireable ? [{ id: 'wire_all' }] : [] });

  const sum = wiringSummary(t, m);
  const task = sum.task;
  const seen = new Map<string, number>();
  for (const mc of m.inputs) seen.set(mc.column, (seen.get(mc.column) ?? 0) + 1);
  const done = new Set<string>();
  for (const mc of m.inputs) {
    if (done.has(mc.column)) continue;
    done.add(mc.column);
    const j = colIndex(t, mc.column);
    if (j < 0) {
      add({ code: 'unknown_column', level: 'error', column: mc.column, fixes: [{ id: 'remove', column: mc.column }] });
      continue;
    }
    const c = t.columns[j];
    if (mc.column === m.target) {
      add({ code: 'target_input', level: 'error', column: mc.column, fixes: [{ id: 'remove', column: mc.column }] });
      continue;
    }
    if (c.type === 'text' || c.type === 'image') {
      add({ code: 'not_numeric', level: 'error', column: mc.column, fixes: [{ id: 'remove', column: mc.column }] });
      continue;
    }
    if ((seen.get(mc.column) ?? 0) > 1) add({ code: 'duplicate_input', level: 'warning', column: mc.column, fixes: [{ id: 'keep_one', column: mc.column }] });
    const mine = m.inputs.filter((x) => x.column === mc.column);
    const empty = sum.rows.filter((i) => !present(t.rows[i][j] ?? null, c.type)).length;
    if (empty && mine.some((x) => (x.fill ?? 'none') === 'none')) {
      const fill: WiringFix = c.type === 'category' ? { id: 'fill_mode', column: mc.column } : { id: 'fill_mean', column: mc.column };
      add({ code: 'missing', level: 'error', column: mc.column, count: empty, fixes: [fill, { id: 'drop_rows', column: mc.column }] });
    }
    if (c.type === 'number' && mine.some((x) => x.log)) {
      if (sum.rows.some((i) => isNum(t.rows[i][j]) && (t.rows[i][j] as number) < 0)) {
        add({ code: 'log_negative', level: 'error', column: mc.column, fixes: [{ id: 'log_off', column: mc.column }] });
      }
    }
    const distinct = new Set(sum.rows.map((i) => t.rows[i][j]).filter((v) => !isMissing(v)).map(cellText)).size;
    if (sum.rows.length > 1 && distinct <= 1) add({ code: 'constant', level: 'warning', column: mc.column, fixes: [{ id: 'remove', column: mc.column }] });
  }

  // the network: its Input's width, its outputs
  if (net && m.inputs.length && tj >= 0) {
    const width = sum.features.length;
    if (net.inputWidth !== null && width && width !== net.inputWidth) {
      add({ code: 'width', level: 'error', count: width, value: net.inputWidth,
        fixes: net.inputId ? [{ id: 'set_input', node: net.inputId, param: 'shape', value: [width] }] : [] });
    }
    const layer = net.outputLayer;
    if (task === 'classification' && sum.classes && net.outputWidth !== null && sum.classes.length > net.outputWidth) {
      add({ code: 'classes', level: 'error', count: sum.classes.length, value: net.outputWidth,
        fixes: layer ? [{ id: 'set_outputs', node: layer.node, param: layer.param, value: sum.classes.length }] : [] });
    }
    if (task === 'regression' && net.outputWidth !== null && net.outputWidth !== 1) {
      add({ code: 'one_output', level: 'error', value: net.outputWidth,
        fixes: layer ? [{ id: 'set_outputs', node: layer.node, param: layer.param, value: 1 }] : [] });
    }
  }

  // columns that repeat one another
  const usable = [...new Set(m.inputs.map((x) => x.column))].filter((name) => {
    const j = colIndex(t, name);
    return j >= 0 && name !== m.target && t.columns[j].type !== 'text' && t.columns[j].type !== 'image';
  });
  for (let a = 0; a < usable.length; a++) {
    for (let b = a + 1; b < usable.length; b++) {
      const ja = colIndex(t, usable[a]);
      const jb = colIndex(t, usable[b]);
      if (t.rows.length > 1 && t.rows.every((r) => cellText(r[ja] ?? null) === cellText(r[jb] ?? null))) {
        add({ code: 'identical', level: 'warning', column: usable[b], other: usable[a], fixes: [{ id: 'remove', column: usable[b] }] });
      }
    }
  }

  // the target given away: an input too much like it, or one that peeks at a later row's target
  if (tj >= 0 && sum.rows.length >= 10) {
    const leaks = new Set<string>();
    for (const name of usable) {
      const j = colIndex(t, name);
      if (task === 'regression') {
        const [xs, ys] = pairs(t, sum.rows, j, tj);
        const r = pearson(xs, ys);
        if (r !== null && Math.abs(r) >= LEAK_R) {
          leaks.add(name);
          add({ code: 'leak', level: 'warning', column: name, value: r, fixes: [{ id: 'remove', column: name }] });
        }
      } else if (task === 'classification' && sum.classes) {
        const cls = new Map<string, string>();
        let exact = true;
        for (const i of sum.rows) {
          const v = t.rows[i][j] ?? null;
          if (isMissing(v)) continue;
          const key = cellText(v);
          const y = cellText(t.rows[i][tj] ?? null);
          if (cls.has(key) && cls.get(key) !== y) {
            exact = false;
            break;
          }
          cls.set(key, y);
        }
        if (exact && cls.size >= 2 && cls.size <= 2 * sum.classes.length) {
          leaks.add(name);
          add({ code: 'leak', level: 'warning', column: name, fixes: [{ id: 'remove', column: name }] });
        }
      }
    }
    const when = t.columns.findIndex((c) => c.type === 'time');
    if (when >= 0 && task === 'regression') {
      const order = [...sum.rows]
        .filter((i) => timeValue(t.rows[i][when] ?? null) !== null)
        .sort((a, b) => (timeValue(t.rows[a][when])! - timeValue(t.rows[b][when])!) || a - b);
      for (const name of usable) {
        const j = colIndex(t, name);
        if (leaks.has(name) || j === when) continue;
        const xs = order.map((i) => asNumber(t.rows[i][j] ?? null, t.columns[j].type));
        const ys = order.map((i) => asNumber(t.rows[i][tj] ?? null, 'number'));
        const now = pearsonAt(xs, ys, 0);
        for (let lag = 1; lag <= 3; lag++) {
          const r = pearsonAt(xs, ys, lag);
          if (r !== null && Math.abs(r) >= LEAK_R && Math.abs(r) > Math.abs(now ?? 0) + 0.01) {
            add({ code: 'future', level: 'warning', column: name, count: lag, value: r, fixes: [{ id: 'remove', column: name }] });
            break;
          }
        }
      }
    }
  }

  // features of very different sizes, with nothing to bring them together. A number's size is its root mean
  // square — years around 2000 are large however little they vary; a scaled number is about 1, and so are
  // one-hot flags (0 or 1)
  const sizes: number[] = [];
  let raw = false; // a number fed as it is: what scaling would change
  for (const x of uniqueInputs(m)) {
    const j = colIndex(t, x.column);
    if (j < 0 || x.column === m.target) continue;
    const type = t.columns[j].type;
    if (type === 'category') {
      if (x.encode !== 'label') sizes.push(1);
      continue;
    }
    if (type !== 'number' && type !== 'time') continue;
    if ((x.scale ?? 'none') !== 'none') {
      sizes.push(1);
      continue;
    }
    raw = true;
    const xs = sum.rows.map((i) => asNumber(t.rows[i][j] ?? null, type)).filter((v): v is number => v !== null);
    sizes.push(rms(x.log ? xs.filter((v) => v >= 0).map(Math.log1p) : xs));
  }
  const big = sizes.filter((s) => s > 0);
  if (raw && big.length >= 2 && Math.max(...big) / Math.min(...big) >= SCALE_GAP) {
    add({ code: 'scales', level: 'warning', value: Math.max(...big) / Math.min(...big), fixes: [{ id: 'scale_all' }] });
  }

  // the classes: imbalanced, or too few rows for every part to get one
  if (task === 'classification' && tj >= 0 && sum.classes) {
    const counts = new Map<string, number>();
    for (const i of sum.rows) {
      const k = cellText(t.rows[i][tj] ?? null);
      counts.set(k, (counts.get(k) ?? 0) + 1);
    }
    const sorted = [...counts.entries()].sort((a, b) => a[1] - b[1] || byKey(a[0], b[0]));
    if (sorted.length >= 2) {
      const [small, n] = sorted[0];
      const [big, top] = sorted[sorted.length - 1];
      if (top >= IMBALANCE * n) add({ code: 'imbalance', level: 'warning', column: small, other: big, count: n, value: top, fixes: [] });
    }
    for (const [k, n] of sorted) {
      if (n < FEW_PER_CLASS) add({ code: 'few_per_class', level: 'hint', column: k, count: n, fixes: [] });
    }
  }
  // rows that do not train: no target, or an empty cell in a column whose rows are dropped
  if (tj >= 0 && sum.dropped) add({ code: 'rows_left_out', level: 'hint', count: sum.dropped, fixes: [] });
  return out.map((x, i) => ({ x, i })).sort((a, b) => RANK[a.x.level] - RANK[b.x.level] || a.i - b.i).map((p) => p.x);
}

/** The correlation of x at a row with y `lag` rows later (both present). */
function pearsonAt(xs: readonly (number | null)[], ys: readonly (number | null)[], lag: number): number | null {
  const a: number[] = [];
  const b: number[] = [];
  for (let i = 0; i + lag < xs.length; i++) {
    const x = xs[i];
    const y = ys[i + lag];
    if (x !== null && y !== null) {
      a.push(x);
      b.push(y);
    }
  }
  return pearson(a, b);
}

/** Whether training can go: no errors among the issues. */
export function wiringOk(issues: readonly WiringIssue[]): boolean {
  return !issues.some((i) => i.level === 'error');
}

// --------------------------------------------------------------------------- //
// Fixes and edits of the wiring — each returns a new wiring
// --------------------------------------------------------------------------- //
/** Apply a fix of the wiring itself (a graph fix — `set_input`, `set_outputs` — leaves it as it is). */
export function applyFix(t: DataTable, m: ColumnMapping, fix: WiringFix): ColumnMapping {
  const on = (f: (x: MappedColumn) => MappedColumn) => ({ ...m, inputs: m.inputs.map((x) => (x.column === fix.column ? f(x) : x)) });
  switch (fix.id) {
    case 'target_last': {
      const last = t.columns[t.columns.length - 1]?.name ?? null;
      return { ...m, target: last, inputs: m.inputs.filter((x) => x.column !== last) };
    }
    case 'wire_all':
      return { ...m, inputs: defaultInputs(t, m.target) };
    case 'remove':
      return { ...m, inputs: m.inputs.filter((x) => x.column !== fix.column) };
    case 'keep_one': {
      let kept = false;
      return {
        ...m,
        inputs: m.inputs.filter((x) => {
          if (x.column !== fix.column) return true;
          if (kept) return false;
          kept = true;
          return true;
        }),
      };
    }
    case 'fill_mean':
      return on((x) => ({ ...x, fill: 'mean' }));
    case 'fill_mode':
      return on((x) => ({ ...x, fill: 'mode' }));
    case 'drop_rows':
      return on((x) => ({ ...x, fill: 'drop' }));
    case 'log_off':
      return on((x) => ({ ...x, log: false }));
    case 'scale_all':
      return {
        ...m,
        inputs: m.inputs.map((x) => {
          const j = colIndex(t, x.column);
          const numeric = j >= 0 && (t.columns[j].type === 'number' || t.columns[j].type === 'time');
          return numeric && (x.scale ?? 'none') === 'none' ? { ...x, scale: 'zscore' } : x;
        }),
      };
    default:
      return m;
  }
}

function defaultInputs(t: DataTable, target: string | null): MappedColumn[] {
  return t.columns.filter((c) => c.name !== target && (c.type === 'number' || c.type === 'category')).map((c) => ({ column: c.name }));
}

/** A column wired to the Input (at `at`, else at the end): taken off the target if it was it. */
export function wireInput(m: ColumnMapping, column: string, at = m.inputs.length): ColumnMapping {
  const inputs = m.inputs.filter((x) => x.column !== column);
  const old = m.inputs.find((x) => x.column === column);
  inputs.splice(Math.max(0, Math.min(at, inputs.length)), 0, old ?? { column });
  return { ...m, inputs, target: m.target === column ? null : m.target };
}

/** A column made the target: taken off the inputs. */
export function wireTarget(m: ColumnMapping, column: string): ColumnMapping {
  return { ...m, target: column, inputs: m.inputs.filter((x) => x.column !== column) };
}

/** A column left out: off the inputs, and not the target any more. */
export function unwire(m: ColumnMapping, column: string): ColumnMapping {
  return { ...m, inputs: m.inputs.filter((x) => x.column !== column), target: m.target === column ? null : m.target };
}

/** How one wired column becomes numbers, changed. */
export function setColumnWiring(m: ColumnMapping, column: string, patch: Partial<MappedColumn>): ColumnMapping {
  return { ...m, inputs: m.inputs.map((x) => (x.column === column ? { ...x, ...patch, column } : x)) };
}

/** Whether a table still has every column a wiring names (its inputs and its target). */
export function wiringFits(t: DataTable, m: ColumnMapping): boolean {
  const names = new Set(t.columns.map((c) => c.name));
  return m.inputs.every((x) => names.has(x.column)) && (m.target === null || names.has(m.target));
}

/** A column renamed in the table: the wiring follows it. */
export function renameInWiring(m: ColumnMapping, from: string, to: string): ColumnMapping {
  return {
    ...m,
    inputs: m.inputs.map((x) => (x.column === from ? { ...x, column: to } : x)),
    target: m.target === from ? to : m.target,
  };
}

// ------------------------------------------------------------------ the network the table feeds
/** Layers that keep their input's shape: the outputs are set by the Linear before them (diagnostics.py's _PASS_THROUGH). */
export const PASS_THROUGH: ReadonlySet<string> = new Set([
  'ReLU', 'LeakyReLU', 'GELU', 'SiLU', 'Sigmoid', 'Tanh', 'Softmax', 'Dropout', 'LayerNorm', 'RMSNorm', 'BatchNorm1d',
]);

/** What the checks need from the network: its one Input (its width: the shape's size), how many numbers its
 * Output gives (from the worked-out shapes) and the layer that sets them — walking back from the Output
 * through shape-keeping layers to a Linear or an LM head, as the backend's fixes do. */
export function netInfoOf(
  nodes: readonly { id: string; type: string; params: Record<string, unknown> }[],
  edges: readonly { source: string; target: string }[],
  shapes: ReadonlyMap<string, readonly number[] | null>,
): NetInfo | null {
  const inputs = nodes.filter((n) => n.type === 'Input');
  const outputs = nodes.filter((n) => n.type === 'Output');
  if (inputs.length !== 1 || outputs.length !== 1) return null;
  const inp = inputs[0];
  const shape = inp.params['shape'];
  const dims = Array.isArray(shape) && shape.length && shape.every((d) => typeof d === 'number' && Number.isInteger(d) && d > 0)
    ? (shape as number[]) : null;
  const out = outputs[0];
  const sh = shapes.get(out.id);
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const seen = new Set<string>();
  let layer: NetInfo['outputLayer'] = null;
  for (let cur: string | null = out.id; cur && !seen.has(cur); ) {
    seen.add(cur);
    const n = byId.get(cur);
    if (!n) break;
    if (n.type === 'Linear' || n.type === 'LMHead') {
      layer = { node: n.id, param: n.type === 'Linear' ? 'out_features' : 'vocab' };
      break;
    }
    const ins = edges.filter((e) => e.target === cur);
    if (ins.length !== 1 || (n.type !== 'Output' && !PASS_THROUGH.has(n.type))) break;
    cur = ins[0].source;
  }
  return {
    inputId: inp.id,
    inputWidth: dims ? dims.reduce((a, b) => a * b, 1) : null,
    outputWidth: sh && sh.length ? sh[sh.length - 1] : null,
    outputLayer: layer,
  };
}

// ------------------------------------------------------------------ the checks in words
/** A check in the page's words (`show` writes a class's value, `int` a whole number). */
export function wiringIssueText(
  W: Dict['wiring'],
  i: WiringIssue,
  show: (v: string) => string = (v) => v,
  int: (n: number) => string = (n) => String(n),
): string {
  const T = W.issue;
  const col = i.column ?? '';
  switch (i.code) {
    case 'no_target':
      return T.no_target();
    case 'no_inputs':
      return T.no_inputs();
    case 'unknown_column':
      return T.unknown_column(col);
    case 'target_input':
      return T.target_input(col);
    case 'not_numeric':
      return T.not_numeric(col);
    case 'missing':
      return T.missing(col, i.count ?? 0);
    case 'log_negative':
      return T.log_negative(col);
    case 'width':
      return T.width(i.count ?? 0, i.value ?? 0);
    case 'classes':
      return T.classes(i.count ?? 0, i.value ?? 0);
    case 'one_output':
      return T.one_output(i.value ?? 0);
    case 'constant':
      return T.constant(col);
    case 'duplicate_input':
      return T.duplicate_input(col);
    case 'identical':
      return T.identical(col, i.other ?? '');
    case 'leak':
      return T.leak(col);
    case 'future':
      return T.future(col, i.count ?? 1);
    case 'scales':
      return T.scales(Math.round(i.value ?? 0), int(Math.round(i.value ?? 0)));
    case 'imbalance':
      return T.imbalance(show(col), i.count ?? 0, show(i.other ?? ''), i.value ?? 0);
    case 'few_per_class':
      return T.few_per_class(show(col), i.count ?? 0);
    default:
      return T.rows_left_out(i.count ?? 0);
  }
}

/** A fix's button in the page's words (`last`: the table's last column, which "make it the target" names). */
export function wiringFixText(W: Dict['wiring'], f: WiringFix, last: string): string {
  const T = W.fix;
  switch (f.id) {
    case 'target_last':
      return T.target_last(last);
    case 'wire_all':
      return T.wire_all;
    case 'remove':
      return T.remove(f.column ?? '');
    case 'keep_one':
      return T.keep_one;
    case 'fill_mean':
      return T.fill_mean;
    case 'fill_mode':
      return T.fill_mode;
    case 'drop_rows':
      return T.drop_rows;
    case 'log_off':
      return T.log_off;
    case 'scale_all':
      return T.scale_all;
    case 'set_input':
      return T.set_input(((f.value as number[]) ?? [0])[0]);
    default:
      return T.set_outputs(Number(f.value ?? 0));
  }
}
