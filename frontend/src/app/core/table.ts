/**
 * Stage 27 — datasets as tables.
 *
 * Your data is a table the editor reads (CSV, TSV or JSON), edits, describes and saves with the
 * project: typed columns (number, category, text, time; pictures come with the built-in
 * datasets) and rows of cells. The built-in datasets come from the backend in the same shape,
 * a page at a time (POST /data/table). A column's statistics follow the backend's rules
 * exactly: both sides are tested on the same cases (table-cases.json, written by the backend).
 *
 * Framework-free on purpose: unit-tested without Angular (table.spec.ts). Every edit returns a
 * new table and leaves the one it was given as it was (undo keeps them).
 */
import type {
  CategoryCount,
  ColumnStats,
  ColumnType,
  DataTable,
  Hist,
  TableCell,
  TableColumn,
} from './graph.models';

export type { ColumnType, DataTable, TableCell, TableColumn };
type Cell = TableCell;

/** the types your own columns can have (pictures come only with the built-in datasets) */
export const EDIT_TYPES: readonly ColumnType[] = ['number', 'category', 'text', 'time'];
export const MAX_ROWS = 10_000;
export const MAX_COLUMNS = 1_000;
export const MAX_CELLS = 1_000_000;
export const HIST_BINS = 20;
/** a category's values listed (the class balance): the most frequent ones */
export const TOP_MAX = 50;
/** a column of words with at most this many different values reads as a category */
export const CATEGORY_MAX = 50;
/** the share of a column's values that must be numbers (or dates) for it to read as such */
const MOSTLY = 0.9;

// --------------------------------------------------------------------------- //
// Cells
// --------------------------------------------------------------------------- //
const ISO =
  /^(\d{4})-(\d{1,2})-(\d{1,2})(?:[T ](\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d{1,9}))?)?)?\s*(Z|[+-]\d{2}(?::?\d{2})?)?$/i;
const DMY = /^(\d{1,2})\.(\d{1,2})\.(\d{4})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?$/;
const DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];

const leap = (y: number) => y % 4 === 0 && (y % 100 !== 0 || y % 400 === 0);

function daysFromCivil(y: number, m: number, d: number): number {
  y -= m <= 2 ? 1 : 0;
  const era = Math.floor((y >= 0 ? y : y - 399) / 400);
  const yoe = y - era * 400;
  const doy = Math.floor((153 * (m + (m > 2 ? -3 : 9)) + 2) / 5) + d - 1;
  const doe = yoe * 365 + Math.floor(yoe / 4) - Math.floor(yoe / 100) + doy;
  return era * 146097 + doe - 719468;
}

/** A point in time written as text — `2024-03-01`, `2024-03-01 14:30`, `2024-03-01T14:30:05.250Z`,
 * `2024-03-01T14:30+03:00` or `01.03.2024 14:30` — as milliseconds since 1970 (UTC; without a
 * time zone, the time as written). Null for anything else, an impossible date included. */
export function timeValue(v: unknown): number | null {
  if (typeof v !== 'string') return null;
  const s = v.trim();
  let m = ISO.exec(s);
  let y: string, mo: string, d: string, h: string | undefined, mi: string | undefined, sec: string | undefined;
  let frac: string | undefined, zone: string | undefined;
  if (m) {
    [, y, mo, d, h, mi, sec, frac, zone] = m;
  } else {
    m = DMY.exec(s);
    if (!m) return null;
    [, d, mo, y, h, mi, sec] = m;
  }
  const Y = +y, M = +mo, D = +d, H = +(h ?? 0), Mi = +(mi ?? 0), S = +(sec ?? 0);
  if (Y < 1000 || M < 1 || M > 12) return null;
  if (D < 1 || D > (M === 2 && leap(Y) ? 29 : DAYS[M - 1]) || H > 23 || Mi > 59 || S > 59) return null;
  const ms = Number((frac ?? '').slice(0, 3).padEnd(3, '0'));
  let off = 0;
  if (zone && zone.toUpperCase() !== 'Z') {
    const digits = zone.slice(1).replace(':', '');
    const oh = Number(digits.slice(0, 2));
    const om = Number(digits.slice(2, 4) || 0);
    if (oh > 23 || om > 59) return null;
    off = (zone[0] === '-' ? -1 : 1) * (oh * 60 + om);
  }
  return ((daysFromCivil(Y, M, D) * 24 + H) * 60 + Mi - off) * 60_000 + S * 1000 + ms;
}

const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

/** An empty cell: nothing, an empty text, or a number that is not one (NaN). */
export function isMissing(v: unknown): boolean {
  if (v === null || v === undefined) return true;
  if (typeof v === 'string') return !v.trim();
  return typeof v === 'number' && Number.isNaN(v);
}

/** Whether a value (not a missing one) fits a column of this type. */
export function fits(type: ColumnType, v: unknown): boolean {
  switch (type) {
    case 'number':
      return isNum(v);
    case 'category':
      return isNum(v) || typeof v === 'string';
    case 'text':
      return typeof v === 'string';
    case 'time':
      return timeValue(v) !== null;
    default:
      return true;
  }
}

const NUMBER = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;
const COMMA_NUMBER = /^[+-]?\d*,\d+$/;
const MISSING_WORDS = new Set(['', 'na', 'n/a', 'nan', 'null', 'none', '?']);

/** A number written as text (`3.14`, `-2e5`; with `decimalComma` also `3,14`), else null. */
export function parseNumber(s: string, decimalComma = false): number | null {
  const t = s.trim();
  let n: number | null = null;
  if (NUMBER.test(t)) n = Number(t);
  else if (decimalComma && COMMA_NUMBER.test(t)) n = Number(t.replace(',', '.'));
  return n !== null && Number.isFinite(n) ? n : null;
}

/** A cell as text (what a search looks in, what an export writes). */
export function cellText(v: unknown): string {
  if (v === null || v === undefined) return '';
  return typeof v === 'number' ? String(v) : String(v);
}

/** The count of characters (code points, as the backend counts them). */
function codePoints(s: string): number {
  let n = 0;
  for (const _ of s) n++;
  return n;
}

// --------------------------------------------------------------------------- //
// Column statistics — the backend counts the built-in datasets the same way
// --------------------------------------------------------------------------- //
export function emptyStats(): ColumnStats {
  return {
    count: 0, missing: 0, invalid: 0, unique: 0, min: null, max: null, mean: null, std: null,
    hist: null, top: [], others: 0, shape: null,
  };
}

function hist(xs: readonly number[], lo: number, hi: number): Hist {
  if (hi === lo) return { lo, hi, counts: [xs.length], zeros: 0 };
  const counts = new Array<number>(HIST_BINS).fill(0);
  const w = hi - lo;
  for (const x of xs) counts[Math.min(HIST_BINS - 1, Math.max(0, Math.floor(((x - lo) / w) * HIST_BINS)))]++;
  return { lo, hi, counts, zeros: 0 };
}

/** Minimum, maximum, mean, standard deviation (divided by n) and a histogram of 20 equal bins.
 * The sums run in row order, as the backend's do: both get the very same numbers. */
function describe(st: ColumnStats, xs: readonly number[]): void {
  if (!xs.length) return;
  let lo = Infinity;
  let hi = -Infinity;
  let s = 0;
  for (const x of xs) {
    if (x < lo) lo = x;
    if (x > hi) hi = x;
    s += x;
  }
  const mean = s / xs.length;
  let d = 0;
  for (const x of xs) {
    const e = x - mean;
    d += e * e;
  }
  const std = Math.sqrt(d / xs.length);
  if (![lo, hi, mean, std].every(Number.isFinite)) return;
  Object.assign(st, { min: lo, max: hi, mean, std, hist: hist(xs, lo, hi) });
}

/** The most frequent first; on a tie numbers (smallest first) before words (in order). */
function byCount(a: [number | string, number], b: [number | string, number]): number {
  const wa = typeof a[0] === 'string' ? 1 : 0;
  const wb = typeof b[0] === 'string' ? 1 : 0;
  if (b[1] !== a[1]) return b[1] - a[1];
  if (wa !== wb) return wa - wb;
  if (!wa) return (a[0] as number) - (b[0] as number);
  return a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0;
}

/** What a column of this type holds (see ColumnStats). */
export function columnStats(type: ColumnType, values: readonly unknown[]): ColumnStats {
  const st = emptyStats();
  const good: unknown[] = [];
  for (const v of values) {
    if (isMissing(v)) st.missing++;
    else if (fits(type, v)) good.push(v);
    else st.invalid++;
  }
  st.count = good.length;
  if (type === 'number') {
    const xs = good as number[];
    st.unique = new Set(xs).size;
    describe(st, xs);
  } else if (type === 'category') {
    const tally = new Map<number | string, number>();
    for (const v of good as (number | string)[]) tally.set(v, (tally.get(v) ?? 0) + 1);
    const order = [...tally.entries()].sort(byCount);
    st.unique = order.length;
    st.top = order.slice(0, TOP_MAX).map(([value, count]): CategoryCount => ({ value, count }));
    st.others = Math.max(0, order.length - TOP_MAX);
  } else if (type === 'text') {
    st.unique = new Set(good as string[]).size;
    describe(st, (good as string[]).map(codePoints));
  } else if (type === 'time') {
    const ms = (good as string[]).map((v) => timeValue(v) as number);
    st.unique = new Set(ms).size;
    describe(st, ms);
  }
  return st;
}

/** A column's cells. */
export function columnValues(t: DataTable, col: number): Cell[] {
  return t.rows.map((r) => r[col] ?? null);
}

// --------------------------------------------------------------------------- //
// Reading a table: CSV, TSV, JSON (and Stage 9's rows of numbers)
// --------------------------------------------------------------------------- //
export type TableFormat = 'csv' | 'tsv' | 'json' | 'rows';

export interface ParsedTable {
  table: DataTable;
  format: TableFormat;
  /** the first line was the columns' names */
  header: boolean;
  /** rows left out: more than a table holds */
  dropped: number;
  /** rows with fewer or more cells than the others (padded with empty cells) */
  ragged: number;
}

export type ParseProblem =
  | { error: 'empty' }
  | { error: 'json'; detail: string }
  | { error: 'columns'; n: number };

const DELIMITERS = ['\t', ';', ',', '|'];

/** The fields of one line, as written: separated by `sep` outside quotes. */
function countOutside(line: string, sep: string): number {
  let n = 0;
  let quoted = false;
  for (const ch of line) {
    if (ch === '"') quoted = !quoted;
    else if (ch === sep && !quoted) n++;
  }
  return n;
}

/** Which character separates the fields: the one that splits every line into the same number
 * of fields (the most fields wins; tab, then semicolon, comma, bar). Null: spaces do. */
function detectDelimiter(lines: string[]): string | null {
  let best: string | null = null;
  let bestCount = 0;
  for (const d of DELIMITERS) {
    const counts = lines.map((l) => countOutside(l, d));
    if (counts[0] > 0 && counts.every((c) => c === counts[0]) && counts[0] > bestCount) {
      best = d;
      bestCount = counts[0];
    }
  }
  if (best) return best;
  // no separator splits every line alike: the one most lines use, if any does at all
  let most = 0;
  for (const d of DELIMITERS) {
    const used = lines.filter((l) => countOutside(l, d) > 0).length;
    if (used > most) {
      most = used;
      best = d;
    }
  }
  return most > lines.length / 2 ? best : null;
}

/** Split delimited text into rows of fields (quotes as RFC 4180 writes them: a field in "…" may
 * hold the separator, line breaks and "" for a quote). Lines starting with # are comments. */
function splitDelimited(text: string, sep: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = '';
  let quoted = false;
  let atStart = true; // at the start of a field (a quote there opens a quoted field)
  let lineStart = true;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i++;
        } else quoted = false;
      } else field += ch;
      continue;
    }
    if (lineStart && ch === '#') {
      while (i < text.length && text[i] !== '\n') i++; // a comment line
      continue;
    }
    lineStart = false;
    if (ch === '"' && atStart) {
      quoted = true;
      field = ''; // spaces before the quote are not part of the field
      atStart = false;
    } else if (ch === sep) {
      row.push(field);
      field = '';
      atStart = true;
    } else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i++;
      row.push(field);
      if (row.length > 1 || row[0].trim()) rows.push(row);
      row = [];
      field = '';
      atStart = true;
      lineStart = true;
    } else {
      field += ch;
      if (ch !== ' ' && ch !== '\t') atStart = false;
    }
  }
  row.push(field);
  if (row.length > 1 || row[0].trim()) rows.push(row);
  return rows;
}

function splitSpaces(text: string): string[][] {
  return text
    .split(/\r?\n|\r/)
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith('#'))
    .map((l) => l.split(/[\s,]+/).filter((s) => s.length));
}

const looksMissing = (s: string | null): boolean => s === null || MISSING_WORDS.has(s.trim().toLowerCase());

/** Whether the first row names the columns: no number in it, and a column it names holds numbers
 * below — or, with words everywhere, it names every column, each differently. (A spreadsheet's
 * index column often has no name: an empty first cell is fine.) */
function hasHeader(grid: (string | null)[][], decimalComma: boolean): boolean {
  if (grid.length < 2) return false;
  const first = grid[0];
  const named = (c: string | null) => c !== null && !!c.trim();
  if (first.some((c) => named(c) && parseNumber(c!, decimalComma) !== null)) return false;
  if (!first.some(named)) return false;
  const numbersBelow = (j: number) => grid.slice(1).some((r) => r[j] != null && parseNumber(r[j]!, decimalComma) !== null);
  if (first.some((c, j) => named(c) && numbersBelow(j))) return true;
  // words everywhere: names when there are several columns, each named differently (a single
  // column of words is taken as rows: a list of sentences has no name to tell apart)
  return first.length > 1 && first.every(named) && new Set(first.map((c) => c!.trim())).size === first.length;
}

/** a column whose name says it holds the class */
const LABEL_NAME = /^(label|labels|class|classes|target|y|category|метка|класс|цель)$/i;

/** A name not taken yet: `base`, else `base (2)`, `base (3)`… */
export function uniqueName(taken: Iterable<string>, base: string): string {
  const names = new Set(taken);
  const b = base.trim() || 'column';
  if (!names.has(b)) return b;
  for (let i = 2; ; i++) {
    const n = `${b} (${i})`;
    if (!names.has(n)) return n;
  }
}

/** What a column of raw texts holds. The class column (the last one, unnamed or named so: Stage
 * 9's label) of whole numbers from 0 reads as a category; so do words that repeat — in the last
 * column (often the class) as soon as any value comes twice. */
export function inferType(raw: readonly (string | null)[], isLast: boolean, decimalComma = false, last = isLast): ColumnType {
  const vals = raw.filter((v): v is string => v !== null && !looksMissing(v));
  if (!vals.length) return 'text';
  const nums = vals.map((v) => parseNumber(v, decimalComma));
  const numeric = nums.filter((n): n is number => n !== null);
  if (numeric.length >= MOSTLY * vals.length) {
    const whole = numeric.length === vals.length && numeric.every((n) => Number.isInteger(n) && n >= 0);
    return isLast && whole && new Set(numeric).size <= CATEGORY_MAX ? 'category' : 'number';
  }
  if (vals.filter((v) => timeValue(v) !== null).length >= MOSTLY * vals.length) return 'time';
  const unique = new Set(vals.map((v) => v.trim())).size;
  return unique <= CATEGORY_MAX && (unique * 2 <= vals.length || (last && unique < vals.length)) ? 'category' : 'text';
}

/** A raw text as a cell of this type: numbers as numbers (a category of numbers too), words as
 * written (trimmed), empty or "NA"-like as nothing. A word in a number column stays a word (the
 * column counts it as not fitting, nothing is lost). */
export function toCell(raw: string | null, type: ColumnType, decimalComma = false): Cell {
  if (raw === null || looksMissing(raw)) return null;
  const s = raw.trim();
  if (type === 'number' || type === 'category') return parseNumber(s, decimalComma) ?? s;
  return s;
}

function fromGrid(grid: (string | null)[][], format: TableFormat, decimalComma: boolean, named = false): ParsedTable | ParseProblem {
  if (!grid.length) return { error: 'empty' };
  const header = named || hasHeader(grid, decimalComma);
  const body = header ? grid.slice(1) : grid;
  const width = Math.max(...grid.map((r) => r.length));
  if (width > MAX_COLUMNS) return { error: 'columns', n: width };
  const cap = Math.min(MAX_ROWS, Math.floor(MAX_CELLS / Math.max(1, width)));
  const kept = body.slice(0, cap);
  const names: string[] = [];
  for (let j = 0; j < width; j++) {
    const base = header ? (grid[0][j] ?? '').trim() : width === 1 ? 'x1' : j === width - 1 ? 'label' : `x${j + 1}`;
    names.push(uniqueName(names, base || `column ${j + 1}`));
  }
  const ragged = kept.filter((r) => r.length !== width).length;
  // the last column is the class (Stage 9): without names, or named so
  const isLabel = (j: number) => j === width - 1 && width > 1 && (!header || LABEL_NAME.test(names[j]));
  const types = names.map((_, j) => inferType(kept.map((r) => r[j] ?? null), isLabel(j), decimalComma, j === width - 1 && width > 1));
  const rows = kept.map((r) => names.map((_, j) => toCell(r[j] ?? null, types[j], decimalComma)));
  return {
    table: { columns: names.map((name, j) => ({ name, type: types[j] })), rows },
    format,
    header,
    dropped: body.length - kept.length,
    ragged,
  };
}

function jsonCell(v: unknown): string | null {
  if (v === null || v === undefined) return null;
  if (typeof v === 'string') return v;
  if (typeof v === 'number') return Number.isFinite(v) ? String(v) : null;
  if (typeof v === 'boolean') return v ? 'true' : 'false';
  return JSON.stringify(v);
}

function fromJson(data: unknown): ParsedTable | ParseProblem {
  // this app's own format: { columns: [{ name, type }], rows: [[…]] }
  if (data && typeof data === 'object' && !Array.isArray(data)) {
    const o = data as { columns?: unknown; rows?: unknown; data?: unknown };
    if (Array.isArray(o.columns) && Array.isArray(o.rows)) {
      const cols = o.columns.map((c, j): { name: string; type: ColumnType | null } =>
        typeof c === 'string'
          ? { name: c, type: null }
          : {
              name: String((c as TableColumn)?.name ?? `column ${j + 1}`),
              type: EDIT_TYPES.includes((c as TableColumn)?.type) ? (c as TableColumn).type : null,
            },
      );
      const grid = (o.rows as unknown[]).filter(Array.isArray).map((r) => (r as unknown[]).map(jsonCell));
      const parsed = fromGrid([cols.map((c) => c.name), ...grid], 'json', false, true);
      if ('error' in parsed) return parsed;
      cols.forEach((c, j) => {
        if (c.type && parsed.table.columns[j]) {
          parsed.table.columns[j].type = c.type;
          parsed.table.rows.forEach((r, i) => (r[j] = toCell(grid[i]?.[j] ?? null, c.type!)));
        }
      });
      return parsed;
    }
    if (Array.isArray(o.data)) return fromJson(o.data);
    return { error: 'json', detail: 'object' };
  }
  if (!Array.isArray(data) || !data.length) return { error: 'empty' };
  if (data.every((r) => r && typeof r === 'object' && !Array.isArray(r))) {
    const keys: string[] = [];
    const seen = new Set<string>();
    for (const r of data as Record<string, unknown>[])
      for (const k of Object.keys(r))
        if (!seen.has(k)) {
          seen.add(k);
          keys.push(k);
        }
    return fromGrid([keys, ...(data as Record<string, unknown>[]).map((r) => keys.map((k) => jsonCell(r[k])))], 'json', false, true);
  }
  if (data.every(Array.isArray)) return fromGrid((data as unknown[][]).map((r) => r.map(jsonCell)), 'json', false);
  return fromGrid(data.map((v) => [jsonCell(v)]), 'json', false);
}

/** Read a table from text: JSON (rows of objects, rows of values, or this app's own format),
 * else delimited text — the separator (tab, semicolon, comma, bar or spaces) and whether the
 * first line names the columns are found out; with tabs or semicolons `3,14` is a number. */
export function parseTable(text: string, fileName = ''): ParsedTable | ParseProblem {
  const src = text.replace(/^﻿/, '');
  if (!src.trim()) return { error: 'empty' };
  const lead = src.trimStart()[0];
  if (lead === '[' || lead === '{' || /\.json$/i.test(fileName)) {
    try {
      return fromJson(JSON.parse(src));
    } catch (e) {
      return { error: 'json', detail: e instanceof Error ? e.message : String(e) };
    }
  }
  const lines = src
    .split(/\r?\n|\r/)
    .filter((l) => l.trim() && !l.trimStart().startsWith('#'))
    .slice(0, 50);
  const sep = /\.tsv$/i.test(fileName) ? '\t' : detectDelimiter(lines);
  if (sep === null) {
    // Stage 9's rows: numbers separated by spaces — else one column, a line per cell
    const tokens = lines.map((l) => l.trim().split(/\s+/));
    const spaced = tokens.some((t) => t.length > 1) && tokens.every((t) => t.every((x) => parseNumber(x, true) !== null || looksMissing(x)));
    if (spaced) return fromGrid(splitSpaces(src), 'rows', true);
    const all = src.split(/\r?\n|\r/).filter((l) => l.trim() && !l.trimStart().startsWith('#'));
    return fromGrid(all.map((l) => [l]), 'csv', false);
  }
  return fromGrid(splitDelimited(src, sep), sep === '\t' ? 'tsv' : 'csv', sep !== ',');
}

// --------------------------------------------------------------------------- //
// Writing a table
// --------------------------------------------------------------------------- //
function csvField(s: string, sep: string): string {
  return s.includes(sep) || /["\r\n]/.test(s) || s !== s.trim() ? `"${s.replace(/"/g, '""')}"` : s;
}

/** The table as CSV (or TSV with `sep` a tab): the names, then the rows; empty cells empty. */
export function toCsv(t: DataTable, sep = ','): string {
  const lines = [t.columns.map((c) => csvField(c.name, sep)).join(sep)];
  for (const r of t.rows) lines.push(t.columns.map((_, j) => csvField(cellText(r[j]), sep)).join(sep));
  return lines.join('\n') + '\n';
}

/** The table as JSON, in this app's own format (the types kept). */
export function toJson(t: DataTable): string {
  return JSON.stringify({ columns: t.columns, rows: t.rows });
}

// --------------------------------------------------------------------------- //
// Edits — each returns a new table
// --------------------------------------------------------------------------- //
export function setCell(t: DataTable, row: number, col: number, value: Cell): DataTable {
  if (!t.rows[row] || col < 0 || col >= t.columns.length || t.rows[row][col] === value) return t;
  const rows = t.rows.slice();
  const r = rows[row].slice();
  r[col] = value;
  rows[row] = r;
  return { columns: t.columns, rows };
}

/** A row of empty cells at the end (or `at`). */
export function addRow(t: DataTable, at = t.rows.length): DataTable {
  const rows = t.rows.slice();
  rows.splice(Math.max(0, Math.min(at, rows.length)), 0, t.columns.map(() => null));
  return { columns: t.columns, rows };
}

export function deleteRows(t: DataTable, which: Iterable<number>): DataTable {
  const gone = new Set(which);
  return gone.size ? { columns: t.columns, rows: t.rows.filter((_, i) => !gone.has(i)) } : t;
}

/** A new column of empty cells, at the end or before `at`. */
export function addColumn(t: DataTable, name: string, type: ColumnType = 'number', at = t.columns.length): DataTable {
  const j = Math.max(0, Math.min(at, t.columns.length));
  const columns = t.columns.slice();
  columns.splice(j, 0, { name: uniqueName(t.columns.map((c) => c.name), name), type });
  return {
    columns,
    rows: t.rows.map((r) => {
      const n = r.slice();
      n.splice(j, 0, null);
      return n;
    }),
  };
}

export function deleteColumn(t: DataTable, col: number): DataTable {
  if (col < 0 || col >= t.columns.length) return t;
  return {
    columns: t.columns.filter((_, j) => j !== col),
    rows: t.rows.map((r) => r.filter((_, j) => j !== col)),
  };
}

/** A column called something else; null when the name is empty or another column's. */
export function renameColumn(t: DataTable, col: number, name: string): DataTable | null {
  const n = name.trim();
  if (!n || t.columns.some((c, j) => j !== col && c.name === n)) return null;
  return { columns: t.columns.map((c, j) => (j === col ? { ...c, name: n } : c)), rows: t.rows };
}

/** A column moved to another place (`to` is its index afterwards). */
export function moveColumn(t: DataTable, from: number, to: number): DataTable {
  const n = t.columns.length;
  if (from < 0 || from >= n || to < 0 || to >= n || from === to) return t;
  const order = t.columns.map((_, j) => j);
  order.splice(to, 0, order.splice(from, 1)[0]);
  return { columns: order.map((j) => t.columns[j]), rows: t.rows.map((r) => order.map((j) => r[j] ?? null)) };
}

/** A column of another type: numbers written as text become numbers (for a number or a
 * category), numbers become text for a text. `misfit`: the cells that do not fit the new type
 * (they are kept, and counted). */
export function setColumnType(t: DataTable, col: number, type: ColumnType): { table: DataTable; misfit: number } {
  if (col < 0 || col >= t.columns.length) return { table: t, misfit: 0 };
  const rows = t.rows.map((r) => {
    const v = r[col] ?? null;
    let nv: Cell = v;
    if (typeof v === 'string' && (type === 'number' || type === 'category')) nv = parseNumber(v, true) ?? v;
    else if (typeof v === 'number' && (type === 'text' || type === 'time')) nv = String(v);
    if (nv === v) return r;
    const n = r.slice();
    n[col] = nv;
    return n;
  });
  const table = { columns: t.columns.map((c, j) => (j === col ? { ...c, type } : c)), rows };
  const misfit = rows.filter((r) => !isMissing(r[col]) && !fits(type, r[col])).length;
  return { table, misfit };
}

/** What was typed into a cell, as a value of its column: an empty text empties it; a number
 * column takes `3.14` or `3,14`; a time column a date it can read. */
export function parseCellInput(text: string, type: ColumnType): { value: Cell } | { error: 'number' | 'time' } {
  const s = text.trim();
  if (!s) return { value: null };
  if (type === 'number') {
    const n = parseNumber(s, true);
    return n === null ? { error: 'number' } : { value: n };
  }
  if (type === 'category') return { value: parseNumber(s, true) ?? s };
  if (type === 'time') return timeValue(s) === null ? { error: 'time' } : { value: s };
  return { value: text };
}

// --------------------------------------------------------------------------- //
// Finding, filtering, sorting
// --------------------------------------------------------------------------- //
export type FilterOp = 'eq' | 'ne' | 'lt' | 'gt' | 'contains' | 'empty' | 'filled';
export const FILTER_OPS: readonly FilterOp[] = ['eq', 'ne', 'lt', 'gt', 'contains', 'empty', 'filled'];

export interface RowFilter {
  col: number;
  op: FilterOp;
  value: string;
}

export interface TableQuery {
  search: string;
  filters: RowFilter[];
  sort: { col: number; desc: boolean } | null;
  /** only the rows of this part (0 training, 1 validation, 2 test) */
  part: number | null;
}

export const NO_QUERY: TableQuery = { search: '', filters: [], sort: null, part: null };

/** A value to compare by: a number column by its numbers, a time column by its moments. */
function measure(v: Cell, type: ColumnType): number | null {
  if (type === 'time') return timeValue(v);
  if (isNum(v)) return v;
  return typeof v === 'string' && type !== 'text' ? parseNumber(v, true) : null;
}

/** Whether a cell passes a filter. */
export function cellMatches(v: Cell, type: ColumnType, f: RowFilter): boolean {
  if (f.op === 'empty') return isMissing(v);
  if (f.op === 'filled') return !isMissing(v);
  if (isMissing(v)) return false;
  const text = cellText(v).toLowerCase();
  const want = f.value.trim().toLowerCase();
  if (f.op === 'contains') return text.includes(want);
  const a = measure(v, type);
  const b = type === 'time' ? timeValue(f.value) : parseNumber(f.value, true);
  if (f.op === 'lt' || f.op === 'gt') return a !== null && b !== null && (f.op === 'lt' ? a < b : a > b);
  const same = a !== null && b !== null ? a === b : text === want;
  return f.op === 'eq' ? same : !same;
}

const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });

/** Two cells in a column's order: numbers by value, times by moment, words alphabetically;
 * empty and not-fitting cells after the rest (in either direction). */
function compareCells(a: Cell, b: Cell, type: ColumnType): number {
  const ma = isMissing(a);
  const mb = isMissing(b);
  if (ma || mb) return ma === mb ? 0 : ma ? 1 : -1;
  if (type === 'number' || type === 'time' || (type === 'category' && isNum(a) && isNum(b))) {
    const x = measure(a, type);
    const y = measure(b, type);
    if (x === null || y === null) return x === y ? 0 : x === null ? 1 : -1;
    return x - y;
  }
  return collator.compare(cellText(a), cellText(b));
}

/** The rows a view shows, in its order: those of the part asked for that pass every filter and
 * hold the text searched for (in any cell, whatever its case), sorted by a column if asked. */
export function queryRows(t: DataTable, q: TableQuery, parts: readonly number[] | null = null): number[] {
  const needle = q.search.trim().toLowerCase();
  const out: number[] = [];
  for (let i = 0; i < t.rows.length; i++) {
    if (q.part !== null && parts && parts[i] !== q.part) continue;
    const r = t.rows[i];
    if (!q.filters.every((f) => f.col < t.columns.length && cellMatches(r[f.col] ?? null, t.columns[f.col].type, f))) continue;
    if (needle && !r.some((v) => cellText(v).toLowerCase().includes(needle))) continue;
    out.push(i);
  }
  const s = q.sort;
  if (s && s.col < t.columns.length) {
    const type = t.columns[s.col].type;
    const dir = s.desc ? -1 : 1;
    // cells that fit first, then the ones that do not, then the empty ones — in either direction
    const rank = (v: Cell) => (isMissing(v) ? 2 : fits(type, v) ? 0 : 1);
    out.sort((i, j) => {
      const a = t.rows[i][s.col] ?? null;
      const b = t.rows[j][s.col] ?? null;
      return rank(a) - rank(b) || dir * compareCells(a, b, type) || i - j;
    });
  }
  return out;
}

// --------------------------------------------------------------------------- //
// Training on your data: Stage 9's rule — the last column is the class
// --------------------------------------------------------------------------- //
export type TrainProblem =
  | { kind: 'empty' }
  | { kind: 'columns' }
  | { kind: 'feature'; row: number; col: number }
  | { kind: 'label'; row: number };

export type TrainData = { ok: true; rows: number[][]; classes: string[] | null } | { ok: false; problem: TrainProblem };

/** The rows training takes from your table: every column but the last gives the features (each
 * cell a number), the last one the class — whole numbers from 0 as they are, else the classes'
 * names, numbered in order (numbers first, then words alphabetically): cat → 0, dog → 1. */
export function trainRows(t: DataTable): TrainData {
  if (!t.rows.length) return { ok: false, problem: { kind: 'empty' } };
  const k = t.columns.length - 1;
  if (k < 1) return { ok: false, problem: { kind: 'columns' } };
  const labels = t.rows.map((r) => r[k] ?? null);
  const missing = labels.findIndex((v) => isMissing(v));
  if (missing >= 0) return { ok: false, problem: { kind: 'label', row: missing } };
  const whole = labels.every((v) => isNum(v) && Number.isInteger(v) && v >= 0);
  let classes: string[] | null = null;
  let index: Map<string, number> | null = null;
  if (!whole) {
    const names = [...new Set(labels.map(cellText))];
    names.sort((a, b) => {
      const x = parseNumber(a);
      const y = parseNumber(b);
      if (x !== null && y !== null) return x - y;
      if (x !== null || y !== null) return x !== null ? -1 : 1;
      return a < b ? -1 : a > b ? 1 : 0;
    });
    classes = names;
    index = new Map(names.map((n, i) => [n, i]));
  }
  const rows: number[][] = [];
  for (let i = 0; i < t.rows.length; i++) {
    const r = t.rows[i];
    const out: number[] = [];
    for (let j = 0; j < k; j++) {
      const v = r[j];
      if (!isNum(v)) return { ok: false, problem: { kind: 'feature', row: i, col: j } };
      out.push(v);
    }
    out.push(index ? index.get(cellText(labels[i]))! : (labels[i] as number));
    rows.push(out);
  }
  return { ok: true, rows, classes };
}

/** Stage 9's rows (the features, then a whole-number label) as a table: x1 … xk and label. */
export function tableFromRows(rows: readonly (readonly number[])[]): DataTable {
  const width = Math.max(0, ...rows.map((r) => r.length));
  if (!width) return { columns: [], rows: [] };
  const columns: TableColumn[] = Array.from({ length: width - 1 }, (_, j) => ({ name: `x${j + 1}`, type: 'number' as ColumnType }));
  columns.push({ name: 'label', type: 'category' });
  return { columns, rows: rows.map((r) => Array.from({ length: width }, (_, j) => (j < r.length ? r[j] : null))) };
}

// --------------------------------------------------------------------------- //
// The split, the scrolling window, charts
// --------------------------------------------------------------------------- //
/** Rows in training, validation and test. */
export function partCounts(parts: readonly number[] | null | undefined): [number, number, number] {
  const c: [number, number, number] = [0, 0, 0];
  for (const p of parts ?? []) if (p >= 0 && p <= 2) c[p]++;
  return c;
}

/** Per class (the last column's values, in their order): its rows in each part. */
export function classesByPart(labels: readonly Cell[], parts: readonly number[]): { label: string; counts: [number, number, number] }[] {
  const by = new Map<string, [number, number, number]>();
  labels.forEach((v, i) => {
    if (isMissing(v)) return;
    const key = cellText(v);
    const c = by.get(key) ?? [0, 0, 0];
    const p = parts[i];
    if (p >= 0 && p <= 2) c[p]++;
    by.set(key, c);
  });
  return [...by.entries()]
    .sort((a, b) => collator.compare(a[0], b[0]))
    .map(([label, counts]) => ({ label, counts }));
}

/** The rows (or columns) a scrolled box shows: the ones in view and `overscan` more on each side. */
export function windowOf(scroll: number, view: number, item: number, total: number, overscan = 4): { start: number; end: number } {
  if (total <= 0 || item <= 0) return { start: 0, end: 0 };
  const first = Math.floor(Math.max(0, scroll) / item);
  const last = Math.ceil((Math.max(0, scroll) + Math.max(0, view)) / item);
  return { start: Math.max(0, Math.min(total, first - overscan)), end: Math.max(0, Math.min(total, last + overscan)) };
}

export interface ChartLine {
  points: string;
  xmin: number;
  xmax: number;
  ymin: number;
  ymax: number;
  n: number;
}

/** A line chart of `ys` over `xs` in a `w` × `h` box (y up): the points in the order of x; a long
 * series keeps, per pixel column, its lowest and highest points, so no peak is lost. */
export function chartLine(xs: readonly (number | null)[], ys: readonly (number | null)[], w: number, h: number): ChartLine | null {
  const pts: [number, number][] = [];
  for (let i = 0; i < Math.min(xs.length, ys.length); i++) {
    const x = xs[i];
    const y = ys[i];
    if (isNum(x) && isNum(y)) pts.push([x, y]);
  }
  if (!pts.length) return null;
  pts.sort((a, b) => a[0] - b[0]);
  let ymin = Infinity;
  let ymax = -Infinity;
  for (const [, y] of pts) {
    ymin = Math.min(ymin, y);
    ymax = Math.max(ymax, y);
  }
  const xmin = pts[0][0];
  const xmax = pts[pts.length - 1][0];
  const sx = (x: number) => (xmax === xmin ? w / 2 : ((x - xmin) / (xmax - xmin)) * w);
  const sy = (y: number) => (ymax === ymin ? h / 2 : h - ((y - ymin) / (ymax - ymin)) * h);
  let kept = pts;
  if (pts.length > 2 * w) {
    kept = [];
    let col = -1;
    let lo: [number, number] | null = null;
    let hi: [number, number] | null = null;
    const flush = () => {
      if (lo && hi) kept.push(...(lo === hi ? [lo] : lo[0] <= hi[0] ? [lo, hi] : [hi, lo]));
    };
    for (const p of pts) {
      const c = Math.min(w - 1, Math.floor(sx(p[0])));
      if (c !== col) {
        flush();
        col = c;
        lo = hi = p;
      } else {
        if (p[1] < lo![1]) lo = p;
        if (p[1] > hi![1]) hi = p;
      }
    }
    flush();
  }
  const r = (v: number) => Math.round(v * 10) / 10;
  return { points: kept.map(([x, y]) => `${r(sx(x))},${r(sy(y))}`).join(' '), xmin, xmax, ymin, ymax, n: pts.length };
}
