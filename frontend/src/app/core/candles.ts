/**
 * Stage 30 — price candles in the editor: the settings as the backend takes them (and as a project keeps
 * them), what a window needs of the network, and the geometry of the Data window's candle chart — the
 * candles in view, the parts of the split behind them, the window under the pointer with its label, and
 * where the network was right or wrong over the held-out period. Pure functions: the page draws, these
 * compute (and are tested on their own).
 */
import type { CandleFeature, CandleInfo, CandlePredictions, CandleSettings } from './graph.models';

/** every feature a candle can have, in the backend's order */
export const CANDLE_FEATURES: readonly CandleFeature[] = ['ret', 'logp', 'vol', 'range', 'body', 'sma', 'ema', 'rsi', 'volat'];
/** the columns a candle table has (`clock`: a time of day kept apart from the date) */
export const CANDLE_ROLES = ['time', 'clock', 'open', 'high', 'low', 'close', 'volume'] as const;
export type CandleRole = (typeof CANDLE_ROLES)[number];

export const DEFAULT_CANDLES: Readonly<CandleSettings> = Object.freeze({
  lookback: 32,
  features: ['ret', 'range', 'vol', 'rsi'] as CandleFeature[],
  period: 14,
  horizon: 1,
  target: 'direction' as const,
  threshold: 0,
  skip_gaps: true,
  loss: 'mse' as const,
});

/** the choices the panel offers (a project's own value is added to them) */
export const LOOKBACKS = [8, 16, 24, 32, 48, 64, 128];
export const PERIODS = [5, 7, 10, 14, 20, 30, 50];
export const HORIZONS = [1, 2, 3, 5, 10, 20];
export const THRESHOLDS = [0, 0.05, 0.1, 0.2, 0.5, 1, 2];
/** candles in view at once */
export const ZOOMS = [60, 120, 240, 480];

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const int = (v: unknown, lo: number, hi: number, fallback: number) =>
  typeof v === 'number' && Number.isFinite(v) ? clamp(Math.round(v), lo, hi) : fallback;

/** A project's candle settings, made safe: what is missing or out of range takes the default (the bounds are
 * the backend's own). */
export function candleSettings(raw: unknown): CandleSettings {
  const r = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {};
  // the features in the project's own order: it is the order of the numbers in a window
  const feats = Array.isArray(r['features'])
    ? (r['features'] as unknown[]).filter((f, i, all): f is CandleFeature => CANDLE_FEATURES.includes(f as CandleFeature) && all.indexOf(f) === i)
    : [...DEFAULT_CANDLES.features];
  const out: CandleSettings = {
    lookback: int(r['lookback'], 2, 512, DEFAULT_CANDLES.lookback),
    features: feats.length ? feats : [...DEFAULT_CANDLES.features],
    period: int(r['period'], 2, 200, DEFAULT_CANDLES.period),
    horizon: int(r['horizon'], 1, 500, DEFAULT_CANDLES.horizon),
    target: r['target'] === 'return' ? 'return' : 'direction',
    threshold:
      typeof r['threshold'] === 'number' && Number.isFinite(r['threshold']) ? clamp(r['threshold'] as number, 0, 50) : 0,
    skip_gaps: r['skip_gaps'] !== false,
    loss: r['loss'] === 'mae' ? 'mae' : 'mse',
  };
  for (const role of CANDLE_ROLES) {
    const v = r[role];
    if (typeof v === 'string' && v) out[role] = v;
  }
  return out;
}

/** The same settings: a column left to be found is the same as one not given; the features count in order (it is
 * the order of the numbers in a window, which trained weights depend on). */
export function sameCandles(a: CandleSettings, b: CandleSettings): boolean {
  const norm = (s: CandleSettings) =>
    JSON.stringify({ ...candleSettings(s), ...Object.fromEntries(CANDLE_ROLES.map((role) => [role, s[role] || null])) });
  return norm(a) === norm(b);
}

/** the numbers in one window: candles × features */
export function windowWidth(s: CandleSettings): number {
  return s.lookback * s.features.length;
}

/** the classes a direction has (null: a return, one number) */
export function candleClassCount(s: CandleSettings): number | null {
  return s.target === 'return' ? null : s.threshold > 0 ? 3 : 2;
}

/** the outputs the network's last layer needs: one per class, or one number */
export function candleOutputs(s: CandleSettings): number {
  return candleClassCount(s) ?? 1;
}

/** A choice list with a project's own value in it, in order. */
export function withValue(choices: readonly number[], v: number): number[] {
  return [...new Set([...choices, v])].sort((a, b) => a - b);
}

/** Every table row's part as the table shows it: a window's end — training 0, new data 1, test 2; a candle
 * that ends no window (or one left out between the parts) -1. */
export function candleTableParts(info: CandleInfo, rows: number): number[] {
  const out = new Array<number>(rows).fill(-1);
  info.order.forEach((row, k) => {
    const p = info.window_parts[k];
    if (row >= 0 && row < rows && p >= 0 && p <= 2) out[row] = p;
  });
  return out;
}

/** The candles in view: `zoom` of them from `start` (kept inside the series). */
export function viewRange(n: number, start: number, zoom: number): { start: number; end: number } {
  const size = Math.max(1, Math.min(n, zoom));
  const s = clamp(Math.round(start), 0, Math.max(0, n - size));
  return { start: s, end: Math.min(n, s + size) };
}

export interface CandleBar {
  /** the candle's place in time order */
  k: number;
  /** its centre, its body's width */
  x: number;
  w: number;
  /** the body (open … close) and the wick (high … low), in the chart's y */
  top: number;
  bottom: number;
  hi: number;
  lo: number;
  up: boolean;
}

export interface CandleChart {
  bars: CandleBar[];
  /** the price range in view */
  min: number;
  max: number;
  /** the width of one candle's slot */
  slot: number;
  /** a price as the chart's y */
  y: (price: number) => number;
}

/** The candles in view as bars across `width` × `height` (a little room above and below). */
export function candleChart(info: CandleInfo, range: { start: number; end: number }, width: number, height: number): CandleChart {
  const n = Math.max(1, range.end - range.start);
  const slot = width / n;
  let min = Infinity;
  let max = -Infinity;
  for (let k = range.start; k < range.end; k++) {
    min = Math.min(min, info.l[k], info.o[k], info.c[k]);
    max = Math.max(max, info.h[k], info.o[k], info.c[k]);
  }
  if (!Number.isFinite(min)) {
    min = 0;
    max = 1;
  }
  if (max - min < 1e-12) {
    min -= 0.5;
    max += 0.5;
  }
  const pad = (max - min) * 0.06;
  const lo = min - pad;
  const hi = max + pad;
  const y = (p: number) => height - ((p - lo) / (hi - lo)) * height;
  const bars: CandleBar[] = [];
  for (let k = range.start; k < range.end; k++) {
    const o = info.o[k];
    const c = info.c[k];
    const top = y(Math.max(o, c));
    const bottom = y(Math.min(o, c));
    bars.push({
      k,
      x: (k - range.start + 0.5) * slot,
      w: Math.max(1, slot * 0.64),
      top,
      bottom: Math.max(bottom, top + 1), // a doji still shows
      hi: y(info.h[k]),
      lo: y(info.l[k]),
      up: c >= o,
    });
  }
  return { bars, min, max, slot, y };
}

/** The parts of the split behind the candles in view: runs of window ends of one part (0 training, 1 new
 * data, 2 test, 3 left out between them), as x and width. */
export function partBands(
  parts: readonly number[],
  range: { start: number; end: number },
  width: number,
): { part: number; x: number; w: number }[] {
  const slot = width / Math.max(1, range.end - range.start);
  const out: { part: number; x: number; w: number }[] = [];
  let k = range.start;
  while (k < range.end) {
    const p = parts[k] ?? -1;
    let j = k + 1;
    while (j < range.end && (parts[j] ?? -1) === p) j++;
    if (p >= 0) out.push({ part: p, x: (k - range.start) * slot, w: (j - k) * slot });
    k = j;
  }
  return out;
}

/** The window that ends at candle `end`: the candles it reads (x, width) and the candle its label looks at. */
export function windowBox(
  end: number,
  s: CandleSettings,
  range: { start: number; end: number },
  width: number,
): { x: number; w: number; labelX: number | null } {
  const slot = width / Math.max(1, range.end - range.start);
  const from = Math.max(range.start, end - s.lookback + 1);
  const to = Math.min(range.end - 1, end);
  const label = end + s.horizon;
  return {
    x: (from - range.start) * slot,
    w: Math.max(0, to - from + 1) * slot,
    labelX: label < range.end ? (label - range.start + 0.5) * slot : null,
  };
}

/** The window end nearest a point of the chart (a fraction 0…1 across it), or null where no window ends. */
export function windowAt(info: CandleInfo, range: { start: number; end: number }, frac: number): number | null {
  const n = range.end - range.start;
  if (n <= 0 || !Number.isFinite(frac)) return null;
  const k = clamp(range.start + Math.floor(clamp(frac, 0, 0.999999) * n), range.start, range.end - 1);
  return info.window_parts[k] >= 0 ? k : null;
}

export interface PredictionMark {
  k: number;
  x: number;
  /** a direction: right or wrong; a return: the sign right or wrong */
  right: boolean;
  predicted: number;
  actual: number;
}

/** Where the network was right or wrong, for the windows in view. */
export function predictionMarks(pred: CandlePredictions, range: { start: number; end: number }, width: number): PredictionMark[] {
  const slot = width / Math.max(1, range.end - range.start);
  const regression = !pred.classes;
  const out: PredictionMark[] = [];
  pred.ends.forEach((k, i) => {
    if (k < range.start || k >= range.end) return;
    const p = pred.predicted[i];
    const a = pred.actual[i];
    out.push({ k, x: (k - range.start + 0.5) * slot, right: regression ? p > 0 === a > 0 : p === a, predicted: p, actual: a });
  });
  return out;
}

/** How the predictions went, class by class: [actual][predicted] counts (a direction only). */
export function predictionCounts(pred: CandlePredictions): number[][] | null {
  const n = pred.classes?.length ?? 0;
  if (!n) return null;
  const m = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  pred.actual.forEach((a, i) => {
    const p = pred.predicted[i];
    if (a >= 0 && a < n && p >= 0 && p < n) m[a][p]++;
  });
  return m;
}

/** A moment as people read it: the date, and the time of day for candles shorter than a day (UTC, as the
 * file wrote it). */
export function momentText(ms: number, stepMs: number, locale: string): string {
  if (!Number.isFinite(ms)) return '';
  const d = new Date(ms);
  const day = d.toLocaleDateString(locale, { timeZone: 'UTC', year: 'numeric', month: '2-digit', day: '2-digit' });
  if (stepMs >= 86_400_000) return day;
  const time = d.toLocaleTimeString(locale, { timeZone: 'UTC', hour: '2-digit', minute: '2-digit' });
  return `${day} ${time}`;
}

/** The usual step between candles in whole units: [count, unit] — minutes, hours, days or weeks. */
export function stepParts(stepMs: number): [number, 'min' | 'h' | 'd' | 'w'] | null {
  if (!(stepMs > 0)) return null;
  const minutes = stepMs / 60_000;
  if (minutes < 60) return [Math.max(1, Math.round(minutes)), 'min'];
  const hours = minutes / 60;
  if (hours < 24) return [Math.round(hours), 'h'];
  const days = hours / 24;
  if (days < 7 || Math.abs(days / 7 - Math.round(days / 7)) > 0.01) return [Math.round(days), 'd'];
  return [Math.round(days / 7), 'w'];
}
