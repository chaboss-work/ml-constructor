/**
 * Stage 26 — inside the model, the page's side: the confusion matrix's shading, histogram bars, a
 * log-scale line of the gradients' typical size, which layer a warning names, stepping through the
 * examples. No Angular here.
 */
import type { GradWarning, Hist } from './graph.models';

/** Up to this many classes the confusion matrix is drawn; past it, each class's numbers only. */
export const MATRIX_MAX = 20;
/** The gradients' histograms span these orders of magnitude (log10 of their size), as the backend bins them. */
export const GRAD_LO = -12;
export const GRAD_HI = 2;
/** Early stopping's patience choices (epochs without improvement; 0 = off). */
export const EARLY_CHOICES: readonly number[] = [0, 2, 3, 5];

/** Each cell's share of its row: how often this right class got this answer (0…1; an empty row is all 0). */
export function rowShares(confusion: readonly (readonly number[])[]): number[][] {
  return confusion.map((row) => {
    const total = row.reduce((a, b) => a + b, 0);
    return row.map((v) => (total ? v / total : 0));
  });
}

/** How strongly each cell is coloured: the diagonal by its share of the row (how often the class is right), a
 * mistake relative to the most frequent confusion (which is the brightest) — so even rare mistakes show. */
export function cellShades(confusion: readonly (readonly number[])[]): number[][] {
  const shares = rowShares(confusion);
  let worst = 0;
  shares.forEach((row, r) => row.forEach((v, c) => (r !== c && v > worst ? (worst = v) : 0)));
  return shares.map((row, r) => row.map((v, c) => (r === c ? v : worst ? v / worst : 0)));
}

/** A column's label, short enough for a narrow column: CIFAR-10's "airplane" as "airp" (the full name in its tip). */
export function abbr(label: string, n = 4): string {
  return label.length <= n ? label : label.slice(0, n);
}

/** A histogram's bars as heights 0…1: the tallest is 1 (an empty histogram is all 0). */
export function barHeights(h: Hist | null | undefined): number[] {
  if (!h) return [];
  const top = Math.max(0, ...h.counts);
  return h.counts.map((c) => (top ? c / top : 0));
}

const r1 = (v: number) => Math.round(v * 10) / 10;

/** The points of a line through sizes on a log10 scale from `lo` to `hi` (missing ones skipped), in w × h. */
export function logPoints(
  values: readonly (number | null | undefined)[],
  w: number,
  h: number,
  lo = GRAD_LO,
  hi = GRAD_HI,
): string {
  const n = values.length;
  const pts: string[] = [];
  values.forEach((v, i) => {
    if (v == null || !(v > 0) || !Number.isFinite(v)) return;
    const x = n === 1 ? w / 2 : (i / (n - 1)) * w;
    const t = Math.min(1, Math.max(0, (Math.log10(v) - lo) / (hi - lo)));
    pts.push(`${r1(x)},${r1(h - t * h)}`);
  });
  return pts.join(' ');
}

/** A size in short scientific notation when it is very small or big (0.0031 → 3.1e-3), as it is otherwise. */
export function sci(v: number | null | undefined, decimal = '.'): string {
  if (v == null || !Number.isFinite(v)) return '—';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 0.01 && a < 1000) return String(+v.toPrecision(2)).replace('.', decimal);
  let e = Math.floor(Math.log10(a));
  let m = +(v / 10 ** e).toFixed(1);
  if (Math.abs(m) >= 10) {
    m = +(m / 10).toFixed(1);
    e += 1;
  }
  return `${String(m).replace('.', decimal)}e${e}`;
}

/** What a warning says about a layer: "exploding", "vanishing", or null when none names it. */
export function layerWarning(
  id: string,
  warnings: readonly GradWarning[] | null | undefined,
): 'vanishing' | 'exploding' | null {
  const w = (warnings ?? []).find((x) => x.ids.includes(id));
  return w ? w.kind : null;
}

/** An example's index stepped by `delta`, round and round 0…n-1. */
export function wrapIndex(i: number, delta: number, n: number): number {
  if (n <= 0) return 0;
  return (((i + delta) % n) + n) % n;
}

/** The snapshot shown: the slider's choice (kept inside 0…count-1), or the last one. */
export function snapshotIndex(count: number, chosen: number | null | undefined): number {
  if (count <= 0) return 0;
  return chosen == null ? count - 1 : Math.min(count - 1, Math.max(0, Math.round(chosen)));
}

/** A shape as the page writes it: [16, 28, 28] → 16×28×28. */
export function shapeText(shape: readonly number[]): string {
  return shape.join('×');
}
