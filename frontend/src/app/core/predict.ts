/**
 * Stage 25 — try the model, the page's side. The drawing canvas gives its pixels; they go
 * to the backend as rows of brightness, four times smaller — the backend makes the picture
 * MNIST-like itself (white on black, 20×20, centred), so what the network sees is exactly
 * what the offline check computes. No Angular here.
 */

/** the drawing canvas, in pixels */
export const DRAW_SIZE = 280;
/** 280 -> 70 rows go to the backend */
export const SEND_FACTOR = 4;
/** an uploaded photo is brought to at most this many pixels a side before it is sent */
export const UPLOAD_SIDE = 128;
/** datasets whose networks read token ids: Write is how to try them */
export const TOKEN_DATASETS: readonly string[] = ['text', 'tokens'];

/** RGBA pixels (a canvas's) -> rows of brightness 0…255, each the mean of a factor × factor block. */
export function grayRows(rgba: ArrayLike<number>, width: number, height: number, factor = 1): number[][] {
  const w = Math.floor(width / factor);
  const h = Math.floor(height / factor);
  const out: number[][] = [];
  for (let y = 0; y < h; y++) {
    const row: number[] = [];
    for (let x = 0; x < w; x++) {
      let sum = 0;
      for (let dy = 0; dy < factor; dy++) {
        for (let dx = 0; dx < factor; dx++) {
          const i = ((y * factor + dy) * width + (x * factor + dx)) * 4;
          sum += 0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2];
        }
      }
      row.push(Math.round(sum / (factor * factor)));
    }
    out.push(row);
  }
  return out;
}

/** RGBA pixels -> a colour picture: three planes (red, green, blue) of rows 0…255. */
export function rgbPlanes(rgba: ArrayLike<number>, width: number, height: number): number[][][] {
  return [0, 1, 2].map((c) =>
    Array.from({ length: height }, (_, y) => Array.from({ length: width }, (_, x) => rgba[(y * width + x) * 4 + c])),
  );
}

/** A row typed by hand: numbers separated by commas, spaces or semicolons (null when one is not a number). */
export function parseRow(text: string): number[] | null {
  const parts = text.split(/[\s,;]+/).filter(Boolean);
  if (!parts.length) return null;
  const nums = parts.map((p) => Number(p));
  return nums.every((n) => Number.isFinite(n)) ? nums : null;
}

/** Stage 28 — a row of your table's values typed by hand: split by ";" (else by tabs, else by commas), each value
 * as typed (an empty one is null); the backend reads them as the table's columns do (null: nothing typed). */
export function parseTableRow(text: string): (string | null)[] | null {
  if (!text.trim()) return null;
  const sep = text.includes(';') ? ';' : text.includes('\t') ? '\t' : ',';
  return text.split(sep).map((p) => p.trim() || null);
}

/** One table row's values as Try it takes them: "5.1; 3.5; setosa" (an empty cell stays empty). */
export function tableRowText(values: readonly unknown[]): string {
  return values.map((v) => (v === null || v === undefined ? '' : String(v))).join('; ');
}

/** The classes, most likely first (ties: by class) — the order the backend's top 3 has. */
export function byProbability(probs: readonly number[]): number[] {
  return probs.map((_, i) => i).sort((a, b) => probs[b] - probs[a] || a - b);
}

/** Whether a network reads pictures (C × H × W, gray or colour): then Try it draws, otherwise it takes a row. */
export function readsPictures(inShape: readonly number[] | null | undefined): boolean {
  return !!inShape && inShape.length === 3 && (inShape[0] === 1 || inShape[0] === 3);
}

/** The Input's shape in a graph (its first Input node). */
export function inputShapeOf(spec: { nodes: { type: string; params: Record<string, unknown> }[] }): number[] | null {
  const shape = spec.nodes.find((n) => n.type === 'Input')?.params['shape'];
  return Array.isArray(shape) ? shape.map((d) => Number(d)) : null;
}

/** The size a picture is brought to before it is sent: its longer side at most `side`, kept in proportion. */
export function fitSide(width: number, height: number, side = UPLOAD_SIDE): { width: number; height: number } {
  const s = Math.min(1, side / Math.max(width, height, 1));
  return { width: Math.max(1, Math.round(width * s)), height: Math.max(1, Math.round(height * s)) };
}

/** What the network saw (values 0…1: one plane, or three) -> RGBA pixels for a small preview. */
export function previewRgba(used: unknown): { data: Uint8ClampedArray; width: number; height: number } | null {
  if (!Array.isArray(used) || !used.length || !Array.isArray(used[0])) return null;
  const planes = (Array.isArray((used[0] as unknown[])[0]) ? used : [used]) as number[][][];
  const h = planes[0].length;
  const w = planes[0][0]?.length ?? 0;
  if (!h || !w) return null;
  const data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const v = (c: number) => Math.round(255 * Math.min(1, Math.max(0, planes[Math.min(c, planes.length - 1)][y][x])));
      data[i] = v(0);
      data[i + 1] = v(1);
      data[i + 2] = v(2);
      data[i + 3] = 255;
    }
  }
  return { data, width: w, height: h };
}
