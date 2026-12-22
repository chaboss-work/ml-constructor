/**
 * Stage 36.2 — shapes and the errors a graph can have (mlconstructor/shapes.py).
 *
 * A shape is one example's tensor shape without the batch axis: [1, 28, 28] is a picture, [784] a vector.
 * A GraphError is a mistake the user can fix, with a stable code (its entry in the error catalogue), where it
 * is and ready fixes; a ShapeError is one a layer finds in what arrives (the builder treats it apart).
 */
import { N_, plural, tr } from './i18n';
import type { PyVal } from './py';

export type Shape = readonly number[];

/** One graph edit of a fix (see fx.ts). */
export type Op = { readonly [k: string]: PyVal };

export interface Fix {
  label: string;
  ops: Op[];
}

export interface GraphErrorInit {
  code?: string | null;
  node_id?: string | null;
  edge?: readonly [string, string] | null;
  hint?: string | null;
  settings?: boolean;
  param?: string | null;
  fixes?: readonly Fix[] | null;
  facts?: { readonly [k: string]: PyVal } | null;
}

export class GraphError extends Error {
  code: string | null;
  node_id: string | null;
  edge: readonly [string, string] | null;
  hint: string | null;
  settings: boolean;
  param: string | null;
  fixes: Fix[];
  facts: { [k: string]: PyVal };
  inner: number | null = null;

  constructor(message: string, o: GraphErrorInit = {}) {
    super(message);
    this.code = o.code ?? null;
    this.node_id = o.node_id ?? null;
    this.edge = o.edge ?? null;
    this.hint = o.hint ?? null;
    this.settings = o.settings ?? false;
    this.param = o.param ?? null;
    this.fixes = [...(o.fixes ?? [])];
    this.facts = { ...(o.facts ?? {}) };
  }
}

/** A layer cannot take what arrives (or its own settings clash: `settings`). */
export class ShapeError extends GraphError {}

export const RANK_WORDS: Readonly<Record<number, string>> = {
  1: N_('a vector (one row of numbers)'),
  2: N_('a sequence (L steps × D numbers each)'),
  3: N_('a picture (C×H×W: channels × height × width)'),
  4: N_('a volume (C×D×H×W)'),
};

export function fmt(shape: Shape | null | undefined): string {
  return shape && shape.length ? shape.map((d) => String(Math.trunc(d))).join('×') : '()';
}

/** One example's shape in plain words: "a picture 16×14×14", "a vector of 784 numbers". */
export function describeShape(shape: Shape | null | undefined): string {
  if (shape === null || shape === undefined) return tr('nothing');
  const s = shape.map((d) => Math.trunc(d));
  if (s.length === 1) return tr('a vector of {numbers}', { numbers: plural(s[0], 'number', true) });
  if (s.length === 2)
    return tr('a sequence {shape} ({steps} × {numbers})', {
      shape: fmt(s),
      steps: plural(s[0], 'step', true),
      numbers: plural(s[1], 'number', true),
    });
  if (s.length === 3)
    return tr('a picture {shape} ({channels}, {h}×{w} pixels)', {
      shape: fmt(s),
      channels: plural(s[0], 'channel', true),
      h: s[1],
      w: s[2],
    });
  return tr('a {n}-axis block {shape}', { n: s.length, shape: fmt(s) });
}

/** Elements per example (0 if unknown). */
export function numel(shape: Shape | null | undefined): number {
  return shape && shape.length ? shape.reduce((a, b) => a * b, 1) : 0;
}

export function sameShape(a: Shape | null | undefined, b: Shape | null | undefined): boolean {
  if (!a || !b) return a === b;
  return a.length === b.length && a.every((d, i) => d === b[i]);
}

/** connections.fmt_shape: "?" for no shape. */
export function fmtShape(shape: Shape | null | undefined): string {
  return shape !== null && shape !== undefined ? shape.map((d) => String(Math.trunc(d))).join('×') : '?';
}

