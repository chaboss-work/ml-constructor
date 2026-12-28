/**
 * Stage 36.2 — smart connections: every edge can reshape what flows through it (mlconstructor/connections.py).
 *
 * "auto" picks the simplest transform that makes the shapes fit, nothing at all when they already do; the
 * user can pin one, with its parameters. Each transform knows the shape it gives, the words on the wire and
 * the weights it adds (only the learnable projection has any).
 */
import * as fx from './fx';
import { tr } from './i18n';
import { PyError, eq, int, mod, prod, str, truthy, type PyVal } from './py';
import { ShapeError, fmtShape, sameShape, type Fix, type Shape } from './shapes';
import type { Params } from './spec';

export const AUTO = 'auto';
export const MAX_AUTO_PARAMS = 1_000_000;

/** schema.ParamDef: one editable parameter (every field the backend's model has, null when not set). */
export interface ParamDefInfo {
  name: string;
  type: string;
  default: PyVal;
  label: string | null;
  help: string | null;
  min: number | null;
  max: number | null;
  choices: string[] | null;
  choice_labels: string[] | null;
}

const pd = (name: string, type: string, def: PyVal, label: string, extra: Partial<ParamDefInfo> = {}): ParamDefInfo => ({
  name,
  type,
  default: def,
  label,
  help: null,
  min: null,
  max: null,
  choices: null,
  choice_labels: null,
  ...extra,
});

export abstract class Transform {
  static kind = '';
  static label = '';
  static description = '';
  static learnable = false;
  readonly params: Params;

  constructor(params: Params | null = null) {
    this.params = { ...(params ?? {}) };
  }
  get kind(): string {
    return (this.constructor as typeof Transform).kind;
  }
  get label(): string {
    return (this.constructor as typeof Transform).label;
  }
  static accepts(_inShape: Shape): boolean {
    return true;
  }
  static paramDefs(_inShape: Shape): ParamDefInfo[] {
    return [];
  }
  static presets(_inShape: Shape): Params[] {
    return [{}];
  }
  abstract outShape(inShape: Shape): Shape;
  /** The weights the connection's module holds (null: no module at all). */
  abstract build(inShape: Shape): number | null;
  badge(_inShape: Shape): string {
    return this.label;
  }
  resolvedParams(_inShape: Shape): Params {
    return { ...this.params };
  }
  protected int(name: string, def: number): number {
    try {
      return int(name in this.params ? this.params[name] : def);
    } catch (e) {
      if (e instanceof PyError && (e.pyType === 'TypeError' || e.pyType === 'ValueError'))
        throw new ShapeError(tr("parameter {name!r} of “{label}” must be a whole number", { name, label: tr(this.label) }), {
          code: 'transform_param',
        });
      throw e;
    }
  }
  protected get(name: string, def: PyVal): PyVal {
    return name in this.params ? this.params[name] : def;
  }
}

class Direct extends Transform {
  static override kind = 'none';
  static override label = 'Direct — no change';
  static override description = 'Passes the data through exactly as it is.';
  outShape(inShape: Shape): Shape {
    return [...inShape];
  }
  build(): number | null {
    return null;
  }
  override badge(): string {
    return '';
  }
}

class Flatten extends Transform {
  static override kind = 'flatten';
  static override label = 'Flatten to a vector';
  static override description = 'Lays every value out in one long row, e.g. an image 16×6×6 becomes 576 numbers.';
  static override accepts(inShape: Shape): boolean {
    return inShape.length >= 2;
  }
  outShape(inShape: Shape): Shape {
    if (inShape.length < 2) throw new ShapeError(tr('it is already a flat vector'), { code: 'transform_param' });
    return [prod(inShape)];
  }
  build(): number {
    return 0;
  }
  override badge(): string {
    return 'flatten';
  }
}

class GlobalPool extends Transform {
  static override kind = 'global_pool';
  static override label = 'Pool each channel to one value';
  static override description = 'Averages (or takes the maximum of) each channel over the whole image: C×H×W → C.';
  static override accepts(inShape: Shape): boolean {
    return inShape.length === 3;
  }
  static override paramDefs(): ParamDefInfo[] {
    return [pd('mode', 'str', 'avg', 'Mode', { choices: ['avg', 'max'] })];
  }
  static override presets(): Params[] {
    return [{ mode: 'avg' }, { mode: 'max' }];
  }
  mode(): string {
    const mode = str(this.get('mode', 'avg'));
    if (mode !== 'avg' && mode !== 'max')
      throw new ShapeError(tr("pooling mode must be 'avg' or 'max', got {mode!r}", { mode }), { code: 'transform_param' });
    return mode;
  }
  outShape(inShape: Shape): Shape {
    if (inShape.length !== 3) throw new ShapeError(tr('it needs an image (C×H×W)'), { code: 'transform_param' });
    this.mode();
    return [inShape[0]];
  }
  build(): number {
    this.mode();
    return 0;
  }
  override badge(): string {
    return `${this.mode()} pool`;
  }
  override resolvedParams(): Params {
    return { mode: this.mode() };
  }
}

class SequenceToVector extends Transform {
  static override kind = 'seq_pool';
  static override label = 'Sequence → one vector';
  static override description = 'Keeps the last (or first) step of a sequence, or its mean or maximum over time: L×F → F.';
  static override accepts(inShape: Shape): boolean {
    return inShape.length === 2;
  }
  static override paramDefs(): ParamDefInfo[] {
    return [pd('mode', 'str', 'last', 'Keep', { choices: ['last', 'first', 'mean', 'max'] })];
  }
  static override presets(): Params[] {
    return ['last', 'mean', 'max', 'first'].map((m) => ({ mode: m }));
  }
  mode(): string {
    const mode = str(this.get('mode', 'last'));
    if (!['last', 'first', 'mean', 'max'].includes(mode))
      throw new ShapeError(tr('mode must be last, first, mean or max, got {mode!r}', { mode }), { code: 'transform_param' });
    return mode;
  }
  outShape(inShape: Shape): Shape {
    if (inShape.length !== 2) throw new ShapeError(tr('it needs a sequence (L×F)'), { code: 'transform_param' });
    this.mode();
    return [inShape[1]];
  }
  build(): number {
    this.mode();
    return 0;
  }
  override badge(): string {
    const m = this.mode();
    return m === 'last' ? 'last step' : m === 'first' ? 'first step' : m;
  }
  override resolvedParams(): Params {
    return { mode: this.mode() };
  }
}

function isqrt(n: number): number {
  let r = Math.floor(Math.sqrt(n));
  while (r * r > n) r--;
  while ((r + 1) * (r + 1) <= n) r++;
  return r;
}

/** (C, H, W) with C·H·W = n, H and W ≥ 2, best first: square pictures with few channels, then near-square ones. */
export function imageFactorizations(n: number, limit = 8): [number, number, number][] {
  const found: [number, number, number][] = [];
  const small: number[] = [];
  for (let c = 1; c <= isqrt(n); c++) if (n % c === 0) small.push(c);
  const all = [...new Set([...small, ...small.map((c) => n / c)])].sort((a, b) => a - b);
  for (const c of all) {
    const hw = n / c;
    for (let h = 2; h <= isqrt(hw); h++) if (hw % h === 0 && hw / h >= 2) found.push([c, h, hw / h]);
  }
  const key = (t: [number, number, number]): number[] => [t[1] < 4 ? 1 : 0, t[1] !== t[2] ? 1 : 0, t[2] / t[1], t[0], -t[1]];
  found.sort((a, b) => {
    const ka = key(a);
    const kb = key(b);
    for (let i = 0; i < ka.length; i++) if (ka[i] !== kb[i]) return ka[i] - kb[i];
    return 0;
  });
  return found.slice(0, limit);
}

class ToImage extends Transform {
  static override kind = 'to_image';
  static override label = 'Fold into an image (C×H×W)';
  static override description = 'Rearranges the values into channels × height × width, e.g. 128 numbers → a 2×8×8 picture.';
  static override paramDefs(): ParamDefInfo[] {
    return [
      pd('channels', 'int', 1, 'Channels (C)', { min: 1 }),
      pd('height', 'int', 1, 'Height (H)', { min: 1 }),
      pd('width', 'int', 1, 'Width (W)', { min: 1 }),
    ];
  }
  static override presets(inShape: Shape): Params[] {
    const out: Params[] = [];
    if (inShape.length === 2) out.push({ channels: 1, height: inShape[0], width: inShape[1] });
    for (const [c, h, w] of imageFactorizations(prod(inShape))) {
      const p = { channels: c, height: h, width: w };
      if (!out.some((o) => eq(o, p))) out.push(p);
    }
    return out.length ? out : [{ channels: 1, height: 1, width: prod(inShape) }];
  }
  dims(inShape: Shape): [number, number, number] {
    const def = ToImage.presets(inShape)[0];
    return [this.int('channels', def['channels'] as number), this.int('height', def['height'] as number), this.int('width', def['width'] as number)];
  }
  outShape(inShape: Shape): Shape {
    const [c, h, w] = this.dims(inShape);
    const n = prod(inShape);
    if (Math.min(c, h, w) < 1 || c * h * w !== n)
      throw new ShapeError(
        tr('C×H×W must multiply to {n} (the number of values arriving); {c}×{h}×{w} = {v}', { n, c, h, w, v: c * h * w }),
        { code: 'transform_param' },
      );
    return [c, h, w];
  }
  build(inShape: Shape): number {
    this.outShape(inShape);
    return 0;
  }
  override badge(inShape: Shape): string {
    return '→ ' + fmtShape(this.outShape(inShape));
  }
  override resolvedParams(inShape: Shape): Params {
    const [c, h, w] = this.dims(inShape);
    return { channels: c, height: h, width: w };
  }
}

class ToSequence extends Transform {
  static override kind = 'to_sequence';
  static override label = 'Vector → sequence';
  static override description = 'Cuts a vector into steps for a sequence layer: one step with all values, or one value per step.';
  static override accepts(inShape: Shape): boolean {
    return inShape.length === 1;
  }
  static override paramDefs(): ParamDefInfo[] {
    return [
      pd('length', 'int', 1, 'Steps (L)', {
        min: 1,
        help: 'How many time steps to cut the vector into; it must divide the vector length.',
      }),
    ];
  }
  static override presets(inShape: Shape): Params[] {
    const n = inShape.length ? inShape[0] : 1;
    return [{ length: 1 }, ...(n > 1 ? [{ length: n }] : [])];
  }
  outShape(inShape: Shape): Shape {
    if (inShape.length !== 1) throw new ShapeError(tr('it needs a flat vector'), { code: 'transform_param' });
    const n = inShape[0];
    const length = this.int('length', 1);
    if (length < 1 || mod(n, length))
      throw new ShapeError(tr('the number of steps must divide {n}; {length} does not', { n, length }), { code: 'transform_param' });
    return [length, Math.floor(n / length)];
  }
  build(inShape: Shape): number {
    this.outShape(inShape);
    return 0;
  }
  override badge(inShape: Shape): string {
    return '→ ' + fmtShape(this.outShape(inShape));
  }
  override resolvedParams(): Params {
    return { length: this.int('length', 1) };
  }
}

class ImageToSequence extends Transform {
  static override kind = 'image_to_sequence';
  static override label = 'Read the image as a sequence';
  static override description =
    'Turns an image into steps: rows (each row is a step), columns, pixels, or square patches like a vision transformer.';
  static override accepts(inShape: Shape): boolean {
    return inShape.length === 3;
  }
  static override paramDefs(): ParamDefInfo[] {
    return [
      pd('mode', 'str', 'rows', 'Read by', { choices: ['rows', 'columns', 'pixels', 'patches'] }),
      pd('patch', 'int', 4, 'Patch size', { min: 1, help: 'Used with “patches”; must divide H and W.' }),
    ];
  }
  static override presets(inShape: Shape): Params[] {
    const out: Params[] = ['rows', 'pixels', 'columns'].map((m) => ({ mode: m }));
    if (inShape.length === 3) {
      const [, h, w] = inShape;
      for (const p of [2, 4, 7, 8, 14, 16]) if (p < Math.min(h, w) && h % p === 0 && w % p === 0) out.push({ mode: 'patches', patch: p });
    }
    return out;
  }
  mode(): string {
    const mode = str(this.get('mode', 'rows'));
    if (!['rows', 'columns', 'pixels', 'patches'].includes(mode))
      throw new ShapeError(tr('read-by must be rows, columns, pixels or patches, got {mode!r}', { mode }), { code: 'transform_param' });
    return mode;
  }
  outShape(inShape: Shape): Shape {
    if (inShape.length !== 3) throw new ShapeError(tr('it needs an image (C×H×W)'), { code: 'transform_param' });
    const [c, h, w] = inShape;
    const mode = this.mode();
    if (mode === 'rows') return [h, c * w];
    if (mode === 'columns') return [w, c * h];
    if (mode === 'pixels') return [h * w, c];
    const p = this.int('patch', 4);
    if (p < 1 || mod(h, p) || mod(w, p))
      throw new ShapeError(tr('the patch size must divide the image height {h} and width {w}; {p} does not', { h, w, p }), {
        code: 'transform_param',
      });
    return [Math.floor(h / p) * Math.floor(w / p), c * p * p];
  }
  build(inShape: Shape): number {
    this.outShape(inShape);
    this.mode();
    this.int('patch', 4);
    return 0;
  }
  override badge(): string {
    const mode = this.mode();
    return mode === 'patches' ? `patches ${this.int('patch', 4)}²` : mode;
  }
  override resolvedParams(): Params {
    const out: Params = { mode: this.mode() };
    if (out['mode'] === 'patches') out['patch'] = this.int('patch', 4);
    return out;
  }
}

/** The shape a reshape or a projection is set to: a list, or text like "2x16" / "1, 8, 8". */
export function targetShape(params: Params, name = 'shape'): Shape {
  let raw: PyVal = name in params ? params[name] : null;
  if (typeof raw === 'string') raw = raw.replace(/×/g, ',').replace(/x/g, ',').split(',').filter((s) => s.trim());
  let shape: number[];
  try {
    const items: PyVal[] = raw ? (Array.isArray(raw) ? [...(raw as PyVal[])] : iterate(raw)) : [];
    shape = items.map((d) => int(d));
  } catch (e) {
    if (e instanceof PyError && (e.pyType === 'TypeError' || e.pyType === 'ValueError'))
      throw new ShapeError(tr('the target shape must be whole numbers, e.g. 64 or 1, 8, 8'), { code: 'transform_param' });
    throw e;
  }
  if (!shape.length || shape.some((d) => d < 1) || shape.length > 3)
    throw new ShapeError(tr('the target shape must be 1 to 3 positive numbers, e.g. 64 or 1, 8, 8'), { code: 'transform_param' });
  return shape;
}

function iterate(v: PyVal): PyVal[] {
  if (v && typeof v === 'object' && !Array.isArray(v)) return Object.keys(v);
  throw new PyError('TypeError', 'object is not iterable');
}

class Reshape extends Transform {
  static override kind = 'reshape';
  static override label = 'Reshape (same values)';
  static override description = 'Rearranges the same values into another shape with the same total count.';
  static override paramDefs(inShape: Shape): ParamDefInfo[] {
    return [pd('shape', 'intlist', [prod(inShape)], 'Shape')];
  }
  static override presets(inShape: Shape): Params[] {
    return [{ shape: [prod(inShape)] }];
  }
  outShape(inShape: Shape): Shape {
    const shape = truthy(this.get('shape', null)) ? targetShape(this.params) : [prod(inShape)];
    if (prod(shape) !== prod(inShape))
      throw new ShapeError(
        tr('the new shape must hold the same {int} values; {shape} holds {int2}', { int: prod(inShape), shape: fmtShape(shape), int2: prod(shape) }),
        { code: 'transform_param' },
      );
    return shape;
  }
  build(inShape: Shape): number | null {
    const shape = this.outShape(inShape);
    return sameShape(shape, inShape) ? null : 0;
  }
  override badge(inShape: Shape): string {
    return '→ ' + fmtShape(this.outShape(inShape));
  }
  override resolvedParams(inShape: Shape): Params {
    return { shape: [...this.outShape(inShape)] };
  }
}

/** How many weights a projection adds for inShape → target. */
export function projectionParams(inShape: Shape, target: Shape): number {
  if (inShape.length === 1 && target.length === 1) return inShape[0] * target[0] + target[0];
  if (inShape.length === 2 && target.length === 2 && inShape[0] === target[0]) return inShape[1] * target[1] + target[1];
  if (inShape.length === 3 && target.length === 3) return inShape[0] * target[0] + target[0];
  return prod(inShape) * prod(target) + prod(target);
}

class Project extends Transform {
  static override kind = 'project';
  static override label = 'Learnable projection';
  static override description =
    'Learns a mapping to the shape you give: a dense layer for vectors and sequences, a 1×1 convolution (plus resizing) for images.';
  static override learnable = true;
  static override paramDefs(inShape: Shape): ParamDefInfo[] {
    return [pd('shape', 'intlist', [...inShape], 'Target shape', { help: 'e.g. 64 for a vector, or 32, 14, 14 for an image' })];
  }
  static override presets(inShape: Shape): Params[] {
    return [{ shape: [...inShape] }];
  }
  outShape(inShape: Shape): Shape {
    return truthy(this.get('shape', null)) ? targetShape(this.params) : [...inShape];
  }
  build(inShape: Shape): number {
    return projectionParams(inShape, this.outShape(inShape));
  }
  override badge(inShape: Shape): string {
    return 'proj → ' + fmtShape(this.outShape(inShape));
  }
  override resolvedParams(inShape: Shape): Params {
    return { shape: [...this.outShape(inShape)] };
  }
}

type TransformClass = (new (params?: Params | null) => Transform) & typeof Transform;

export const TRANSFORMS: ReadonlyMap<string, TransformClass> = new Map(
  ([Direct, Flatten, GlobalPool, SequenceToVector, ToImage, ToSequence, ImageToSequence, Reshape, Project] as unknown as TransformClass[]).map(
    (t) => [t.kind, t],
  ),
);

export function makeTransform(kind: string, params: Params | null = null): Transform {
  const cls = TRANSFORMS.get(kind);
  if (!cls) {
    const known = [AUTO, ...TRANSFORMS.keys()].join(', ');
    throw new ShapeError(tr('unknown connection transform {kind!r}; known: {known}', { kind, known }), { code: 'bad_transform' });
  }
  return new cls(params);
}

export interface Resolved {
  transform: Transform;
  in_shape: Shape;
  out_shape: Shape;
  auto: boolean;
}

/** What a single-input layer (or one input of a several-input layer) does with what arrives. */
export interface Target {
  typeName: string;
  outShape(shape: Shape): Shape;
}

function* autoPlan(inShape: Shape): Generator<[string, Params]> {
  yield ['none', {}];
  const rank = inShape.length;
  if (rank === 3) {
    yield ['flatten', {}];
    yield ['image_to_sequence', { mode: 'rows' }];
    yield ['image_to_sequence', { mode: 'pixels' }];
    yield ['image_to_sequence', { mode: 'columns' }];
    yield ['global_pool', { mode: 'avg' }];
  } else if (rank === 2) {
    const pictures = ToImage.presets(inShape);
    yield ['flatten', {}];
    yield ['to_image', pictures[0]];
    yield ['seq_pool', { mode: 'last' }];
    for (const p of pictures.slice(1)) yield ['to_image', p]; // 27.12: then every other picture of the same numbers, as for a vector
  } else if (rank === 1) {
    yield ['to_sequence', { length: 1 }];
    for (const p of ToImage.presets(inShape)) yield ['to_image', p];
    if (inShape[0] > 1) yield ['to_sequence', { length: inShape[0] }];
    if (projectionParams(inShape, [1, 8, 8]) <= MAX_AUTO_PARAMS) yield ['project', { shape: [1, 8, 8] }];
  }
}

function why(exc: Error): string {
  return exc.message || tr('it does not fit');
}

function settingsError(exc: ShapeError, dst: string): ShapeError {
  if (exc.node_id === null) exc.node_id = dst;
  exc.edge = null;
  return exc;
}

function autoFix(src: string, dst: string): Fix {
  return fx.fix(tr('Set the connection {src} → {dst} back to Auto', { src, dst }), fx.opSetTransform(src, dst, AUTO));
}

function make(kind: string, params: Params, edge: readonly [string, string]): Transform {
  try {
    return makeTransform(kind, params);
  } catch (e) {
    if (e instanceof ShapeError) {
      e.edge = edge;
      e.node_id = edge[1];
      e.fixes = [autoFix(edge[0], edge[1])];
    }
    throw e;
  }
}

function pinned(message: string, edge: readonly [string, string], inShape: Shape, kind: string): ShapeError {
  const [src, dst] = edge;
  return new ShapeError(message, {
    code: 'pinned_transform',
    edge,
    node_id: dst,
    hint: tr('Pick another transform for this connection, or set it back to Auto.'),
    fixes: [autoFix(src, dst)],
    facts: { in_shape: [...inShape], transform: kind },
  });
}

export function resolveSingle(kind: string, params: Params, inShape: Shape, target: Target, edge: readonly [string, string]): Resolved {
  const [src, dst] = edge;
  if (kind !== AUTO) {
    const t = make(kind, params, edge);
    let adapted: Shape;
    try {
      adapted = t.outShape(inShape);
    } catch (e) {
      if (!(e instanceof ShapeError)) throw e;
      throw pinned(
        tr('the connection {src} → {dst} is set to “{label}”, which cannot take {in_shape}: {exc}', {
          src,
          dst,
          label: tr(t.label),
          in_shape: fmtShape(inShape),
          exc: why(e),
        }),
        edge,
        inShape,
        kind,
      );
    }
    try {
      target.outShape(adapted);
    } catch (e) {
      if (!(e instanceof ShapeError)) throw e;
      if (e.settings) throw settingsError(e, dst);
      throw pinned(
        tr('the connection {src} → {dst} is set to “{label}”, which gives {adapted}, but {dst} ({type_name}) cannot take that: {exc}', {
          src,
          dst,
          label: tr(t.label),
          adapted: fmtShape(adapted),
          type_name: target.typeName,
          exc: why(e),
        }),
        edge,
        inShape,
        kind,
      );
    }
    return { transform: t, in_shape: [...inShape], out_shape: [...adapted], auto: false };
  }
  let firstError: ShapeError | null = null;
  const triedFixes: Fix[] = [];
  for (const [k, p] of autoPlan(inShape)) {
    const t = makeTransform(k, p);
    let adapted: Shape;
    try {
      adapted = t.outShape(inShape);
      target.outShape(adapted);
    } catch (e) {
      if (!(e instanceof ShapeError)) throw e;
      if (e.settings) throw settingsError(e, dst);
      if (firstError === null) firstError = e;
      triedFixes.push(...e.fixes);
      continue;
    }
    return { transform: t, in_shape: [...inShape], out_shape: [...adapted], auto: true };
  }
  if (firstError !== null && ![null, 'wrong_rank', 'transform_param'].includes(firstError.code)) {
    if (firstError.node_id === null) firstError.node_id = dst;
    throw firstError;
  }
  throw new ShapeError(
    tr('{dst} ({type_name}) cannot take what {src} sends ({in_shape}), and no automatic transform fits: {v}', {
      dst,
      type_name: target.typeName,
      src,
      in_shape: fmtShape(inShape),
      v: firstError ? why(firstError) : tr('no transform applies'),
    }),
    {
      code: 'no_auto_transform',
      edge,
      node_id: dst,
      hint: tr("Change the layer's settings, or connect it to a layer with a fitting output."),
      fixes: triedFixes,
      param: firstError ? firstError.param : null,
      facts: { in_shape: [...inShape], reason_code: firstError ? firstError.code : null },
    },
  );
}

function addAuto(inShape: Shape, ref: Shape): Transform {
  if (sameShape(inShape, ref)) return makeTransform('none');
  if (prod(inShape) === prod(ref)) return makeTransform('reshape', { shape: [...ref] });
  if (projectionParams(inShape, ref) <= MAX_AUTO_PARAMS) return makeTransform('project', { shape: [...ref] });
  throw new ShapeError(
    tr('a learnable projection {in_shape} → {ref} would need {projection_params:,} weights — too many to add automatically', {
      in_shape: fmtShape(inShape),
      ref: fmtShape(ref),
      projection_params: projectionParams(inShape, ref),
    }),
    { code: 'no_auto_transform' },
  );
}

export interface MergeTarget {
  id: string;
  typeName: string;
  outShapeMerge(shapes: Shape[]): Shape;
}

export function resolveMerge(settings: [string, Params][], inShapes: Shape[], node: MergeTarget, sources: string[]): Resolved[] {
  const dst = node.id;
  const n = inShapes.length;
  const chosen: (Resolved | null)[] = new Array(n).fill(null);
  settings.forEach(([kind, params], i) => {
    if (kind === AUTO) return;
    const t = make(kind, params, [sources[i], dst]);
    let adapted: Shape;
    try {
      adapted = t.outShape(inShapes[i]);
    } catch (e) {
      if (!(e instanceof ShapeError)) throw e;
      throw pinned(
        tr('the connection {sources} → {dst} is set to “{label}”, which cannot take {fmt_shape}: {exc}', {
          sources: sources[i],
          dst,
          label: tr(t.label),
          fmt_shape: fmtShape(inShapes[i]),
          exc: why(e),
        }),
        [sources[i], dst],
        inShapes[i],
        kind,
      );
    }
    chosen[i] = { transform: t, in_shape: [...inShapes[i]], out_shape: [...adapted], auto: false };
  });
  const finish = (autoKinds: Transform[]): Resolved[] => {
    const out: Resolved[] = [];
    let j = 0;
    for (let i = 0; i < n; i++) {
      const c = chosen[i];
      if (c !== null) out.push(c);
      else {
        const t = autoKinds[j++];
        out.push({ transform: t, in_shape: [...inShapes[i]], out_shape: [...t.outShape(inShapes[i])], auto: true });
      }
    }
    return out;
  };
  const autoIdx = [...Array(n).keys()].filter((i) => chosen[i] === null);
  let firstError: ShapeError;
  const direct = finish(autoIdx.map(() => makeTransform('none')));
  try {
    node.outShapeMerge(direct.map((r) => r.out_shape));
    return direct;
  } catch (e) {
    if (!(e instanceof ShapeError)) throw e;
    firstError = e;
  }
  if (node.typeName === 'Add') {
    const refI = [...Array(n).keys()].find((i) => chosen[i] !== null) ?? 0;
    const ref = chosen[refI] !== null ? chosen[refI]!.out_shape : inShapes[refI];
    try {
      const fixed = finish(autoIdx.map((i) => addAuto(inShapes[i], ref)));
      node.outShapeMerge(fixed.map((r) => r.out_shape));
      return fixed;
    } catch (e) {
      if (!(e instanceof ShapeError)) throw e;
      firstError = e;
    }
  } else if (node.typeName === 'Concat') {
    const ts = autoIdx.map((i) => (inShapes[i].length >= 2 ? makeTransform('flatten') : makeTransform('none')));
    try {
      const fixed = finish(ts);
      node.outShapeMerge(fixed.map((r) => r.out_shape));
      return fixed;
    } catch (e) {
      if (!(e instanceof ShapeError)) throw e;
      firstError = e;
    }
  }
  throw new ShapeError(
    tr('{dst} ({type_name}) cannot combine its inputs ({shapes}), and no automatic transform fits: {first_error}', {
      dst,
      type_name: node.typeName,
      shapes: inShapes.map((s) => fmtShape(s)).join(', '),
      first_error: why(firstError),
    }),
    {
      code: 'merge_shapes',
      node_id: dst,
      hint: tr('Set a transform on one of the connections into it, or change the layers that feed it.'),
      facts: { sources: [...sources], shapes: inShapes.map((x) => [...x]) },
    },
  );
}
