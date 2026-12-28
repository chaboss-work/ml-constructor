/**
 * Stage 36.2 — one layer of the graph, as the editor's own checks see it (mlconstructor/layers/base.py).
 *
 * The backend's layer works out its output shape from what arrives (out_shape) and makes its torch module
 * (build). Here build() makes no module: it runs the same checks and gives what the summary needs — the
 * number of weights the module would have (and, for a tied head, the sizes it ties). A layer type this file
 * set does not carry is told apart (registry.ts): its shapes are worked out in Colab.
 */
import { layerParams } from '../catalog';
import * as fx from '../fx';
import { tr } from '../i18n';
import { PyError, float, int, str, truthy, type PyVal } from '../py';
import { RANK_WORDS, ShapeError, describeShape, type Shape } from '../shapes';
import type { Params } from '../spec';

/** What a layer's module holds: its weights, and for a tied head / an embedding the table's size. */
export interface Built {
  params: number;
  /** Embedding: [vocabulary, size]; LMHead: [vocab, size] of its weight */
  table?: readonly [number, number];
  weight?: readonly [number, number];
}

export interface LayerClass {
  new (id: string, params: Params | null): LayerNode;
  typeName: string;
  category: string;
  label: string;
  needsInput: boolean;
  isMerge: boolean;
  ports: readonly string[];
}

export abstract class LayerNode {
  static typeName = '';
  static category = 'misc';
  static label = '';
  static needsInput = true;
  static isMerge = false;
  static ports: readonly string[] = [];

  readonly params: Params;

  constructor(
    readonly id: string,
    params: Params | null,
  ) {
    this.params = { ...(params ?? {}) };
  }

  get cls(): LayerClass {
    return this.constructor as unknown as LayerClass;
  }
  get typeName(): string {
    return this.cls.typeName;
  }
  get category(): string {
    return this.cls.category;
  }
  get label(): string {
    return this.cls.label;
  }
  get needsInput(): boolean {
    return this.cls.needsInput;
  }
  get isMerge(): boolean {
    return this.cls.isMerge;
  }

  /** What the setting `name` is called in its field, in the screen's language. */
  paramLabel(name: string): string {
    const label = layerParams(this.typeName).find((p) => p.name === name)?.['label'];
    return typeof label === 'string' && label ? tr(label) : name;
  }

  /** Stage 38 — a number setting outside the range its field shows (a stride of 0, a Dropout's p of 1.5) stops here,
   * named, with a fix (base.py's check_settings). A setting that is not a number at all is left to the layer. */
  checkSettings(): void {
    for (const p of layerParams(this.typeName)) {
      const kind = p['type'];
      const lo = p['min'] as number | null | undefined;
      const hi = p['max'] as number | null | undefined;
      const has = (x: number | null | undefined): x is number => typeof x === 'number';
      if ((kind !== 'int' && kind !== 'float') || (!has(lo) && !has(hi)) || !Object.prototype.hasOwnProperty.call(this.params, p.name)) continue;
      const v = this.params[p.name];
      if (typeof v !== 'number') continue;
      const low = has(lo) && v < lo;
      if (!low && !(has(hi) && v > hi)) continue;
      const label = typeof p['label'] === 'string' && p['label'] ? tr(p['label']) : p.name;
      const rule = has(lo) && has(hi) ? tr('must be from {lo} to {hi}', { lo, hi }) : has(lo) ? tr('must be at least {lo}', { lo }) : tr('must be at most {hi}', { hi: hi as number });
      const bound = (low ? lo : hi) as number;
      const fixes = [];
      if (typeof p.default === 'number')
        fixes.push(fx.setParam(this.id, p.name, p.default, tr('Set “{label}” to {value} (the default)', { label, value: p.default })));
      if (!fixes.length || p.default !== bound) fixes.push(fx.setParam(this.id, p.name, bound, tr('Set “{label}” to {value}', { label, value: bound })));
      throw new ShapeError(tr('{type_name} “{id}”: “{label}” {rule}, got {v}', { type_name: this.typeName, id: this.id, label, rule, v }), {
        node_id: this.id,
        code: 'param_range',
        param: p.name,
        settings: true,
        fixes,
      });
    }
  }

  /** params.get(name, default): a setting given as null stays null, as in Python. */
  p(name: string, def: PyVal = null): PyVal {
    return Object.prototype.hasOwnProperty.call(this.params, name) ? this.params[name] : def;
  }
  pInt(name: string, def: number): number {
    return int(this.p(name, def));
  }
  pFloat(name: string, def: number): number {
    return float(this.p(name, def));
  }
  pBool(name: string, def: boolean): boolean {
    return truthy(this.p(name, def));
  }
  pStr(name: string, def: string): string {
    return str(this.p(name, def));
  }

  requireShape(inShape: Shape | null | undefined, ndim: number | null = null, what = ''): Shape {
    if (inShape === null || inShape === undefined)
      throw new ShapeError(tr('{type_name} “{id}” expects an input but has none', { type_name: this.typeName, id: this.id }), {
        node_id: this.id,
        code: 'no_connection',
      });
    if (ndim !== null && inShape.length !== ndim) {
      const extra = what ? ` ${tr(what)}` : '';
      throw new ShapeError(
        tr('{type_name} “{id}” reads {v}{extra}, but receives {in_shape}', {
          type_name: this.typeName,
          id: this.id,
          v: ndim in RANK_WORDS ? tr(RANK_WORDS[ndim]) : tr('data with {n} axes', { n: ndim }),
          extra,
          in_shape: describeShape(inShape),
        }),
        { node_id: this.id, code: 'wrong_rank', facts: { want_rank: ndim, got: [...inShape] } },
      );
    }
    return inShape;
  }

  // -- several inputs (Stage 19) --------------------------------------------- //
  inputPorts(): readonly string[] {
    return this.cls.ports;
  }
  checkPort(_index: number, shape: Shape): Shape {
    return [...shape];
  }
  portExamples(_index: number): Shape[] {
    return [];
  }
  /** 27.12 — shapes near `shape` that this single-input layer takes with its settings, best first: what a learnable
   * projection on its connection may aim at when nothing simpler fits (base.py's near_shapes). Empty: none known. */
  nearShapes(_shape: Shape): Shape[] {
    return [];
  }
  outShapePorts(_shapes: Shape[]): Shape {
    throw new PyError('NotImplementedError', '');
  }
  buildPorts(_shapes: Shape[]): Built | null {
    throw new PyError('NotImplementedError', '');
  }
  // -- merges ------------------------------------------------------------------ //
  outShapeMerge(_shapes: Shape[]): Shape {
    throw new PyError('NotImplementedError', '');
  }

  abstract outShape(inShape: Shape | null): Shape;
  abstract build(inShape: Shape | null): Built | null;
}

// --------------------------------------------------------------------------- //
// What torch's constructors refuse (the backend's diagnosis does not catch these: it answers 500)
// --------------------------------------------------------------------------- //
export function torchDims(dims: readonly number[]): void {
  const bad = dims.find((d) => d < 0);
  if (bad !== undefined)
    throw new PyError('RuntimeError', `Trying to create tensor with negative dimension ${bad}: [${dims.join(', ')}]`);
}

export function torchDropout(p: number): void {
  if (p < 0 || p > 1 || Number.isNaN(p))
    throw new PyError('ValueError', `dropout probability has to be between 0 and 1, but got ${p}`);
}

export const linearParams = (inF: number, outF: number, bias = true): number => {
  torchDims([outF, inF]);
  return outF * inF + (bias ? outF : 0);
};

export { float, int, str, truthy };
