/**
 * Stage 36.2 — what the generative layers share (mlconstructor/layers/gen.py: _fmt, _Gen, _Ported, _heads).
 */
import * as fx from '../fx';
import { N_, tr } from '../i18n';
import { PyError, int, iter, mod, prod, str } from '../py';
import { ShapeError, type Fix, type Shape } from '../shapes';
import { LayerNode, type Built } from './base';
import { where } from './llm';

/** gen.py's _fmt: 2×16×16, or () for no axes. */
export function fmtDims(shape: Shape | null | undefined): string {
  return shape && shape.length ? shape.map((d) => String(int(d))).join('×') : '()';
}

export interface GenFailOpts {
  hint?: string | null;
  code?: string;
  param?: string | null;
  fixes?: Fix[] | null;
}

/** _Gen: the helpers shared by the Stage 19 layers. */
export abstract class GenNode extends LayerNode {
  private text(msg: string): string {
    return tr('{label} ({where}): {msg}', { label: tr(this.label), where: where(this.id), msg });
  }

  /** The layer's own settings clash: no connection transform can help (_fail). */
  fail(msg: string, o: GenFailOpts = {}): never {
    throw new ShapeError(this.text(msg), {
      node_id: this.id,
      hint: o.hint ?? null,
      settings: true,
      code: o.code ?? 'settings_conflict',
      param: o.param ?? null,
      fixes: o.fixes ?? null,
    });
  }

  /** What arrives does not fit — a connection transform might make it fit (_bad). */
  bad(msg: string, o: GenFailOpts = {}): never {
    throw new ShapeError(this.text(msg), {
      node_id: this.id,
      hint: o.hint ?? null,
      code: o.code ?? 'wrong_shape',
      param: o.param ?? null,
      fixes: o.fixes ?? null,
    });
  }

  /** _int: a whole-number setting of at least `low`. */
  intAtLeast(name: string, def: number, low = 1): number {
    const v = int(this.p(name, def));
    if (v < low)
      this.fail(tr('{name} must be at least {low}, got {v}', { name, low, v }), {
        code: 'param_range',
        param: name,
        fixes: [fx.setParam(this.id, name, low)],
      });
    return v;
  }

  /** _choice: one of `choices`. */
  choiceOf(name: string, def: string, choices: readonly string[]): string {
    const v = str(this.p(name, def));
    if (!choices.includes(v))
      this.fail(tr('{name} must be one of {choices}, got {v!r}', { name, choices: choices.join(', '), v }), {
        code: 'param_choice',
        param: name,
        fixes: choices.slice(0, 3).map((c) => fx.setParam(this.id, name, c)),
      });
    return v;
  }

  /** _ints: a non-empty list of whole numbers. */
  intList(name: string, def: readonly number[]): number[] {
    const raw = this.p(name, [...def]);
    const back = (): Fix[] => [fx.setParam(this.id, name, [...def], tr('Set {name} back to {v}', { name, v: def.map(String).join(', ') }))];
    let vals: number[];
    try {
      vals = iter(raw).map((v) => int(v));
    } catch (e) {
      if (e instanceof PyError && (e.pyType === 'TypeError' || e.pyType === 'ValueError'))
        this.fail(tr('{name} must be a list of whole numbers, got {raw!r}', { name, raw }), { code: 'param_list', param: name, fixes: back() });
      throw e;
    }
    if (!vals.length) this.fail(tr('{name} must not be empty', { name }), { code: 'param_list', param: name, fixes: back() });
    return vals;
  }
}

/** _Ported: a layer with several named inputs (ports), arriving in connection order. */
export abstract class PortedNode extends GenNode {
  needsPorts(): never {
    const ports = this.inputPorts();
    throw new ShapeError(
      tr('{label} ({id}) takes {ports} inputs: {ports2}', { label: tr(this.label), id: where(this.id), ports: ports.length, ports2: ports.join(', ') }),
      { node_id: this.id, code: 'ports_count', hint: tr('Connect them in this order: {ports}.', { ports: ports.join(' → ') }) },
    );
  }
  outShape(_inShape: Shape | null): Shape {
    this.needsPorts();
  }
  build(_inShape: Shape | null): Built | null {
    this.needsPorts();
  }
  /** _rank: input `index` must have `ndim` axes (`what` says which, already in words). */
  rankOf(index: number, shape: Shape, ndim: number, what: string): number[] {
    if (shape.length !== ndim)
      this.bad(tr('its input “{port}” must be {what}, got {shape}', { port: this.inputPorts()[index], what, shape: fmtDims(shape) }), {
        code: 'wrong_rank',
      });
    return shape.map((d) => int(d));
  }
  /** _one_number: input `index` is one number per example. */
  oneNumber(index: number, shape: Shape): number[] {
    if (prod(shape.map((d) => int(d))) !== 1)
      this.bad(tr('its input “{v}” is one number per example (Input [1]), got {shape}', { v: this.inputPorts()[index], shape: fmtDims(shape) }), {
        code: 'wrong_rank',
      });
    return shape.map((d) => int(d));
  }
}

/** _heads: the head count of a block, which must divide the token size. */
export function headsOf(node: GenNode, dim: number): number {
  const heads = node.intAtLeast('heads', 8);
  if (mod(dim, heads))
    node.fail(tr('token size {dim} does not split into {heads} heads', { dim, heads }), {
      hint: tr('Pick a head count that divides the token size.'),
      code: 'not_divisible',
      param: 'heads',
      fixes: fx.divisorFixes(node, 'heads', dim, heads, ['number', N_(' per head')]),
    });
  return heads;
}
