/**
 * Stage 36.2 — your own activation: a layer whose function is a formula of x and coefficients; Stage 32 — with a
 * slope of its own, and with weights (mlconstructor/layers/formula.py).
 *
 * The formula is read as the backend reads it (../formula-check.ts). Element by element it keeps the input's shape;
 * with weights it works on the features — the last axis — and its output size follows from the shapes. build()
 * counts what FormulaModule would learn: the learned coefficients (one number each) and the learned weights; fixed
 * ones are buffers, not weights.
 */
import { tr } from '../i18n';
import { PyError, int } from '../py';
import type { Shape } from '../shapes';
import {
  DEFAULT_COEFFS,
  DEFAULT_FORMULA,
  FormulaError,
  MAX_WEIGHT_NUMBERS,
  isElementwise,
  parse,
  parseGrad,
  readCoeffs,
  readWeights,
  shapeOf,
  usesX,
  weightDims,
  weightNumbers,
  type Coeff,
  type FNode,
  type Kind,
  type Weight,
} from '../formula-check';
import { LayerNode, torchDims, type Built } from './base';
import { register } from './registry';

export { DEFAULT_COEFFS, DEFAULT_FORMULA };

export interface CompiledFormula {
  tree: FNode;
  coeffs: Coeff[];
  grad: FNode | null;
  weights: Weight[];
}

/** torch.tensor(value, dtype=float32): None is refused (a large number becomes inf, as torch makes it) */
function torchScalar(v: number | null): void {
  if (v === null) throw new PyError('TypeError', 'must be real number, not NoneType');
}

/** sum(p.numel() for p in FormulaModule(...).parameters()): the learned coefficients and the learned weights — made in
 * the module's order (learned coefficients, fixed ones, learned weights, fixed ones), so the first refusal is torch's. */
export function formulaModuleParams(coeffs: readonly Coeff[], weights: readonly Weight[], inDim: number, outDim: number): number {
  let n = 0;
  for (const c of coeffs)
    if (c.trainable) {
      torchScalar(c.value);
      n += 1;
    }
  for (const c of coeffs) if (!c.trainable) torchScalar(c.value);
  const a = inDim || 1;
  const b = outDim || inDim || 1;
  const dims = weights.map((w) => weightDims(w, a, b));
  weights.forEach((w, i) => {
    if (!w.trainable) return;
    torchDims(dims[i]);
    n += dims[i].reduce((x, y) => x * y, 1);
  });
  weights.forEach((w, i) => !w.trainable && torchDims(dims[i]));
  return n;
}

export class FormulaNode extends LayerNode {
  /** The formula's tree, its coefficients, its slope of its own and its weights — or the mistake, told at this node. */
  compiled(): CompiledFormula {
    let param = 'coeffs';
    let coeffs: Coeff[];
    let weights: Weight[];
    let tree: FNode;
    let grad: FNode | null;
    try {
      coeffs = readCoeffs(this.p('coeffs', DEFAULT_COEFFS));
      param = 'weights';
      weights = readWeights(this.p('weights', []), coeffs);
      param = 'formula';
      tree = parse(this.p('formula', DEFAULT_FORMULA), coeffs, weights).tree;
      param = 'grad';
      grad = parseGrad(this.p('grad', ''), coeffs, tree);
    } catch (e) {
      if (e instanceof FormulaError) {
        e.node_id = this.id;
        e.param = param;
      }
      throw e;
    }
    if (!usesX(tree))
      throw new FormulaError(tr('“{id}”: the formula does not use x, so every number comes out the same', { id: this.id }), 'formula_no_x', null, {
        node_id: this.id,
        param: 'formula',
      });
    return { tree, coeffs, grad, weights };
  }

  private dimsOf(inShape: Shape): [number, number] {
    const inDim = int(inShape[inShape.length - 1]);
    const out = this.p('out', 0);
    const outDim = typeof out === 'number' && Number.isInteger(out) && out > 0 ? out : inDim;
    return [inDim, outDim];
  }

  outShape(inShape: Shape | null): Shape {
    const { tree, weights } = this.compiled();
    const shape = this.requireShape(inShape);
    const [inDim, outDim] = shape.length ? this.dimsOf(shape) : [1, 1];
    let k: Kind;
    try {
      const numbers = weightNumbers(weights, inDim, outDim);
      if (numbers > MAX_WEIGHT_NUMBERS)
        throw new FormulaError(
          tr('the weights hold {n:,} numbers; at most {m:,} in one formula layer', { n: numbers, m: MAX_WEIGHT_NUMBERS }),
          'formula_size',
        );
      if (isElementwise(tree)) return shape;
      k = shapeOf(tree, inDim, outDim, weights);
    } catch (e) {
      if (e instanceof FormulaError) {
        e.node_id = this.id;
        e.param = e.code === 'formula_shape' ? 'formula' : 'weights';
      }
      throw e;
    }
    return [...shape.slice(0, -1), k.k === 'v' ? int(k.n) : 1];
  }

  build(inShape: Shape | null): Built {
    const { coeffs, weights } = this.compiled();
    this.outShape(inShape); // the shapes and the weights' size checked
    const shape = this.requireShape(inShape);
    const [inDim, outDim] = shape.length ? this.dimsOf(shape) : [1, 1];
    return { params: formulaModuleParams(coeffs, weights, inDim, outDim) };
  }
}
register('Formula', FormulaNode, { category: 'activation', label: 'Formula' });
