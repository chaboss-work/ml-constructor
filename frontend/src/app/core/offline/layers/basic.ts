/**
 * Stage 36.2 — Input, Output, Linear, Flatten, Dropout and the activations (mlconstructor/layers/io.py,
 * linear.py, shaping.py, regularization.py, activation.py).
 */
import * as fx from '../fx';
import { N_, tr } from '../i18n';
import { PyError, int, repr, str, type PyVal } from '../py';
import { ShapeError, numel, type Shape } from '../shapes';
import { LayerNode, linearParams, torchDropout, type Built } from './base';
import { register } from './registry';

export class InputNode extends LayerNode {
  outShape(_inShape: Shape | null): Shape {
    const shape = this.p('shape', [1, 28, 28]);
    let dims: number[];
    try {
      dims = Array.isArray(shape) || typeof shape === 'string' ? [...(shape as Iterable<PyVal>)].map((d) => int(d)) : iterInts(shape);
    } catch (e) {
      if (e instanceof PyError && (e.pyType === 'TypeError' || e.pyType === 'ValueError')) dims = [];
      else throw e;
    }
    if (!dims.length || dims.some((d) => d <= 0)) {
      const good = dims.filter((d) => d > 0);
      const g = good.length ? good : [1, 28, 28];
      throw new ShapeError(
        tr('the Input “{id}” needs a shape of positive whole numbers (e.g. 784, or 1, 28, 28), got {shape!r}', { id: this.id, shape }),
        {
          code: 'input_shape',
          param: 'shape',
          fixes: [fx.setParam(this.id, 'shape', g, tr('Set the shape to {v}', { v: g.map(String).join(', ') }))],
        },
      );
    }
    return dims;
  }
  build(): Built | null {
    return null;
  }
}

/** `[int(d) for d in (shape or [])]` for a value that is not a list: None/0/"" give [], others are not iterable. */
function iterInts(v: PyVal): number[] {
  if (v === null || v === undefined || v === false || v === 0 || v === '') return [];
  if (typeof v === 'object' && !Array.isArray(v)) return Object.keys(v).map((k) => int(k)); // a dict iterates its keys
  throw new PyError('TypeError', `'${typeof v === 'number' ? (Number.isInteger(v) ? 'int' : 'float') : typeof v === 'boolean' ? 'bool' : 'object'}' object is not iterable`);
}
register('Input', InputNode, { category: 'io', label: 'Input', needsInput: false });

export class OutputNode extends LayerNode {
  outShape(inShape: Shape | null): Shape {
    if (this.pBool('any_shape', false)) return this.requireShape(inShape);
    if (this.pBool('per_token', false)) return this.requireShape(inShape, 2, tr('(L, vocab): scores at every position'));
    return this.requireShape(inShape, 1, tr('(one score per class)'));
  }
  build(): Built | null {
    return null;
  }
}
register('Output', OutputNode, { category: 'io', label: 'Output' });

export class LinearNode extends LayerNode {
  outShape(inShape: Shape | null): Shape {
    if (this.pBool('per_token', false)) {
      const sh = this.requireShape(inShape);
      return [...sh.slice(0, -1).map((d) => Math.trunc(d)), this.pInt('out_features', 64)];
    }
    this.requireShape(inShape, 1, N_('(use Flatten before Linear)'));
    return [this.pInt('out_features', 64)];
  }
  build(inShape: Shape | null): Built {
    if (this.pBool('per_token', false)) {
      const shape = this.requireShape(inShape);
      return { params: linearParams(shape[shape.length - 1], this.pInt('out_features', 64), this.pBool('bias', true)) };
    }
    const shape = this.requireShape(inShape, 1, N_('(use Flatten before Linear)'));
    return { params: linearParams(shape[0], this.pInt('out_features', 64), this.pBool('bias', true)) };
  }
}
register('Linear', LinearNode, { category: 'dense', label: 'Linear' });

export class FlattenNode extends LayerNode {
  outShape(inShape: Shape | null): Shape {
    return [numel(this.requireShape(inShape))];
  }
  build(): Built {
    return { params: 0 };
  }
}
register('Flatten', FlattenNode, { category: 'shape', label: 'Flatten' });

export class DropoutNode extends LayerNode {
  outShape(inShape: Shape | null): Shape {
    return this.requireShape(inShape);
  }
  build(): Built {
    torchDropout(this.pFloat('p', 0.5));
    return { params: 0 };
  }
}
register('Dropout', DropoutNode, { category: 'reg', label: 'Dropout' });

class Activation extends LayerNode {
  outShape(inShape: Shape | null): Shape {
    return this.requireShape(inShape);
  }
  build(): Built {
    return { params: 0 };
  }
}
class LeakyReLUNode extends Activation {
  override build(): Built {
    this.pFloat('negative_slope', 0.01);
    return { params: 0 };
  }
}
class SoftmaxNode extends Activation {
  override build(): Built {
    this.pInt('dim', -1);
    return { params: 0 };
  }
}
for (const t of ['ReLU', 'GELU', 'Sigmoid', 'Tanh'])
  register(t, class extends Activation {}, { category: 'activation', label: t });
register('LeakyReLU', LeakyReLUNode, { category: 'activation', label: 'LeakyReLU' });
register('Softmax', SoftmaxNode, { category: 'activation', label: 'Softmax' });

export { repr, str };
