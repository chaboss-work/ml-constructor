/**
 * Stage 36.2 — normalizations and merges (mlconstructor/layers/norm.py, merge.py).
 */
import * as fx from '../fx';
import { N_, tr } from '../i18n';
import { mod } from '../py';
import { ShapeError, describeShape, fmt, sameShape, type Fix, type Shape } from '../shapes';
import { LayerNode, torchDims, type Built } from './base';
import { register } from './registry';

class BatchNorm2dNode extends LayerNode {
  outShape(inShape: Shape | null): Shape {
    return this.requireShape(inShape, 3, '(C,H,W)');
  }
  build(inShape: Shape | null): Built {
    const [c] = this.requireShape(inShape, 3, '(C,H,W)');
    torchDims([c]);
    return { params: 2 * c };
  }
}
register('BatchNorm2d', BatchNorm2dNode, { category: 'norm', label: 'BatchNorm2d' });

class BatchNorm1dNode extends LayerNode {
  channels(inShape: Shape | null): number {
    const sh = this.requireShape(inShape);
    if (sh.length !== 1 && sh.length !== 2)
      throw new ShapeError(tr('BatchNorm1d “{id}” reads a vector or a sequence, but receives {sh}', { id: this.id, sh: describeShape(sh) }), {
        code: 'wrong_rank',
        node_id: this.id,
        facts: { want_rank: 1, got: [...sh] },
      });
    return sh[0];
  }
  outShape(inShape: Shape | null): Shape {
    this.channels(inShape);
    return this.requireShape(inShape);
  }
  build(inShape: Shape | null): Built {
    const c = this.channels(inShape);
    torchDims([c]);
    return { params: 2 * c };
  }
}
register('BatchNorm1d', BatchNorm1dNode, { category: 'norm', label: 'BatchNorm1d' });

class LayerNormNode extends LayerNode {
  outShape(inShape: Shape | null): Shape {
    return this.requireShape(inShape);
  }
  build(inShape: Shape | null): Built {
    const sh = this.requireShape(inShape);
    const dims = this.pBool('last_axis', false) ? [sh[sh.length - 1]] : [...sh];
    this.pFloat('eps', 1e-5);
    torchDims(dims);
    return { params: 2 * dims.reduce((a, b) => a * b, 1) };
  }
}
register('LayerNorm', LayerNormNode, { category: 'norm', label: 'LayerNorm' });

class GroupNormNode extends LayerNode {
  check(inShape: Shape): [number, number] {
    const c = inShape[0];
    const g = this.pInt('num_groups', 8);
    if (mod(c, g) !== 0)
      throw new ShapeError(tr('GroupNorm “{id}”: {c} channels do not split into {g} equal groups', { id: this.id, c, g }), {
        code: 'not_divisible',
        param: 'num_groups',
        fixes: fx.divisorFixes(this.id, 'num_groups', c, g, ['channel', N_(' per group')]),
      });
    return [c, g];
  }
  outShape(inShape: Shape | null): Shape {
    const sh = this.requireShape(inShape);
    this.check(sh);
    return sh;
  }
  build(inShape: Shape | null): Built {
    const sh = this.requireShape(inShape);
    const [c] = this.check(sh);
    torchDims([c]);
    return { params: 2 * c };
  }
}
register('GroupNorm', GroupNormNode, { category: 'norm', label: 'GroupNorm' });

// --------------------------------------------------------------------------- //
// merges
// --------------------------------------------------------------------------- //
class Merge extends LayerNode {
  outShape(_inShape: Shape | null): Shape {
    throw new ShapeError(tr('{type_name} {id!r} is a merge node — wire several inputs into it', { type_name: this.typeName, id: this.id }), {
      code: 'merge_needs_two',
    });
  }
  build(): Built | null {
    return null;
  }
}

export class AddNode extends Merge {
  override outShapeMerge(inShapes: Shape[]): Shape {
    if (inShapes.length < 2)
      throw new ShapeError(tr('Add {id!r} needs at least 2 inputs, got {in_shapes}', { id: this.id, in_shapes: inShapes.length }), {
        code: 'merge_needs_two',
      });
    const first = inShapes[0];
    for (const s of inShapes.slice(1))
      if (!sameShape(s, first))
        throw new ShapeError(
          tr('Add {id!r} sums its inputs number by number, so they must have the same shape; got {v}', {
            id: this.id,
            v: inShapes.map((x) => fmt(x)).join(', '),
          }),
          { code: 'merge_shapes' },
        );
    return [...first];
  }
}
register('Add', AddNode, { category: 'merge', label: 'Add', isMerge: true });

export class ConcatNode extends Merge {
  override outShapeMerge(inShapes: Shape[]): Shape {
    if (inShapes.length < 2)
      throw new ShapeError(tr('Concat {id!r} needs at least 2 inputs, got {in_shapes}', { id: this.id, in_shapes: inShapes.length }), {
        code: 'merge_needs_two',
      });
    const dim = this.pInt('dim', 0);
    const shapes = inShapes.map((s) => [...s]);
    const rank = shapes[0].length;
    const sameRank = shapes.every((s) => s.length === rank);
    const joinable: number[] = [];
    for (let ax = 0; ax < rank; ax++)
      if (sameRank && shapes.every((s) => s.every((d, o) => o === ax || d === shapes[0][o]))) joinable.push(ax);
    const dimFixes: Fix[] = joinable
      .filter((ax) => ax !== dim)
      .map((ax) => fx.setParam(this.id, 'dim', ax, tr('Join along axis {ax} (dim = {ax})', { ax })));
    if (!(dim >= 0 && dim < rank))
      throw new ShapeError(
        tr('Concat {id!r}: axis {dim} does not exist — its inputs have {rank} axes (0 to {v})', { id: this.id, dim, rank, v: rank - 1 }),
        {
          code: 'param_range',
          param: 'dim',
          fixes: dimFixes.length ? dimFixes : [fx.setParam(this.id, 'dim', 0, tr('Join along axis 0 (dim = 0)'))],
        },
      );
    if (!sameRank)
      throw new ShapeError(
        tr('Concat {id!r}: its inputs must have the same number of axes; got {v}', { id: this.id, v: shapes.map((s) => fmt(s)).join(', ') }),
        { code: 'merge_shapes' },
      );
    for (const s of shapes)
      for (let ax = 0; ax < rank; ax++)
        if (ax !== dim && s[ax] !== shapes[0][ax])
          throw new ShapeError(
            tr('Concat {id!r} joins along axis {dim}, so every other axis must match; got {v}', {
              id: this.id,
              dim,
              v: shapes.map((x) => fmt(x)).join(', '),
            }),
            { code: 'merge_shapes', param: 'dim', fixes: dimFixes },
          );
    const out = [...shapes[0]];
    out[dim] = shapes.reduce((a, s) => a + s[dim], 0);
    return out;
  }
}
register('Concat', ConcatNode, { category: 'merge', label: 'Concat', isMerge: true });
