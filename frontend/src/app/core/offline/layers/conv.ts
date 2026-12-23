/**
 * Stage 36.2 — convolutions and pooling (mlconstructor/layers/conv.py, pooling.py).
 */
import * as fx from '../fx';
import { tr } from '../i18n';
import { PyError, floordiv, int, pyTypeName, type PyVal } from '../py';
import { ShapeError, type Fix, type Shape } from '../shapes';
import { LayerNode, torchDims, type Built } from './base';
import { register } from './registry';

/** Ways to make a k×k window (stride s, padding pad) fit an h×w picture: the smallest change first. */
export function windowFixes(nid: string, h: number, w: number, k: number, s: number, pad: number): Fix[] {
  const fits = (k2: number, s2: number, p2: number) => floordiv(Math.min(h, w) + 2 * p2 - k2, s2) + 1 >= 1;
  const out: Fix[] = [];
  const half = floordiv(k, 2);
  if (fits(k, s, half) && half !== pad) out.push(fx.setParam(nid, 'padding', half, tr('Add padding {v} (the picture keeps its size)', { v: half })));
  const k2 = Math.min(h, w) + 2 * pad;
  if (k2 >= 1 && k2 < k && fits(k2, s, pad)) out.push(fx.setParam(nid, 'kernel_size', k2, tr('Use a {k2}×{k2} kernel', { k2 })));
  if (s > 1 && fits(k, 1, pad)) out.push(fx.setParam(nid, 'stride', 1, tr('Set stride to 1')));
  return out;
}

export class Conv2dNode extends LayerNode {
  geom(): [number, number, number, number] {
    return [this.pInt('out_channels', 16), this.pInt('kernel_size', 3), this.pInt('stride', 1), this.pInt('padding', 0)];
  }
  outShape(inShape: Shape | null): Shape {
    const [, h, w] = this.requireShape(inShape, 3, '(C,H,W)');
    const [oc, k, s, pad] = this.geom();
    const ho = floordiv(h + 2 * pad - k, s) + 1;
    const wo = floordiv(w + 2 * pad - k, s) + 1;
    if (ho <= 0 || wo <= 0)
      throw new ShapeError(
        tr('Conv2d “{id}”: a {k}×{k} kernel does not fit in the {h}×{w} picture arriving (padding {pad}, stride {s}) — nothing would be left', {
          id: this.id,
          k,
          h,
          w,
          pad,
          s,
        }),
        { code: 'too_small', param: 'kernel_size', fixes: windowFixes(this.id, h, w, k, s, pad) },
      );
    return [oc, ho, wo];
  }
  build(inShape: Shape | null): Built {
    const [c] = this.requireShape(inShape, 3, '(C,H,W)');
    const [oc, k] = this.geom();
    torchDims([oc, c, k, k]);
    return { params: oc * c * k * k + oc };
  }
}
register('Conv2d', Conv2dNode, { category: 'conv', label: 'Conv2d' });

export class ConvTranspose2dNode extends LayerNode {
  geom(): [number, number, number, number] {
    return [this.pInt('out_channels', 16), this.pInt('kernel_size', 2), this.pInt('stride', 2), this.pInt('padding', 0)];
  }
  outShape(inShape: Shape | null): Shape {
    const [, h, w] = this.requireShape(inShape, 3, '(C,H,W)');
    const [oc, k, s, pad] = this.geom();
    const ho = (h - 1) * s - 2 * pad + k;
    const wo = (w - 1) * s - 2 * pad + k;
    if (ho <= 0 || wo <= 0)
      throw new ShapeError(
        tr('ConvTranspose2d “{id}”: padding {pad} cuts more than the {h}×{w} picture grows to — nothing would be left', { id: this.id, pad, h, w }),
        { code: 'too_small', param: 'padding', fixes: [fx.setParam(this.id, 'padding', 0, tr('Set padding to 0'))] },
      );
    return [oc, ho, wo];
  }
  build(inShape: Shape | null): Built {
    const [c] = this.requireShape(inShape, 3, '(C,H,W)');
    const [oc, k] = this.geom();
    torchDims([c, oc, k, k]);
    return { params: c * oc * k * k + oc };
  }
}
register('ConvTranspose2d', ConvTranspose2dNode, { category: 'conv', label: 'ConvTranspose2d' });

class Pool2d extends LayerNode {
  geom(): [number, number, number] {
    return [this.pInt('kernel_size', 2), this.pInt('stride', 2), this.pInt('padding', 0)];
  }
  outShape(inShape: Shape | null): Shape {
    const [c, h, w] = this.requireShape(inShape, 3, '(C,H,W)');
    const [k, s, p] = this.geom();
    const half = floordiv(k, 2);
    if (p > half)
      // Stage 38: PyTorch refuses it only when the network runs
      throw new ShapeError(
        tr('{type_name} “{id}”: padding {p} is more than half of the {k}×{k} window — it can be at most {half}', { type_name: this.typeName, id: this.id, p, k, half }),
        { node_id: this.id, code: 'param_range', param: 'padding', settings: true, fixes: [fx.setParam(this.id, 'padding', half, tr('Set padding to {v}', { v: half }))] },
      );
    const ho = floordiv(h + 2 * p - k, s) + 1;
    const wo = floordiv(w + 2 * p - k, s) + 1;
    if (ho <= 0 || wo <= 0)
      throw new ShapeError(
        tr('{type_name} “{id}”: a {k}×{k} window does not fit in the {h}×{w} picture arriving — nothing would be left', {
          type_name: this.typeName,
          id: this.id,
          k,
          h,
          w,
        }),
        { code: 'too_small', param: 'kernel_size', fixes: windowFixes(this.id, h, w, k, s, p) },
      );
    return [c, ho, wo];
  }
  build(inShape: Shape | null): Built {
    this.requireShape(inShape, 3, '(C,H,W)');
    this.geom();
    return { params: 0 };
  }
}
register('MaxPool2d', class extends Pool2d {}, { category: 'pool', label: 'MaxPool2d' });
register('AvgPool2d', class extends Pool2d {}, { category: 'pool', label: 'AvgPool2d' });

export class AdaptiveAvgPool2dNode extends LayerNode {
  size(): [number, number] {
    const sz = this.p('output_size', [1, 1]);
    let size: [number, number];
    if (typeof sz === 'number' && Number.isInteger(sz)) size = [sz, sz];
    else if (typeof sz === 'boolean') size = [int(sz), int(sz)];
    else {
      if (typeof sz !== 'string' && !Array.isArray(sz)) throw new PyError('TypeError', `'${pyTypeName(sz)}' object is not subscriptable`);
      const items: PyVal[] = typeof sz === 'string' ? [...sz] : [...(sz as PyVal[])];
      size = items.length ? [int(items[0]), int(items[items.length - 1])] : [0, 0]; // Stage 38: an empty size was a server error
    }
    if (Math.min(...size) < 1)
      throw new ShapeError(tr('{type_name} “{id}”: the output size must be at least 1×1, got {v}', { type_name: this.typeName, id: this.id, v: sz }), {
        node_id: this.id,
        code: 'param_range',
        param: 'output_size',
        settings: true,
        fixes: [fx.setParam(this.id, 'output_size', [1, 1], tr('Set the output size to 1×1'))],
      });
    return size;
  }
  outShape(inShape: Shape | null): Shape {
    const [c] = this.requireShape(inShape, 3, '(C,H,W)');
    const [oh, ow] = this.size();
    return [c, oh, ow];
  }
  build(inShape: Shape | null): Built {
    this.requireShape(inShape, 3, '(C,H,W)');
    this.size();
    return { params: 0 };
  }
}
register('AdaptiveAvgPool2d', AdaptiveAvgPool2dNode, { category: 'pool', label: 'AdaptiveAvgPool2d' });

