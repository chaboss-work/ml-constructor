/**
 * Stage 36.2 — the layers of today's image, 3D, speech and vision models (mlconstructor/layers/gen.py; the
 * weights as mlconstructor/gen_modules.py makes them): patch embeddings and position tables, CLIP's
 * similarity, pre-norm attention / cross-attention / MLP blocks, and the small generic layers (Transpose,
 * Slice tokens, Conv1d, Conv3d, Upsample, SiLU). The rare big blocks (U-Net, VAE, DiT, FLUX…) are in rare.ts.
 */
import * as fx from '../fx';
import { N_, tr } from '../i18n';
import { PyError, floordiv, int, mod, prod, truthy } from '../py';
import { sameShape, type Shape } from '../shapes';
import { linearParams, torchDims, type Built, type LayerNode } from './base';
import { GenNode, PortedNode, fmtDims, headsOf } from './gen-base';
import { register } from './registry';

/** `a, b = (self.check_port(i, s) for i, s in enumerate(shapes))`: the ports checked in order, two expected. */
function checkTwo(node: LayerNode, shapes: readonly Shape[]): [Shape, Shape] {
  const got: Shape[] = [];
  for (let i = 0; i < shapes.length; i++) {
    got.push(node.checkPort(i, shapes[i]));
    if (got.length > 2) throw new PyError('ValueError', 'too many values to unpack (expected 2)');
  }
  if (got.length < 2) throw new PyError('ValueError', `not enough values to unpack (expected 2, got ${got.length})`);
  return [got[0], got[1]];
}

const SEQUENCE = '(L, D): a sequence of token vectors';

// --------------------------------------------------------------------------- //
// Vision: patches, positions, CLIP's similarity
// --------------------------------------------------------------------------- //
type PatchGeom = [c: number, p: number, gh: number, gw: number, pos: string, posGrid: number];

/** (C, H, W) -> (N, dim): one token per patch, an optional class token and a position table (ViT, CLIP, DiT). */
class PatchEmbedNode extends GenNode {
  geom(inShape: Shape | null): PatchGeom {
    const [c, h, w] = this.requireShape(inShape, 3, N_('(C, H, W): an image'));
    const p = this.intAtLeast('patch_size', 16);
    if (mod(h, p) || mod(w, p))
      this.bad(tr('the image {h}×{w} does not split into {p}×{p} patches', { h, w, p }), {
        hint: tr("Pick a patch size that divides the image's height and width."),
        code: 'not_divisible',
        param: 'patch_size',
        fixes: fx.divisorFixes(this, 'patch_size', h, p, ['patch', N_(' a side')], w),
      });
    const gh = floordiv(h, p);
    const gw = floordiv(w, p);
    const pos = this.choiceOf('position', 'learned', ['learned', 'sincos', 'none']);
    if (pos !== 'none' && gh !== gw)
      this.bad(tr('a position table needs a square grid of patches, got {gh}×{gw}', { gh, gw }), {
        param: 'position',
        fixes: [fx.setParam(this.id, 'position', 'none', tr('Use no position table (position: none)'))],
      });
    const cInt = int(c);
    const posGrid = this.p('pos_grid', 0);
    return [cInt, p, gh, gw, pos, int(truthy(posGrid) ? posGrid : 0)];
  }

  outShape(inShape: Shape | null): Shape {
    const [, , gh, gw] = this.geom(inShape);
    return [gh * gw + (this.pBool('cls_token', false) ? 1 : 0), this.intAtLeast('dim', 768)];
  }

  build(inShape: Shape | null): Built {
    const [c, p, gh, , pos, posGrid] = this.geom(inShape);
    const dim = this.intAtLeast('dim', 768);
    const cls = this.pBool('cls_token', false);
    const bias = this.pBool('bias', true);
    // gen_modules.PatchEmbed: a stride-p convolution, the class token, a table for (pos_grid or grid)² cells
    const grid = posGrid || gh;
    const rows = grid * grid + (cls ? 1 : 0);
    torchDims([dim, c, p, p]);
    const conv = dim * c * p * p + (bias ? dim : 0);
    return { params: conv + (cls ? dim : 0) + (pos === 'learned' || pos === 'sincos' ? rows * dim : 0) };
  }
}
register('PatchEmbed', PatchEmbedNode, { category: 'vision', label: 'Patch embedding' });

/** (N, patch·patch·C) -> (C, H, W): patch tokens back into an image (DiT's last step) — a square of patches, or a
 * rectangle of `rows` rows (27.12: a picture that is not square, back as it was). */
class UnpatchifyNode extends GenNode {
  /** How the N patches lie: rows and columns. */
  private grid(n: number): [rows: number, columns: number] {
    const rows = this.intAtLeast('rows', 0, 0);
    if (rows) {
      if (mod(n, rows) !== 0)
        this.bad(tr('{n} patches do not split into {rows} equal rows', { n, rows }), {
          hint: tr('Pick a number of rows that divides the number of patches, or 0 for a square.'),
          param: 'rows',
        });
      return [rows, floordiv(n, rows)];
    }
    const g = Math.floor(Math.sqrt(n));
    if (g * g !== n)
      this.bad(tr('{n} patches do not form a square: that takes {a} or {b}', { n, a: g * g, b: (g + 1) ** 2 }), {
        hint: tr('Set “Rows of patches” to put them together as a rectangle, or make the picture square before it is cut into patches.'),
        param: 'rows',
      });
    return [g, g];
  }

  override nearShapes(shape: Shape): Shape[] {
    const size = this.intAtLeast('patch_size', 2) ** 2 * this.intAtLeast('channels', 4);
    const rows = this.intAtLeast('rows', 0, 0);
    const numbers = prod(shape);
    const n = shape.length === 2 ? shape[0] : Math.ceil(numbers / size);
    const near: Shape[] = [[rows ? Math.ceil(n / rows) * rows : Math.ceil(Math.sqrt(n)) ** 2, size]]; // never fewer tokens than arrive
    const same = mod(numbers, size) === 0 ? floordiv(numbers, size) : 0; // and as many tokens as the same numbers make
    if (same && same !== near[0][0] && (rows ? mod(same, rows) === 0 : Math.floor(Math.sqrt(same)) ** 2 === same)) near.push([same, size]);
    return near;
  }

  outShape(inShape: Shape | null): Shape {
    const [n, f] = this.requireShape(inShape, 2, N_('(N, patch·patch·C): patch tokens'));
    const p = this.intAtLeast('patch_size', 2);
    const c = this.intAtLeast('channels', 4);
    if (f !== p * p * c)
      this.bad(tr('each token must hold {p}×{p}×{c} = {v} numbers (patch × patch × channels), got {f}', { p, c, v: p * p * c, f }), {
        hint: tr('Set the channels so that patch × patch × channels equals the token size.'),
      });
    const [gh, gw] = this.grid(int(n));
    return [c, gh * p, gw * p];
  }

  build(inShape: Shape | null): Built {
    this.outShape(inShape);
    this.intAtLeast('patch_size', 2);
    this.intAtLeast('channels', 4);
    this.intAtLeast('rows', 0, 0);
    return { params: 0 };
  }
}
register('Unpatchify', UnpatchifyNode, { category: 'vision', label: 'Unpatchify' });

/** Adds a position table to a (L, D) sequence: learned or fixed sinusoids. Shape-preserving. */
class PositionEmbeddingNode extends GenNode {
  dims(inShape: Shape | null): [length: number, dim: number, n: number, kind: string] {
    const [length, dim] = this.requireShape(inShape, 2, tr(SEQUENCE));
    const raw = this.p('length', 0);
    const n = int(truthy(raw) ? raw : 0);
    if (n && n < length)
      this.fail(tr('the table has {n} positions, but the sequence is {length} long', { n, length }), {
        hint: tr('Make the table at least as long as the sequence (0 = the same length).'),
        param: 'length',
        fixes: [
          fx.setParam(this.id, 'length', 0, tr("Set the table length to 0 (the sequence's length)")),
          fx.setParam(this.id, 'length', int(length), tr('Set the table length to {length}', { length })),
        ],
      });
    const len = int(length);
    const d = int(dim);
    return [len, d, n || len, this.choiceOf('kind', 'learned', ['learned', 'sinusoidal'])];
  }

  outShape(inShape: Shape | null): Shape {
    const [length, dim] = this.dims(inShape);
    return [length, dim];
  }

  build(inShape: Shape | null): Built {
    const [, dim, n] = this.dims(inShape);
    // gen_modules.PositionEmbedding: one (n, dim) table, kept as a parameter even when fixed (sinusoidal)
    torchDims([n, dim]);
    return { params: n * dim };
  }
}
register('PositionEmbedding', PositionEmbeddingNode, { category: 'sequence', label: 'Position embedding' });

/** CLIP's score: the cosine of an image and a text embedding times a learned temperature. */
class SimilarityNode extends PortedNode {
  override checkPort(index: number, shape: Shape): Shape {
    return this.rankOf(index, shape, 1, tr('a vector (an embedding)'));
  }

  override outShapePorts(shapes: Shape[]): Shape {
    const [a, b] = checkTwo(this, shapes);
    if (!sameShape(a, b))
      this.bad(tr('the image and the text embeddings must have the same size, got {a} and {b}', { a: a[0], b: b[0] }), {
        hint: tr('Give both projections the same output size.'),
      });
    return [1];
  }

  override buildPorts(shapes: Shape[]): Built {
    this.outShapePorts(shapes);
    this.pFloat('logit_scale', 2.6592);
    return { params: 1 }; // logit_scale
  }
}
register('Similarity', SimilarityNode, { category: 'vision', label: 'Similarity (CLIP)', ports: ['image', 'text'] });

// --------------------------------------------------------------------------- //
// Transformer blocks with a pre-norm and a residual (ViT, CLIP, Whisper)
// --------------------------------------------------------------------------- //
/** x + attention(LayerNorm(x)) over (L, D). */
class AttentionBlockNode extends GenNode {
  outShape(inShape: Shape | null): Shape {
    const [length, dim] = this.requireShape(inShape, 2, tr(SEQUENCE));
    headsOf(this, int(dim));
    return [int(length), int(dim)];
  }

  build(inShape: Shape | null): Built {
    const [, dim] = this.outShape(inShape);
    headsOf(this, dim);
    this.pBool('causal', false);
    const kBias = this.pBool('k_bias', true);
    this.pFloat('eps', 1e-5);
    // LayerNorm, then q, k (no bias in Whisper), v and out projections
    return { params: 2 * dim + linearParams(dim, dim) + linearParams(dim, dim, kBias) + linearParams(dim, dim) + linearParams(dim, dim) };
  }
}
register('AttentionBlock', AttentionBlockNode, { category: 'attention', label: 'Attention block' });

/** x + attention(LayerNorm(x), context): the tokens ask, the context answers (Whisper's decoder). */
class CrossAttentionBlockNode extends PortedNode {
  override checkPort(index: number, shape: Shape): Shape {
    return this.rankOf(index, shape, 2, tr('a sequence (L, D)'));
  }

  override outShapePorts(shapes: Shape[]): Shape {
    const [x] = checkTwo(this, shapes);
    headsOf(this, x[1]);
    return x;
  }

  override buildPorts(shapes: Shape[]): Built {
    const x = this.outShapePorts(shapes);
    const dim = x[1];
    const ctx = int(shapes[1][1]);
    headsOf(this, dim);
    const kBias = this.pBool('k_bias', true);
    this.pFloat('eps', 1e-5);
    // LayerNorm, q from the tokens, k (no bias in Whisper) and v from the context, the out projection
    return { params: 2 * dim + linearParams(dim, dim) + linearParams(ctx, dim, kBias) + linearParams(ctx, dim) + linearParams(dim, dim) };
  }
}
register('CrossAttentionBlock', CrossAttentionBlockNode, {
  category: 'attention',
  label: 'Cross-attention block',
  ports: ['tokens', 'context'],
});

const GELU_KINDS = ['gelu', 'gelu_tanh', 'quick_gelu', 'silu'] as const;

/** x + fc2(act(fc1(LayerNorm(x)))) on the last axis. */
class MLPBlockNode extends GenNode {
  outShape(inShape: Shape | null): Shape {
    const sh = this.requireShape(inShape);
    this.choiceOf('activation', 'gelu', GELU_KINDS);
    return sh;
  }

  build(inShape: Shape | null): Built {
    const sh = this.outShape(inShape);
    if (!sh.length) throw new PyError('IndexError', 'tuple index out of range');
    const dim = int(sh[sh.length - 1]);
    const hidden = this.intAtLeast('hidden', 2048);
    this.pStr('activation', 'gelu');
    this.pFloat('eps', 1e-5);
    return { params: 2 * dim + linearParams(dim, hidden) + linearParams(hidden, dim) };
  }
}
register('MLPBlock', MLPBlockNode, { category: 'attention', label: 'MLP block' });

// --------------------------------------------------------------------------- //
// Small generic layers
// --------------------------------------------------------------------------- //
/** (A, B) -> (B, A). */
class TransposeNode extends GenNode {
  outShape(inShape: Shape | null): Shape {
    const [a, b] = this.requireShape(inShape, 2, '(A, B)');
    return [int(b), int(a)];
  }

  build(inShape: Shape | null): Built {
    this.outShape(inShape);
    return { params: 0 };
  }
}
register('Transpose', TransposeNode, { category: 'shape', label: 'Transpose' });

/** Keeps tokens start … start + length (length 0 = to the end). */
class SliceTokensNode extends GenNode {
  outShape(inShape: Shape | null): Shape {
    const sh = this.requireShape(inShape);
    const start = this.intAtLeast('start', 0, 0);
    const length = this.intAtLeast('length', 0, 0);
    if (!sh.length) throw new PyError('IndexError', 'tuple index out of range');
    const n = int(sh[0]);
    const end = length ? start + length : n;
    if (start >= n || end > n) {
      const first = Math.min(start, n - 1);
      this.bad(tr('tokens {start}…{v} do not fit in a sequence of {n}', { start, v: end - 1, n }), {
        hint: tr('Pick a start and a length inside the sequence.'),
        code: 'param_range',
        param: 'start',
        fixes: [
          fx.fix(
            tr('Take tokens {min}…{v}', { min: first, v: n - 1 }),
            fx.opSetParam(this.id, 'start', first),
            fx.opSetParam(this.id, 'length', 0),
          ),
        ],
      });
    }
    return [end - start, ...sh.slice(1).map((d) => int(d))];
  }

  build(inShape: Shape | null): Built {
    this.outShape(inShape);
    this.intAtLeast('start', 0, 0);
    this.intAtLeast('length', 0, 0);
    return { params: 0 };
  }
}
register('SliceTokens', SliceTokensNode, { category: 'sequence', label: 'Slice tokens' });

const convLen = (n: number, k: number, s: number, p: number): number => floordiv(n + 2 * p - k, s) + 1;

/** gen.py's _ConvND: Conv1d over (C, L), Conv3d over (C, D, H, W). */
abstract class ConvNDNode extends GenNode {
  abstract readonly ndim: number;

  what(): string {
    return this.ndim === 1 ? N_('(C, L): channels × time') : N_('(C, D, H, W): channels × depth × height × width');
  }

  outShape(inShape: Shape | null): Shape {
    const sh = this.requireShape(inShape, this.ndim + 1, this.what());
    const k = this.intAtLeast('kernel_size', 3);
    const s = this.intAtLeast('stride', 1);
    const p = this.intAtLeast('padding', 1, 0);
    const sizes = sh.slice(1).map((n) => convLen(int(n), k, s, p));
    if (Math.min(...sizes) < 1) {
      const fit = Math.min(...sh.slice(1).map((n) => int(n))) + 2 * p;
      const half = floordiv(k, 2);
      this.bad(tr('a {k}-wide kernel does not fit in {fmt}', { k, fmt: fmtDims(sh.slice(1)) }), {
        hint: tr('Use a smaller kernel or more padding.'),
        code: 'too_small',
        param: 'kernel_size',
        fixes: [
          fx.setParam(this.id, 'padding', half, tr('Add padding {v}', { v: half })),
          ...(fit >= 1 ? [fx.setParam(this.id, 'kernel_size', fit, tr('Use a {v}-wide kernel', { v: fit }))] : []),
        ],
      });
    }
    return [this.intAtLeast('out_channels', 64), ...sizes];
  }

  build(inShape: Shape | null): Built {
    this.outShape(inShape);
    const cin = int(inShape![0]);
    const out = this.intAtLeast('out_channels', 64);
    const k = this.intAtLeast('kernel_size', 3);
    this.intAtLeast('stride', 1);
    this.intAtLeast('padding', 1, 0);
    const kernel = Array<number>(this.ndim).fill(k);
    torchDims([out, cin, ...kernel]);
    return { params: out * cin * kernel.reduce((a, b) => a * b, 1) + out };
  }
}

class Conv1dNode extends ConvNDNode {
  readonly ndim = 1;
}
register('Conv1d', Conv1dNode, { category: 'conv', label: 'Conv1d' });

class Conv3dNode extends ConvNDNode {
  readonly ndim = 3;
}
register('Conv3d', Conv3dNode, { category: 'conv', label: 'Conv3d' });

/** (C, H, W) -> (C, H·s, W·s), nearest or bilinear. */
class UpsampleNode extends GenNode {
  outShape(inShape: Shape | null): Shape {
    const [c, h, w] = this.requireShape(inShape, 3, N_('(C, H, W): a feature map'));
    const s = this.intAtLeast('scale', 2);
    this.choiceOf('mode', 'nearest', ['nearest', 'bilinear']);
    return [int(c), int(h) * s, int(w) * s];
  }

  build(inShape: Shape | null): Built {
    this.outShape(inShape);
    this.intAtLeast('scale', 2);
    this.pStr('mode', 'nearest');
    return { params: 0 };
  }
}
register('Upsample', UpsampleNode, { category: 'conv', label: 'Upsample' });

/** x · sigmoid(x). Shape-preserving. */
class SiLUNode extends GenNode {
  outShape(inShape: Shape | null): Shape {
    return this.requireShape(inShape);
  }

  build(_inShape: Shape | null): Built {
    return { params: 0 };
  }
}
register('SiLU', SiLUNode, { category: 'activation', label: 'SiLU' });
