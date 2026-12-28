/**
 * Stage 36.2 — the rarer generative layers (mlconstructor/layers/gen.py, from TimestepEmbedding to TriplaneSample;
 * their weights counted as mlconstructor/gen_modules.py makes them): the diffusion parts — timestep embedding,
 * adaptive norm, the DiT and FLUX blocks, Stable Diffusion's U-Net and VAE, adding noise and predicting the clean
 * latent, a VAE's sampling step — and the triplane parts of a 3-D generator (TripoSR).
 *
 * build() makes no module: it runs the same checks and counts the weights the module would hold (its buffers —
 * the noise schedule — are not weights).
 */
import * as fx from '../fx';
import { N_, tr } from '../i18n';
import { PyError, floordiv, int, mod, prod } from '../py';
import type { Shape } from '../shapes';
import { linearParams, torchDims, type Built } from './base';
import { GenNode, PortedNode, fmtDims, headsOf } from './gen-base';
import { register } from './registry';

// --------------------------------------------------------------------------- //
// The weights of gen_modules' blocks (sum of p.numel() over module.parameters())
// --------------------------------------------------------------------------- //
/** nn.Conv2d(inCh, outCh, k): a k×k kernel per channel pair and a bias. */
function conv2d(inCh: number, outCh: number, k: number): number {
  torchDims([outCh, inCh, k, k]);
  return outCh * inCh * k * k + outCh;
}

/** nn.GroupNorm / nn.LayerNorm over ch numbers: a scale and a shift each. */
const norm = (ch: number): number => 2 * ch;

/** TimestepEmbedding(dim, freq_dim): Linear(freq_dim, dim) - SiLU - Linear(dim, dim). */
const timestepParams = (dim: number, freqDim: number): number => linearParams(freqDim, dim) + linearParams(dim, dim);

/** ResnetBlock2D(in, out, temb): two GroupNorm - 3×3 convolutions, the timestep's Linear, a 1×1 shortcut. */
function resnetParams(inCh: number, outCh: number, temb: number): number {
  let n = norm(inCh) + conv2d(inCh, outCh, 3);
  if (temb) n += linearParams(temb, outCh);
  n += norm(outCh) + conv2d(outCh, outCh, 3);
  if (inCh !== outCh) n += conv2d(inCh, outCh, 1);
  return n;
}

/** Attention(dim, heads, head_dim, context_dim): q, k, v without a bias, the output with one. */
function attentionParams(dim: number, heads: number, headDim: number, contextDim = 0): number {
  const inner = heads * headDim;
  const ctx = contextDim || dim;
  return linearParams(dim, inner, false) + linearParams(ctx, inner, false) + linearParams(ctx, inner, false) + linearParams(inner, dim);
}

/** BasicTransformerBlock(dim, heads, head_dim, context_dim): self-attention, cross-attention, GEGLU (×4). */
function basicBlockParams(dim: number, heads: number, headDim: number, contextDim: number): number {
  const ff = 4;
  return (
    norm(dim) +
    attentionParams(dim, heads, headDim) +
    norm(dim) +
    attentionParams(dim, heads, headDim, contextDim) +
    norm(dim) +
    linearParams(dim, 2 * ff * dim) +
    linearParams(ff * dim, dim)
  );
}

/** Transformer2D(ch, heads, context_dim): GroupNorm, 1×1 in, one transformer block, 1×1 out. */
function transformer2dParams(ch: number, heads: number, contextDim: number): number {
  return norm(ch) + conv2d(ch, ch, 1) + basicBlockParams(ch, heads, floordiv(ch, heads), contextDim) + conv2d(ch, ch, 1);
}

/** VAEAttention(ch): a GroupNorm and four Linear(ch, ch). */
const vaeAttentionParams = (ch: number): number => norm(ch) + 4 * linearParams(ch, ch);

interface UNetGeom {
  in_channels: number;
  out_channels: number;
  block_channels: number[];
  layers_per_block: number;
  attention_levels: number[];
  heads: number;
  context_dim: number;
  groups: number;
  class_dim: number;
}

/** UNet2DCondition: the levels down (with their skips), the middle, the levels up. */
function unetParams(g: UNetGeom): number {
  const chans = g.block_channels;
  const [c0, n, lpb] = [chans[0], chans.length, g.layers_per_block];
  const tdim = 4 * c0;
  let p = timestepParams(tdim, c0);
  if (g.class_dim) p += linearParams(g.class_dim, tdim);
  p += conv2d(g.in_channels, c0, 3);
  const skips = [c0];
  let ch = c0;
  chans.forEach((out, i) => {
    for (let j = 0; j < lpb; j++) p += resnetParams(j === 0 ? ch : out, out, tdim);
    if (g.attention_levels[i]) for (let j = 0; j < lpb; j++) p += transformer2dParams(out, g.heads, g.context_dim);
    ch = out;
    for (let j = 0; j < lpb; j++) skips.push(out);
    if (i < n - 1) {
      p += conv2d(out, out, 3);
      skips.push(out);
    }
  });
  p += resnetParams(ch, ch, tdim) + transformer2dParams(ch, g.heads, g.context_dim) + resnetParams(ch, ch, tdim);
  const rev = [...chans].reverse();
  const revAttn = [...g.attention_levels].reverse();
  rev.forEach((out, i) => {
    for (let j = 0; j < lpb + 1; j++) {
      p += resnetParams(ch + skips.pop()!, out, tdim);
      ch = out;
    }
    if (revAttn[i]) for (let j = 0; j < lpb + 1; j++) p += transformer2dParams(out, g.heads, g.context_dim);
    if (i < n - 1) p += conv2d(out, out, 3);
  });
  return p + norm(c0) + conv2d(c0, g.out_channels, 3);
}

/** VAEEncoder: levels of ResNet blocks that halve the size, an attention in the middle, the latent's moments. */
function vaeEncoderParams(inChannels: number, latent: number, chans: number[], lpb: number): number {
  let p = conv2d(inChannels, chans[0], 3);
  let ch = chans[0];
  chans.forEach((out, i) => {
    for (let j = 0; j < lpb; j++) p += resnetParams(j === 0 ? ch : out, out, 0);
    ch = out;
    if (i < chans.length - 1) p += conv2d(out, out, 3);
  });
  p += resnetParams(ch, ch, 0) + vaeAttentionParams(ch) + resnetParams(ch, ch, 0);
  return p + norm(ch) + conv2d(ch, 2 * latent, 3) + conv2d(2 * latent, 2 * latent, 1);
}

/** VAEDecoder: an attention in the middle, then levels of ResNet blocks that double the size. */
function vaeDecoderParams(outChannels: number, latent: number, chans: number[], lpb: number): number {
  const rev = [...chans].reverse();
  let ch = rev[0];
  let p = conv2d(latent, latent, 1) + conv2d(latent, ch, 3);
  p += resnetParams(ch, ch, 0) + vaeAttentionParams(ch) + resnetParams(ch, ch, 0);
  rev.forEach((out, i) => {
    for (let j = 0; j < lpb + 1; j++) p += resnetParams(j === 0 ? ch : out, out, 0);
    ch = out;
    if (i < rev.length - 1) p += conv2d(out, out, 3);
  });
  return p + norm(ch) + conv2d(ch, outChannels, 3);
}

// --------------------------------------------------------------------------- //
// Small helpers
// --------------------------------------------------------------------------- //
/** Python's tuple == tuple for two shapes. */
function sameDims(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((d, i) => d === b[i]);
}

/** math.gcd of two whole numbers. */
function gcd(a: number, b: number): number {
  [a, b] = [Math.abs(a), Math.abs(b)];
  while (b) [a, b] = [b, a % b];
  return a;
}

/** Python's round() of a float to a whole number (an exact half goes to the even neighbour). */
function pyRound(x: number): number {
  const r = Math.round(x);
  return r - x === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

// --------------------------------------------------------------------------- //
// Diffusion: timesteps, conditions, DiT / FLUX blocks, the U-Net and the VAE
// --------------------------------------------------------------------------- //
class TimestepEmbeddingNode extends GenNode {
  outShape(inShape: Shape | null): Shape {
    const sh = this.requireShape(inShape);
    if (prod(sh.map((d) => int(d))) !== 1)
      this.bad(tr('it takes one number per example — the timestep, Input [1] — got {sh}', { sh: fmtDims(sh) }));
    return [this.intAtLeast('dim', 256)];
  }
  build(inShape: Shape | null): Built {
    const [dim] = this.outShape(inShape);
    const freqDim = this.intAtLeast('freq_dim', 256, 2);
    this.pFloat('time_factor', 1.0);
    return { params: timestepParams(dim, freqDim) };
  }
}
register('TimestepEmbedding', TimestepEmbeddingNode, { category: 'diffusion', label: 'Timestep embedding' });

class AdaLayerNormNode extends PortedNode {
  override checkPort(index: number, shape: Shape): Shape {
    if (index === 1) return this.rankOf(1, shape, 1, tr('a vector (the condition)'));
    if (!shape.length) this.bad(tr('its input “tokens” is empty'));
    if (shape.length > 2)
      // Stage 39: a picture C×H×W would not line up with the shift and the scale
      this.bad(
        tr('its input “{port}” must be {what}, got {shape}', {
          port: this.inputPorts()[0],
          what: tr('a vector (D) or a sequence of tokens (L, D)'),
          shape: fmtDims(shape),
        }),
        { code: 'wrong_rank' },
      );
    return shape.map((d) => int(d));
  }
  override outShapePorts(shapes: Shape[]): Shape {
    return this.checkPort(0, shapes[0]);
  }
  override buildPorts(shapes: Shape[]): Built {
    const x = this.checkPort(0, shapes[0]);
    const c = this.checkPort(1, shapes[1]);
    this.pFloat('eps', 1e-6);
    return { params: linearParams(c[0], 2 * x[x.length - 1]) };
  }
}
register('AdaLayerNorm', AdaLayerNormNode, { category: 'diffusion', label: 'Adaptive LayerNorm', ports: ['tokens', 'condition'] });

/** _CondBlock: a transformer block over (L, D) tokens steered by a condition vector. */
abstract class CondBlockNode extends PortedNode {
  override checkPort(index: number, shape: Shape): Shape {
    if (index === 1) return this.rankOf(1, shape, 1, tr('a vector (the condition: timestep, class, text)'));
    return this.rankOf(0, shape, 2, tr('a sequence of tokens (L, D)'));
  }
}

class DiTBlockNode extends CondBlockNode {
  override outShapePorts(shapes: Shape[]): Shape {
    const [x] = shapes.map((s, i) => this.checkPort(i, s));
    headsOf(this, x[1]);
    return x;
  }
  override buildPorts(shapes: Shape[]): Built {
    const x = this.outShapePorts(shapes);
    const [dim, condDim] = [x[1], int(shapes[1][0])];
    headsOf(this, dim);
    const mlpRatio = this.pFloat('mlp_ratio', 4.0);
    this.pFloat('eps', 1e-6);
    const hidden = int(dim * mlpRatio);
    return {
      params:
        linearParams(dim, 3 * dim) + // qkv
        linearParams(dim, dim) + // proj
        linearParams(dim, hidden) + // fc1
        linearParams(hidden, dim) + // fc2
        linearParams(condDim, 6 * dim), // adaLN
    };
  }
}
register('DiTBlock', DiTBlockNode, { category: 'diffusion', label: 'DiT block', ports: ['tokens', 'condition'] });

interface FluxGeom {
  dim: number;
  cond_dim: number;
  heads: number;
  head_dim: number;
  txt_len: number;
  mlp_ratio: number;
  axes_dims: number[];
  theta: number;
}

/** _FluxNode: what FLUX's two block kinds share. */
abstract class FluxNode extends CondBlockNode {
  geom(shapes: Shape[]): FluxGeom {
    const [x, c] = shapes.map((s, i) => this.checkPort(i, s));
    const heads = this.intAtLeast('heads', 24);
    const headDim = this.intAtLeast('head_dim', 128, 2);
    const txtLen = this.intAtLeast('txt_len', 512, 0);
    const axes = this.intList('axes', [16, 56, 56]);
    if (axes.reduce((a, b) => a + b, 0) !== headDim || axes.some((a) => mod(a, 2) || a < 2))
      this.fail(tr('the rotary axes {axes} must be even and add up to the head size {head_dim}', { axes, head_dim: headDim }), {
        hint: tr('E.g. 16, 56, 56 for heads of 128.'),
      });
    if (txtLen >= x[0])
      this.bad(tr('the sequence has {x} tokens, not more than its {txt_len} text tokens', { x: x[0], txt_len: txtLen }), {
        hint: tr('Join the text and the image tokens first (Concat), and set the number of text tokens.'),
      });
    return {
      dim: x[1],
      cond_dim: c[0],
      heads,
      head_dim: headDim,
      txt_len: txtLen,
      mlp_ratio: this.pFloat('mlp_ratio', 4.0),
      axes_dims: axes,
      theta: this.pFloat('theta', 10000.0),
    };
  }
  override outShapePorts(shapes: Shape[]): Shape {
    this.geom(shapes);
    return shapes[0].map((d) => int(d));
  }
  override portExamples(index: number): Shape[] {
    if (index === 0) return [[this.intAtLeast('txt_len', 512, 0) + 16, 64]]; // the text, then a 4×4 image
    return [];
  }
}

class DoubleStreamBlockNode extends FluxNode {
  override buildPorts(shapes: Shape[]): Built {
    const g = this.geom(shapes);
    const inner = g.heads * g.head_dim;
    const hidden = int(g.dim * g.mlp_ratio);
    let params = 0;
    for (let s = 0; s < 2; s++) // the image's weights, then the text's
      params +=
        linearParams(g.cond_dim, 6 * g.dim) + // mod
        linearParams(g.dim, 3 * inner) + // qkv
        2 * g.head_dim + // q_norm, k_norm (RMSNorm)
        linearParams(inner, g.dim) + // proj
        linearParams(g.dim, hidden) + // fc1
        linearParams(hidden, g.dim); // fc2
    return { params };
  }
}
register('DoubleStreamBlock', DoubleStreamBlockNode, {
  category: 'diffusion',
  label: 'Double-stream block (FLUX)',
  ports: ['tokens', 'condition'],
});

class SingleStreamBlockNode extends FluxNode {
  override buildPorts(shapes: Shape[]): Built {
    const g = this.geom(shapes);
    const inner = g.heads * g.head_dim;
    const hidden = int(g.dim * g.mlp_ratio);
    return {
      params:
        linearParams(g.cond_dim, 3 * g.dim) + // modulation
        linearParams(g.dim, 3 * inner + hidden) + // linear1
        linearParams(inner + hidden, g.dim) + // linear2
        2 * g.head_dim, // q_norm, k_norm (RMSNorm)
    };
  }
}
register('SingleStreamBlock', SingleStreamBlockNode, {
  category: 'diffusion',
  label: 'Single-stream block (FLUX)',
  ports: ['tokens', 'condition'],
});

/** _levels: every level's channels, each a multiple of the norm groups. */
function levelsOf(node: GenNode, name: string, def: readonly number[], groups: number): number[] {
  const chans = node.intList(name, def);
  for (const ch of chans) {
    if (ch < 1 || mod(ch, groups)) {
      const positive = chans.filter((c) => c >= 1);
      node.fail(tr("every level's channels must divide by the {groups} norm groups, got {chans}", { groups, chans }), {
        hint: tr('Use multiples of the group count (e.g. 32: 128, 256, 512).'),
        code: 'not_divisible',
        param: 'groups',
        fixes: fx.divisorFixes(node, 'groups', positive.length ? Math.min(...positive) : 1, groups, [
          'channel',
          N_(' a group at the narrowest level'),
        ]),
      });
    }
  }
  return chans;
}

class UNet2DNode extends PortedNode {
  override checkPort(index: number, shape: Shape): Shape {
    if (index === 0) return this.rankOf(0, shape, 3, tr('a latent image (C, H, W)'));
    if (index === 1) return this.oneNumber(1, shape);
    if (shape.length === 1) return shape.map((d) => int(d)); // one vector: a class, added to the timestep's embedding too
    return this.rankOf(2, shape, 2, tr('a context (L, D) — the text from a text encoder — or one vector (a class)'));
  }
  geom(shapes: Shape[]): UNetGeom {
    const [lat, , txt] = shapes.map((s, i) => this.checkPort(i, s));
    const groups = this.intAtLeast('groups', 32);
    const chans = levelsOf(this, 'block_channels', [320, 640, 1280, 1280], groups);
    const attn = this.intList('attention_levels', [1, 1, 1, 0]);
    if (attn.length !== chans.length) {
      const even = [...attn, ...new Array<number>(chans.length).fill(attn.length ? attn[attn.length - 1] : 0)].slice(0, chans.length);
      this.fail(tr('{levels} levels but {flags} cross-attention flags', { levels: chans.length, flags: attn.length }), {
        hint: tr('Give one 0/1 flag per level.'),
        param: 'attention_levels',
        fixes: [fx.setParam(this.id, 'attention_levels', even, tr('Use one flag per level: {v}', { v: even.map(String).join(', ') }))],
      });
    }
    const heads = this.intAtLeast('heads', 8);
    for (const ch of chans) {
      if (mod(ch, heads)) {
        let common = chans[0];
        for (const other of chans.slice(1)) common = gcd(common, other);
        this.fail(tr('channels {ch} do not split into {heads} heads', { ch, heads }), {
          hint: tr('Use a head count that divides every level.'),
          code: 'not_divisible',
          param: 'heads',
          fixes: fx.divisorFixes(this, 'heads', common, heads, ['channel', N_(' a head at the narrowest level')]),
        });
      }
    }
    const factor = 2 ** (chans.length - 1);
    if (mod(lat[1], factor) || mod(lat[2], factor))
      this.bad(
        tr('the latent {lat}×{lat2} must divide by {factor} (it is halved {v} times)', { lat: lat[1], lat2: lat[2], factor, v: chans.length - 1 }),
        { hint: tr('Use a latent size that is a multiple of that, or fewer levels.') },
      );
    return {
      in_channels: lat[0],
      out_channels: this.intAtLeast('out_channels', 4),
      block_channels: chans,
      layers_per_block: this.intAtLeast('layers_per_block', 2),
      attention_levels: attn.map((a) => (a ? 1 : 0)),
      heads,
      context_dim: txt[txt.length - 1],
      groups,
      class_dim: txt.length === 1 ? txt[0] : 0,
    };
  }
  override outShapePorts(shapes: Shape[]): Shape {
    const g = this.geom(shapes);
    return [g.out_channels, int(shapes[0][1]), int(shapes[0][2])];
  }
  override buildPorts(shapes: Shape[]): Built {
    return { params: unetParams(this.geom(shapes)) };
  }
}
register('UNet2D', UNet2DNode, { category: 'diffusion', label: 'U-Net (Stable Diffusion)', ports: ['latent', 'timestep', 'context'] });

abstract class VAENode extends GenNode {
  chans(): number[] {
    return levelsOf(this, 'block_channels', [128, 256, 512, 512], this.intAtLeast('groups', 32));
  }
}

class VAEEncoderNode extends VAENode {
  override nearShapes(shape: Shape): Shape[] {
    if (shape.length !== 2 && shape.length !== 3) return [];
    const f = 2 ** (this.chans().length - 1); // a 28×28 picture stretched to 32×32: it can be halved three times
    const [c, h, w] = shape.length === 2 ? [1, ...shape] : shape;
    return [[int(c), Math.ceil(h / f) * f, Math.ceil(w / f) * f]];
  }
  outShape(inShape: Shape | null): Shape {
    const [, h, w] = this.requireShape(inShape, 3, N_('(C, H, W): an image'));
    const factor = 2 ** (this.chans().length - 1);
    if (mod(h, factor) || mod(w, factor))
      this.bad(tr('the image {h}×{w} must divide by {factor} (it is halved {v} times)', { h, w, factor, v: this.chans().length - 1 }));
    return [this.intAtLeast('latent_channels', 4), floordiv(h, factor), floordiv(w, factor)];
  }
  build(inShape: Shape | null): Built {
    this.outShape(inShape);
    const inChannels = int(inShape![0]);
    const latent = this.intAtLeast('latent_channels', 4);
    const chans = this.chans();
    const lpb = this.intAtLeast('layers_per_block', 2);
    this.intAtLeast('groups', 32);
    this.pFloat('scaling', 0.18215);
    return { params: vaeEncoderParams(inChannels, latent, chans, lpb) };
  }
}
register('VAEEncoder', VAEEncoderNode, { category: 'diffusion', label: 'VAE encoder' });

class VAEDecoderNode extends VAENode {
  outShape(inShape: Shape | null): Shape {
    const [, h, w] = this.requireShape(inShape, 3, N_('(C, h, w): a latent'));
    const factor = 2 ** (this.chans().length - 1);
    return [this.intAtLeast('out_channels', 3), h * factor, w * factor];
  }
  build(inShape: Shape | null): Built {
    this.outShape(inShape);
    const outChannels = this.intAtLeast('out_channels', 3);
    const latent = int(inShape![0]);
    const chans = this.chans();
    const lpb = this.intAtLeast('layers_per_block', 2);
    this.intAtLeast('groups', 32);
    this.pFloat('scaling', 0.18215);
    return { params: vaeDecoderParams(outChannels, latent, chans, lpb) };
  }
}
register('VAEDecoder', VAEDecoderNode, { category: 'diffusion', label: 'VAE decoder' });

/** _NoiseNode: AddNoise and PredictClean — a latent, the noise and a timestep; no weights. */
abstract class NoiseNode extends PortedNode {
  override checkPort(index: number, shape: Shape): Shape {
    if (index === 2) return this.oneNumber(2, shape);
    if (!shape.length) this.bad(tr('its input “{port}” is empty', { port: this.inputPorts()[index] }));
    return shape.map((d) => int(d));
  }
  override outShapePorts(shapes: Shape[]): Shape {
    const [a, b] = shapes.map((s, i) => this.checkPort(i, s));
    if (!sameDims(a, b)) this.bad(tr("the noise ({b}) must have the latent's shape ({a})", { b: fmtDims(b), a: fmtDims(a) }));
    return a;
  }
  override buildPorts(shapes: Shape[]): Built {
    this.outShapePorts(shapes);
    this.intAtLeast('steps', 1000);
    this.pFloat('beta_start', 0.00085);
    this.pFloat('beta_end', 0.012);
    this.choiceOf('schedule', 'scaled_linear', ['scaled_linear', 'linear']);
    return { params: 0 };
  }
}
register('AddNoise', class extends NoiseNode {}, { category: 'diffusion', label: 'Add noise', ports: ['clean latent', 'noise', 'timestep'] });
register('PredictClean', class extends NoiseNode {}, {
  category: 'diffusion',
  label: 'Predict the clean latent',
  ports: ['noisy latent', 'predicted noise', 'timestep'],
});

class ReparameterizeNode extends GenNode {
  override nearShapes(shape: Shape): Shape[] {
    return shape.length ? [[int(shape[0]) + mod(int(shape[0]), 2), ...shape.slice(1).map((d) => int(d))]] : [];
  }
  outShape(inShape: Shape | null): Shape {
    const sh = this.requireShape(inShape);
    if (!sh.length) throw new PyError('IndexError', 'tuple index out of range');
    if (mod(int(sh[0]), 2))
      this.bad(tr('its first axis ({sh}) must be even: half a mean, half a log-variance', { sh: sh[0] }), {
        hint: tr('Give the layer before it twice the code size (e.g. a Linear of 32 for a code of 16).'),
      });
    return [floordiv(int(sh[0]), 2), ...sh.slice(1).map((d) => int(d))];
  }
  build(inShape: Shape | null): Built {
    this.outShape(inShape);
    this.pFloat('kl_weight', 1.0);
    return { params: 0 };
  }
}
register('Reparameterize', ReparameterizeNode, { category: 'diffusion', label: 'VAE sampling' });

// --------------------------------------------------------------------------- //
// 3-D: TripoSR's triplane
// --------------------------------------------------------------------------- //
class TriplaneTokensNode extends GenNode {
  outShape(inShape: Shape | null): Shape {
    this.requireShape(inShape);
    const size = this.intAtLeast('size', 32);
    return [3 * size * size, this.intAtLeast('channels', 1024)];
  }
  build(inShape: Shape | null): Built {
    this.outShape(inShape);
    const size = this.intAtLeast('size', 32);
    const channels = this.intAtLeast('channels', 1024);
    return { params: 3 * channels * size * size };
  }
}
register('TriplaneTokens', TriplaneTokensNode, { category: '3d', label: 'Triplane tokens' });

class TriplaneTransformerNode extends PortedNode {
  override checkPort(index: number, shape: Shape): Shape {
    return this.rankOf(index, shape, 2, tr('a sequence of tokens (L, D)'));
  }
  geom(shapes: Shape[]) {
    const [x, ctx] = shapes.map((s, i) => this.checkPort(i, s));
    const groups = this.intAtLeast('groups', 32);
    if (mod(x[1], groups))
      this.fail(tr('token size {x} does not divide by the {groups} norm groups', { x: x[1], groups }), {
        code: 'not_divisible',
        param: 'groups',
        fixes: fx.divisorFixes(this, 'groups', x[1], groups, ['number', N_(' a group')]),
      });
    return {
      dim: x[1],
      context_dim: ctx[1],
      layers: this.intAtLeast('layers', 16),
      heads: this.intAtLeast('heads', 16),
      head_dim: this.intAtLeast('head_dim', 64),
      groups,
    };
  }
  override outShapePorts(shapes: Shape[]): Shape {
    this.geom(shapes);
    return shapes[0].map((d) => int(d));
  }
  override buildPorts(shapes: Shape[]): Built {
    const g = this.geom(shapes);
    const inner = g.heads * g.head_dim;
    let params = norm(g.dim) + linearParams(g.dim, inner);
    for (let i = 0; i < g.layers; i++) params += basicBlockParams(inner, g.heads, g.head_dim, g.context_dim);
    return { params: params + linearParams(inner, g.dim) };
  }
}
register('TriplaneTransformer', TriplaneTransformerNode, { category: '3d', label: 'Triplane transformer', ports: ['triplane', 'image'] });

class TriplaneUpsampleNode extends GenNode {
  outShape(inShape: Shape | null): Shape {
    const [n] = this.requireShape(inShape, 2, N_('(3·s·s, C): triplane tokens'));
    const s = mod(n, 3) === 0 ? pyRound(Math.sqrt(floordiv(n, 3))) : 0;
    if (!s || 3 * s * s !== n) this.bad(tr('{n} tokens are not three square planes', { n }));
    return [3, this.intAtLeast('out_channels', 40), 2 * s, 2 * s];
  }
  build(inShape: Shape | null): Built {
    this.outShape(inShape);
    const inChannels = int(inShape![1]);
    const outChannels = this.intAtLeast('out_channels', 40);
    torchDims([inChannels, outChannels, 2, 2]); // ConvTranspose2d(in, out, 2, stride=2)
    return { params: inChannels * outChannels * 4 + outChannels };
  }
}
register('TriplaneUpsample', TriplaneUpsampleNode, { category: '3d', label: 'Triplane upsample' });

class TriplaneSampleNode extends PortedNode {
  override checkPort(index: number, shape: Shape): Shape {
    if (index === 0) {
      const sh = this.rankOf(0, shape, 4, tr('three feature planes (3, C, H, W)'));
      if (sh[0] !== 3) this.bad(tr('its input “triplane” must hold 3 planes, got {n}', { n: sh[0] }));
      return sh;
    }
    const sh = this.rankOf(1, shape, 2, tr('points (N, 3)'));
    if (sh[1] !== 3) this.bad(tr('each point needs 3 coordinates (x, y, z), got {sh}', { sh: sh[1] }));
    return sh;
  }
  override outShapePorts(shapes: Shape[]): Shape {
    const [planes, pts] = shapes.map((s, i) => this.checkPort(i, s));
    return [pts[0], 3 * planes[1]];
  }
  override buildPorts(shapes: Shape[]): Built {
    this.outShapePorts(shapes);
    this.pFloat('radius', 0.87);
    return { params: 0 };
  }
}
register('TriplaneSample', TriplaneSampleNode, { category: '3d', label: 'Triplane sample', ports: ['triplane', 'points'] });
