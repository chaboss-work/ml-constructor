/**
 * Stage 36.2 — the layers of today's large language models (mlconstructor/layers/llm.py; the weights as
 * mlconstructor/llm_modules.py makes them).
 */
import * as fx from '../fx';
import { N_, plural, tr } from '../i18n';
import { floordiv, mod, repr } from '../py';
import { ShapeError, type Fix, type Shape } from '../shapes';
import { LayerNode, linearParams, torchDims, type Built } from './base';
import { register } from './registry';

/** 'layers__inner0' -> "layer 1 of the block 'layers'"; a plain id stays quoted. */
export function where(nodeId: string): string {
  const at = nodeId.lastIndexOf('__inner');
  if (at >= 0) {
    const rest = nodeId.slice(at + '__inner'.length);
    if (/^\d+$/.test(rest)) return tr('layer {v} of the block {block!r}', { v: Number(rest) + 1, block: nodeId.slice(0, at) });
  }
  return repr(nodeId);
}

class RMSNormNode extends LayerNode {
  outShape(inShape: Shape | null): Shape {
    return this.requireShape(inShape);
  }
  build(inShape: Shape | null): Built {
    const sh = this.requireShape(inShape);
    this.pFloat('eps', 1e-6);
    const d = sh[sh.length - 1];
    torchDims([d]);
    return { params: d };
  }
}
register('RMSNorm', RMSNormNode, { category: 'llm', label: 'RMSNorm' });

interface FailOpts {
  hint?: string | null;
  code?: string;
  param?: string | null;
  fixes?: Fix[] | null;
}

abstract class SeqNode extends LayerNode {
  dims(inShape: Shape | null): [number, number] {
    const [length, dim] = this.requireShape(inShape, 2, tr('(L, D): a sequence of token vectors'));
    return [length, dim];
  }
  outShape(inShape: Shape | null): Shape {
    return this.dims(inShape);
  }
  fail(msg: string, o: FailOpts = {}): never {
    throw new ShapeError(tr('{label} ({where}): {msg}', { label: tr(this.label), where: where(this.id), msg }), {
      node_id: this.id,
      hint: o.hint ?? null,
      settings: true,
      code: o.code ?? 'settings_conflict',
      param: o.param ?? null,
      fixes: o.fixes ?? null,
    });
  }
}

interface GqaGeom {
  dim: number;
  heads: number;
  kv: number;
  headDim: number;
  qkNorm: boolean;
  bias: boolean;
  postNorm: boolean;
}

class GQAttentionNode extends SeqNode {
  geom(inShape: Shape | null): GqaGeom {
    const [, dim] = this.dims(inShape);
    const heads = this.pInt('heads', 4);
    const kv = this.pInt('kv_heads', 2);
    const headDim = this.pInt('head_dim', 0) || (heads ? floordiv(dim, heads) : 0);
    if (heads < 1 || kv < 1)
      this.fail(tr('needs at least one query head and one key/value head'), {
        code: 'param_range',
        param: heads < 1 ? 'heads' : 'kv_heads',
        fixes: [
          fx.fix(tr('Use 4 query heads and 2 key/value heads'), fx.opSetParam(this.id, 'heads', 4), fx.opSetParam(this.id, 'kv_heads', 2)),
        ],
      });
    if (mod(heads, kv))
      this.fail(tr('{heads} query heads cannot be shared evenly by {kv} key/value heads', { heads, kv }), {
        hint: tr('Make the query heads a multiple of the key/value heads (e.g. 8 and 2).'),
        code: 'not_divisible',
        param: 'kv_heads',
        fixes: fx.divisorFixes(this, 'kv_heads', heads, kv, ['query head', N_(' per key/value head')]),
      });
    if (!this.pInt('head_dim', 0) && mod(dim, heads)) {
      const all = fx.divisorFixes(this, 'heads', dim, heads, ['number', N_(' per head')]);
      const even = all.filter((f) => mod(Number(f.ops[0]['value']), kv) === 0);
      const own = floordiv(dim, heads) + 1 + mod(floordiv(dim, heads) + 1, 2); // 27.12: or a head size of its own, the next even one up
      this.fail(tr('model size {dim} does not split into {heads} heads', { dim, heads }), {
        hint: tr('Set the head size explicitly, or pick a head count that divides the model size.'),
        code: 'not_divisible',
        param: 'heads',
        fixes: [...(even.length ? even : all), fx.setParam(this.id, 'head_dim', own, tr('Set the head size to {v}', { v: own }))],
      });
    }
    if (mod(headDim, 2))
      this.fail(tr('head size {head_dim} must be even (rotary positions rotate pairs)', { head_dim: headDim }), {
        hint: tr('Use an even head size.'),
        param: 'head_dim',
        fixes: [fx.setParam(this.id, 'head_dim', headDim + 1, tr('Set the head size to {v}', { v: headDim + 1 }))],
      });
    this.pFloat('rope_theta', 10000);
    this.pInt('sliding_window', 0);
    this.pFloat('eps', 1e-6);
    return {
      dim,
      heads,
      kv,
      headDim,
      qkNorm: this.pBool('qk_norm', false),
      bias: this.pBool('bias', false),
      postNorm: this.pBool('post_norm', false),
    };
  }
  override outShape(inShape: Shape | null): Shape {
    this.geom(inShape);
    return this.dims(inShape);
  }
  build(inShape: Shape | null): Built {
    const g = this.geom(inShape);
    const q = g.heads * g.headDim;
    const kvd = g.kv * g.headDim;
    const params =
      g.dim +
      linearParams(g.dim, q, g.bias) +
      2 * linearParams(g.dim, kvd, g.bias) +
      linearParams(q, g.dim, false) +
      (g.qkNorm ? 2 * g.headDim : 0) +
      (g.postNorm ? g.dim : 0);
    return { params };
  }
}
register('GQAttention', GQAttentionNode, { category: 'llm', label: 'Attention (GQA + RoPE)' });

class LatentAttentionNode extends SeqNode {
  geom(inShape: Shape | null) {
    const [, dim] = this.dims(inShape);
    const g = {
      dim,
      heads: this.pInt('heads', 4),
      q_lora_rank: this.pInt('q_lora_rank', 32),
      kv_lora_rank: this.pInt('kv_lora_rank', 16),
      qk_nope_dim: this.pInt('qk_nope_dim', 8),
      qk_rope_dim: this.pInt('qk_rope_dim', 8),
      v_dim: this.pInt('v_dim', 8),
    };
    this.pFloat('rope_theta', 10000);
    this.pBool('causal', true);
    this.pFloat('eps', 1e-6);
    if (mod(g.qk_rope_dim, 2))
      this.fail(tr('rotary head size {g} must be even', { g: g.qk_rope_dim }), {
        hint: tr('Use an even rotary head size.'),
        param: 'qk_rope_dim',
        fixes: [fx.setParam(this.id, 'qk_rope_dim', g.qk_rope_dim + 1)],
      });
    if (Math.min(g.heads, g.kv_lora_rank, g.qk_nope_dim, g.v_dim) < 1) {
      const low = (['heads', 'kv_lora_rank', 'qk_nope_dim', 'v_dim'] as const).filter((k) => g[k] < 1);
      this.fail(tr('heads, the key/value latent and the head sizes must all be at least 1'), {
        code: 'param_range',
        param: low[0],
        fixes: [fx.fix(tr('Set ') + low.join(', ') + tr(' to 1'), ...low.map((k) => fx.opSetParam(this.id, k, 1)))],
      });
    }
    return g;
  }
  override outShape(inShape: Shape | null): Shape {
    this.geom(inShape);
    return this.dims(inShape);
  }
  build(inShape: Shape | null): Built {
    const g = this.geom(inShape);
    const qk = g.qk_nope_dim + g.qk_rope_dim;
    let params = g.dim;
    if (g.q_lora_rank > 0) params += linearParams(g.dim, g.q_lora_rank, false) + g.q_lora_rank + linearParams(g.q_lora_rank, g.heads * qk, false);
    else params += linearParams(g.dim, g.heads * qk, false);
    params += linearParams(g.dim, g.kv_lora_rank + g.qk_rope_dim, false) + g.kv_lora_rank;
    params += linearParams(g.kv_lora_rank, g.heads * (g.qk_nope_dim + g.v_dim), false);
    params += linearParams(g.heads * g.v_dim, g.dim, false);
    return { params };
  }
}
register('LatentAttention', LatentAttentionNode, { category: 'llm', label: 'Latent attention (MLA)' });

class GatedMLPNode extends SeqNode {
  build(inShape: Shape | null): Built {
    const [, dim] = this.dims(inShape);
    const act = this.pStr('activation', 'silu');
    if (act !== 'silu' && act !== 'gelu')
      this.fail(tr("activation must be 'silu' or 'gelu', got {act!r}", { act }), {
        code: 'param_choice',
        param: 'activation',
        fixes: [fx.setParam(this.id, 'activation', 'silu'), fx.setParam(this.id, 'activation', 'gelu')],
      });
    const hidden = this.pInt('hidden', 128);
    const post = this.pBool('post_norm', false);
    this.pFloat('eps', 1e-6);
    return { params: dim + 3 * linearParams(dim, hidden, false) + (post ? dim : 0) };
  }
}
register('GatedMLP', GatedMLPNode, { category: 'llm', label: 'Gated MLP (SwiGLU)' });

class MoENode extends SeqNode {
  geom(inShape: Shape | null) {
    const [, dim] = this.dims(inShape);
    const g = {
      dim,
      experts: this.pInt('experts', 8),
      top_k: this.pInt('top_k', 2),
      expert_hidden: this.pInt('expert_hidden', 64),
      shared_experts: this.pInt('shared_experts', 0),
      router: this.pStr('router', 'softmax'),
      activation: '',
    };
    this.pBool('norm_topk', true);
    this.pFloat('scaling', 1.0);
    g.activation = this.pStr('activation', 'silu');
    this.pFloat('eps', 1e-6);
    if (!(g.top_k >= 1 && g.top_k <= g.experts)) {
      const k = Math.min(Math.max(g.top_k, 1), Math.max(g.experts, 1));
      this.fail(tr('each token goes to {g} experts, but there are {g2}', { g: g.top_k, g2: g.experts }), {
        hint: tr('Experts per token must be between 1 and the number of experts.'),
        code: 'param_range',
        param: 'top_k',
        fixes: [
          fx.setParam(this.id, 'top_k', k, tr('Send each token to {experts}', { experts: plural(k, 'expert') })),
          ...(g.top_k >= 1 ? [fx.setParam(this.id, 'experts', g.top_k, tr('Use {g} experts', { g: g.top_k }))] : []),
        ],
      });
    }
    if (g.router !== 'softmax' && g.router !== 'sigmoid')
      this.fail(tr("router must be 'softmax' or 'sigmoid', got {g!r}", { g: g.router }), {
        code: 'param_choice',
        param: 'router',
        fixes: [fx.setParam(this.id, 'router', 'softmax'), fx.setParam(this.id, 'router', 'sigmoid')],
      });
    if (g.activation !== 'silu' && g.activation !== 'gelu')
      this.fail(tr("activation must be 'silu' or 'gelu', got {g!r}", { g: g.activation }), {
        code: 'param_choice',
        param: 'activation',
        fixes: [fx.setParam(this.id, 'activation', 'silu'), fx.setParam(this.id, 'activation', 'gelu')],
      });
    return g;
  }
  override outShape(inShape: Shape | null): Shape {
    this.geom(inShape);
    return this.dims(inShape);
  }
  build(inShape: Shape | null): Built {
    const g = this.geom(inShape);
    const expert = (hidden: number) => 3 * linearParams(g.dim, hidden, false);
    let params = g.dim + linearParams(g.dim, g.experts, false) + (g.router === 'sigmoid' ? g.experts : 0);
    params += g.experts * expert(g.expert_hidden);
    if (g.shared_experts) params += expert(g.expert_hidden * g.shared_experts);
    return { params };
  }
}
register('MoE', MoENode, { category: 'llm', label: 'Mixture of experts (MoE)' });

export class LMHeadNode extends LayerNode {
  outShape(inShape: Shape | null): Shape {
    const sh = this.requireShape(inShape);
    return [...sh.slice(0, -1), this.pInt('vocab', 256)];
  }
  build(inShape: Shape | null): Built {
    const sh = this.requireShape(inShape);
    const dim = sh[sh.length - 1];
    const vocab = this.pInt('vocab', 256);
    this.pBool('tie_embedding', false);
    torchDims([vocab, dim]);
    return { params: vocab * dim, weight: [vocab, dim] };
  }
}
register('LMHead', LMHeadNode, { category: 'llm', label: 'LM head' });
