---
id: layer/LatentAttention
title: Latent attention (MLA) — DeepSeek's attention with a squeezed cache
summary: Attention in which the keys and values of all heads come from one short latent vector per token, while a separate rotary (RoPE) slice of each head carries the position, as in DeepSeek-V3.
group: layer/llm
order: 60
keywords: LatentAttention, MLA, multi-head latent attention, latent, DeepSeek, DeepSeek-V3, KV cache, key/value cache, RoPE, attention, латентное внимание, латент
---

## What it is

Latent attention (multi-head latent attention, MLA) is the attention of DeepSeek-V3. It does the same job as the [usual attention of a language model](layer/GQAttention): every token compares its query with the other tokens' keys and gathers their values. A token is a piece of text that the network keeps as a vector of D numbers.

The difference is where the keys and values come from. First every token is squeezed into a short vector, the latent. The latent is a small set of numbers from which the keys and values of all heads are later rebuilt. Models that generate text keep, for every past token, only the latent and a short position key (more on it below), not the full keys and values. That makes the memory for a long text much smaller.

The token's position is carried by a separate slice of every head, which gets the RoPE rotation, as in [GQAttention](layer/GQAttention#rope_theta). Its key is computed straight from the token and is one for all heads. The block normalizes its input with an [RMSNorm](layer/RMSNorm), adds its result to the input, and is causal by default: a token sees only itself and the tokens before it.

## Why you need it

- **DeepSeek-V3's attention layer.** The DeepSeek-V3 flagship in the [library](canvas/palette) is built on it: the pair "latent attention + [MoE](layer/MoE)", and in the first layers "latent attention + [GatedMLP](layer/GatedMLP)".
- **A small cache during generation.** DeepSeek-V3 keeps 512 + 64 = 576 numbers per token in every layer. The full keys and values of its 128 heads would take 128 · (128 + 64) + 128 · 128 = 40,960 numbers, 71 times as many.
- **A comparison with GQA.** [GQAttention](layer/GQAttention#kv_heads) shrinks the cache by sharing one key/value head between several query heads. MLA shrinks it another way: every head has keys and values of its own, but they are all rebuilt from one latent. Here you can build both and compare their sizes.

When to take something else:

- For Llama, Qwen, Mistral, Gemma and Phi, [GQAttention](layer/GQAttention): their attention is built that way.
- If you need a sliding window, a query/key norm or biases on the projections, GQAttention too: latent attention has none of these settings.

## How to use it

1. Find **Latent attention (MLA)** in the palette on the left, in the "Language model" family, or type "LatentAttention" into the search box. A click puts the layer on the canvas.
2. Draw a connection to it from an [Embedding](layer/Embedding) or from the previous block. A sequence (L, D) has to arrive.
3. Set the number of heads and the sizes. The defaults match the DeepSeek-V3 mini version in the library.
4. Press **Build**. The output stays (L, D), and the node shows its number of parameters.
5. A [GatedMLP](layer/GatedMLP) or a [MoE](layer/MoE) usually comes next.

In the right panel "Heads" and "Value head size" are under "Settings", and "Causal" under "Options". The latent sizes, the head slice sizes, "RoPE base" and "Norm epsilon" are folded into "Advanced".

### Heads (heads) {#heads}

How many attention heads. 4 by default, at least 1.

- Every head has its own queries, keys and values: there are no separate key/value heads as in GQA. Only the rotary key is shared by all heads.
- The token size D does not have to be divisible by the number of heads: the head sizes are set separately.
- The number of heads multiplies the projection sizes: queries H · (qk_nope_dim + qk_rope_dim), keys and values from the latent H · (qk_nope_dim + v_dim), output H · v_dim.

DeepSeek-V3 has 128 heads, the mini version 4.

### Query latent size (q_lora_rank) {#q_lora_rank}

How many numbers a query is squeezed into before it is expanded into the queries of all heads. 32 by default, at least 0.

- **Above 0:** the token goes through a squeeze D → q_lora_rank, an RMSNorm and an expansion q_lora_rank → H · (qk_nope_dim + qk_rope_dim).
- **0:** queries are not squeezed; one projection D → H · (qk_nope_dim + qk_rope_dim).
- It does not affect the cache: the queries of past tokens are not kept.
- Squeezing pays off when the latent is much smaller than both sides. In DeepSeek-V3 (1,536) it gives 48,760,320 weights instead of 176,160,768 without it. With the mini version's defaults it is the other way round: 4,128 weights instead of 4,096.

### Key/value latent size (kv_lora_rank) {#kv_lora_rank}

The length of the latent from which the keys and values of all heads are rebuilt. 16 by default, at least 1.

- Squeeze: D → kv_lora_rank (plus qk_rope_dim numbers for the rotary key). Expansion: kv_lora_rank → H · (qk_nope_dim + v_dim).
- This is what gets kept during generation: kv_lora_rank + qk_rope_dim numbers per token in every layer.
- All keys and values of all heads come from the latent through one matrix. So together they cannot carry more than kv_lora_rank independent numbers per token: a latent that is too small limits the attention.

DeepSeek-V3 uses 512, the mini version 16.

### Head size without rotation (qk_nope_dim) {#qk_nope_dim}

How many numbers are in the slice of the query and key that is not rotated. This slice compares tokens by content. 8 by default, at least 1.

- The keys of this slice are rebuilt from the latent, and every head has its own.
- The head size used for comparing is qk_nope_dim + qk_rope_dim, and the scores are divided by its square root.

DeepSeek-V3 uses 128.

### Rotary head size (qk_rope_dim) {#qk_rope_dim}

How many numbers are in the slice of the query and key that RoPE rotates and that carries the position. 8 by default, at least 2, even only: RoPE rotates numbers in pairs.

- Every head has its own queries for this slice, but the key is one for all heads and is computed straight from the token, not from the latent.
- It adds qk_rope_dim numbers to the cache per token.
- With an odd value the build stops with the error "rotary head size 7 must be even", and the editor offers "Set qk_rope_dim to 8".

DeepSeek-V3 uses 64.

### Value head size (v_dim) {#v_dim}

How many numbers are in every head's value. 8 by default, at least 1.

- The heads' outputs are joined into H · v_dim numbers, and the output projection maps them back to D.
- The values are rebuilt from the latent too and do not go into the cache separately.

DeepSeek-V3 uses 128.

### RoPE base (rope_theta) {#rope_theta}

The number θ that sets RoPE's rotation speeds. 10,000 by default, at least 1. It works like the [RoPE base of GQAttention](layer/GQAttention#rope_theta), but only for the rotary slice of the head. DeepSeek-V3 uses 10,000. It does not change the number of parameters.

### Causal (only earlier tokens) (causal) {#causal}

Whether a token sees the tokens after it. On by default: only itself and the tokens before it. As with [GQAttention](layer/GQAttention#causal), keep it on when the model learns to guess the next token at every position. It does not change the number of parameters.

### Norm epsilon (eps) {#eps}

A small number for all three RMSNorms of the block: the input one, the query latent one and the key/value latent one. 1e-6 by default, at least 0. See [RMSNorm](layer/RMSNorm#eps) for more.

## Limits

- **The input is a sequence (L, D).** An "auto" connection turns a vector into a sequence of one token and reads a picture (C, H, W) as a sequence of rows. If nothing fits, the build stops with the error "LatentAttention “…” reads a sequence (L steps × D numbers each) …, but receives …".
- **Sizes of at least 1.** If the number of heads, the key/value latent, the head size without rotation or the value head size is below 1, the build stops with the error "heads, the key/value latent and the head sizes must all be at least 1", and the editor offers to set them to 1.
- **An even rotary head size,** or RoPE cannot split it into pairs.
- **What it lacks compared with GQAttention:** a sliding window, a query/key norm, biases on the projections and post-norm. All projections are without bias.
- **There is no cache.** In the editor text is generated without a cache: at every step the model rereads the whole window and rebuilds the keys and values of all heads from the latent again. So here MLA saves neither memory nor computation. The cache saving is a property of the architecture that shows in generation engines.
- **The work grows with the square of the length:** every position is compared with every other.
- **Size.** The latent attention of one DeepSeek-V3 layer has 187,114,496 parameters, more than 7 times the server's training limit of 25 million. Such a network can be built and inspected, not trained.
- **No Dropout inside.**
- **Inside a [Repeat](layer/Repeat)** an error points at the block and the layer's number in it, and the fixes change the setting of that inner layer.

## How it works

Notation: H is the number of heads, r_q the query latent size, r the key/value latent size, d_n the head size without rotation, d_r the rotary head size, d_v the value head size.

1. **Normalization:** h = RMSNorm(x).
2. **Queries.** If r_q > 0: q = RMSNorm_q(h · A_q) · B_q; otherwise q = h · W_q. Every head's query is split in two: q_nope (d_n numbers) and q_pe (d_r numbers).
3. **The latent.** h · A_kv gives r + d_r numbers: the latent c (r numbers) and the shared rotary key k_pe (d_r numbers).
4. **Keys and values.** RMSNorm_kv(c) · B_kv gives every head k_nope (d_n numbers) and a value v (d_v numbers).
5. **RoPE.** Every head's q_pe and the shared k_pe are rotated, as in [GQAttention](layer/GQAttention).
6. **Assembly.** A head's query is [q_nope, q_pe] and its key [k_nope, k_pe], with the same k_pe in every head.
7. **Attention in every head:** scores q · k / √(d_n + d_r), the causal mask, softmax, a weighted sum of the values.
8. **Output.** The heads' outputs are joined into H · d_v numbers and go through W_o back to D.
9. **Residual connection:** output = x + result.

**Shapes.** (L, D) → q (H, L, d_n + d_r); the latent c (L, r) and k_pe (L, d_r); keys (H, L, d_n + d_r) and values (H, L, d_v); the heads' output (L, H · d_v) → (L, D).

**Why the cache is small.** The keys k_nope and values v of all heads are computed from the latent c by one matrix B_kv. So knowing a past token's c and k_pe is enough to get them back. Models that generate text keep only r + d_r numbers per token instead of H · (d_n + d_r) + H · d_v.

**Parameters.**

> D (the input RMSNorm) + queries + D · (r + d_r) (the key/value squeeze) + r (the latent's RMSNorm) + r · H · (d_n + d_v) (the expansion) + H · d_v · D (the output).

Queries: D · r_q + r_q + r_q · H · (d_n + d_r) with squeezing, and D · H · (d_n + d_r) without. With the defaults and D = 64: 64 + (2,048 + 32 + 2,048) + 1,536 + 16 + 1,024 + 2,048 = 8,816.

**Starting values.** All projections start like PyTorch's `nn.Linear`: at random, evenly from −1/√n to 1/√n, where n is the matrix's number of inputs. The RMSNorm weights start at 1.

**Training.** The gradient flows through the softmax into all projections. The shared rotary key gets gradients from all heads: in the backward pass they add up. The residual connection also passes the gradient straight to the input, around the block.

**What the editor does.**

- When building, it checks the input shape, the sizes of at least 1 and an even rotary head size.
- It shows the shape (L, D) and the number of parameters.
- It shows errors in the list of [problems](check/diagnosis) with fixes.
- When exporting to PyTorch, the `LatentAttention` class, together with the RoPE and mask functions, is copied into `model.py` unchanged, and the node becomes the line `LatentAttention(dim=64, heads=4, q_lora_rank=32, kv_lora_rank=16, qk_nope_dim=8, qk_rope_dim=8, v_dim=8, rope_theta=10000.0, causal=True, eps=1e-06)`.

```python
import torch
import torch.nn as nn

D, H, r, dn, dr, dv = 64, 4, 16, 8, 8, 8
kv_a = nn.Linear(D, r + dr, bias=False)            # token → latent and shared rotary key
kv_b = nn.Linear(r, H * (dn + dv), bias=False)     # latent → keys and values of all heads
h = torch.randn(16, D)                             # 16 tokens after the RMSNorm
c, k_pe = kv_a(h).split([r, dr], dim=-1)           # kept during generation: 16 + 8 = 24 numbers per token
k_nope, v = kv_b(c).view(16, H, dn + dv).split([dn, dv], dim=-1)  # (the latent's RMSNorm is left out here)
print(k_nope.shape, v.shape)                       # torch.Size([16, 4, 8]) torch.Size([16, 4, 8])
```

## Examples

### Simple example: a DeepSeek layer on "Next token" {#example-simple}

One layer in the spirit of DeepSeek-V3: latent attention with the default settings, as in the library's mini version, and a [gated MLP](layer/GatedMLP). The dataset is ["Next token"](data/tokens): a short pattern repeats in 16 tokens, and the 17th has to be guessed. The connection `norm → head` is set to ["Sequence → one vector"](edge/seq_pool) in `last` mode.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 32, "embedding_dim": 64}},
    {"id": "attn", "type": "LatentAttention", "params": {}},
    {"id": "mlp", "type": "GatedMLP", "params": {"hidden": 128}},
    {"id": "norm", "type": "RMSNorm", "params": {}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 32}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "emb"], ["emb", "attn"], ["attn", "mlp"], ["mlp", "norm"], ["norm", "head"], ["head", "out"]],
  "edge_settings": [{"source": "norm", "target": "head", "transform": "seq_pool", "params": {"mode": "last"}}],
  "train": {"dataset": "tokens"},
  "expect": {"params": 37616, "out": [32], "shapes": {"attn": [16, 64], "mlp": [16, 64], "head": [32]}}
}
```

It has 37,616 parameters, 8,816 of them in `attn`. In a generation engine this layer would keep 16 + 8 = 24 numbers per token. A [GQAttention](layer/GQAttention) with 2 key/value heads of 16 numbers would keep 2 · 2 · 16 = 64. Set "Rotary head size" to 7 and press "Build": an error about evenness appears, with the fix "Set qk_rope_dim to 8".

### Advanced example: "Your GPT" on latent attention {#example-advanced}

This is the "Your GPT (your text)" model from the [library](canvas/palette), with its GQA attention replaced by latent attention. Three layers in a [Repeat](layer/Repeat) block, the ["Your text"](data/text) dataset, windows of 64 characters, and ["Every position"](layer/Output#per_token) on at the Output. The sizes match the original model: the head slice used for comparing is 16 + 8 = 24 numbers, like GQA's head size of 24, and the values have 24 numbers each. The queries are not squeezed (`q_lora_rank` 0), and the key/value latent is 32 numbers.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [64]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 96, "embedding_dim": 96}},
    {"id": "layers", "type": "Repeat", "params": {"repeat": 3, "layers": [
      {"type": "LatentAttention", "params": {"heads": 4, "q_lora_rank": 0, "kv_lora_rank": 32, "qk_nope_dim": 16, "qk_rope_dim": 8, "v_dim": 24}},
      {"type": "GatedMLP", "params": {"hidden": 256}}
    ]}},
    {"id": "norm", "type": "RMSNorm", "params": {}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 96}},
    {"id": "out", "type": "Output", "params": {"per_token": true}}
  ],
  "edges": [["in", "emb"], ["emb", "layers"], ["layers", "norm"], ["norm", "head"], ["head", "out"]],
  "train": {"dataset": "text"},
  "expect": {"params": 322560, "out": [64, 96], "shapes": {"emb": [64, 96], "layers": [64, 96], "head": [64, 96]}}
}
```

It has 322,560 parameters, almost as many as the original "Your GPT" with GQA (323,232). Every layer's latent attention weighs 27,520, the GQA 27,744. The difference is in what generation would have to keep: 32 + 8 = 40 numbers per token in every layer against 2 · 2 · 24 = 96 for GQA. Train both models on the same text and compare their [training curves](result/curves): that shows what the squeezing costs on your data.
