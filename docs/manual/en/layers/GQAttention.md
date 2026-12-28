---
id: layer/GQAttention
title: Attention (GQA + RoPE) — the self-attention of modern language models
summary: Every token gathers information from the ones before it; positions come from rotating the vectors (RoPE), and a group of query heads shares one key/value head (GQA).
group: layer/llm
order: 40
keywords: GQAttention, attention, self-attention, GQA, grouped-query attention, RoPE, rotary, causal mask, sliding window, Llama, Qwen, Mistral
---

## What it is

Attention is how tokens exchange information. A token is a piece of text that the network keeps as a vector of D numbers. Every token asks a question, its query, and offers the others a label, its key, and some content, its value. A token compares its query with the other tokens' keys and takes their values the more readily the better they match. That is how a word at the end of a sentence can pull in information from its start.

This layer is attention as it appears in Llama 3, Qwen3, Mistral, Gemma 3 and Phi-4. It has three features:

- **Several heads.** Attention is computed several times in parallel, and each head can look for something different: one for the previous word, another for a similar word further up.
- **GQA** (grouped-query attention). There are fewer key/value heads than query heads, and a group of query heads shares one key/value head.
- **RoPE** (rotary position embedding). A token's position is given by rotating its query and key by an angle that depends on the position. No separate position layer is needed.

The block normalizes its input with an [RMSNorm](layer/RMSNorm) and adds its result to the input (a residual connection). By default it is causal: a token sees only itself and the tokens before it.

## Why you need it

- **The first half of a language model's layer.** The second half is a [GatedMLP](layer/GatedMLP) or a [MoE](layer/MoE). The pair "attention + MLP", repeated in a [Repeat](layer/Repeat) block, is the whole LLaMA, Qwen3 or Mistral model.
- **Any sequence model where links between distant elements matter.** Attention joins any two positions in one step, while recurrent networks such as an [LSTM](layer/LSTM) have to go through everything in between.
- **Less memory during generation.** When real models generate text, they keep the keys and values of all past tokens: the key/value cache. GQA shrinks it by the ratio of query heads to key/value heads.
- **Positions without a table.** RoPE keeps no table of positions, so no setting of the layer limits the input length.

When to take something else:

- For image and audio encoders (ViT, CLIP, Whisper), the [attention block](layer/AttentionBlock): it has LayerNorm, biases and no RoPE.
- If the bottleneck is the cache size with a very long context, look at DeepSeek's [latent attention](layer/LatentAttention).
- If you need the bare attention mechanism without a normalization and a residual connection, use [MultiheadAttention](layer/MultiheadAttention).

## How to use it

1. Find **Attention (GQA + RoPE)** in the palette on the left, in the "Language model" family, or type "GQAttention" into the search box. A click puts the layer on the canvas.
2. Draw a connection to it from an [Embedding](layer/Embedding) or from the previous block. A sequence (L, D) has to arrive. There is no need for a [PositionalEncoding](layer/PositionalEncoding) before it: RoPE inside gives the positions.
3. Set the number of query heads and key/value heads. You can leave the head size at 0, and it becomes D / "Query heads".
4. Press **Build**. The output stays (L, D), and the node shows its number of parameters.
5. A [GatedMLP](layer/GatedMLP) or a [MoE](layer/MoE) usually comes next. Several such pairs in a row are easiest to build as a [Repeat](layer/Repeat) block.

In the right panel "Query heads", "Key/value heads" and "Head size" are under "Settings", "Causal" and "Bias on q/k/v" under "Options", and the rest is folded into "Advanced".

### Query heads (heads) {#heads}

How many attention heads: how many times in parallel the tokens look for information in each other. 4 by default, at least 1.

- It must be divisible by the number of key/value heads.
- If the head size is 0, the token size D must also be divisible by it.
- Parameters: the query projection W_q is D × (heads · head_dim), and the output projection W_o goes back. When head_dim = D / heads, both matrices are always D × D, and the number of heads only decides how D is split between them.
- In the library's real models: 32 heads in Llama 3 8B and Qwen3 8B, 40 in Phi-4, 4 in Gemma 3 1B. The mini versions use 4, Gemma 3 mini uses 2.

### Key/value heads (kv_heads) {#kv_heads}

How many separate key/value heads. 2 by default, at least 1. A group of query heads shares one key/value head.

- A group holds heads / kv_heads query heads. With 4 and 2 there are two groups of two query heads.
- **kv_heads = heads** is ordinary multi-head attention: every query head has keys and values of its own.
- **kv_heads = 1** is one key/value head for all. This extreme is called multi-query attention.
- Parameters: the key projection W_k and the value projection W_v are D × (kv_heads · head_dim) each. Fewer kv_heads means fewer of these weights.
- Memory: a real model's cache holds 2 · kv_heads · head_dim numbers per token in every layer. For Llama 3.1 8B (8 key/value heads for 32 query heads, head size 128) that is 2,048 numbers instead of 8,192 without grouping, 4 times less.

If heads is not divisible by kv_heads, the build stops with the error "4 query heads cannot be shared evenly by 3 key/value heads", and the editor offers the nearest values that fit.

### Head size (head_dim) {#head_dim}

How many numbers are in the query, key and value vectors of every head. 0 by default: the model size D divided by the number of query heads.

- **It must be even:** RoPE rotates numbers in pairs. With an odd size the build stops with the error "head size 15 must be even (rotary positions rotate pairs)" and offers a size one larger.
- **If you set it explicitly,** D does not have to be divisible by the number of heads, and heads · head_dim does not have to equal D: W_q maps D to heads · head_dim, and W_o maps it back. Gemma 3 1B does this: D = 1,152, but 4 heads of 256, together 1,024.
- All four projections grow in proportion to head_dim.
- The attention scores are divided by √head_dim, so they do not become huge as the head grows.

In the library's real models it is 128 (Llama 3, Qwen3, Mistral, Phi-4) or 256 (Gemma 3); in the mini versions 16 or 32.

### RoPE base (rope_theta) {#rope_theta}

The number θ that sets RoPE's rotation speeds. 10,000 by default, at least 1.

- A head's numbers are split into head_dim / 2 pairs. Pair number i at position p is rotated by the angle p / θ^(2i / head_dim). Pair 0 turns by 1 radian per position, and every next pair turns more slowly.
- The larger θ, the slower the slow pairs turn: the slowest one takes more positions to complete one turn.
- Values in the library's flagships: 10,000 is the default and is used by Gemma 3's local layers, 250,000 by Phi-4, 500,000 by Llama 3, 1,000,000 by Qwen3, Mistral, Mixtral and Gemma 3's global layers.

It does not change the number of parameters. For short sequences, like the examples on this page, keep the default; the large values are for reproducing a real model.

### Causal (only earlier tokens) (causal) {#causal}

Whether a token sees the tokens after it. On by default: a token sees only itself and the tokens before it.

- **Always keep it on when the model guesses the next token at every position:** the ["Your text"](data/text) dataset and ["Every position" on the Output](layer/Output#per_token). There the answer for position t is token t + 1, and it is right there in the input. Without the mask the model learns to peek at it, and when it generates text there is nothing to peek at.
- **Switch it off** when the network should read the whole text, like an encoder: for example, to classify it.

The editor does not warn you if the mask is off while training at every position. The mask does not change the number of parameters.

### Sliding window (sliding_window) {#sliding_window}

How far back a token looks. 0 (the default): the whole sequence is visible. N: only the last N tokens are visible, counting the token itself.

- With the causal mask, the token at position i sees positions i − N + 1 to i.
- Without the causal mask, it sees every position less than N away from i, in both directions.
- A window no smaller than the sequence length changes nothing.
- Layers stack their reach: through two layers with a window N, information travels 2 · (N − 1) positions back.

Mistral 7B v0.1 and the local layers of Gemma 3 work this way (a window of 512 in Gemma 3 1B). The Mistral and Gemma 3 mini versions in the library use a window of 8. The window does not change the parameters, and in the editor it does not cut the computation either: the mask covers the whole L × L table and only forbids the extra pairs.

### Query/key norm (Qwen3, Gemma 3) (qk_norm) {#qk_norm}

Whether to normalize every head's query and key vectors before comparing them. Off by default.

- On: every query head and every key head goes through an RMSNorm of size head_dim, before the RoPE rotation. One RMSNorm is shared by all query heads, another by all key heads.
- It adds 2 · head_dim parameters.
- The query and the key reach the comparison at one scale, so the attention scores cannot grow from the vectors' size alone.

Qwen3 and Gemma 3 do this.

### Bias on q/k/v (bias) {#bias}

Whether to add learned shifts to the query, key and value projections. Off by default. The output projection never has a shift.

- It adds (heads + 2 · kv_heads) · head_dim parameters.
- Qwen2 did this. The library's flagships do not use it.

### Post-norm (Gemma) (post_norm) {#post_norm}

Whether to normalize the attention's result before adding it to the input. Off by default.

- Off: output = x + W_o(attention(RMSNorm(x))).
- On: the result after W_o goes through a second RMSNorm, and only then is added to x.

It adds D parameters. Gemma 3 is built this way: a normalization before and after every block. The [GatedMLP](layer/GatedMLP#post_norm) has the same option.

### Norm epsilon (eps) {#eps}

A small number for all the block's RMSNorms: the input one, the query/key ones and the post-norm. 1e-6 by default, at least 0. It guards against dividing by zero; see [RMSNorm](layer/RMSNorm#eps) for more.

## Limits

- **The input is a sequence (L, D).** An "auto" connection turns a vector into a sequence of one token, and then the token has nobody to look at but itself. It reads a picture (C, H, W) as a sequence of rows. If nothing fits, the build stops with the error "GQAttention “…” reads a sequence (L steps × D numbers each) …, but receives …".
- **At least one head of each kind.** With zero heads the error is "needs at least one query head and one key/value head", with the fix "Use 4 query heads and 2 key/value heads".
- **Divisibility.** heads must be divisible by kv_heads. With a head size of 0, the token size D must be divisible by heads; otherwise the error is "model size 60 does not split into 8 heads", and the editor offers head counts that divide D, preferably multiples of the key/value heads, or a head size of its own — the next even one, 8 here.
- **An even head size,** or RoPE cannot split it into pairs.
- **The token size does not change:** the residual connection needs the same D at the output.
- **The work grows with the square of the length.** Each of the L positions is compared with each, which is L² pairs in every head. The window does not cut this work in this implementation.
- **There is no key/value cache.** When generating text ("Write with your model" after training on "Your text"), the model rereads the whole window at every step. So in the editor GQA saves parameters and work in the key and value projections, while there is no cache memory to save.
- **No Dropout inside.**
- **Size.** The attention of one Llama 3.1 8B layer has 41,947,136 parameters, more than the server's training limit of 25 million. Such a network can be built and inspected, not trained.
- **Inside a [Repeat](layer/Repeat)** an error points at the block and the layer's number in it, and the fixes change the setting of that inner layer.

## How it works

Say there are L tokens of D numbers, H query heads, K key/value heads, a head size d, and G = H / K query heads per group.

1. **Normalization.** n = RMSNorm(x) for every token.
2. **Projections.** Q = n · W_q gives H heads of d numbers, K = n · W_k and V = n · W_v give K heads each. Shapes: (L, D) → Q (H, L, d), K and V (K, L, d).
3. **Query/key norm,** if on: an RMSNorm of size d over every head of Q and K.
4. **RoPE.** The query and key vectors at position p are rotated: the numbers are split into pairs (i, i + d/2), and pair i is turned by the angle p · θ^(−2i/d). Values are not rotated.
5. **Groups.** Every key/value head is copied G times: query heads 0…G−1 work with key/value head 0, the next G with head 1, and so on.
6. **Attention in every head:**

> s_ij = q_i · k_j / √d; pairs forbidden by the mask get s_ij = −∞; a_ij = softmax over j (the weights are non-negative and sum to 1); o_i = Σ_j a_ij · v_j.

7. **Joining.** The H heads' outputs are joined into a vector of H · d numbers and go through W_o: (L, H · d) → (L, D).
8. **Post-norm,** if on.
9. **Residual connection:** output = x + result.

**The mask.** Here is which positions every token sees with L = 6, the causal mask on and a window of 3 (1 means it sees, 0 means it does not):

| token | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| 2 | 1 | 1 | 1 | 0 | 0 | 0 |
| 3 | 0 | 1 | 1 | 1 | 0 | 0 |
| 4 | 0 | 0 | 1 | 1 | 1 | 0 |
| 5 | 0 | 0 | 0 | 1 | 1 | 1 |

**Why RoPE gives relative positions.** If the query is rotated by the angle p · ω and the key by q · ω, their dot product depends only on the difference p − q: rotating both vectors together does not change it. So a head notices how far apart the tokens are, not their numbers. The angles are computed anew on every pass for the current length L. RoPE has no parameters of its own and no length limit.

**Parameters.**

> D (the input RMSNorm) + D · H · d (W_q) + 2 · D · K · d (W_k and W_v) + H · d · D (W_o), plus (H + 2K) · d with biases, 2d with the query/key norm, and D with post-norm.

For D = 64, H = 4, K = 2, d = 16 that is 64 + 4,096 + 4,096 + 4,096 = 12,352. Without grouping (K = 4) it would be 16,448, and with a single key/value head (K = 1) 10,304.

**Starting values.** The four projections start like PyTorch's `nn.Linear`: at random, evenly from −1/√n to 1/√n, where n is the matrix's number of inputs (D for W_q, W_k, W_v and H · d for W_o). The shifts, when on, start the same way. All the RMSNorm weights start at 1.

**Training.** The gradient flows through the softmax into all four projections. A key/value head gets gradients from all G query heads of its group: in the backward pass they add up. The residual connection also passes the gradient straight to the input, around the block.

**What the editor does.**

- When building, it checks the input shape and all the rules above: the number of heads, divisibility, an even head size.
- It works out the head size when it is 0, and shows the shape (L, D) and the number of parameters.
- It shows errors in the list of [problems](check/diagnosis) with one-click fixes.
- When exporting to PyTorch, the block's code, together with the RoPE and mask functions, is copied into `model.py` unchanged. The node becomes the line `GroupedQueryAttention(dim=64, heads=4, kv_heads=2, head_dim=16, rope_theta=10000.0, causal=True, sliding_window=0, qk_norm=False, bias=False, post_norm=False, eps=1e-06)`, with the head size already worked out.

```python
import torch
import torch.nn.functional as F

L, H, K, d = 16, 4, 2, 16
q = torch.randn(1, H, L, d)                      # 4 query heads
k = torch.randn(1, K, L, d)                      # 2 key heads
v = torch.randn(1, K, L, d)                      # 2 value heads
k = k.repeat_interleave(H // K, dim=1)           # heads 0, 1 → key 0; heads 2, 3 → key 1
v = v.repeat_interleave(H // K, dim=1)
mask = torch.ones(L, L, dtype=torch.bool).tril() # causal mask: True means "may look"
out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
print(out.shape)                                 # torch.Size([1, 4, 16, 16])
```

## Examples

### Simple example: attention on "Next token" {#example-simple}

In the ["Next token"](data/tokens) dataset every row is 16 tokens in which a short pattern of 2–4 tokens repeats, and the 17th has to be guessed. It is solved the way real models continue text: find where the current token appeared before and look at what came after it. That is a job for attention. Without it the [LM head](layer/LMHead) would see only the last token and would not know the pattern.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 32, "embedding_dim": 64}},
    {"id": "attn", "type": "GQAttention", "params": {"heads": 4, "kv_heads": 2}},
    {"id": "norm", "type": "RMSNorm", "params": {}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 32}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "emb"], ["emb", "attn"], ["attn", "norm"], ["norm", "head"], ["head", "out"]],
  "edge_settings": [{"source": "norm", "target": "head", "transform": "seq_pool", "params": {"mode": "last"}}],
  "train": {"dataset": "tokens"},
  "expect": {"params": 16512, "out": [32], "shapes": {"emb": [16, 64], "attn": [16, 64], "head": [32]}}
}
```

A head size of 0 becomes 64 / 4 = 16. `attn` has 12,352 of the 16,512 parameters, and the shape before and after it is the same: [16, 64]. The connection `norm → head` is set to ["Sequence → one vector"](edge/seq_pool) in `last` mode: the head reads the last token, which thanks to attention already knows about the earlier ones. Try setting "Key/value heads" to 4: the key and value projections double, and the parameter count goes up. With 1 it goes down.

### Advanced example: "Your GPT" learns your text {#example-advanced}

This is the "Your GPT (your text)" model from the [library](canvas/palette): three LLaMA-style layers in a [Repeat](layer/Repeat) block. It trains on the ["Your text"](data/text) dataset: 64 characters at the input and up to 96 characters in the vocabulary. These are your text's most frequent characters; if it has more different ones, the rarest share one common sign. The Output has ["Every position"](layer/Output#per_token) on: the next character is guessed at all 64 positions at once, the way GPTs are trained. That is why the causal mask is a must here: without it, position t would see character t + 1, which is its own answer.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [64]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 96, "embedding_dim": 96}},
    {"id": "layers", "type": "Repeat", "params": {"repeat": 3, "layers": [
      {"type": "GQAttention", "params": {"heads": 4, "kv_heads": 2, "head_dim": 24, "rope_theta": 10000.0}},
      {"type": "GatedMLP", "params": {"hidden": 256}}
    ]}},
    {"id": "norm", "type": "RMSNorm", "params": {}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 96}},
    {"id": "out", "type": "Output", "params": {"per_token": true}}
  ],
  "edges": [["in", "emb"], ["emb", "layers"], ["layers", "norm"], ["norm", "head"], ["head", "out"]],
  "train": {"dataset": "text"},
  "expect": {"params": 323232, "out": [64, 96], "shapes": {"emb": [64, 96], "layers": [64, 96], "head": [64, 96]}}
}
```

It has 323,232 parameters, 304,704 of them in the three layers of the `layers` block. Every layer's attention weighs 27,744: four query heads of 24 numbers (4 · 24 = 96, the token size) and two key/value heads. The output is [64, 96]: 96 scores at each of the 64 positions. To train the model, open "Data", paste your text or press "Use the example", then "Apply & preview" and "Train"; in the online version training runs in [Colab](train/colab). After training, "Write with your model" continues your text: the model reads the last 64 characters, picks the next one from the last position's scores, and repeats this for as many characters as you ask.
