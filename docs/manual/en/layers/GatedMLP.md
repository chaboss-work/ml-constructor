---
id: layer/GatedMLP
title: Gated MLP (SwiGLU) — the feed-forward part of a language model
summary: Widens every token with two projections, one of which decides through an activation what passes, narrows it back and adds the result to the input.
group: layer/llm
order: 30
keywords: GatedMLP, SwiGLU, GeGLU, MLP, feed-forward, FFN, gate, LLaMA, Gemma
---

## What it is

GatedMLP is the second half of every layer of a modern language model. It works on every token alone and does not look at its neighbours: passing information between tokens is the attention's job. A token here is a vector of D numbers with which the network represents a piece of text.

Inside are three [Linear](layer/Linear) layers without bias. Two of them widen the token's vector to the "hidden size", the third narrows it back to D. One widening projection goes through an activation function and acts as a gate: each of its numbers is multiplied by the matching number of the other projection and decides how much of it passes on.

With the SiLU activation such a block is called SwiGLU (LLaMA, Qwen, Mistral, DeepSeek, Phi), with GELU it is GeGLU (Gemma). The block normalizes its own input with an [RMSNorm](layer/RMSNorm) and adds its result to the input itself. That is a residual connection: the block does not replace the token's vector, it adds a correction to it. So the output has the input's shape.

## Why you need it

- **The second half of a language model's layer.** In the editor a LLaMA layer is two nodes in a row: [GQAttention](layer/GQAttention) and GatedMLP. The attention gathers information from other tokens, and GatedMLP works it over in every token.
- **Most of a model's parameters.** In Llama 3.1 8B, as the library describes it, the MLP holds about four fifths of every layer's parameters: 176,164,864 of 218,112,000.
- **Dense layers next to a mixture of experts.** In DeepSeek-V3 the first three layers use a plain GatedMLP and the rest a [MoE](layer/MoE). The DeepSeek-V3 flagship in the library is built the same way.
- **A replacement for a plain MLP.** If your own transformer had Linear → GELU → Linear, GatedMLP does the same job with a gate and already carries the normalization and the residual connection.

When to take something else:

- In transformers with [LayerNorm](layer/LayerNorm), such as ViT, CLIP and Whisper, the second half of a layer is the [MLPBlock](layer/MLPBlock): a plain MLP with no gate.
- For more capacity at the same compute per token, take [MoE](layer/MoE): it holds many such MLPs, and every token goes through only a few.
- For tables, where an example is one vector of features, a [Linear](layer/Linear) with an activation is simpler. GatedMLP expects a sequence and turns a vector into a sequence one token long.

## How to use it

1. Find **Gated MLP (SwiGLU)** in the palette on the left, in the "Language model" family, or type "GatedMLP" into the search box. A click puts the layer on the canvas.
2. Draw a connection to it from an attention layer or straight from an [Embedding](layer/Embedding). A sequence (L, D) has to arrive: L tokens of D numbers each.
3. Set "Hidden size". In the library's flagships it is 3 to 3.5 times D.
4. Press **Build**. The output stays (L, D), and the layer has 3 · D · hidden + D parameters.

"Hidden size" and "Activation" are under "Settings" in the right panel. "Post-norm" and "Norm epsilon" are folded into "Advanced".

### Hidden size (hidden) {#hidden}

How many numbers every token has inside the block, between widening and narrowing. 128 by default, at least 1.

- The block's size is almost all set by this number: it has 3 · D · hidden weights. At D = 64 and hidden = 128 that is 24,576 weights, plus 64 in the normalization.
- In the real models of the library: Llama 3 and Mistral use 14,336 at D = 4,096 (3.5 times), Qwen3 8B 12,288 (3 times), Phi-4 17,920 at D = 5,120 (3.5 times), Gemma 3 1B 6,912 at D = 1,152 (6 times).
- A plain transformer MLP widens 4 times with two matrices: 2 · D · 4D = 8 · D² weights. The gated block has three matrices, so it gets the same number of weights at hidden ≈ 8/3 · D.

Start with 3 · D. More lets the block learn more, but it gets slower and overfits more easily. Less saves size when the network is too big.

### Activation (activation) {#activation}

The function the gate goes through. Choices: `silu` (the default) and `gelu`.

- **silu** — SiLU(x) = x · σ(x), where σ(x) = 1 / (1 + e^(−x)) is the sigmoid. A block with it is called SwiGLU: LLaMA, Qwen, Mistral, DeepSeek and Phi use it.
- **gelu** — GELU in its tanh approximation. A block with it is called GeGLU: Gemma uses it.

The activation does not change the number of parameters. Any other value stops the build with the error "activation must be 'silu' or 'gelu'", and the editor offers both as one-click fixes.

### Post-norm (Gemma) (post_norm) {#post_norm}

Put a second RMSNorm on the MLP's output, before it is added to the input. Off by default.

- **Off:** output = x + MLP(RMSNorm(x)).
- **On:** output = x + RMSNorm₂(MLP(RMSNorm(x))). This is how Gemma 3 is built: a normalization both before and after every block.

It adds D parameters. The second normalization brings the correction the block adds to the stream to one scale, and from there the learned weights of RMSNorm₂ set it. At the start of training they are all 1, and the correction's rms comes out about 1, however large the numbers inside the MLP. Switch it on when you reproduce Gemma.

### Norm epsilon (eps) {#eps}

A small number for both RMSNorms of the block: the input one and, when it is on, the output one. 1e-6 by default, at least 0. It guards against dividing by zero; see [RMSNorm](layer/RMSNorm#eps) for more. Change it only to reproduce a particular model: Llama 3 and Mistral use 1e-5.

## Limits

- **The input is a sequence (L, D).** If a vector arrives, an "auto" connection turns it into a sequence of one token ([vector → sequence](edge/to_sequence)). It reads a picture (C, H, W) as a sequence of rows ([picture → sequence](edge/image_to_sequence)). If nothing fits, the build stops with the error "GatedMLP “…” reads a sequence (L steps × D numbers each) …, but receives …".
- **The token size does not change.** The residual connection adds the input and the output, so D stays the same. To change D, put a [Linear](layer/Linear#per_token) with "Every position" or a [learned projection on the connection](edge/project).
- **Tokens do not see each other.** Every token goes through the same weights on its own. Without attention before it, the network guesses from the current token alone.
- **No biases and no Dropout.** The three Linear layers have no shift, and nothing inside switches neurons off at random. If you need regularization, add a [Dropout](layer/Dropout) node.
- **The size grows fast.** One MLP of Llama 3.1 8B is 3 · 4,096 · 14,336 = 176,160,768 weights, more than seven times the server's training limit of 25 million parameters. Such a network can be built and inspected, not trained. That is why the library's flagships train in a mini version.
- **Errors in the settings** show up in the list of [problems](check/diagnosis) together with a one-click fix.

## How it works

Say a token is a vector x of D numbers, and the hidden size is H. The block has three matrices: W_gate and W_up of size D × H, and W_down of size H × D. For one token:

> n = RMSNorm(x); g = n · W_gate; u = n · W_up; h = act(g) ⊙ u; y = h · W_down; output = x + y.

Here ⊙ is element-wise multiplication: h_j = act(g_j) · u_j for every j from 1 to H. With post-norm on, output = x + RMSNorm₂(y).

**Shapes.** A sequence goes (L, D) → g and u: (L, H) → h: (L, H) → y: (L, D) → output (L, D). All L tokens use the same matrices.

**Why a "gate".** For strongly negative g the value act(g) is almost zero, and the matching u hardly passes. For large positive g, act(g) is almost g itself, and u passes, amplified g times. So every token decides by itself which of the H channels to let through and how strongly. In a plain MLP (Linear → GELU → Linear) the activation has no second projection like this.

**Parameters.** 3 · D · H weights in the three Linear layers, D weights in the input RMSNorm, and D more with post-norm on. For D = 64 and H = 128: 3 · 64 · 128 + 64 = 24,640.

**Starting values.** The three Linear layers start like PyTorch's `nn.Linear`: at random, evenly from −1/√n to 1/√n, where n is the matrix's number of inputs (D for W_gate and W_up, H for W_down). The RMSNorm weights start at 1.

**Training.** The gradient, that is how the loss depends on every weight, flows through the multiplication into both branches: W_gate and W_up. The residual connection also passes the gradient straight to the input, around the block. That is why a stack of many such blocks can be trained: each block only has to learn a correction to its input.

**What the editor does.**

- When building, it checks that the input is a sequence (L, D) and that the activation is `silu` or `gelu`.
- It takes D from the last axis and shows the shape (L, D) and the number of parameters on the node and in the right panel.
- Inside a [Repeat](layer/Repeat) block, an error points at the block and the layer's number in it.
- When exporting to PyTorch, the block's code is copied into `model.py` from the editor unchanged, and the node becomes the line `GatedMLP(dim=64, hidden=128, activation='silu', post_norm=False, eps=1e-06)`.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

D, H = 64, 128
norm = nn.RMSNorm(D, eps=1e-6)
gate = nn.Linear(D, H, bias=False)
up = nn.Linear(D, H, bias=False)
down = nn.Linear(H, D, bias=False)

x = torch.randn(16, D)                          # 16 tokens of 64 numbers
n = norm(x)
y = x + down(F.silu(gate(n)) * up(n))           # gate, narrow, residual
print(y.shape)                                  # torch.Size([16, 64])
```

## Examples

### Simple example: one LLaMA layer {#example-simple}

The network trains on the ["Next token"](data/tokens) dataset: from 16 tokens it guesses the 17th out of a vocabulary of 32. [Embedding](layer/Embedding) turns the token ids into vectors of 64 numbers. The [GQAttention](layer/GQAttention) `attn` lets every token gather information from the ones before it. The GatedMLP `mlp`, with a hidden size of 192, three times 64, works that information over in every token. Then come the final [RMSNorm](layer/RMSNorm) and the [LM head](layer/LMHead), which reads the last token and gives 32 scores.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 32, "embedding_dim": 64}},
    {"id": "attn", "type": "GQAttention", "params": {"heads": 4, "kv_heads": 2}},
    {"id": "mlp", "type": "GatedMLP", "params": {"hidden": 192}},
    {"id": "norm", "type": "RMSNorm", "params": {}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 32}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "emb"], ["emb", "attn"], ["attn", "mlp"], ["mlp", "norm"], ["norm", "head"], ["head", "out"]],
  "edge_settings": [{"source": "norm", "target": "head", "transform": "seq_pool", "params": {"mode": "last"}}],
  "train": {"dataset": "tokens"},
  "expect": {"params": 53440, "out": [32], "shapes": {"attn": [16, 64], "mlp": [16, 64]}}
}
```

`mlp` has 3 · 64 · 192 + 64 = 36,928 of the 53,440 parameters, more than two thirds of the network, though it is a single node on the canvas. The shape before and after it is the same, [16, 64]: the block does not change the tokens' size, it only adds a correction to them. Try a hidden size half or twice as large and press "Build" again: the weights of the three Linear layers change by exactly that factor, and the normalization's 64 weights stay.

### Advanced example: layers in the spirit of Gemma 3 {#example-advanced}

Here the [Repeat](layer/Repeat) block `layers` stamps the pair "attention + MLP" twice, and every copy has weights of its own. The MLP is built as in Gemma 3: the `gelu` activation (GeGLU) and post-norm on. The attention is Gemma-like too: a query/key norm, post-norm, and a sliding window of 8 tokens. The [LM head](layer/LMHead) is tied to the [Embedding](layer/Embedding) table and has no weights of its own.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 32, "embedding_dim": 64}},
    {"id": "layers", "type": "Repeat", "params": {"repeat": 2, "layers": [
      {"type": "GQAttention", "params": {"heads": 2, "kv_heads": 1, "head_dim": 32, "qk_norm": true, "post_norm": true, "sliding_window": 8}},
      {"type": "GatedMLP", "params": {"hidden": 192, "activation": "gelu", "post_norm": true}}
    ]}},
    {"id": "norm", "type": "RMSNorm", "params": {}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 32, "tie_embedding": true}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "emb"], ["emb", "layers"], ["layers", "norm"], ["norm", "head"], ["head", "out"]],
  "edge_settings": [{"source": "norm", "target": "head", "transform": "seq_pool", "params": {"mode": "last"}}],
  "train": {"dataset": "tokens"},
  "expect": {"params": 101056, "out": [32], "shapes": {"layers": [16, 64], "head": [32]}}
}
```

It has 101,056 parameters. Every GatedMLP weighs 36,992: the same 36,928 as in the simple example and 64 more for the post-norm. Every attention weighs 12,480, and the two copies of the pair give 98,944. The rest is the Embedding (2,048) and the final RMSNorm (64); the head, tied to the Embedding table, adds no parameters of its own. The real Gemma 3 has one layer that sees the whole text for every five sliding-window layers; the Gemma 3 mini version in the [library](canvas/palette) repeats this at two to one. Here, to keep it simple, both layers use the sliding window.
