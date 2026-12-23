---
id: layer/RMSNorm
title: RMSNorm — the normalization of modern language models
summary: Divides every vector by its root-mean-square size and multiplies it by learned weights, so the numbers keep one scale from layer to layer.
group: layer/llm
order: 10
keywords: RMSNorm, normalization, root mean square, pre-norm, LLaMA, Qwen, nn.RMSNorm
---

## What it is

RMSNorm is a normalization layer. It takes a vector (a list of numbers), divides all its numbers by one shared "typical size", and multiplies every number by a learned weight of its own. Afterwards large and small vectors end up on the same scale.

The layer measures the typical size as the square root of the mean of the squares, the root mean square, hence the name. Unlike [LayerNorm](layer/LayerNorm), RMSNorm does not subtract the mean and adds no shift. That makes it simpler, and it has exactly as many weights as the vector has numbers.

This is how modern language models normalize: LLaMA, Qwen, Mistral, DeepSeek, Gemma, Phi. In the editor RMSNorm is a layer of its own, and it also sits inside every big block of the "Language model" family.

## Why you need it

- **The final normalization of a language model.** After the last transformer block, right before the [LM head](layer/LMHead), comes an RMSNorm. Every flagship language model in the library is built this way.
- **A transformer built from separate layers.** If you build a block from [MultiheadAttention](layer/MultiheadAttention), [Linear](layer/Linear) and [Add](layer/Add), an RMSNorm goes in front of each of its parts. This scheme is called pre-norm: normalize first.
- **To keep the scale of a deep network in check.** In a transformer every block adds its result to a shared stream of numbers. This stream is called the residual stream: it runs from the input to the output past the blocks, and the blocks only add corrections to it. Its size can grow from layer to layer, and RMSNorm brings it back to one scale.

When RMSNorm is not needed or does not fit:

- In front of [GQAttention](layer/GQAttention), [LatentAttention](layer/LatentAttention), [GatedMLP](layer/GatedMLP) and [MoE](layer/MoE) a separate RMSNorm is redundant: each of these blocks already has one inside, at its input.
- On pictures (C, H, W) RMSNorm normalizes along the last axis, that is along the width. Pictures need normalization across channels: [GroupNorm](layer/GroupNorm) or [BatchNorm2d](layer/BatchNorm2d).
- If you need the mean subtracted and a shift added, take [LayerNorm](layer/LayerNorm). It sits, for example, inside [TransformerEncoderLayer](layer/TransformerEncoderLayer).

## How to use it

1. Find **RMSNorm** in the palette on the left, in the "Language model" family, or type its name into the search box. A click puts the layer on the canvas; you can also drag it there.
2. Draw a connection to it from the layer before. An output of any shape will do: the layer finds the last axis itself and normalizes along it. An "auto" connection changes nothing.
3. Usually there is nothing to set. The one setting, "Norm epsilon", is folded into the "Advanced" section of the right panel.
4. Press **Build**. The output has the input's shape, and the layer has as many parameters as there are numbers along the last axis.

### Norm epsilon (eps) {#eps}

A small number added to the mean of the squares before the square root is taken. 0.000001 (1e-6) by default, at least 0.

- It guards against dividing by zero: if every number of a vector is zero, without eps the layer would divide by 0.
- On ordinary vectors, whose mean square is far larger than eps, it changes almost nothing.
- The flagships in the library take the values of the real models: 1e-6 for Qwen3, DeepSeek-V3 and Gemma 3, 1e-5 for Llama 3, Mistral, Mixtral and Phi-4.

Change eps only to reproduce a particular model exactly. With eps = 0 a vector of zeros divides by zero, and not-a-number values (NaN) appear in the output.

## Limits

- **Any input shape; the last axis is normalized.** A vector (F) is normalized as a whole. A sequence (L, D) is normalized token by token. A picture (C, H, W) is normalized row by row in every channel, which is almost never what you want.
- **You cannot pick the axis.** The editor's [LayerNorm](layer/LayerNorm#last_axis) normalizes the whole example by default, and the last axis only with "Each position" on. RMSNorm always works along the last axis.
- **You cannot set the size.** The layer finds the number of features from the input's last axis.
- **The mean stays.** RMSNorm only changes the scale. If all the numbers of a vector lie around 10, after normalization they all end up around 1. LayerNorm would subtract the mean in the same case, and the numbers would lie around 0.
- **One input.** Connect two layers to it and the build stops with the error "takes one input, but 2 are connected". Merge branches in [Add](layer/Add) or [Concat](layer/Concat) first.
- **With no input** the build says: "RMSNorm “…” expects an input but has none".
- **Few parameters.** Even at a model size of 4,096 the layer has 4,096 weights. The server's training limit of 25 million parameters is reached by the layers around it, not by this one.

## How it works

Say a vector x of d numbers arrives along the last axis. The layer has a vector of weights g, also of d numbers. The output is:

> rms(x) = √((x_1² + x_2² + … + x_d²) / d + eps), and then y_i = x_i / rms(x) · g_i for every i from 1 to d.

If the input is a sequence (L, D), the formula is applied to every token on its own, and every token has its own rms. The shape does not change: (L, D) → (L, D).

**Parameters.** Exactly d weights g and no shift. At d = 64 that is 64 parameters. A [LayerNorm](layer/LayerNorm) over the last axis has twice as many, 2 · d, because it also keeps a shift.

**Compared with LayerNorm.** LayerNorm first subtracts the mean, then divides by the standard deviation and adds a learned shift. RMSNorm skips the subtraction and the shift. There is less to compute, and the scale is evened out all the same.

**Starting values.** Every weight g is 1. So at the start of training the layer simply divides every vector by its rms, and the output's mean square comes out almost exactly 1.

**Training.** On the backward pass PyTorch works out the gradient: how the loss depends on every number. The gradient reaches the weights g, and every feature gets a multiplier of its own. The gradient also flows through the division by rms back to the layers before.

**RMSNorm inside the blocks.** The same layer works inside the blocks of the "Language model" family:

- in front of attention and in front of the MLP, normalizing the block's input ([GQAttention](layer/GQAttention), [LatentAttention](layer/LatentAttention), [GatedMLP](layer/GatedMLP), [MoE](layer/MoE));
- after the block, when [post-norm](layer/GatedMLP#post_norm) is on, as in Gemma;
- over every query and key head, when the [query/key norm](layer/GQAttention#qk_norm) is on;
- over the squeezed latents of [LatentAttention](layer/LatentAttention).

**What the editor does.**

- When building, it takes an input of any shape; the layer has no shape errors except a missing input.
- It takes the number of features d from the last axis and shows the output's shape and d parameters on the node.
- When exporting to PyTorch, the layer becomes the standard `nn.RMSNorm((d,), eps=…, elementwise_affine=True)`.

```python
import torch
import torch.nn as nn

norm = nn.RMSNorm(64, eps=1e-6)               # 64 weights, all 1 at the start
x = 5 * torch.randn(16, 64)                   # 16 tokens of 64 numbers, on a large scale
y = norm(x)
print(y.pow(2).mean(dim=-1).sqrt())           # rms ≈ 1 for every token
print(sum(p.numel() for p in norm.parameters()))   # 64
```

## Examples

### Simple example: a small GPT with a final normalization {#example-simple}

The network trains on the ["Next token"](data/tokens) dataset: 16 token ids come in, and it has to guess the 17th. A token is a piece of text that the network gets as a number from a vocabulary; here the vocabulary has 32 tokens. [Embedding](layer/Embedding) turns every id into a vector of 64 numbers. [GQAttention](layer/GQAttention) lets every token look at the ones before it, and [GatedMLP](layer/GatedMLP) works on every token alone. Both blocks add their result to their input, so the numbers in the stream can grow. The RMSNorm `norm` brings them to one scale. The [LM head](layer/LMHead) reads the last token (the connection `norm → head` is set to ["Sequence → one vector"](edge/seq_pool) in `last` mode) and gives 32 scores, one for every token of the vocabulary.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 32, "embedding_dim": 64}},
    {"id": "attn", "type": "GQAttention", "params": {"heads": 4, "kv_heads": 2}},
    {"id": "mlp", "type": "GatedMLP", "params": {"hidden": 128}},
    {"id": "norm", "type": "RMSNorm", "params": {}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 32}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "emb"], ["emb", "attn"], ["attn", "mlp"], ["mlp", "norm"], ["norm", "head"], ["head", "out"]],
  "edge_settings": [{"source": "norm", "target": "head", "transform": "seq_pool", "params": {"mode": "last"}}],
  "train": {"dataset": "tokens"},
  "expect": {"params": 41152, "out": [32], "shapes": {"norm": [16, 64], "head": [32]}}
}
```

Press "Build": `norm` has the shape [16, 64] and 64 parameters, the whole network 41,152. Two more RMSNorms hide inside `attn` and `mlp`, 64 parameters each: they normalize the input of their block. Together the three RMSNorms weigh 192 parameters, less than half a percent of the network, and they keep the scale at every stage.

### Advanced example: a transformer layer built from parts {#example-advanced}

This is every LLaMA layer taken apart into separate nodes. An RMSNorm `n1` comes before the attention, an RMSNorm `n2` before the MLP. Both normalize only the copy of the stream that goes into their block. The stream itself goes around: the [Add](layer/Add) `add1` adds the attention's output to the unnormalized `pos`, and `add2` adds the MLP's output to `add1`. So inside the layer the stream is never normalized, and the final RMSNorm `n3` is needed at the end.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 32, "embedding_dim": 64}},
    {"id": "pos", "type": "PositionalEncoding", "params": {}},
    {"id": "n1", "type": "RMSNorm", "params": {}},
    {"id": "attn", "type": "MultiheadAttention", "params": {"num_heads": 4}},
    {"id": "add1", "type": "Add", "params": {}},
    {"id": "n2", "type": "RMSNorm", "params": {}},
    {"id": "up", "type": "Linear", "params": {"out_features": 256, "per_token": true}},
    {"id": "act", "type": "SiLU", "params": {}},
    {"id": "down", "type": "Linear", "params": {"out_features": 64, "per_token": true}},
    {"id": "add2", "type": "Add", "params": {}},
    {"id": "n3", "type": "RMSNorm", "params": {}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 32}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "emb"], ["emb", "pos"], ["pos", "n1"], ["n1", "attn"], ["attn", "add1"], ["pos", "add1"], ["add1", "n2"], ["n2", "up"], ["up", "act"], ["act", "down"], ["down", "add2"], ["add1", "add2"], ["add2", "n3"], ["n3", "head"], ["head", "out"]],
  "edge_settings": [{"source": "n3", "target": "head", "transform": "seq_pool", "params": {"mode": "last"}}],
  "train": {"dataset": "tokens"},
  "expect": {"params": 54016, "out": [32], "shapes": {"add1": [16, 64], "up": [16, 256], "add2": [16, 64], "n3": [16, 64]}}
}
```

It has 54,016 parameters: three RMSNorms of 64, the [MultiheadAttention](layer/MultiheadAttention) 16,640, two [Linear](layer/Linear#per_token) layers 16,640 and 16,448, the Embedding and the head 2,048 each. This build differs from a real LLaMA layer in three details. MultiheadAttention has no rotary positions, so [PositionalEncoding](layer/PositionalEncoding) adds positions instead. It has no causal mask, which does no harm here: the head reads only the last token, and the answer lies outside the input. And the MLP here has no gate. The built-in [GQAttention](layer/GQAttention) and [GatedMLP](layer/GatedMLP) do all of this themselves, and already carry their own `n1` and `n2` inside.
