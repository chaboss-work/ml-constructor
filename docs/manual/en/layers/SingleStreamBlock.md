---
id: layer/SingleStreamBlock
title: Single-stream block (FLUX) — one set of weights for text and picture
summary: A FLUX block: one set of weights for the whole [text; picture] sequence, with attention and the MLP computed side by side from one input; RoPE rotation tells where each token stands.
group: layer/diffusion
order: 110
keywords: FLUX, single-stream block, parallel block, parallel attention, joint attention, RoPE, rotary, axes, txt_len, text-to-image
---

## What it is

FLUX draws a picture from a text, and for FLUX the text and the picture are one sequence of tokens: first the text's tokens, then the picture's patch tokens. The FLUX stack has two parts. First come the [double-stream blocks](layer/DoubleStreamBlock), where the text and the picture have weights of their own. After them come the single-stream ones.

The single-stream block does not split the sequence into text and picture: every token goes through the same weights. Besides, attention and the MLP in it work not one after the other but side by side: both get the same input, and their answers are joined and brought back to the token size by one Linear. So it has fewer weights and computes faster than the double-stream block.

Like the other FLUX blocks, it is steered by a condition — a vector holding the diffusion timestep — and RoPE rotation of the vectors tells where each token stands: a picture token is rotated by its row and column.

## Why you need it

- **The later blocks of FLUX-style denoisers.** In FLUX.1, 38 single-stream blocks follow 19 double-stream ones.
- **A light transformer block with a condition**, when there is no text or it needs no separate weights: the whole sequence can be treated as a picture (txt_len 0).
- **Taking FLUX apart.** The FLUX.1 flagship is in the palette.

When not to use it:

- If the text and the picture need different weights — especially in the first blocks — use the [Double-stream block](layer/DoubleStreamBlock).
- With no prompt, and if you want the usual order "attention, then MLP" with gates shut at the start, the [DiT block](layer/DiTBlock) will do.
- If the picture is easier to handle with convolutions, a [U-Net](layer/UNet2D) will do.

## How to use it

1. Find **Single-stream block (FLUX)** in the palette on the left, in the "Generative" family, or type its name into the search box. A click puts the layer on the canvas.
2. Feed the sequence [text; picture] with the **first** connection — into the "tokens" input. Usually that is the output of the double-stream blocks or a [Concat](layer/Concat) on axis 0: text first, then picture.
3. Feed the condition vector with the **second** connection — into the "condition" input. Usually it is the same condition the double-stream blocks got.
4. Set the same "Text tokens in front" as the double-stream blocks before it. The heads, head size and rotary axes are usually kept the same too.
5. For several blocks, put the block inside a [Block (repeat)](layer/Repeat).
6. After the blocks keep the picture's tokens with [Slice tokens](layer/SliceTokens) and put the picture together: an [Adaptive LayerNorm](layer/AdaLayerNorm), a Linear, [Unpatchify](layer/Unpatchify).
7. Press **Build**. The connections into the block get the labels "tokens" and "condition".

### Heads (heads) {#heads}

How many heads attention is split into. 24 by default, as in FLUX.1; at least 1.

The attention's width is heads · head_dim; it need not equal the token size D. In FLUX.1, 24 · 128 = 3,072 — exactly the token size.

### Head size (head_dim) {#head_dim}

How many numbers each head has in its query, key and value. 128 by default, at least 2.

The head size must equal the sum of the rotary axes. The number of parameters grows with heads · head_dim. Small networks do well with 2 heads of 32 numbers.

### Text tokens in front (txt_len) {#txt_len}

How many of the sequence's first tokens are text. 512 by default, as in FLUX.1 [schnell]; at least 0.

The weights are shared here, so txt_len sets only the positions: the first txt_len tokens get (0, 0, 0), and the following ones count as the picture and are laid out by rows and columns. The number must be smaller than the sequence's length. At 0 the whole sequence is the picture. The block cannot check whether the number matches the real number of text tokens — keep an eye on it yourself.

### MLP width (× token size) (mlp_ratio) {#mlp_ratio}

How many times wider than the token the MLP's hidden layer is. 4.0 by default, at least 0.1.

The width is D · mlp_ratio with the fraction dropped. There is one MLP here for the whole sequence, and it works next to attention.

### Rotary axes (axes) {#axes}

How the head's numbers are split between the position axes. 16, 56, 56 by default: time, row, column; together 128, the head size.

Each number says how many of the head's numbers rotate by its axis. All are even and at least 2. Picture tokens get the position (0, row, column) if their count is a whole number squared, and text tokens get (0, 0, 0). For a head of 32 numbers, 8, 12, 12 does well. More on the rotation in the [Double-stream block](layer/DoubleStreamBlock#axes) section.

### RoPE base (theta) {#theta}

It sets how fast the pairs rotate. 10,000 by default, at least 1.

The first pair of each axis turns 1 radian per position step, the last almost θ times slower. The base is usually left alone.

## Limits

- **Two inputs in a strict order:** the first connection is the sequence (L, D), the second the condition vector (C). With a different number of connections the build stops with an error. A swapped order can build silently: "auto" turns the vector into a sequence of one token and flattens the sequence into a vector. Check the labels on the connections.
- **Fewer text tokens than tokens in all.** Otherwise the error is "the sequence has L tokens, not more than its txt_len text tokens", with a hint to join the text and the picture with a Concat first.
- **The rotary axes are even and add up to the head size.** Otherwise the error is "the rotary axes … must be even and add up to the head size …".
- **What is not checked.** Whether txt_len is right and whether the text comes first. If the number of picture tokens is not a whole number squared, the positions run in order along the last axis, with no rows and columns, and there is no error.
- **Attention without a mask.** Every token sees all the others; the work grows as the square of the length.
- **It trains only as part of a diffusion network:** a noisy picture, an Input [1] with the timestep into a Timestep embedding and, if you like, an Input [1] with the class into an Embedding. A network with a separate text input is only built, run and exported here. For training here, leave the Timestep embedding's "Time factor" at 1: training feeds steps from 0 to 999, while a factor of 1000 is meant for steps from 0 to 1, as in FLUX.
- **Size.** One FLUX.1 block has 141,591,808 parameters: such networks are only built and inspected here. Training and "Run once" work up to 25 million parameters.

## How it works

Let D be the token size, C the condition's length, inner = heads · head_dim, h = D · mlp_ratio with the fraction dropped.

**1. Modulation.** SiLU(c) → Linear(C → 3 · D) → shift, scale, gate — one set for the whole block:

> u = LN(x) · (1 + scale) + shift

**2. One Linear for everything.** A Linear(D → 3 · inner + h) makes from every token the query, the key, the value and the MLP's input at once. They are cut apart.

**3. Attention and MLP side by side.** The queries and keys are split into heads, evened out by an [RMSNorm](layer/RMSNorm) and rotated by RoPE — just as in the [double-stream block](layer/DoubleStreamBlock). Attention runs over the whole sequence with no mask. At the same time the MLP's input goes through [GELU](layer/GELU) (the tanh version).

**4. Back to the token size.** The attention's answer (inner numbers) and the MLP's answer (h numbers) are joined, and a Linear(inner + h → D) brings back the size D:

> x ← x + gate · Linear(join(attention(u), GELU(mlp(u))))

**Shapes.** Tokens (L, D) and condition (C) → output (L, D). Inside: (L, 3 · inner + h) after the first Linear, (heads, L, head_dim) in the heads, (L, inner + h) before the last Linear.

**Parameters.**

> modulation 3 · C · D + 3D; Linear1 D · (3 · inner + h) + 3 · inner + h; Linear2 (inner + h) · D + D; RMSNorm of q and k 2 · head_dim. In all 3 · C · D + 4 · D · inner + 2 · D · h + 3 · inner + h + 4D + 2 · head_dim.

With D = C = 64, 2 heads of 32 and mlp_ratio 4 that is 62,208 — 2.4 times fewer than the 149,504 of a double-stream block of the same sizes. FLUX.1 has 141,591,808 per block, 5,380,488,704 for its 38 blocks. The number of parameters does not depend on txt_len, the axes or θ.

**Starting values.** The Linears get PyTorch's usual random weights, the RMSNorms ones. The gates are not zeroed.

**Training.** All the weights learn; the same weights learn from both the text tokens and the picture tokens.

**What the editor does.**

- It checks the number of connections and the shapes, the rotary axes and that txt_len is below the sequence's length.
- It labels the connections with the inputs' names; inside a Block (repeat) it hands the condition to every repetition.
- On [export to PyTorch](train/export) the layer becomes a line like `SingleStreamBlock(dim=64, cond_dim=64, heads=2, head_dim=32, txt_len=1, mlp_ratio=4.0, axes_dims=[8, 12, 12], theta=10000.0)`, and the class's code is copied into the file whole.

```python
import torch
import torch.nn as nn

D, inner, h = 64, 64, 256
linear1 = nn.Linear(D, 3 * inner + h)     # q, k, v and the MLP's input in one layer
linear2 = nn.Linear(inner + h, D)         # attention and MLP back in one layer
u = torch.randn(1, 50, D)                 # 50 tokens
qkv, mlp = torch.split(linear1(u), [3 * inner, h], dim=-1)
print(qkv.shape, mlp.shape)               # torch.Size([1, 50, 192]) torch.Size([1, 50, 256])
```

## Examples

### Simple example: a digit by class with one single-stream block {#example-simple}

The same design as the [double-stream block's simple example](layer/DoubleStreamBlock#example-simple), but with a single-stream block. The digit's class is a token of 64 numbers at the start of the sequence, followed by the picture's 49 patches: [50, 64]. The condition is the timestep. The block, with txt_len 1, puts the class token at (0, 0, 0) and lays the patches out on a 7×7 grid. [Slice tokens](layer/SliceTokens) drops the class token, and a Linear and [Unpatchify](layer/Unpatchify) put the noise picture together.

```mlc-graph
{
  "nodes": [
    {"id": "noisy", "type": "Input", "params": {"shape": [1, 28, 28], "name": "noisy digit"}},
    {"id": "patches", "type": "PatchEmbed", "params": {"patch_size": 4, "dim": 64, "position": "none"}},
    {"id": "label", "type": "Input", "params": {"shape": [1], "name": "class"}},
    {"id": "class_token", "type": "Embedding", "params": {"num_embeddings": 11, "embedding_dim": 64}},
    {"id": "joint", "type": "Concat", "params": {"dim": 0}},
    {"id": "timestep", "type": "Input", "params": {"shape": [1], "name": "timestep"}},
    {"id": "t_embed", "type": "TimestepEmbedding", "params": {"dim": 64}},
    {"id": "block", "type": "SingleStreamBlock", "params": {"heads": 2, "head_dim": 32, "txt_len": 1, "axes": [8, 12, 12]}},
    {"id": "image_only", "type": "SliceTokens", "params": {"start": 1}},
    {"id": "to_pixels", "type": "Linear", "params": {"out_features": 16, "per_token": true}},
    {"id": "unpatchify", "type": "Unpatchify", "params": {"patch_size": 4, "channels": 1}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["noisy", "patches"], ["label", "class_token"], ["class_token", "joint"], ["patches", "joint"], ["timestep", "t_embed"], ["joint", "block"], ["t_embed", "block"], ["block", "image_only"], ["image_only", "to_pixels"], ["to_pixels", "unpatchify"], ["unpatchify", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 85648, "out": [1, 28, 28], "shapes": {"joint": [50, 64], "block": [50, 64], "image_only": [49, 64], "unpatchify": [1, 28, 28]}}
}
```

After "Build" the block has 62,208 parameters and the whole network 85,648 — against 172,944 with the double-stream block. The editor recognises diffusion with a class in this design: in training it swaps the class for "no class" in about one example in ten, and after every epoch it draws one digit of each class. Compare how both networks learn with the same settings: the single-stream one has fewer weights, and the class token goes through the same weights as the patches.

### Advanced example: a FLUX-style stack for MNIST {#example-advanced}

Here a stack like FLUX's is built, only small and trainable on digits. The class comes in twice, as the text does in FLUX. As a token at the start of the sequence — the way FLUX feeds T5's text tokens. And as part of the condition: an [Add](layer/Add) adds the class vector to the timestep vector — the way FLUX adds CLIP's text summary to the timestep. First comes one [double-stream block](layer/DoubleStreamBlock), then two single-stream ones in a [Block (repeat)](layer/Repeat). Then [Slice tokens](layer/SliceTokens) keeps the 49 patches, and an [Adaptive LayerNorm](layer/AdaLayerNorm) evens them out by the same condition before the last Linear.

```mlc-graph
{
  "nodes": [
    {"id": "noisy", "type": "Input", "params": {"shape": [1, 28, 28], "name": "noisy digit"}},
    {"id": "patches", "type": "PatchEmbed", "params": {"patch_size": 4, "dim": 64, "position": "none"}},
    {"id": "label", "type": "Input", "params": {"shape": [1], "name": "class"}},
    {"id": "class_token", "type": "Embedding", "params": {"num_embeddings": 11, "embedding_dim": 64}},
    {"id": "joint", "type": "Concat", "params": {"dim": 0}},
    {"id": "timestep", "type": "Input", "params": {"shape": [1], "name": "timestep"}},
    {"id": "t_embed", "type": "TimestepEmbedding", "params": {"dim": 64}},
    {"id": "condition", "type": "Add", "params": {}},
    {"id": "double", "type": "DoubleStreamBlock", "params": {"heads": 2, "head_dim": 32, "txt_len": 1, "axes": [8, 12, 12]}},
    {"id": "singles", "type": "Repeat", "params": {"repeat": 2, "layers": [{"type": "SingleStreamBlock", "params": {"heads": 2, "head_dim": 32, "txt_len": 1, "axes": [8, 12, 12]}}]}},
    {"id": "image_only", "type": "SliceTokens", "params": {"start": 1}},
    {"id": "final_norm", "type": "AdaLayerNorm", "params": {}},
    {"id": "to_pixels", "type": "Linear", "params": {"out_features": 16, "per_token": true}},
    {"id": "unpatchify", "type": "Unpatchify", "params": {"patch_size": 4, "channels": 1}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["noisy", "patches"], ["label", "class_token"], ["class_token", "joint"], ["patches", "joint"], ["timestep", "t_embed"], ["t_embed", "condition"], ["class_token", "condition"], ["joint", "double"], ["condition", "double"], ["double", "singles"], ["condition", "singles"], ["singles", "image_only"], ["image_only", "final_norm"], ["condition", "final_norm"], ["final_norm", "to_pixels"], ["to_pixels", "unpatchify"], ["unpatchify", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 305680, "out": [1, 28, 28], "shapes": {"joint": [50, 64], "condition": [64], "double": [50, 64], "singles": [50, 64], "image_only": [49, 64], "final_norm": [49, 64]}}
}
```

After "Build": the double-stream block has 149,504 parameters, the two single-stream ones 124,416, the Adaptive LayerNorm 8,320, the whole network 305,680. The connection from the Embedding to the Add flattens the token [1, 64] into a vector [64] by itself — "auto" does it. The network trains as diffusion with a class, and once trained, the "Draw with your model" panel draws a digit of the class you pick; a guidance above 1 pulls the picture harder towards the class. Try 4 repetitions in `singles` instead of 2: there are twice as many single-stream blocks while the double-stream one stays alone — as in FLUX, which has twice as many single-stream blocks.
