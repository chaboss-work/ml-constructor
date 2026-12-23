---
id: layer/DoubleStreamBlock
title: Double-stream block (FLUX) — separate weights for text and picture, joint attention
summary: A FLUX block: text and picture tokens go as one sequence [text; picture], each part with weights of its own but one shared attention; RoPE rotation tells where each token stands.
group: layer/diffusion
order: 100
keywords: FLUX, double-stream block, MMDiT, joint attention, RoPE, rotary, axes, txt_len, text-to-image
---

## What it is

FLUX is a model that draws a picture from a text. Like DiT, it removes noise step by step, but it also reads a text. For FLUX the text and the picture are one sequence of tokens: first the text's tokens, then the picture's patch tokens.

The double-stream block is the first part of the FLUX stack. "Double-stream" means the text and the picture have weights of their own: their own normalizations, their own queries, keys and values, their own MLP — as if they were two separate transformers. Their attention, though, is shared: every picture token sees all the text tokens, and every text token sees the whole picture. That is how the picture follows the text.

As with the [DiT block](layer/DiTBlock), a condition steers the block — a vector holding the diffusion timestep; in FLUX a summary of the whole text is added to it. The block learns where each token stands not from a position table but by rotating vectors (RoPE): a picture token is rotated by angles that depend on its row and column.

## Why you need it

- **FLUX-style text-to-image denoisers.** Double-stream blocks come first: FLUX.1 has 19 of them, followed by 38 [single-stream](layer/SingleStreamBlock) ones.
- **Generation that must follow a sequence:** a text, a set of prompt tokens, a class token.
- **Taking FLUX apart.** The FLUX.1 flagship is in the palette.

When not to use it:

- With no prompt, only a condition vector, the [DiT block](layer/DiTBlock) is simpler.
- For fewer weights, use the [Single-stream block](layer/SingleStreamBlock): it has one set of weights for the whole sequence. FLUX puts it after the double-stream ones.
- If the picture is easier to handle with convolutions, a [U-Net](layer/UNet2D) with a context will do.

## How to use it

1. Find **Double-stream block (FLUX)** in the palette on the left, in the "Generative" family, or type its name into the search box. A click puts the layer on the canvas.
2. Build the sequence [text; picture] with a [Concat](layer/Concat) on axis 0: the text's tokens on the first connection, the picture's on the second. Both parts need the same token size; usually a [Linear](layer/Linear) with "Every position" on evens it out. A [Patch embedding](layer/PatchEmbed) with its position table set to none can make the picture tokens: the block gives the positions itself.
3. Feed this sequence into the "tokens" input with the first connection, and the condition vector into "condition" with the second. The condition is usually a [Timestep embedding](layer/TimestepEmbedding), to which an [Add](layer/Add) layer can add other vectors.
4. In "Text tokens in front", say how many text tokens open the sequence.
5. Check the rotary axes: even numbers that add up to the head size.
6. For several blocks, put the block inside a [Block (repeat)](layer/Repeat).
7. After the blocks keep only the picture's tokens: [Slice tokens](layer/SliceTokens) with "From token" equal to the number of text tokens. Then come an [Adaptive LayerNorm](layer/AdaLayerNorm), a Linear and [Unpatchify](layer/Unpatchify).
8. Press **Build**. The connections into the block get the labels "tokens" and "condition".

### Heads (heads) {#heads}

How many heads attention is split into. 24 by default, as in FLUX.1; at least 1.

Unlike the DiT block, the head size is set separately here. The attention's width is heads · head_dim; it need not equal the token size D: the block itself turns a token of D numbers into queries, keys and values of that width and back. In FLUX.1, 24 · 128 = 3,072 — exactly the token size.

### Head size (head_dim) {#head_dim}

How many numbers each head has in its query, key and value. 128 by default, at least 2.

The head size must equal the sum of the rotary axes: the rotation splits the head's numbers between the axes. The number of parameters grows with heads · head_dim. Small networks do well with 2 heads of 32 numbers.

### Text tokens in front (txt_len) {#txt_len}

How many of the sequence's first tokens are text. 512 by default, as in FLUX.1 [schnell]; at least 0. With 0 there is no text: every token is the picture and goes through the picture stream's weights.

The first txt_len tokens go through the text stream's weights and get the position (0, 0, 0) — the block does not rotate them. The rest are the picture. The number must be smaller than the sequence's length, or there is an error. Whether it matches the real number of text tokens the block cannot check — keep an eye on it yourself. Use at least 1: at 0 the text stream gets no tokens at all.

### MLP width (× token size) (mlp_ratio) {#mlp_ratio}

How many times wider than the token the MLP's hidden layer is. 4.0 by default, at least 0.1.

There are two MLPs here — one for the text, one for the picture — and each widens the token to D · mlp_ratio numbers (the fraction dropped) and narrows it back.

### Rotary axes (axes) {#axes}

How the head's numbers are split between the position axes. 16, 56, 56 by default: time, row, column; together 128, the head size.

Each number says how many of the head's numbers rotate by its axis. All of them are even (numbers rotate in pairs) and at least 2. With three axes, the picture tokens get the position (0, row, column) if their count is a whole number squared, and the text tokens get (0, 0, 0). The "time" axis is 0 for every token here, so its part of the head never rotates. For a head of 32 numbers, 8, 12, 12 does well, as in the library's mini FLUX.

### RoPE base (theta) {#theta}

It sets how fast the pairs rotate. 10,000 by default, at least 1.

For an axis of d numbers the pairs rotate at frequencies from 1 (the first pair turns 1 radian per row) down to almost 1/θ (the last barely moves). Fast pairs tell neighbouring places apart, slow ones distant places. A bigger θ makes the last pairs slower. The base is usually left alone.

## Limits

- **Two inputs in a strict order:** the first connection is the sequence (L, D), the second the condition vector (C). With a different number of connections the build stops with an error. A swapped order can build silently: an "auto" connection turns the vector into a sequence of one token and flattens the sequence into a vector. Check the labels on the connections.
- **Fewer text tokens than tokens in all.** If txt_len is not below the sequence's length, the error is "the sequence has L tokens, not more than its txt_len text tokens", with a hint to join the text and the picture with a Concat first.
- **The rotary axes are even and add up to the head size.** Otherwise the error is "the rotary axes … must be even and add up to the head size …", with the hint "E.g. 16, 56, 56 for heads of 128."
- **What is not checked.** The block does not know whether txt_len is right or whether the text comes first in the Concat. Get it wrong and the parts split in the wrong place, and the network computes the wrong thing. If the number of picture tokens is not a whole number squared, the positions simply run in order along the last axis, with no rows and columns, and there is no error.
- **Attention without a mask.** Every token sees all the others; the work grows as the square of the length. In FLUX.1 that is 512 text tokens and 4,096 picture tokens — 4,608.
- **It trains only as part of a diffusion network** — like the [DiT block](layer/DiTBlock#example-simple): a noisy picture, an Input [1] with the timestep into a Timestep embedding and, if you like, an Input [1] with the class into an Embedding. Training here cannot fill a separate text input: such a network is only built, run and exported.
- **The diffusion timestep.** Training here feeds whole steps from 0 to 999. A Timestep embedding's "Time factor" of 1000 is meant for steps from 0 to 1, as in the real FLUX, so for training here leave the factor at 1.
- **Size.** One FLUX.1 block has 339,831,296 parameters, the whole FLUX.1 [schnell] 11,891,178,560. Such networks are only built and inspected here: training and "Run once" work up to 25 million parameters.

## How it works

Let t = txt_len, D the token size, C the condition's length, inner = heads · head_dim.

**1. Splitting.** The sequence is cut into the text x_txt (the first t tokens) and the picture x_img (the rest).

**2. Each stream's own weights.** Each stream has its own modulation: SiLU(c) → Linear(C → 6 · D) → shift₁, scale₁, gate₁, shift₂, scale₂, gate₂. Then

> h = LN(x) · (1 + scale₁) + shift₁; q, k, v = Linear(D → 3 · inner)(h)

q, k and v are split into heads of head_dim numbers, and an [RMSNorm](layer/RMSNorm) evens out each head's q and k so that the attention scores do not blow up.

**3. Joint attention.** The queries, keys and values of both streams are put one after the other: [text; picture]. q and k are rotated by RoPE. Every token compares its query with the keys of all tokens, softmax turns the scores into shares, and the token gets a blend of the values. There is no mask.

**4. Back to the streams.** The attention's result is cut again into text and picture, and each stream, with its own weights, does:

> x ← x + gate₁ · proj(attention); x ← x + gate₂ · fc2(GELU(fc1(LN(x) · (1 + scale₂) + shift₂)))

**5. The output** is [text; picture] again, of the same shape (L, D).

**RoPE.** Every token has three coordinates: a text token (0, 0, 0), picture token number k on a grid of side g (0, k // g, k % g). An axis of d numbers gives d / 2 frequencies ω = 1 / θ^(2j / d), j = 0, 1, …, d / 2 − 1, and a pair's angle is coordinate · ω. Neighbouring numbers of a query and a key (x₀, x₁), (x₂, x₃)… are rotated like a point on a plane:

> (x₀, x₁) → (x₀ · cos φ − x₁ · sin φ, x₀ · sin φ + x₁ · cos φ)

After this rotation the product of a query and a key depends on how far apart the tokens are by row and column, not on where they stand. The values v are not rotated.

**Parameters.** With h = D · mlp_ratio, the fraction dropped:

> per stream: modulation 6 · C · D + 6D; qkv 3 · D · inner + 3 · inner; RMSNorm of q and k 2 · head_dim; proj inner · D + D; fc1 D · h + h; fc2 h · D + D. Per block: 2 · (6 · C · D + 4 · D · inner + 2 · D · h + 3 · inner + h + 8D + 2 · head_dim).

With D = C = 64, 2 heads of 32 and mlp_ratio 4 that is 74,752 per stream and 149,504 per block. FLUX.1 (D = C = 3,072, 24 heads of 128) has 339,831,296 per block, 6,456,794,624 for its 19 blocks. The number of parameters does not depend on txt_len, the axes or θ.

**Starting values.** The Linears get PyTorch's usual random weights, the RMSNorms ones. Unlike the DiT block, the gates are not zeroed: the block changes the tokens from the very start.

**Training.** All the weights of both streams learn. The text stream learns only from the first txt_len tokens, the picture stream from the rest.

**What the editor does.**

- It checks the number of connections and the shapes, the rotary axes and that txt_len is below the sequence's length.
- It labels the connections with the inputs' names; inside a Block (repeat) it hands the condition to every repetition.
- On [export to PyTorch](train/export) the layer becomes a line like `DoubleStreamBlock(dim=64, cond_dim=64, heads=2, head_dim=32, txt_len=1, mlp_ratio=4.0, axes_dims=[8, 12, 12], theta=10000.0)`, and the class's code is copied into the file whole.

```python
import torch

def rope(x, angle):                      # x: (..., d), angle: (..., d / 2)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    cos, sin = angle.cos(), angle.sin()
    return torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1).flatten(-2)

q, k = torch.randn(4), torch.randn(4)
w = torch.tensor([1.0, 0.01])            # two frequencies
a = (rope(q, 3 * w) * rope(k, 5 * w)).sum()   # places 3 and 5
b = (rope(q, 7 * w) * rope(k, 9 * w)).sum()   # places 7 and 9: the same gap
print(torch.allclose(a, b, atol=1e-5))   # True
```

## Examples

### Simple example: a digit by class, with the class as the "text" {#example-simple}

The network learns to draw an MNIST digit by its class number, and it takes the class the way FLUX takes a text — as a token at the start of the sequence. Patch embedding cuts the noisy picture into 49 patches of 4×4, with no position table. An [Embedding](layer/Embedding) with 11 rows turns the class into one token of 64 numbers (the spare row means "no class"). A [Concat](layer/Concat) puts it first: [50, 64]. The condition is the timestep alone. The block, with txt_len 1, looks at the class through the joint attention. [Slice tokens](layer/SliceTokens) drops the class token, and a Linear and [Unpatchify](layer/Unpatchify) put the noise picture together.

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
    {"id": "block", "type": "DoubleStreamBlock", "params": {"heads": 2, "head_dim": 32, "txt_len": 1, "axes": [8, 12, 12]}},
    {"id": "image_only", "type": "SliceTokens", "params": {"start": 1}},
    {"id": "to_pixels", "type": "Linear", "params": {"out_features": 16, "per_token": true}},
    {"id": "unpatchify", "type": "Unpatchify", "params": {"patch_size": 4, "channels": 1}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["noisy", "patches"], ["label", "class_token"], ["class_token", "joint"], ["patches", "joint"], ["timestep", "t_embed"], ["joint", "block"], ["t_embed", "block"], ["block", "image_only"], ["image_only", "to_pixels"], ["to_pixels", "unpatchify"], ["unpatchify", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 172944, "out": [1, 28, 28], "shapes": {"patches": [49, 64], "class_token": [1, 64], "joint": [50, 64], "block": [50, 64], "image_only": [49, 64], "unpatchify": [1, 28, 28]}}
}
```

After "Build" you see the length change: [49, 64] and [1, 64] → [50, 64] → the block → [49, 64]. The block has 149,504 parameters; the whole network has 172,944. The picture's patches form a 7×7 grid, so RoPE rotates them by row and column, while the class token stands at (0, 0, 0). The editor recognises diffusion with a class in this design and trains it just like the [network with a DiT block](layer/DiTBlock#example-advanced): after every epoch it draws one digit of each class. Swap the connections into `joint`, and the class token ends up last: the network still builds, but the block takes the picture's first patch for the "text".

### Advanced example: the library's mini FLUX.1 [schnell] {#example-advanced}

This is the mini version of the FLUX.1 flagship from the palette, built like the real FLUX. The picture arrives as ready tokens: 16 tokens of 16 numbers. The text is 8 tokens of 32 numbers (in FLUX the T5 text model makes them), and the text's summary is a vector of 16 numbers (in FLUX it comes from CLIP). Linears bring everything to 64 numbers. The condition is the timestep (a [Timestep embedding](layer/TimestepEmbedding) with a factor of 1000: FLUX's steps run from 0 to 1) plus the text's summary through Linear → [SiLU](layer/SiLU) → Linear. The sequence [8 text tokens; 16 picture tokens] goes through 2 double-stream and 2 single-stream blocks, and then only the picture's tokens are kept.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [16, 16], "name": "image tokens"}},
    {"id": "img_in", "type": "Linear", "params": {"out_features": 64, "per_token": true}},
    {"id": "text", "type": "Input", "params": {"shape": [8, 32], "name": "text (T5)"}},
    {"id": "txt_in", "type": "Linear", "params": {"out_features": 64, "per_token": true}},
    {"id": "pooled", "type": "Input", "params": {"shape": [16], "name": "pooled text (CLIP)"}},
    {"id": "vec_in", "type": "Linear", "params": {"out_features": 64}},
    {"id": "vec_act", "type": "SiLU", "params": {}},
    {"id": "vec_out", "type": "Linear", "params": {"out_features": 64}},
    {"id": "timestep", "type": "Input", "params": {"shape": [1], "name": "timestep"}},
    {"id": "time_in", "type": "TimestepEmbedding", "params": {"dim": 64, "freq_dim": 256, "time_factor": 1000.0}},
    {"id": "condition", "type": "Add", "params": {}},
    {"id": "joint", "type": "Concat", "params": {"dim": 0}},
    {"id": "double_blocks", "type": "Repeat", "params": {"repeat": 2, "layers": [{"type": "DoubleStreamBlock", "params": {"heads": 2, "head_dim": 32, "txt_len": 8, "mlp_ratio": 4.0, "axes": [8, 12, 12], "theta": 10000.0}}]}},
    {"id": "single_blocks", "type": "Repeat", "params": {"repeat": 2, "layers": [{"type": "SingleStreamBlock", "params": {"heads": 2, "head_dim": 32, "txt_len": 8, "mlp_ratio": 4.0, "axes": [8, 12, 12], "theta": 10000.0}}]}},
    {"id": "image_only", "type": "SliceTokens", "params": {"start": 8}},
    {"id": "final_norm", "type": "AdaLayerNorm", "params": {}},
    {"id": "final", "type": "Linear", "params": {"out_features": 16, "per_token": true}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["image", "img_in"], ["text", "txt_in"], ["pooled", "vec_in"], ["vec_in", "vec_act"], ["vec_act", "vec_out"], ["timestep", "time_in"], ["time_in", "condition"], ["vec_out", "condition"], ["txt_in", "joint"], ["img_in", "joint"], ["joint", "double_blocks"], ["condition", "double_blocks"], ["double_blocks", "single_blocks"], ["condition", "single_blocks"], ["single_blocks", "image_only"], ["image_only", "final_norm"], ["condition", "final_norm"], ["final_norm", "final"], ["final", "out"]],
  "expect": {"params": 461840, "out": [16, 16], "shapes": {"joint": [24, 64], "condition": [64], "double_blocks": [24, 64], "single_blocks": [24, 64], "image_only": [16, 64], "final": [16, 16]}}
}
```

After "Build" you see [24, 64] through all the blocks, [16, 64] after the slice and [16, 16] at the output — the same shape as the picture tokens coming in. The two double-stream blocks have 299,008 parameters, the two single-stream ones 124,416, the whole network 461,840. It cannot train here: diffusion training cannot fill the "text (T5)" and "pooled text (CLIP)" inputs. It is built, run once on random inputs — the timestep is then drawn from 0 to 1, as for FLUX — and exported. The real size of FLUX.1 can be inspected in the flagship in the [palette](canvas/palette).
