---
id: layer/DiTBlock
title: DiT block — a transformer block steered by a condition
summary: A layer of the DiT diffusion transformer: self-attention and an MLP, each steered by a condition vector (the timestep and the class) through adaLN-Zero; at the start of training the block changes nothing.
group: layer/diffusion
order: 90
keywords: DiT, DiT block, diffusion transformer, adaLN, adaLN-Zero, condition, timestep, class, conditioning
---

## What it is

A diffusion model learns to remove noise from a picture. It is shown a picture with noise mixed in and a diffusion timestep — a number that tells how much noise was mixed in. The model answers what that noise is. It draws the other way round: it starts from pure noise and removes it step by step.

DiT (Diffusion Transformer) is such a model built from a transformer, and a DiT block is one of its layers. Inside it is like an ordinary transformer block: attention, in which tokens look at each other, and an MLP, which reworks every token on its own. The difference is that a condition steers every part — a vector holding the timestep and, if you want, a class ("draw a three"). From the condition the block works out how far to shift and stretch the tokens' numbers and how wide to open each part's "gate".

At the start of training the gates are shut, and the block passes the tokens through unchanged. This trick is called adaLN-Zero. Thanks to it, even deep stacks of such blocks train steadily.

## Why you need it

- **Diffusion transformers.** DiT is built this way, and Stable Diffusion 3 and Sora stand on the same design. The DiT flagship is in the palette.
- **Drawing by class.** MNIST digits, for example: the condition says both how much noise is left and which digit to draw.
- **Any transformer that must behave differently depending on one vector** — a time, a class, a setting.

When not to use it:

- With no condition, an ordinary [Attention block](layer/AttentionBlock) and [MLP block](layer/MLPBlock) are enough.
- If the condition is a text — a sequence of tokens — the DiT block cannot read it: it takes one vector only. For a text, use the [FLUX double-stream block](layer/DoubleStreamBlock), where the text stands in one sequence with the picture, a [cross-attention block](layer/CrossAttentionBlock), or a [U-Net](layer/UNet2D) with a context.
- If the picture is easier to handle with convolutions, use a [U-Net](layer/UNet2D).

## How to use it

1. Find **DiT block** in the palette on the left, in the "Generative" family, or type its name into the search box. A click puts the layer on the canvas.
2. Feed it tokens. Usually that is a [Patch embedding](layer/PatchEmbed) with a sincos position table and no class token. This connection must come **first** — it goes into the "tokens" input.
3. Feed the condition with the **second** connection — into the "condition" input. The condition is a vector: an Input [1] with the timestep → a [Timestep embedding](layer/TimestepEmbedding). To add a class, run an Input [1] with the class into an [Embedding](layer/Embedding) and add its vector to the timestep's with an [Add](layer/Add) layer.
4. For several blocks, put the block inside a [Block (repeat)](layer/Repeat). Every repetition gets the condition, and each has weights of its own.
5. After the blocks usually come an [Adaptive LayerNorm](layer/AdaLayerNorm) (it needs the condition too), a [Linear](layer/Linear) with "Every position" on and p·p·c outputs, [Unpatchify](layer/Unpatchify) and an [Output](layer/Output) with "Any shape".
6. Press **Build**. The connections get the labels "tokens" and "condition" — check that they sit where they should.

### Heads (heads) {#heads}

How many parts attention is split into. 16 by default, as in DiT-XL/2; at least 1.

The token size D must divide by the number of heads: each head works with its own D / heads numbers and decides for itself which tokens to look at. For a token of 64 numbers, 4 heads of 16 numbers each are handy. The number of heads does not change the number of parameters, only how attention splits the token.

### MLP width (× token size) (mlp_ratio) {#mlp_ratio}

How many times wider than the token the MLP's hidden layer is. 4.0 by default, at least 0.1.

The hidden layer's width is D · mlp_ratio with the fraction dropped: 256 for D = 64 and 4.0. The MLP's weights grow with it: about 2 · D · width.

### Norm epsilon (eps) {#eps}

A small number the normalization adds to the spread of a token's numbers so as never to divide by zero. 0.000001 by default, as in DiT; at least 0. It is usually left alone.

## Limits

- **Two inputs in a strict order.** The first connection is the tokens (L, D), the second the condition (C). With a different number of connections the build stops with an error and a hint about the order.
- **A swapped order can build silently.** An "auto" connection turns the condition vector into a sequence of one token and flattens the token sequence into a long vector. The network builds but computes the wrong thing. So after "Build", look at the "tokens" and "condition" labels on the connections. When the shapes do not fit, the editor itself offers to reconnect the inputs in the right order.
- **The condition is one vector per example.** Its length C can be anything: the block learns its own step from C numbers to 6 · D. An "auto" connection flattens a sequence (a text, say) into one long vector; if you mean one vector, reduce it explicitly with a [Sequence → one vector](edge/seq_pool) connection.
- **The token size divides by the number of heads.** Otherwise the error is "token size D does not split into h heads", with buttons for the nearest numbers that fit.
- **Attention without a mask.** Every token sees all the others, and attention's work grows as the square of the number of tokens.
- **It trains only as part of a diffusion network.** An Output with "Any shape", one input of the output's shape (the noisy picture), one Input [1] into a Timestep embedding and, if you like, one Input [1] with the class into an Embedding. No other inputs. Otherwise the network is only built, run and exported.
- **Size.** A network of more than 25 million parameters neither trains nor runs here. One DiT-XL/2 block alone has 23,905,152. On the online version of the site the network trains only in [Google Colab](train/colab).

## How it works

**The condition → six vectors.** The condition c (C numbers) goes through [SiLU](layer/SiLU) — the smooth function x · sigmoid(x) — and through a Linear(C → 6 · D). Out come six vectors of D numbers: shift₁, scale₁, gate₁ for attention and shift₂, scale₂, gate₂ for the MLP.

**Modulation.** A LayerNorm with no weights of its own evens out each token's numbers: it subtracts their mean and divides by their spread (with eps). Then the condition stretches and shifts them:

> modulate(x) = LN(x) · (1 + scale) + shift

**The attention branch.**

> h = LN(x) · (1 + scale₁) + shift₁; x ← x + gate₁ · proj(attention(h))

Attention: a Linear(D → 3 · D) makes a query q, a key k and a value v out of every token; they are split into heads of D / heads numbers. In each head a token compares its query with the keys of all tokens, softmax turns the scores into shares, and the token gets a blend of the values. The heads are joined, and a Linear(D → D), proj, brings the size back to D.

**The MLP branch.**

> h = LN(x) · (1 + scale₂) + shift₂; x ← x + gate₂ · fc2(GELU(fc1(h)))

fc1 widens the token to D · mlp_ratio, [GELU](layer/GELU) (the tanh version) bends the numbers, and fc2 narrows it back to D.

**Shapes.** Tokens (L, D) and condition (C) → output (L, D). Inside: (L, 3 · D) after qkv, (heads, L, D / heads) in the heads, (L, D · mlp_ratio) in the MLP.

**Parameters.** With h the MLP's width:

> qkv 3D² + 3D; proj D² + D; fc1 D · h + h; fc2 h · D + D; adaLN 6 · C · D + 6D. In all 4D² + 2 · D · h + 6 · C · D + 11D + h.

With D = C = 64 and h = 256 that is 74,688. If C = D and mlp_ratio is 4, the formula shrinks to 18D² + 15D. DiT-XL/2 has D = 1,152: 23,905,152 per block, 669,344,256 for its 28 blocks, 675,129,632 for the whole DiT-XL/2.

**Starting values.** adaLN's weights and biases are zeros. So all six vectors are zero, the gates are shut and the block returns the tokens unchanged. The other Linears get PyTorch's usual random weights.

**Training.** While the gates are shut, the attention and MLP weights do not affect the output, so at the first step only adaLN's weights get a gradient — the correction training makes to each weight. The gates open a little, and the rest start to learn. A stack of blocks starts as "do nothing", and each block adds its share bit by bit.

**What the editor does.**

- It checks the number of connections, that the first carries a sequence and the second a vector, and that the number of heads divides the token size.
- It labels the connections with the inputs' names.
- Inside a Block (repeat) it hands the same condition to every repetition.
- On [export to PyTorch](train/export) the layer becomes a line like `DiTBlock(dim=64, cond_dim=64, heads=4, mlp_ratio=4.0, eps=1e-06)`, and the code of the `DiTBlock` class is copied into the file whole.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

D, C = 64, 64
adaLN = nn.Linear(C, 6 * D)
nn.init.zeros_(adaLN.weight)                 # adaLN-Zero: weights and biases at zero
nn.init.zeros_(adaLN.bias)
c = torch.randn(1, C)                        # the condition: timestep and class
s1, sc1, g1, s2, sc2, g2 = adaLN(F.silu(c)).chunk(6, dim=-1)
print(g1.abs().max(), g2.abs().max())        # tensor(0.) tensor(0.) — the gates are shut
```

## Examples

### Simple example: a DiT draws MNIST digits {#example-simple}

The network learns to draw digits out of noise, with no class. The "noisy digit" input is a digit with noise mixed in; the "timestep" input is the step number t: the bigger, the more noise. Patch embedding cuts the 28×28 picture into 49 patches of 4×4 and makes a token of 64 numbers out of each. A [Timestep embedding](layer/TimestepEmbedding) turns t into a vector of 64 numbers — the condition. The DiT block removes noise by that condition. A [Linear](layer/Linear) makes 16 pixels out of each token, and [Unpatchify](layer/Unpatchify) puts together a 28×28 picture — the estimate of the noise.

```mlc-graph
{
  "nodes": [
    {"id": "noisy", "type": "Input", "params": {"shape": [1, 28, 28], "name": "noisy digit"}},
    {"id": "patches", "type": "PatchEmbed", "params": {"patch_size": 4, "dim": 64, "position": "sincos"}},
    {"id": "timestep", "type": "Input", "params": {"shape": [1], "name": "timestep"}},
    {"id": "t_embed", "type": "TimestepEmbedding", "params": {"dim": 64}},
    {"id": "block", "type": "DiTBlock", "params": {"heads": 4}},
    {"id": "to_pixels", "type": "Linear", "params": {"out_features": 16, "per_token": true}},
    {"id": "unpatchify", "type": "Unpatchify", "params": {"patch_size": 4, "channels": 1}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["noisy", "patches"], ["timestep", "t_embed"], ["patches", "block"], ["t_embed", "block"], ["block", "to_pixels"], ["to_pixels", "unpatchify"], ["unpatchify", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 100560, "out": [1, 28, 28], "shapes": {"patches": [49, 64], "t_embed": [64], "block": [49, 64], "to_pixels": [49, 16]}}
}
```

After "Build" the block shows [49, 64] and 74,688 parameters; the whole network has 100,560. The editor recognises diffusion in this design by itself: a noisy picture, a timestep, an output of the same shape. In training it takes an MNIST digit, maps its pixels from 0…1 to −1…1, picks a random step t (0 to 999 by default), mixes in noise and teaches the network to name that noise; the error is the mean squared difference. After every epoch it draws 10 new digits: it starts from pure noise, and at every step the network names the noise and a little of it is taken away. There is no class, so which digit comes out is down to chance.

### Advanced example: a digit by class, four blocks and guidance {#example-advanced}

Now the network draws the digit it is asked for. The "class" input is the digit's number; an [Embedding](layer/Embedding) with 11 rows turns it into a vector of 64 numbers. There are 11 rows, not 10: the spare row means "no class". An [Add](layer/Add) adds the class vector to the timestep vector — that gives one condition [64]. Four DiT blocks in a [Block (repeat)](layer/Repeat) get this condition, each with weights of its own. An [Adaptive LayerNorm](layer/AdaLayerNorm) evens out the tokens by the same condition before the last Linear, as in the real DiT.

```mlc-graph
{
  "nodes": [
    {"id": "noisy", "type": "Input", "params": {"shape": [1, 28, 28], "name": "noisy digit"}},
    {"id": "patches", "type": "PatchEmbed", "params": {"patch_size": 4, "dim": 64, "position": "sincos"}},
    {"id": "timestep", "type": "Input", "params": {"shape": [1], "name": "timestep"}},
    {"id": "t_embed", "type": "TimestepEmbedding", "params": {"dim": 64}},
    {"id": "label", "type": "Input", "params": {"shape": [1], "name": "class"}},
    {"id": "y_embed", "type": "Embedding", "params": {"num_embeddings": 11, "embedding_dim": 64}},
    {"id": "condition", "type": "Add", "params": {}},
    {"id": "blocks", "type": "Repeat", "params": {"repeat": 4, "layers": [{"type": "DiTBlock", "params": {"heads": 4}}]}},
    {"id": "final_norm", "type": "AdaLayerNorm", "params": {}},
    {"id": "to_pixels", "type": "Linear", "params": {"out_features": 16, "per_token": true}},
    {"id": "unpatchify", "type": "Unpatchify", "params": {"patch_size": 4, "channels": 1}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["noisy", "patches"], ["timestep", "t_embed"], ["label", "y_embed"], ["t_embed", "condition"], ["y_embed", "condition"], ["patches", "blocks"], ["condition", "blocks"], ["blocks", "final_norm"], ["condition", "final_norm"], ["final_norm", "to_pixels"], ["to_pixels", "unpatchify"], ["unpatchify", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 333648, "out": [1, 28, 28], "shapes": {"condition": [64], "blocks": [49, 64], "final_norm": [49, 64], "unpatchify": [1, 28, 28]}}
}
```

Four blocks make 4 · 74,688 = 298,752 parameters; the whole network has 333,648. In training the editor swaps the class for "no class" in about one example in ten, so the network learns to draw both by class and without one. After every epoch it draws one digit of each class, 0 to 9. Once trained, the "Draw with your model" panel lets you pick the class, the number of pictures, the number of steps and the guidance. At guidance 1 the network simply follows the class. Above that the noise is worked out twice — with the class and without — and the editor moves from the second answer past the first: noise = without class + guidance · (with class − without class). The digits come out crisper.
