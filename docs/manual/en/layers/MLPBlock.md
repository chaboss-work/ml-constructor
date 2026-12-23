---
id: layer/MLPBlock
title: MLP block (MLPBlock)
summary: The feed-forward block of a transformer with a norm in front and a residual, x + fc2(act(fc1(LayerNorm(x)))); it works on every position alone, along the last axis.
group: layer/attention
order: 50
keywords: MLP block, FFN, feed-forward, pre-norm, residual, GELU, quick_gelu, SiLU, transformer, ViT, CLIP, Whisper, блок MLP, полносвязный блок
---

## What it is

The MLP block is the second half of a transformer layer in one node. It takes every token, that is every vector of a sequence, on its own and passes it through a small two-layer network: it widens the token to the "hidden size", applies an activation and narrows it back. The result is added to the original token. That is a residual connection: the block only learns a correction.

A [LayerNorm](layer/LayerNorm) stands in front of the two-layer network, which is why the order is called pre-norm. That is how the feed-forward part of ViT, CLIP and Whisper is built.

The block works along the last axis of the data. It handles a sequence (L, D) token by token and a vector (D) as a whole. The output has the same shape as the input.

## Why you need it

- **The second half of a transformer layer.** The [Attention block](layer/AttentionBlock) mixes the tokens with each other, and the MLP block then works over every token on its own. Together they make a transformer layer. ViT, CLIP and Whisper are built that way.
- **Deep stacks.** The norm in front and the residual keep a straight path from the input to the output, and many such blocks in a row train steadily.
- **Mixing along any axis.** The block works along the last axis. Put a [Transpose](layer/Transpose) in front, and it mixes the tokens instead of the numbers inside a token (see the advanced example).

When to take something else:

- You want a whole transformer layer with the norm after the sum: [TransformerEncoderLayer](layer/TransformerEncoderLayer).
- You want one dense layer with no norm and no residual: [Linear](layer/Linear).
- Modern language models have the [Gated MLP (SwiGLU)](layer/GatedMLP).

## How to use it

1. Find the **MLP block** in the palette, in the "Attention" family.
2. Put it after an [Attention block](layer/AttentionBlock) or another layer that gives a sequence (L, D).
3. Set the hidden size: usually 4 times D. The default, 2,048, is meant for big models.
4. Pick the activation.
5. Press **Build**. The node shows the shape and the parameter count.

### Hidden size (hidden) {#hidden}

How many numbers the block widens every token to before the activation. 2,048 by default, at least 1.

Usually the hidden size is 4 times D: 256 for D = 64, 3,072 for D = 768. Nearly all of the block's size depends on this setting: 2 · D · hidden + hidden parameters. At D = 64 the default gives 264,384 parameters, while hidden = 256 gives just 33,216.

### Activation (activation) {#activation}

The function between the block's two layers. Four options on buttons, `gelu` by default:

- **gelu** — x · Φ(x), where Φ(x) is the probability that a normal random value is below x. A smooth version of ReLU. As in ViT and Whisper.
- **gelu_tanh** — the same GELU, worked out by a fast approximate formula with tanh. As in DiT.
- **quick_gelu** — x · σ(1.702 · x), where σ is the sigmoid. Another approximation of GELU. As in CLIP.
- **silu** — x · σ(x), also called Swish.

All four are alike: they nearly mute negative numbers and pass positive ones almost unchanged. Any of them suits a network of your own; the default is `gelu`. The exact option matters when you rebuild a ready model: another function shifts all the numbers a little.

### Norm epsilon (eps) {#eps}

A small number in the norm in front. 0.00001 by default, at least 0. A field in the "Advanced" group.

LayerNorm divides the token's numbers by the square root of their variance plus epsilon. Epsilon guards against dividing by zero when all the numbers of a token are equal. Change it only to match a ready model with another value.

## Limits

- **Any shape, work along the last axis.** The block takes a vector, a sequence and a picture alike. So an "auto" connection transforms nothing: "no change" fits at once. The block handles a picture (C, H, W) by rows of width W, every row of every channel on its own, not the whole picture at once. If you want one vector, pin ["Flatten to a vector"](edge/flatten) on the connection.
- **Tokens do not mix.** Every position is handled on its own, with the same weights. Mixing tokens is the job of attention, or of a block after a [Transpose](layer/Transpose).
- **No dropout.** If the network overfits, put a [Dropout](layer/Dropout) as a separate node.
- **The activation is one of the four only.**
- **Size.** 2 · D · hidden + hidden + 3D parameters. At D = 768 and hidden = 3,072, as in ViT-Base, that is 4,723,968 per block. A network of more than 25 million parameters does not train on this server: you can only build it and look at it.

## How it works

Say data comes in whose last axis has D numbers, a sequence (L, D) for example, and the hidden size is H.

1. **Normalization.** LayerNorm brings the D numbers of every position to a mean of 0 and a spread of 1, then multiplies by a learned γ and adds a learned β.
2. **Widening.** The first Linear (fc1) turns D numbers into H.
3. **Activation.** The chosen function is applied to each of the H numbers.
4. **Narrowing.** The second Linear (fc2) turns the H numbers back into D.
5. **Residual.** The result is added to the original x.

> y = x + W₂ · act(W₁ · LayerNorm(x) + b₁) + b₂.

Why widen and narrow. In a wide middle layer of H numbers the network can keep many "detectors" of separate features, and the activation decides which of them fired. Narrowing gathers the features that fired back into a token of the old size.

**Shapes at every step.** (L, D) → LayerNorm (L, D) → fc1 (L, H) → activation (L, H) → fc2 (L, D) → plus x (L, D). A vector (D) goes the same way, just without the L axis. During training every shape gets a batch axis B in front.

**Parameters.** LayerNorm 2D, fc1 D · H + H, fc2 H · D + D. That is 2DH + H + 3D in all. For D = 64 and H = 256: 32,768 + 256 + 192 = 33,216. The count does not depend on the sequence length L: the same weights work at every position.

**Starting values.** The weights and shifts of fc1 are drawn at random, evenly, from ±1/√D, those of fc2 from ±1/√H, as in a plain PyTorch [Linear](layer/Linear). In the LayerNorm γ = 1 and β = 0.

**Training.** The gradient tells how the error changes if each weight moves a little. Through the sum with x it reaches the layers before directly, and through fc2, the activation and fc1 it trains the block itself.

**What the editor does.**

- It takes any shape and finds D from the last axis.
- It checks that the activation is one of the four.
- It shows the shape and the parameter count on the node.
- When exporting, it writes the line `MLPBlock(dim=64, hidden=256, activation='gelu', eps=1e-05)` and copies the block's code into the file as it is in the editor ([export](train/export)).

```python
import torch, torch.nn as nn, torch.nn.functional as F

class MLPBlock(nn.Module):                  # shortened
    def __init__(self, dim, hidden, activation="gelu", eps=1e-5):
        super().__init__()
        self.activation = activation
        self.norm = nn.LayerNorm(dim, eps=eps)
        self.fc1, self.fc2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)

    def forward(self, x):                   # x: (..., D)
        h = self.fc1(self.norm(x))
        if self.activation == "gelu_tanh": h = F.gelu(h, approximate="tanh")
        elif self.activation == "quick_gelu": h = h * torch.sigmoid(1.702 * h)
        elif self.activation == "silu": h = F.silu(h)
        else: h = F.gelu(h)
        return x + self.fc2(h)
```

## Examples

### Simple example: a whole transformer layer on MNIST {#example-simple}

A tiny ViT: a [Patch embedding](layer/PatchEmbed) cuts the picture into 16 squares of 7×7 and makes tokens of 32 numbers from them. The [Attention block](layer/AttentionBlock) mixes the tokens, and the MLP block with a hidden size of 128 works over every token. Together the two blocks are one transformer layer. A Linear gives 10 scores.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "patch", "type": "PatchEmbed", "params": {"patch_size": 7, "dim": 32}},
    {"id": "attn", "type": "AttentionBlock", "params": {"heads": 4}},
    {"id": "mlp", "type": "MLPBlock", "params": {"hidden": 128}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "patch"], ["patch", "attn"], ["attn", "mlp"], ["mlp", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 19946, "out": [10], "shapes": {"patch": [16, 32], "attn": [16, 32], "mlp": [16, 32]}}
}
```

The parameters: the Patch embedding with its position table 2,112, the attention block 4,288, the MLP block 2 · 32 · 128 + 128 + 3 · 32 = 8,416, the Linear 512 · 10 + 10 = 5,130. That is 19,946. Leave the hidden size at its default, 2,048, and the MLP block grows to 133,216 parameters.

### Advanced example: a network with no attention, after MLP-Mixer {#example-advanced}

Tokens can be mixed without attention too. The MLP block works along the last axis, and a [Transpose](layer/Transpose) swaps the axes. Then the last axis holds the tokens' positions, and the block mixes the tokens with each other.

1. A [Patch embedding](layer/PatchEmbed) with no position table ("Position table" = none) makes 16 tokens of 32 numbers. Positions are not needed here: the mixing block gives every position a weight of its own and so tells the places apart.
2. Inside a [Repeat block](layer/Repeat) come a Transpose, an MLP block of 64, a Transpose and an MLP block of 128. The first MLP block works on rows of the shape (32, 16): for each of the 32 features it mixes the 16 tokens. The second works on the shape (16, 32) and works over every token. There are two repeats, each with weights of its own.
3. A [LayerNorm](layer/LayerNorm) with "Each position", then the connection averages the tokens ([sequence → vector](edge/seq_pool), "mean"), and a Linear gives 10 scores.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "patch", "type": "PatchEmbed", "params": {"patch_size": 7, "dim": 32, "position": "none"}},
    {"id": "mixer", "type": "Repeat", "params": {"repeat": 2, "layers": [
      {"type": "Transpose", "params": {}},
      {"type": "MLPBlock", "params": {"hidden": 64}},
      {"type": "Transpose", "params": {}},
      {"type": "MLPBlock", "params": {"hidden": 128}}
    ]}},
    {"id": "norm", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "patch"], ["patch", "mixer"], ["mixer", "norm"], ["norm", "fc"], ["fc", "out"]],
  "edge_settings": [{"source": "norm", "target": "fc", "transform": "seq_pool", "params": {"mode": "mean"}}],
  "train": {"dataset": "mnist"},
  "expect": {"params": 23146, "out": [10], "shapes": {"patch": [16, 32], "mixer": [16, 32], "fc": [10]}}
}
```

The parameters: the Patch embedding 1 · 7 · 7 · 32 + 32 = 1,600. The MLP block across tokens: 2 · 16 · 64 + 64 + 3 · 16 = 2,160, across features: 2 · 32 · 128 + 128 + 3 · 32 = 8,416. Two repeats make 21,152. The LayerNorm 64, the Linear 32 · 10 + 10 = 330. That is 23,146 in all.

Note that the first MLP block normalizes along the last axis of what it gets, that is over the 16 tokens, not over the 32 features. The block always normalizes the axis it works on.
