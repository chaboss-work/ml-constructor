---
id: layer/GELU
title: GELU — the Gaussian error linear unit
summary: A smoothed ReLU: positive numbers pass almost whole, small negative ones a little; the activation of transformers (BERT, GPT, ViT).
group: layer/activation
order: 50
keywords: GELU, gaussian error linear unit, activation function, erf, transformer, BERT, GPT, ViT, nn.GELU, gelu_tanh, quick_gelu, функция активации
---

## What it is

GELU is an activation function, a smooth relative of [ReLU](layer/ReLU). It lets large positive numbers through almost as they are, turns large negative ones almost into zero, and around zero goes from one to the other smoothly, without a kink. Small negative numbers get through a little: −0.5 gives about −0.15.

The name stands for Gaussian Error Linear Unit. Every number is multiplied by a share from 0 to 1, and the share is larger the larger the number itself. GELU has no weights and nothing to learn.

## Why you need it

- **Transformers.** GELU sits in the fully connected part of every layer of BERT, GPT, ViT and Whisper: a Linear widens the token, GELU, a Linear narrows it back. The editor's ready-made blocks use it too: it is the default in [MLPBlock](layer/MLPBlock#activation), the gelu option of [GatedMLP](layer/GatedMLP#activation) gives GeGLU (Gemma), and [TransformerEncoderLayer](layer/TransformerEncoderLayer#activation) can take it instead of ReLU.
- **Smoothness.** ReLU has a kink at zero; GELU's slope changes smoothly. It is easier for the optimizer when a small change of a weight gives a small change of the slope.
- **Fewer "dead" units.** GELU's slope is exactly zero only at a single point, and the gradient passes near zero and for slightly negative inputs.

When to take something else:

- **in small MLPs and CNNs** [ReLU](layer/ReLU) is usually enough: it is simpler, and the difference in quality there is often small;
- **in diffusion models and in modern language models with a gate**, [SiLU](layer/SiLU) is more common; it is very similar to GELU;
- **for an answer within a fixed range**, take [Sigmoid](layer/Sigmoid) or [Tanh](layer/Tanh).

## How to use it

1. Find **GELU** in the palette on the left, in the "Activation" family, or type its name into the search box. A click puts the layer on the canvas.
2. Put it between two layers with weights: a connection from a Linear to GELU, and from GELU to the next layer.
3. Press **Build**: the output's shape is the input's, with 0 parameters.

GELU has no settings. An "auto" connection into it changes nothing: the layer takes data of any shape (["auto"](edge/auto)).

### Your own version: "Create a layer from GELU" {#from-this}

The **"Create a layer from GELU"** button in the right panel opens the [formula editor](window/formula) with the formula `0.5 * x * (1 + erf(x / sqrt(2)))`. Well-known approximations are easy to make from it:

- the fast version from CLIP: `x * sigmoid(1.702 * x)`;
- the tanh approximation, as in GPT-2: `0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`.

The editor plots the function and its slope, so you can compare them with the original. The new layer can be kept among [My layers](window/my-layers) or put into the graph as a new [Formula](layer/Formula) layer; the GELU on the canvas stays as it was.

## Limits

- **Any input shape**: a vector, a sequence, a picture. The shape does not change.
- **No settings and no parameters**, so the layer does not count towards the server's training limit (25 million parameters).
- **Only the exact formula.** The GELU layer always computes through the error function erf. The tanh approximation is available in [MLPBlock](layer/MLPBlock#activation) as the gelu_tanh option (as in DiT), and the fast approximation as quick_gelu (CLIP). Otherwise build your own in the formula editor.
- **The negative output is bounded.** GELU's smallest value is about −0.17, at x ≈ −0.75. Further left the output comes back towards zero.
- **With strongly negative inputs a unit still goes quiet.** At x = −3 the output is about −0.004 and the slope about −0.012. A unit whose input is strongly negative on every example learns very slowly, though it does not freeze completely the way it does with ReLU.
- **Do not put it right before the Output.** A classifier needs scores of any sign, and GELU's output never goes below −0.17.

## How it works

> GELU(x) = x · Φ(x), where Φ(x) = 0.5 · (1 + erf(x / √2)) is the share of values of the standard normal distribution that are smaller than x.

Φ(x) grows from 0 to 1: Φ(−3) ≈ 0.001, Φ(0) = 0.5, Φ(3) ≈ 0.999. So a large positive x is multiplied by almost 1, a large negative one by almost 0, and zero by a half.

> The slope (derivative): GELU′(x) = Φ(x) + x · φ(x), where φ(x) = e^(−x²/2) / √(2π) is the height of the normal distribution's bell.

Values of the slope: GELU′(0) = 0.5, GELU′(1) ≈ 1.083, GELU′(−1) ≈ −0.083, GELU′(−3) ≈ −0.012. The slope is a little above 1 for positive x and negative to the left of −0.75: there the output decreases as the input grows.

**Shapes.** The output has the input's shape: (F) → (F), (L, F) → (L, F), (C, H, W) → (C, H, W).

**Parameters.** None, and no starting values.

**Training.** On the backward pass the gradient from the next layer is multiplied by GELU′(x). For a positive input it passes almost whole, near zero by half, and for an input below −3 hardly at all.

**What the editor does.**

- When building, it passes on the shape that arrives through the connection; "auto" on the connection chooses "no transform".
- When exporting to PyTorch, the layer becomes the line `nn.GELU(approximate='none')` — the exact formula.

```python
import torch
import torch.nn as nn

gelu = nn.GELU()   # exact, through erf; nn.GELU(approximate='tanh') is the approximation
x = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0], requires_grad=True)
y = gelu(x)
print(y)        # ≈ -0.004, -0.159, 0.0, 0.841, 2.996
y.sum().backward()
print(x.grad)   # ≈ -0.012, -0.083, 0.5, 1.083, 1.012
```

## Examples

### Simple example: MNIST digits {#example-simple}

A fully connected network for digits: the connection from the Input to the Linear flattens the 28 × 28 picture into 784 numbers by itself, then a Linear of 128 units, a GELU and a Linear with 10 outputs — one per digit.

```mlc-graph
{
  "nodes": [
    {"id": "img", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "hidden", "type": "Linear", "params": {"out_features": 128}},
    {"id": "act", "type": "GELU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["img", "hidden"], ["hidden", "act"], ["act", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 101770, "out": [10], "shapes": {"hidden": [128], "act": [128]}}
}
```

It has (784 · 128 + 128) + (128 · 10 + 10) = 100,480 + 1,290 = 101,770 parameters. Train it, then replace the GELU with a [ReLU](layer/ReLU) and compare the loss curves. In such a small network the difference is usually small: GELU shows its strength in deep transformers.

### Advanced example: a small ViT {#example-advanced}

This is how a Vision Transformer — a transformer for pictures — is built. [PatchEmbed](layer/PatchEmbed) cuts the 28 × 28 picture into 16 squares of 7 × 7 and makes a token of 64 numbers out of each. Then comes one transformer layer with normalization at the input:

1. [LayerNorm](layer/LayerNorm) over every token, [MultiheadAttention](layer/MultiheadAttention) — the tokens exchange what they know about each other — and [Add](layer/Add) adds the result to the original tokens.
2. LayerNorm again, a Linear widens every token to 256 numbers, GELU, a second Linear narrows it back to 64, Add.

At the end the `res2 → head` connection averages the 16 tokens into one — this is the ["Sequence → one vector"](edge/seq_pool) transform with the `mean` option — and the Linear gives 10 scores.

```mlc-graph
{
  "nodes": [
    {"id": "img", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "patches", "type": "PatchEmbed", "params": {"patch_size": 7, "dim": 64}},
    {"id": "norm1", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "attn", "type": "MultiheadAttention", "params": {"num_heads": 4}},
    {"id": "res1", "type": "Add", "params": {}},
    {"id": "norm2", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "up", "type": "Linear", "params": {"out_features": 256, "per_token": true}},
    {"id": "act", "type": "GELU", "params": {}},
    {"id": "down", "type": "Linear", "params": {"out_features": 64, "per_token": true}},
    {"id": "res2", "type": "Add", "params": {}},
    {"id": "head", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["img", "patches"], ["patches", "norm1"], ["norm1", "attn"], ["attn", "res1"], ["patches", "res1"], ["res1", "norm2"], ["norm2", "up"], ["up", "act"], ["act", "down"], ["down", "res2"], ["res1", "res2"], ["res2", "head"], ["head", "out"]],
  "edge_settings": [{"source": "res2", "target": "head", "transform": "seq_pool", "params": {"mode": "mean"}}],
  "train": {"dataset": "mnist"},
  "expect": {"params": 54858, "out": [10], "shapes": {"patches": [16, 64], "up": [16, 256], "act": [16, 256], "res2": [16, 64]}}
}
```

It has 54,858 parameters; the GELU, the Add layers and the connections have none. GELU handles the 16 × 256 sequence just as it handles a vector: each of the 4,096 numbers on its own. A similar layer is available in the palette as one block — [TransformerEncoderLayer](layer/TransformerEncoderLayer) with the gelu activation. Only there LayerNorm comes after each Add, not before the attention and before the Linear as here. In a layer built by hand you can see exactly where GELU works.
