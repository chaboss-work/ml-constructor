---
id: layer/LayerNorm
title: LayerNorm — normalization inside one example
summary: Brings the numbers of every example (or every token) to mean 0 and spread 1, then stretches and shifts them by learned numbers; it does not depend on the batch.
group: layer/norm
order: 30
keywords: layer normalization, LN, nn.LayerNorm, transformer, token, pre-norm, epsilon, eps
---

## What it is

LayerNorm evens out the scale of the numbers inside a network but, unlike BatchNorm, it looks at one example only. It takes the example's numbers, works out their mean and spread, and recomputes them so that the mean becomes 0 and the spread 1. It then multiplies every number by a learned scale and adds a learned shift.

The layer has two modes. Normally it normalizes the whole example at once. With "Each position" it normalizes along the last axis, that is every token of a sequence on its own. A token is one element of a sequence — a character, a word or a piece of a picture — written as a vector of numbers. This is how LayerNorm works in every transformer. The shape stays the same.

## Why you need it

- **Transformers.** In front of the attention and in front of the MLP block there is almost always a LayerNorm with "Each position" (ViT, CLIP, Whisper). It keeps every token at one scale, however many layers the stack has.
- **Small batches.** A batch is the pack of examples a network handles in one step. LayerNorm works out its statistics inside an example, so it does not care whether the batch holds 1, 4 or 512 examples.
- **The same behaviour in training and in use.** LayerNorm has no running averages, unlike BatchNorm: in training, when measured and when writing text one token at a time, it computes exactly the same thing.
- **Recurrent networks and sequences of any length.** Every position is normalized by itself and depends neither on its neighbours nor on the sequence's length.

When to take something else:

- convolutional networks with batches of 16 pictures or more — usually [BatchNorm2d](layer/BatchNorm2d), and with small batches [GroupNorm](layer/GroupNorm), which normalizes groups of channels and does not throw different channels and pixels into one heap;
- modern language models (Llama, Qwen) — [RMSNorm](layer/RMSNorm): it subtracts no mean and has no shift, so it is cheaper.

## How to use it

1. Find **LayerNorm** in the palette on the left, in the "Normalization" family, or type its name into the search box. A click puts the layer on the canvas.
2. Connect it to the layer before it. LayerNorm takes data of any shape, so the connection transforms nothing.
3. For a sequence of tokens (L, F), switch "Each position" on. For a vector the mode does not matter.
4. Press **Build**. The node shows the input's shape and the number of parameters.

### Each position (last axis) (last_axis) {#last_axis}

Which numbers the mean and the spread are taken over. Off by default.

- **Off.** The whole example is normalized: all its numbers together. For a sequence (L, F) that is all L · F numbers, for a picture (C, H, W) all C · H · W. Every number of the example has a scale and a shift of its own, so there are 2 · (the product of all axes) parameters.
- **On.** Only the last axis is normalized, separately for every place along the other axes. In a sequence (L, F) each of the L tokens is brought to mean 0 and spread 1 over its own F features. The scale and the shift are shared by all tokens: 2 · F parameters, a number that does not depend on the length L.

Switch it on for the tokens of a transformer or a recurrent network. For a vector (F) both modes give the same result. For a picture the "on" mode would normalize every row of pixels of every channel on its own, which is rarely wanted.

### Epsilon (eps) {#eps}

A small number added to the variance before the square root is taken. 0.00001 (1e-5) by default; any value from 0 up is allowed.

It guards against dividing by zero when all the normalized numbers are equal and their spread is zero. It hardly ever needs changing. Another value is set to match a published model: the library's ViT has 1e-12 at its real size and 1e-6 in its mini version. Zero is allowed, but then an example of equal numbers gives 0 divided by 0, and "not a number" (NaN) comes out.

## Limits

- **Any shape.** A vector, a sequence, a picture or a volume all fit. The number of axes is not checked, and the connection needs no transform.
- **Without "Each position" the layer is tied to the example's size.** A scale and a shift are kept for every number, so the layer works only with the shape it was built for. For a 64×32×32 picture that is 2 · 65,536 = 131,072 parameters — more than many convolutions have. For sequences and large pictures, switch "Each position" on or take [GroupNorm](layer/GroupNorm).
- **Only the last axis is normalized.** No other axis can be chosen. If the features do not lie along the last axis — for example, a signal (C, L) after a Conv1d has its channels first — swap the axes with a [Transpose](layer/Transpose) layer first.
- **Epsilon is at least 0.** The editor does not accept a negative value.
- **The server's limit.** The layer's parameters count towards the total: a network of more than 25 million parameters does not train on this server.

## How it works

Say n numbers x_1, …, x_n are normalized: all the example's numbers, or with "Each position" the F features of one token. The layer works out their mean and variance — the average squared distance from the mean:

> μ = (x_1 + x_2 + … + x_n) / n,   σ² = ((x_1 − μ)² + … + (x_n − μ)²) / n

and gives out

> y_i = γ_i · (x_i − μ) / √(σ² + ε) + β_i

Here γ (the scale) and β (the shift) are learned parameters of the same shape as the normalized part. The variance is divided by n, not by n − 1.

**Parameters.** With "Each position": 2 · F, where F is the last axis. Without it: 2 · (the product of all the example's axes). For a vector of 128 features that is 256 parameters in both modes; for a 28 × 64 sequence, 128 with "Each position" and 3,584 without it.

**Starting values.** γ = 1, β = 0: at first the layer only normalizes.

**Training.** The gradient flows through every example's μ and σ²; the optimizer changes γ and β like any other weights. There are no running averages: the layer computes the same in training and in use, so the network's mode does not affect it.

**Why LayerNorm suits transformers better than BatchNorm.**

- In a transformer every token goes through the same layers by itself. LayerNorm with "Each position" normalizes it without looking at other tokens or other examples.
- BatchNorm would mix different examples and different positions in one statistic. In a language model this is especially bad: when writing text the network sees one example, and there are no batch statistics at all.
- Neither the sequence's length nor the batch size affects LayerNorm, and it has only 2 · F parameters.

**What the editor does.**

- When building, it takes the input's shape and, depending on "Each position", normalizes the last axis or the whole shape.
- The output's shape is the input's shape.
- When exporting to PyTorch, the layer becomes the line `nn.LayerNorm((F,), eps=1e-05, elementwise_affine=True)` with "Each position", or `nn.LayerNorm((L, F), …)` without it.

```python
import torch, torch.nn as nn

x = torch.randn(2, 28, 64) * 4 + 2        # 2 examples, 28 tokens of 64 features
ln = nn.LayerNorm(64)                     # "Each position": 2 · 64 = 128 parameters
y = ln(x)
print(y[0, 0].mean(), y[0, 0].std())      # every token: about 0 and about 1
whole = nn.LayerNorm((28, 64))            # without it: 2 · 28 · 64 = 3,584 parameters
```

## Examples

### Simple example: an MLP for MNIST digits {#example-simple}

The "auto" connection flattens the picture of a digit into 784 numbers, and a Linear makes 128 hidden features out of them. LayerNorm brings these 128 numbers of every example to mean 0 and spread 1, ReLU adds a non-linearity, and the last Linear picks one of the 10 digits. LayerNorm's input is a vector, so "Each position" changes nothing here.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 128}},
    {"id": "norm", "type": "LayerNorm", "params": {}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "norm"], ["norm", "act"], ["act", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 102026, "out": [10], "shapes": {"norm": [128]}}
}
```

LayerNorm has 2 · 128 = 256 of the 102,026 parameters. Set the batch size to 4 in the training settings and train: LayerNorm does not mind, because it works out its statistics inside every example. A BatchNorm1d in its place would get its mean and spread from just 4 examples.

### Advanced example: a transformer reads a digit row by row {#example-advanced}

The 28×28 picture is read as a sequence of 28 rows: the first connection is set to [Read the image as a sequence](edge/image_to_sequence), by rows. A Linear with "Every position" turns every row into a token of 64 numbers, and [PositionEmbedding](layer/PositionEmbedding) tells each row's number. Then comes a transformer block in its pre-norm form, as in ViT, CLIP and Whisper: LayerNorm → [MultiheadAttention](layer/MultiheadAttention) → adding the input back, then LayerNorm → an MLP of two Linear layers and a GELU → adding again. The last LayerNorm normalizes the block's output. The connection into the head averages the 28 tokens into one vector ([Sequence → one vector](edge/seq_pool), mean), and a Linear picks the digit.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "proj", "type": "Linear", "params": {"out_features": 64, "per_token": true}},
    {"id": "pos", "type": "PositionEmbedding", "params": {}},
    {"id": "ln1", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "attn", "type": "MultiheadAttention", "params": {"num_heads": 4}},
    {"id": "add1", "type": "Add", "params": {}},
    {"id": "ln2", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 128, "per_token": true}},
    {"id": "act", "type": "GELU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 64, "per_token": true}},
    {"id": "add2", "type": "Add", "params": {}},
    {"id": "ln3", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "head", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["image", "proj"], ["proj", "pos"], ["pos", "ln1"], ["ln1", "attn"], ["attn", "add1"], ["pos", "add1"], ["add1", "ln2"], ["ln2", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "add2"], ["add1", "add2"], ["add2", "ln3"], ["ln3", "head"], ["head", "out"]],
  "edge_settings": [
    {"source": "image", "target": "proj", "transform": "image_to_sequence", "params": {"mode": "rows"}},
    {"source": "ln3", "target": "head", "transform": "seq_pool", "params": {"mode": "mean"}}
  ],
  "train": {"dataset": "mnist"},
  "expect": {"params": 37898, "out": [10], "shapes": {"proj": [28, 64], "ln1": [28, 64], "ln3": [28, 64]}}
}
```

Each of the three LayerNorms has 2 · 64 = 128 parameters: the scale and the shift are shared by all 28 tokens. Switch "Each position" off on `ln1` and press "Build": the layer then normalizes all 28 × 64 numbers of the example at once and has 2 · 1,792 = 3,584 parameters — its own for every row and every feature. The attention comes after the normalization, while the sum takes the un-normalized input: this way the skip path carries the signal through the block unchanged, and a stack of such blocks is easy to train.
