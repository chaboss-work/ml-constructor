---
id: edge/project
title: Learnable projection
summary: A connection transform with weights: it learns to turn the data into a shape you give — with a dense layer for vectors and sequences, with a 1×1 convolution for pictures.
group: edge
order: 110
keywords: projection, learnable, residual, skip connection, shortcut, Add, Linear, 1×1 convolution, connection, transform, проекция
---

## What it is

"Learnable projection" is the only connection transform that has weights. It does not rearrange numbers: it learns to turn them into a shape you give, like a small layer right on the connection. For a vector it is a dense layer, like [Linear](layer/Linear). For a sequence it is the same kind of layer applied to every step. For a picture it is a 1×1 convolution, with an averaging down to the new size in front of it if the picture's size changes too.

The projection's weights learn together with the whole network and count towards its parameters. In the transform list the entry carries the note " · learns weights", the wire shows a label like `proj → 64`, and the Connection panel shows how many weights the projection has.

## Why you need it

- **A residual connection of a different width.** In residual networks (ResNet) and transformers, a block's input is added to its output with [Add](layer/Add). If the block changes the width — 32 numbers in, 64 out — they cannot be added as they are. The bypass first projects the input into the right shape.
- **A convolution block that shrinks the picture.** When a block shrinks the picture and changes the number of channels, the bypass must do the same: averaging fits the size, a 1×1 convolution the number of channels.
- **Auto's last resort.** If a vector reaches a layer that expects a picture and no rearranging fits, [Auto](edge/auto) learns a 1×8×8 picture from the vector — if that takes no more than a million weights.

Auto also puts a projection on the inputs of an Add when the branches' shapes differ and rearranging does not help. The model shape is that of the first branch with a set transform or, if there is none, of the branch connected to the Add first. Every other branch on Auto is fitted to it. Set the projection yourself when you want to know for sure which branch gets fitted and to what shape.

When you do not need it:

- **The shapes already match.** Leave Auto, or choose ["Direct"](edge/none).
- **The count of numbers is the same and only the shape differs.** The rearranging transforms — ["Reshape (same values)"](edge/reshape) and the others — do it without weights.
- **You want an ordinary layer with its own settings.** [Linear](layer/Linear) or [Conv2d](layer/Conv2d) on the canvas do the same, but show as nodes and have more settings.

## How to use it

1. Click a wire. The Connection panel opens on the right.
2. In the Transform field, choose "Learnable projection · learns weights". The entry is there for data of any shape.
3. A ready target shape is set at once: the one Auto would bring this connection to, or, for an input of a merge, the other branch's shape. If Auto found nothing but the layer knows a shape close by that it takes ([Unpatchify](layer/Unpatchify) and the [VAE encoder](layer/VAEEncoder) do), that one is set.
4. For another shape, type it into the Target shape field.
5. The top of the panel shows what came in, what goes out and how many weights there are, for example `32`, `64` and "2,112 weights". The wire shows `proj → 64`.

### Target shape (shape) {#shape}

The shape the projection turns the data into: one, two or three positive whole numbers separated by commas — for example `64` for a vector, or `32, 14, 14` for a picture. An empty field means the same shape as arrives.

What goes on the connection depends on what arrives and what you set:

| Arrives → set | What learns | Weights |
|---|---|---|
| vector n → vector m | a dense layer | n · m + m |
| L×F → L×G, same number of steps | a dense layer, one for all steps | F · G + G |
| C×H×W → C′×H′×W′ | a 1×1 convolution; if the size differs, averaging down to H′×W′ in front of it | C · C′ + C′ |
| anything else | laid out in a row, then a dense layer over all the numbers at once | (numbers in) · (numbers out) + (numbers out) |

The last row is the costly one: projecting a picture into a vector, or a vector into a picture, easily runs to hundreds of thousands or millions of weights. The Connection panel shows the count as soon as you type the shape — keep an eye on it.

## Limits

- **The shape is one to three positive whole numbers.** Otherwise the build stops: Problems shows "The connection's transform does not fit" with the reason "the target shape must be 1 to 3 positive numbers, e.g. 64 or 1, 8, 8" and offers to set the connection back to Auto.
- **The next layer must take the result.** If it does not, you get the same problem, with the layer's reason for refusing.
- **A million weights is a limit for Auto only.** Auto puts a projection on its own only if it needs no more than 1,000,000 weights, and the fix buttons in Problems do not offer costlier ones either. A projection you choose yourself is not capped by the editor — but the server trains a network only if it has no more than 25 million parameters in all.
- **The picture's size does not learn.** When the height or width changes, area averaging (`nn.AdaptiveAvgPool2d`) does the job, and it has no weights. Only the 1×1 convolution, which mixes the channels at each point, learns.
- **It always adds parameters.** Unlike rearranging, a projection makes the network bigger and changes what it learns. If a rearrangement can match the shapes, start with that.

## How it works

**Vector to vector.** Each output number is a weighted sum of all the input numbers plus a shift:

> y_j = w_j1 · x_1 + w_j2 · x_2 + … + w_jn · x_n + b_j

The weights w and shifts b learn: at every training step the gradient — how the loss depends on each weight — tells which way to nudge them.

**A sequence.** The same dense layer is applied to each step on its own, with the same weights, so their number does not depend on the sequence's length.

**A picture.** At each point of the picture, a 1×1 convolution makes C′ numbers out of the C numbers there (one per channel) — the same dense layer, applied at every point. If a different size is set, averaging comes first: the picture is split into H′×W′ areas, and each area is replaced by its mean.

**What goes to the server.** The connection is written into the `edge_settings` list:

```json
{"source": "in", "target": "add", "transform": "project", "params": {"shape": [64]}}
```

**Building and export.** One of these PyTorch modules is put on the connection:

- vector to vector — `nn.Linear(n, m)`;
- a sequence with the same number of steps — `nn.Linear(F, G)`: it works on the last axis by itself, that is, on every step;
- picture to picture — `nn.Conv2d(C, C2, kernel_size=1)`, or with a different size `nn.Sequential(nn.AdaptiveAvgPool2d((H2, W2)), nn.Conv2d(C, C2, kernel_size=1))`;
- anything else — `nn.Sequential(nn.Flatten(), nn.Linear(...))`, with an `nn.Unflatten(...)` at the end if more than one axis is set.

In the exported file, for example:

```python
self.e0_in__add = nn.Linear(32, 64)
```

## Examples

### Simple example: a residual connection that widens the vector {#example-simple}

A block of two [Linear](layer/Linear) layers widens a vector of 32 numbers to 64. The bypass `in → add` carries the block's input straight to [Add](layer/Add) — a residual connection. To add 32 numbers to 64, the connection `in → add` learns a projection from 32 numbers to 64.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [32]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 64}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 64}},
    {"id": "add", "type": "Add", "params": {}},
    {"id": "head", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["in", "add"], ["fc1", "act"], ["act", "fc2"], ["fc2", "add"], ["add", "head"], ["head", "out"]],
  "edge_settings": [{"source": "in", "target": "add", "transform": "project", "params": {"shape": [64]}}],
  "train": {"dataset": "blobs"},
  "expect": {"params": 8579, "out": [3], "shapes": {"in": [32], "fc2": [64], "add": [64]}}
}
```

32 numbers arrive along the connection and 64 leave it. `fc1` has 2,112 parameters (32 · 64 + 64), `fc2` 4,160 (64 · 64 + 64), the head 195 (64 · 3 + 3) and the projection itself 2,112 (32 · 64 + 64): 8,579 in all.

Note the order: the bypass is connected to the Add first. Set it back to Auto and the model shape becomes that first input's — 32 numbers. Auto then puts the projection on the main path and squeezes the block's output back to 32 numbers. The network still builds, but not the way it was meant to. A set projection removes this dependence on the order of connecting.

### Advanced example: a convolutional residual block that shrinks the picture {#example-advanced}

A residual block, as in ResNet, halves a colour picture and raises the number of channels: 3×32×32 becomes 32×16×16. The first convolution, with a stride of 2, shrinks the picture, the second keeps the size, and a [BatchNorm2d](layer/BatchNorm2d) follows each. The bypass `in → add` must do the same to the input. The projection first averages the picture down to 16×16, then a 1×1 convolution turns 3 channels into 32. A second connection, `r2 → drop`, pools each of the 32 channels to one number.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "c1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 2, "padding": 1}},
    {"id": "b1", "type": "BatchNorm2d", "params": {}},
    {"id": "r1", "type": "ReLU", "params": {}},
    {"id": "c2", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "padding": 1}},
    {"id": "b2", "type": "BatchNorm2d", "params": {}},
    {"id": "add", "type": "Add", "params": {}},
    {"id": "r2", "type": "ReLU", "params": {}},
    {"id": "drop", "type": "Dropout", "params": {"p": 0.2}},
    {"id": "head", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "c1"], ["c1", "b1"], ["b1", "r1"], ["r1", "c2"], ["c2", "b2"], ["b2", "add"], ["in", "add"], ["add", "r2"], ["r2", "drop"], ["drop", "head"], ["head", "out"]],
  "edge_settings": [
    {"source": "in", "target": "add", "transform": "project", "params": {"shape": [32, 16, 16]}},
    {"source": "r2", "target": "drop", "transform": "global_pool", "params": {"mode": "avg"}}
  ],
  "train": {"dataset": "cifar10", "epochs": 5},
  "expect": {"params": 10730, "out": [10], "shapes": {"in": [3, 32, 32], "c1": [32, 16, 16], "b2": [32, 16, 16], "add": [32, 16, 16], "drop": [32]}}
}
```

3×32×32 arrives along the connection `in → add` and 32×16×16 leaves it. `c1` has 896 parameters (3 · 32 · 3 · 3 + 32), `c2` 9,248 (32 · 32 · 3 · 3 + 32), the two BatchNorm2d 64 each, the head 330 (32 · 10 + 10) and the projection only 128 (3 · 32 + 32): 10,730 in all. The projection costs next to nothing: the averaging has no weights, and the 1×1 convolution needs one weight per pair "input channel — output channel" plus a shift per output channel.

Here Auto would arrive at the same projection: the main path is connected to the Add first, so its shape would be the model. With the projection set, you see it on the wire and in the Connection panel, and you do not depend on the order of connecting. The same bypass can be built from layers — [AdaptiveAvgPool2d](layer/AdaptiveAvgPool2d) and a [Conv2d](layer/Conv2d) with kernel 1 — and the projection on the connection does it without two extra nodes.
