---
id: layer/Add
title: Add — sum the branches
summary: Adds its inputs number by number; with a skip branch it makes a residual connection, as in ResNet and transformers.
group: layer/merge
order: 10
keywords: add, сложение, sum, merge, слияние, residual, skip connection, обходная связь, ResNet
---

## What it is

Add is a merge layer: two or more branches of the network go in, and one comes out. It adds its inputs element by element: the first number of the first input to the first number of the second, the second to the second, and so on. So the output has the same shape as the inputs.

Most often Add makes a skip (residual) connection. A block's input travels two ways: through the block's layers and around them, straight into the Add. What comes out is the input plus whatever the block computed. ResNet is built this way, and so is every layer of a transformer.

Add has no weights. When the inputs' shapes differ, the editor fits them together with a transform on the connection.

## Why you need it

- **Skip connections in deep networks.** The block learns not the whole answer but only a correction to its input. Deep networks with such connections train noticeably more easily, because the signal and the gradient pass straight along the skip.
- **Summing branches of the same shape.** For example, two convolutions with different kernels look at the same thing, and their answers are added up.
- **Adding a hint to the data.** That is how transformers add position vectors to the token vectors.

When not to use it. If the branches carry different things and you need to keep them apart, use a [Concat](layer/Concat): it puts its inputs side by side without mixing anything. Add merges the numbers into one sum, and the sum no longer tells which branch brought what.

## How to use it

1. Find **Add** in the palette on the left, under "Merge", or type its name into the search box. A click puts it on the canvas.
2. Connect every branch you want to sum into the Add: at least two, with no upper limit. The order matters: the first connection you draw sets the main shape (see "How it works").
3. Connect the Add to the next layer.
4. The layer has no settings.
5. Press **Build**. The Add shows its output shape. If the branches' shapes differed, the connections show badges for the transforms that Auto picked.

## Limits

- **It needs at least two inputs.** With one, the build stops: "… (Add) combines several branches, but only 1 is connected". The check offers "Connect … into … too (a skip connection around …)" or "Remove … and connect … straight on".
- **The inputs' shapes must match after the connections.** The Auto mode fits them by itself (see below). If a learnable projection would need more than 1,000,000 weights, Auto gives up: "a learnable projection … would need … weights — too many to add automatically". The check then offers to set a transform on a connection yourself, or to "Use a Concat instead of …".
- **A transform you pick on a connection is used as it is.** If it does not fit what arrives, the build stops, and the fix sets the connection back to Auto.
- **Auto knows nothing about what the numbers mean.** If two inputs hold the same count of numbers in different shapes, Auto just reshapes one, and the numbers are added in order. Check the badges on the connections, so that you sum what you meant to sum.
- **An ordinary layer takes only one input.** The editor will not draw a second connection into a Linear or a Conv2d, and says: to combine branches, use an Add or a Concat.
- **An Add cannot be switched off or placed inside a block** (Repeat): a block is a chain of layers without branches.

## How it works

Say the inputs x_1, x_2, …, x_k of one shape reach the Add. The output has the same shape:

> y = x_1 + x_2 + … + x_k, that is y[i] = x_1[i] + x_2[i] + … + x_k[i] at every place i

**Parameters.** The Add itself has none. But if Auto puts a learnable projection on a connection, its weights count towards the network's parameters.

**Training.** The derivative of a sum with respect to each term is 1. So the gradient that reaches the Add goes unchanged into every input. In a skip connection y = x + F(x) it reaches x directly, even if it fades inside the block F. That is why networks of dozens of such blocks can be trained.

**How the editor fits the shapes.** First it applies the transforms you picked on connections yourself. Then it tries to add everything as it is. If the shapes differ, the main shape is that of the first input with a transform you picked, or, if there is none, of the first input in the order the connections were drawn. Every connection in Auto mode is fitted to the main shape:

1. the same shape — do nothing;
2. the same count of numbers — the ["Reshape (same values)"](edge/reshape) transform, which leaves the numbers as they are;
3. otherwise — the ["Learnable projection"](edge/project) transform, if 1,000,000 weights are enough for it.

The projection depends on the shapes:

| Input → main shape | What goes on the connection | Parameters |
|---|---|---|
| vector (n) → (m) | a Linear | n · m + m |
| sequence (L, d) → (L, D) | a Linear on every step | d · D + D |
| picture (c, h, w) → (C, H, W) | a 1 × 1 convolution, preceded by AdaptiveAvgPool2d to (H, W) if h, w differ | c · C + C |
| anything else | flatten, a Linear, fold back into shape | (all input numbers) · (all output numbers) + (all output numbers) |

**PyTorch export.** Add does not become a layer: in `forward()` it is a plain plus, for example `h['add'] = h['bn2'] + self.e0_act0__add(h['act0'])`. Here `self.e0_act0__add` is the projection module of the `act0 → add` connection, declared in `__init__()` next to the layers.

```python
import torch, torch.nn as nn

proj = nn.Sequential(nn.AdaptiveAvgPool2d((14, 14)), nn.Conv2d(16, 32, kernel_size=1))
x = torch.randn(2, 16, 28, 28)           # the skip branch
f = torch.randn(2, 32, 14, 14)           # the main branch
y = f + proj(x)                          # this is how Add sums them after the projection
print(y.shape, sum(p.numel() for p in proj.parameters()))   # torch.Size([2, 32, 14, 14]) 544
```

## Examples

### Simple example: a skip connection around two layers {#example-simple}

A vector of 16 numbers travels two ways: through two Linear layers with a [ReLU](layer/ReLU) between them, and around them, straight into `add`. The Add sums the input and the correction the layers computed, and the last Linear picks one of 4 classes.

```mlc-graph
{
  "nodes": [
    {"id": "x", "type": "Input", "params": {"shape": [16]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 16}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 16}},
    {"id": "add", "type": "Add", "params": {}},
    {"id": "head", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["x", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "add"], ["x", "add"], ["add", "head"], ["head", "out"]],
  "train": {"dataset": "blobs"},
  "expect": {"params": 612, "out": [4], "shapes": {"fc2": [16], "add": [16]}}
}
```

There are (16 · 16 + 16) · 2 + (16 · 4 + 4) = 544 + 68 = 612 parameters, none of them in the Add. Both branches carry 16 numbers, so they are summed without any transform. Give `fc2` 8 outputs: the `fc2 → add` connection was drawn first, so the main shape becomes (8), and Auto projects `x` to 8 numbers with a learnable Linear of 16 · 8 + 8 = 136 parameters.

### Advanced example: a ResNet block that shrinks the picture {#example-advanced}

This is how ResNet's second block is built. The main branch halves the picture (a convolution with stride 2) and turns 16 channels into 32. A channel is one layer of a picture: a colour photo has three (red, green, blue), and convolutions make channels of their own, one per feature. [BatchNorm2d](layer/BatchNorm2d) evens out the numbers in each channel. The skip branch carries the original (16, 28, 28), so the shapes do not match.

```mlc-graph
{
  "nodes": [
    {"id": "img", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "stem", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "act0", "type": "ReLU", "params": {}},
    {"id": "c1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 2, "padding": 1}},
    {"id": "bn1", "type": "BatchNorm2d", "params": {}},
    {"id": "act1", "type": "ReLU", "params": {}},
    {"id": "c2", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "bn2", "type": "BatchNorm2d", "params": {}},
    {"id": "add", "type": "Add", "params": {}},
    {"id": "act2", "type": "ReLU", "params": {}},
    {"id": "gap", "type": "AdaptiveAvgPool2d", "params": {"output_size": [1, 1]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["img", "stem"], ["stem", "act0"], ["act0", "c1"], ["c1", "bn1"], ["bn1", "act1"], ["act1", "c2"], ["c2", "bn2"], ["bn2", "add"], ["act0", "add"], ["add", "act2"], ["act2", "gap"], ["gap", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 15050, "out": [10], "shapes": {"act0": [16, 28, 28], "bn2": [32, 14, 14], "add": [32, 14, 14]}}
}
```

The `bn2 → add` connection was drawn first, so the main shape is (32, 14, 14). On the `act0 → add` connection Auto puts a learnable projection: AdaptiveAvgPool2d shrinks 28 × 28 to 14 × 14, and a 1 × 1 convolution turns 16 channels into 32. That is 16 · 32 + 32 = 544 parameters. They count towards the network's parameters (15,050 in all), even though there is no separate node for them on the canvas. In the library's ResNet, an explicit 1 × 1 convolution, `b2_proj`, plays the same role.

Draw `act0 → add` first and `bn2 → add` second, and the main shape becomes (16, 28, 28). Then it is the main branch that gets projected, and a (16, 28, 28) picture leaves the Add. That is a different network, so check the shape on the Add whenever you rewire its connections.
