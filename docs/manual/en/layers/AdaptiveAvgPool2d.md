---
id: layer/AdaptiveAvgPool2d
title: AdaptiveAvgPool2d — pooling to a set size
summary: Averages every feature map down to a size you set in advance, such as 1×1 or 4×4, however large the picture that comes in; the layer has no weights.
group: layer/pool
order: 30
keywords: adaptive pooling, adaptive average pooling, global pooling, global average pooling, GAP, average, output size, ResNet, nn.AdaptiveAvgPool2d
---

## What it is

AdaptiveAvgPool2d is an average pooling where you set the output size instead of a window. Say "4, 4", and every feature map, be it 8×8 or 100×100, becomes 4×4. The layer cuts the map into 4 × 4 patches by itself and replaces each patch with the average of its numbers.

Most often the output is 1×1. Then every map shrinks to a single number, its average. This is called global average pooling. A feature map answered the question "where in the picture was this pattern found"; after such pooling, what is left is the answer to "how strongly was it found overall".

The layer has no weights. The channels do not change: 64 maps go in, 64 maps of the set size come out.

## Why you need it

- **To connect convolutions to a Linear without a huge layer.** Say the last convolution gives 64 maps of 16×16, which is 16,384 numbers. A [Linear](layer/Linear) for 10 classes on top of them has 163,850 parameters. After an AdaptiveAvgPool2d with a 1×1 output, 64 numbers are left, and the same Linear has 650 parameters. This is how ResNet and most modern convolutional networks end.
- **Not to depend on the picture's size.** The output always has the same size, so the Linear after it always gets the same number of inputs. A network built for 32×32 pictures builds for 64×64 as well, and its Linear does not change.
- **To memorize less.** An average over a whole map has no weights that could learn in which corner an object usually lies. The network has to answer whether a pattern is there, not where.
- **To keep a little "where".** An output of 2×2 or 4×4 keeps a rough layout: "the pattern was in the top-left quarter". This helps when the position matters.

When not to use it. To shrink a picture between convolutions with a fixed window, there are [MaxPool2d](layer/MaxPool2d) and [AvgPool2d](layer/AvgPool2d). The palette has no adaptive max pooling, but [global pooling on the connection](edge/global_pool#mode) has a max mode.

## How to use it

1. Find **AdaptiveAvgPool2d** in the palette on the left, in the "Pooling" family, or type its name into the search box.
2. Put it after the last convolution and its activation, before Linear.
3. Set the output size. The default, "1, 1", is global averaging.
4. Press **Build**. A C × H_out × W_out picture comes out of the layer, and an "auto" connection into Linear flattens it into a vector of C · H_out · W_out numbers.

### Output size (H,W) (output_size) {#output_size}

The output's height and width, separated by a comma, such as "1, 1" or "4, 4". "1, 1" by default.

- **1, 1** is global averaging: one number per channel. The most common choice before a classifier.
- **2, 2 … 7, 7** keep a rough map of positions, but the Linear after the layer gets H_out · W_out times as many inputs as with 1×1. For example, the VGG of the torchvision library puts a 7×7 adaptive pooling before its classifier so that it accepts pictures of different sizes.
- **One number sets a square:** "4" is the same as "4, 4".
- **The height and the width may differ:** "2, 5" gives 2×5 maps.

Use numbers from 1. The check lets no zero through: with "0, 0" the build stops — "AdaptiveAvgPool2d “…”: the output size must be at least 1×1, got [0, 0]" — with the fix "Set the output size to 1×1".

## Limits

- **The input must be a picture (C, H, W).** An "auto" connection folds a vector into a picture and a sequence (L, F) into a 1×L×F picture. The layer does not take a four-axis volume.
- **Average only.** This layer gives no maximum per channel; for that there is [global pooling on the connection](edge/global_pool#mode) in max mode.
- **No "The picture is too small for this layer" error here.** The patches adapt to the picture. If the output is larger than the input, PyTorch simply repeats pixels: from 4×4 to 8×8, every pixel takes a 2×2 square. That is of no use; to make a picture larger, use [Upsample](layer/Upsample).
- **The patches may be uneven.** If a side of the picture does not divide evenly by the output size, the patches come out of different widths or overlap (see "How it works" for exactly how).
- **The channels do not change, and there are no parameters.**

## How it works

Say a feature map x of shape (C, H, W) comes in, and the output size is oh × ow. For every output row i, the layer takes the input rows from ⌊i · H / oh⌋ to ⌈(i + 1) · H / oh⌉ − 1. Here ⌊ ⌋ rounds down and ⌈ ⌉ rounds up. For column j it does the same along the width, with W and ow. The numbers of the resulting patch are averaged:

> y[c, i, j] = the average of the numbers x[c, r, q] over the rows r and the columns q of that patch.

Three cases:

- **A 1×1 output.** The patch is the whole map: y[c] is the average of all H · W numbers of channel c.
- **H = 16, oh = 4.** Rows 0–3, 4–7, 8–11, 12–15: even patches of 4. This is the same as an [AvgPool2d](layer/AvgPool2d) with a window of 4 and stride 4.
- **H = 7, oh = 3.** Rows 0–2, 2–4 and 4–6: three rows each, and rows 2 and 4 fall into two patches at once.

These rules are how PyTorch's `nn.AdaptiveAvgPool2d` works. The constructor passes the output size to it and changes nothing in them.

**The same as global pooling on a connection.** An AdaptiveAvgPool2d with a "1, 1" output followed by an "auto" connection into Linear does exactly what a connection with the "Pool each channel to one value" transform in avg mode does. That connection is itself built from `nn.AdaptiveAvgPool2d(1)` and `nn.Flatten()`. The only difference is where you see it: the layer is a node of its own on the canvas, while the connection is a setting on an arrow. A node is handier when you need an output larger than 1×1 or want to see the pooling in the diagram.

**Parameters.** Zero.

**Training.** A gradient is a number that says how the loss changes if an input changes a tiny bit. As with AvgPool2d, the gradient of an output cell is split evenly among all the numbers of its patch. With a 1×1 output, each of the H · W numbers of a map gets 1 / (H · W) of the gradient.

**What the editor does.**

- It checks that a three-axis picture arrives. If not, and an "auto" connection cannot fix it, the build stops, and the message says the layer "reads a picture (C×H×W: channels × height × width)" and what it receives instead.
- The output is (C, oh, ow), whatever the size of the picture.
- The node shows the new shape and 0 parameters.
- When exporting to PyTorch, the layer becomes the line `nn.AdaptiveAvgPool2d((oh, ow))`.

```python
import torch
import torch.nn as nn

gap = nn.AdaptiveAvgPool2d((1, 1))
print(gap(torch.randn(8, 64, 16, 16)).shape)   # torch.Size([8, 64, 1, 1])
print(gap(torch.randn(8, 64, 50, 37)).shape)   # torch.Size([8, 64, 1, 1]) — the picture's size does not matter

pool = nn.AdaptiveAvgPool2d((3, 3))
x = torch.arange(49.).reshape(1, 1, 7, 7)       # the numbers 0…48 in a 7×7 picture
print(pool(x))                                  # [[8, 10, 12], [22, 24, 26], [36, 38, 40]]
```

## Examples

### Simple example: global averaging instead of a huge Linear {#example-simple}

Two convolutions read a CIFAR-10 picture. The second one, with [stride 2](layer/Conv2d#stride), shrinks it to 16×16 and gives 64 maps. AdaptiveAvgPool2d brings every map down to one number, and Linear picks one of 10 classes from 64 numbers.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "c1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "r1", "type": "ReLU", "params": {}},
    {"id": "c2", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 2, "padding": 1}},
    {"id": "r2", "type": "ReLU", "params": {}},
    {"id": "gap", "type": "AdaptiveAvgPool2d", "params": {"output_size": [1, 1]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "c1"], ["c1", "r1"], ["r1", "c2"], ["c2", "r2"], ["r2", "gap"], ["gap", "fc"], ["fc", "out"]],
  "train": {"dataset": "cifar10"},
  "expect": {"params": 20042, "out": [10], "shapes": {"c2": [64, 16, 16], "gap": [64, 1, 1], "fc": [10]}}
}
```

It has 20,042 parameters: 896 and 18,496 in the convolutions and only 650 in Linear. Delete `gap`, connecting `r2` to `fc` directly, and press "Build". The connection flattens all 64 × 16 × 16 = 16,384 numbers, and Linear grows to 163,850 parameters, about 250 times as many. The example opens with short training settings: 3 epochs and 512 samples. For better accuracy raise "Epochs" and "Samples", but keep in mind that CIFAR-10 is slow on a CPU.

### Advanced example: a network that does not care about the picture's size {#example-advanced}

Two "convolution → [BatchNorm2d](layer/BatchNorm2d) → ReLU → MaxPool2d" blocks shrink a 32×32 picture to 8×8 maps. AdaptiveAvgPool2d with a "4, 4" output squeezes them to 4×4. That is not one number per channel: a rough map of 16 patches remains, and the classifier still sees in which part of the picture a pattern was found. Then come two Linear layers with a [Dropout](layer/Dropout) between them.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "c1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "b1", "type": "BatchNorm2d", "params": {}},
    {"id": "r1", "type": "ReLU", "params": {}},
    {"id": "p1", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "c2", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "b2", "type": "BatchNorm2d", "params": {}},
    {"id": "r2", "type": "ReLU", "params": {}},
    {"id": "p2", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "ap", "type": "AdaptiveAvgPool2d", "params": {"output_size": [4, 4]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 128}},
    {"id": "r3", "type": "ReLU", "params": {}},
    {"id": "drop", "type": "Dropout", "params": {"p": 0.5}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "c1"], ["c1", "b1"], ["b1", "r1"], ["r1", "p1"], ["p1", "c2"], ["c2", "b2"], ["b2", "r2"], ["r2", "p2"], ["p2", "ap"], ["ap", "fc1"], ["fc1", "r3"], ["r3", "drop"], ["drop", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "cifar10"},
  "expect": {"params": 152074, "out": [10], "shapes": {"p2": [64, 8, 8], "ap": [64, 4, 4], "fc1": [128]}}
}
```

It has 152,074 parameters, 131,200 of them in `fc1`, which receives 64 × 4 × 4 = 1,024 numbers. Now change the Input's shape to "3, 64, 64" and press "Build" again. The maps after `p2` become 16×16, but after `ap` they are 4×4 again, and the parameters stay at exactly 152,074. Without `ap`, `fc1` would receive 4,096 numbers for a 32×32 picture and 16,384 for a 64×64 one, so it would differ for every picture size. You can train this network on CIFAR-10 only with the shape 3, 32, 32: that dataset has no other sizes.
