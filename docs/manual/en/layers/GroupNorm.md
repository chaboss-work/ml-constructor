---
id: layer/GroupNorm
title: GroupNorm — normalization over groups of channels
summary: Splits the channels into groups and brings every group to mean 0 and spread 1 inside one example; it does not depend on the batch size.
group: layer/norm
order: 40
keywords: group normalization, GN, nn.GroupNorm, U-Net, diffusion, small batch, instance normalization, groups
---

## What it is

GroupNorm normalizes data inside one example, like LayerNorm, but keeps the channels in mind, like BatchNorm2d. A channel is one "sheet" of a feature map (C, H, W): a convolution has as many of them as it has filters. The layer splits the C channels into G groups of C / G neighbouring channels. For every group it works out the mean and the spread over all its numbers — over the group's channels and all the pixels — and brings them to mean 0 and spread 1. Then every channel is multiplied by a learned scale of its own and gets a learned shift of its own added.

The layer does not look at its neighbours in the batch, the pack of examples a network handles in one step. So it works the same with a batch of 2 pictures or of 256, in training and in use. The shape stays the same.

## Why you need it

- **Convolutional networks with small batches.** Large pictures, segmentation: when only a few pictures fit in memory, [BatchNorm2d](layer/BatchNorm2d) takes its statistics from too small a sample, while GroupNorm does not depend on the batch.
- **Diffusion models.** In the Stable Diffusion U-Net every residual block is built like this: GroupNorm → SiLU → convolution, twice, then adding the input. These are exactly what sits inside the ready-made [UNet2D](layer/UNet2D) layer, with 32 groups by default.
- **The same behaviour in training and in use.** There are no running averages as in BatchNorm: when measured, the layer computes exactly what it computed in training.
- **Two extreme cases in one layer.** One group: the whole example is normalized at once (for a vector this is exactly LayerNorm). As many groups as channels: every channel of every picture is normalized on its own, which is called instance normalization.

When to take something else:

- an ordinary CNN with batches of 16 pictures or more: [BatchNorm2d](layer/BatchNorm2d) is the more usual choice;
- a transformer's tokens (L, F): [LayerNorm](layer/LayerNorm) with "Each position", or [RMSNorm](layer/RMSNorm). GroupNorm takes the first axis as the channels, and for tokens that axis is the positions.

## How to use it

1. Find **GroupNorm** in the palette on the left, in the "Normalization" family, or type its name into the search box. A click puts the layer on the canvas.
2. Put it after a convolution and before the activation: [Conv2d](layer/Conv2d) → GroupNorm → [ReLU](layer/ReLU), or [SiLU](layer/SiLU) as in diffusion U-Nets.
3. Choose the number of groups so that the number of channels divides by it exactly.
4. Press **Build**. The node shows the input's shape and the number of parameters: 2 per channel.

### Groups (num_groups) {#num_groups}

How many groups to split the channels into. 8 by default, at least 1. The number of channels C must divide by the number of groups exactly: every group gets C / G channels.

- **1**: all channels in one group, the example is normalized as a whole.
- **C**: every channel on its own (instance normalization).
- **In between** is the usual choice: 8 groups of 4 channels for a 32-channel convolution, 32 groups in the blocks of the Stable Diffusion U-Net.

If the channels do not divide by the number of groups, the editor suggests the nearest values that fit: "Set num_groups to …". What happens when the connection picks a shape by itself is described under "Limits".

The epsilon that guards against dividing by zero cannot be set: it is 0.00001, PyTorch's default.

## Limits

- **The channels are the first axis.** A picture (C, H, W), a signal (C, L) and a vector (F) all fit; in a vector every feature counts as a channel. In a sequence of tokens (L, F) the first axis is the positions, so the groups are made of positions, not of features. For tokens, take LayerNorm.
- **C must divide by G.** If the connection is pinned to "Direct — no change", the build stops with an error like "GroupNorm “gn”: 6 channels do not split into 4 equal groups". In "[auto](edge/auto)" mode, though, the connection looks for a transform after which the number divides, and may silently [flatten the picture into a vector](edge/flatten). Every number then becomes a channel: for a 6×28×28 picture with 4 groups that is 4,704 "channels" and 9,408 parameters instead of 12. After "Build", check the shape on the node.
- **A group of one number is useless.** In a vector with as many groups as features, every group holds one number. Once the mean is subtracted, it becomes 0, and the layer gives out only its shift β, whatever the input.
- **The server's limit.** The layer's parameters count towards the total: a network of more than 25 million parameters does not train on this server.

## How it works

Take one example — a picture (C, H, W) — and G groups. Group g is made of C / G neighbouring channels: the first group is channels 0…C/G − 1, the second the next C/G, and so on. For a group the layer works out the mean and the variance (the average squared distance from the mean) over all its (C / G) · H · W numbers:

> μ_g = (the sum of x[c, h, w] over the channels c of group g and all h, w) / ((C / G) · H · W)

> σ²_g = (the sum of (x[c, h, w] − μ_g)² over the same numbers) / ((C / G) · H · W)

Then every number is normalized by its group's statistics, while every channel has its own scale γ and shift β:

> y[c, h, w] = γ_c · (x[c, h, w] − μ_g) / √(σ²_g + ε) + β_c,   ε = 0.00001

In a signal (C, L) the positions take the place of the pixels; in a vector there are only the features themselves.

**Compared with the other normalizations**, for a picture (C, H, W):

| Layer | Mean and spread are taken over | Depends on the batch |
|---|---|---|
| BatchNorm2d | one channel of every picture in the batch, all pixels | yes |
| LayerNorm without "Each position" | all the numbers of one picture | no |
| GroupNorm, G groups | one group of C / G channels of one picture | no |
| GroupNorm, G = C | one channel of one picture | no |

**Parameters.** 2 · C: a γ and a β per channel. The number of groups does not change them. A 32-channel convolution gets 64.

**Starting values.** γ = 1, β = 0.

**Training.** The gradient — the correction training sends backwards, to the earlier layers — flows through every group's μ and σ². The optimizer changes γ and β like any other weights. There are no running averages: in training, when measured, in [Try it](result/try) and in [Inside the model](result/inside) the layer computes the same way.

**What the editor does.**

- When building, it takes the number of channels C from the input's first axis and checks that C divides by the number of groups.
- The output's shape is the input's shape; there are 2 · C parameters.
- When exporting to PyTorch, the layer becomes the line `nn.GroupNorm(8, 32, eps=1e-05, affine=True)`: the number of groups, then the number of channels.

```python
import torch, torch.nn as nn

gn = nn.GroupNorm(8, 32)                      # 32 channels: 8 groups of 4
x = torch.randn(2, 32, 28, 28) * 3 + 1
y = gn(x)
first = y[0, :4]                              # the first group of the first picture
print(first.mean(), first.std())              # about 0 and about 1
print(sum(p.numel() for p in gn.parameters()))    # 64 = 2 · 32
```

## Examples

### Simple example: a convolutional network with a batch of 8 {#example-simple}

A network for MNIST digits that learns from small batches of 8 pictures. The convolution finds 32 patterns of 3×3, GroupNorm splits its channels into 8 groups of 4 and normalizes every group inside every picture, ReLU keeps the positive responses, and MaxPool2d halves the picture. The "auto" connection flattens 32 × 14 × 14 = 6,272 numbers into a vector, and a Linear picks the digit.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "conv", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "gn", "type": "GroupNorm", "params": {"num_groups": 8}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "pool", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv"], ["conv", "gn"], ["gn", "act"], ["act", "pool"], ["pool", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "batch_size": 8},
  "expect": {"params": 63114, "out": [10], "shapes": {"gn": [32, 28, 28], "pool": [32, 14, 14]}}
}
```

It has 63,114 parameters, 64 of them in GroupNorm. Every group's statistics come from 4 · 28 · 28 = 3,136 numbers of one picture, so the small batch does not hurt it. Put a BatchNorm2d in GroupNorm's place, train with the same batch of 8, and compare the curves.

### Advanced example: a residual block as in a U-Net {#example-advanced}

This is how a residual block of a diffusion U-Net is built. After the "stem" — a 32-channel convolution — come two steps of "GroupNorm → SiLU → 3×3 convolution", and [Add](layer/Add) adds the block's input to the result. At the end, as at a U-Net's output, there is one more GroupNorm and SiLU. Here the block solves a simple task: [AdaptiveAvgPool2d](layer/AdaptiveAvgPool2d) brings every channel down to one number, and a Linear picks the MNIST digit.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "stem", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "gn1", "type": "GroupNorm", "params": {"num_groups": 8}},
    {"id": "act1", "type": "SiLU", "params": {}},
    {"id": "conv1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "gn2", "type": "GroupNorm", "params": {"num_groups": 8}},
    {"id": "act2", "type": "SiLU", "params": {}},
    {"id": "conv2", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "add", "type": "Add", "params": {}},
    {"id": "gn3", "type": "GroupNorm", "params": {"num_groups": 8}},
    {"id": "act3", "type": "SiLU", "params": {}},
    {"id": "gap", "type": "AdaptiveAvgPool2d", "params": {"output_size": [1, 1]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "stem"], ["stem", "gn1"], ["gn1", "act1"], ["act1", "conv1"], ["conv1", "gn2"], ["gn2", "act2"], ["act2", "conv2"], ["conv2", "add"], ["stem", "add"], ["add", "gn3"], ["gn3", "act3"], ["act3", "gap"], ["gap", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "batch_size": 8},
  "expect": {"params": 19338, "out": [10], "shapes": {"gn1": [32, 28, 28], "add": [32, 28, 28], "gap": [32, 1, 1]}}
}
```

The network has 19,338 parameters, 64 in each of the three GroupNorms. Here the normalization comes before the convolution, not after it: the skip branch gets the un-normalized input, and the sum carries it through the block as it is. This is how U-Net blocks are stacked deep. Try setting `gn1` to one group or to 32: the build still passes, and only the channels the statistics are taken over change.
