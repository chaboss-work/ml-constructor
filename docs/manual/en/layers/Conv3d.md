---
id: layer/Conv3d
title: Conv3d — a 3-D convolution
summary: Slides small learned cube-shaped filters over a volume or a video and finds patterns in depth (or time), height and width at once.
group: layer/conv
order: 30
keywords: convolution, 3-D convolution, 3D convolution, Conv3d, volume, video, CT, MRI, voxels, kernel, stride, padding, nn.Conv3d
---

## What it is

Conv3d is a convolution along three axes at once. It reads a volume of shape (C, D, H, W): channels × depth × height × width. Depth is a third axis of space, or time. In a video the depth is the frames: 16 colour frames of 64×64 make a 3 × 16 × 64 × 64 volume. In a computed tomography (CT) scan the depth is the slices of the body, lying in a stack.

A filter here is a small cube of weights, k × k × k, that covers all the channels at once. The layer slides the cube through the volume; at every position it multiplies the numbers under it by the weights and adds them up. The result is a new volume, a feature map: where the volume holds the filter's pattern, the numbers are large. There are as many output maps as filters.

It is the same as [Conv2d](layer/Conv2d), except that the filter moves along three axes instead of two. The network finds the filters' weights itself during training.

## Why you need it

- **Video.** A convolution across frames sees not only the picture but also the motion: how a pattern shifts from frame to frame. This is how actions are recognized: a person waves, jumps, sits down.
- **Volume scans.** CT and MRI scans are made of slices. A tumour or a blood vessel runs through several neighbouring slices, and a 3-D filter sees it whole.
- **3-D shapes.** An object can be described with little cubes, voxels: one channel where 1 means "there is matter here" and 0 means "empty". Conv3d learns to recognize such shapes.
- **Data on a 3-D grid.** For example, fields of temperature or pressure in a volume.

When not to use it. Pictures need a [Conv2d](layer/Conv2d), signals over time a [Conv1d](layer/Conv1d). Conv3d is a heavy layer: with a kernel of 3 it has almost three times the weights of a Conv2d with the same channels, and it computes over the whole volume, not one picture. If the depth does not matter, make do with a 2-D convolution.

## How to use it

1. Find **Conv3d** in the palette on the left, in the "Convolution" family, or type its name into the search box.
2. Feed it a volume (C, D, H, W). The only way to get one is an Input whose shape has four numbers, such as "1, 8, 32, 32": connections do not build a volume out of a picture or a vector.
3. Set the number of filters, the kernel size, the stride and the padding. The default of 64 channels is a lot for Conv3d; start with 8–16.
4. Put a [Flatten](layer/Flatten) in front of a [Linear](layer/Linear): an "auto" connection does not flatten a volume by itself.
5. Press **Build**. The node shows the output's shape and the number of parameters.

You do not set the number of input channels: the layer reads it from the input's shape.

### Out channels (out_channels) {#out_channels}

How many filters the layer has, that is, how many feature maps it gives out. 64 by default, at least 1.

- Every output channel is a whole D_out × H_out × W_out volume, so memory grows fast. Start with 8–16 channels in the first layer.
- The layer's parameters grow with the product of the input and output channels.

### Kernel size (kernel_size) {#kernel_size}

The side of the cube-shaped filter: k × k × k. 3 by default, at least 1.

- **3** is the usual choice: the filter sees 27 neighbouring cells of the volume.
- **Larger**: there are k³ weights for every pair of channels, already 125 with a kernel of 5.
- **1**: the filter does not look at the neighbours and only mixes the channels in every cell.

One number sets the kernel along all three axes. The kernel cannot be larger than the volume plus its padding along any axis; otherwise the build stops with an error.

### Stride (stride) {#stride}

How many cells the filter moves at a time, the same along all three axes. 1 by default, at least 1.

- **1**: the size stays the same or shrinks a little.
- **2**: the volume shrinks to about half along every axis, that is, to an eighth of its cells. The palette has no pooling for volumes, so this is the way to shrink one.

### Padding (padding) {#padding}

How many layers of zeros to add around the volume on every side, along all three axes. **1** by default, at least 0.

With a kernel of 3 and stride 1, padding 1 keeps the size. With another odd kernel, set (k − 1) / 2. If you change the kernel, remember to change the padding too.

## Limits

- **The input must have exactly four axes (C, D, H, W).** A volume comes only from an Input. An "auto" connection builds a volume neither from a picture nor from a vector, and the "Reshape (same values)" and "Learnable projection" transforms on a connection give at most three axes. If a picture arrives, the build stops, and the message says that Conv3d "reads a volume (C×D×H×W)".
- **Datasets.** MNIST and CIFAR-10 give pictures, not volumes. A network with Conv3d can train, for example, on ["Gaussian blobs"](data/blobs): that dataset adapts to any input shape.
- **What can come after it.** Activations such as [ReLU](layer/ReLU) work on a volume. Of the normalizations, [GroupNorm](layer/GroupNorm) fits and [BatchNorm2d](layer/BatchNorm2d) does not: it expects a picture. There is no pooling for volumes, and [global pooling on the connection](edge/global_pool) works with pictures only. To move on to Linear you need a [Flatten](layer/Flatten), as a node or as the ["Flatten to a vector"](edge/flatten) transform on the connection.
- **The kernel is a cube; the stride and the padding are the same along all axes.** A kernel such as 1 × 3 × 3, which only looks inside a frame, cannot be set. There is no dilated kernel and no channel groups either.
- **The kernel has to fit along every axis.** If along any axis the side plus 2 · padding is smaller than the kernel, the build stops with an error. For example, for a 2 × 16 × 16 volume with a kernel of 5 and padding 1, the message is "Conv3d ('c1'): a 5-wide kernel does not fit in 2×16×16", with the fixes "Add padding 2" and "Use a 4-wide kernel". A thin volume with only a few slices most often runs out of depth.
- **The values are checked when building.** Channels, kernel and stride start at 1, padding at 0. Otherwise there is an error such as "Conv3d “…”: “Stride” must be at least 1, got 0" and a fix.
- **Memory and time.** The layer keeps C_out maps of D_out × H_out × W_out for every example of a batch. A batch is the group of examples the network handles in one training step. 3-D networks train slowly on a CPU.
- **Training limit.** A network of more than 25 million parameters does not train on this server: you can build it and look at it.

## How it works

Say a volume of shape (C_in, D, H, W) comes in, and the layer has C_out filters, a kernel k, a stride s and a padding p. First, p layers of zeros are added around the volume on every side; call the result x. Then, for every output channel o and every cell (d, i, j):

> y[o, d, i, j] = b[o] + the sum of W[o, c, u, v, w] · x[c, d·s + u, i·s + v, j·s + w] over all input channels c and all u, v, w from 0 to k − 1.

**Output size** is worked out along every axis separately, with the same formula as for Conv2d:

> D_out = ⌊(D + 2·p − k) / s⌋ + 1, and likewise H_out and W_out; ⌊ ⌋ rounds down.

For example, a 16 × 64 × 64 volume with a kernel of 3, stride 2 and padding 1 becomes 8 × 32 × 32.

**Parameters.** Every filter has C_in · k³ weights and one shift:

> parameters = C_in · C_out · k³ + C_out

For 1 input channel, 8 filters and a kernel of 3: 1 · 8 · 27 + 8 = 224. For 16 → 32 channels: 16 · 32 · 27 + 32 = 13,856, almost three times as many as a Conv2d with the same channels (4,640).

**Work.** One example takes C_out · D_out · H_out · W_out · C_in · k³ multiplications. For the first convolution of the advanced example below (3 → 16 channels, a 16 × 64 × 64 output) that is about 85 million multiplications for every video clip.

**Receptive field** grows as for [Conv2d](layer/Conv2d), but along three axes at once: two convolutions with a kernel of 3 and stride 1 see a 5 × 5 × 5 cube.

**Starting values.** The editor builds the layer as PyTorch's `nn.Conv3d` and keeps its starting values: every weight and shift is drawn at random, evenly, from −1/√n to 1/√n, where n = C_in · k³.

**What the editor does.**

- It takes the shape that arrives through the connection and checks that it has four axes. The number of input channels C_in is the first axis.
- It checks the settings and works out the output size along every axis. If the output would be empty along any axis, it shows an error with fixes.
- It shows the output's shape and the number of parameters on the node and in the right panel.
- When exporting to PyTorch, the layer becomes the line `nn.Conv3d(C_in, C_out, kernel_size=k, stride=s, padding=p)`.

```python
import torch
import torch.nn as nn

conv = nn.Conv3d(1, 8, kernel_size=3, stride=2, padding=1)
x = torch.randn(4, 1, 8, 32, 32)                     # a batch of 4 volumes: 1 channel × 8 slices × 32 × 32
print(conv(x).shape)                                 # torch.Size([4, 8, 4, 16, 16])
print(sum(p.numel() for p in conv.parameters()))     # 224 = 1·8·27 + 8
```

## Examples

### Simple example: a classifier of volume scans {#example-simple}

The input is a small volume scan: 1 channel, 8 slices of 32 × 32. One convolution with 8 filters and stride 2 shrinks it to 4 × 16 × 16. [Flatten](layer/Flatten) turns the 8 × 4 × 16 × 16 = 8,192 numbers into a vector, and Linear picks one of 4 classes.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 8, 32, 32]}},
    {"id": "conv", "type": "Conv3d", "params": {"out_channels": 8, "kernel_size": 3, "stride": 2, "padding": 1}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv"], ["conv", "act"], ["act", "flat"], ["flat", "fc"], ["fc", "out"]],
  "train": {"dataset": "blobs"},
  "expect": {"params": 32996, "out": [4], "shapes": {"conv": [8, 4, 16, 16], "flat": [8192]}}
}
```

It has 224 parameters in the convolution and 32,772 in Linear, 32,996 in all. Delete `flat`, connecting `act` to `fc` directly, and press "Build": the build stops, because an "auto" connection cannot flatten a volume. Instead of the node, you can choose the "Flatten to a vector" transform on that connection. The example trains on "Gaussian blobs": the constructor has no real scans, and this dataset checks that the network is built correctly and learns.

### Advanced example: recognizing actions in video {#example-advanced}

A clip of 16 colour frames of 64 × 64 is a 3 × 16 × 64 × 64 volume. The first convolution, with 16 filters, keeps the size, followed by [GroupNorm](layer/GroupNorm) and ReLU. Then come three convolutions with stride 2; each halves the volume along every axis and adds channels: 16 × 64 × 64 → 8 × 32 × 32 → 4 × 16 × 16 → 2 × 8 × 8. Flatten and Linear pick one of 10 actions.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [3, 16, 64, 64]}},
    {"id": "c1", "type": "Conv3d", "params": {"out_channels": 16, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "gn", "type": "GroupNorm", "params": {"num_groups": 8}},
    {"id": "r1", "type": "ReLU", "params": {}},
    {"id": "c2", "type": "Conv3d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 2, "padding": 1}},
    {"id": "r2", "type": "ReLU", "params": {}},
    {"id": "c3", "type": "Conv3d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 2, "padding": 1}},
    {"id": "r3", "type": "ReLU", "params": {}},
    {"id": "c4", "type": "Conv3d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 2, "padding": 1}},
    {"id": "r4", "type": "ReLU", "params": {}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "c1"], ["c1", "gn"], ["gn", "r1"], ["r1", "c2"], ["c2", "r2"], ["r2", "c3"], ["c3", "r3"], ["r3", "c4"], ["c4", "r4"], ["r4", "flat"], ["flat", "fc"], ["fc", "out"]],
  "train": {"dataset": "blobs"},
  "expect": {"params": 263146, "out": [10], "shapes": {"c1": [16, 16, 64, 64], "c2": [32, 8, 32, 32], "c3": [64, 4, 16, 16], "c4": [64, 2, 8, 8], "flat": [8192]}}
}
```

It has 263,146 parameters: 1,312, 13,856, 55,360 and 110,656 in the convolutions, 32 in GroupNorm and 81,930 in Linear. The real load here is not the parameters but the size of the maps. The first convolution gives 16 × 16 × 64 × 64 = 1,048,576 numbers for every clip, more than a million, and all of it is kept until the backward pass. That is why there are few channels at the start and the volume is shrunk with stride 2 right away. GroupNorm splits the 16 channels into 8 groups of 2 and normalizes every group within one example, so it works even with a small batch. The example opens with short training settings: 3 epochs and 512 samples. If you raise them, such a network trains slowly on a CPU.
