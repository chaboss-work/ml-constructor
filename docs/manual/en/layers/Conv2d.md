---
id: layer/Conv2d
title: Conv2d — a 2-D convolution
summary: Slides small learned filters over a picture and, at every spot, measures how much the patch looks like each filter; this is how a network finds edges, patterns and objects.
group: layer/conv
order: 10
keywords: convolution, CNN, convolutional network, filter, kernel, stride, padding, feature map, nn.Conv2d
---

## What it is

Conv2d is the main layer of the networks that work with pictures. It owns a small square of weights — a filter, also called a kernel — for example 3×3. The layer slides the filter over the picture. At every position it multiplies the numbers under the filter by the filter's weights and adds everything up. That gives one number: how much this patch looks like the filter's pattern. Once the filter has crossed the whole picture, it has drawn a new picture, a feature map. Where the pattern was found, the numbers are large.

The layer has as many filters as you set in "Out channels". A channel is one layer of a picture: a colour photo has three (red, green, blue), and a feature map has one per filter. Every filter looks into all the input channels at once. The network finds the filters' weights itself during training.

## Why you need it

- **To recognize pictures.** MNIST digits, CIFAR-10 objects, photos. The first convolutions find edges and blobs, the next ones build corners and textures out of them, and deeper ones find parts of objects.
- **To find a thing wherever it is.** One and the same filter crosses the whole picture, so it finds a pattern in a corner just as it finds it in the middle.
- **To save weights.** 16 filters of 3×3 over a one-channel picture are 144 weights and 16 shifts, however large the picture. A [Linear](layer/Linear) that gave the same 16 × 28 × 28 numbers from a 28×28 picture would need almost 10 million weights.
- **Anything laid out on a grid.** Maps, audio spectrograms, game boards — wherever neighbours in two directions matter.
- **To shrink a picture while learning.** A convolution with stride 2 halves the picture and learns by itself what to keep. ResNet does this instead of pooling.

When not to use it. Tables and plain vectors need a [Linear](layer/Linear). Signals over time (audio, sensors) need a [Conv1d](layer/Conv1d); videos and 3-D scans need a [Conv3d](layer/Conv3d). To make a picture larger there are [ConvTranspose2d](layer/ConvTranspose2d) and [Upsample](layer/Upsample). To shrink one with no weights at all, use [MaxPool2d](layer/MaxPool2d).

## How to use it

1. Find **Conv2d** in the palette on the left, in the "Convolution" family, or type its name into the search box. A click puts the layer on the canvas.
2. Draw a connection from the layer before it to Conv2d. The layer reads a C×H×W picture: channels × height × width. If a vector arrives, an "auto" connection folds it into a picture by itself ([fold into an image](edge/to_image)); for example 784 numbers become 1×28×28.
3. Set the out channels, the kernel, the stride and the padding.
4. Press **Build**. The node shows the output's shape and the number of parameters.

You do not set the number of input channels: the layer reads it from the input's shape.

### Out channels (out_channels) {#out_channels}

How many filters the layer has, that is, how many feature maps it gives out. 16 by default, at least 1.

- A first convolution usually has 16 to 64 channels. Further on the channels grow, 32 → 64 → 128, while the picture shrinks: the network trades "where" for "what".
- More channels let the layer find more different patterns, but cost more parameters and more work. The parameters grow with the product of the input and output channels.
- The last convolution of a decoder has as many channels as the picture: 1 for greyscale, 3 for colour.

### Kernel (kernel_size) {#kernel_size}

The side of the square filter, k×k. 3 by default, at least 1. One number sets both the height and the width.

- **3** is the most common choice: VGG and ResNet are made almost entirely of 3×3 convolutions. Two of them in a row see a 5×5 patch with fewer weights than one 5×5 convolution: 2 · 9 = 18 against 25 for every pair of channels.
- **5 or 7** in the first layer, to take in a larger patch at once. ResNet starts with a kernel of 7 and a stride of 2.
- **1**: a 1×1 convolution does not look at the neighbours. It mixes the channels inside every pixel on its own. It is used to change the number of channels, for example on ResNet's shortcut.

The kernel cannot be larger than the picture plus its padding; otherwise the build reports "The picture is too small for this layer".

### Stride (stride) {#stride}

How many pixels the filter moves at a time. 1 by default, at least 1.

- **1**: the filter stops at every position. The picture keeps its size or shrinks a little, depending on the padding.
- **2**: the filter jumps over every other pixel, and the picture shrinks to about half on each side. This is shrinking with learning, instead of [MaxPool2d](layer/MaxPool2d).
- A stride larger than the kernel skips some pixels: the filter never sees them.

### Padding (padding) {#padding}

How many rows of zeros to add around the picture, on every side, before the convolution. 0 by default, at least 0.

Without padding the filter cannot centre itself on an edge pixel, so every convolution trims the borders: a 28×28 picture becomes 26×26 after a kernel of 3. To keep the size at stride 1, set the padding to (k − 1) / 2: 1 for a kernel of 3, 2 for 5, 3 for 7. There is no `padding='same'` mode as in PyTorch: the padding is always a number. With an even kernel the size cannot be kept exactly.

Keeping the size matters when the convolution's output is added to its input ([Add](layer/Add) in a residual block) or joined with another feature map ([Concat](layer/Concat)).

## Limits

- **The input must be a picture (C, H, W).** An "auto" connection folds a vector into a picture: 784 → 1×28×28, 128 → 2×8×8. A sequence (L, F) becomes a one-channel picture 1×L×F. Conv2d does not read a four-axis volume; [Conv3d](layer/Conv3d) does. If no transform fits, the build stops with the error "Nothing can adapt this connection by itself".
- **The kernel has to fit.** If on either side H + 2 · padding is smaller than the kernel, nothing of the picture is left. The editor reports "The picture is too small for this layer" and offers fixes: add padding, take a smaller kernel, and sometimes delete the layer and connect its neighbours directly. It tries every fix on a copy of the network first and shows only the ones that remove the error. This usually happens when several pooling layers have already shrunk the picture.
- **The kernel is square; the stride and the padding are the same for the height and the width.** The layer has no rectangular kernels, no dilation, no groups, no switch to drop the shift and no padding other than zeros.
- **Every setting is a whole number:** channels, kernel and stride from 1, padding from 0.
- **Memory.** The layer keeps a C_out × H_out × W_out feature map for every example of a batch. A batch is the group of examples the network handles in one training step. Wide convolutions over large pictures take a lot of memory and time, especially on a CPU.
- **Training limit.** A network of more than 25 million parameters does not train on this server: you can build it and look at it.

## How it works

Say a picture of shape (C_in, H, W) comes in, and the layer has C_out out channels, a kernel k, a stride s and a padding p. First, p rows of zeros are added around the picture; call the result x. Then, for every output channel o and every output cell (i, j), the layer computes:

> y[o, i, j] = b[o] + the sum of W[o, c, u, v] · x[c, i·s + u, j·s + v] over all input channels c and all u, v from 0 to k − 1.

Filter o is laid on the picture with its top-left corner at (i·s, j·s). Every weight is multiplied by the number under it in every input channel, everything is added up, and the shift b[o] is added. Strictly speaking this is a cross-correlation, since the filter is not flipped, but neural networks call it a convolution.

**Output size.** For each side separately:

> H_out = ⌊(H + 2·p − k) / s⌋ + 1, W_out = ⌊(W + 2·p − k) / s⌋ + 1, where ⌊ ⌋ rounds down.

A few combinations for a 28×28 picture:

| Kernel | Stride | Padding | Output |
|---|---|---|---|
| 3 | 1 | 0 | 26×26 |
| 3 | 1 | 1 | 28×28 |
| 5 | 1 | 2 | 28×28 |
| 3 | 2 | 1 | 14×14 |
| 4 | 2 | 1 | 14×14 |
| 7 | 2 | 3 | 14×14 |

**Parameters.** Every filter has C_in · k · k weights and one shift, and there are C_out filters:

> parameters = C_in · C_out · k² + C_out

For 1 input channel, 16 output channels and a kernel of 3 that is 1 · 16 · 9 + 16 = 160. For 16 → 32 channels: 16 · 32 · 9 + 32 = 4,640. The picture's size is not in the formula: the same layer works on 28×28 and on 1000×1000.

**Work.** One example takes C_out · H_out · W_out · C_in · k² multiplications. A 16 → 32 convolution with a kernel of 3 and padding 1 on a 28×28 picture does about 3.6 million multiplications, though it has only 4,640 weights. That is why convolutional networks are small in memory but slow to compute.

**Receptive field.** This is the patch of the original picture that one output number depends on. For one convolution it is k×k. Every further layer widens it by (k − 1) times the product of the strides of all the layers before it:

> r = 1 + (k₁ − 1) + (k₂ − 1) · s₁ + (k₃ − 1) · s₁ · s₂ + …

Two 3×3 convolutions see 5×5, three see 7×7. The chain "3×3 convolution → 2×2 pooling with stride 2 → 3×3 convolution" sees 1 + 2 + 1 + 2 · 2 = 8 pixels on a side. This is how deep networks with pooling see the whole picture even though each of their filters is small.

**Starting values.** The editor builds the layer as PyTorch's `nn.Conv2d` and keeps its starting values. Every weight and every shift is drawn at random, evenly, from −1/√n to 1/√n, where n = C_in · k² is how many input numbers one filter sees.

**Training.** A gradient is a number that says how the loss changes if a weight changes a tiny bit. For a convolution, the gradient of a weight W[o, c, u, v] is gathered from every position of the filter: it is a sum over all output cells of the input number under that weight times how the loss depends on that cell. So every filter learns from the whole picture at once.

**What the editor does.**

- When building, it takes the shape that arrives through the connection and checks that it is a three-axis picture. The number of input channels C_in is the first axis.
- It works out H_out and W_out with the formula above. If the output would be empty, it shows an error with ready fixes.
- It shows the output's shape and the number of parameters on the node and in the right panel.
- When exporting to PyTorch, the layer becomes the line `nn.Conv2d(C_in, C_out, kernel_size=k, stride=s, padding=p)`.
- After a classifier has trained, the [Inside the model](result/inside) window shows what every convolution sees in a chosen example (its most active channels), and the first convolution's filters as small pictures.

```python
import torch
import torch.nn as nn

conv = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
x = torch.randn(8, 1, 28, 28)                       # a batch of 8 pictures, 1×28×28
print(conv(x).shape)                                 # torch.Size([8, 16, 28, 28])
print(sum(p.numel() for p in conv.parameters()))     # 160 = 1·16·9 + 16
```

## Examples

### Simple example: a first convolutional network on MNIST {#example-simple}

A 28×28 digit goes through one convolution with 8 filters of 3×3. Padding 1 keeps the size, so out come 8 feature maps of 28×28. [ReLU](layer/ReLU) zeroes the negative responses, and [MaxPool2d](layer/MaxPool2d) shrinks the maps to 14×14. The connection into Linear flattens the 8 × 14 × 14 = 1,568 numbers into a vector by itself, and Linear gives 10 scores, one per digit.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "conv", "type": "Conv2d", "params": {"out_channels": 8, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "pool", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv"], ["conv", "act"], ["act", "pool"], ["pool", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 15770, "out": [10], "shapes": {"conv": [8, 28, 28], "pool": [8, 14, 14]}}
}
```

The convolution has just 1 · 8 · 9 + 8 = 80 parameters, Linear 1,568 · 10 + 10 = 15,690, together 15,770. Choose the MNIST dataset and press "Train". Then open [Inside the model](result/inside): it shows which strokes of a digit each of the 8 filters lights up. Try padding 0: the map becomes 26×26, 13×13 after pooling, and Linear shrinks to 13,530 parameters.

### Advanced example: a ResNet residual block on CIFAR-10 {#example-advanced}

This is how ResNet begins. A 3×32×32 colour picture goes through a first convolution with 32 channels. Then comes a residual block: two 3×3 convolutions with [BatchNorm2d](layer/BatchNorm2d), and [Add](layer/Add) adds their result to the block's input. The block only learns a correction to its input, which is why very deep networks of such blocks train well. Padding 1 in every convolution of the block keeps the 32×32 size; otherwise Add could not sum the maps. Then a convolution with stride 2 shrinks the picture to 16×16 and doubles the channels to 64, as ResNet does when it moves to its next stage.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "stem", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "stem_bn", "type": "BatchNorm2d", "params": {}},
    {"id": "stem_act", "type": "ReLU", "params": {}},
    {"id": "conv1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "bn1", "type": "BatchNorm2d", "params": {}},
    {"id": "act1", "type": "ReLU", "params": {}},
    {"id": "conv2", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "bn2", "type": "BatchNorm2d", "params": {}},
    {"id": "add", "type": "Add", "params": {}},
    {"id": "act2", "type": "ReLU", "params": {}},
    {"id": "down", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 2, "padding": 1}},
    {"id": "down_bn", "type": "BatchNorm2d", "params": {}},
    {"id": "down_act", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "stem"], ["stem", "stem_bn"], ["stem_bn", "stem_act"], ["stem_act", "conv1"], ["conv1", "bn1"], ["bn1", "act1"], ["act1", "conv2"], ["conv2", "bn2"], ["bn2", "add"], ["stem_act", "add"], ["add", "act2"], ["act2", "down"], ["down", "down_bn"], ["down_bn", "down_act"], ["down_act", "fc"], ["fc", "out"]],
  "edge_settings": [{"source": "down_act", "target": "fc", "transform": "global_pool", "params": {"mode": "avg"}}],
  "train": {"dataset": "cifar10"},
  "expect": {"params": 38858, "out": [10], "shapes": {"stem": [32, 32, 32], "add": [32, 32, 32], "down": [64, 16, 16]}}
}
```

It has 38,858 parameters, almost all in the convolutions: 896 in the first one, 9,248 in each of the block's two and 18,496 in the stride-2 one. The connection from `down_act` to Linear is set to [global pooling](edge/global_pool): each of the 64 channels is averaged into one number, and Linear gets 64 · 10 + 10 = 650 parameters. Left on "auto", the connection would flatten all 64 × 16 × 16 = 16,384 numbers, and Linear would grow to 163,850 parameters. The example opens with short training settings: 3 epochs and 512 samples. For better accuracy raise "Epochs" and "Samples", but keep in mind that CIFAR-10 is slow on a CPU.
