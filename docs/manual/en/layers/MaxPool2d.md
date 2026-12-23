---
id: layer/MaxPool2d
title: MaxPool2d — max pooling
summary: Splits every feature map into small windows and keeps the largest number of each window; the picture shrinks, and the layer has no weights.
group: layer/pool
order: 10
keywords: pooling, max pooling, downsampling, subsampling, window, maximum, nn.MaxPool2d, CNN
---

## What it is

MaxPool2d makes a picture smaller. It splits every feature map into small windows, usually 2×2, and keeps one number of each window: the largest. Four numbers become one, and the picture becomes half as tall and half as wide.

The layer learns nothing: it has no weights. It just answers the question "was there a strong response in this window". A feature map after a convolution shows where a pattern was found. After MaxPool2d a coarser map remains: "the pattern was here, roughly in this place".

## Why you need it

- **To shrink feature maps between convolutions.** Every 2×2 pooling cuts the amount of numbers by four. The next convolutions have less work, and the [Linear](layer/Linear) at the end gets fewer inputs and fewer parameters.
- **To widen what the next convolutions see.** A 3×3 convolution right after a 2×2 pooling covers a 6×6 patch of the map that went into the pooling, instead of 3×3 without it.
- **To tolerate small shifts.** If a pattern moves by a pixel but stays in the same window, the maximum does not change. The network depends less on the exact position of a thing.
- **Classic networks.** VGG shrinks its pictures with 2×2 poolings only, and ResNet puts a 3×3 pooling with stride 2 right after its first convolution.

When not to use it. If the shrinking should learn too, use a convolution with [stride 2](layer/Conv2d#stride). If every pixel should count, not only the strongest, use [AvgPool2d](layer/AvgPool2d). If you need an output of a fixed size whatever the input, use [AdaptiveAvgPool2d](layer/AdaptiveAvgPool2d). To bring every channel down to one number before a classifier, [global pooling on the connection](edge/global_pool) is handy.

## How to use it

1. Find **MaxPool2d** in the palette on the left, in the "Pooling" family, or type its name into the search box.
2. Connect it, usually after the activation that follows a convolution: convolution → [ReLU](layer/ReLU) → MaxPool2d.
3. Check the kernel, the stride and the padding. The defaults — a window of 2, stride 2, no padding — halve the picture.
4. Press **Build**: the node shows the new shape. The number of channels does not change, and there are 0 parameters.

### Kernel (kernel_size) {#kernel_size}

The side of the square window. 2 by default, at least 1.

- **2** is the usual choice. With stride 2 the windows sit side by side, and the picture is halved.
- **3 with stride 2**: the windows overlap by one pixel. AlexNet and the start of ResNet do this.
- **1**: a one-pixel window chooses nothing. With stride 1 the layer changes nothing; with stride 2 it just takes every other pixel.

The stride does not follow the kernel by itself. In PyTorch the stride defaults to the kernel size, but here the stride has a field of its own, set to 2. When you change the kernel, check the stride too.

### Stride (stride) {#stride}

How many pixels the window moves at a time. 2 by default, at least 1.

- **Stride equal to the kernel**: the windows sit side by side, with no overlap. Every pixel falls into exactly one window.
- **Stride smaller than the kernel**: the windows overlap, and the picture shrinks less. A kernel of 3, stride 1 and padding 1 keep the size altogether.
- **Stride larger than the kernel**: some pixels between the windows are never seen.

### Padding (padding) {#padding}

How many rows to add around every feature map before pooling. 0 by default, at least 0.

Padding lets the windows cover the picture's borders. For example, a kernel of 3, stride 2 and padding 1 turn 112×112 into 56×56, as at the start of ResNet. A padded cell never wins: PyTorch fills them with minus infinity, not with zeros.

PyTorch allows a padding of at most half the window, rounded down: at most 1 for a window of 2 or 3. The network check watches this itself: with a window of 2 and padding 2 the build stops — "MaxPool2d “…”: padding 2 is more than half of the 2×2 window — it can be at most 1" — with the fix "Set padding to 1".

## Limits

- **The input must be a picture (C, H, W).** An "auto" connection folds a vector into a picture and a sequence (L, F) into a 1×L×F picture. The layer does not read a four-axis volume: the palette has no pooling for Conv1d and Conv3d, which shrink their data with a stride instead.
- **The window has to fit.** If H + 2 · padding is smaller than the window, the build reports "The picture is too small for this layer", with a message such as "MaxPool2d “pool”: a 2×2 window does not fit in the 1×1 picture arriving". This happens after several poolings in a row: 28 → 14 → 7 → 3 → 1, and a fifth one no longer fits. The editor offers padding, a smaller window or deleting the layer.
- **The size rounds down.** 2×2 windows with stride 2 on a 7×7 picture give 3×3: the last row and the last column fall into no window. The layer has no rounding up (`ceil_mode` in PyTorch).
- **The window is square; the stride and the padding are the same for the height and the width.** There is no dilated window.
- **Every setting is a whole number:** window and stride from 1, padding from 0 and at most half the window.
- **The channels do not change, and there are no parameters.** The layer does not bring the network closer to the 25-million-parameter training limit; by shrinking the picture it even cuts the parameters of the next Linear.

## How it works

Say a feature map x of shape (C, H, W) comes in, with a window k, a stride s and a padding p. Every channel is handled on its own; channels are not mixed. For channel c and output cell (i, j):

> y[c, i, j] = the largest of the numbers x[c, i·s + u, j·s + v] over all u, v from 0 to k − 1.

For example, a 2×2 window holding 1, 5, 3 and 2 gives 5.

**Output size** is worked out as for a convolution:

> H_out = ⌊(H + 2·p − k) / s⌋ + 1, W_out = ⌊(W + 2·p − k) / s⌋ + 1, where ⌊ ⌋ rounds down.

| Window | Stride | Padding | 28×28 → | 7×7 → |
|---|---|---|---|---|
| 2 | 2 | 0 | 14×14 | 3×3 |
| 3 | 2 | 1 | 14×14 | 4×4 |
| 3 | 2 | 0 | 13×13 | 3×3 |
| 3 | 1 | 1 | 28×28 | 7×7 |

**Parameters.** Zero: taking a maximum needs no learning.

**Work.** k² − 1 comparisons per output cell, far cheaper than a convolution.

**Training.** A gradient is a number that says how the loss changes if an input or a weight changes a tiny bit. On the backward pass, the gradient of every output cell goes in full to a single input number, the window's winner. The other numbers of the window get zero. So with 2×2 windows and no overlap, the convolution before the pooling gets a learning signal from only a quarter of its cells: the ones that won.

**What the editor does.**

- It checks that a three-axis picture arrives and works out H_out and W_out with the formula above.
- If the window does not fit, it shows an error with checked fixes.
- The node shows the new shape and 0 parameters.
- When exporting to PyTorch, the layer becomes the line `nn.MaxPool2d(kernel_size=k, stride=s, padding=p)`.

```python
import torch
import torch.nn as nn

pool = nn.MaxPool2d(kernel_size=2, stride=2)
x = torch.tensor([[[[1., 5., 0., 2.],
                    [3., 2., 4., 1.],
                    [0., 1., 7., 8.],
                    [6., 2., 3., 0.]]]])      # one 1×4×4 picture
print(pool(x))                               # [[5., 4.], [6., 8.]] — the maximum of every 2×2 window
```

## Examples

### Simple example: two poolings in an MNIST network {#example-simple}

Two "convolution + ReLU" pairs, each followed by MaxPool2d. The first convolution gives 8 maps of 28×28, and pooling makes them 14×14. The second convolution gives 16 maps of 14×14, and the second pooling 7×7. Linear receives 16 × 7 × 7 = 784 numbers: as many as the digit has pixels, but now they are 16 maps of the strokes that were found.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "c1", "type": "Conv2d", "params": {"out_channels": 8, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "r1", "type": "ReLU", "params": {}},
    {"id": "p1", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "c2", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "r2", "type": "ReLU", "params": {}},
    {"id": "p2", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "c1"], ["c1", "r1"], ["r1", "p1"], ["p1", "c2"], ["c2", "r2"], ["r2", "p2"], ["p2", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 9098, "out": [10], "shapes": {"p1": [8, 14, 14], "c2": [16, 14, 14], "p2": [16, 7, 7]}}
}
```

It has 80 + 1,168 + 7,850 = 9,098 parameters, none of them in the poolings. Remove both poolings, connecting their neighbours directly, and press "Build": Linear now receives 16 × 28 × 28 = 12,544 numbers, and the whole network grows to 126,698 parameters, 14 times as many. The second convolution also takes 4 times as long.

### Advanced example: a VGG-style network for CIFAR-10 {#example-advanced}

VGG builds a network out of identical blocks: two 3×3 convolutions with padding 1, which keep the size, and a 2×2 MaxPool2d, which halves it. With every block the picture shrinks and the channels double: 32×32 with 32 channels, then 16×16 with 64. At the end come two Linear layers with a [Dropout](layer/Dropout) between them, so that the network memorizes the training pictures less.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "c1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "r1", "type": "ReLU", "params": {}},
    {"id": "c2", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "r2", "type": "ReLU", "params": {}},
    {"id": "p1", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "c3", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "r3", "type": "ReLU", "params": {}},
    {"id": "c4", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "r4", "type": "ReLU", "params": {}},
    {"id": "p2", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 128}},
    {"id": "r5", "type": "ReLU", "params": {}},
    {"id": "drop", "type": "Dropout", "params": {"p": 0.5}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "c1"], ["c1", "r1"], ["r1", "c2"], ["c2", "r2"], ["r2", "p1"], ["p1", "c3"], ["c3", "r3"], ["r3", "c4"], ["c4", "r4"], ["r4", "p2"], ["p2", "fc1"], ["fc1", "r5"], ["r5", "drop"], ["drop", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "cifar10"},
  "expect": {"params": 591274, "out": [10], "shapes": {"p1": [32, 16, 16], "c4": [64, 16, 16], "p2": [64, 8, 8], "fc1": [128]}}
}
```

It has 591,274 parameters in all, and 524,416 of them are in `fc1`, which receives 64 × 8 × 8 = 4,096 numbers. The convolutions together hold 65,568. This is typical of VGG: most of the network's weight sits in its first dense layer. If you set the connection `p2` → `fc1` to [global pooling](edge/global_pool), every channel shrinks to one number, `fc1` drops to 8,320 parameters and the whole network to 75,178. Later networks such as ResNet do exactly that. The example opens with short training settings: 3 epochs and 512 samples. For better accuracy raise "Epochs" and "Samples", but keep in mind that CIFAR-10 is slow on a CPU.
