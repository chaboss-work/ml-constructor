---
id: layer/AvgPool2d
title: AvgPool2d — average pooling
summary: Replaces every small window of a feature map with the average of its numbers; the picture shrinks and gets smoother, and the layer has no weights.
group: layer/pool
order: 20
keywords: pooling, average pooling, mean, downsampling, subsampling, smoothing, LeNet, nn.AvgPool2d
---

## What it is

AvgPool2d makes a picture smaller. It splits every feature map into small windows, usually 2×2, and replaces every window with the average of its numbers. Four numbers become one, and the picture becomes half as tall and half as wide.

It is a relative of [MaxPool2d](layer/MaxPool2d), but it takes the average instead of the largest number, so every number of a window counts. This is how an image editor scales a photo down: small details are smoothed out, the overall look stays. The layer has no weights and nothing to learn.

## Why you need it

- **To shrink feature maps while keeping a summary of the whole window.** Every pixel counts, not only the brightest one. This helps when a feature is spread over a patch: a texture, a smooth change of brightness.
- **To react less to a single outlier.** One randomly bright pixel enters the average of a 2×2 window with a quarter of its value, while the maximum takes it whole.
- **Classic networks.** LeNet-5, one of the first convolutional networks, shrank its maps by averaging. DenseNet shrinks its pictures in its transition layers with a 2×2 average pooling.
- **To scale a picture down with no learning.** AvgPool2d right after Input lowers the resolution, like scaling a photo down.

When not to use it. Classifiers more often put a [MaxPool2d](layer/MaxPool2d) between convolutions: there what matters is that a pattern was found somewhere in the window. If the shrinking should learn, use a convolution with [stride 2](layer/Conv2d#stride). To average a whole map into one number per channel before a classifier, an [AdaptiveAvgPool2d](layer/AdaptiveAvgPool2d) with a 1×1 output or [global pooling on the connection](edge/global_pool) is handier.

## How to use it

1. Find **AvgPool2d** in the palette on the left, in the "Pooling" family, or type its name into the search box.
2. Connect it after a convolution, an activation, or straight after an Input holding a picture.
3. Check the kernel, the stride and the padding. The defaults — a window of 2, stride 2, no padding — halve the picture.
4. Press **Build**: the node shows the new shape. The number of channels does not change, and there are 0 parameters.

### Kernel (kernel_size) {#kernel_size}

The side of the square window. 2 by default, at least 1.

- **2** is the usual choice: the average of four neighbouring numbers, a picture half the size.
- **3 with stride 1 and padding 1**: the size stays the same, and every number is replaced by the average of the 3×3 around it. That is a blur.
- **1**: a one-number window averages nothing. With stride 2 the layer just takes every other pixel.

The stride does not follow the kernel by itself: it has a field of its own, set to 2. When you change the kernel, check the stride too.

### Stride (stride) {#stride}

How many pixels the window moves at a time. 2 by default, at least 1.

- **Stride equal to the kernel**: the windows sit side by side, and every pixel falls into exactly one window.
- **Stride smaller than the kernel**: the windows overlap, the picture shrinks less but is smoothed more.
- **Stride larger than the kernel**: some pixels fall into no window at all.

### Padding (padding) {#padding}

How many rows of zeros to add around every feature map before pooling. 0 by default, at least 0.

The padded zeros take part in the average: a window on the border, half of it lying on the padding, is still divided by k², so its average comes out lower. The map's borders get darker. This is how PyTorch's AvgPool2d works by default, and the constructor does not change it.

PyTorch allows a padding of at most half the window, rounded down: at most 1 for a window of 2 or 3. The network check watches this itself: with a window of 3 and padding 2 the build stops — "AvgPool2d “…”: padding 2 is more than half of the 3×3 window — it can be at most 1" — with the fix "Set padding to 1".

## Limits

- **The input must be a picture (C, H, W).** An "auto" connection folds a vector into a picture and a sequence (L, F) into a 1×L×F picture. The layer does not read a four-axis volume, and the palette has no 1-D or 3-D pooling.
- **The window has to fit.** If H + 2 · padding is smaller than the window, the build reports "The picture is too small for this layer" and offers padding, a smaller window or deleting the layer.
- **The size rounds down.** 2×2 windows with stride 2 on a 7×7 picture give 3×3: the last row and the last column are lost. The layer has no rounding up.
- **The window is square; the stride and the padding are the same for the height and the width.** There is no setting to leave the padding out of the average either.
- **Every setting is a whole number:** window and stride from 1, padding from 0 and at most half the window.
- **The channels do not change, and there are no parameters.** The layer does not bring the network closer to the 25-million-parameter training limit; by shrinking the picture it even cuts the parameters of the next Linear.

## How it works

Say a feature map x of shape (C, H, W) comes in, with a window k, a stride s and a padding p; x already includes the padding. Every channel is handled on its own. For channel c and output cell (i, j):

> y[c, i, j] = (1 / k²) · the sum of the numbers x[c, i·s + u, j·s + v] over all u, v from 0 to k − 1.

For example, a 2×2 window holding 1, 5, 3 and 2 gives (1 + 5 + 3 + 2) / 4 = 2.75. [MaxPool2d](layer/MaxPool2d) would take 5 from the same window.

**Output size** is the same as for a convolution and MaxPool2d:

> H_out = ⌊(H + 2·p − k) / s⌋ + 1, W_out = ⌊(W + 2·p − k) / s⌋ + 1, where ⌊ ⌋ rounds down.

**It is a convolution with frozen weights.** AvgPool2d with a window k does the same as convolving every channel on its own with a k×k kernel whose weights all equal 1/k² and never learn. So it works as a blur followed by thinning out.

**Parameters.** Zero.

**Training.** A gradient is a number that says how the loss changes if an input changes a tiny bit. On the backward pass, the gradient of every output cell is split evenly: each of the k² numbers of the window gets a 1/k² share. Where windows overlap, the shares add up. Unlike MaxPool2d, every pixel gets a learning signal, not only the winners.

**What the editor does.**

- It checks that a three-axis picture arrives and works out H_out and W_out.
- If the window does not fit, it shows an error with checked fixes.
- The node shows the new shape and 0 parameters.
- When exporting to PyTorch, the layer becomes the line `nn.AvgPool2d(kernel_size=k, stride=s, padding=p)`.

```python
import torch
import torch.nn as nn

pool = nn.AvgPool2d(kernel_size=2, stride=2)
x = torch.tensor([[[[1., 5., 0., 2.],
                    [3., 2., 4., 1.],
                    [0., 1., 7., 8.],
                    [6., 2., 3., 0.]]]])      # one 1×4×4 picture
print(pool(x))                               # [[2.75, 1.75], [2.25, 4.50]] — the average of every 2×2 window
```

## Examples

### Simple example: a digit at half resolution {#example-simple}

This is the logistic regression from [the simple example of Linear](layer/Linear#example-simple), except that the digit is first scaled down by half. AvgPool2d replaces every 2×2 square with its average, and the 28×28 picture becomes 14×14. The digit is still recognizable, only its strokes are softer. The connection into Linear flattens the 196 numbers into a vector, and Linear gives 10 scores.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "half", "type": "AvgPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "half"], ["half", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 1970, "out": [10], "shapes": {"half": [1, 14, 14]}}
}
```

It has 196 · 10 + 10 = 1,970 parameters, four times fewer than the 7,850 of the same network on the full picture. Train both on MNIST and compare their accuracy: it shows how much about the digit is lost when the picture shrinks. Then replace AvgPool2d with a [MaxPool2d](layer/MaxPool2d) with the same settings and train again: now every square keeps its brightest pixel, and a thin stroke no longer fades by being averaged with the background.

### Advanced example: LeNet-5 {#example-advanced}

Yann LeCun's LeNet-5 (1998) read handwritten digits on bank cheques. It is a convolutional network in its purest form: a 5×5 convolution, 2×2 averaging, another 5×5 convolution, more averaging and three dense layers. The activation is [Tanh](layer/Tanh) everywhere, as in the original. Padding 2 in the first convolution keeps the 28×28 size: the original took 32×32 pictures and also got 28×28 after the convolution.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "c1", "type": "Conv2d", "params": {"out_channels": 6, "kernel_size": 5, "stride": 1, "padding": 2}},
    {"id": "t1", "type": "Tanh", "params": {}},
    {"id": "s2", "type": "AvgPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "c3", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 5, "stride": 1, "padding": 0}},
    {"id": "t3", "type": "Tanh", "params": {}},
    {"id": "s4", "type": "AvgPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "f5", "type": "Linear", "params": {"out_features": 120}},
    {"id": "t5", "type": "Tanh", "params": {}},
    {"id": "f6", "type": "Linear", "params": {"out_features": 84}},
    {"id": "t6", "type": "Tanh", "params": {}},
    {"id": "f7", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "c1"], ["c1", "t1"], ["t1", "s2"], ["s2", "c3"], ["c3", "t3"], ["t3", "s4"], ["s4", "f5"], ["f5", "t5"], ["t5", "f6"], ["f6", "t6"], ["t6", "f7"], ["f7", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 61706, "out": [10], "shapes": {"c1": [6, 28, 28], "s2": [6, 14, 14], "c3": [16, 10, 10], "s4": [16, 5, 5], "f5": [120], "f6": [84]}}
}
```

The shapes go 6×28×28 → 6×14×14 → 16×10×10 → 16×5×5, that is 400 numbers, → 120 → 84 → 10. It has 61,706 parameters, and 48,120 of them are in `f5`. The two average poolings add no weights, but without them `f5` would receive 16 × 24 × 24 = 9,216 numbers instead of 400 and would grow 23 times larger. In the original LeNet-5 the subsampling also had a learned multiplier and shift per channel; here it is a plain AvgPool2d with no weights.
