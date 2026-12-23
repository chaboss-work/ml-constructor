---
id: layer/ConvTranspose2d
title: ConvTranspose2d — a transposed convolution
summary: A learned way to enlarge a picture: every pixel stamps its filter onto the output, the stamps add up, and with stride 2 the map doubles in size. Decoders and generators work this way.
group: layer/conv
order: 50
keywords: transposed convolution, deconvolution, upsampling, enlarging, decoder, autoencoder, GAN, U-Net, checkerboard pattern, nn.ConvTranspose2d
---

## What it is

ConvTranspose2d is a convolution turned around in shape. A [Conv2d](layer/Conv2d) with stride 2 halves a picture; a ConvTranspose2d with stride 2 doubles it. It has learned weights like an ordinary convolution, so it learns by itself what to fill the new pixels with.

This is how it works. The layer has filters, small k×k squares of weights. Every input pixel lays a "stamp" of a filter, multiplied by its own value, onto the output. The stamps of neighbouring pixels land s cells apart on the output, where s is the stride. Where stamps overlap, their values add up. A small map turns into a large one.

It is sometimes called "deconvolution", but that is not accurate. It does not undo a convolution or bring back the original picture. It only gives an output of the shape that a Conv2d with the same settings had as its input.

## Why you need it

- **Autoencoder decoders.** Step by step, a small map such as 64 × 7 × 7 turns into a 28×28 picture. This is how the decoder of the "Digit VAE (draws digits)" sample in the library is built.
- **Picture generators.** The classic DCGAN network draws a picture out of random numbers with a chain of such layers with a kernel of 4 and stride 2.
- **Segmentation.** The original U-Net gives the picture back its size with 2×2 layers of stride 2, which is a ConvTranspose2d with a kernel of 2 and stride 2.
- **Enlarging that learns.** [Upsample](layer/Upsample) stretches a picture by a fixed rule, while ConvTranspose2d chooses by itself how to fill the new pixels. In the constructor, the [triplane upsampling](layer/TriplaneUpsample) is built this way.

When not to use it. If a checkerboard pattern shows up on the picture — a grid of light and dark cells — replace the layer with "Upsample + Conv2d": that pair never makes one. To shrink a picture, use a Conv2d with stride 2 or a [MaxPool2d](layer/MaxPool2d).

## How to use it

1. Find **ConvTranspose2d** in the palette on the left, in the "Convolution" family, or type its name into the search box.
2. Feed it a feature map (C, H, W). If a Linear comes before the layer, set the picture's shape on the connection with the ["Fold into an image (C×H×W)"](edge/to_image) transform.
3. Set the out channels, the kernel, the stride and the padding. The defaults — a kernel of 2, stride 2, no padding — exactly double the picture: 7×7 → 14×14.
4. Press **Build**. The node shows the output's shape and the number of parameters.

You do not set the number of input channels: the layer reads it from the input's shape.

### Out channels (out_channels) {#out_channels}

How many feature maps the layer gives out. 16 by default, at least 1.

- In a decoder the channels shrink towards the end while the picture grows: 64 → 32 → 1.
- The last layer of a decoder has as many channels as the picture: 1 for greyscale, 3 for colour.

### Kernel (kernel_size) {#kernel_size}

The side of the square filter, the stamp, k×k. 2 by default, at least 1.

- **2 with stride 2**: the stamps sit side by side without overlapping. The picture exactly doubles.
- **4 with stride 2 and padding 1**: the stamps overlap, and the picture also exactly doubles. DCGAN and the "Digit VAE" sample use this trio.
- **3 with stride 2**: the kernel does not divide by the stride, and the stamps overlap unevenly. That is where the checkerboard pattern comes from (see "How it works").

A kernel that divides by the stride is the safest choice.

### Stride (stride) {#stride}

How many output cells apart the stamps of neighbouring input pixels land. 2 by default, at least 1.

- **2**: the picture grows to about twice its size. For more, put several layers in a row.
- **1**: the picture does not double; it grows by k − 1 − 2 · padding cells. With a kernel of 3 and padding 1 the size stays the same.

### Padding (padding) {#padding}

How many rows to **cut off** each border of the output. 0 by default, at least 0.

In ConvTranspose2d the padding works the other way round from Conv2d: it adds no zeros but trims the borders. This makes the sizes come out exactly. For example, with a kernel of 4 and stride 2, 7×7 becomes 16×16 without padding and exactly 14×14 with padding 1.

## Limits

- **The input must be a picture (C, H, W).** An "auto" connection folds a vector into a picture by its own rule: 3,136 → 1×56×56, while you may need 64×7×7. After a Linear, set the shape on the connection yourself.
- **There is no output_padding setting.** In PyTorch it adds the missing row. It is absent here, so a kernel of 3 with stride 2 and padding 1 gives 2H − 1: 7 → 13, not 14. For an exact doubling, use 2/2/0 or 4/2/1.
- **The padding cannot cut everything away.** If (H − 1) · s − 2 · padding + k is not above zero, the build reports "The picture is too small for this layer", with a message such as "ConvTranspose2d “up”: padding 2 cuts more than the 1×1 picture grows to — nothing would be left" and the fix "Set padding to 0".
- **The checkerboard pattern.** If the kernel does not divide by the stride, the stamps overlap unevenly, and a grid may show through on the picture. With a kernel that is a multiple of the stride it happens less often. For no pattern at all, use "Upsample + Conv2d".
- **The kernel is square; the stride and the padding are the same for the height and the width.** There is no dilated kernel and no channel groups.
- **Every setting is a whole number:** channels, kernel and stride from 1, padding from 0.
- **Memory.** The output is larger than the input, and for every example of a batch the layer keeps C_out maps of H_out × W_out. A batch is the group of examples the network handles in one training step.
- **Training limit.** A network of more than 25 million parameters does not train on this server: you can build it and look at it.

## How it works

Say a feature map x of shape (C_in, H, W) comes in, and the layer has C_out output channels, a kernel k, a stride s and a padding p.

**Stamps.** Every input pixel (a, e) of every input channel c lays a stamp on the output: the filter W[c, o, ·, ·] multiplied by x[c, a, e], with its top-left corner at (a·s, e·s). The stamps of all pixels and all input channels add up, and the shift b[o] is added to every output channel o. Then p rows are cut off every border. In one formula:

> y[o, i, j] = b[o] + the sum of x[c, a, e] · W[c, o, i + p − a·s, j + p − e·s] over all c and all (a, e) for which both filter indices lie between 0 and k − 1.

**Output size:**

> H_out = (H − 1)·s − 2·p + k, W_out = (W − 1)·s − 2·p + k.

There is no rounding here: the formula always gives a whole number. For a 7×7 input:

| Kernel | Stride | Padding | Output |
|---|---|---|---|
| 2 | 2 | 0 | 14×14 |
| 4 | 2 | 1 | 14×14 |
| 3 | 2 | 1 | 13×13 |
| 3 | 2 | 0 | 15×15 |
| 3 | 1 | 1 | 7×7 |

It is the convolution's formula run backwards. A Conv2d with a kernel of 4, stride 2 and padding 1 turns 14×14 into 7×7, and a ConvTranspose2d with the same settings turns 7×7 into 14×14.

**Where the checkerboard pattern comes from.** Take a single row: the input 1, 1, 1, all filter weights equal to 1, stride 2. Every output cell gets as much as the number of stamps that landed on it:

| Kernel | Output |
|---|---|
| 2 | 1, 1, 1, 1, 1, 1 |
| 3 | 1, 1, 2, 1, 2, 1, 1 |
| 4 | 1, 1, 2, 2, 2, 2, 1, 1 |

The input is uniform, but with a kernel of 3 the output goes up and down every other cell. Along both axes at once, that makes a grid. The network can learn weights that cancel it, but it does not always manage. With kernels of 2 and 4, the inner cells get equally many stamps.

**Why "transposed".** A convolution can be written as multiplying the vector of all pixels by a large matrix. ConvTranspose2d multiplies by the same matrix, transposed. It is the same operation a Conv2d uses to pass the gradient back during training.

**Parameters.** Every pair of an input channel and an output channel has its own k×k filter, plus one shift per output channel:

> parameters = C_in · C_out · k² + C_out

The formula is the same as for Conv2d, but the weights are stored in a different order: (C_in, C_out, k, k) instead of (C_out, C_in, k, k). For 64 → 32 channels and a kernel of 4: 64 · 32 · 16 + 32 = 32,800.

**Starting values.** The editor builds the layer as PyTorch's `nn.ConvTranspose2d` and keeps its starting values. The weights and shifts are drawn at random, evenly, from −1/√n to 1/√n. Because of the storage order, PyTorch takes n = C_out · k² here, not C_in · k² as for Conv2d.

**What the editor does.**

- It takes the shape that arrives through the connection and checks that it is a three-axis picture. The number of input channels C_in is the first axis.
- It works out H_out and W_out with the formula above. If the output would be empty, it shows an error and a fix.
- It shows the output's shape and the number of parameters on the node and in the right panel.
- When exporting to PyTorch, the layer becomes the line `nn.ConvTranspose2d(C_in, C_out, kernel_size=k, stride=s, padding=p)`.

```python
import torch
import torch.nn as nn

up = nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1)
x = torch.randn(8, 64, 7, 7)                         # a batch of 8 maps of 64×7×7
print(up(x).shape)                                   # torch.Size([8, 32, 14, 14])
print(up.weight.shape)                               # torch.Size([64, 32, 4, 4]) — input channels first
print(sum(p.numel() for p in up.parameters()))       # 32800 = 64·32·16 + 32
```

## Examples

### Simple example: the smallest autoencoder {#example-simple}

The encoder is a single Conv2d with a kernel of 2 and stride 2. It squeezes every 2×2 square of the digit into 2 numbers, so the 784 pixels become 2 × 14 × 14 = 392 numbers. The decoder is a ConvTranspose2d with a kernel of 2 and stride 2: every pair of numbers unfolds back into a 2×2 square. The stamps sit side by side and do not overlap. A [Sigmoid](layer/Sigmoid) keeps the pixels between 0 and 1, and the [Output](layer/Output#any_shape) has "Any shape (a picture, a latent…)" turned on.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "enc", "type": "Conv2d", "params": {"out_channels": 2, "kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "dec", "type": "ConvTranspose2d", "params": {"out_channels": 1, "kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "sig", "type": "Sigmoid", "params": {}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["in", "enc"], ["enc", "act"], ["act", "dec"], ["dec", "sig"], ["sig", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 19, "out": [1, 28, 28], "shapes": {"enc": [2, 14, 14], "dec": [1, 28, 28]}}
}
```

It has just 19 parameters: 1 · 2 · 4 + 2 = 10 in the encoder and 2 · 1 · 4 + 1 = 9 in the decoder. The output has the input's shape, so the network learns to reconstruct the digit, and after training it shows the original digits next to the reconstructed ones. Give the encoder 1 output channel, which leaves 196 numbers in the middle instead of 392, and compare the reconstructions.

### Advanced example: an autoencoder decoder made of two ConvTranspose2d layers {#example-advanced}

This is the autoencoder from [the advanced example of Upsample](layer/Upsample#example-advanced), with a different decoder, like that of the "Digit VAE" sample. The encoder squeezes a digit into 16 numbers. A Linear unfolds them into 3,136, the connection folds those into 64 maps of 7×7, and two ConvTranspose2d layers with a kernel of 4, stride 2 and padding 1 grow them to 14×14 and 28×28.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "enc1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 4, "stride": 2, "padding": 1}},
    {"id": "er1", "type": "ReLU", "params": {}},
    {"id": "enc2", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 4, "stride": 2, "padding": 1}},
    {"id": "er2", "type": "ReLU", "params": {}},
    {"id": "code", "type": "Linear", "params": {"out_features": 16}},
    {"id": "expand", "type": "Linear", "params": {"out_features": 3136}},
    {"id": "xr", "type": "ReLU", "params": {}},
    {"id": "t1", "type": "ConvTranspose2d", "params": {"out_channels": 32, "kernel_size": 4, "stride": 2, "padding": 1}},
    {"id": "tr1", "type": "ReLU", "params": {}},
    {"id": "t2", "type": "ConvTranspose2d", "params": {"out_channels": 1, "kernel_size": 4, "stride": 2, "padding": 1}},
    {"id": "sig", "type": "Sigmoid", "params": {}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["in", "enc1"], ["enc1", "er1"], ["er1", "enc2"], ["enc2", "er2"], ["er2", "code"], ["code", "expand"], ["expand", "xr"], ["xr", "t1"], ["t1", "tr1"], ["tr1", "t2"], ["t2", "sig"], ["sig", "out"]],
  "edge_settings": [{"source": "xr", "target": "t1", "transform": "to_image", "params": {"channels": 64, "height": 7, "width": 7}}],
  "train": {"dataset": "mnist"},
  "expect": {"params": 170193, "out": [1, 28, 28], "shapes": {"enc2": [64, 7, 7], "code": [16], "t1": [32, 14, 14], "t2": [1, 28, 28]}}
}
```

It has 170,193 parameters: 64 · 32 · 16 + 32 = 32,800 in `t1` and 32 · 1 · 16 + 1 = 513 in `t2`. That is more than with the "Upsample + Conv2d" decoder (155,633 for the whole network), because the kernel here is 4×4, not 3×3. The encoder mirrors the decoder: Conv2d 4/2/1 shrinks 28 → 14 → 7, and ConvTranspose2d 4/2/1 brings 7 → 14 → 28 back. Give both `t1` and `t2` a kernel of 3 without changing the padding. The network builds, but the output becomes 1 × 25 × 25: a kernel of 3 with stride 2 and padding 1 gives 2H − 1. The editor then will not train this network to reconstruct 28×28 digits.
