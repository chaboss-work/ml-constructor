---
id: layer/Upsample
title: Upsample — making a feature map larger
summary: Makes every feature map a whole number of times larger, by copying pixels or smoothly blending neighbours; the layer has no weights. Decoders use it to grow a picture.
group: layer/conv
order: 40
keywords: upsampling, upscaling, interpolation, nearest, bilinear, decoder, autoencoder, U-Net, super-resolution, nn.Upsample
---

## What it is

Upsample makes a picture larger. A 7×7 feature map becomes 14×14 with a scale of 2, 21×21 with a scale of 3. The channels do not change: every map is enlarged on its own.

The layer takes the new pixels from the old ones in one of two ways. In **nearest** mode every pixel is simply copied into a 2×2 square, and the picture comes out blocky. In **bilinear** mode the new pixels are smoothly blended from the neighbouring old ones, and the picture comes out soft, with no steps.

The layer has no weights and nothing to learn. It invents no new detail; it only stretches what is there. That is why Upsample is almost always followed by a [Conv2d](layer/Conv2d), which learns to draw in the details on the enlarged map.

## Why you need it

- **Decoders.** An autoencoder first squeezes a picture into a few numbers, then unfolds it back. The decoder does the unfolding: "Upsample → Conv2d", several times over, until the picture has the size it needs.
- **U-Net and segmentation.** A network that colours every pixel by its class first shrinks the picture, then grows it back to the original size.
- **No checkerboard pattern.** The learned upsampling of [ConvTranspose2d](layer/ConvTranspose2d) sometimes leaves a grid of light and dark cells on the picture. "Upsample + Conv2d" never does: first every pixel is stretched the same way, then the convolution treats every pixel the same way.
- **This is how large models do it.** The [VAE decoder](layer/VAEDecoder) and the [U-Net](layer/UNet2D) of the constructor, like those of Stable Diffusion, grow a picture exactly so: they copy the pixels twice over (nearest) and apply a 3×3 convolution.
- **Super-resolution.** Stretch a small picture and teach the convolutions to give it back its sharpness.

When not to use it. If the enlarging should learn too and a checkerboard pattern does not scare you, use [ConvTranspose2d](layer/ConvTranspose2d): it does the enlarging and the convolution in one layer. To shrink a picture, there are [MaxPool2d](layer/MaxPool2d) and [AvgPool2d](layer/AvgPool2d).

## How to use it

1. Find **Upsample** in the palette on the left, in the "Convolution" family, or type its name into the search box.
2. Feed it a feature map (C, H, W). If a vector arrives through the connection, it has to be folded into a picture: "auto" does that by itself, but it is better to set the shape on the connection explicitly — see [the advanced example](layer/Upsample#example-advanced).
3. Choose the scale and the mode.
4. Put a Conv2d with a kernel of 3 and padding 1 after it: it keeps the size and learns to draw in the details.
5. Press **Build**: the node shows the shape (C, H·s, W·s) and 0 parameters.

### Scale (scale) {#scale}

How many times to enlarge the height and the width. 2 by default, at least 1.

- **2** is the usual choice: the picture is twice as large on every side and holds four times as many numbers. Decoders repeat "Upsample 2 + Conv2d" several times: 7 → 14 → 28.
- **Larger** stretches more in one go, but makes it harder for the convolution after it to draw in the details.
- **1** changes nothing.

The scale is a whole number, the same for the height and the width.

### Mode (mode) {#mode}

How to get the new pixels. nearest by default.

- **nearest** copies every pixel into an s×s square. Fast, and it blends nothing. This is how the VAE decoder and the U-Net enlarge.
- **bilinear** makes every new pixel the average of the four nearest old ones, weighted by distance. The picture comes out smooth.

The layer has no other modes (bicubic, for example).

## Limits

- **The input must be a picture (C, H, W).** An "auto" connection folds a vector into a picture by its own rule: 784 → 1×28×28, but 3,136 → 1×56×56, while you may need 64×7×7. So after a Linear it is better to set the shape on the connection by hand with the ["Fold into an image (C×H×W)"](edge/to_image) transform. The layer does not take a four-axis volume.
- **Only a whole scale, the same for the height and the width.** This layer cannot stretch 28×28 into 32×32.
- **Only two modes:** nearest and bilinear.
- **No weights.** On its own the layer draws in nothing, so without a convolution after it, it is of little use.
- **Memory grows s² times.** Every doubling means four times as many numbers per map, and all the following layers work on them. On large pictures this soon becomes heavy.
- **Training limit.** A network of more than 25 million parameters does not train on this server: you can build it and look at it.

## How it works

Say a feature map x of shape (C, H, W) comes in, with a scale s. The output is (C, H·s, W·s). The channels are handled one by one.

**nearest.** Every output pixel is taken from the nearest input pixel:

> y[c, i, j] = x[c, ⌊i / s⌋, ⌊j / s⌋], where ⌊ ⌋ rounds down.

**bilinear.** The centre of output pixel i is placed at the point (i + 0.5) / s − 0.5 of the input picture, and the value is blended from the two neighbouring rows, then likewise from the two neighbouring columns. The closer an input pixel, the larger its weight. At the borders the point does not leave the picture: the edge pixel is taken. This is how PyTorch's `nn.Upsample` works with `align_corners=False`. The constructor does not change this mode.

An example on a row of two numbers, 0 and 4, with a scale of 2:

| Mode | Result |
|---|---|
| nearest | 0, 0, 4, 4 |
| bilinear | 0, 1, 3, 4 |

**Parameters.** Zero.

**Training.** A gradient is a number that says how the loss changes if an input changes a tiny bit. On the backward pass every input pixel collects the gradients of all the output pixels it went into, with the same weights. With nearest that is the sum of the gradients of its s×s square.

**Why there is no checkerboard pattern.** A ConvTranspose2d whose kernel does not divide by its stride lays its contributions down unevenly: some output pixels get more of them, others fewer, and a grid shows through. Upsample stretches every pixel the same way, and the convolution after it also works the same way at every point.

**What the editor does.**

- It checks that a three-axis picture arrives and that the scale is a whole number of at least 1.
- The output shape is (C, H·s, W·s).
- When exporting to PyTorch, the layer becomes the line `nn.Upsample(scale_factor=s, mode=…)`, for example `nn.Upsample(scale_factor=2.0, mode='nearest')`.

```python
import torch
import torch.nn as nn

x = torch.tensor([[[[0., 4.], [8., 12.]]]])                # a 1×2×2 picture
print(nn.Upsample(scale_factor=2.0, mode="nearest")(x))
# [[0, 0, 4, 4], [0, 0, 4, 4], [8, 8, 12, 12], [8, 8, 12, 12]]
print(nn.Upsample(scale_factor=2.0, mode="bilinear")(x))
# [[0, 1, 3, 4], [2, 3, 5, 6], [6, 7, 9, 10], [8, 9, 11, 12]]
```

## Examples

### Simple example: giving a shrunken digit its sharpness back {#example-simple}

The network spoils a digit and repairs it itself. [AvgPool2d](layer/AvgPool2d) shrinks the 28×28 picture to 14×14, and the small details are lost. Upsample in bilinear mode stretches it back to 28×28, but the picture stays blurry. Two convolutions learn to make it sharp again. The [Output](layer/Output#any_shape) has "Any shape (a picture, a latent…)" turned on, and the output has the input's shape, so the network learns to reconstruct the original digit.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "down", "type": "AvgPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "up", "type": "Upsample", "params": {"scale": 2, "mode": "bilinear"}},
    {"id": "c1", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "r1", "type": "ReLU", "params": {}},
    {"id": "c2", "type": "Conv2d", "params": {"out_channels": 1, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["in", "down"], ["down", "up"], ["up", "c1"], ["c1", "r1"], ["r1", "c2"], ["c2", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 305, "out": [1, 28, 28], "shapes": {"down": [1, 14, 14], "up": [1, 28, 28], "c1": [16, 28, 28]}}
}
```

It has just 305 parameters: 160 in the first convolution and 145 in the second. Choose MNIST and press "Train". The network learns from the squared error between its output and the original digit, and after training it shows the original digits next to the reconstructed ones. Switch Upsample to nearest and train again: now the convolutions also have to smooth out the steps.

### Advanced example: an autoencoder's decoder {#example-advanced}

An autoencoder squeezes a digit into 16 numbers and unfolds it back. The encoder is two convolutions with stride 2, 28×28 → 14×14 → 7×7, and a Linear down to 16 numbers. The decoder goes the other way. A Linear unfolds the 16 numbers into 3,136, the connection folds them into 64 maps of 7×7, and two "Upsample → Conv2d" steps grow them to 14×14 and 28×28. A [Sigmoid](layer/Sigmoid) at the end keeps every pixel between 0 and 1.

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
    {"id": "up1", "type": "Upsample", "params": {"scale": 2, "mode": "nearest"}},
    {"id": "d1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "dr1", "type": "ReLU", "params": {}},
    {"id": "up2", "type": "Upsample", "params": {"scale": 2, "mode": "nearest"}},
    {"id": "d2", "type": "Conv2d", "params": {"out_channels": 1, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "sig", "type": "Sigmoid", "params": {}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["in", "enc1"], ["enc1", "er1"], ["er1", "enc2"], ["enc2", "er2"], ["er2", "code"], ["code", "expand"], ["expand", "xr"], ["xr", "up1"], ["up1", "d1"], ["d1", "dr1"], ["dr1", "up2"], ["up2", "d2"], ["d2", "sig"], ["sig", "out"]],
  "edge_settings": [{"source": "xr", "target": "up1", "transform": "to_image", "params": {"channels": 64, "height": 7, "width": 7}}],
  "train": {"dataset": "mnist"},
  "expect": {"params": 155633, "out": [1, 28, 28], "shapes": {"enc2": [64, 7, 7], "code": [16], "up1": [64, 14, 14], "d1": [32, 14, 14], "up2": [32, 28, 28], "d2": [1, 28, 28]}}
}
```

It has 155,633 parameters. The encoder holds 544 + 32,832 in its convolutions and 50,192 in `code`; the decoder holds 53,312 in `expand` and 18,464 + 289 in its convolutions. The connection `xr` → `up1` is set to the shape 64 × 7 × 7, the same as the encoder's maps after `enc2`. Without it, an "auto" connection would fold the 3,136 numbers into a single 56×56 map, and the network would build with a 1 × 224 × 224 output. The editor would then not train it to reconstruct digits: for that, the output must have the input's shape. The Sigmoid before the output switches training to cross-entropy, a loss that suits pixels between 0 and 1. The same autoencoder with a [ConvTranspose2d](layer/ConvTranspose2d#example-advanced) decoder has 170,193 parameters.
