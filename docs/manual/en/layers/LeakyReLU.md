---
id: layer/LeakyReLU
title: LeakyReLU — ReLU with a leak
summary: Like ReLU, but negative numbers are not zeroed: they are multiplied by a small slope (0.01 by default), so units do not "die".
group: layer/activation
order: 20
keywords: LeakyReLU, leaky ReLU, leak, negative slope, PReLU, dead ReLU, nn.LeakyReLU, GAN, discriminator
---

## What it is

LeakyReLU is an activation function: a layer that changes every number by one rule. A positive number passes as it is, and a negative one is multiplied by a small slope, 0.01 by default. 3 gives 3, −2 gives −0.02.

It is a [ReLU](layer/ReLU) with a "leak": ReLU turns every negative number into zero, while LeakyReLU lets negative numbers through, heavily weakened. That little is enough for a unit that receives only negative numbers to keep learning.

## Why you need it

- **Against "dead" units.** With ReLU, a unit whose input is negative on every example gives 0 and gets no gradient — no hint how to change its weights. It stops learning for good. With LeakyReLU the gradient passes through the negative part too, weakened as much as the numbers themselves.
- **GAN discriminators.** In the DCGAN discriminator the convolutions are followed by a LeakyReLU with a slope of 0.2: the gradient has to reach the very first layers.
- **Convolutional detectors.** YOLOv3, for example, puts a LeakyReLU with a slope of 0.1 after its convolutions.
- **A ReLU replacement to try.** If a network with ReLU trains badly and the [Inside the model](result/inside) window says a layer "gets no gradient at all", LeakyReLU is the first thing worth trying.

When to take something else:

- if ReLU already trains well, LeakyReLU usually changes little;
- transformers more often use [GELU](layer/GELU) and [SiLU](layer/SiLU): they also let a few negative numbers through, but smoothly;
- if you want the network to find the slope itself, make your own layer from LeakyReLU with a learned slope (see below).

## How to use it

1. Find **LeakyReLU** in the palette on the left, in the "Activation" family, or type its name into the search box. A click puts the layer on the canvas.
2. Put it after a layer with weights: draw a connection from a Linear or a Conv2d to LeakyReLU, and from it to the next layer.
3. Set "Negative slope" if 0.01 does not suit you.
4. Press **Build**. The output's shape is the input's, with 0 parameters.

An "auto" connection into LeakyReLU changes nothing: the layer takes data of any shape (["auto"](edge/auto)).

### Negative slope (negative_slope) {#negative_slope}

What the negative numbers are multiplied by. 0.01 by default; the catalogue's lower bound is 0.

- **0.01** is PyTorch's default: the negative part is almost ReLU's, but not quite zero.
- **0.1–0.2** is a noticeable leak: YOLOv3 uses 0.1 and GAN discriminators 0.2.
- **0** gives a plain [ReLU](layer/ReLU).
- **1** gives y = x: the layer changes nothing and stops being non-linear.

PyTorch accepts a slope above 1, but then the negative numbers are stretched more than the positive ones, which is almost never done. Change the value if units still go quiet with 0.01, or if you are rebuilding an architecture from a paper that uses another slope.

### Your own version: "Create a layer from LeakyReLU" {#from-this}

The **"Create a layer from LeakyReLU"** button in the right panel opens the [formula editor](window/formula) with the formula `max(x, a * x)`. The coefficient `a` takes this node's "Negative slope"; it is fixed, and its range is 0 to 1. Tick "Learned" for `a` and the slope becomes trainable: the network finds it itself, as in PReLU. The formula can be kept among [My layers](window/my-layers) or put into the graph as a new [Formula](layer/Formula) layer; the LeakyReLU on the canvas stays as it was.

## Limits

- **Any input shape**: a vector, a sequence, a picture. Every number is handled on its own, and the shape does not change.
- **One slope for the whole layer.** LeakyReLU has no slope per channel, and the network does not learn it. A learned slope comes from a layer of your own made from the formula (see above).
- **No parameters**, so the layer does not count towards the server's training limit (25 million parameters).
- **The formula `max(x, a * x)` matches LeakyReLU only for `a` from 0 to 1.** That is why the formula editor gives `a` this range. If the node's slope is above 1, the formula stops at 1.
- **The slope must be a number.** If the field holds something else, the build stops with "a setting is not valid".

## How it works

Let a be the "Negative slope".

> LeakyReLU(x) = x if x ≥ 0, and a · x if x < 0. The same in one line: max(0, x) + a · min(0, x).

> The slope (derivative): 1 for x > 0 and a for x < 0. At 0 PyTorch uses a.

**Range.** With a from 0 to 1 the output can be any number: positive numbers pass as they are, negative ones are squeezed 1/a times. With a = 0.01, an input of −100 gives −1.

**Shapes.** The output has the input's shape: (F) → (F), (L, F) → (L, F), (C, H, W) → (C, H, W).

**Parameters.** None. The slope is a fixed number, not a weight: training does not change it.

**Training.** On the backward pass the gradient from the next layer is multiplied by the function's slope. Where the input was positive, the whole gradient passes; where it was negative, it is multiplied by a. With a = 0.01 and an input of −3, say, the output is −0.03 and a hundredth of the gradient goes back. ReLU would let nothing through here. So a unit that happens to drift into the negative region can find its way out over time.

**What the editor does.**

- When building, it passes on the shape that arrives through the connection; "auto" on the connection chooses "no transform".
- It checks that the slope is a number.
- When exporting to PyTorch, the layer becomes the line `nn.LeakyReLU(negative_slope=…)` with your slope.

```python
import torch
import torch.nn as nn

leaky = nn.LeakyReLU(negative_slope=0.1)
x = torch.tensor([-2.0, 0.0, 3.0], requires_grad=True)
y = leaky(x)
print(y)            # tensor([-0.2000,  0.0000,  3.0000], grad_fn=...)
y.sum().backward()
print(x.grad)       # tensor([0.1000, 0.1000, 1.0000]) — the slope at 0 is a too
```

## Examples

### Simple example: rings with two layers {#example-simple}

The "Concentric shells" dataset: points on a plane lie on three circles, and the class is the circle's number. The network has three Linear layers with two LeakyReLUs between them, slope 0.1. Each hidden unit behaves normally on one side of its line and 10 times "quieter" on the other — but never silent. So even a unit whose line misses every point gets a gradient and can move to where it is useful.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [2]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 16}},
    {"id": "leaky1", "type": "LeakyReLU", "params": {"negative_slope": 0.1}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 16}},
    {"id": "leaky2", "type": "LeakyReLU", "params": {"negative_slope": 0.1}},
    {"id": "fc3", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "leaky1"], ["leaky1", "fc2"], ["fc2", "leaky2"], ["leaky2", "fc3"], ["fc3", "out"]],
  "train": {"dataset": "shells"},
  "expect": {"params": 371, "out": [3], "shapes": {"leaky1": [16], "leaky2": [16]}}
}
```

It has (2 · 16 + 16) + (16 · 16 + 16) + (16 · 3 + 3) = 48 + 272 + 51 = 371 parameters, none of them in the LeakyReLUs. Train it on "Concentric shells", then set both slopes to 0 — which makes them plain ReLUs — and compare the loss curves.

### Advanced example: a DCGAN-style discriminator {#example-advanced}

This is how the DCGAN discriminator is built — the network that, paired with a generator, learns to tell real pictures from fakes. Convolutions with a stride of 2 halve the picture instead of pooling; each is followed by a LeakyReLU with a slope of 0.2, and the second one by a [BatchNorm2d](layer/BatchNorm2d) first. In a real GAN the discriminator has one output: "real or fake". The editor has no GAN training, so here the same network learns to tell the 10 MNIST digits apart.

```mlc-graph
{
  "nodes": [
    {"id": "img", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "conv1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 4, "stride": 2, "padding": 1}},
    {"id": "leaky1", "type": "LeakyReLU", "params": {"negative_slope": 0.2}},
    {"id": "conv2", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 4, "stride": 2, "padding": 1}},
    {"id": "bn", "type": "BatchNorm2d", "params": {}},
    {"id": "leaky2", "type": "LeakyReLU", "params": {"negative_slope": 0.2}},
    {"id": "head", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["img", "conv1"], ["conv1", "leaky1"], ["leaky1", "conv2"], ["conv2", "bn"], ["bn", "leaky2"], ["leaky2", "head"], ["head", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 64874, "out": [10], "shapes": {"leaky1": [32, 14, 14], "leaky2": [64, 7, 7]}}
}
```

It has 544 + 32,832 + 128 + 31,370 = 64,874 parameters: two convolutions, a BatchNorm2d and a Linear. The 28 × 28 picture becomes a 32 × 14 × 14 map after the first convolution and 64 × 7 × 7 after the second, and the connection into the Linear flattens it into 3,136 numbers. In a GAN the slope of 0.2 matters because the generator learns only from the gradient that has travelled back through the whole discriminator, and ReLU would cut that gradient off at every negative response.
