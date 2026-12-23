---
id: layer/SiLU
title: SiLU (Swish) — x times its sigmoid
summary: Multiplies every number by its own sigmoid: positive numbers pass almost whole, small negative ones a little; the activation of diffusion models and LLMs.
group: layer/activation
order: 60
keywords: SiLU, Swish, sigmoid linear unit, x·sigmoid(x), activation function, SwiGLU, diffusion, EfficientNet, YOLO, Llama, nn.SiLU, функция активации
---

## What it is

SiLU (also called Swish) is an activation function: every number is multiplied by its own [sigmoid](layer/Sigmoid), that is, by a share from 0 to 1. A large positive number is multiplied by almost 1 and passes almost as it is; a large negative one is multiplied by almost 0 and becomes almost zero. Around zero the change is smooth, and small negative numbers get through a little: −1 gives about −0.27.

In shape SiLU is very close to [GELU](layer/GELU) and, like it, a smooth relative of [ReLU](layer/ReLU). The name stands for Sigmoid Linear Unit. SiLU has no weights and nothing to learn.

## Why you need it

- **Diffusion models.** In the residual blocks of Stable Diffusion's U-Net and VAE, every 3 × 3 convolution is preceded by a normalization (GroupNorm) and a SiLU. In the editor this scheme lives inside the [UNet2D](layer/UNet2D), [VAEEncoder](layer/VAEEncoder) and [VAEDecoder](layer/VAEDecoder) blocks. [TimestepEmbedding](layer/TimestepEmbedding) turns the noise step's number into sinusoidal features, and those into a vector through Linear, SiLU and Linear. [AdaLayerNorm](layer/AdaLayerNorm) and [DiTBlock](layer/DiTBlock) also pass the condition through a SiLU before computing a shift and a scale from it.
- **Language models with a gate.** In Llama, Qwen and DeepSeek the fully connected part is a SwiGLU: the SiLU of one projection is multiplied by another. This is the silu option of the [GatedMLP](layer/GatedMLP#activation) block, its default.
- **Convolutional networks.** In EfficientNet and YOLO a convolution and a batch normalization are followed by a SiLU.
- **Replacing ReLU in deep networks.** SiLU is smooth and passes the gradient for slightly negative inputs, so it is often tried instead of ReLU.

When to take something else:

- **in small MLPs and CNNs** [ReLU](layer/ReLU) is usually enough;
- **in transformers in the style of BERT, GPT and ViT** [GELU](layer/GELU) is more common, though the difference between them is usually small;
- **for an answer within a fixed range**, take [Sigmoid](layer/Sigmoid) or [Tanh](layer/Tanh).

## How to use it

1. Find **SiLU** in the palette on the left, in the "Activation" family, or type its name into the search box. A click puts the layer on the canvas.
2. Put it after a layer with weights or a normalization: a connection from a Linear, a Conv2d or a BatchNorm2d to SiLU, and from SiLU to the next layer.
3. Press **Build**: the output's shape is the input's, with 0 parameters.

SiLU has no settings. An "auto" connection into it changes nothing: the layer takes data of any shape (["auto"](edge/auto)).

### Your own version: "Create a layer from SiLU" {#from-this}

The **"Create a layer from SiLU"** button in the right panel opens the [formula editor](window/formula) with the formula `x * sigmoid(x)`. Turn it into `x * sigmoid(b * x)`, tick "Learned" for `b`, and you get Swish-β: the network finds the steepness itself. With b = 1 it is SiLU, with large b the function approaches ReLU, and with b = 1.702 it almost matches GELU. Exactly this formula is the default of the [Formula](layer/Formula) layer. The new layer can be kept among [My layers](window/my-layers) or put into the graph as a new Formula layer; the SiLU on the canvas stays as it was.

## Limits

- **Any input shape**: a vector, a sequence, a picture. The shape does not change.
- **No settings and no parameters**, so the layer does not count towards the server's training limit (25 million parameters).
- **Fixed steepness.** SiLU has no β setting. A learned steepness comes from a [Formula](layer/Formula) layer with its default formula.
- **The negative output is bounded.** SiLU's smallest value is about −0.278, at x ≈ −1.278. Further left the output comes back towards zero.
- **With strongly negative inputs a unit goes quiet.** At x = −5 the output is about −0.033 and the slope about −0.027; at x = −10 both are almost zero. A unit whose input is strongly negative on every example learns slowly, though it does not freeze completely the way it does with ReLU.
- **Do not put it right before the Output.** A classifier needs scores of any sign, and SiLU's output never goes below −0.278.

## How it works

> SiLU(x) = x · σ(x) = x / (1 + e^(−x)), where σ is the [sigmoid](layer/Sigmoid).

> The slope (derivative): SiLU′(x) = σ(x) · (1 + x · (1 − σ(x))).

Values: SiLU(1) ≈ 0.731, SiLU(−1) ≈ −0.269, SiLU(3) ≈ 2.858, SiLU(−3) ≈ −0.142. Slope: SiLU′(0) = 0.5, SiLU′(1) ≈ 0.928, SiLU′(−1) ≈ 0.072, SiLU′(3) ≈ 1.088, SiLU′(−3) ≈ −0.088. As with GELU, the slope is a little above 1 for large positive x and negative to the left of the minimum.

**Shapes.** The output has the input's shape: (F) → (F), (L, F) → (L, F), (C, H, W) → (C, H, W).

**Parameters.** None, and no starting values.

**Training.** On the backward pass the gradient from the next layer is multiplied by SiLU′(x). For a positive input it passes almost whole, near zero by half, and for a strongly negative one hardly at all.

**What the editor does.**

- When building, it passes on the shape that arrives through the connection; "auto" on the connection chooses "no transform".
- When exporting to PyTorch, the layer becomes the line `nn.SiLU()`.

```python
import torch
import torch.nn as nn

silu = nn.SiLU()
x = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0], requires_grad=True)
y = silu(x)
print(y)        # ≈ -0.142, -0.269, 0.0, 0.731, 2.858
y.sum().backward()
print(x.grad)   # ≈ -0.088, 0.072, 0.5, 0.928, 1.088
```

## Examples

### Simple example: MNIST digits with two layers {#example-simple}

A fully connected network for digits with two hidden layers: the connection from the Input to the Linear flattens the 28 × 28 picture into 784 numbers by itself, then a Linear of 256 units, a SiLU, a Linear of 64, a SiLU again and a Linear with 10 outputs.

```mlc-graph
{
  "nodes": [
    {"id": "img", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 256}},
    {"id": "act1", "type": "SiLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 64}},
    {"id": "act2", "type": "SiLU", "params": {}},
    {"id": "fc3", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["img", "fc1"], ["fc1", "act1"], ["act1", "fc2"], ["fc2", "act2"], ["act2", "fc3"], ["fc3", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 218058, "out": [10], "shapes": {"act1": [256], "act2": [64]}}
}
```

It has (784 · 256 + 256) + (256 · 64 + 64) + (64 · 10 + 10) = 200,960 + 16,448 + 650 = 218,058 parameters. Try replacing `act1` with a [Formula](layer/Formula) layer with its default formula — `x * sigmoid(b * x)` with a learned `b`. The network gets 1 more parameter: that is `b`, the steepness the network finds itself.

### Advanced example: a YOLO-style convolutional network for CIFAR-10 {#example-advanced}

In YOLO and EfficientNet the basic brick is a convolution, a batch normalization and a SiLU. Here three such bricks stand in a row. The second and third convolutions have a stride of 2: they halve the picture and double the number of channels, 32 × 32 → 16 × 16 → 8 × 8. Then [AdaptiveAvgPool2d](layer/AdaptiveAvgPool2d) averages every channel into one number, and a Linear gives 10 scores — one per CIFAR-10 class.

```mlc-graph
{
  "nodes": [
    {"id": "img", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "conv1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "padding": 1}},
    {"id": "bn1", "type": "BatchNorm2d", "params": {}},
    {"id": "act1", "type": "SiLU", "params": {}},
    {"id": "conv2", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 2, "padding": 1}},
    {"id": "bn2", "type": "BatchNorm2d", "params": {}},
    {"id": "act2", "type": "SiLU", "params": {}},
    {"id": "conv3", "type": "Conv2d", "params": {"out_channels": 128, "kernel_size": 3, "stride": 2, "padding": 1}},
    {"id": "bn3", "type": "BatchNorm2d", "params": {}},
    {"id": "act3", "type": "SiLU", "params": {}},
    {"id": "pool", "type": "AdaptiveAvgPool2d", "params": {"output_size": [1, 1]}},
    {"id": "head", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["img", "conv1"], ["conv1", "bn1"], ["bn1", "act1"], ["act1", "conv2"], ["conv2", "bn2"], ["bn2", "act2"], ["act2", "conv3"], ["conv3", "bn3"], ["bn3", "act3"], ["act3", "pool"], ["pool", "head"], ["head", "out"]],
  "train": {"dataset": "cifar10"},
  "expect": {"params": 94986, "out": [10], "shapes": {"act1": [32, 32, 32], "act2": [64, 16, 16], "act3": [128, 8, 8], "pool": [128, 1, 1]}}
}
```

It has 896 + 64 + 18,496 + 128 + 73,856 + 256 + 1,290 = 94,986 parameters: the convolutions, the normalizations and the head; none in the three SiLUs. SiLU comes after the normalization: BatchNorm2d gathers each channel's numbers around zero, and that is exactly where SiLU differs most from ReLU and lets a few negative values through. Try replacing all three SiLUs with ReLUs and compare the loss curves.
