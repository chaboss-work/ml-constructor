---
id: layer/BatchNorm2d
title: BatchNorm2d — batch normalization of a picture's channels
summary: Brings every channel of a feature map to mean 0 and spread 1 over all the batch's pictures and all their pixels, then stretches and shifts it by learned numbers.
group: layer/norm
order: 20
keywords: batch normalization, BN, nn.BatchNorm2d, CNN, convolutional network, ResNet, channel, running mean
---

## What it is

BatchNorm2d works on feature maps (C, H, W): C channels, each an H×W picture. A channel is one "sheet" of numbers. A colour photo has three channels: red, green and blue. After a convolution there are as many channels as the convolution has filters, and each channel shows where in the picture its own pattern was found.

A network learns from packs of pictures called batches. For every channel the layer works out the mean and the spread over all the batch's pictures and all their pixels at once. It then brings the channel to mean 0 and spread 1, multiplies it by a learned scale and adds a learned shift. The shape stays the same.

## Why you need it

- **The classic speed-up of convolutional networks.** Conv2d → BatchNorm2d → ReLU appears in almost every CNN — for example in the CNN and ResNet architectures of the library. The numbers entering every convolution keep one scale, so you can use a larger [learning rate](train/lr), and training runs more smoothly.
- **Deep networks and residual blocks.** In a ResNet every convolution of a block is followed by a BatchNorm2d. Normalization helps the gradients — the corrections training sends backwards, from the output to the input — reach the first layers.
- **A little regularization.** The statistics depend on which pictures landed in the batch. This slight noise keeps the network from memorizing its training pictures.

When to take something else:

- a small batch (fewer than 16 pictures): large pictures, segmentation, diffusion U-Nets — [GroupNorm](layer/GroupNorm), which normalizes inside each picture;
- vectors and one-dimensional signals (C, L) — [BatchNorm1d](layer/BatchNorm1d);
- a transformer's tokens — [LayerNorm](layer/LayerNorm).

## How to use it

1. Find **BatchNorm2d** in the palette on the left, in the "Normalization" family, or type its name into the search box. A click puts the layer on the canvas.
2. Put it after a convolution and before the activation: [Conv2d](layer/Conv2d) → BatchNorm2d → [ReLU](layer/ReLU).
3. Press **Build**. The node shows the convolution's shape and the number of parameters: 2 per channel.

The layer has no settings. It takes the number of channels from the input's first axis. ε = 0.00001 and a momentum of 0.1 for the running averages, as PyTorch has them by default.

The convolution before BatchNorm2d has a bias of its own, one number per channel. It is wasted: the normalization subtracts the channel's mean, and the bias goes with it. Conv2d in the editor cannot switch it off, but the loss is small — one number per channel.

## Limits

- **The input is a picture (C, H, W).** If something else arrives, an "[auto](edge/auto)" connection [folds it into a picture](edge/to_image): a sequence (L, F) becomes a one-channel picture 1×L×F, a vector one of the pictures it fits. Normalizing one lone channel achieves almost nothing, so check the shape on the node. For vectors take [BatchNorm1d](layer/BatchNorm1d). If the connection is pinned to a transform with another shape, the build stops with the error "BatchNorm2d … reads a picture (C×H×W …), but receives …".
- **One example in a batch works, but badly.** A channel is averaged over all its H·W pixels, so even a single picture gives statistics and no error comes up (unless the picture is 1×1). But the statistics of one or two pictures are noisy, and when measured the layer relies on running averages gathered from such noisy batches.
- **Training and use behave differently.** In training the layer uses the current batch's statistics; when measured and in use, the running averages it has gathered. If new pictures differ noticeably from the training ones (another brightness, another source), the answers shift.
- **The server's limit.** The layer is small but counts towards the total: a network of more than 25 million parameters does not train on this server.

## How it works

Say a batch holds B pictures of shape (C, H, W). For every channel c the layer takes all its B · H · W numbers — from every picture and every place — and works out their mean and variance (the average squared distance from the mean):

> μ_c = (the sum of x[b, c, h, w] over all b, h, w) / (B · H · W)

> σ²_c = (the sum of (x[b, c, h, w] − μ_c)² over all b, h, w) / (B · H · W)

Then every number of the channel is normalized and goes through a learned scale γ_c and shift β_c:

> y[b, c, h, w] = γ_c · (x[b, c, h, w] − μ_c) / √(σ²_c + ε) + β_c,   where ε = 0.00001

**Why the pixels go together.** A convolution applies one and the same filter at every place of the picture, so a channel's numbers at different places are one and the same quantity. It is fair to average them together. That is why a channel has a single γ and a single β, not one per pixel.

**Parameters.** 2 · C: γ and β for every channel. After a convolution with 16 channels that is 32 parameters; with 256 channels, 512.

**Running averages.** The layer also keeps two vectors of C numbers — a running mean and a running variance — that the gradient does not touch. They start at 0 and 1. After every training batch:

> running = 0.9 · running + 0.1 · the batch's value

(for the variance PyTorch takes the unbiased estimate, dividing by B · H · W − 1). When measured and in use, the layer puts these values in place of μ and σ². They are saved with the weights, for example in [checkpoints](train/checkpoints).

**Starting values.** γ = 1, β = 0.

**Training.** The gradient flows through the batch's mean and variance; the optimizer changes γ and β like any other weights.

**Which mode when.** Training steps use the batch's statistics. The accuracy after the epochs, the final test, [Try it](result/try), [Inside the model](result/inside) and the [Run once](train/run-once) button work in evaluation mode, with the running averages. In an untrained network these are 0 and 1, so Run once barely changes the numbers at this layer.

**What the editor does.**

- When building, it checks that a picture of three axes arrives and takes the number of channels C.
- The output's shape is the input's shape; there are 2 · C parameters.
- When exporting to PyTorch, the layer becomes the line `nn.BatchNorm2d(C, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)`.

```python
import torch, torch.nn as nn

bn = nn.BatchNorm2d(16)
x = torch.randn(8, 16, 28, 28) * 3 + 1       # 8 pictures, 16 channels
y = bn(x)                                    # training mode
print(y.mean(dim=(0, 2, 3))[:3])             # about 0 in every channel
print(sum(p.numel() for p in bn.parameters()))   # 32 = 2 · 16
```

## Examples

### Simple example: a convolutional network for MNIST digits {#example-simple}

A Conv2d convolution looks for 16 patterns of 3×3 in the picture of a digit. BatchNorm2d normalizes each of the 16 channels over the batch and all the pixels, ReLU keeps only the positive responses, and MaxPool2d halves the picture. The "auto" connection flattens 16 × 14 × 14 = 3,136 numbers into a vector, and a Linear picks one of the 10 digits.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "conv", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "bn", "type": "BatchNorm2d", "params": {}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "pool", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv"], ["conv", "bn"], ["bn", "act"], ["act", "pool"], ["pool", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 31562, "out": [10], "shapes": {"bn": [16, 28, 28], "pool": [16, 14, 14]}}
}
```

It has 31,562 parameters, and only 32 of them belong to BatchNorm2d: a γ and a β for each of the 16 channels. The rest is the convolution (160) and the head (3,136 · 10 + 10 = 31,370). Train the network on MNIST, then switch the `bn` node off and train again with the same settings — compare the loss curves.

### Advanced example: a ResNet residual block {#example-advanced}

This is how a ResNet block is built. First the "stem": a convolution with 16 channels, a BatchNorm2d and a ReLU. Then the block: two 3×3 convolutions, each followed by a BatchNorm2d. [Add](layer/Add) adds the block's input to the result — this is the skip (residual) connection — and only after the sum comes a ReLU. At the end [AdaptiveAvgPool2d](layer/AdaptiveAvgPool2d) averages every channel down to one number, and a Linear picks the digit.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "stem", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "stem_bn", "type": "BatchNorm2d", "params": {}},
    {"id": "stem_act", "type": "ReLU", "params": {}},
    {"id": "conv1", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "bn1", "type": "BatchNorm2d", "params": {}},
    {"id": "act1", "type": "ReLU", "params": {}},
    {"id": "conv2", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "bn2", "type": "BatchNorm2d", "params": {}},
    {"id": "add", "type": "Add", "params": {}},
    {"id": "act2", "type": "ReLU", "params": {}},
    {"id": "gap", "type": "AdaptiveAvgPool2d", "params": {"output_size": [1, 1]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "stem"], ["stem", "stem_bn"], ["stem_bn", "stem_act"], ["stem_act", "conv1"], ["conv1", "bn1"], ["bn1", "act1"], ["act1", "conv2"], ["conv2", "bn2"], ["bn2", "add"], ["stem_act", "add"], ["add", "act2"], ["act2", "gap"], ["gap", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 5066, "out": [10], "shapes": {"bn2": [16, 28, 28], "add": [16, 28, 28], "gap": [16, 1, 1]}}
}
```

The network has three BatchNorm2d layers of 32 parameters each: 96 of its 5,066. The block's second normalization comes before the sum: the branch reaches Add already normalized, and the ReLU acts on the sum — as in the library's ResNet architecture. To make the network deeper, repeat the block: each new one adds 2 · (16 · 16 · 9 + 16) = 4,640 convolution parameters and 64 normalization parameters.
