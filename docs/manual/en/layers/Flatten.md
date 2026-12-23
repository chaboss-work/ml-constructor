---
id: layer/Flatten
title: Flatten — lay everything out in one row
summary: Lays all of an example's numbers out in one row: a picture (C, H, W) becomes a vector of C · H · W numbers. No weights, and the numbers stay as they are.
group: layer/shape
order: 10
keywords: flatten, вытянуть, vector, reshape, nn.Flatten, CNN head, change shape
---

## What it is

Flatten takes an example of any shape and lays all of its numbers out in one long row — a vector. A picture of 1 channel and 28 × 28 pixels becomes a vector of 784 numbers. A convolutional feature map of 64 channels of 8 × 8 becomes a vector of 4,096 numbers.

Flatten neither changes nor reorders the numbers; it only changes the shape. It has no weights and nothing to learn.

## Why you need it

- **The head of a convolutional network.** Convolutions give a feature map (C, H, W), while the [Linear](layer/Linear) that picks the class expects a vector. Flatten sits between them.
- **An explicit step on the diagram.** An Auto connection in front of a Linear flattens the data anyway: it picks the ["Flatten to a vector"](edge/flatten) transform by itself. A Flatten node does the same thing, but the step is visible on the canvas and gets its own line in the exported code.
- **Inside a block.** In a block ([Repeat](layer/Repeat)) the layers are wired directly, with no Auto connections between them. If something other than a vector reaches a Linear inside a block, it needs a Flatten.
- **Classifying a whole sequence.** A vector of all the tokens in a row keeps both what is in the sequence and where.

When not to use it. If the vector after the convolutions comes out huge, reduce each channel to one number instead: with the ["Pool each channel to one value"](edge/global_pool) connection or an [AdaptiveAvgPool2d](layer/AdaptiveAvgPool2d) layer. For a sequence, ["Sequence → one vector"](edge/seq_pool) does the same. To change the shape without flattening, use the ["Reshape (same values)"](edge/reshape) connection; to fold a vector back into a picture, ["Fold into an image (C×H×W)"](edge/to_image).

## How to use it

1. Find **Flatten** in the palette on the left, under "Reshape", or type its name into the search box. A click puts it on the canvas.
2. Connect the last convolution or pooling layer to the Flatten, and the Flatten to a Linear.
3. The layer has no settings.
4. Press **Build**. The Flatten shows the vector's length: the product of all the numbers in the input's shape.

## Limits

- **It takes any shape.** A vector passes through unchanged.
- **The vector grows fast, and the next Linear with it.** A feature map of (64, 28, 28) is 50,176 numbers, and a Linear with 128 outputs after it gets 50,176 · 128 + 128 = 6,422,656 parameters. A network above 25 million parameters does not train here. Shrink the map before the Flatten with pooling ([MaxPool2d](layer/MaxPool2d)) or a convolution's stride.
- **Flattening forgets which points were neighbours.** A convolution looks at neighbouring points of a picture, but in a vector the points above and below are no longer next to each other. That is why convolutions go before the Flatten, not after it.
- **In a block, the editor points it out.** If a Linear inside a block receives something other than a vector, the build stops and the check offers "Insert a Flatten inside the block, before layer …".

## How it works

Say an example of shape (C, H, W) arrives. Flatten gives a vector of length C · H · W with the numbers in order: first all the rows of channel 0, then channel 1, and so on. Inside a channel the rows go from top to bottom, and each row from left to right:

> y[c · H · W + h · W + w] = x[c, h, w]

Any other shape follows the same rule: the last axis changes fastest. A sequence (L, D) becomes a vector of L · D numbers: first the D numbers of token 0, then those of token 1, and so on.

**Parameters.** None: 0.

**Training.** In the backward pass the gradient — how the loss depends on each number — goes back through the Flatten unchanged and is folded back into the input's shape.

**What the editor does.** It computes the vector's length as the product of all the numbers in the input's shape and shows it on the node. The connection into a Flatten transforms nothing, since the layer takes any shape. In the PyTorch export the layer becomes `nn.Flatten(start_dim=1, end_dim=-1)`: every axis is flattened except the batch axis, number 0.

```python
import torch, torch.nn as nn

x = torch.arange(12).reshape(1, 3, 2, 2)   # a batch of 1 picture: 3 channels of 2×2
print(nn.Flatten()(x))                      # tensor([[0, 1, 2, ..., 11]])
print(x[0, 1, 1, 0], nn.Flatten()(x)[0, 1*4 + 1*2 + 0])   # the same number: 6
```

## Examples

### Simple example: a digit in one row {#example-simple}

An MNIST digit goes through a Flatten and becomes 784 numbers, and a Linear picks one of the 10 digits.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "flat"], ["flat", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 7850, "out": [10], "shapes": {"flat": [784]}}
}
```

The Flatten's output shape is 1 · 28 · 28 = 784, with 0 parameters. All 7,850 parameters of the network belong to the Linear: 784 · 10 + 10. It is the same network as the simple example of [Linear](layer/Linear), only with the flattening as a node of its own. Both train the same way, because an Auto connection in front of a Linear flattens the picture in exactly this order. The pixel in row h and column w lands at position h · 28 + w.

### Advanced example: the head of a convolutional network for CIFAR-10 {#example-advanced}

A colour picture of 32 × 32 goes through two convolutional blocks: the convolution finds patterns, [ReLU](layer/ReLU) drops the negative values, and [MaxPool2d](layer/MaxPool2d) halves the map along each side. The Flatten lays the feature map (64, 8, 8) out as a vector, and two Linear layers pick one of the 10 classes: airplane, automobile, bird and so on.

```mlc-graph
{
  "nodes": [
    {"id": "img", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "conv1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "act1", "type": "ReLU", "params": {}},
    {"id": "pool1", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2}},
    {"id": "conv2", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "act2", "type": "ReLU", "params": {}},
    {"id": "pool2", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 128}},
    {"id": "act3", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["img", "conv1"], ["conv1", "act1"], ["act1", "pool1"], ["pool1", "conv2"], ["conv2", "act2"], ["act2", "pool2"], ["pool2", "flat"], ["flat", "fc1"], ["fc1", "act3"], ["act3", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "cifar10"},
  "expect": {"params": 545098, "out": [10], "shapes": {"pool2": [64, 8, 8], "flat": [4096], "fc1": [128]}}
}
```

The Flatten hands the first Linear 64 · 8 · 8 = 4,096 numbers, so `fc1` has 4,096 · 128 + 128 = 524,416 parameters — almost the whole network, which has 545,098 in total. In return, the vector remembers where in the picture each feature was found: the number at position c · 64 + h · 8 + w belongs to channel c and cell (h, w) of the 8 × 8 map.

If you reduce each channel to one number instead of flattening (the "Pool each channel to one value" connection), `fc1` receives 64 numbers and takes only 64 · 128 + 128 = 8,320 parameters. But then the network knows only which features were found, not where. Try both and compare the accuracy on new data.
