---
id: layer/ReLU
title: ReLU — the rectifier
summary: Keeps positive numbers as they are and turns negative ones into zero; the simplest and the most common activation function.
group: layer/activation
order: 10
keywords: ReLU, rectifier, rectified linear unit, activation function, non-linearity, nn.ReLU, dead ReLU
---

## What it is

ReLU is an activation function: a layer that takes every number on its own and changes it by one rule. ReLU's rule is the simplest there is: a positive number passes as it is, a negative one becomes zero. 3 gives 3, −2 gives 0.

ReLU has no weights and nothing to learn. But without layers like it, a network of many [Linear](layer/Linear) layers works like a single Linear and can only draw straight borders between the classes. ReLU makes the network non-linear: out of many simple "bends" it builds curves as complex as it needs.

## Why you need it

- **Hidden layers of a fully connected network (MLP).** Two Linear layers almost always have an activation between them, and most often it is ReLU.
- **Convolutional networks.** After a convolution ([Conv2d](layer/Conv2d)), ReLU keeps only the places where a feature was found, that is, where the response is positive.
- **Deep networks.** On positive numbers ReLU's slope is 1. So the gradient — the hint telling each weight which way to move — does not fade as it travels back through dozens of layers. With [Sigmoid](layer/Sigmoid) and [Tanh](layer/Tanh) it fades at every layer.
- **Speed.** One comparison with zero per number is cheaper than any other activation.

When to take something else:

- transformers usually use ReLU's smooth relatives, [GELU](layer/GELU) or [SiLU](layer/SiLU);
- if many units have "died" (see Limits), take [LeakyReLU](layer/LeakyReLU);
- at the very end of a network ReLU is usually not wanted: class scores must be free to have any sign, and an answer from 0 to 1 comes from [Sigmoid](layer/Sigmoid).

## How to use it

1. Find **ReLU** in the palette on the left, in the "Activation" family, or type its name into the search box. A click puts the layer on the canvas; you can also drag it there.
2. Put it between two layers that have weights: draw a connection from the layer before it (a Linear or a Conv2d, say) to ReLU, and from ReLU to the next layer.
3. Press **Build**. The panel on the right shows the output's shape — the same as the input's — and the number of parameters: 0.

ReLU has no settings; the right panel says "This layer has no settings." An "auto" connection into ReLU changes nothing: ReLU takes data of any shape, so the connection passes it through as it is (["auto"](edge/auto)).

### Your own version: "Create a layer from ReLU" {#from-this}

With a ReLU selected, the right panel has a **"Create a layer from ReLU"** button. It opens the [formula editor](window/formula) with the formula `max(x, 0)`, which is how ReLU is written in math. You can change it, for instance into `max(x, a * x)` with a learned coefficient `a`, and see the plot of the function and its slope at once. The result can be kept among [My layers](window/my-layers) or put into the graph as a new [Formula](layer/Formula) layer. The ReLU on the canvas stays as it was.

## Limits

- **Any input shape.** A vector (F), a sequence (L, F), a picture (C, H, W): ReLU works on every number separately, and the shape does not change.
- **No settings and no parameters.** ReLU does not count towards the server's training limit (25 million parameters).
- **"Dead" units.** If a unit's input is negative on every example, ReLU always gives 0 and passes no gradient back. The weights leading into that unit stop changing, and it learns nothing any more. This happens most often when the [learning rate](train/lr) is too high. If after training the [Inside the model](result/inside) window warns that a layer "gets no gradient at all", try [LeakyReLU](layer/LeakyReLU), a lower learning rate or a normalization layer.
- **The output is never negative.** So ReLU does not go right before the Output of a network that predicts a number of either sign. Nor before a classifier's Output: the loss expects class scores of any sign, and ReLU cuts every negative score down to the same zero.
- **Two ReLUs in a row are the same as one.** After the first one every number is already non-negative, and the second changes nothing.

## How it works

> ReLU(x) = max(0, x): x if x > 0, and 0 if x ≤ 0.

The slope, or derivative, says how many times the output changes when the input changes a tiny bit:

> ReLU′(x) = 1 for x > 0 and 0 for x < 0. At 0 itself there is no derivative, and PyTorch uses 0 there.

**Shapes.** The output has the input's shape: (F) → (F), (L, F) → (L, F), (C, H, W) → (C, H, W). The batch axis — the several examples the network handles at once — is left alone as well.

**Parameters.** None, so there are no starting values either.

**Training.** On the backward pass the network works out how to correct every weight, and the gradient reaches ReLU from the next layer. ReLU multiplies it by its slope: where the input was positive, the gradient passes unchanged; where it was negative, it becomes zero. Two things follow:

- on the "live" paths the gradient does not shrink, however many ReLUs stand one after another, which is why deep networks with ReLU train well;
- a unit whose input is negative on every example gets no gradient at all, and "dies".

**Where the flexibility comes from.** A single unit `ReLU(w₁·x₁ + w₂·x₂ + b)` is a plane bent along a line: zero on one side of the line, a sloping plane on the other. The next Linear adds many such "bends" with weights of its own and gets a surface made of flat pieces. The more units, the closer this surface follows the curve it needs — such as the circles in the example below.

**What the editor does.**

- When building, it takes the shape that arrives through the connection and passes it on unchanged.
- "Auto" on the incoming connection chooses "no transform".
- When two Linear layers stand in a row, the editor [warns](check/diagnosis) that they act as one and offers the fix "Insert a ReLU between …" — the layer it inserts is a ReLU.
- When exporting to PyTorch, the layer becomes the line `nn.ReLU()`.

```python
import torch
import torch.nn as nn

relu = nn.ReLU()
x = torch.tensor([-2.0, -0.5, 0.0, 0.5, 3.0])
print(relu(x))   # tensor([0.0000, 0.0000, 0.0000, 0.5000, 3.0000])
```

## Examples

### Simple example: three rings {#example-simple}

The "Concentric shells" dataset: every point is two numbers, its coordinates on a plane. The points lie on circles of radius 1, 2 and 3, and a point's class is the number of its circle. No straight line separates one ring from another, so a single Linear cannot solve this. The network below is a Linear of 32 units, a ReLU and a Linear with 3 outputs, one per ring. Each of the 32 units after the ReLU is one "bend" of the plane, and the last Linear builds polygons around the centre out of them.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [2]}},
    {"id": "hidden", "type": "Linear", "params": {"out_features": 32}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "hidden"], ["hidden", "act"], ["act", "fc"], ["fc", "out"]],
  "train": {"dataset": "shells"},
  "expect": {"params": 195, "out": [3], "shapes": {"hidden": [32], "act": [32]}}
}
```

It has (2 · 32 + 32) + (32 · 3 + 3) = 96 + 99 = 195 parameters, and the ReLU itself has none. Open the example, choose the "Concentric shells" dataset and press "Train". Then delete `act` and connect the two Linear layers directly: the editor warns that two Linear layers in a row act as one, and the network can again draw only straight lines — it cannot separate the rings.

### Advanced example: a convolutional network for MNIST digits {#example-advanced}

A small convolutional network in the spirit of the classic LeNet. Two convolutions look for strokes and their combinations in the picture; each is followed by a ReLU, then a [MaxPool2d](layer/MaxPool2d) halves the map. At the end two Linear layers with a ReLU between them give 10 scores, one per digit. The connection from the second pooling to the Linear flattens the 32 × 7 × 7 map into a vector of 1,568 numbers by itself.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "conv1", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 3, "padding": 1}},
    {"id": "relu1", "type": "ReLU", "params": {}},
    {"id": "pool1", "type": "MaxPool2d", "params": {}},
    {"id": "conv2", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "padding": 1}},
    {"id": "relu2", "type": "ReLU", "params": {}},
    {"id": "pool2", "type": "MaxPool2d", "params": {}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 64}},
    {"id": "relu3", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv1"], ["conv1", "relu1"], ["relu1", "pool1"], ["pool1", "conv2"], ["conv2", "relu2"], ["relu2", "pool2"], ["pool2", "fc1"], ["fc1", "relu3"], ["relu3", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 105866, "out": [10], "shapes": {"relu1": [16, 28, 28], "pool1": [16, 14, 14], "relu2": [32, 14, 14], "pool2": [32, 7, 7], "fc1": [64]}}
}
```

It has 160 + 4,640 + 100,416 + 650 = 105,866 parameters: in the convolutions and the Linear layers, none in the three ReLUs. The example shows that ReLU works on data of any shape: `relu1` gets a 16 × 28 × 28 map, `relu3` a vector of 64 numbers. ReLU and MaxPool2d can swap places without changing the answer: the largest of the numbers after a ReLU is the ReLU of their largest. If after training the [Inside the model](result/inside) window shows that the first convolution's gradients have faded, replace its ReLU with a [LeakyReLU](layer/LeakyReLU) and compare.
