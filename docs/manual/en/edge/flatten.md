---
id: edge/flatten
title: Flatten to a vector
summary: A connection transform that lays every number of a picture or a sequence out in one long row — the vector that Linear and Output need.
group: edge
order: 40
keywords: flatten, vector, nn.Flatten, connection, transform, развернуть, вектор
---

## What it is

"Flatten to a vector" is one of the transforms a connection between two layers can perform. It takes everything the previous layer gave out — a C×H×W picture, an L×F sequence, any shape with two or more axes — and lays those numbers out in one long row. Such a row is called a vector.

No number is changed, lost or added: only their arrangement changes. A 16×6×6 picture becomes a vector of 16 · 6 · 6 = 576 numbers. The transform has no weights, so there is nothing in it to learn.

It is a setting of the connection, not a separate layer on the canvas. On the wire it shows as the label `flatten`, next to the shape that reaches the next layer.

## Why you need it

- **A head after convolutions.** [Conv2d](layer/Conv2d) and the pooling layers give out a picture of features, while [Linear](layer/Linear) only reads a vector. The connection between them flattens the picture.
- **A classifier's answer.** By default [Output](layer/Output) expects a vector: one number per class. If the layer before it gives out something with more axes, that output has to be flattened.
- **Joining branches of different shapes.** [Concat](layer/Concat) only puts side by side data with the same number of axes. To join a picture and a vector, flatten the picture.

Most of the time you do not have to pick "Flatten to a vector" yourself: [Auto](edge/auto) puts it in front of Linear and Output on its own. Pick it by hand when the connection must flatten whatever comes after it. For example, if you switch on Linear's ["Every position"](layer/Linear#per_token), Auto stops flattening, because such a Linear takes data of any shape.

When something else fits better:

- **A big picture.** The vector gets long, and the next Linear huge: its weights number the vector's length times its outputs. Take ["Pool each channel to one value"](edge/global_pool) instead: one number per channel is left of the picture.
- **A sequence whose summary you need.** Take ["Sequence → one vector"](edge/seq_pool): the last step, the mean or the maximum. Or switch on Linear's "Every position" to process every step on its own.
- **You want a node you can see.** The [Flatten](layer/Flatten) layer from the palette does the same, as a node on the canvas.

## How to use it

1. Click a wire between two layers. The Connection panel opens on the right.
2. In the Transform field, choose "Flatten to a vector". If the entry is greyed out and marked "— does not fit here", hover over it: the tooltip tells why. If the entry is missing altogether, a vector already arrives along this connection.
3. A description of the transform appears under the field. It has no other settings.
4. At the top of the panel two shape badges show what arrives along the connection and what goes on, for example `8×14×14` and `1568`. The wire gets the label `flatten`.

To let the editor choose again, pick "Auto (recommended)" in the same field. Ctrl+Z undoes any change.

## Limits

- **It needs at least two axes.** A vector cannot be flattened, so when a vector already arrives, the entry is not in the list. If a connection was set to "Flatten to a vector" and the layers before it later start giving a vector, the Problems panel shows "The connection's transform does not fit", with the reason "it is already a flat vector" and a button that sets the connection back to Auto.
- **The next layer must take a vector.** A vector is no good for [Conv2d](layer/Conv2d), [LSTM](layer/LSTM) or attention. In the list such an entry is marked "— does not fit here" and cannot be chosen. If the mismatch appears later, after you edit the layers, Problems offers to set the connection back to Auto or to pick a transform that fits.
- **The order of the numbers is fixed.** First comes the picture's first channel, row by row, then the second channel, and so on. For a sequence, first all the features of step one, then of step two. The transform cannot change this order.
- **A long vector means many weights.** A Linear after the flattening gets as many weights as the vector has numbers, times its outputs. A network of more than 25 million parameters does not train on the server: you can only build it and look at it.
- **The online version.** On the site without a server the connection and its checks work the same way: the shapes and hints are worked out right in the browser.

## How it works

Say a picture of shape C×H×W arrives. The transform turns it into a vector of length C · H · W. The number in channel c, row h and column w goes to place

> k = c · H · W + h · W + w (counting from zero).

For example, in an 8×14×14 picture, the number in channel 2, row 3, column 5 lands at place 2 · 196 + 3 · 14 + 5 = 439.

**What goes to the server.** A connection with a chosen transform is written into the graph's description apart from the layers, in the `edge_settings` list:

```json
{"source": "pool", "target": "drop", "transform": "flatten", "params": {}}
```

Connections on Auto are left out of that list: their transform is worked out afresh every time. A project file keeps the connection's setting the same way.

**Building.** The server — or, in the online version, the browser itself — checks that the data arriving has at least two axes, works out the output shape and asks the next layer whether it takes such a vector. Then the PyTorch module `nn.Flatten()` is put on the connection. It flattens every axis but the batch axis — the pack of examples the network processes in one training step. That is why the editor writes shapes without the batch: 8×14×14 is the shape of one example.

**PyTorch export.** The connection's module gets a name of its own in the model class: the letter `e`, its number among the connections that have a module, and the two nodes' names. In `forward` it is applied to the first node's output before the second node gets it:

```python
self.e0_pool__drop = nn.Flatten()
# ...
h['drop'] = self.n_drop(self.e0_pool__drop(h['pool']))
```

**Training.** The gradient — how much the loss depends on each number — passes through the flattening unchanged: each number of the vector is one number of the picture, so its gradient simply goes back to its place.

## Examples

### Simple example: a convolutional network for MNIST digits {#example-simple}

The convolution finds eight kinds of strokes in the 1×28×28 picture, and [MaxPool2d](layer/MaxPool2d) halves the feature maps to 8×14×14. The connection `pool → drop` flattens them into a vector of 1,568 numbers. During training [Dropout](layer/Dropout) switches off a random quarter of those numbers and keeps the shape, so it shows what came along the connection. Linear turns the vector into 10 scores, one per digit.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "conv", "type": "Conv2d", "params": {"out_channels": 8, "kernel_size": 3, "padding": 1}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "pool", "type": "MaxPool2d", "params": {}},
    {"id": "drop", "type": "Dropout", "params": {"p": 0.25}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv"], ["conv", "act"], ["act", "pool"], ["pool", "drop"], ["drop", "fc"], ["fc", "out"]],
  "edge_settings": [{"source": "pool", "target": "drop", "transform": "flatten", "params": {}}],
  "train": {"dataset": "mnist", "epochs": 3},
  "expect": {"params": 15770, "out": [10], "shapes": {"pool": [8, 14, 14], "drop": [1568]}}
}
```

The convolution has 80 parameters (8 filters of 3 · 3 = 9 weights, plus 8 shifts) and Linear has 15,690 (1,568 · 10 + 10): 15,770 in all. Open the example and click the wire `pool → drop`: the Transform field says "Flatten to a vector". Set it back to Auto and the flattening moves to the connection `drop → fc`. Dropout takes data of any shape, so Auto changes nothing until the data reaches Linear.

### Advanced example: CIFAR-10 — flatten, or pool the channels {#example-advanced}

Colour pictures of 3×32×32 go through two convolution blocks, which leave 64 channels of 8×8. The connection `p2 → drop` flattens them into 4,096 numbers. The first Linear looks at each number on its own, so it knows not only which feature was found but also where in the picture.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "c1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "padding": 1}},
    {"id": "r1", "type": "ReLU", "params": {}},
    {"id": "p1", "type": "MaxPool2d", "params": {}},
    {"id": "c2", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 3, "padding": 1}},
    {"id": "r2", "type": "ReLU", "params": {}},
    {"id": "p2", "type": "MaxPool2d", "params": {}},
    {"id": "drop", "type": "Dropout", "params": {"p": 0.5}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 128}},
    {"id": "r3", "type": "ReLU", "params": {}},
    {"id": "head", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "c1"], ["c1", "r1"], ["r1", "p1"], ["p1", "c2"], ["c2", "r2"], ["r2", "p2"], ["p2", "drop"], ["drop", "fc"], ["fc", "r3"], ["r3", "head"], ["head", "out"]],
  "edge_settings": [{"source": "p2", "target": "drop", "transform": "flatten", "params": {}}],
  "train": {"dataset": "cifar10", "epochs": 5},
  "expect": {"params": 545098, "out": [10], "shapes": {"p2": [64, 8, 8], "drop": [4096], "fc": [128]}}
}
```

The convolutions have 896 and 18,496 parameters, `fc` has 524,416 (4,096 · 128 + 128) and `head` 1,290: 545,098 in all. Nearly all of the network's weights went to one layer. That is the usual price of flattening: a Linear's weights grow with the length of the vector.

Try "Pool each channel to one value" on the connection `p2 → drop`. Then 64 numbers reach `fc` instead of 4,096, and its weight matrix gets 64 times smaller — but the network no longer knows where in the picture a feature was. Which choice is more accurate on your data, training will tell: train both for the same number of epochs and compare the accuracy on [held-out data](train/validation).
