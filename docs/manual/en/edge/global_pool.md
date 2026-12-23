---
id: edge/global_pool
title: Pool each channel to one value (global pooling)
summary: A connection transform that turns a C×H×W picture into a vector of C numbers: the mean or the maximum of each channel over the whole picture.
group: edge
order: 50
keywords: global pooling, global average pooling, GAP, avg, max, mean, maximum, channel, connection, AdaptiveAvgPool2d, глобальный пулинг
---

## What it is

"Pool each channel to one value" is a connection transform for pictures. The feature picture that convolutions give out is made of channels: each channel is an H×W map showing where its feature was found. The transform squeezes each such map into one number: its mean or its maximum.

A C×H×W picture becomes a vector of C numbers. As many channels as there were, so many numbers there are; the height and the width disappear. The transform has no weights.

This trick is called global pooling: "global" because the pooling window covers the whole picture at once. On the wire it is labelled `avg pool` or `max pool`.

## Why you need it

- **A light classifier head.** After the convolutions there are usually tens or hundreds of channels, and hundreds or thousands of points on each map. To [flatten into a vector](edge/flatten) is to hand all those numbers to the next [Linear](layer/Linear), which then gets very many weights. Global pooling leaves one number per channel, and the Linear's weight matrix gets H · W times smaller. Many well-known convolutional networks, ResNet among them, end like this.
- **Where a feature is does not matter.** The mean and the maximum do not depend on where on the map the numbers stand. A cat on the left and a cat on the right give similar results if their features are the same.
- **A convolutional network with no Linear.** If the last convolution gives one channel per class, global pooling yields the class scores right away (see the simple example).

When something else fits better: if it matters *where* in the picture a feature is (top or bottom, say), flatten the picture into a vector. To keep a small map, such as 2×2, put an [AdaptiveAvgPool2d](layer/AdaptiveAvgPool2d) layer with the [output size](layer/AdaptiveAvgPool2d#output_size) you need.

## How to use it

1. Click a wire that carries a C×H×W picture. The Connection panel opens on the right.
2. In the Transform field, choose "Pool each channel to one value". The entry is in the list only when a picture arrives along the connection.
3. Under the description two buttons appear, `avg` and `max`, and the Mode field. The buttons are a quick way to set the same mode.
4. The top of the panel shows, for example, `128×8×8` and `128`, and the wire gets the label `avg pool` or `max pool`.

### Mode (mode) {#mode}

What to keep of each channel. `avg` by default.

- **avg — the mean.** Adds up all the numbers of the map and divides by how many there are. It answers "how much of this feature is in the picture overall". This is the usual choice for classifier heads: with the mean every point of the map gets its share of the gradient, so every part of the picture learns.
- **max — the maximum.** Takes the largest number of the map. It answers "was the feature found anywhere at all". It suits small objects on a large background, where the mean would wash their signal out.

Tip: start with `avg`. If the important objects take up a small part of the picture, train the network again with `max` and compare the accuracy on [held-out data](train/validation).

## Limits

- **Pictures only.** The shape must have exactly three axes: channels × height × width. For a vector or a sequence the entry is not in the list. A sequence is brought down to a vector by another transform, ["Sequence → one vector"](edge/seq_pool).
- **Where a feature was is lost.** After global pooling the network does not know where in the picture anything was. If the task depends on it, global pooling gets in the way.
- **Only two modes.** The field offers only `avg` and `max`. If a project file holds some other value, the build stops: Problems shows "The connection's transform does not fit" and offers to set the connection back to Auto.
- **Auto hardly ever picks it.** For a picture, Auto tries global pooling last, after flattening and after reading the picture as a sequence. So if you want it, choose it yourself.
- **The online version.** On the site without a server the transform is checked and worked out in the browser just as on the server.

## How it works

Say a picture x of shape C×H×W arrives on the connection. For each channel c from 1 to C:

> avg: y_c = (x[c, 1, 1] + x[c, 1, 2] + … + x[c, H, W]) / (H · W)
>
> max: y_c = the largest of x[c, h, w] over all h and w

**Training.** The gradient tells how the loss depends on each number. With `avg` the gradient of y_c is shared equally among all H · W points of the channel. With `max` all of it goes to one point — the one that held the maximum; the other points get nothing on that step.

**What goes to the server.** In the graph's description the connection is written into the `edge_settings` list:

```json
{"source": "scores", "target": "out", "transform": "global_pool", "params": {"mode": "avg"}}
```

**Building and export.** Two PyTorch modules in a row are put on the connection: pooling to a 1×1 output, and flattening. In the exported file it looks like this:

```python
self.e0_scores__out = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())  # for max: nn.AdaptiveMaxPool2d(1)
```

`nn.AdaptiveAvgPool2d(1)` squeezes each map to 1×1, and `nn.Flatten()` drops the two axes of size 1. You could build the same from palette layers: [AdaptiveAvgPool2d](layer/AdaptiveAvgPool2d) with output size 1, then [Flatten](layer/Flatten). The connection just spares you two extra nodes.

## Examples

### Simple example: a convolutional network with no Linear {#example-simple}

Two convolutions find features in a digit. The last convolution, 1×1, turns 32 feature maps into 10 maps — one per digit. The connection `scores → out` averages each map, which gives 10 class scores. There is no Linear in the network at all.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "conv1", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 3, "padding": 1}},
    {"id": "act1", "type": "ReLU", "params": {}},
    {"id": "pool1", "type": "MaxPool2d", "params": {}},
    {"id": "conv2", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "padding": 1}},
    {"id": "act2", "type": "ReLU", "params": {}},
    {"id": "scores", "type": "Conv2d", "params": {"out_channels": 10, "kernel_size": 1}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv1"], ["conv1", "act1"], ["act1", "pool1"], ["pool1", "conv2"], ["conv2", "act2"], ["act2", "scores"], ["scores", "out"]],
  "edge_settings": [{"source": "scores", "target": "out", "transform": "global_pool", "params": {"mode": "avg"}}],
  "train": {"dataset": "mnist", "epochs": 3},
  "expect": {"params": 5130, "out": [10], "shapes": {"pool1": [16, 14, 14], "scores": [10, 14, 14]}}
}
```

A 10×14×14 picture arrives along the connection and a vector of 10 numbers leaves it. Parameters: 160 + 4,640 + 330 = 5,130.

Here you must choose the transform yourself. [Output](layer/Output) takes any vector, so Auto would take the simplest change and flatten all the maps into one long vector. The network would still build and even train, but it would give one number per point of every map instead of 10 scores.

### Advanced example: CIFAR-10 and the max mode {#example-advanced}

Three convolution blocks with [BatchNorm2d](layer/BatchNorm2d) turn a 3×32×32 colour picture into 128 feature maps of 8×8. The connection `r3 → drop` keeps the maximum of each map: a feature counts if it showed up strongly in at least one place.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "c1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "padding": 1}},
    {"id": "b1", "type": "BatchNorm2d", "params": {}},
    {"id": "r1", "type": "ReLU", "params": {}},
    {"id": "p1", "type": "MaxPool2d", "params": {}},
    {"id": "c2", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 3, "padding": 1}},
    {"id": "b2", "type": "BatchNorm2d", "params": {}},
    {"id": "r2", "type": "ReLU", "params": {}},
    {"id": "p2", "type": "MaxPool2d", "params": {}},
    {"id": "c3", "type": "Conv2d", "params": {"out_channels": 128, "kernel_size": 3, "padding": 1}},
    {"id": "b3", "type": "BatchNorm2d", "params": {}},
    {"id": "r3", "type": "ReLU", "params": {}},
    {"id": "drop", "type": "Dropout", "params": {"p": 0.3}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "c1"], ["c1", "b1"], ["b1", "r1"], ["r1", "p1"], ["p1", "c2"], ["c2", "b2"], ["b2", "r2"], ["r2", "p2"], ["p2", "c3"], ["c3", "b3"], ["b3", "r3"], ["r3", "drop"], ["drop", "fc"], ["fc", "out"]],
  "edge_settings": [{"source": "r3", "target": "drop", "transform": "global_pool", "params": {"mode": "max"}}],
  "train": {"dataset": "cifar10", "epochs": 5},
  "expect": {"params": 94986, "out": [10], "shapes": {"r3": [128, 8, 8], "drop": [128]}}
}
```

128×8×8 arrives along the connection, 128 numbers leave it. The network has 94,986 parameters: the convolutions 896 + 18,496 + 73,856, the normalizations 64 + 128 + 256, and the head `fc` 1,290 (128 · 10 + 10). Flattened, the head would get 128 · 8 · 8 inputs instead of 128, and its weight matrix would be 64 times bigger.

Whether `max` or `avg` is better is for the data to decide. Train the network, then press the `avg` button on the same connection, train again for as many epochs and compare the accuracy on [held-out data](train/validation).
