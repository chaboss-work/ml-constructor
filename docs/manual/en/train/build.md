---
id: train/build
title: The Build button
summary: Build walks the network from Input to Output and works out every layer's shape and number of parameters, without training and without even making the weights.
group: train
order: 20
keywords: build, сборка, собрать, parameters, параметры, shapes, формы, layers, слои, order, graph error, problems
---

## What it is

**Build** is the first of the run buttons in the top bar, left of Run once and Train. It builds the network from the graph on the canvas and walks it from [Input](layer/Input) to [Output](layer/Output). For every node it works out the shape of the data that comes out and how many parameters the node has.

A shape is the size of the data, such as `1×28×28` for an MNIST picture or `64` for a vector of 64 numbers. Shapes are explained in [Data shapes](start/shapes). Parameters are the numbers a network learns, its weights. Their count tells how big a model is.

Build trains nothing and runs nothing. It does not even make the weights: it only counts how many there would be.

## Why you need it

- **To know the network's size.** The total number of parameters appears in the Result. It tells whether the network fits the training limit of 25 million parameters.
- **To see the shapes.** Under every node on the canvas is the shape of its output. You see, for instance, that after [Flatten](layer/Flatten) an 8×13×13 picture has become a vector of 1,352 numbers.
- **To find a mistake.** If the graph does not build, the editor opens the [Problems](check/diagnosis) panel with an explanation and moves the canvas view to the node or connection where it went wrong.
- **To check before training.** A network that builds has no graph errors. Whether the data and the settings suit it is shown by the [live check](check/diagnosis), and whether it really runs by [Run once](train/run-once).

You rarely have to press Build. The editor does nearly the same by itself: 450 ms after every edit it checks the graph again and draws the shapes on the nodes. Build is for when you want the summary in the Result, or to deal with an error.

## How to use it

1. Put a graph together on the canvas.
2. Press **Build** on the right of the top bar.
3. Look at the **Result** section on the right and at the shapes under the nodes on the canvas.

The button is unavailable while the canvas is empty and while a build or a training run is going on.

### What the Result shows {#result}

- **Parameters**: how many learnable numbers the network has in all. This includes the weights of connections that learn, such as a [learnable projection](edge/project).
- **Layers**: how many nodes the graph has, Input and Output included.
- **The order**: the nodes joined by " → " in the order the network computes them: every node comes after all the nodes it takes data from.

On the canvas, under every node, is the shape of its output. The detailed view of the nodes also shows each node's number of parameters. The detailed and compact views are described in [View](canvas/view).

### When the network does not build {#errors}

Build stops at the first error. The editor opens the Problems panel and shows a card with the explanation and, where it can, a fix button. The usual errors:

| Message | What is wrong | What to do |
|---|---|---|
| "the graph has no Input node" | the data has nowhere to come in | add an Input |
| "the graph must end in one Output, but it has 2 ends" | one of the branches leads nowhere | lead every branch to a single Output |
| "fc (Linear) has no input" | no connection goes into the layer | connect it to the layer before |
| "fc (Linear) takes one input, but 2 are connected" | two branches go into an ordinary layer | join them in an [Add](layer/Add) or [Concat](layer/Concat) first |
| "the graph has a cycle" | the connections close into a loop | remove one connection of the loop |

## Limits

- **It works on the online site too.** There the network is built right in the browser, without a server.
- **It builds very big networks too.** Building makes no weights, so they need no memory. That is how you can look at the library's flagship networks at their real size. But only a network of up to 25 million parameters can be [trained](train/overview) or [run once](train/run-once) here.
- **It clears the last training's outcome.** After Build, the training outcome and the Save weights and Test buttons are gone from the Result. If you need the weights, save them first. The last six trained networks stay available in [Try the model](result/try).
- **The result lasts until the next edit.** Any change to the graph clears it, and the live check shows the shapes on the nodes again.
- **It checks only the network.** Build does not look at whether the chosen data suits the network, and does not look at the numbers in the weights. A mismatch with the data is shown by the live check; NaN and infinities in the output, by Run once.

## How it works

The editor sends the server the graph: the nodes with their settings and the connections with their transforms. The server takes four steps.

1. **It checks the graph.** Every node has its own name, every connection runs between nodes that exist, and the graph has no loops.
2. **It puts the nodes in order** so that each comes after its sources. That is the order line in the Result.
3. **It walks the nodes in that order.** For each connection it picks a transform: with "auto", one that makes the shape fit the next layer (more in [Connections](edge/connections)). Then it works out the node's output shape.
4. **It makes every PyTorch layer on the "empty" device** `meta`. Tensors there have shapes but no numbers, so no memory goes to the weights. A layer's parameter count is the sum of its tensors' sizes.

The server returns the total number of parameters, each node's input shape, output shape and parameter count, the connections' transforms and the order of the nodes. It also says which task training would solve and whether the network can be trained and run here. The live check gets the same facts after every edit. The editor uses them to switch Run once and Train on or off and to write their tooltips.

The parameters follow PyTorch's usual formulas:

- [Linear](layer/Linear) from n to m: n · m weights and m biases, n · m + m in all;
- [Conv2d](layer/Conv2d) from C₁ to C₂ channels with a k×k kernel: C₁ · C₂ · k · k + C₂;
- ReLU, MaxPool2d, Flatten and Output have no parameters.

```python
import torch
import torch.nn as nn

with torch.device("meta"):          # shapes, but no numbers
    fc = nn.Linear(784, 64)
print(sum(p.numel() for p in fc.parameters()))   # 50240 = 784·64 + 64
```

## Examples

### Simple example: the shapes and parameters of a small convolutional network {#example-simple}

A convolutional network for MNIST digits. Press Build and follow the shape from node to node.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "conv", "type": "Conv2d", "params": {"out_channels": 8, "kernel_size": 3}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "pool", "type": "MaxPool2d", "params": {"kernel_size": 2}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv"], ["conv", "act"], ["act", "pool"], ["pool", "flat"], ["flat", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "epochs": 3, "lr": 0.001, "batch_size": 64, "samples": 2000, "optimizer": "adam"},
  "expect": {"params": 13610, "out": [10], "shapes": {"conv": [8, 26, 26], "pool": [8, 13, 13], "flat": [1352]}}
}
```

What the nodes and the Result show:

- **conv:** `8×26×26`. A 3×3 kernel without padding trims a pixel off every side: 28 − 3 + 1 = 26. It has 1 · 8 · 3 · 3 + 8 = 80 parameters.
- **pool:** `8×13×13`. A 2×2 window with stride 2 halves each side.
- **flat:** `1352`, because 8 · 13 · 13 = 1,352.
- **fc:** `10`. It has 1,352 · 10 + 10 = 13,530 parameters.
- **Result:** "Parameters 13,610", "Layers 7", and the order "in → conv → act → pool → flat → fc → out".

Almost all of this network's weights are in the last layer. Put another Conv2d and MaxPool2d pair before the Flatten, and the vector gets shorter and the parameter count drops. Press Build again and compare.

### Advanced example: a learning connection counts too {#example-advanced}

A network with a skip connection: the first layer's output is added to the second's in an [Add](layer/Add) node. The branches differ in width, 64 and 32 numbers. They cannot be added as they are, so with "auto" the connection fc2 → add becomes a [learnable projection](edge/project) from 32 to 64 numbers by itself.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 64}},
    {"id": "a1", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 32}},
    {"id": "add", "type": "Add", "params": {}},
    {"id": "fc3", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "flat"], ["flat", "fc1"], ["fc1", "a1"], ["a1", "fc2"], ["a1", "add"], ["fc2", "add"], ["add", "fc3"], ["fc3", "out"]],
  "train": {"dataset": "mnist", "epochs": 3, "lr": 0.001, "batch_size": 64, "samples": 2000, "optimizer": "adam"},
  "expect": {"params": 55082, "out": [10], "shapes": {"fc1": [64], "fc2": [32], "add": [64]}}
}
```

Count the parameters node by node:

- **fc1:** 784 · 64 + 64 = 50,240;
- **fc2:** 64 · 32 + 32 = 2,080;
- **fc3:** 64 · 10 + 10 = 650.

The nodes hold 52,970 parameters in all, yet the Result shows "Parameters 55,082". The difference of 2,112 is the projection on the connection fc2 → add: 32 · 64 + 64 = 2,112 weights. It learns along with the network and counts in the total, but shows on no node. Hover over that connection: its tooltip shows the transform and the shapes [32] → [64].
