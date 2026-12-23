---
id: layer/Repeat
title: Block (Repeat) — a chain of layers repeated N times
summary: One node with a chain of layers inside; the chain runs N times in a row, every repeat with weights of its own — a deep network without copying layers by hand.
group: layer/block
order: 10
keywords: repeat, block, stack, chain of layers, depth, wrap in a block, Ctrl+G, my layers, inner layers, блок, повтор
---

## What it is

The Repeat block is one node with a chain of layers inside it, such as "Linear → ReLU" or "Attention block → MLP block". The block runs the chain N times in a row: the output of the first pass goes into the second, and so on.

Every repeat has weights of its own. The block works as if the chain had been copied N times and the copies wired one after another, only on the canvas it is a single node. Inside the block the layers are connected directly, in the order of the list, and the block itself connects to the network like any other layer.

## Why you need it

- **Deep networks without copying.** Twelve transformer layers, each made of an attention block and an MLP block, are one node with "Repeat ×N" = 12 instead of 24 nodes on the canvas.
- **Depth in one number.** To make the network deeper or shallower, change N.
- **A tidy canvas.** A big network reads as a few large nodes, and each of them can have a name.
- **Your chain as your own layer.** A chosen chain can be kept among [My layers](window/my-layers) with "Save as a layer…" and placed later with one click: it lands on the canvas as one block.

When not to use it:

- You need branches or residual connections inside. A block holds only a straight chain, with no [Add](layer/Add), Concat or other merges. Build such places as separate nodes on the canvas. Ready blocks with a residual inside — the [Attention block](layer/AttentionBlock) and the [MLP block](layer/MLPBlock) — can go into a Repeat.
- You want the repeats to share the same weights. The block cannot do that: every repeat has weights of its own.

## How to use it

You can build a block from scratch or wrap a ready chain.

**From scratch.**

1. Find **Block (repeat)** in the palette, in the "Block" family. A new block is empty.
2. Select it. The right panel shows the "Inner layers · stamped ×N" section.
3. Pick a layer in the "+ Add inner layer…" drop-down. It goes to the end of the chain. The list holds every layer except Input, Output, the merges and the Repeat block itself.
4. Click a layer in the list, and its fields appear below: "{type} · settings", "{type} · options" and "Advanced". The cross next to a layer ("Remove this inner layer") deletes it.
5. Connect the block to its neighbours, set "Repeat ×N" and press **Build**.

**From a ready chain.** Select several layers that follow one another on the canvas and choose "Wrap in a Repeat block" in the context menu (Ctrl+G), or press "Wrap in a block" in the right panel. The layers with their settings move into a new block with "Repeat ×N" = 1, and the network's structure stays the same. More about working with blocks is in [Blocks](canvas/block).

### Repeat ×N (repeat) {#repeat}

How many times to run the chain. 2 by default, at least 1.

Every repeat gets layers of its own with weights of their own, and the parameters of all the repeats add up. If the chain changes the shape, the first repeat may weigh differently from the rest. For example, the chain "Linear of 64 → ReLU" on a vector of 784 numbers weighs 784 · 64 + 64 = 50,240 in the first repeat and 64 · 64 + 64 = 4,160 in each of the next (see the simple example).

With N = 1 the block just gathers the chain into one node: that is what "Wrap in a block" makes.

### Name (name) {#name}

What you call this block. Empty by default.

The name shows on the node: "name ×N", or just "name" when N = 1. Without a name the node says "Block ×N". The name does not change the computation. The "Defaults" button clears it along with the other settings and sets the number of repeats back to 2, while the chain of layers inside the block stays.

## Limits

- **Only a straight chain inside.** Input, Output and merges (Add, Concat…) cannot go in: otherwise there is an error like "Block 'rep': inner layer 'Add' is not allowed inside a block (a block is a linear chain — no Input/Output/merge)", and the editor offers to remove that layer from the block. The editor does not add another Repeat block inside, nor wrap one into a block. Every layer inside gets the output of the one before.
- **No transforms on connections inside.** The layers inside are connected directly, and "auto" does not work between them. "Auto" exists only on the connection into the block: it picks a transform for the whole block. If a picture goes into a [Linear](layer/Linear) inside, put a [Flatten](layer/Flatten) before it. On such an error the editor itself offers to "insert a Flatten inside the block, before layer N".
- **The chain's output has to fit its own start.** The second repeat gets what the first one gave. For example, a block with a [Patch embedding](layer/PatchEmbed) and "Repeat ×N" = 2 does not build: after the first repeat a sequence arrives, while the Patch embedding expects a picture.
- **An empty block does not build.** The error is "Block 'rep' is empty — add at least one inner layer". The editor offers to put layers inside that suit what arrives: Conv2d + ReLU for a picture (as many channels, kernel 3, padding 1), LayerNorm + GELU for a sequence, Linear + ReLU for a vector. If the block has one incoming connection, it also offers to delete the block and wire its neighbours straight through.
- **An inner layer's error shows on the block.** The error text holds the layer's number, for example "Linear (layer 2 inside the block “rep”) reads a vector…". Settings fixes then change that very inner layer ([problems and fixes](check/diagnosis)).
- **No shared weights.** The repeats always learn separately.
- **Layers with a second input.** If a layer inside needs one more input, such as "context" of the [Cross-attention block](layer/CrossAttentionBlock), the block gets one more input. The first connection into the block goes to the start of the chain, the next ones to the extra inputs, in order. The block takes each extra input once and hands it to every layer that needs it, in every repeat. If a connection is missing, the error is "rep (Repeat) takes 2 inputs — “tokens”, “context” — but 1 is connected".
- **Size.** The parameters of all the repeats add up. A network of more than 25 million parameters does not train on this server: you can only build it and look at it.

## How it works

Say the block holds a chain of layers f, and "Repeat ×N" = N.

1. When building, the block takes the shape that arrives through the connection and builds the chain for it: every layer gets the output shape of the one before.
2. Then it builds the chain once more, with new layers and new weights, for the output shape of the first repeat. And so on, N times.
3. The layers of all the repeats are lined up in one list. On a pass the data goes through it from start to end.

> y = f_N(… f_2(f_1(x))), where f_k is the same chain of layers with weights θ_k of its own. Parameters: the sum over k from 1 to N of the parameters of f_k.

**Shapes.** The block's output shape is the shape after the last repeat. For example, a chain of one Conv2d convolution of 32 channels with kernel 3 and no padding, on a 3×32×32 picture, gives 32×30×30 after the first repeat and 32×28×28 after the second. That is 896 + 9,248 = 10,144 parameters: the first convolution reads 3 channels, the second 32.

**Starting values.** Every layer of every repeat gets its starting weights by its own rule, independently of the other repeats. So the repeats differ from the very start rather than being copies of each other.

**Training.** The gradient tells how the error changes if each weight moves a little. It flows back through all the repeats, from the last to the first, and every repeat gets corrections of its own.

**What the editor does.**

- It shows on the node the shape after all the repeats and the total parameter count, and in the detailed view the chain of layer types joined by "→".
- It checks the chain on every repeat and shows an inner layer's error on the block, with the layer's number.
- With an "auto" connection into the block it picks a transform so that the whole chain builds ([how "auto" works](edge/auto)).
- When exporting, it writes all the layers of all the repeats in a row inside `nn.Sequential(...)`. If the layers inside need extra inputs, `Chain([...], ...)` stands there instead: it records which inputs every layer gets ([export](train/export)).

```python
import torch.nn as nn

# The block [Linear of 64 → ReLU] ×3 on a vector of 784 numbers, as export writes it
block = nn.Sequential(
    nn.Linear(in_features=784, out_features=64, bias=True), nn.ReLU(),
    nn.Linear(in_features=64, out_features=64, bias=True), nn.ReLU(),
    nn.Linear(in_features=64, out_features=64, bias=True), nn.ReLU(),
)
print(sum(p.numel() for p in block.parameters()))   # 58560
```

## Examples

### Simple example: three dense layers in one node {#example-simple}

The block holds the chain "[Linear](layer/Linear) of 64 → [ReLU](layer/ReLU)", "Repeat ×N" = 3. The connection from Input flattens the MNIST picture into a vector of 784 numbers by itself: the first layer inside is a Linear, and it expects a vector. The last Linear gives 10 scores.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "mlp", "type": "Repeat", "params": {"repeat": 3, "layers": [
      {"type": "Linear", "params": {"out_features": 64}},
      {"type": "ReLU", "params": {}}
    ]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "mlp"], ["mlp", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 59210, "out": [10], "shapes": {"mlp": [64], "fc": [10]}}
}
```

The block's parameters: the first repeat 784 · 64 + 64 = 50,240, the second and third 64 · 64 + 64 = 4,160 each, 58,560 in all. With the last Linear, 64 · 10 + 10 = 650, that makes 59,210. Set "Repeat ×N" = 5: two more repeats of 4,160 parameters are added, and nothing changes on the canvas.

### Advanced example: a convolutional network of two stages {#example-advanced}

The classic layout of a convolutional network for [CIFAR-10](data/cifar10): several 3×3 convolutions in a row, then the picture shrinks, and again. Every stage is a named Repeat block.

1. The `conv32` block: the chain "[Conv2d](layer/Conv2d) of 32 channels, kernel 3, padding 1 → ReLU", two repeats. Padding 1 keeps the size at 32×32.
2. [MaxPool2d](layer/MaxPool2d) halves the picture: 16×16.
3. The `conv64` block: the same chain with 64 channels, two repeats. Then MaxPool2d again: 8×8.
4. The connection into the Linear is pinned to "Pool each channel to one value" ([global pooling](edge/global_pool), average): 64 channels become 64 numbers. The Linear gives 10 scores.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "stage1", "type": "Repeat", "params": {"repeat": 2, "name": "conv32", "layers": [
      {"type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "padding": 1}},
      {"type": "ReLU", "params": {}}
    ]}},
    {"id": "pool1", "type": "MaxPool2d", "params": {}},
    {"id": "stage2", "type": "Repeat", "params": {"repeat": 2, "name": "conv64", "layers": [
      {"type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 3, "padding": 1}},
      {"type": "ReLU", "params": {}}
    ]}},
    {"id": "pool2", "type": "MaxPool2d", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "stage1"], ["stage1", "pool1"], ["pool1", "stage2"], ["stage2", "pool2"], ["pool2", "fc"], ["fc", "out"]],
  "edge_settings": [{"source": "pool2", "target": "fc", "transform": "global_pool", "params": {"mode": "avg"}}],
  "train": {"dataset": "cifar10"},
  "expect": {"params": 66218, "out": [10], "shapes": {"stage1": [32, 32, 32], "pool1": [32, 16, 16], "stage2": [64, 16, 16], "pool2": [64, 8, 8], "fc": [10]}}
}
```

The parameters: in `conv32` the first convolution reads 3 channels, 3 · 32 · 9 + 32 = 896, the second 32 channels, 32 · 32 · 9 + 32 = 9,248. In `conv64`: 32 · 64 · 9 + 64 = 18,496 and 64 · 64 · 9 + 64 = 36,928. The Linear 64 · 10 + 10 = 650. That is 66,218 in all. The nodes read "conv32 ×2" and "conv64 ×2".

To deepen the network, change N of the stages: with "Repeat ×N" = 3, `conv64` gains one more convolution of 36,928 parameters. Transformer stacks are built the same way: in the examples of the [Attention block](layer/AttentionBlock#example-advanced) and the [Cross-attention block](layer/CrossAttentionBlock#example-advanced) ready blocks lie inside a Repeat.
