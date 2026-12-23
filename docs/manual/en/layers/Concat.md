---
id: layer/Concat
title: Concat — put the branches side by side
summary: Joins its inputs along one axis: pictures' channels stand side by side, tokens follow one another. Everything the branches carry is kept.
group: layer/merge
order: 20
keywords: concat, concatenate, склеить, merge, слияние, dim, axis, ось, channels, U-Net, Inception, DenseNet, FLUX, joint attention
---

## What it is

Concat is a merge layer: two or more branches of the network go in, and one comes out. Unlike [Add](layer/Add), it adds nothing up. It puts its inputs side by side along one axis, like carriages of a train: first all the numbers of the first input, then all the numbers of the second.

The "Dim" setting picks the axis. Two pictures with 8 channels each become one picture with 16 channels at dim = 0. Two sequences of tokens become one long sequence at dim = 0.

Concat has no weights. Nothing gets lost: the next layers decide what to combine with what.

## Why you need it

- **Branches that look in different ways.** Several convolutions look at the same thing through windows of different sizes, and their channels stand side by side. That is the Inception block of GoogLeNet.
- **U-Net skip connections.** The decoder gets the encoder's channels of the same size next to its own, and recovers fine details from them. A ready-made U-Net is in the palette: [UNet2D](layer/UNet2D).
- **DenseNet's dense connections.** Each layer gets the channels of all the layers before it.
- **A joint sequence.** FLUX and Stable Diffusion 3 put the text tokens and the image tokens into one sequence, so that attention links them to each other.
- **Joining loose ends.** If a network has several ends but only one Output is allowed, the check offers "Join the ends with a Concat into one Output".

When not to use it. If the branches mean the same thing and you want their sum, use Add: its output does not grow. Concat makes the output wider, and the next layer gets more weights.

## How to use it

1. Find **Concat** in the palette on the left, under "Merge", or type its name into the search box. A click puts it on the canvas.
2. Connect every branch into the Concat: at least two, with no upper limit. The order of the connections is the order of the parts in the output: the input of the first connection you draw comes first.
3. Set "Dim" — the axis to join along.
4. Press **Build** and check the shape on the Concat. If it has suddenly turned into a vector, Auto flattened the inputs (see "Limits").

### Dim (dim) {#dim}

The axis along which the inputs are joined. Axes are counted from 0, and the batch axis (the example's number within the pack) does not count. The default is 0. Allowed values run from 0 to the input's number of axes minus one.

| Inputs | dim | Output |
|---|---|---|
| pictures (C1, H, W) and (C2, H, W) | 0 | (C1 + C2, H, W): channels side by side — Inception, U-Net, DenseNet |
| sequences (L1, D) and (L2, D) | 0 | (L1 + L2, D): tokens one after another — FLUX, SD3 |
| sequences (L, D1) and (L, D2) | 1 | (L, D1 + D2): new features appended to every token |
| vectors (n1) and (n2) | 0 | (n1 + n2) |

For pictures and vectors you almost always want 0. For sequences, decide first what you want: a longer sequence (0) or wider tokens (1). Every axis except the chosen one must match across the inputs.

## Limits

- **It needs at least two inputs.** With one, the build stops: "… (Concat) combines several branches, but only 1 is connected".
- **The axis must exist.** A picture has axes 0, 1 and 2, a sequence 0 and 1, a vector only 0.
- **The other axes must match, or Auto flattens the inputs.** If the inputs cannot be joined as they are, Auto flattens every multi-axis input into a vector. At dim = 0 the vectors are then joined, with no error. For example, the sequences (32, 64) and (32, 16) silently give a vector of 2,560 numbers at dim = 0, but the sequence (32, 80) at dim = 1. So keep an eye on the shape at the Concat.
- **When flattening does not help either, the build stops.** That happens if there is no axis dim (vectors only have axis 0), or if a connection is set by hand to a transform that keeps a picture a picture. The error reads "… (Concat) cannot combine its inputs (…), and no automatic transform fits: …", and its end says what exactly did not fit, for example "axis 1 does not exist". The check offers other transforms for the connections.
- **No setting changes the order of the inputs.** It is the order in which the connections were drawn. To change it, delete a connection and draw it again: it then goes last.
- **The output grows.** Its size along the axis is the sum of the inputs' sizes, and the next layer gets more weights. A network above 25 million parameters does not train here.
- **A Concat cannot be switched off or placed inside a block** (Repeat).

## How it works

Say the inputs a and b reach the Concat, with A places along the chosen axis in a and B in b. The output has A + B places along that axis and the same sizes along the others:

> y[…, i, …] = a[…, i, …] for i < A,  y[…, i, …] = b[…, i − A, …] for i ≥ A

With three or more inputs, the parts follow one another in the order of the connections.

**Parameters.** None: 0.

**Training.** The gradient that reaches the Concat is cut back into the parts: the first A places go to input a, the rest to input b. Each branch learns from its own part.

**How the editor fits the shapes.**

1. First it applies the transforms you picked on connections yourself.
2. Then it tries to join everything as it is.
3. If that fails, every connection in Auto mode that brings more than one axis gets the ["Flatten to a vector"](edge/flatten) transform. Vectors stay as they are.

Unlike with Add, Auto does not try to fit the sizes here: no reshaping and no learnable projection.

**PyTorch export.** Concat does not become a layer. In `forward()` it is a call to `torch.cat`, for example `h['cat'] = torch.cat([h['r3'], h['r5']], dim=1)`. The axis number in PyTorch is one higher than in the editor, because axis 0 there is the batch.

```python
import torch

a = torch.randn(2, 8, 28, 28)       # a batch of 2 pictures: 8 channels of 28×28
b = torch.randn(2, 8, 28, 28)
y = torch.cat([a, b], dim=0 + 1)    # dim = 0 in the editor is dim=1 in PyTorch
print(y.shape)                      # torch.Size([2, 16, 28, 28])
```

## Examples

### Simple example: two convolutions side by side, as in Inception {#example-simple}

Two convolutions look at a digit through windows of different sizes. The 3 × 3 window notices thin strokes, the 5 × 5 window thicker ones. Each has 8 output channels, and padding keeps the size at 28 × 28. A Concat with dim = 0 puts the channels side by side, a [MaxPool2d](layer/MaxPool2d) halves the picture, and a Linear picks the digit.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "k3", "type": "Conv2d", "params": {"out_channels": 8, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "r3", "type": "ReLU", "params": {}},
    {"id": "k5", "type": "Conv2d", "params": {"out_channels": 8, "kernel_size": 5, "stride": 1, "padding": 2}},
    {"id": "r5", "type": "ReLU", "params": {}},
    {"id": "cat", "type": "Concat", "params": {"dim": 0}},
    {"id": "pool", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "k3"], ["k3", "r3"], ["in", "k5"], ["k5", "r5"], ["r3", "cat"], ["r5", "cat"], ["cat", "pool"], ["pool", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 31658, "out": [10], "shapes": {"r3": [8, 28, 28], "cat": [16, 28, 28], "pool": [16, 14, 14]}}
}
```

The Concat's output is (16, 28, 28): channels 0–7 come from the 3 × 3 convolution and channels 8–15 from the 5 × 5 one, because the `r3 → cat` connection was drawn first. The network has 31,658 parameters, and the Concat none of them. Almost all belong to the Linear: 16 · 14 · 14 = 3,136 inputs, 3,136 · 10 + 10 = 31,370.

Set dim = 1. The network still builds, and the parameter count does not even change. But the Concat now stacks the two pictures one above the other, (8, 56, 28), instead of making them 16 channels of one picture. The shape on the node is the best way to catch a mistake like that.

### Advanced example: text and picture in one sequence, as in FLUX {#example-advanced}

This is how FLUX and Stable Diffusion 3 let a picture "read" a text. The network has two inputs: 16 image tokens of 8 numbers and 6 text tokens of 12 numbers. Linear layers with "Every position" on bring both kinds of tokens to one width of 32. A Concat with dim = 0 puts the sequences one after the other. An [attention block](layer/AttentionBlock) lets each of the 22 tokens look at all the others. [SliceTokens](layer/SliceTokens) keeps only the image tokens, and the last Linear gives each of them its 8 numbers back.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [16, 8], "name": "image tokens"}},
    {"id": "text", "type": "Input", "params": {"shape": [6, 12], "name": "text"}},
    {"id": "img_in", "type": "Linear", "params": {"out_features": 32, "per_token": true}},
    {"id": "txt_in", "type": "Linear", "params": {"out_features": 32, "per_token": true}},
    {"id": "joint", "type": "Concat", "params": {"dim": 0}},
    {"id": "attn", "type": "AttentionBlock", "params": {"heads": 4}},
    {"id": "image_only", "type": "SliceTokens", "params": {"start": 6}},
    {"id": "final", "type": "Linear", "params": {"out_features": 8, "per_token": true}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["image", "img_in"], ["text", "txt_in"], ["txt_in", "joint"], ["img_in", "joint"], ["joint", "attn"], ["attn", "image_only"], ["image_only", "final"], ["final", "out"]],
  "expect": {"params": 5256, "out": [16, 8], "shapes": {"txt_in": [6, 32], "img_in": [16, 32], "joint": [22, 32], "image_only": [16, 32]}}
}
```

The `txt_in → joint` connection was drawn first, so the (22, 32) sequence starts with the 6 text tokens, followed by the 16 image tokens. Hence `start = 6` on the SliceTokens: it skips the text and keeps the picture. The network has 5,256 parameters.

Here the order is everything. Draw `img_in → joint` first, and the text ends up at the back, so SliceTokens keeps tokens 6 to 21: 10 image tokens and 6 text tokens. The shape is the same, (16, 32), so the editor notices nothing, but the meaning is different. Why axis 0 and not 1? At dim = 1 the inputs would differ along axis 0 (6 and 16 tokens). Auto would flatten both sequences into vectors, but a vector has no axis 1, so the build would stop with an error.

A network with two inputs like these does not train here: the only multi-input networks that train here are diffusion models. It does build, run once on random inputs (Run once) and export.
