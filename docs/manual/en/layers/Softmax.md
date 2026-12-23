---
id: layer/Softmax
title: Softmax — numbers into probabilities
summary: Turns the numbers along one axis into probabilities: all become positive and add up to 1, and the largest number gets the largest share.
group: layer/activation
order: 70
keywords: Softmax, probabilities, distribution, classification, cross-entropy, dim, axis, temperature, nn.Softmax, софтмакс, вероятности
---

## What it is

Softmax takes a set of numbers — class scores, say — and turns them into probabilities. Every number becomes positive, together they add up to 1, and the order is kept: the largest number gets the largest share. The scores 2, 1 and 0 become about 0.665, 0.245 and 0.090.

Unlike the other activations, Softmax does not look at one number but at all the numbers along one axis at once: the answer for each number depends on the others. The "Dim" setting says along which axis to count. Softmax has no weights and nothing to learn.

## Why you need it

- **Probabilities at the output of a finished model.** If the model, exported to PyTorch, must give probabilities by itself, Softmax goes at the very end. For training in the editor it is not needed there — see Limits.
- **Probabilities at every pixel or every position.** When a picture is labelled by classes pixel by pixel (segmentation), every pixel has one score per class. Softmax along the channel axis turns them into class probabilities at every pixel — see the advanced example.
- **Inside other layers.** Softmax is the heart of attention: in [MultiheadAttention](layer/MultiheadAttention) and the other attention blocks it turns how similar the tokens are into weights that add up to 1. In the [MoE](layer/MoE) block the router can pick the experts through a softmax, as in Mixtral and Qwen3. There it is built in already, no separate node is needed.

When not to take it:

- **before a classifier's Output** — training applies softmax by itself inside the loss function, and so does the "Try it" window when it shows probabilities;
- **if an example can have several right answers at once** (a picture with both a cat and a dog) — take [Sigmoid](layer/Sigmoid): Softmax's probabilities compete and add up to 1, while Sigmoid gives each its own;
- **between hidden layers instead of an ordinary activation** — take [ReLU](layer/ReLU), [GELU](layer/GELU) and the like: Softmax squeezes the whole set of numbers into shares and loses their overall scale.

## How to use it

1. Find **Softmax** in the palette on the left, in the "Activation" family, or type its name into the search box. A click puts the layer on the canvas.
2. Draw a connection into it from the layer whose numbers must become probabilities, and from it onwards.
3. Choose the "Dim" if the counting must go along some axis other than the last.
4. Press **Build**: the output's shape is the input's, with 0 parameters.

An "auto" connection into Softmax changes nothing: the layer takes data of any shape (["auto"](edge/auto)).

### Dim (dim) {#dim}

Along which axis the numbers turn into probabilities. −1 by default — the last axis. Along the chosen axis the numbers add up to 1; along the other axes every set is counted on its own.

The axis is counted **together with the batch axis**. A batch is the several examples the network handles at once, and PyTorch gets them as one pack: (batch, …the example's shape). So axis 0 is the batch, and the example's own first axis is 1. Negative numbers count from the end and do not depend on the batch: −1 is always the last axis, −2 the one before it.

| The example's shape | What PyTorch gets | Count along | Dim |
|---|---|---|---|
| a vector (F) | (batch, F) | the features | −1 or 1 |
| a sequence (L, F) | (batch, L, F) | the features at each position | −1 or 2 |
| a sequence (L, F) | (batch, L, F) | the positions, for each feature | −2 or 1 |
| a picture (C, H, W) | (batch, C, H, W) | the channels at each pixel | −3 or 1 |

Never choose axis 0. The network builds, but the probabilities are shared between different examples of one pack, and the answer for one example starts to depend on its neighbours. [Concat](layer/Concat#dim), on the contrary, counts its axis without the batch — do not mix them up.

### Your own version: Softmax has no "Create a layer from …" button {#from-this}

Softmax has no ready formula for the [formula editor](window/formula), so the right panel has no "Create a layer from Softmax" button. A similar layer can be written by hand in a [Formula](layer/Formula) layer: `exp(x) / sum(exp(x))` computes softmax along the last axis (`sum` adds the numbers along exactly that axis). Only such a formula has no protection against overflow: for inputs of about 90 and more `exp` becomes infinite, and the output is not a number. The real Softmax is protected from this.

## Limits

- **Any input shape**, and the output has the same. No parameters, so the layer does not count towards the server's training limit (25 million parameters).
- **The axis is not checked when building.** The editor only checks that it is a whole number. If the data has no such axis (3 for a vector, say), the error appears only when PyTorch computes the softmax: on "Run once" or in training. It will not come with an editor message and a fix.
- **Before a classifier's Output, Softmax does harm.** A classifier learns with the cross-entropy loss (`nn.CrossEntropyLoss`), which applies softmax to the network's output by itself. With a Softmax of your own before the Output, probabilities are computed twice: the output already lies between 0 and 1, and the second softmax makes almost equal shares of it. Three things follow:
  - the editor warns: "Softmax just before the Output", and offers the fix "Remove …" — the node disappears and the connection goes straight through;
  - the loss cannot go below ln(e + K − 1) − 1, where K is the number of classes: about 1.461 for 10 classes, about 0.313 for 2; training is slower;
  - the [Try it](result/try) window also applies softmax to the output by itself, so the probabilities there are flattened: with 10 classes none goes above 23.2%, with 2 classes none above 73.1%. Which class is chosen does not change.
- **The warning does not always fire.** The editor only looks at a Softmax that stands right before a classifier's Output and has one input. If another layer stands between them — a Dropout, say — there is no warning, though the probabilities are still computed twice.

## How it works

Let z₁, …, zₖ be the numbers along the chosen axis.

> softmax(z)ᵢ = e^(zᵢ) / (e^(z₁) + e^(z₂) + … + e^(zₖ)).

Every share is positive, and all of them add up to 1. Adding the same number to all the z's does not change the answer: only the differences between them matter. A number 3 larger than the others gets a share about 20 times larger (e³ ≈ 20).

> The slope: ∂softmax(z)ᵢ / ∂zⱼ = softmax(z)ᵢ · (δᵢⱼ − softmax(z)ⱼ), where δᵢⱼ = 1 when i = j and 0 otherwise.

Every output depends on every input along the axis: when one score grows, its share grows and the shares of the others shrink.

**Why the loss takes scores, not probabilities.** The cross-entropy is −ln of the right class's probability. Computed together with the softmax, its gradient with respect to the scores is very simple: pᵢ − 1 for the right class and pᵢ for the others, where pᵢ are the probabilities. It does not fade and is computed without overflow. That is why `nn.CrossEntropyLoss` expects raw scores, and a Softmax in the network before it is one too many.

**Temperature.** If all the scores are divided by a number T before the softmax, the shares become more even for T above 1 and sharper for T below 1. This is how the editor picks the next token when generating text: the scores are divided by the temperature, and the probabilities come out of a softmax (at temperature 0 it simply takes the most likely token). The Softmax layer has no temperature setting.

**Shapes.** The output has the input's shape: (F) → (F), (L, F) → (L, F), (C, H, W) → (C, H, W).

**Parameters.** None, and no starting values.

**What the editor does.**

- When building, it checks that the axis is a whole number and passes the same shape on; "auto" on the connection chooses "no transform".
- It warns about a Softmax right before a classifier's Output and offers to remove it in one click.
- When fixes adjust the number of classes, Softmax does not get in the way: the editor looks past it and changes the last Linear before it.
- When exporting to PyTorch, the layer becomes the line `nn.Softmax(dim=…)` with your axis.

```python
import torch
import torch.nn as nn

scores = torch.tensor([[2.0, 1.0, 0.0]])  # a batch of one example, 3 scores
print(nn.Softmax(dim=-1)(scores))         # ≈ [[0.665, 0.245, 0.090]]

# Double softmax: the probabilities flatten
p = torch.softmax(torch.tensor([10.0, 0.0, 0.0]), dim=-1)  # ≈ [1.0, 0.0, 0.0]
print(torch.softmax(p, dim=-1))                            # ≈ [0.576, 0.212, 0.212]
```

## Examples

### Simple example: what happens with a Softmax before the Output {#example-simple}

The "Gaussian blobs" dataset: every point is 4 numbers, there are 3 classes, and straight lines separate them, so one Linear is enough. Many people put a Softmax at the end out of habit — let us see what happens.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [4]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
    {"id": "probs", "type": "Softmax", "params": {}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc"], ["fc", "probs"], ["probs", "out"]],
  "train": {"dataset": "blobs"},
  "expect": {"params": 15, "out": [3], "shapes": {"fc": [3], "probs": [3]}}
}
```

It has 4 · 3 + 3 = 15 parameters, all in the Linear. The network builds, but the editor shows the warning "Softmax just before the Output". If you train it like this anyway, the loss does not go below ln(e + 2) − 1 ≈ 0.551, and in the "Try it" window no probability goes above 57.6%, even when the network is sure. Press the fix "Remove “probs”": the Linear connects straight to the Output. Train again — the loss heads to zero, and confident answers in "Try it" come close to 100%.

### Advanced example: a class probability at every pixel {#example-advanced}

This is the output of a network that labels a picture pixel by pixel: every pixel has 4 probabilities, one per class — "sky", "road", "car" and "other", for instance. The `features` convolution looks for features, the 1 × 1 `scores` convolution gives 4 scores at every pixel, and a Softmax with dim 1 turns them into probabilities. Axis 1 is the channels: PyTorch gets a pack of shape (batch, 4, 32, 32). Axis −3 would give the same, while the default −1 gives a wrong answer: the probabilities would be shared between the 32 pixels of one row.

```mlc-graph
{
  "nodes": [
    {"id": "img", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "features", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 3, "padding": 1}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "scores", "type": "Conv2d", "params": {"out_channels": 4, "kernel_size": 1}},
    {"id": "probs", "type": "Softmax", "params": {"dim": 1}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["img", "features"], ["features", "act"], ["act", "scores"], ["scores", "probs"], ["probs", "out"]],
  "expect": {"params": 516, "out": [4, 32, 32], "shapes": {"features": [16, 32, 32], "scores": [4, 32, 32], "probs": [4, 32, 32]}}
}
```

It has 448 + 68 = 516 parameters, all in the two convolutions. The Output has ["Any shape"](layer/Output#any_shape) on, because the output is a 4 × 32 × 32 picture, not class scores. The "Run once" button (it works in the version with a server) passes random pictures through the network: every output number lies between 0 and 1, and their mean is exactly 0.25, because the 4 probabilities at every pixel add up to 1.

This network cannot be trained in the editor: it has no data with an answer for every pixel, and the editor explains that the 4 × 32 × 32 output does not match the 3 × 32 × 32 input. But you can export it to PyTorch and train it with your own code. For training it is better to remove the Softmax and feed the scores to `nn.CrossEntropyLoss`, which also accepts the shape (batch, classes, height, width).
