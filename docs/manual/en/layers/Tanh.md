---
id: layer/Tanh
title: Tanh — the hyperbolic tangent
summary: Smoothly squeezes any number into the range from −1 to 1, centred on zero: zero stays zero, large numbers go almost to ±1.
group: layer/activation
order: 40
keywords: Tanh, hyperbolic tangent, activation function, saturation, vanishing gradient, RNN, LSTM, nn.Tanh, гиперболический тангенс
---

## What it is

Tanh (the hyperbolic tangent) is an activation function that squeezes every number into the range from −1 to 1. Zero stays zero, small numbers hardly change, and large ones are pressed against the edges: 3 gives about 0.995, −3 about −0.995. −1 and 1 themselves are never reached.

It is the same S-shaped curve as [Sigmoid](layer/Sigmoid), only stretched twice as tall and moved so that its centre is at zero. Tanh has no weights and nothing to learn.

## Why you need it

- **Recurrent networks.** In a simple recurrent cell the new memory state comes out of a tanh — that is how the [RNN](layer/RNN) layer works with its default non-linearity. In [LSTM](layer/LSTM) and [GRU](layer/GRU), tanh gives the new memory content and sigmoids decide how much of it to take. Tanh keeps the numbers in the memory from growing from step to step: whatever comes in, the state stays between −1 and 1.
- **An answer from −1 to 1.** The DCGAN generator, for example, ends with a tanh: its pictures are scaled to −1…1 beforehand.
- **Small networks.** In a network of two or three layers tanh trains well and gives a smooth border between the classes, without corners.
- **A soft ceiling.** The formula `c * tanh(x / c)` hardly touches numbers smaller than c and smoothly stops them from going past ±c. Some language models, Gemma 2 for one, cap their scores this way. You can build such a layer in the [formula editor](window/formula).

When to take something else:

- **in deep networks**, [ReLU](layer/ReLU), [GELU](layer/GELU) or [SiLU](layer/SiLU): the gradient fades through many tanh layers in a row;
- **for an answer from 0 to 1**, [Sigmoid](layer/Sigmoid);
- **at the end of a classifier**, nothing: the loss expects class scores of any size.

## How to use it

1. Find **Tanh** in the palette on the left, in the "Activation" family, or type its name into the search box. A click puts the layer on the canvas.
2. Put it after a layer with weights: a connection from a Linear to Tanh, and from Tanh to the next layer.
3. Press **Build**: the output's shape is the input's, with 0 parameters.

Tanh has no settings. An "auto" connection into it changes nothing: the layer takes data of any shape (["auto"](edge/auto)).

### Your own version: "Create a layer from Tanh" {#from-this}

The **"Create a layer from Tanh"** button in the right panel opens the [formula editor](window/formula) with the formula `tanh(x)`. You can turn it into, say, the soft ceiling `c * tanh(x / c)` and set `c` in the coefficients table. The editor plots the function and its slope straight away. The new layer can be kept among [My layers](window/my-layers) or put into the graph as a new [Formula](layer/Formula) layer; the Tanh on the canvas stays as it was.

## Limits

- **Any input shape**: a vector, a sequence, a picture. The shape does not change.
- **No settings and no parameters**, so the layer does not count towards the server's training limit (25 million parameters).
- **Saturation.** Already for inputs above 3 or below −3 the output hardly changes: tanh(3) ≈ 0.995, and the slope there is about 0.0099. Almost no gradient passes through such a unit, and it learns slowly.
- **Vanishing gradient.** Tanh's slope is 1 only at zero itself and smaller everywhere else. Through many tanh layers in a row the gradient fades. If after training the [Inside the model](result/inside) window says that gradients fade on the way to the input and suggests ReLU instead of Sigmoid or Tanh, this is that case.
- **Do not put it right before a classifier's Output.** The class scores would lie between −1 and 1, and the loss could not give a confident answer. With 10 classes the probability of the right class is then at most e² / (e² + 9) ≈ 45%, however well the network learns.
- **An answer beyond ±1 is out of reach.** A network that must predict numbers larger than 1 in size cannot end with a Tanh.

## How it works

> tanh(x) = (eˣ − e⁻ˣ) / (eˣ + e⁻ˣ). The values lie strictly between −1 and 1, tanh(0) = 0, tanh(−x) = −tanh(x).

> The slope (derivative): tanh′(x) = 1 − tanh²(x). It is 1 at zero and falls quickly after that: tanh′(1) ≈ 0.42, tanh′(2) ≈ 0.071, tanh′(3) ≈ 0.0099.

**How it relates to the sigmoid.** tanh(x) = 2 · σ(2x) − 1. So tanh's largest slope is 1 and the sigmoid's is 0.25: near zero tanh passes the gradient 4 times better. And tanh's output is about zero on average rather than about 0.5, which makes the next layer's job easier.

**Shapes.** The output has the input's shape: (F) → (F), (L, F) → (L, F), (C, H, W) → (C, H, W).

**Parameters.** None, and no starting values.

**Training.** On the backward pass the gradient from the next layer is multiplied by 1 − tanh²(x). While the output is small, nearly all of the gradient passes; when the output is close to ±1, hardly any.

**What the editor does.**

- When building, it passes on the shape that arrives through the connection; "auto" on the connection chooses "no transform".
- When exporting to PyTorch, the layer becomes the line `nn.Tanh()`.

```python
import torch

x = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0], requires_grad=True)
y = torch.tanh(x)
print(y)        # ≈ -0.995, -0.762, 0.0, 0.762, 0.995
y.sum().backward()
print(x.grad)   # ≈ 0.0099, 0.42, 1.0, 0.42, 0.0099 — that is 1 − tanh²
```

## Examples

### Simple example: a smooth border for the rings {#example-simple}

The "Concentric shells" dataset: points on a plane lie on three circles, and the class is the circle's number. The network is a Linear of 16 units, a Tanh and a Linear with 3 outputs. Each unit after the Tanh is a smooth "step" along its own line, and the last Linear builds round borders between the rings out of them, without corners.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [2]}},
    {"id": "hidden", "type": "Linear", "params": {"out_features": 16}},
    {"id": "act", "type": "Tanh", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "hidden"], ["hidden", "act"], ["act", "fc"], ["fc", "out"]],
  "train": {"dataset": "shells"},
  "expect": {"params": 99, "out": [3], "shapes": {"hidden": [16], "act": [16]}}
}
```

It has (2 · 16 + 16) + (16 · 3 + 3) = 48 + 51 = 99 parameters. Train it on "Concentric shells", then replace the Tanh with a [ReLU](layer/ReLU) and compare the loss curves: with ReLU the border is made of straight pieces, with Tanh of smooth arcs.

### Advanced example: Bengio's language model {#example-advanced}

This is how the first neural language model was built in 2003 (Bengio and co-authors). Every token becomes a vector, the vectors of the last tokens are put side by side, pass through a hidden layer with tanh, and at the end the network gives a score for every token of the vocabulary: how likely it is to come next.

Here the network learns on the "Next token" dataset. Every row is 8 token ids that repeat a short pattern 2 to 4 tokens long, and the answer is the ninth token. The vocabulary is the network's output size: 16 tokens. [Embedding](layer/Embedding) turns every id into a vector of 16 numbers, which is why its "Vocab size" is 16 too. The "auto" connection into the Linear flattens 8 × 16 into 128 numbers by itself.

```mlc-graph
{
  "nodes": [
    {"id": "ids", "type": "Input", "params": {"shape": [8]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 16, "embedding_dim": 16}},
    {"id": "hidden", "type": "Linear", "params": {"out_features": 64}},
    {"id": "act", "type": "Tanh", "params": {}},
    {"id": "head", "type": "Linear", "params": {"out_features": 16}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["ids", "emb"], ["emb", "hidden"], ["hidden", "act"], ["act", "head"], ["head", "out"]],
  "train": {"dataset": "tokens"},
  "expect": {"params": 9552, "out": [16], "shapes": {"emb": [8, 16], "hidden": [64], "act": [64]}}
}
```

It has 256 + 8,256 + 1,040 = 9,552 parameters: the table of vectors, the hidden layer and the head. Tanh keeps the hidden numbers between −1 and 1 for any mix of tokens, and they can be both positive and negative. To guess the next token, the network has to work out where the pattern started to repeat. Try replacing the Tanh with a [ReLU](layer/ReLU) or a [GELU](layer/GELU) and compare how fast the loss falls.
