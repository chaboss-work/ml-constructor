---
id: layer/Linear
title: Linear — a fully connected layer
summary: Each output number is a weighted sum of all the input numbers plus a shift; the network finds the weights and shifts itself.
group: layer/dense
order: 10
keywords: dense, fully connected, perceptron, MLP, nn.Linear, projection
---

## What it is

Linear is the simplest and the most common layer of a neural network. It takes a list of numbers (a vector) and gives out a new list of numbers. It works out every output number the same way: it multiplies each input number by a weight of its own, adds everything up, and adds a shift.

The weights and the shifts are what the network learns. At first they are random. During training the optimizer changes them a little at a time, so that the network's answers get more correct.

## Why you need it

- **To answer from a table.** A row of a table is a vector of numbers. Linear turns it into an answer: a score for each class, or a predicted number.
- **As a classifier's head.** After convolutions or a transformer, a layer has to bring the features down to the number of classes. That is almost always a Linear.
- **To change a vector's size.** For example, to shrink 512 features to 64, or to widen 64 to 256.
- **Inside bigger blocks.** In a transformer, Linear projects the tokens into the attention's queries, keys and values, and in the MLP block it widens the features and narrows them back.

A single Linear can only mix "linearly": it draws straight borders between the classes. To learn curved borders, a network stacks several Linear layers with an activation function between them, such as [ReLU](layer/ReLU) or [GELU](layer/GELU).

## How to use it

1. Find **Linear** in the palette on the left, in the "Dense" family, or type its name into the search box. A click puts the layer on the canvas; you can also drag it there.
2. Draw a connection from the layer before it to Linear. If what arrives is not a vector but a picture or a sequence, an "auto" connection flattens it into one vector by itself ([flatten](edge/flatten)). To apply the layer to every token separately, switch on "Every position".
3. Set "Out features": how many numbers should come out.
4. Press **Build**. The panel on the right shows the output's shape and how many parameters the layer has.

### Out features (out_features) {#out_features}

How many numbers the layer gives out. 64 by default, at least 1.

- In a classifier's last layer it is the number of classes: 10 for the MNIST digits, 2 for a yes-or-no answer.
- Hidden layers usually have 32 to 1024. The more, the more the layer can learn, but the slower it is and the easier it overfits: it remembers the training rows instead of the general rules.
- For regression, when the network predicts one number (a price, a temperature), set 1.

### Bias (bias) {#bias}

Whether to add a learned shift to every output. On by default.

The shift lets an output be non-zero when every input is zero, like the free term b in the line y = k·x + b. It is switched off when a normalization comes right after the layer ([BatchNorm1d](layer/BatchNorm1d), [LayerNorm](layer/LayerNorm)): the normalization subtracts the mean anyway, so the shift would be lost. Modern language models switch it off in their projections too, as LLaMA does.

### Every position (per_token) {#per_token}

How the layer reads its input. Off by default.

- **Off.** The input is one flat vector of shape (F). The output is a vector (out_features).
- **On.** The input can have any shape (…, F). The layer is applied along the last axis, to every position separately, with the same weights. A sequence (L, F) becomes (L, out_features). This is how the layers inside a transformer work: every token goes through one and the same Linear.

## Limits

- **Without "Every position" the input has to be a vector.** If a picture (C, H, W) or a sequence (L, F) arrives, an "auto" connection flattens it. If the connection is set to a transform that keeps the data multi-dimensional, the build stops with the error "(use Flatten before Linear)", and the editor offers a one-click fix.
- **You cannot set the number of inputs.** The layer finds it from the input's shape: the vector's length, or the last axis with "Every position".
- **The size grows very fast.** The layer has inputs × outputs + outputs parameters. A 3×224×224 picture is 150,528 numbers, and a Linear with 1000 outputs on it gets more than 150 million weights. A network of more than 25 million parameters does not train on this server: you can only build it and look at it. Make the data smaller before Linear: with convolutions, [pooling](layer/AdaptiveAvgPool2d) or [global pooling on the connection](edge/global_pool).
- **Two Linear layers in a row with no activation between them are the same as one.** The product of two matrices is again a matrix, so a non-linearity has to sit between them.

## How it works

Say a vector x of n numbers comes in, and "Out features" is m. The layer has a weight matrix W of size m × n and a vector b of m shifts. The output is:

> y = W · x + b, that is y_j = W_j1·x_1 + W_j2·x_2 + … + W_jn·x_n + b_j for every j from 1 to m.

**Parameters.** There are n · m weights and m shifts. For 784 inputs and 128 outputs that is 784 · 128 + 128 = 100,480 parameters; without the shift, 100,352.

**Work.** One example takes n · m multiplications and as many additions. So the layer's time grows the same way as its number of weights.

**Starting values.** The editor builds the layer as PyTorch's `nn.Linear` and keeps its starting values. Every weight and every shift is drawn at random, evenly, from −1/√n to 1/√n. The more inputs, the smaller the starting weights, so the sum does not come out huge when training starts.

**Training.** On the backward pass PyTorch works out how the loss depends on every weight: the derivative with respect to W_ji is x_i times how the loss depends on the output y_j. The optimizer moves every weight against that gradient.

**"Every position".** An input of shape (L, F) is treated as L separate vectors with a shared W and b: y[t] = W · x[t] + b for every position t. The layer has as many parameters as on a single vector, F · m + m, whatever the length L.

**What the editor does.**

- When building, it takes the shape that arrives through the connection and checks that it is a vector, or that "Every position" is on.
- It finds the number of inputs n by itself: the vector's length or the last axis.
- It works out the output's shape and the number of parameters and shows them on the node and in the right panel.
- When exporting to PyTorch, the layer becomes the line `nn.Linear(n, m, bias=…)`, and flattening on the connection becomes `nn.Flatten()`.

```python
import torch.nn as nn

layer = nn.Linear(784, 10)          # n = 784 inputs, m = 10 outputs
print(sum(p.numel() for p in layer.parameters()))   # 7850 = 784·10 + 10
```

## Examples

### Simple example: MNIST digits with one layer {#example-simple}

A 28×28 picture of a digit goes straight into a Linear with 10 outputs, one per digit. The connection from Input to Linear flattens the picture into 784 numbers by itself. The network looks at every pixel and, for every digit, adds the pixels up with weights of its own: the "zero" has large weights around a circle, the "one" along a vertical stroke. This model is called logistic regression. It recognizes most digits, though it mixes up similar ones such as 4 and 9.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 7850, "out": [10]}
}
```

It has 784 · 10 + 10 = 7,850 parameters. Open the example, choose the MNIST dataset and press "Train". Then try putting one more Linear with 128 outputs and a [ReLU](layer/ReLU) between `in` and `fc`: the accuracy goes up noticeably.

### Advanced example: a transformer's MLP block with a residual connection {#example-advanced}

This is half of every transformer layer. A sequence of 32 tokens with 64 features each comes in. The first Linear, with "Every position" on, widens every token to 256 features. [GELU](layer/GELU) adds a non-linearity, and the second Linear narrows them back to 64. [Add](layer/Add) adds the result to the original tokens. This residual connection helps to train very deep networks: the block only has to learn a correction to its input.

```mlc-graph
{
  "nodes": [
    {"id": "tokens", "type": "Input", "params": {"shape": [32, 64]}},
    {"id": "up", "type": "Linear", "params": {"out_features": 256, "per_token": true}},
    {"id": "act", "type": "GELU", "params": {}},
    {"id": "down", "type": "Linear", "params": {"out_features": 64, "per_token": true}},
    {"id": "res", "type": "Add", "params": {}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["tokens", "up"], ["up", "act"], ["act", "down"], ["down", "res"], ["tokens", "res"], ["res", "out"]],
  "expect": {"params": 33088, "out": [32, 64], "shapes": {"up": [32, 256], "down": [32, 64]}}
}
```

It has (64 · 256 + 256) + (256 · 64 + 64) = 16,640 + 16,448 = 33,088 parameters. That number does not depend on the sequence's length: the same weights work for 32 tokens and for 2,000. If you switch "Every position" off, the editor flattens all 32 × 64 = 2,048 numbers into one vector. The block then loses its meaning, and its first layer grows to 2,048 · 256 + 256 = 524,544 parameters. A ready block of this kind is in the palette: [MLPBlock](layer/MLPBlock).
