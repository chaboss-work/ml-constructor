---
id: layer/Sigmoid
title: Sigmoid — the logistic sigmoid
summary: Smoothly squeezes any number into the range from 0 to 1: large negative numbers go almost to 0, large positive ones almost to 1, zero to 0.5.
group: layer/activation
order: 30
keywords: Sigmoid, logistic function, logistic, σ, probability, gate, saturation, vanishing gradient, nn.Sigmoid, BCE, сигмоида
---

## What it is

Sigmoid is an activation function that squeezes every number into the range from 0 to 1. Zero becomes 0.5. The bigger the number, the closer the answer is to 1; the more negative, the closer to 0. Yet 0 and 1 themselves are never reached exactly. The plot looks like a stretched letter S.

A number from 0 to 1 is easy to read as a probability ("how sure the network is that the answer is yes") or as how far a gate is open: 0 lets nothing through, 1 lets everything through. Sigmoid has no weights and nothing to learn.

## Why you need it

- **Pictures at the output.** The pixels of MNIST and CIFAR-10 pictures lie between 0 and 1 in the editor. A Sigmoid at the end of an autoencoder or a VAE decoder gives exactly such values, and training then picks the loss that suits them by itself (see How it works).
- **Gates.** Inside [LSTM](layer/LSTM) and [GRU](layer/GRU), sigmoids decide which part of the memory to keep and which to forget. In an [MoE](layer/MoE) block the router can score the experts with a sigmoid, as in DeepSeek-V3. You can build a gate of your own in the [formula editor](window/formula): the ready-made "A gate: x · σ(W @ x + b)".
- **A yes/no answer or a share.** When you need one number from 0 to 1, such as the probability of an event.

When to take something else:

- **In hidden layers**, take [ReLU](layer/ReLU), [GELU](layer/GELU) or [SiLU](layer/SiLU). Deep inside a network the sigmoid saturates and chokes the gradient (see Limits).
- **For an answer from −1 to 1** centred on zero, take [Tanh](layer/Tanh).
- **At the end of a classifier**, take nothing: training already turns the class scores into probabilities inside its loss function.
- **For probabilities of several classes** that add up to 1, take [Softmax](layer/Softmax), not Sigmoid.

## How to use it

1. Find **Sigmoid** in the palette on the left, in the "Activation" family, or type its name into the search box. A click puts the layer on the canvas.
2. Draw a connection into Sigmoid from the layer whose outputs must be squeezed into 0…1, and from Sigmoid onwards — to the Output, say.
3. Press **Build**: the output's shape is the input's, with 0 parameters.

Sigmoid has no settings. An "auto" connection into it changes nothing: the layer takes data of any shape (["auto"](edge/auto)).

### Your own version: "Create a layer from Sigmoid" {#from-this}

The **"Create a layer from Sigmoid"** button in the right panel opens the [formula editor](window/formula) with the formula `1 / (1 + exp(-x))`. It is easy to change: `1 / (1 + exp(-k * x))` with a coefficient `k` makes the step steeper or gentler, and if you tick "Learned" for `k`, the network finds the steepness itself. The editor plots the function and its slope straight away. The new layer can be kept among [My layers](window/my-layers) or put into the graph as a new [Formula](layer/Formula) layer; the Sigmoid on the canvas stays as it was.

## Limits

- **Any input shape**: a vector, a sequence, a picture. The shape does not change.
- **No settings and no parameters**, so the layer does not count towards the server's training limit (25 million parameters).
- **Saturation.** For inputs above 5 or below −5 the output hardly changes: σ(5) ≈ 0.9933, σ(10) ≈ 0.99995. The slope there is nearly zero, and almost no gradient passes through the sigmoid. A unit "stuck" in saturation learns very slowly.
- **Vanishing gradient.** Even at its best point the sigmoid's slope is 0.25. Every sigmoid on the way back multiplies the gradient by 0.25 at most, so after 10 such layers no more than 0.25¹⁰ ≈ 0.000001 of it is left. If after training the [Inside the model](result/inside) window says that gradients fade on the way to the input and suggests ReLU instead of Sigmoid or Tanh, this is that case.
- **The output is always positive**, about 0.5 on average. The next layer gets only positive inputs, and it learns with more difficulty than after [Tanh](layer/Tanh), whose output lies around zero.
- **It is not needed before a classifier's Output.** Classifier training computes the loss from class scores, which may have any sign, and turns them into probabilities itself. A Sigmoid only squeezes the scores into 0…1 and slows training down.

## How it works

> σ(x) = 1 / (1 + e^(−x)). The values lie strictly between 0 and 1, σ(0) = 0.5, and σ(−x) = 1 − σ(x).

> The slope (derivative): σ′(x) = σ(x) · (1 − σ(x)). It is largest at zero — 0.25 — and falls quickly after that: σ′(2) ≈ 0.105, σ′(5) ≈ 0.0066, σ′(10) ≈ 0.000045.

**Shapes.** The output has the input's shape: (F) → (F), (L, F) → (L, F), (C, H, W) → (C, H, W).

**Parameters.** None, and no starting values.

**Training.** On the backward pass the gradient from the next layer is multiplied by σ′(x), which is 0.25 at most. Near zero the gradient passes four times weaker; in saturation hardly at all. That is why the sigmoid goes at the network's output or into gates, not into every hidden layer.

**A Sigmoid at the end of an autoencoder.** The editor picks the training task from the graph itself. If the network has one input, the Output has "Any shape" on, and the output's shape equals the input's, the network learns to rebuild its input. The error is usually the mean squared one: the difference between the output and the picture, squared, averaged over the pixels. But if a Sigmoid stands right before the Output and all the data's values lie between 0 and 1, training takes the binary cross-entropy:

> BCE = −[t · ln p + (1 − t) · ln(1 − p)], averaged over all pixels, where t is a pixel of the original picture and p is the sigmoid's output.

Before the loss is computed, p is clamped to the range from 0.000001 to 0.999999 so that the logarithm cannot become infinite. Paired with a sigmoid this loss has a nice property: its gradient with respect to the sigmoid's input is simply p − t, and it does not fade even when the sigmoid is saturated. In the training results, the "Error measured" line shows "reconstruction error (cross-entropy)".

**What the editor does.**

- When building, it passes on the shape that arrives through the connection; "auto" on the connection chooses "no transform".
- It looks at the layer right before the Output to choose the autoencoder's loss.
- When exporting to PyTorch, the layer becomes the line `nn.Sigmoid()`; the exported script chooses the loss the same way.

```python
import torch

x = torch.tensor([-10.0, -2.0, 0.0, 2.0, 10.0], requires_grad=True)
y = torch.sigmoid(x)
print(y)        # ≈ 0.0000454, 0.119, 0.5, 0.881, 0.99995
y.sum().backward()
print(x.grad)   # ≈ 0.0000454, 0.105, 0.25, 0.105, 0.0000454 — σ·(1 − σ)
```

## Examples

### Simple example: a digit autoencoder {#example-simple}

The network learns to squeeze a 28 × 28 digit into 32 numbers and to rebuild it. The connection from the Input to the first Linear flattens the picture into 784 numbers by itself. The second Linear gives back 784 numbers, the connection `dec → sig` folds them into a 1 × 28 × 28 picture again, and the Sigmoid makes every pixel a number from 0 to 1 — like the brightness in the MNIST data. The Output has ["Any shape"](layer/Output#any_shape) on, and the output's shape equals the input's, so the editor trains the network to rebuild its input, and the Sigmoid before the Output switches on the cross-entropy.

```mlc-graph
{
  "nodes": [
    {"id": "img", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "enc", "type": "Linear", "params": {"out_features": 32}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "dec", "type": "Linear", "params": {"out_features": 784}},
    {"id": "sig", "type": "Sigmoid", "params": {}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["img", "enc"], ["enc", "act"], ["act", "dec"], ["dec", "sig"], ["sig", "out"]],
  "edge_settings": [{"source": "dec", "target": "sig", "transform": "to_image", "params": {"channels": 1, "height": 28, "width": 28}}],
  "train": {"dataset": "mnist"},
  "expect": {"params": 50992, "out": [1, 28, 28], "shapes": {"enc": [32], "dec": [784], "sig": [1, 28, 28]}}
}
```

It has (784 · 32 + 32) + (32 · 784 + 784) = 25,120 + 25,872 = 50,992 parameters. Train it on MNIST and look at the rebuilt digits. Then delete `sig` and connect `dec` to the Output: the "Error measured" line switches to the mean squared error, and the output pixels may leave the 0…1 range.

### Advanced example: a variational autoencoder (VAE) {#example-advanced}

This is the VAE from the paper by Kingma and Welling: the decoder ends in a sigmoid, and the reconstruction error is the cross-entropy. The encoder squeezes the picture into 32 numbers: 16 means and 16 log-variances. The [VAE sampling](layer/Reparameterize) layer draws a random code of 16 numbers from them and adds a KL penalty to the loss, which keeps the codes near the normal distribution. That is why, after training, a new digit can be drawn from a random code. The decoder unfolds the code back into 784 numbers, the connection folds them into a picture, and the Sigmoid gives pixels from 0 to 1.

```mlc-graph
{
  "nodes": [
    {"id": "img", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "enc1", "type": "Linear", "params": {"out_features": 256}},
    {"id": "enc_act", "type": "ReLU", "params": {}},
    {"id": "enc2", "type": "Linear", "params": {"out_features": 32}},
    {"id": "sample", "type": "Reparameterize", "params": {}},
    {"id": "dec1", "type": "Linear", "params": {"out_features": 256}},
    {"id": "dec_act", "type": "ReLU", "params": {}},
    {"id": "dec2", "type": "Linear", "params": {"out_features": 784}},
    {"id": "pixels", "type": "Sigmoid", "params": {}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["img", "enc1"], ["enc1", "enc_act"], ["enc_act", "enc2"], ["enc2", "sample"], ["sample", "dec1"], ["dec1", "dec_act"], ["dec_act", "dec2"], ["dec2", "pixels"], ["pixels", "out"]],
  "edge_settings": [{"source": "dec2", "target": "pixels", "transform": "to_image", "params": {"channels": 1, "height": 28, "width": 28}}],
  "train": {"dataset": "mnist"},
  "expect": {"params": 415024, "out": [1, 28, 28], "shapes": {"enc2": [32], "sample": [16], "dec2": [784], "pixels": [1, 28, 28]}}
}
```

It has 200,960 + 8,224 + 4,352 + 201,488 = 415,024 parameters; the sigmoid and the sampling layer have none. In the training results, the "Error measured" line shows "reconstruction error (cross-entropy) + KL". The sigmoid is here not only for the loss: it makes sure that any digit drawn consists of valid brightness values, even for a code the network never saw in training.
