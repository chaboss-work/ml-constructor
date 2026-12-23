---
id: opt/adamax
title: Adamax
summary: A variant of Adam that divides the step by the largest recent gradient instead of the root of the mean squared gradient, so a weight's step hardly ever exceeds the learning rate.
group: opt
order: 90
keywords: Adamax, Adam, optimizer, оптимизатор, infinity norm, бесконечная норма, torch.optim.Adamax, embedding, эмбеддинг, rare gradients
---

## What it is

An optimizer is the rule by which a network changes its weights after every batch. A batch is a few rows of data that the network sees in one step. On a batch the app works out the loss, a measure of how wrong the network is, and the gradient: for every weight, which way and how fast the loss grows if that weight moves a little. The optimizer moves every weight against its gradient.

Adamax comes from the same paper as [Adam](opt/adam), as a variant of it. It too keeps a running average of each weight's gradient (the momentum) and gives every weight a step size of its own. The difference is what it divides by. Adam divides by the root of the mean squared gradient; Adamax divides by the largest gradient that weight has had lately, with old values slowly forgotten.

Because of that, an Adamax step is hardly ever larger than the learning rate, even when a gradient suddenly becomes huge.

## Why you need it

- **Rare but large gradients.** In a language model with a big vocabulary, the embedding row of a rare token gets a gradient only in the batches where that token occurs. A row of the output layer gets a large gradient only when its token is the right answer. After a long quiet spell Adam can answer such a burst with a step several times the learning rate; Adamax takes a small, careful one (the numbers are in "How it works").
- **Now and then huge gradients.** A batch with an outlier will not carry the weights far: Adamax's denominator grows to that gradient at once.
- **A fallback for Adam.** If the loss jumps up now and then with Adam, try the same network with Adamax.

When you don't need it. On ordinary tasks Adamax is rarely better than Adam. For transformers and long training that needs regularization, take [AdamW](opt/adamw). For an adaptive step without momentum, there is [RMSprop](opt/rmsprop). All the optimizers are compared in [Optimizer](train/optimizer).

## How to use it

1. In the right panel, open the "Training" section.
2. In the "Schedule" group, click the "Optimizer" field. A list opens, grouped by family; Adamax is the last one in "The Adam family". Next to every name is the learning rate it usually starts well with; for Adamax it is 0.002. Hover over a name to see a card: what it does, its strengths, when to take it, what to watch out for.
3. Click Adamax. The weight decay goes back to its own default, 0; the learning rate stays as it was.
4. Set "Learning rate" to 0.002. The hint "It usually starts well at a learning rate of 0.002" with a "Set 0.002" button appears only when the current rate is more than ten times off. The editor's default 0.01 is only five times higher, so no hint comes up: type the number yourself.
5. Press "Train".

The "?" button next to "Optimizer" always opens the topic of the optimizer chosen right now.

### Learning rate (lr) {#lr}

This is η in the formulas below: how far each weight may move in one step. With Adamax no weight moves more than η per step (give or take about 1 %). The usual start is 0.002.

- The slider goes from 0.00001 to 1; the box takes any number above zero.
- If the loss curve jumps up and down, lower the rate 2 to 5 times. If the loss falls very slowly, try doubling it.
- More on the setting itself: [Learning rate](train/lr).

### Weight decay (weight_decay) {#weight_decay}

0 by default, which means off. The buttons offer 0, 0.0001, 0.001, 0.01, 0.05 and 0.1.

In Adamax the decay is mixed into the gradient, as in Adam: λ · θ is added to the gradient. That addition then goes through the same division as the gradient, so it acts weaker and less evenly than the decoupled decay of [AdamW](opt/adamw). If the network needs real regularization, AdamW is the better choice. More in [Weight decay](train/weight-decay).

## Limits

- **Only two numbers can be set.** The app hands the optimizer the learning rate and the weight decay. The coefficients β₁ = 0.9, β₂ = 0.999 and ε = 10⁻⁸ are always PyTorch's defaults. If you need others, add them to `OPTIMIZER_KW` in the exported file ([Export to PyTorch](train/export)).
- **Allowed values.** The learning rate must be above zero, the weight decay from 0 to 1; the server refuses anything else. The network check warns when the rate is above 0.1 or below 0.00001 and offers to set 0.002.
- **Memory.** Adamax keeps two numbers for every weight, m and u. The optimizer's state takes as much room as two more copies of all the weights, as with Adam.
- **Hybrids.** The Hybrids window does not try Adamax by default, but you can tick it in the search's [list of optimizers](window/hybrids#optimizer).
- **If the numbers blow up.** When the loss or a gradient stops being a finite number, training stops with "Training broke down at step N…" and keeps the weights of the step before.
- **The online version.** On the site without a server Adamax is chosen the same way, and the network check runs in the browser. The network is trained by [Google Colab](train/colab), with the same training loop as on the server.

## How it works

At every step PyTorch first works out the gradient of the loss for every weight. Then Adamax updates each weight on its own, in four lines:

> g ← ∇L(θ) + λ · θ

> m ← β₁ · m + (1 − β₁) · g

> u ← max(β₂ · u, |g| + ε)

> θ ← θ − η / (1 − β₁^t) · m / u

What everything means:

- **θ** is one weight of the network (or a bias).
- **∇L(θ)** is the gradient of the loss L with respect to that weight on the current batch.
- **λ** is "Weight decay"; in this app it is 0 by default, and then the first line is just g = ∇L(θ).
- **m** is the momentum, a running average of the gradient. It starts at zero.
- **u** is the "infinity norm": the largest |g| lately. Every step its old value is multiplied by β₂ and is slowly forgotten. It starts at zero.
- **η** is "Learning rate".
- **β₁ = 0.9** is how long the momentum remembers; **β₂ = 0.999** is how slowly the largest gradient is forgotten; **ε = 10⁻⁸** is a tiny addition so that nothing is divided by zero. These are PyTorch's defaults; the app does not change them.
- **t** is the step number: 1, 2, 3, … Dividing by 1 − β₁^t corrects the first steps. The momentum starts at zero and is too small at first; the correction gives it back its proper size.

**The first step.** m = 0.1 · g, u = |g|, and the correction is 1 / (1 − 0.9) = 10. The move is 10 · η · 0.1 · g / |g| = η: exactly the learning rate, against the gradient.

**Why the step is bounded.** m is an average of past gradients, while u is at least as large as each of them, with only a small discount β₂ for age. So |m| / u is at most about 1.01, and with the first-step correction no weight moves more than 1.01 · η. Adam has no such hard bound.

**The numbers for a rare weight.** Say a weight has had no gradient for a long time, so its momentum, Adamax's u and Adam's v have all faded almost to zero. Then a gradient g comes.

- Adamax: m = 0.1 · g, u = |g|. The step is η · 0.1 · g / |g| = 0.1 · η.
- Adam: m = 0.1 · g, the mean square v = 0.001 · g², whose root is ≈ 0.032 · |g|. The step is η · 0.1 / 0.032 ≈ 3.2 · η.

This is the arithmetic of the formulas themselves on later steps, when the first-step corrections are already close to 1.

**What goes to the server.** When you press "Train", the training settings carry `"optimizer": "adamax"`, `"lr"` and, when it is not 0, `"weight_decay"`. The server makes the optimizer like this:

```python
import torch

# the model's parameters, the rate from the field; betas=(0.9, 0.999) and eps=1e-8 are PyTorch's defaults
opt = torch.optim.Adamax(model.parameters(), lr=0.002)
# with weight decay: torch.optim.Adamax(model.parameters(), lr=0.002, weight_decay=0.001)
```

**Export.** In `model.py` the choice is two lines, and the training loop makes the optimizer from them:

```python
LR = 0.002
OPTIMIZER = torch.optim.Adamax
OPTIMIZER_KW = {}          # with weight decay: {'weight_decay': 0.001}
# ...
opt = OPTIMIZER(model.parameters(), lr=LR, **OPTIMIZER_KW)
```

## Examples

### Simple example: MNIST digits {#example-simple}

A small network for handwritten digits. The "auto" connection flattens the 28×28 picture into 784 numbers. The first Linear squeezes them into 128 features, [ReLU](layer/ReLU) adds a non-linearity, and the second Linear gives 10 scores, one per digit. The example opens with Adamax and a rate of 0.002.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 128}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "mnist", "epochs": 3, "lr": 0.002, "batch_size": 64, "optimizer": "adamax"},
  "expect": {"params": 101770, "out": [10], "shapes": {"fc1": [128], "fc2": [10]}}
}
```

The first layer has 784 · 128 + 128 = 100,480 parameters and the second 128 · 10 + 10 = 1,290, so 101,770 in all.

Why Adamax fits here. MNIST pixels are divided by 255, so they lie from 0 to 1, and the pixels near the edges are almost always 0. The gradient of a first-layer weight is its pixel's value times how the loss depends on that neuron's output, so the weights of edge pixels almost always get zero. These are exactly the rare gradients: when an edge pixel does turn out bright, Adamax moves its weights carefully. Train the example, look at the [loss curves](result/curves), then switch the optimizer to [Adam](opt/adam) at 0.001, train again and compare.

### Advanced example: a vocabulary of 2,000 tokens {#example-advanced}

A language model in miniature on the ["Next token"](data/tokens) dataset. A row is 16 token ids that repeat a short pattern, and the network guesses the token that comes next. The vocabulary is large: 2,000 tokens. [Embedding](layer/Embedding) turns every id into a vector of 32 numbers, [GRU](layer/GRU) reads the sequence and gives one state of 64 numbers, and Linear gives 2,000 scores.

```mlc-graph
{
  "nodes": [
    {"id": "tokens", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 2000, "embedding_dim": 32}},
    {"id": "gru", "type": "GRU", "params": {"hidden_size": 64}},
    {"id": "head", "type": "Linear", "params": {"out_features": 2000}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["tokens", "emb"], ["emb", "gru"], ["gru", "head"], ["head", "out"]],
  "train": {"dataset": "tokens", "epochs": 10, "lr": 0.002, "batch_size": 64, "samples": 20000, "optimizer": "adamax"},
  "expect": {"params": 212816, "out": [2000], "shapes": {"emb": [16, 32], "gru": [64], "head": [2000]}}
}
```

The embedding table has 2,000 · 32 = 64,000 parameters, the GRU 18,816 and the head 64 · 2,000 + 2,000 = 130,000: 212,816 in all. There are 20,000 rows: with a vocabulary this size, every token has to come up dozens of times.

Why Adamax fits here:

- Every row of the dataset holds at most four different tokens, so a batch of 64 rows holds at most 256. At least 1,744 of the 2,000 embedding rows get a zero gradient at every step. The row of a given token gets a non-zero gradient only now and then.
- The head is much the same. Its row for a token gets a large gradient when that token is the right answer, and usually a tiny one in every other batch.

These are exactly the weights the numbers in "How it works" are about: after a quiet spell Adam may take a step of about 3 · η, Adamax at most 0.1 · η. See for yourself: train the example with Adamax, then with Adam (at 0.001), and compare the loss curves. How every layer's weights and gradients change from epoch to epoch is shown in [Inside the model](result/inside).
