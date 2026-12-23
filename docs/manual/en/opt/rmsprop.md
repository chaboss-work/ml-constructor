---
id: opt/rmsprop
title: RMSprop
summary: Divides each weight's step by the root of a running average of its squared gradient: big gradients get small steps, small ones bigger. The classic for recurrent networks.
group: opt
order: 100
keywords: RMSprop, root mean square, optimizer, оптимизатор, adaptive step, адаптивный шаг, torch.optim.RMSprop, RNN, LSTM, recurrent networks
---

## What it is

An optimizer is the rule by which a network changes its weights after every batch, the handful of rows it sees in one step. On a batch the app works out the gradient: for every weight, which way and how fast the loss (the network's error) grows if that weight moves a little. Plain [SGD](opt/sgd) moves every weight against its gradient with one and the same factor, the learning rate.

RMSprop watches every weight separately. It remembers how big that weight's gradient usually is: a running average of the squared gradient. The step is divided by the root of that average. A weight whose gradient is always large gets small steps; a weight with a small gradient gets bigger ones. In the end all the weights move by steps of roughly one size.

The name comes from "root mean square".

## Why you need it

- **Recurrent networks.** In [LSTM](layer/LSTM), [GRU](layer/GRU) and [RNN](layer/RNN) the same weights work at every step of reading a sequence, and their gradient adds up the contributions of all the steps. Its size can swing a lot, and RMSprop evens the steps out. For such networks it is the classic choice.
- **Noisy objectives.** With small batches or noisy data the gradients jump about. RMSprop divides the step by the typical gradient size over roughly the last 100 steps, so the steps stay even.
- **A task that changes.** Old gradients are forgotten, so RMSprop adapts quickly when what the network sees changes.
- **Light.** It keeps one number per weight, half as much as Adam.

When you don't need it. [Adam](opt/adam) is RMSprop plus momentum plus a correction of the first steps. It is usually easier: it depends less on the learning rate and does not take overly large first steps. For embeddings and rare features there are [Adagrad](opt/adagrad) and [Adamax](opt/adamax). All the optimizers are compared in [Optimizer](train/optimizer).

## How to use it

1. In the right panel, open the "Training" section.
2. In the "Schedule" group, click the "Optimizer" field. RMSprop is the first one in "Adaptive steps". Next to its name is the rate it usually starts well with: 0.001.
3. Click RMSprop. The weight decay goes back to its own default, 0; the learning rate does not change.
4. **Set "Learning rate" to 0.001 yourself.** The "Set 0.001" hint appears only when the current rate is more than ten times off. The editor's default 0.01 is exactly ten times higher, so no hint comes up, and at 0.01 RMSprop's first steps are very large (see "How it works").
5. Press "Train".

The "?" button next to "Optimizer" always opens the topic of the optimizer chosen.

### Learning rate (lr) {#lr}

This is η in the formulas below. The usual start is 0.001. RMSprop is more sensitive to it than Adam.

- The slider goes from 0.00001 to 1; the box takes any number above zero.
- While a weight's gradient behaves steadily, each step moves it by about η. The first steps are larger, up to 10 · η.
- If the loss leaps up at the start or training breaks down, lower the rate 3 to 10 times. If the loss falls too slowly, try 0.002 to 0.003.
- More on the setting itself: [Learning rate](train/lr).

### Weight decay (weight_decay) {#weight_decay}

0 by default, which means off. The buttons offer 0, 0.0001, 0.001, 0.01, 0.05 and 0.1.

In RMSprop the decay is mixed into the gradient: λ · θ is added to it, and then everything is divided by √v. So for weights with large gradients the decay is hardly felt. More in [Weight decay](train/weight-decay).

## Limits

- **Only two numbers can be set.** The app hands the optimizer the learning rate and the weight decay. The rest are PyTorch's defaults: α = 0.99, ε = 10⁻⁸, no momentum (`momentum=0`), the "centered" variant off (`centered=False`). To switch momentum or centering on, add them to `OPTIMIZER_KW` in the exported file ([Export to PyTorch](train/export)).
- **No first-step correction.** The mean square starts at zero and is too small at first, so the first steps are larger than η: the first one ten times, the tenth about 3.2 times.
- **Allowed values.** The learning rate must be above zero, the weight decay from 0 to 1. The network check warns when the rate is above 0.1 or below 0.00001 and offers to set 0.001.
- **Memory.** One extra number per weight: the state takes as much room as one copy of the weights.
- **Hybrids.** RMSprop is one of the eight optimizers the Hybrids window tries by default ([the search's optimizers](window/hybrids#optimizer)).
- **If the numbers blow up.** When the loss or a gradient stops being a finite number, training stops with "Training broke down at step N…" and keeps the weights of the step before. Lower the learning rate then.
- **The online version.** On the site without a server RMSprop is chosen the same way, and [Google Colab](train/colab) trains the network with the same loop as the server.

## How it works

At every step PyTorch works out the gradient of the loss for every weight. Then RMSprop updates each weight on its own:

> g ← ∇L(θ) + λ · θ

> v ← α · v + (1 − α) · g²

> θ ← θ − η · g / (√v + ε)

What everything means:

- **θ** is one weight of the network (or a bias).
- **∇L(θ)** is the gradient of the loss L with respect to that weight on the current batch.
- **λ** is "Weight decay"; 0 by default, and then g = ∇L(θ).
- **v** is the running average of that weight's squared gradient. It starts at v = 0.
- **α = 0.99** is how fast old gradients are forgotten: the average remembers roughly the last 1 / (1 − α) = 100 steps.
- **η** is "Learning rate".
- **ε = 10⁻⁸** is a tiny addition so that nothing is divided by zero.

α and ε are PyTorch's defaults; the app does not change them.

**Why the steps even out.** If a weight's gradient is always about the same size G, then v is close to G², √v is close to G, and the move is close to η, whatever G is: 0.001 or 100. So the weights of different layers, whose gradients may differ a thousand times, move by steps of the same order.

**The first steps.** Say a weight gets the same gradient every time. After t steps v = (1 − 0.99^t) · g², and the move is η divided by √(1 − 0.99^t):

| Step t | How far the weight moves |
|---|---|
| 1 | 10 · η |
| 10 | ≈ 3.2 · η |
| 100 | ≈ 1.26 · η |
| 500 | ≈ 1.003 · η |

With the editor's default η = 0.01 the first step moves every weight by 0.1. That is on the scale of the starting weights themselves: in a [Linear](layer/Linear) layer with 100 inputs they are at most 0.1 in size. That is why RMSprop's usual rate is 0.001. [Adam](opt/adam) solves the same problem with its first-step correction.

**What goes to the server.** When you press "Train", the training settings carry `"optimizer": "rmsprop"`, `"lr"` and, when it is not 0, `"weight_decay"`. The server makes the optimizer like this:

```python
import torch

# alpha=0.99, eps=1e-8, momentum=0, centered=False are PyTorch's defaults
opt = torch.optim.RMSprop(model.parameters(), lr=0.001)
```

**Export.** In `model.py`:

```python
LR = 0.001
OPTIMIZER = torch.optim.RMSprop
OPTIMIZER_KW = {}          # with weight decay: {'weight_decay': 0.0001}
# ...
opt = OPTIMIZER(model.parameters(), lr=LR, **OPTIMIZER_KW)
```

## Examples

### Simple example: shells on small batches {#example-simple}

The ["Concentric shells"](data/shells) dataset: points on a plane, and a point's class is the number of the ring it lies on. The border between classes is a circle, which no straight line can draw, so hidden layers are needed. The network: two Linear layers of 32 neurons with [Tanh](layer/Tanh), and a Linear for 4 classes. The batch is small, 16 rows, so the gradients are noisy.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [2]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 32}},
    {"id": "act1", "type": "Tanh", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 32}},
    {"id": "act2", "type": "Tanh", "params": {}},
    {"id": "fc3", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "act1"], ["act1", "fc2"], ["fc2", "act2"], ["act2", "fc3"], ["fc3", "out"]],
  "train": {"dataset": "shells", "epochs": 20, "lr": 0.001, "batch_size": 16, "samples": 2000, "optimizer": "rmsprop"},
  "expect": {"params": 1284, "out": [4], "shapes": {"fc1": [32], "fc2": [32], "fc3": [4]}}
}
```

It has 96 + 1,056 + 132 = 1,284 parameters. Why RMSprop fits here: on a batch of 16 points every weight's gradient depends a lot on which points happened to come up. RMSprop divides the step by the typical gradient size over the last ~100 steps, so a single unlucky batch does not carry the weights too far. Train the example, then set the rate to 0.01 and train again. Compare the start of the [loss curves](result/curves): it shows how the learning rate shapes the large first steps from the table above.

### Advanced example: an LSTM guesses the next token {#example-advanced}

The ["Next token"](data/tokens) dataset: a row is 16 token ids that repeat a short pattern, and the network names the next one. [Embedding](layer/Embedding) turns every id into a vector of 16 numbers. [LSTM](layer/LSTM) reads them one by one and gives its last state of 64 numbers. Linear turns that into 32 scores, one per token of the vocabulary.

```mlc-graph
{
  "nodes": [
    {"id": "tokens", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 32, "embedding_dim": 16}},
    {"id": "lstm", "type": "LSTM", "params": {"hidden_size": 64}},
    {"id": "head", "type": "Linear", "params": {"out_features": 32}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["tokens", "emb"], ["emb", "lstm"], ["lstm", "head"], ["head", "out"]],
  "train": {"dataset": "tokens", "epochs": 15, "lr": 0.001, "batch_size": 32, "samples": 4000, "optimizer": "rmsprop"},
  "expect": {"params": 23584, "out": [32], "shapes": {"emb": [16, 16], "lstm": [64], "head": [32]}}
}
```

The table has 32 · 16 = 512 parameters, the LSTM 20,992 and the head 64 · 32 + 32 = 2,080: 23,584 in all.

Why RMSprop fits here:

- The LSTM's weights work at all 16 reading steps, and their gradient adds up 16 contributions. The gradients of the recurrent weights and of the head may differ in size many times over. RMSprop divides every weight's step by that weight's own typical gradient, so all parts of the network learn at a comparable pace.
- If the gradient grows in some batch, the average v grows too, and the step stays moderate.

Where to look: the "Weights" tab of [Inside the model](result/inside) shows every layer's typical gradient epoch by epoch, so you can see how far the layers' gradients differ. If the loss jumps about at the start with RMSprop, lower the rate to 0.0005 or switch to [Adam](opt/adam), which has the first-step correction.
