---
id: opt/rprop
title: Rprop
summary: Looks only at the sign of the gradient: a weight's step grows while the sign stays and shrinks when it flips. It learns from all the rows at once, so the batch is set to the number of training rows.
group: opt
order: 150
keywords: Rprop, resilient propagation, упругое распространение, optimizer, оптимизатор, gradient sign, знак градиента, full batch, полный батч, torch.optim.Rprop
---

## What it is

An optimizer is the rule by which a network changes its weights after every batch, the handful of rows it sees in one step. On a batch the app works out the gradient: for every weight, which way and how fast the loss (the network's error) grows if that weight moves a little. The optimizer moves every weight against its gradient.

Rprop ("resilient propagation") looks only at the sign of the gradient and ignores its size. Every weight has a step of its own. While the gradient's sign stays the same, the weight is clearly going the right way, and its step grows 1.2 times. When the sign flips, the weight has jumped over a minimum, and the step is halved.

Rprop is built for the full batch: every step is worked out on all the training rows at once. Then the gradient's sign is honest. With small batches the sign jumps from batch to batch because of noise, and Rprop takes that noise for jumps over a minimum.

## Why you need it

- **Badly scaled problems.** The size of the gradient does not matter, so weights with tiny and with huge gradients move with the same confidence.
- **Small datasets.** When all the rows fit in one batch, Rprop is fast on small problems.
- **Hardly anything to tune.** The learning rate is only the first step. After that every weight finds the size of its step by itself.

When you don't need it. If there are many rows and training has to go in batches, take [Adam](opt/adam) or SGD with momentum ([Momentum](opt/momentum)). If you need weight decay, Rprop will not do: it has none. All the optimizers are compared in [Optimizer](train/optimizer).

## How to use it

1. In the right panel, open the "Training" section.
2. In the "Schedule" group, click the "Optimizer" field. Rprop is the first one in "All the rows at once"; next to its name is its usual rate, 0.01.
3. Click Rprop. The "Weight decay" field disappears: Rprop has no weight decay.
4. Set "Batch size" to the number of training rows (see below). With 1,000 rows and the usual validation and test shares, that is 700.
5. Press "Train".

The "?" button next to "Optimizer" always opens the topic of the optimizer chosen.

### Batch size (batch_size) {#batch}

For Rprop this is the main setting: the batch has to hold all the training rows.

- The training rows are "Samples" minus the validation and test shares (0.2 and 0.1 by default). For example, 1,000 rows give 700 training rows.
- If the batch is smaller, the network check shows "Rprop or L-BFGS with small batches" before training: "Rprop takes every step on the whole data, but the batch is … of the … training rows". The fixes are "Use one batch of all … rows" and "Switch to Adam (learning rate 0.001)". Trained as it is, the training results show a warning: "Rprop takes every batch for the whole data: with batches of … out of … training rows its steps get noisy…".
- If the batch is larger, training still takes all the rows, and the network check does not warn about it: for Rprop that is the full batch.
- The slider goes up to 2,048; the box takes up to 4,096. More than 4,096 training rows will not fit in one step.
- With the full batch there is one step per epoch, and there are at most 100 epochs. So Rprop takes at most 100 steps in one training run.
- More on the setting itself: [Batch size](train/batch).

### Learning rate (lr) {#lr}

This is η in the formulas below. In Rprop it is only the first step: at the first step every weight moves by exactly η. After that every weight's step grows and shrinks by itself, from 0.000001 to 50. The usual value is 0.01.

- The slider goes from 0.00001 to 1; the box takes any number above zero.
- The network check warns when the rate is above 0.1 or below 0.00001 and offers to set 0.01.
- More on the setting itself: [Learning rate](train/lr).

## Limits

- **It needs the full batch.** With batches smaller than the training rows, noisy signs make the steps chaotic.
- **At most 100 steps per training run** with the full batch (one epoch, one step).
- **No weight decay.** The "Weight decay" field is hidden, and a value the project had is dropped when you choose Rprop.
- **Only the rate can be set.** The rest are PyTorch's defaults: `etas=(0.5, 1.2)`, `step_sizes=(1e-06, 50)`. You can change them in `OPTIMIZER_KW` in the exported file ([Export to PyTorch](train/export)).
- **The steps last one training run.** The optimizer is made anew every time you press "Train". A [checkpoint](train/checkpoints) keeps only the network's weights, so continued training starts every weight from a step of η again.
- **Memory.** Two extra numbers per weight: its step and its last gradient.
- **Hybrids.** The Hybrids window never tries Rprop: optimizers that take all the rows at once turn their steps to noise with batches ([Hybrids](window/hybrids#optimizer)).
- **If the numbers blow up.** Training stops with "Training broke down at step N…" and keeps the weights of the step before.
- **The online version.** On the site without a server Rprop is chosen the same way, and [Google Colab](train/colab) trains the network with the same loop as the server.

## How it works

At every step PyTorch works out the gradient of the loss for every weight. Then Rprop updates each weight on its own. First it compares the sign of the gradient g with the sign of the last gradient p:

> Δ ← Δ · 1.2 if g and p have the same sign

> Δ ← Δ · 0.5 and g ← 0 if the signs differ

> Δ ← min(max(Δ, 10⁻⁶), 50)

Then it moves the weight and remembers the gradient:

> θ ← θ − Δ · sign(g)

> p ← g

What everything means:

- **θ** is one weight of the network (or a bias).
- **g** is the gradient of the loss with respect to that weight on the current batch.
- **p** is that weight's gradient from the step before. It starts at p = 0.
- **Δ** is that weight's own step. It starts at Δ = η.
- **η** is "Learning rate".
- **sign(g)** is the gradient's sign: +1, −1 or 0.
- **1.2 and 0.5** are how many times the step grows and shrinks (`etas` in PyTorch).
- **10⁻⁶ and 50** are the step's limits (`step_sizes` in PyTorch).

If g or p is zero (at the first step and right after a sign flip), the step Δ does not change.

**What happens when the sign flips.** The second line sets g to zero. So the weight stays put at this step, and p becomes zero. At the next step the step size no longer changes, and the weight moves again, only with a step half as big. This way the weight narrows its swings around the minimum: every jump over it halves the step.

**How the step grows.** While the sign holds, the step grows as η · 1.2ᵏ after k steps. At η = 0.01 it is about 0.06 after 10 steps, about 0.95 after 25, and after about 47 it hits 50.

**Why the size does not matter.** A weight moves by Δ whether its gradient is large or tiny. So weights with a gradient of 10⁻⁶ and of 10³ move alike as long as their signs behave alike.

**Why the full batch is needed.** The gradient of a small batch is the gradient over all the rows plus noise. When the true gradient is small, noise easily flips its sign. Rprop takes that for a jump over the minimum, halves the step and skips a move. On the full batch there is no such noise, and a sign flip means a real jump.

**What goes to the server.** When you press "Train", the training settings carry `"optimizer": "rprop"` and `"lr"`. No weight decay is sent. The server makes the optimizer like this:

```python
import torch

# etas=(0.5, 1.2), step_sizes=(1e-06, 50) are PyTorch's defaults
opt = torch.optim.Rprop(model.parameters(), lr=0.01)
```

**Export.** In `model.py`:

```python
LR = 0.01
BATCH_SIZE = 700           # all the training rows
OPTIMIZER = torch.optim.Rprop
OPTIMIZER_KW = {}
# ...
opt = OPTIMIZER(model.parameters(), lr=LR, **OPTIMIZER_KW)
```

## Examples

### Simple example: blobs on all the rows {#example-simple}

The ["Gaussian blobs"](data/blobs) dataset: each of the 4 classes has its own sample point in a space of 8 numbers, and the rows are those points plus noise. The network: a Linear of 16 neurons, [ReLU](layer/ReLU) and a Linear for the 4 classes. A batch of 700 is all the training rows.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [8]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 16}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "blobs", "epochs": 100, "lr": 0.01, "batch_size": 700, "samples": 1000, "optimizer": "rprop"},
  "expect": {"params": 212, "out": [4], "shapes": {"fc1": [16], "fc2": [4]}}
}
```

There are 8 · 16 + 16 = 144 and 16 · 4 + 4 = 68 parameters, 212 in all.

Why Rprop fits here. There is little data: 1,000 rows, 700 of which go to training, and they all fit in one batch. The gradient over all the rows is exact, and its sign does not jitter. 100 epochs are 100 steps, one point on the [loss curve](result/curves) per epoch.

The batch of 700 assumes the usual validation and test shares, 0.2 and 0.1, and the example opens with them. If you change the shares, set the batch to your own number of training rows. Then try a batch of 32: a warning about noisy steps shows up, and the curve changes.

### Advanced example: a deep network of sigmoids {#example-advanced}

The ["Concentric shells"](data/shells) dataset: points on a plane, the class is the number of the ring, 3 rings in all. A network of four Linear layers of 16 neurons, each followed by a [Sigmoid](layer/Sigmoid), and a Linear for the 3 classes.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [2]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 16}},
    {"id": "s1", "type": "Sigmoid", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 16}},
    {"id": "s2", "type": "Sigmoid", "params": {}},
    {"id": "fc3", "type": "Linear", "params": {"out_features": 16}},
    {"id": "s3", "type": "Sigmoid", "params": {}},
    {"id": "fc4", "type": "Linear", "params": {"out_features": 16}},
    {"id": "s4", "type": "Sigmoid", "params": {}},
    {"id": "fc5", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "s1"], ["s1", "fc2"], ["fc2", "s2"], ["s2", "fc3"], ["fc3", "s3"], ["s3", "fc4"], ["fc4", "s4"], ["s4", "fc5"], ["fc5", "out"]],
  "train": {"dataset": "shells", "epochs": 100, "lr": 0.01, "batch_size": 700, "samples": 1000, "optimizer": "rprop"},
  "expect": {"params": 915, "out": [3], "shapes": {"fc1": [16], "fc4": [16], "fc5": [3]}}
}
```

The first layer has 2 · 16 + 16 = 48 parameters, each of the three middle ones 16 · 16 + 16 = 272, the last 16 · 3 + 3 = 51: 915 in all.

Why Rprop fits here:

- Sigmoids damp the gradient. On the way back every sigmoid multiplies the gradient by its derivative, which is at most 0.25. Through four sigmoids that factor is at most 0.25⁴ ≈ 0.004. So the first layers' gradients are usually much smaller than the last ones', and [SGD](opt/sgd) barely moves them.
- Rprop does not look at the gradient's size. The first layer's step grows just like the last one's, as long as the gradient's sign holds.
- The border between the rings is curved, there is little data, and all 700 training rows fit in one batch.

After training, open the [Inside the model](result/inside) window, the "Weights" tab. It shows the typical gradient of every layer by epoch on a log scale, and you can see how much smaller it is at the input than at the output. For comparison, train the same network with SGD at 0.01 and the same batch.
