---
id: opt/asgd
title: ASGD
summary: SGD that also keeps an average of the weights over time (Polyak averaging). In this app the averaging starts only after a million steps, and the current weights are what is trained and checked.
group: opt
order: 140
keywords: ASGD, averaged SGD, усреднённый SGD, Polyak averaging, усреднение Поляка, optimizer, оптимизатор, torch.optim.ASGD, convex, выпуклая задача, linear model
---

## What it is

An optimizer is the rule by which a network changes its weights after every batch, the handful of rows it sees in one step. On a batch the app works out the gradient: for every weight, which way and how fast the loss (the network's error) grows if that weight moves a little. The optimizer moves every weight against its gradient.

ASGD ("averaged SGD") steps like plain [SGD](opt/sgd): it moves a weight against the gradient by the learning rate. On top of that it keeps the weights' average over time beside them. This is Polyak averaging.

Why an average. Towards the end of training, SGD with small batches does not settle at the bottom of the loss's valley but jumps about around it: every batch pulls the weights a little its own way. The average of those jumps can lie closer to the bottom than the last point. So averaged weights are less noisy and can do better on new data than the last ones.

The main thing about this app. By default PyTorch starts averaging only after a million steps, and the app trains and checks the current weights, not the average. So in the app ASGD works almost like SGD with a constant rate. The advanced example shows how to get the averaged weights.

## Why you need it

- **Convex problems.** Linear models (logistic regression, a linear classifier) have one valley with no false minima, and towards the end the weights circle around its bottom. Averaging was made for problems like these.
- **Noisy SGD runs.** Small batches make noisy steps, and the average of the weights smooths that noise.

When you don't need it. For deep networks [Momentum](opt/momentum), [Adam](opt/adam) or [AdamW](opt/adamw) are the usual picks. If you just want SGD, take [SGD](opt/sgd): in the app ASGD hardly differs from it. All the optimizers are compared in [Optimizer](train/optimizer).

## How to use it

1. In the right panel, open the "Training" section.
2. In the "Schedule" group, click the "Optimizer" field. ASGD is the fourth one in "SGD and momentum"; next to its name is its usual rate, 0.01.
3. Click ASGD. The weight decay goes back to its own default, 0; the learning rate does not change.
4. Check "Learning rate". If you have not touched it, it says 0.01, the usual value for ASGD.
5. Press "Train".

The "?" button next to "Optimizer" always opens the topic of the optimizer chosen.

### Learning rate (lr) {#lr}

This is η in the formulas below. As in SGD, it is the plain size of the step: a weight moves by η times its gradient. The usual start is 0.01.

- The slider goes from 0.00001 to 1; the box takes any number above zero.
- ASGD itself lowers the rate very slowly: at 0.01, by less than 1% over 10,000 steps and by about 7% over 100,000.
- If the loss jumps about or grows, lower the rate 3 to 10 times.
- The network check warns when the rate is above 0.1 or below 0.00001 and offers to set 0.01.
- More on the setting itself: [Learning rate](train/lr).

### Weight decay (weight_decay) {#weight_decay}

0 by default, which means off. The buttons offer 0, 0.0001, 0.001, 0.01, 0.05 and 0.1.

The decay is mixed into the gradient: λ · θ is added to it. Besides that, ASGD has a built-in decay of its own, κ = 10⁻⁴, which is always on: it shrinks a weight by κ · η of its size every step (one millionth at a rate of 0.01). More in [Weight decay](train/weight-decay).

## Limits

- **The app does not use the average.** PyTorch starts averaging after step t₀ = 1,000,000. Even while it averages, the average is kept in the optimizer's state beside the weights. The app trains, checks and saves the current weights.
- **Only two numbers can be set.** The app hands over the learning rate and the weight decay. The rest are PyTorch's defaults: `lambd=1e-4`, `alpha=0.75`, `t0=1e6`. You can change them in `OPTIMIZER_KW` in the exported file ([Export to PyTorch](train/export)).
- **The average lasts one training run.** A [checkpoint](train/checkpoints) keeps only the network's weights, not ASGD's average.
- **Allowed values.** The learning rate must be above zero, the weight decay from 0 to 1.
- **Memory.** One copy of the weights for the average.
- **Hybrids.** The Hybrids window does not try ASGD by default, but you can tick it in the search's [list of optimizers](window/hybrids#optimizer).
- **If the numbers blow up.** Training stops with "Training broke down at step N…" and keeps the weights of the step before.
- **The online version.** On the site without a server ASGD is chosen the same way, and [Google Colab](train/colab) trains the network with the same loop as the server. The site has no "Export .py" button; the full version does.

## How it works

At every step t PyTorch works out the gradient of the loss for every weight. Then ASGD updates each weight and its average:

> g ← ∇L(θ) + λ · θ

> θ ← θ · (1 − κ · ηₜ) − ηₜ · g

> a ← a + μₜ · (θ − a)

After the step, the rate and the share of the new value in the average are worked out for the next one:

> ηₜ₊₁ = η / (1 + κ · η · t)^0.75

> μₜ₊₁ = 1 / max(1, t − t₀)

What everything means:

- **θ** is one weight of the network (or a bias).
- **∇L(θ)** is the gradient of the loss L with respect to that weight on the current batch.
- **λ** is "Weight decay"; 0 by default, and then g = ∇L(θ).
- **η** is "Learning rate"; **ηₜ** is the rate at step t. At the first step ηₜ = η.
- **κ = 10⁻⁴** is ASGD's built-in decay (`lambd` in PyTorch). It also lowers the rate, slowly.
- **0.75** is how fast the rate is lowered (`alpha` in PyTorch).
- **a** is the weight's average over time (`ax` in PyTorch). It starts at a = 0.
- **μₜ** is the share with which the new value enters the average. At the first step μ = 1.
- **t₀ = 1,000,000** is the step after which averaging starts (`t0` in PyTorch).

**As long as t is at most t₀ + 2**, μ = 1, and the third line just copies the current weight: a = θ. **After that** μ = 1 / (t − 1 − t₀), and a becomes the plain average of all the weight's values from step t₀ + 2 on.

**What this means in practice.** At a rate of 0.01, κ · η = 10⁻⁶. Over 10,000 steps ηₜ drops by less than 1%, the built-in decay shrinks the weights by about 1%, and all that time a equals θ. Reaching t₀ takes a million steps, while the examples below have about 1,800 and 4,400. So here ASGD steps almost like [SGD](opt/sgd) at the same rate.

**What goes to the server.** When you press "Train", the training settings carry `"optimizer": "asgd"`, `"lr"` and, when it is not 0, `"weight_decay"`. The server makes the optimizer like this:

```python
import torch

# lambd=1e-4, alpha=0.75, t0=1e6 are PyTorch's defaults
opt = torch.optim.ASGD(model.parameters(), lr=0.01)
```

**Export.** In `model.py`:

```python
LR = 0.01
OPTIMIZER = torch.optim.ASGD
OPTIMIZER_KW = {}          # with weight decay: {'weight_decay': 0.0001}
# ...
opt = OPTIMIZER(model.parameters(), lr=LR, **OPTIMIZER_KW)
```

## Examples

### Simple example: a linear classifier of blobs {#example-simple}

The ["Gaussian blobs"](data/blobs) dataset: each of the 4 classes has its own sample point in a space of 8 numbers, and the rows are those points plus noise. The network is a single [Linear](layer/Linear) with 4 outputs, that is, logistic regression.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [8]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc"], ["fc", "out"]],
  "train": {"dataset": "blobs", "epochs": 20, "lr": 0.01, "batch_size": 8, "samples": 1000, "optimizer": "asgd"},
  "expect": {"params": 36, "out": [4], "shapes": {"fc": [4]}}
}
```

There are 8 · 4 + 4 = 36 parameters.

Why ASGD fits here:

- The problem is convex. A linear model with a cross-entropy loss has one valley with no false minima: the very problem ASGD was made for.
- A batch of 8 rows makes the steps noisy, and towards the end the weights jump about around the bottom. That is the noise averaging smooths.

What to expect in the app. With the usual validation and test shares, 1,000 rows give 700 training rows, 88 steps an epoch, 1,760 steps over 20 epochs. Averaging (after a million steps) is never reached, and the [loss curves](result/curves) come out almost the same as with [SGD](opt/sgd) at 0.01. See for yourself: train the example, switch to SGD and train again.

### Advanced example: the averaged weights in the export {#example-advanced}

A linear classifier of handwritten digits: the "auto" connection flattens the 28×28 picture into 784 numbers, and a single Linear gives 10 scores. This is a convex problem too, only bigger.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "epochs": 10, "lr": 0.01, "batch_size": 32, "samples": 20000, "optimizer": "asgd"},
  "expect": {"params": 7850, "out": [10], "shapes": {"fc": [10]}}
}
```

There are 784 · 10 + 10 = 7,850 parameters. Of 20,000 rows, with the usual shares, about 14,000 go to training: roughly 440 steps an epoch and about 4,400 over 10 epochs.

Why ASGD fits here. The problem is convex, and a batch of 32 pictures makes noisy steps. For the average of the weights to really work, switch it on in the exported file:

1. Train the example in the app: that is your result without averaging.
2. In the full version, press "Export .py" and open `model.py`.
3. Set `OPTIMIZER_KW = {'t0': 2000}`: average the weights after step 2,000, that is over roughly the last 2,400 steps.
4. In the `main()` function, right after the `for epoch in range(EPOCHS):` loop and before the `if len(yt):` line, insert with the same indent:

```python
    with torch.no_grad():  # swap the weights for their average after step t0
        for p in model.parameters():
            if "ax" in opt.state[p]:
                p.copy_(opt.state[p]["ax"])
```

5. Run `python model.py`. The final test and the saved `model.pt` are now on the averaged weights.

Compare the final test with what the app showed. Whether the average beats the last weights or not depends on the problem and the rate; this experiment shows whether it pays off here.
