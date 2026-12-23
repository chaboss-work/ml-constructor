---
id: opt/lbfgs
title: L-BFGS
summary: A quasi-Newton method: it estimates the loss's curvature from its recent steps and takes Newton-like steps, working out the loss several times per step. It learns from all the rows at once.
group: opt
order: 160
keywords: L-BFGS, LBFGS, BFGS, quasi-Newton, квазиньютоновский метод, optimizer, оптимизатор, line search, поиск шага, Wolfe conditions, условия Вольфе, full batch, полный батч, torch.optim.LBFGS
---

## What it is

An optimizer is the rule by which a network changes its weights after every batch, the handful of rows it sees in one step. On a batch the app works out the gradient: for every weight, which way and how fast the loss (the network's error) grows if that weight moves a little. The optimizer moves every weight against its gradient.

L-BFGS ("limited-memory BFGS"; BFGS stands for the initials of the method's authors) comes from classic optimization. The gradient only says which way the loss grows. L-BFGS also estimates how sharply the loss bends, that is, its curvature. To do so it looks at how the gradient changed over the last steps. Where the loss bends sharply the step is short, where it bends gently the step is long. This approximates Newton's method, but without a huge table of curvature: L-BFGS keeps only the last 10 pairs of "how the weights moved, how the gradient changed".

One L-BFGS step is up to 10 iterations, and at each one it finds the length of the step by working out the loss again on the same batch. So the loss has to come out the same every time: the batch is all the training rows, and the network has no [Dropout](layer/Dropout).

## Why you need it

- **Smooth small problems.** A regression on a small table, fitting a curve, a small network on teaching data: on such problems L-BFGS converges in very few steps.
- **It takes curvature into account.** The gradient is divided by the estimated curvature, so directions in which the loss changes gently get long steps and steep ones get short steps.
- **Hardly anything to tune.** The learning rate is only the first trial length of a step. After that the line search finds the length by itself.

When you don't need it. If there are many rows and training has to go in batches, if the network has Dropout, or if you need weight decay, take [Adam](opt/adam) or [AdamW](opt/adamw). L-BFGS cannot train a generative network at all. All the optimizers are compared in [Optimizer](train/optimizer).

## How to use it

1. In the right panel, open the "Training" section.
2. In the "Schedule" group, click the "Optimizer" field. L-BFGS is the second one in "All the rows at once"; next to its name is its usual rate, 1.
3. Click L-BFGS. The "Weight decay" field disappears: L-BFGS has no weight decay.
4. Under the field you see "It usually starts well at a learning rate of 1." and a "Set 1" button. Press it.
5. Set "Batch size" to the number of training rows (see below). With 1,000 rows and the usual validation and test shares, that is 700.
6. If the network has Dropout, switch it off: select the layer and press "Switch off" (Ctrl+B), or delete it.
7. Press "Train".

The "?" button next to "Optimizer" always opens the topic of the optimizer chosen.

### Batch size (batch_size) {#batch}

The batch has to hold all the training rows.

- The training rows are "Samples" minus the validation and test shares (0.2 and 0.1 by default). For example, 1,000 rows give 700 training rows.
- Why the full batch. L-BFGS estimates the curvature from how the gradient changed between neighbouring points. If the gradients come from different batches, their difference is mostly noise, and the curvature estimate is spoiled.
- If the batch is smaller, the network check shows "Rprop or L-BFGS with small batches" before training: "L-BFGS takes every step on the whole data, but the batch is … of the … training rows". The fixes are "Use one batch of all … rows" and "Switch to Adam (learning rate 0.001)". Trained as it is, the training results show a warning: "L-BFGS takes every batch for the whole data: with batches of … out of … training rows its steps get noisy…".
- If the batch is larger, training still takes all the rows, and the network check does not warn about it: for L-BFGS that is the full batch.
- The box takes up to 4,096. With the full batch there is one step per epoch, and there are at most 100 epochs: at most 100 steps per training run, that is up to 1,000 iterations.
- More on the setting itself: [Batch size](train/batch).

### Learning rate (lr) {#lr}

This is η in the formulas below. In L-BFGS it is the first trial length of the step at every iteration (at the very first iteration of training, η · min(1, 1 / Σ|g|)). The line search lengthens or shortens it by itself. The usual value is 1.

- The slider goes up to exactly 1; the box takes any number above zero.
- The network check warns when the rate is above 10 or below 0.00001 and offers to set 1.
- More on the setting itself: [Learning rate](train/lr).

## Limits

- **It needs the full batch.** With batches smaller than the training rows its steps get noisy.
- **The loss must be the same at every evaluation.** Dropout switches off different neurons at every evaluation, so the loss comes out different. The network check warns about it: "L-BFGS with Dropout" — "L-BFGS measures the loss several times per step, but the dropout in “…” switches off different numbers every time". The fixes are "Turn the dropout off in “…”" (it sets its p or dropout setting to 0) and "Switch to Adam (learning rate 0.001)". Training still runs, but the line search is thrown off.
- **No generative networks.** A generative network takes fresh noise at every evaluation, so the network check and training refuse: "L-BFGS evaluates the loss several times per step and needs the same loss every time, but a generative network draws new noise at every evaluation: choose another optimizer, e.g. AdamW". The "Train with AdamW" button switches the optimizer.
- **No weight decay.** The "Weight decay" field is hidden, and a value the project had is dropped when you choose L-BFGS.
- **Only the rate can be set.** The app sets `max_iter=10`, `history_size=10` and `line_search_fn="strong_wolfe"`; the rest are PyTorch's defaults: `max_eval=12`, `tolerance_grad=1e-07`, `tolerance_change=1e-09`. You can change them in `OPTIMIZER_KW` in the exported file ([Export to PyTorch](train/export)).
- **A step is costly.** Every evaluation of the loss is a forward and a backward pass over the whole batch. A new iteration starts only while there have been fewer than 12 evaluations, but the line search within one iteration can evaluate the loss up to 25 times. After the step the app makes one more forward pass to check the result.
- **Memory.** The history is 10 pairs of vectors the size of the whole network, about 20 copies of the weights. For a network of a million parameters that is about 80 MB.
- **The history lasts one training run.** A [checkpoint](train/checkpoints) keeps only the network's weights, so continued training builds up the history from scratch.
- **Protection from a broken step.** A loss that is no longer a number counts as infinite inside the line search, so the search steps back. If after the step the weights or the loss are still not numbers, the app puts the weights back as they were before the step and stops training with "Training broke down at step N…".
- **Hybrids.** The Hybrids window never tries L-BFGS: optimizers that take all the rows at once turn their steps to noise with batches ([Hybrids](window/hybrids#optimizer)).
- **Export.** The exported file also calls `opt.step(closure)` and works out the loss again, but it has no protection from a broken step.
- **The online version.** On the site without a server L-BFGS is chosen the same way, and [Google Colab](train/colab) trains the network with the same loop as the server.

## How it works

Let θ be all the network's weights laid out in one long vector, and g the gradient of the loss with respect to them on the batch. One L-BFGS iteration:

> d ← −H · g

> θ ← θ + τ · d

The line search picks the length τ: it works out the loss at θ + τ · d again and again until both Wolfe conditions hold:

> L(θ + τ · d) ≤ L(θ) + c₁ · τ · gᵀd

> |g′ᵀd| ≤ c₂ · |gᵀd|

After the iteration L-BFGS remembers a new pair:

> s ← τ · d, y ← g′ − g

What everything means:

- **d** is the direction of the step.
- **H** is the estimate of the inverse curvature: what to divide the gradient by. It is never stored whole: L-BFGS applies it to g using the last 10 pairs (s, y). At the start H = 1, so the first direction is just −g.
- **τ** is the length of the step. The first trial is η.
- **L(θ)** is the loss at the weights θ.
- **gᵀd** is how fast the loss changes when you go along d. If d leads downhill, this number is negative.
- **g′** is the gradient at the new point θ + τ · d.
- **c₁ = 10⁻⁴**, the first condition: the loss dropped by at least a small share of what the slope promised.
- **c₂ = 0.9**, the second condition: the slope at the new point is at least a little gentler, so the step is not too short.
- **s** is how the weights moved, **y** how the gradient changed. A pair is kept only if yᵀs > 10⁻¹⁰, and the last 10 pairs are kept.

Within one step the iterations go on until one of these happens: 10 iterations; 12 evaluations of the loss; the largest gradient in absolute value is at most 10⁻⁷; the weights or the loss change by less than 10⁻⁹. The history of pairs carries over from step to step.

**An example with one weight.** Say the loss is L(θ) = 2 · θ² and the weight is θ = 3. Then g = 4 · θ = 12, and the curvature (the second derivative) is 4.

1. The very first iteration: H = 1, d = −12, trial length τ = η · min(1, 1 / 12) = 1 / 12. The new weight is θ = 3 − 1 = 2, the new gradient 8. Both conditions hold: the loss fell from 18 to 8, and the slope got gentler (8 against 12).
2. The new pair: s = −1, y = 8 − 12 = −4. The estimate H = yᵀs / yᵀy = 4 / 16 = 0.25. That is exactly 1 / 4, one divided by the curvature.
3. The second iteration: d = −0.25 · 8 = −2, τ = 1. The weight θ = 2 − 2 = 0. This is the minimum, and the gradient there is zero.
4. The gradient at zero is below 10⁻⁷, so after the second iteration the step ends.

Plain gradient descent at the same rate of 1 would jump from 3 to 3 − 12 = −9, then to 27, to −81, swinging ever wider. L-BFGS learnt the curvature in two iterations and arrived at the minimum.

**What goes to the server.** When you press "Train", the training settings carry `"optimizer": "lbfgs"` and `"lr"`. No weight decay is sent. The server makes the optimizer like this:

```python
import torch

opt = torch.optim.LBFGS(model.parameters(), lr=1.0,
                        max_iter=10, history_size=10, line_search_fn="strong_wolfe")
```

The server takes the step with a closure: the loss already worked out serves as the first value, and for every further evaluation the network runs the same batch again.

**Export.** In `model.py`:

```python
LR = 1.0
BATCH_SIZE = 700           # all the training rows
OPTIMIZER = torch.optim.LBFGS
OPTIMIZER_KW = {'max_iter': 10, 'history_size': 10, 'line_search_fn': 'strong_wolfe'}
# ...
opt = OPTIMIZER(model.parameters(), lr=LR, **OPTIMIZER_KW)
# ...
            def closure(idx=idx):
                opt.zero_grad()
                loss = loss_fn(*_fit(model(X[idx]), y[idx]))
                loss.backward()
                return loss

            loss = opt.step(closure)
```

## Examples

### Simple example: logistic regression on blobs {#example-simple}

The ["Gaussian blobs"](data/blobs) dataset: each of the 4 classes has its own sample point in a space of 8 numbers, and the rows are those points plus noise. The network is a single [Linear](layer/Linear) with 4 outputs, that is, logistic regression. A batch of 700 is all the training rows.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [8]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc"], ["fc", "out"]],
  "train": {"dataset": "blobs", "epochs": 20, "lr": 1, "batch_size": 700, "samples": 1000, "optimizer": "lbfgs"},
  "expect": {"params": 36, "out": [4], "shapes": {"fc": [4]}}
}
```

There are 8 · 4 + 4 = 36 parameters.

Why L-BFGS fits here. This is a classic problem for it: the model is small, the loss is smooth and convex, all the rows fit in one batch, and the network has nothing random in it. So the loss is the same at every evaluation. 20 epochs are 20 steps and up to 200 iterations, with one point per step on the [loss curve](result/curves).

The batch of 700 assumes the usual validation and test shares, 0.2 and 0.1, and the example opens with them. If you change the shares, set the batch to your own number of training rows.

### Advanced example: rings and a smooth network {#example-advanced}

The ["Concentric shells"](data/shells) dataset: points on a plane, the class is the number of the ring, 3 rings in all. The network: two Linear layers of 32 neurons, each followed by [Tanh](layer/Tanh), and a Linear for the 3 classes.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [2]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 32}},
    {"id": "t1", "type": "Tanh", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 32}},
    {"id": "t2", "type": "Tanh", "params": {}},
    {"id": "fc3", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "t1"], ["t1", "fc2"], ["fc2", "t2"], ["t2", "fc3"], ["fc3", "out"]],
  "train": {"dataset": "shells", "epochs": 50, "lr": 1, "batch_size": 700, "samples": 1000, "optimizer": "lbfgs"},
  "expect": {"params": 1251, "out": [3], "shapes": {"fc1": [32], "fc2": [32], "fc3": [3]}}
}
```

There are 2 · 32 + 32 = 96, 32 · 32 + 32 = 1,056 and 32 · 3 + 3 = 99 parameters, 1,251 in all.

Why L-BFGS fits here:

- The border between the rings is curved, so a nonlinear network is needed. Tanh is a smooth function, so the loss is smooth too, and estimating the curvature makes sense.
- The network has no Dropout and nothing else random: every evaluation of the loss on the same batch gives the same number, and the line search works honestly.
- The network is small (1,251 parameters), and the L-BFGS history, about 20 copies of the weights, takes next to nothing.

Try it yourself. Add a Dropout layer between fc2 and t2 and train again: there is no separate warning about it, but every evaluation of the loss now comes out different. Then switch Dropout off (Ctrl+B) and compare the curves. To compare with batches, set a batch of 32: the results show a warning about noisy steps.
