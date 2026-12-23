---
id: opt/adadelta
title: Adadelta
summary: Adagrad without ever-shrinking steps: keeps running averages of the squared gradients and of the weight changes themselves and finds the step's scale by itself. A learning rate of 1 usually works untuned.
group: opt
order: 120
keywords: Adadelta, optimizer, оптимизатор, adaptive step, адаптивный шаг, torch.optim.Adadelta, no learning rate tuning, без подбора скорости
---

## What it is

An optimizer is the rule by which a network changes its weights after every batch, the handful of rows it sees in one step. On a batch the app works out the gradient: for every weight, which way and how fast the loss (the network's error) grows if that weight moves a little. The optimizer moves every weight against its gradient.

Adadelta was made as a fix for [Adagrad](opt/adagrad). Adagrad keeps its sum of squared gradients forever, and its steps all but vanish over time. Instead of an everlasting sum Adadelta keeps a running average that forgets the old, so its steps do not die out.

The second difference matters more. Adadelta remembers not only what the gradients were, but also how far the weights themselves moved lately. It takes the size of the next step from that history. So the optimizer finds the scale of the step for every weight by itself, and the learning rate hardly needs tuning: it is usually left at 1.

## Why you need it

- **You'd rather not hunt for a learning rate.** A value of 1 usually works, and Adadelta finds the step's scale by itself.
- **The steps do not die out.** Unlike Adagrad, Adadelta does not stop in long training.
- **Weights on different scales.** Every weight has its own step size, so layers with very different gradients, such as convolutions and fully connected layers, learn together without hand tuning.
- **Old recipes.** Early RNN and MLP recipes that were trained with Adadelta can be repeated with the same optimizer.

When you don't need it. Adadelta is usually slower than [Adam](opt/adam), especially at the start: its first steps are very small. For a quick start, take Adam or [AdamW](opt/adamw). All the optimizers are compared in [Optimizer](train/optimizer).

## How to use it

1. In the right panel, open the "Training" section.
2. In the "Schedule" group, click the "Optimizer" field. Adadelta is the third one in "Adaptive steps"; next to its name is its usual rate, 1.
3. Click Adadelta. The weight decay goes back to its own default, 0; the learning rate does not change.
4. Under the field you see "It usually starts well at a learning rate of 1." and a "Set 1" button. Press it: the editor's default of 0.01 is 100 times too small for Adadelta.
5. Press "Train".

The "?" button next to "Optimizer" always opens the topic of the optimizer chosen.

### Learning rate (lr) {#lr}

This is η in the formulas below. In Adadelta it only multiplies the step the optimizer has already chosen by itself. The usual value is 1.

- The slider goes up to exactly 1; the box takes any number above zero.
- With a small rate Adadelta crawls: at 0.01 every step is 100 times smaller than it would be at 1.
- If training at 1 jumps about or breaks down, try 0.5. If the loss falls slowly, you can try 2.
- The network check warns only when the rate is above 10 or below 0.00001, and offers to set 1.
- More on the setting itself: [Learning rate](train/lr).

### Weight decay (weight_decay) {#weight_decay}

0 by default, which means off. The buttons offer 0, 0.0001, 0.001, 0.01, 0.05 and 0.1.

In Adadelta the decay is mixed into the gradient: λ · θ is added to it, and from then on that addition goes through the same averages as the gradient. More in [Weight decay](train/weight-decay).

## Limits

- **Only two numbers can be set.** The app hands the optimizer the learning rate and the weight decay. The factors ρ = 0.9 and ε = 10⁻⁶ are PyTorch's defaults. You can change them in `OPTIMIZER_KW` in the exported file ([Export to PyTorch](train/export)).
- **A slow start.** While the history of changes is empty, ε sets the size of the steps: for the first few hundred steps every weight moves by about 0.001 to 0.003 a step (at a rate of 1), however large its gradient. The working is in "How it works".
- **Allowed values.** The learning rate must be above zero, the weight decay from 0 to 1.
- **Memory.** Two extra numbers per weight: the state takes as much as two copies of the weights.
- **Hybrids.** The Hybrids window does not try Adadelta by default, but you can tick it in the search's [list of optimizers](window/hybrids#optimizer). The search tries the learning rate within one range for all the optimizers, 0.0001 to 0.1 by default. That is too little for Adadelta: if you tick it, raise the "To" field of "Learning rate" to at least 1. Mind that the other optimizers ticked will then be tried at such high rates too.
- **If the numbers blow up.** Training stops with "Training broke down at step N…" and keeps the weights of the step before.
- **The online version.** On the site without a server Adadelta is chosen the same way, and [Google Colab](train/colab) trains the network with the same loop as the server.

## How it works

At every step PyTorch works out the gradient of the loss for every weight. Then Adadelta updates each weight on its own:

> g ← ∇L(θ) + λ · θ

> v ← ρ · v + (1 − ρ) · g²

> Δ ← √(u + ε) / √(v + ε) · g

> u ← ρ · u + (1 − ρ) · Δ²

> θ ← θ − η · Δ

What everything means:

- **θ** is one weight of the network (or a bias).
- **∇L(θ)** is the gradient of the loss L with respect to that weight on the current batch.
- **λ** is "Weight decay"; 0 by default, and then g = ∇L(θ).
- **v** is the running average of the squared gradient, as in [RMSprop](opt/rmsprop). It starts at v = 0.
- **u** is the running average of the squared past changes Δ: how far the weight has moved lately. It starts at u = 0. The third line uses its old value, from before the update in the fourth.
- **Δ** is the weight's change at this step, before it is multiplied by the rate.
- **ρ = 0.9** is how fast the old is forgotten: the averages remember roughly the last 1 / (1 − ρ) = 10 steps.
- **ε = 10⁻⁶** is an addition that keeps anything from being divided by zero and sets the size of the very first steps.
- **η** is "Learning rate".

ρ and ε are PyTorch's defaults; the app does not change them.

**Why the rate is hardly needed.** The fraction √(u + ε) / √(v + ε) is "the usual size of the weight's change" divided by "the usual size of its gradient". If the weight's gradients grow 100 times, v grows 10,000 times, and the fraction shrinks the step back. So the step is measured in the same units as the weight itself. In SGD and Adagrad the learning rate sets that scale; in Adadelta the weight's own history sets it.

**The first step.** At the first step u = 0 and v = 0.1 · g². Unless the gradient is really tiny (|g| well above 0.003), Δ ≈ √(10⁻⁶) / √(0.1 · g²) · g = 0.001 / 0.316 · g / |g| ≈ 0.0032, against the gradient. At η = 1 the weight moves by about 0.003, at η = 0.01 by 0.00003.

**Picking up speed.** Say the weight's gradient is steady, and v is already close to g². Then Δ ≈ √(u + ε) in size, and u grows by about 0.1 · ε at every step. So after t steps the step is about 0.001 · √(1 + 0.1 · t): roughly 0.003 by step 100 and about 0.01 by step 1,000. Adadelta picks up speed slowly, and its steps grow over runs of thousands of steps.

**The step does not leap.** The new v is at least (1 − ρ) · g², so one step is at most √(u + ε) / √(1 − ρ) ≈ 3.16 · √(u + ε). Even if the gradient suddenly grows a hundredfold, the step grows no more than about three times over the recent ones.

**What goes to the server.** When you press "Train", the training settings carry `"optimizer": "adadelta"`, `"lr"` and, when it is not 0, `"weight_decay"`. The server makes the optimizer like this:

```python
import torch

# rho=0.9, eps=1e-6 are PyTorch's defaults
opt = torch.optim.Adadelta(model.parameters(), lr=1.0)
```

**Export.** In `model.py`:

```python
LR = 1.0
OPTIMIZER = torch.optim.Adadelta
OPTIMIZER_KW = {}          # with weight decay: {'weight_decay': 0.0001}
# ...
opt = OPTIMIZER(model.parameters(), lr=LR, **OPTIMIZER_KW)
```

## Examples

### Simple example: blobs without tuning the rate {#example-simple}

The ["Gaussian blobs"](data/blobs) dataset: each of the 4 classes has its own sample point in a space of 8 numbers, and the rows are those points plus noise. The network: a Linear of 32 neurons, [ReLU](layer/ReLU) and a Linear for the 4 classes. The learning rate is set to 1 right away.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [8]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 32}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "blobs", "epochs": 10, "lr": 1, "batch_size": 64, "samples": 1000, "optimizer": "adadelta"},
  "expect": {"params": 420, "out": [4], "shapes": {"fc1": [32], "fc2": [4]}}
}
```

There are 8 · 32 + 32 = 288 and 32 · 4 + 4 = 132 parameters, 420 in all. Why Adadelta fits here: this is a first network, and you'd rather not tune the learning rate. Adadelta at a rate of 1 finds the scale of its steps by itself. Train the example, then set the rate to 0.01 and train again: the [loss curve](result/curves) shows how much slower Adadelta goes with a small rate.

### Advanced example: a convolutional network on MNIST {#example-advanced}

A network for handwritten digits with two convolutions. [Conv2d](layer/Conv2d) with 16 filters of 3×3 and a padding of 1 keeps the 28×28 size, and [MaxPool2d](layer/MaxPool2d) halves it to 14×14. The second convolution gives 32 channels, the second pooling 7×7. The "auto" connection flattens 32 · 7 · 7 = 1,568 numbers, and a Linear gives 10 scores.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "conv1", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 3, "padding": 1}},
    {"id": "act1", "type": "ReLU", "params": {}},
    {"id": "pool1", "type": "MaxPool2d", "params": {"kernel_size": 2}},
    {"id": "conv2", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "padding": 1}},
    {"id": "act2", "type": "ReLU", "params": {}},
    {"id": "pool2", "type": "MaxPool2d", "params": {"kernel_size": 2}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv1"], ["conv1", "act1"], ["act1", "pool1"], ["pool1", "conv2"], ["conv2", "act2"], ["act2", "pool2"], ["pool2", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "epochs": 5, "lr": 1, "batch_size": 64, "samples": 20000, "optimizer": "adadelta"},
  "expect": {"params": 20490, "out": [10], "shapes": {"conv1": [16, 28, 28], "pool1": [16, 14, 14], "conv2": [32, 14, 14], "pool2": [32, 7, 7], "fc": [10]}}
}
```

The first convolution has 1 · 16 · 3 · 3 + 16 = 160 parameters, the second 16 · 32 · 3 · 3 + 32 = 4,640, the Linear 1,568 · 10 + 10 = 15,690: 20,490 in all.

Why Adadelta fits here:

- The layers here are built differently. A convolution weight takes part at hundreds of positions in the picture, a Linear weight in a single product, so their gradients can differ in size many times over. Adadelta finds the scale of each weight's step from its own history, not from one common rate.
- Of 20,000 rows, with the usual validation and test shares (0.2 and 0.1), about 14,000 go to training: roughly 220 steps an epoch and about 1,100 over five epochs. With a steady gradient, [Adagrad](opt/adagrad)'s step by step 1,100 would be 33 times smaller than its first. Adadelta's averages forget the old, and by then its steps are, on the contrary, picking up speed.

In the [Inside the model](result/inside) window, on the "Weights" tab, you can see how much the gradients of the convolutions and the Linear differ. To get further in the first epochs, compare with [Adam](opt/adam) at a rate of 0.001.
