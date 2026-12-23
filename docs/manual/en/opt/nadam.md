---
id: opt/nadam
title: NAdam — Adam with Nesterov momentum
summary: Adam with Nesterov momentum: the step looks one step ahead, so the fresh gradient acts at once. The same settings as Adam; the usual learning rate is 0.002.
group: opt
order: 70
keywords: NAdam, Nesterov, Adam, momentum, momentum_decay, torch.optim.NAdam, optimizer, Нестеров, импульс, оптимизатор
---

## What it is

NAdam is [Adam](opt/adam) with the idea of [Nesterov momentum](opt/nesterov) added. Adam moves every weight along the running average of its gradient, divided by the gradient's typical size. A gradient is a number that says which way the loss (the network's error) grows if a weight changes a little. The running average is like a rolling ball: it remembers where the weight was going, and it follows a new direction with a delay.

NAdam looks one step ahead. It takes the average with the weight the average will have on the next step, and adds the fresh gradient of the current batch separately. So the fresh gradient acts on the step at once, not only through the average, and NAdam follows a change of direction sooner than Adam.

## Why you need it

- **A drop-in for Adam.** The same settings, and the app's own description of the optimizer says that with them NAdam often converges a little faster than Adam.
- **Faster progress at the start.** That is how the app recommends it for recurrent networks and perceptrons (MLPs).
- **Noisy gradients that often change direction.** The fresh gradient goes into the step at once, so NAdam follows a new direction sooner than Adam.

When to take another one:

- The usual case: [Adam](opt/adam). NAdam's gain is usually modest.
- You need weight decay done properly: [AdamW](opt/adamw). NAdam mixes the decay into the gradient, as Adam does.
- Long training from scratch with a shaky start: [RAdam](opt/radam).

## How to use it

1. Open the **Training** section in the right panel. The **Optimizer** field is in the "Schedule" group, under "Epochs".
2. Press the button with the current optimizer's name and choose **NAdam** in "The Adam family". Next to it is its usual learning rate, 0.002.
3. Rest the pointer on the row to read its card: what it does, its strengths, when to take it and what to watch out for.
4. Set the [learning rate](train/lr) and press **Train**.

The choice is kept in the project. The "?" button by the "Optimizer" label opens the section of the optimizer chosen.

### Optimizer (optimizer) {#optimizer}

Inside it is `torch.optim.NAdam` with PyTorch's default settings. All the optimizers are compared in [Optimizer](train/optimizer). In the [Hybrids](window/hybrids#optimizer) window NAdam is one of the eight optimizers the evolution tries by default.

### Learning rate (lr) {#lr}

NAdam's usual rate is 0.002, twice Adam's: it is the default of `torch.optim.NAdam`. A new project starts at 0.01, five times the usual one; no hint appears then, because it only shows when the gap is more than ten times. If the loss jumps about or grows at 0.01, set 0.002.

### Weight decay (weight_decay) {#weight_decay}

0 by default. As in Adam, the decay is added to the gradient and goes through the same averages. On weights with big gradients it hardly acts. PyTorch's NAdam has a switch for decoupled decay, but the app does not turn it on. If the decay matters, take [AdamW](opt/adamw).

## Limits

- **PyTorch's settings are fixed.** β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸ and ψ = 0.004 (see How it works). Only the learning rate and the weight decay change.
- **The momentum builds up slowly.** In PyTorch, NAdam's momentum factor starts at 0.45 and grows towards 0.9 very gradually: about 0.52 by step 1,000 and about 0.81 by step 10,000. On a short run NAdam works with a short momentum. The app cannot change that.
- **The weight decay is not decoupled.** It goes through the gradient, as in Adam.
- **The gain is usually modest.** The app's own description of the optimizer says so too: it differs little from Adam.
- **Memory.** Two numbers for every weight, as in Adam.
- **The state is not saved.** A [checkpoint](train/checkpoints#resume) holds only the weights. When training resumes, the averages start from zero and the momentum from 0.45 again.
- **No rate schedule.** For a classifier and a regression the rate is the same in every epoch. Only networks that rebuild or draw pictures get a cosine decrease to a tenth.
- **The learning rate is above zero; the weight decay goes from 0 to 1.** If the loss turns infinite or "not a number" (NaN), training stops at that step and the weights stay the last working ones.
- **The online version without a server.** A network trains only in [Google Colab](train/colab), with the app's own code and the same `torch.optim.NAdam`.

## How it works

NAdam's step for every weight. The averages are Adam's:

> g ← g + λ · w (only when the weight decay is not 0)

> m ← β₁ · m + (1 − β₁) · g

> v ← β₂ · v + (1 − β₂) · g²

The momentum factor of step t, and the product of all the factors up to it:

> μ_t = β₁ · (1 − 0.5 · 0.96^(t · ψ)),   Π_t = μ_1 · μ_2 · … · μ_t

The step itself: the fresh gradient, and the average taken with the next step's factor:

> w ← w − η · [(1 − μ_t) / (1 − Π_t) · g + μ_(t+1) / (1 − Π_(t+1)) · m] / (√(v / (1 − β₂^t)) + ε)

What is what:

- **w** is one trainable parameter: a weight or a shift.
- **g** is the gradient of the loss with respect to it on the current batch.
- **t** is the step's number: 1, 2, 3, …
- **m, v** are the running averages of the gradient and of its square, 0 at first, as in [Adam](opt/adam).
- **β₁** = 0.9 and **β₂** = 0.999 set how slowly the averages change.
- **μ_t** (mu) is the momentum factor of step t: the share of the step the accumulated average gives. It grows from 0.45 towards 0.9.
- **ψ** (psi) = 0.004 sets how fast μ grows. PyTorch calls it `momentum_decay`.
- **Π_t** (pi) is the product of all μ up to step t. The divisors 1 − Π_t correct for the averages starting at zero, like 1 − β₁^t in Adam. Π_(t+1) = Π_t · μ_(t+1).
- **ε** = 0.00000001 keeps the division away from zero.
- **η** (eta) is the learning rate. NAdam's usual one is 0.002.
- **λ** (lambda) is the weight decay. 0 by default.

β₁, β₂, ε and ψ are the defaults of `torch.optim.NAdam`; the app does not change them.

**How it differs from Adam.** Adam steps along one average, m. NAdam adds up two parts: the average m with the next step's factor μ_(t+1), and the fresh gradient g with a share of 1 − μ_t. The fresh gradient enters the step twice: through the average and on its own. That is the Nesterov "look ahead".

**How the momentum grows.** μ_t by the formula: step 1 — 0.45; step 1,000 — 0.52; step 2,000 — 0.58; step 5,000 — 0.70; step 10,000 — 0.81; step 20,000 — 0.88; after that it tends to 0.9. While μ is about 0.5, the separate term with the fresh gradient weighs about half of the step. As μ nears 0.9, it weighs about a tenth.

**The first step.** On step 1 Π_1 = μ_1, so the fresh gradient's share (1 − μ_1) / (1 − Π_1) is exactly 1. Together with the average, the weight moves by about 1.06 · η with the gradient's sign. Adam's first step is exactly η with the gradient's sign.

**Memory.** As in Adam: buffers m and v of the weights' shape, plus the step count and the product Π.

**What goes to the server.** `"optimizer": "nadam"`, `"lr"`, and `"weight_decay"` if the decay is not 0. The server makes `torch.optim.NAdam(parameters, lr=…)`.

**Export to PyTorch.** In the [.py file](train/export):

```python
OPTIMIZER = torch.optim.NAdam
OPTIMIZER_KW = {}                 # with weight decay: {'weight_decay': 0.0001}
opt = OPTIMIZER(model.parameters(), lr=LR, **OPTIMIZER_KW)
```

The same step by hand, for one parameter:

```python
b1, b2, eps, psi = 0.9, 0.999, 1e-8, 0.004
t += 1
mu = b1 * (1 - 0.5 * 0.96 ** (t * psi))
mu_next = b1 * (1 - 0.5 * 0.96 ** ((t + 1) * psi))
prod *= mu                        # prod = 1 at first
m = b1 * m + (1 - b1) * g
v = b2 * v + (1 - b2) * g * g
denom = (v / (1 - b2 ** t)).sqrt() + eps
w -= lr * (1 - mu) / (1 - prod) * g / denom
w -= lr * mu_next / (1 - prod * mu_next) * m / denom
```

## Examples

### Simple example: a short perceptron run on MNIST {#example-simple}

A perceptron of 784 pixels → 128 features → [ReLU](layer/ReLU) → 10 scores trains for only 2 epochs. What matters here is the start of training, and the start is what the app recommends NAdam for. A rate of 0.002 is its usual one.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "hidden", "type": "Linear", "params": {"out_features": 128}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "hidden"], ["hidden", "act"], ["act", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "samples": 10000, "epochs": 2, "batch_size": 64, "lr": 0.002, "optimizer": "nadam"},
  "expect": {"params": 101770, "out": [10], "shapes": {"hidden": [128]}}
}
```

It has 101,770 parameters. The network trains on 7,000 of the 10,000 pictures: 110 steps an epoch, 220 in the whole run. Over all these steps μ stays at about 0.45 to 0.47, so the fresh gradient gives more than half of every step. Train the example, then choose [Adam](opt/adam), keep the rate at 0.002, and train again. On the [curves](result/curves), compare how fast the loss falls in the first steps.

### Advanced example: a GRU network guesses the next token {#example-advanced}

The [Next token](data/tokens) dataset: 16 token numbers from a vocabulary of 32 come in, and the network has to guess the 17th. Every sequence repeats a short random pattern of 2 to 4 tokens. [Embedding](layer/Embedding) turns a number into a vector of 64 numbers, [GRU](layer/GRU) reads the tokens one by one and remembers what came before, and a [Linear](layer/Linear) turns its last state into 32 scores.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 32, "embedding_dim": 64}},
    {"id": "gru", "type": "GRU", "params": {"hidden_size": 128}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 32}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "emb"], ["emb", "gru"], ["gru", "fc"], ["fc", "out"]],
  "train": {"dataset": "tokens", "samples": 4000, "epochs": 20, "batch_size": 64, "lr": 0.002, "optimizer": "nadam"},
  "expect": {"params": 80672, "out": [32], "shapes": {"emb": [16, 64], "gru": [128]}}
}
```

It has 80,672 parameters: 2,048 in the embedding table, 74,496 in the GRU and 4,128 in the Linear. Recurrent networks are one of the cases the app recommends NAdam for. A GRU's gradient adds up 16 steps of the sequence and can change direction noticeably from batch to batch. NAdam takes the fresh gradient into account at once and follows a change of direction sooner than Adam. The network trains on 2,800 of the 4,000 rows: 44 steps an epoch, 880 in 20 epochs. Over that time μ only grows from 0.45 to 0.51. For comparison, train the same network with [Adam](opt/adam) at the same rate.
