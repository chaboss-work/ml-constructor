---
id: opt/radam
title: RAdam — Adam with a built-in warm-up
summary: Rectified Adam: while its estimate of the gradient's size is still unreliable, it scales the adaptive step down. The warm-up is built in; there is nothing to set up.
group: opt
order: 80
keywords: RAdam, Rectified Adam, warm-up, warmup, Adam, torch.optim.RAdam, optimizer, выпрямленный Adam, прогрев, оптимизатор
---

## What it is

RAdam (Rectified Adam) is a variant of [Adam](opt/adam) for the start of training. Adam divides every weight's step by the typical size of its gradient. A gradient is a number that says which way the loss (the network's error) grows if a weight changes a little. Adam estimates the typical size from past steps. At the very start there have been few steps, the estimate is unreliable, and a step can come out too big by chance.

The usual cure is a warm-up: the learning rate starts small and is raised step by step. RAdam does the warm-up by itself. For the first 5 steps it does not divide by the size estimate at all, and after that it multiplies the adaptive step by a correction r. The correction starts close to zero and grows towards 1 as the estimate gets more reliable.

## Why you need it

- **A warm-up with nothing to set.** In the app a classifier and a regression have no rate schedule, so no warm-up either. RAdam provides one by itself.
- **A smooth start.** The app's own description of the optimizer says RAdam does not have the shaky start Adam can have.
- **Long training from scratch, transformers, big learning rates.** These are the cases the app recommends RAdam for.
- **Forgiving about the learning rate**, especially at the start: for the first few hundred steps the adaptive step is scaled down.

When to take another one:

- A short run: RAdam's steps grow over the first few hundred steps, so a short run learns little. Take [Adam](opt/adam).
- You need weight decay done properly: [AdamW](opt/adamw). RAdam mixes the decay into the gradient, as Adam does.
- You want even faster progress at the start: [NAdam](opt/nadam).

## How to use it

1. Open the **Training** section in the right panel. The **Optimizer** field is in the "Schedule" group, under "Epochs".
2. Press the button with the current optimizer's name and choose **RAdam** in "The Adam family". Next to it is its usual learning rate, 0.001.
3. Rest the pointer on the row to read its card: what it does, its strengths, when to take it and what to watch out for.
4. Set the [learning rate](train/lr) and enough [epochs](train/epochs) for the warm-up to pass, and press **Train**.

The choice is kept in the project. The "?" button by the "Optimizer" label opens the section of the optimizer chosen.

### Optimizer (optimizer) {#optimizer}

Inside it is `torch.optim.RAdam` with PyTorch's default settings. All the optimizers are compared in [Optimizer](train/optimizer). In the [Hybrids](window/hybrids#optimizer) window RAdam is one of the eight optimizers the evolution tries by default.

### Learning rate (lr) {#lr}

The usual rate is 0.001. A new project starts at 0.01, ten times higher; no hint appears then, because it only shows when the gap is more than ten times. The built-in warm-up softens only the start. Once it has passed, RAdam steps almost like Adam, and a rate too big for Adam will be too big for it as well.

### Weight decay (weight_decay) {#weight_decay}

0 by default. As in Adam, the decay is added to the gradient and goes through the same averages. On weights with big gradients it hardly acts. PyTorch's RAdam has a switch for decoupled decay, but the app does not turn it on. If the decay matters, take [AdamW](opt/adamw).

## Limits

- **PyTorch's settings are fixed.** β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸. The length of the warm-up follows from β₂ and cannot be changed. Only the learning rate and the weight decay change.
- **A short run learns little.** The correction r stays below 0.5 for about the first 550 steps and below 0.9 for about the first 2,700.
- **The first 5 steps do not divide by the gradient's size.** On them the step is proportional to the gradient itself, as in [SGD + momentum](opt/momentum).
- **Almost Adam on a long run.** After a few thousand steps r is close to 1.
- **The weight decay is not decoupled.** It goes through the gradient, as in Adam.
- **The warm-up starts over.** A [checkpoint](train/checkpoints#resume) holds only the weights. When training resumes, the step count starts from 1, with 5 steps without division and a small r again.
- **Memory.** Two numbers for every weight, as in Adam.
- **The learning rate is above zero; the weight decay goes from 0 to 1.** If the loss turns infinite or "not a number" (NaN), training stops at that step and the weights stay the last working ones.
- **The online version without a server.** A network trains only in [Google Colab](train/colab), with the app's own code and the same `torch.optim.RAdam`.

## How it works

The averages are Adam's:

> g ← g + λ · w (only when the weight decay is not 0)

> m ← β₁ · m + (1 − β₁) · g,   m̂ = m / (1 − β₁^t)

> v ← β₂ · v + (1 − β₂) · g²

How reliable the estimate v is on step t:

> ρ_∞ = 2 / (1 − β₂) − 1 = 1,999,   ρ_t = ρ_∞ − 2 · t · β₂^t / (1 − β₂^t)

If ρ_t > 5, the step is adaptive, with the correction r_t:

> r_t = √((ρ_t − 4) · (ρ_t − 2) · ρ_∞ / ((ρ_∞ − 4) · (ρ_∞ − 2) · ρ_t)),   w ← w − η · r_t · m̂ · √(1 − β₂^t) / (√v + ε)

Otherwise, on the first 5 steps, it does not divide by the gradient's size:

> w ← w − η · m̂

What is what:

- **w** is one trainable parameter: a weight or a shift.
- **g** is the gradient of the loss with respect to it on the current batch.
- **t** is the step's number: 1, 2, 3, …
- **m, v** are the running averages of the gradient and of its square, 0 at first, as in [Adam](opt/adam). **m̂** is the average m corrected for starting at zero.
- **β₁** = 0.9 and **β₂** = 0.999 set how slowly the averages change.
- **ρ_t** (rho) is how many steps have really gone into the estimate v. For small t it is almost t, and as t grows it nears ρ_∞.
- **ρ_∞** = 1,999 is how many steps would go into the estimate after endless training.
- **r_t** is the correction, the "rectification": how many times to shrink the adaptive step. It is below 1 and grows towards 1.
- **ε** = 0.00000001 keeps the division away from zero.
- **η** (eta) is the learning rate. RAdam's usual one is 0.001.
- **λ** (lambda) is the weight decay. 0 by default.

β₁, β₂ and ε are the defaults of `torch.optim.RAdam`; the app does not change them. The factor √(1 − β₂^t) / (√v + ε) is Adam's 1 / √v̂, except that ε is added to √v before the correction. At r_t = 1 RAdam's step almost equals Adam's.

**Why 5 steps.** ρ_1 = 1, ρ_5 ≈ 4.996, ρ_6 ≈ 5.994. The threshold of 5 is in PyTorch's code: while ρ_t ≤ 5, the estimate v counts as too unreliable, and RAdam steps along m̂ without division, like SGD with momentum. On those steps a weight moves by the rate times the average gradient. With a gradient of about 1 and a rate of 0.001 that is about 0.001; with a gradient of about 0.01, only 0.00001.

**How the correction grows.** r_t by the formula: step 6 — 0.026; step 10 — 0.049; step 100 — 0.22; around step 555 — 0.5; step 1,000 — 0.65; around step 2,700 — 0.9; step 3,000 — 0.92; step 5,000 — 0.98. That is the built-in warm-up: for the first few hundred steps the adaptive step is several times smaller than Adam's.

**Memory.** As in Adam: buffers m and v of the weights' shape, plus the step count.

**What goes to the server.** `"optimizer": "radam"`, `"lr"`, and `"weight_decay"` if the decay is not 0. The server makes `torch.optim.RAdam(parameters, lr=…)`.

**Export to PyTorch.** In the [.py file](train/export):

```python
OPTIMIZER = torch.optim.RAdam
OPTIMIZER_KW = {}                 # with weight decay: {'weight_decay': 0.0001}
opt = OPTIMIZER(model.parameters(), lr=LR, **OPTIMIZER_KW)
```

The same step by hand, for one parameter:

```python
b1, b2, eps = 0.9, 0.999, 1e-8
rho_inf = 2 / (1 - b2) - 1                 # 1999
t += 1
m = b1 * m + (1 - b1) * g
v = b2 * v + (1 - b2) * g * g
m_hat = m / (1 - b1 ** t)
rho = rho_inf - 2 * t * b2 ** t / (1 - b2 ** t)
if rho > 5:
    r = ((rho - 4) * (rho - 2) * rho_inf / ((rho_inf - 4) * (rho_inf - 2) * rho)) ** 0.5
    w -= lr * r * m_hat * (1 - b2 ** t) ** 0.5 / (v.sqrt() + eps)
else:
    w -= lr * m_hat                        # the first 5 steps: no division by √v
```

## Examples

### Simple example: the warm-up on an MNIST perceptron {#example-simple}

A perceptron of 784 pixels → 128 features → [ReLU](layer/ReLU) → 10 scores trains for 10 epochs at a rate of 0.001. The example shows how the built-in warm-up goes on an ordinary task.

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
  "train": {"dataset": "mnist", "samples": 10000, "epochs": 10, "batch_size": 64, "lr": 0.001, "optimizer": "radam"},
  "expect": {"params": 101770, "out": [10], "shapes": {"hidden": [128]}}
}
```

It has 101,770 parameters. The network trains on 7,000 of the 10,000 pictures: 110 steps an epoch, 1,100 in the whole run. The first 5 steps go without division by the gradient's size. By the end of the first epoch the correction r is about 0.23, and by the end of the tenth about 0.67. So for this whole run RAdam steps more carefully than Adam. Train the example, then choose [Adam](opt/adam) and train again. On the [curves](result/curves), compare the first epochs. Then set both to a rate of 0.01, as in a new project, and compare again: big learning rates are just what the app recommends RAdam for.

### Advanced example: a transformer layer from parts on Next token {#example-advanced}

A transformer layer built from separate nodes, as in the [RMSNorm](layer/RMSNorm) section. 16 token numbers from a vocabulary of 32 come in, and the network has to guess the 17th ([Next token](data/tokens)). [PositionalEncoding](layer/PositionalEncoding) adds the positions to the vectors, [MultiheadAttention](layer/MultiheadAttention) lets every token look at the others, and two [Linear](layer/Linear) layers with [SiLU](layer/SiLU) between them work on every token. [Add](layer/Add) adds the results to the common stream, the RMSNorms even out the scale, and the [LM head](layer/LMHead) gives 32 scores.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 32, "embedding_dim": 64}},
    {"id": "pos", "type": "PositionalEncoding", "params": {}},
    {"id": "n1", "type": "RMSNorm", "params": {}},
    {"id": "attn", "type": "MultiheadAttention", "params": {"num_heads": 4}},
    {"id": "add1", "type": "Add", "params": {}},
    {"id": "n2", "type": "RMSNorm", "params": {}},
    {"id": "up", "type": "Linear", "params": {"out_features": 256, "per_token": true}},
    {"id": "act", "type": "SiLU", "params": {}},
    {"id": "down", "type": "Linear", "params": {"out_features": 64, "per_token": true}},
    {"id": "add2", "type": "Add", "params": {}},
    {"id": "n3", "type": "RMSNorm", "params": {}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 32}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "emb"], ["emb", "pos"], ["pos", "n1"], ["n1", "attn"], ["attn", "add1"], ["pos", "add1"], ["add1", "n2"], ["n2", "up"], ["up", "act"], ["act", "down"], ["down", "add2"], ["add1", "add2"], ["add2", "n3"], ["n3", "head"], ["head", "out"]],
  "edge_settings": [{"source": "n3", "target": "head", "transform": "seq_pool", "params": {"mode": "last"}}],
  "train": {"dataset": "tokens", "samples": 20000, "epochs": 20, "batch_size": 64, "lr": 0.001, "optimizer": "radam"},
  "expect": {"params": 54016, "out": [32], "shapes": {"add1": [16, 64], "up": [16, 256], "add2": [16, 64], "n3": [16, 64]}}
}
```

It has 54,016 parameters. Transformers are often trained with a warm-up: the learning rate grows over the first few hundred steps. In the app this task has no rate schedule, and RAdam provides the warm-up by itself. The run is long: 14,000 of the 20,000 rows, 219 steps an epoch, 4,380 in 20 epochs. The correction r is about 0.32 by the end of the first epoch, about 0.67 by the end of the fifth and about 0.97 by the end of training. So the warm-up takes only the start of the run, and after that RAdam steps almost like Adam.
