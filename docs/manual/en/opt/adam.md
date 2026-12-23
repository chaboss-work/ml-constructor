---
id: opt/adam
title: Adam — a step of its own for every weight
summary: The default optimizer: every weight gets a step size of its own from running averages of its gradient and of its square. Forgiving about the learning rate.
group: opt
order: 40
keywords: Adam, adaptive moments, torch.optim.Adam, beta1, beta2, epsilon, optimizer, default, адаптивные моменты, оптимизатор
---

## What it is

Adam (adaptive moment estimation) is the most popular optimizer for neural networks and the one a new project in the app starts with. Like [SGD](opt/sgd), after every batch, a small bunch of rows, it moves the weights against the gradient. A gradient is a number that says which way the loss (the network's error) grows if a weight changes a little.

The difference is the size of the step. SGD steps the further, the bigger the gradient. Adam remembers two numbers for every weight: what its gradient has been on average over the last steps, and how big it typically is. The step is their ratio times the learning rate. Where the direction is clear, the weight steps confidently, by about the learning rate. Where the gradient keeps flipping, the step is smaller. And it does not matter whether a weight's gradients are big or tiny.

## Why you need it

- **The default choice.** Perceptrons (MLPs), transformers, recurrent networks, quick experiments, small datasets: Adam works almost everywhere right away.
- **Forgiving about the learning rate.** The rate sets the rough size of a step in the weights' own units; it does not multiply the gradient. So the same rate of 0.001 suits networks built in very different ways.
- **Different layers, different gradients.** In a deep network the first and the last layers, an embedding table and attention weights can have gradients of very different sizes. Adam evens the steps out by itself.
- **A quick start.** Even the first steps move every weight noticeably.

When to take another one:

- You need weight decay, especially for transformers and long training: [AdamW](opt/adamw). In Adam the decay works unevenly; see below.
- Classifying pictures with a convolutional network over many epochs: [SGD + momentum](opt/momentum) or [SGD + Nesterov](opt/nesterov). The app's own notes say Adam can generalize a little worse there.
- Towards the end of a long run Adam's loss creeps back up or swings: [Adam (AMSGrad)](opt/amsgrad).
- Memory is short: [SGD](opt/sgd) keeps no extra numbers per weight.

## How to use it

1. Open the **Training** section in the right panel. The **Optimizer** field is in the "Schedule" group, under "Epochs".
2. A new project already has Adam. To come back to it, press the button with the optimizer's name: Adam is the first entry of "The Adam family", which opens the list. Next to it is its usual learning rate, 0.001.
3. Rest the pointer on the row and a card appears with the description, strengths, the tasks it suits and the warnings. A click chooses the optimizer.
4. Check the [learning rate](train/lr) and the [weight decay](train/weight-decay), and press **Train**.

The choice is kept in the project. The "?" button by the "Optimizer" label opens the section of the optimizer chosen.

### Optimizer (optimizer) {#optimizer}

Inside it is `torch.optim.Adam` with PyTorch's default settings. If a project names no optimizer, the server trains with Adam too. All the optimizers are compared in [Optimizer](train/optimizer). In the [Hybrids](window/hybrids#optimizer) window Adam is one of the eight optimizers the evolution tries by default.

### Learning rate (lr) {#lr}

Adam's usual rate is 0.001. A new project starts at 0.01, ten times higher. The hint "It usually starts well at a learning rate of 0.001." does not appear then: it only shows when the gap is more than ten times. If the loss jumps about or grows at 0.01, move the slider to 0.001 or type it into the box. If the loss still jumps about at 0.001, the slider's ladder also has 0.0005 and 0.0003.

### Weight decay (weight_decay) {#weight_decay}

0 by default. If you choose a decay, Adam adds it to the gradient, and from there it goes through the same averages as the gradient. Because of that it hardly acts on weights with big gradients. If you need weight decay in earnest, take [AdamW](opt/adamw): there it is kept apart from the gradient and acts on all weights alike.

## Limits

- **PyTorch's settings are fixed.** β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸ (see How it works). In the app only the learning rate and the weight decay change.
- **No rate schedule.** For a classifier and a regression the rate is the same in every epoch, and there is no warm-up at the start either. Only networks that rebuild or draw pictures (an autoencoder, a VAE, diffusion) get a cosine decrease to a tenth by the end.
- **The weight decay is not decoupled.** It is mixed into the gradient, so it regularizes worse than in [AdamW](opt/adamw).
- **Memory.** Adam keeps two more numbers for every weight. For a network of 10 million parameters that is 20 million numbers more.
- **The averages are not saved.** A [checkpoint](train/checkpoints#resume) holds only the weights. When training resumes, the averages start from zero and the step count from one.
- **May generalize a little worse than SGD.** In picture classification a network trained with Adam sometimes does a little worse on new data than one trained with SGD and momentum.
- **The learning rate is above zero; the weight decay goes from 0 to 1.** If the loss turns infinite or "not a number" (NaN), training stops at that step and the weights stay the last working ones.
- **The online version without a server.** A network trains only in [Google Colab](train/colab), with the app's own code and the same `torch.optim.Adam`.

## How it works

Adam keeps two running averages and a step count t for every weight. After every batch it takes this step:

> g ← g + λ · w (only when the weight decay is not 0)

> m ← β₁ · m + (1 − β₁) · g

> v ← β₂ · v + (1 − β₂) · g²

> m̂ = m / (1 − β₁^t),   v̂ = v / (1 − β₂^t)

> w ← w − η · m̂ / (√v̂ + ε)

What is what:

- **w** is one trainable parameter of the network: a weight or a shift.
- **g** is the gradient of the loss with respect to it on the current batch.
- **t** is the step's number: 1, 2, 3, …
- **m** is the running average of the gradient (the "first moment"): where the gradient has pointed on average. 0 at first.
- **v** is the running average of the squared gradient (the "second moment"): how big the gradient has been. 0 at first.
- **m̂, v̂** are the same averages, corrected for having started at zero.
- **β₁** (beta one) = 0.9: how slowly m changes. The average remembers about 1 / (1 − 0.9) = 10 last steps.
- **β₂** (beta two) = 0.999: how slowly v changes. It remembers about 1,000 last steps.
- **ε** (epsilon) = 0.00000001: a tiny addition so as never to divide by zero.
- **η** (eta) is the learning rate, the "Learning rate" field. Adam's usual one is 0.001; a new project has 0.01.
- **λ** (lambda) is the weight decay, the "Weight decay" field. 0 by default.

β₁, β₂ and ε are the defaults of `torch.optim.Adam`. The app does not change them.

**Why the correction.** m and v start at zero, so at first they come out too small. On the first step m = 0.1 · g, but divided by 1 − 0.9 = 0.1 it gives m̂ = g. In the same way v̂ = g². After a few hundred steps the factors 1 − β^t are almost 1, and the correction changes almost nothing.

**The first step.** Put m̂ = g and v̂ = g² in: the step is η · g / (|g| + ε). That is almost exactly η with the gradient's sign. A weight with a gradient of 0.001 and a weight with a gradient of 1,000 both move the same, by 0.001 at a rate of 0.001. This shows Adam's key property: the learning rate sets the size of the step, not the size of the gradient.

**After that.** The ratio m̂ / √v̂ compares the average gradient with its typical size. If the gradient keeps pointing one way, the ratio is close to 1 and the step is about η. If the gradient's sign keeps flipping, the average m̂ is small while the size √v̂ is not, so the step gets smaller. Multiply the whole loss by 100, and every gradient grows a hundred times, yet Adam's step hardly changes.

**Weight decay in Adam.** The λ · w term joins g before the averages, so in the step it is divided by √v̂ as well. For a weight with big gradients √v̂ is big, and the decay almost vanishes. For a weight with small ones it acts harder. That is what [AdamW](opt/adamw) fixes.

**Memory.** Two buffers of the weights' shape (m and v), plus the step count. They appear on the first step.

**What goes to the server.** `"optimizer": "adam"`, `"lr"`, and `"weight_decay"` if the decay is not 0. The server makes `torch.optim.Adam(parameters, lr=…)`.

**Export to PyTorch.** In the [.py file](train/export):

```python
OPTIMIZER = torch.optim.Adam
OPTIMIZER_KW = {}                 # with weight decay: {'weight_decay': 0.0001}
opt = OPTIMIZER(model.parameters(), lr=LR, **OPTIMIZER_KW)
```

The same step by hand, for one parameter:

```python
b1, b2, eps = 0.9, 0.999, 1e-8
t += 1
m = b1 * m + (1 - b1) * g
v = b2 * v + (1 - b2) * g * g
m_hat = m / (1 - b1 ** t)
v_hat = v / (1 - b2 ** t)
w -= lr * m_hat / (v_hat.sqrt() + eps)
```

## Examples

### Simple example: a perceptron on MNIST with no rate tuning {#example-simple}

A perceptron with two hidden layers: 784 pixels → 256 → [ReLU](layer/ReLU) → 128 → ReLU → 10 scores. The first layer has 200,960 weights and the last one 1,290, and their gradients come in different sizes. Adam gives every weight a step of its own, so the network trains at a rate of 0.001 with no tuning at all. This is exactly the quick experiment Adam is good for.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "h1", "type": "Linear", "params": {"out_features": 256}},
    {"id": "a1", "type": "ReLU", "params": {}},
    {"id": "h2", "type": "Linear", "params": {"out_features": 128}},
    {"id": "a2", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "h1"], ["h1", "a1"], ["a1", "h2"], ["h2", "a2"], ["a2", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "samples": 10000, "epochs": 5, "batch_size": 64, "lr": 0.001, "optimizer": "adam"},
  "expect": {"params": 235146, "out": [10], "shapes": {"h1": [256], "h2": [128]}}
}
```

It has 200,960 + 32,896 + 1,290 = 235,146 parameters. Adam keeps two more buffers of the same size: 470,292 numbers. The network trains on 7,000 of the 10,000 pictures, 110 steps an epoch. After training, try a rate of 0.01, as in a new project, and compare the [curves](result/curves).

### Advanced example: a recurrent network guesses the next token {#example-advanced}

The [Next token](data/tokens) dataset: 16 token numbers come in, and the network has to guess the 17th. A token is a piece of text the network gets as a number from a vocabulary; here the vocabulary has 32 tokens. Every sequence repeats a short random pattern of 2 to 4 tokens. [Embedding](layer/Embedding) turns a number into a vector of 64 numbers. [LSTM](layer/LSTM) reads the tokens one by one and remembers what came before. A [Linear](layer/Linear) turns its last state into 32 scores, one for every token.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 32, "embedding_dim": 64}},
    {"id": "lstm", "type": "LSTM", "params": {"hidden_size": 128}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 32}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "emb"], ["emb", "lstm"], ["lstm", "fc"], ["fc", "out"]],
  "train": {"dataset": "tokens", "samples": 4000, "epochs": 20, "batch_size": 64, "lr": 0.001, "optimizer": "adam"},
  "expect": {"params": 105504, "out": [32], "shapes": {"emb": [16, 64], "lstm": [128]}}
}
```

It has 105,504 parameters: 2,048 in the embedding table, 99,328 in the LSTM and 4,128 in the Linear. The weights in this network are very different. A row of the embedding table gets a gradient only when its token is in the batch. The LSTM's gates add up the contributions of 16 steps of the sequence. The Linear head gets its gradient straight from the loss. One SGD rate that suits them all is hard to find. Adam gives every weight a step of about 0.001 by itself, which is why it is the usual first choice for recurrent networks. The network trains on 2,800 of the 4,000 rows: 44 steps an epoch, 880 in 20 epochs. If you want to compare, the classic alternative for recurrent networks is [RMSprop](opt/rmsprop).
