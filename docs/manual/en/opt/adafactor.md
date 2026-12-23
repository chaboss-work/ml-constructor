---
id: opt/adafactor
title: Adafactor
summary: Adam-like steps with almost no memory: for a weight matrix it keeps the mean squared gradient of each row and each column, not of every weight. It measures the step as a share of the weights' own size.
group: opt
order: 130
keywords: Adafactor, optimizer, оптимизатор, memory, память, factored, факторизация, T5, transformer, трансформер, torch.optim.Adafactor, relative step, относительный шаг
---

## What it is

An optimizer is the rule by which a network changes its weights after every batch, the handful of rows it sees in one step. On a batch the app works out the gradient: for every weight, which way and how fast the loss (the network's error) grows if that weight moves a little. The optimizer moves every weight against its gradient.

Like [Adam](opt/adam) and [RMSprop](opt/rmsprop), Adafactor divides every weight's step by the root of the mean square of its gradient. The difference is memory. Adam keeps two numbers of its own for every weight, so its state is twice the size of the network. For a weight matrix of n rows and m columns Adafactor keeps n + m numbers: one mean per row and one per column. It puts together the mean for each single weight from those.

The second difference is the size of the step. Adafactor's learning rate is not a step but a share: in one step the weights of a matrix change by at most η of their typical size. The usual rate of 0.01 means "at most 1% a step".

## Why you need it

- **Big models.** In transformers and language models almost all the weights sit in big matrices. Adafactor spends almost no memory on them, leaving more for the network itself.
- **Big tables.** An [Embedding](layer/Embedding) table of 4,000 tokens by 256 numbers is 1,024,000 weights. Adam keeps 2,048,000 numbers for it, Adafactor 4,256.
- **Matrices on different scales.** The step is measured from the size of each matrix's weights, so matrices with large and small weights each move on their own scale.

When you don't need it. On small models there is little memory to gain. Adafactor behaves differently from Adam, and settings tuned for Adam do not carry over to it. For small networks [Adam](opt/adam) or [AdamW](opt/adamw) are simpler. All the optimizers are compared in [Optimizer](train/optimizer).

## How to use it

1. In the right panel, open the "Training" section.
2. In the "Schedule" group, click the "Optimizer" field. Adafactor is the fourth one in "Adaptive steps"; next to its name is its usual rate, 0.01.
3. Click Adafactor. The weight decay goes back to its own default, 0; the learning rate does not change.
4. Check "Learning rate". If you have not touched it, it says 0.01, the usual value for Adafactor. If it says 0.001, as for Adam, no hint shows up (the gap is exactly 10 times): set 0.01 yourself.
5. Press "Train".

The "?" button next to "Optimizer" always opens the topic of the optimizer chosen.

### Learning rate (lr) {#lr}

This is η in the formulas below. In Adafactor it is the ceiling of the relative step: in one step the weights of a matrix change on average by at most η of their typical size. The usual value is 0.01.

- The slider goes from 0.00001 to 1; the box takes any number above zero.
- Don't carry over a rate tuned for Adam: in Adam 0.001 is how far each weight moves, in Adafactor it is a share of the weights' size.
- For the first 1 / η² steps (10,000 at 0.01) the ceiling is η; after that it lowers by itself, as 1 / √t. No separate schedule is needed.
- The network check warns when the rate is above 0.1 or below 0.00001 and offers to set 0.01.
- More on the setting itself: [Learning rate](train/lr).

### Weight decay (weight_decay) {#weight_decay}

0 by default, which means off. The buttons offer 0, 0.0001, 0.001, 0.01, 0.05 and 0.1.

In Adafactor the decay is kept apart from the gradient, as in [AdamW](opt/adamw): before the step every weight is multiplied by (1 − η · λ). At η = 0.01 and λ = 0.01 the weights shrink by one ten-thousandth a step. More in [Weight decay](train/weight-decay).

## Limits

- **PyTorch's ready-made class.** The app has no implementation of its own: it takes `torch.optim.Adafactor`. So Adafactor works only with a PyTorch that has this class.
- **Only two numbers can be set.** The app hands over the learning rate and the weight decay. The rest are PyTorch's defaults: `beta2_decay=-0.8`, `eps=(None, 0.001)`, `d=1.0`. You can change them in `OPTIMIZER_KW` in the exported file ([Export to PyTorch](train/export)).
- **No momentum.** In PyTorch Adafactor keeps no average of the gradients themselves, as Adam does: the step depends only on the current gradient and the mean squares.
- **Memory is saved only on matrices.** For vectors (biases, the weights of [LayerNorm](layer/LayerNorm)) Adafactor keeps one number per weight. In a convolution the "rows" and "columns" are the kernel's last two axes, and for a 3×3 kernel that is 6 numbers instead of 9 for every pair of channels.
- **Zero weights start slowly.** The step is worked out from the size of the weights, but from no less than 0.001. A tensor of nothing but zeros, such as the LayerNorm biases at the start of training, first moves on average by at most 0.001 · η = 0.00001 a step.
- **The state lasts one training run.** The optimizer is made anew every time you press "Train". A [checkpoint](train/checkpoints) keeps only the network's weights, so continued training starts again from step 1.
- **Allowed values.** The learning rate must be above zero, the weight decay from 0 to 1.
- **Hybrids.** The Hybrids window does not try Adafactor by default, but you can tick it in the search's [list of optimizers](window/hybrids#optimizer).
- **If the numbers blow up.** Training stops with "Training broke down at step N…" and keeps the weights of the step before.
- **The online version.** On the site without a server Adafactor is chosen the same way, and [Google Colab](train/colab) trains the network with the same loop as the server.

## How it works

At every step PyTorch works out the gradient g of the loss for every weight. Adafactor updates each weight tensor (a matrix, a table, a vector of biases) as a whole. For a matrix:

> ρ ← min(η, 1 / √t)

> α ← ρ · max(ε₂, RMS(θ))

> θ ← θ · (1 − η · λ)

> R ← β · R + (1 − β) · (mean g² along the row)

> C ← β · C + (1 − β) · (mean g² along the column)

> V̂ ← R · C / (mean of all R)

> U ← g / max(√V̂, ε₁)

> θ ← θ − α · U / max(1, RMS(U))

For a vector there is one full mean, one number per weight, instead of R, C and V̂:

> V ← β · V + (1 − β) · g²

What everything means:

- **θ** are the weights of one tensor; **g** is the gradient of the loss with respect to them on the current batch.
- **t** is the step number, starting from 1.
- **η** is "Learning rate".
- **ρ** is the relative step: η while t ≤ 1 / η², then 1 / √t.
- **RMS(x)** is the root of the mean square of the numbers in tensor x, their typical size.
- **ε₂ = 0.001** is a floor for RMS(θ), so that a tensor of zeros moves too.
- **α** is the step size of the whole tensor.
- **λ** is "Weight decay"; 0 by default, and then the third line changes nothing.
- **β** is the averages' memory: 1 − β = t^(−0.8). At the first step 1 − β = 1, and the averages are just the squares of the current gradient. At step 10, 1 − β ≈ 0.16; at step 100 ≈ 0.025; at step 1,000 ≈ 0.004: over time the averages remember more and more steps.
- **R** is one number per row of the matrix, **C** one per column. A row runs along the tensor's last axis, a column along the one before it. R and C start at zero.
- **V̂** is the estimate of the mean squared gradient for each weight, put together from R and C.
- **ε₁** is about 1.2 · 10⁻⁷ (the precision of float32), so that nothing is divided by zero.
- **U** is an "RMSprop-like" step: the gradient divided by the root of its mean square.
- **max(1, RMS(U))** is a clip: if U is above 1 on average, the whole step of the tensor is scaled down.

**How rows and columns give every weight.** Say the squared gradients of a 2×2 matrix are 1 and 4 in the first row, 2 and 8 in the second. Then R = (2.5, 5), C = (1.5, 6), and the mean of R is 3.75. For the first weight V̂ = 2.5 · 1.5 / 3.75 = 1, for the second 2.5 · 6 / 3.75 = 4, for the third 5 · 1.5 / 3.75 = 2, for the fourth 5 · 6 / 3.75 = 8. All four numbers come back exactly, because the table is built like a multiplication table: the rows differ only by a factor. For real gradients this holds only roughly, and V̂ is an estimate.

**What the step comes to.** RMS(U) / max(1, RMS(U)) is at most 1, so the typical move of a tensor's weights in one step is at most α, that is ρ of their typical size. At the first step V̂ is close to g², U is close to ±1, and every weight moves by about η · RMS(θ): at 0.01, by 1% of the typical size of its matrix's weights.

**How much memory that is.** For an n × m matrix Adam keeps 2 · n · m numbers, Adafactor n + m. Both also keep a step counter for every tensor.

**What goes to the server.** When you press "Train", the training settings carry `"optimizer": "adafactor"`, `"lr"` and, when it is not 0, `"weight_decay"`. The server makes the optimizer like this:

```python
import torch

# beta2_decay=-0.8, eps=(None, 1e-3), d=1.0 are PyTorch's defaults
opt = torch.optim.Adafactor(model.parameters(), lr=0.01)
```

**Export.** In `model.py`:

```python
LR = 0.01
OPTIMIZER = torch.optim.Adafactor
OPTIMIZER_KW = {}          # with weight decay: {'weight_decay': 0.01}
# ...
opt = OPTIMIZER(model.parameters(), lr=LR, **OPTIMIZER_KW)
```

## Examples

### Simple example: how much memory MNIST takes {#example-simple}

A network for handwritten digits: the "auto" connection flattens the 28×28 picture into 784 numbers, a Linear gives 256 features, and [ReLU](layer/ReLU) and a second Linear give 10 scores.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 256}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "mnist", "epochs": 3, "lr": 0.01, "batch_size": 64, "samples": 10000, "optimizer": "adafactor"},
  "expect": {"params": 203530, "out": [10], "shapes": {"fc1": [256], "fc2": [10]}}
}
```

There are 203,530 parameters. Almost all of them are the first layer's matrix: 256 rows by 784 columns, 200,704 weights. This is how many numbers the optimizers keep:

| Tensor | Weights | Adam | Adafactor |
|---|---|---|---|
| fc1, 256 × 784 matrix | 200,704 | 401,408 | 1,040 |
| fc1, biases | 256 | 512 | 256 |
| fc2, 10 × 256 matrix | 2,560 | 5,120 | 266 |
| fc2, biases | 10 | 20 | 10 |
| In all | 203,530 | 407,060 | 1,572 |

Why Adafactor fits here. This network is small, and on an ordinary computer it needs no saving of memory. The example is here to show how Adafactor is built: its state for the main matrix is 1,040 numbers instead of 401,408, and it trains at its usual rate of 0.01, which the editor already has. Train the example and look at the [loss curves](result/curves). Then train the same network with [Adam](opt/adam) at 0.001 and compare.

### Advanced example: a transformer on your text {#example-advanced}

A small language model for the ["Your text"](data/text) dataset: it reads a window of 64 characters and at every position guesses the next character. [Embedding](layer/Embedding) turns a character into a vector of 256 numbers, and [PositionEmbedding](layer/PositionEmbedding) adds the position's number. A [Repeat](layer/Repeat) block runs a pair of [AttentionBlock](layer/AttentionBlock) (4 heads, earlier characters only) and [MLPBlock](layer/MLPBlock) (1,024 hidden neurons) twice. [LayerNorm](layer/LayerNorm) and [LM head](layer/LMHead) give the scores of 96 characters.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [64]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 96, "embedding_dim": 256}},
    {"id": "pos", "type": "PositionEmbedding", "params": {}},
    {"id": "layers", "type": "Repeat", "params": {"repeat": 2, "layers": [
      {"type": "AttentionBlock", "params": {"heads": 4, "causal": true}},
      {"type": "MLPBlock", "params": {"hidden": 1024}}
    ]}},
    {"id": "norm", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 96}},
    {"id": "out", "type": "Output", "params": {"per_token": true}}
  ],
  "edges": [["in", "emb"], ["emb", "pos"], ["pos", "layers"], ["layers", "norm"], ["norm", "head"], ["head", "out"]],
  "train": {"dataset": "text", "epochs": 5, "lr": 0.01, "batch_size": 32, "samples": 4000, "optimizer": "adafactor"},
  "expect": {"params": 1645568, "out": [64, 96], "shapes": {"emb": [64, 256], "layers": [64, 256], "head": [64, 96]}}
}
```

There are 1,645,568 parameters. Of them, 1,572,864 sit in the 12 big matrices of the two repeats: in each, four of 256 × 256 in the attention and two of 256 × 1,024 in the MLP.

| Part | Weights | Adam | Adafactor |
|---|---|---|---|
| Embedding 96 × 256 | 24,576 | 49,152 | 352 |
| PositionEmbedding 64 × 256 | 16,384 | 32,768 | 320 |
| Two AttentionBlocks | 527,360 | 1,054,720 | 7,168 |
| Two MLPBlocks | 1,052,160 | 2,104,320 | 8,704 |
| LayerNorm | 512 | 1,024 | 512 |
| LM head 96 × 256 | 24,576 | 49,152 | 352 |
| In all | 1,645,568 | 3,291,136 | 17,408 |

How to run it:

1. Open the example. In the "Training" section, press "Data".
2. Paste your own text or press "Use the example", then "Apply & preview". The text has to be at least 520 characters long: eight windows of 65.
3. If a "Fit vocabulary (N)" button shows up there, press it.
4. Press "Train".

Why Adafactor fits here:

- This is a network of the very build Adafactor was made for: almost all the weights sit in big matrices. Adam's state is 3,291,136 numbers, twice the network itself, about 13 MB. Adafactor's is 17,408 numbers, about 70 KB.
- The model itself is still small, and 13 MB is not much. The difference shows on networks of tens of millions of weights. The app trains networks of up to 25 million parameters, and for such a network Adam holds 50 million numbers, about 200 MB.
- The step is measured from the size of each matrix's weights. The position table and the LM head start from random weights of about 0.02, and Adafactor moves them by shares of that size without a separate rate for them.

In the [Inside the model](result/inside) window, on the "Weights" tab, you can see how the weights of every layer change from epoch to epoch. For comparison, train the same network with [AdamW](opt/adamw) at 0.001.
