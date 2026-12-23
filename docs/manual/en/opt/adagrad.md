---
id: opt/adagrad
title: Adagrad
summary: Keeps a sum of every squared gradient of each weight and divides by its root: weights that change often get ever smaller steps, rare ones keep large steps. Good for sparse features.
group: opt
order: 110
keywords: Adagrad, adaptive gradient, optimizer, оптимизатор, adaptive step, адаптивный шаг, torch.optim.Adagrad, sparse features, разреженные признаки, embedding, эмбеддинг
---

## What it is

An optimizer is the rule by which a network changes its weights after every batch, the handful of rows it sees in one step. On a batch the app works out the gradient: for every weight, which way and how fast the loss (the network's error) grows if that weight moves a little. The optimizer moves every weight against its gradient.

Adagrad ("adaptive gradient") keeps a tally for every weight. It adds up the squares of all of that weight's gradients from the very start of training and forgets nothing. The weight's step is divided by the root of that sum.

A weight that gets a gradient at every step soon builds up a large sum, and its steps get ever smaller. A weight that gets a gradient only now and then keeps large steps. That way rare features get to learn even though they see few examples.

## Why you need it

- **Sparse features.** These are features that are zero in most rows: words in a "bag of words", rare products in recommendations, rare categories, the pixels at the edge of a picture. Their weights get a gradient only now and then. Adagrad keeps them from falling behind the frequent ones.
- **Embeddings of rare tokens.** A row of [Embedding](layer/Embedding) gets a gradient only in the batches where its token occurs. Rare tokens keep large steps.
- **Hardly anything to tune.** Usually one setting is enough, the learning rate, and its usual value 0.01 is the editor's default.

When you don't need it. In long training Adagrad's steps become very small, and learning almost stops. [RMSprop](opt/rmsprop) and [Adadelta](opt/adadelta) fix exactly that: instead of an everlasting sum they keep a running average. For ordinary dense data [Adam](opt/adam) is handier. All the optimizers are compared in [Optimizer](train/optimizer).

## How to use it

1. In the right panel, open the "Training" section.
2. In the "Schedule" group, click the "Optimizer" field. Adagrad is the second one in "Adaptive steps"; next to its name is its usual rate, 0.01.
3. Click Adagrad. The weight decay goes back to its own default, 0; the learning rate does not change.
4. Check "Learning rate". If you have not touched it, it already says 0.01, the usual value for Adagrad.
5. Press "Train".

The "?" button next to "Optimizer" always opens the topic of the optimizer chosen.

### Learning rate (lr) {#lr}

This is η in the formulas below. The very first step of every weight is η; after that the steps only shrink. The usual start is 0.01.

- The slider goes from 0.00001 to 1; the box takes any number above zero.
- If the loss curve is almost flat towards the end while the network still makes mistakes, the steps have most likely become too small. Try a rate 2 to 5 times higher, or another optimizer.
- If the loss jumps about at the start, lower the rate.
- More on the setting itself: [Learning rate](train/lr).

### Weight decay (weight_decay) {#weight_decay}

0 by default, which means off. The buttons offer 0, 0.0001, 0.001, 0.01, 0.05 and 0.1.

In Adagrad the decay is mixed into the gradient: λ · θ is added to it, and that addition goes into the sum of squares too. This has an unexpected effect on rare weights. If a weight gets almost no gradient from the loss, its g is the addition λ · θ alone, and dividing by √s cancels the factor λ. Such a weight is pulled towards zero by about η / √k at every step, where k is the number of such steps, however small λ is. For sparse data, leave the decay at 0. More in [Weight decay](train/weight-decay).

## Limits

- **Only two numbers can be set.** The app hands the optimizer the learning rate and the weight decay. The rest are PyTorch's defaults: the sum starts at 0 (`initial_accumulator_value=0`), no extra lowering of the rate (`lr_decay=0`), ε = 10⁻¹⁰. You can change them in `OPTIMIZER_KW` in the exported file ([Export to PyTorch](train/export)).
- **The steps only shrink.** If a weight's gradient is always the same size, its step after 100 steps is 10 times smaller than the first, after 10,000 steps 100 times. A long run almost stops.
- **The sum lasts one training run.** The optimizer is made anew every time you press "Train". A [checkpoint](train/checkpoints) and [loaded weights](train/load-weights) keep only the network's weights, not Adagrad's sum. So training continued from them starts with large steps again.
- **Allowed values.** The learning rate must be above zero, the weight decay from 0 to 1. The network check warns when the rate is above 0.1 or below 0.00001 and offers to set 0.01.
- **Memory.** One extra number per weight: as much as one copy of the weights.
- **Hybrids.** The Hybrids window does not try Adagrad by default, but you can tick it in the search's [list of optimizers](window/hybrids#optimizer).
- **If the numbers blow up.** Training stops with "Training broke down at step N…" and keeps the weights of the step before.
- **The online version.** On the site without a server Adagrad is chosen the same way, and [Google Colab](train/colab) trains the network with the same loop as the server.

## How it works

At every step PyTorch works out the gradient of the loss for every weight. Then Adagrad updates each weight on its own:

> g ← ∇L(θ) + λ · θ

> s ← s + g²

> θ ← θ − η · g / (√s + ε)

What everything means:

- **θ** is one weight of the network (or a bias).
- **∇L(θ)** is the gradient of the loss L with respect to that weight on the current batch.
- **λ** is "Weight decay"; 0 by default, and then g = ∇L(θ).
- **s** is the sum of the squares of all that weight's gradients since training started. It starts at s = 0 and only grows.
- **η** is "Learning rate".
- **ε = 10⁻¹⁰** is a tiny addition so that nothing is divided by zero. It is PyTorch's default.

**The first step.** s = g², √s = |g|, and the move is η · g / |g| = η: exactly the learning rate, against the gradient.

**How the steps age.** Say a weight's gradient is the same size G every time. After t steps s = t · G², and the move is η / √t:

| Step t | How far the weight moves |
|---|---|
| 1 | η |
| 4 | η / 2 |
| 100 | η / 10 |
| 10,000 | η / 100 |

**Why rare weights win.** The step size depends not on how many steps have passed, but on how many times the weight got a gradient. Say 10,000 steps have passed. A weight that had a gradient at every step now moves by η / 100. A weight that had one in only 100 of the steps moves by η / 10, ten times as far.

**How the neighbours differ.** [RMSprop](opt/rmsprop) replaces the everlasting sum s with a running average that forgets old gradients, so its steps do not die out. [Adadelta](opt/adadelta) does the same and also finds the step's scale by itself.

**What goes to the server.** When you press "Train", the training settings carry `"optimizer": "adagrad"`, `"lr"` and, when it is not 0, `"weight_decay"`. The server makes the optimizer like this:

```python
import torch

# lr_decay=0, initial_accumulator_value=0, eps=1e-10 are PyTorch's defaults
opt = torch.optim.Adagrad(model.parameters(), lr=0.01)
```

**Export.** In `model.py`:

```python
LR = 0.01
OPTIMIZER = torch.optim.Adagrad
OPTIMIZER_KW = {}          # with weight decay: {'weight_decay': 0.0001}
# ...
opt = OPTIMIZER(model.parameters(), lr=LR, **OPTIMIZER_KW)
```

## Examples

### Simple example: MNIST pixels as sparse features {#example-simple}

A network for handwritten digits: the "auto" connection flattens the 28×28 picture into 784 numbers, a Linear squeezes them into 64 features, and [ReLU](layer/ReLU) and a second Linear give 10 scores.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 64}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "mnist", "epochs": 3, "lr": 0.01, "batch_size": 64, "samples": 10000, "optimizer": "adagrad"},
  "expect": {"params": 50890, "out": [10], "shapes": {"fc1": [64], "fc2": [10]}}
}
```

The first layer has 784 · 64 + 64 = 50,240 parameters and the second 64 · 10 + 10 = 650: 50,890 in all.

Why Adagrad fits here. MNIST pixels lie from 0 to 1, and most pixels near the edges are almost always 0. The gradient of a first-layer weight is the pixel's value times how the loss depends on that neuron's output. So the weights of dark edge pixels get a gradient rarely, while those of the pixels in the middle get one at almost every step. Adagrad gives the rare weights larger steps by itself. Train the example and look at the [loss curves](result/curves). With the usual validation and test shares, 10,000 rows give about 7,000 training rows, 110 steps an epoch. Then set 20 epochs, about 2,200 steps, and train the same network twice: with Adagrad and with [RMSprop](opt/rmsprop) (at 0.001). If Adagrad's curve is clearly flatter towards the end, that is its ageing steps from the table at work.

### Advanced example: the characters of your text {#example-advanced}

A language model that learns to continue your text character by character: the ["Your text"](data/text) dataset. The network reads a window of 32 characters. [Embedding](layer/Embedding) turns every character into a vector of 32 numbers. [GRU](layer/GRU) with "Return sequence" on reads the window and gives a state at every position. [LM head](layer/LMHead) scores every character of the vocabulary. The Output has "Every position (a language model)" on: the network learns to predict the next character at every position of the window at once.

```mlc-graph
{
  "nodes": [
    {"id": "chars", "type": "Input", "params": {"shape": [32]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 96, "embedding_dim": 32}},
    {"id": "gru", "type": "GRU", "params": {"hidden_size": 128, "return_sequence": true}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 96}},
    {"id": "out", "type": "Output", "params": {"per_token": true}}
  ],
  "edges": [["chars", "emb"], ["emb", "gru"], ["gru", "head"], ["head", "out"]],
  "train": {"dataset": "text", "epochs": 10, "lr": 0.01, "batch_size": 64, "samples": 5000, "optimizer": "adagrad"},
  "expect": {"params": 77568, "out": [32, 96], "shapes": {"emb": [32, 32], "gru": [32, 128], "head": [32, 96]}}
}
```

The table has 96 · 32 = 3,072 parameters, the GRU 62,208 and the LM head 128 · 96 = 12,288 (no bias): 77,568 in all.

How to run it:

1. Open the example. In the "Training" section, press "Data".
2. Paste your own text or press "Use the example", then "Apply & preview". The text has to be at least 264 characters long: eight windows of 33.
3. If a "Fit vocabulary (N)" button shows up there, press it: the text has more distinct characters than the network tells apart, and the vocabulary of the Embedding and the LM head becomes N.
4. Press "Train".

Why Adagrad fits here. In real text the characters come up very unevenly: the space and the common letters are in almost every window, while capitals, digits and rare marks turn up now and then. The rows of the embedding table and the LM head for rare characters get a large gradient rarely. With Adagrad their sums s grow slowly, so rare characters learn with large steps while the common ones already move by small ones. If the loss has nearly stopped falling in the last epochs while the network's text is still poor, switch to [RMSprop](opt/rmsprop) (0.001) or [Adam](opt/adam) (0.001): their steps do not shrink over time.
