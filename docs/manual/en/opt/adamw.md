---
id: opt/adamw
title: AdamW — Adam with decoupled weight decay
summary: Adam with the weight decay kept apart from the gradient step: at every step all weights shrink by the same share. The decay is 0.01 by default.
group: opt
order: 50
keywords: AdamW, Adam, weight decay, decoupled, regularization, torch.optim.AdamW, transformer, optimizer, затухание весов, оптимизатор
---

## What it is

AdamW is [Adam](opt/adam) with weight decay done right. Weight decay is a guard against overfitting, that is, against the network memorizing the training rows instead of learning the general rules. At every step it pulls every weight a tiny bit towards zero. Weights the answer does not need shrink little by little, and the network stays simpler.

Plain Adam mixes the decay into the gradient, the number that says which way the loss (the network's error) grows. From there the decay goes through the same averages as the gradient, and it acts with different strength on different weights. AdamW makes the decay a separate action: first all weights shrink by the same share, then a normal Adam step follows. AdamW's decay is 0.01 by default; every other optimizer's is 0.

## Why you need it

- **Transformers and language models.** AdamW is the standard optimizer for them.
- **Any model that needs weight decay.** AdamW regularizes the way weight decay is meant to work, and Adam does not. That usually does better on new data at the same learning rate.
- **Long training.** The more steps, the more the decay gets to act. For long runs it is a better choice than Adam.
- **Fine-tuning a trained network.** For example when training starts from [loaded weights](train/load-weights) rather than random ones. The app's own description of the optimizer recommends AdamW here too.

When to take another one:

- A very short run: it differs little from [Adam](opt/adam), because the decay has no time to act. The numbers are in How it works.
- A convolutional network on pictures trained for many epochs: often [SGD + momentum](opt/momentum).
- No weight decay needed at all: plain [Adam](opt/adam) will do.

## How to use it

1. Open the **Training** section in the right panel. The **Optimizer** field is in the "Schedule" group, under "Epochs".
2. Press the button with the current optimizer's name and choose **AdamW** in "The Adam family". Next to it is its usual learning rate, 0.001.
3. Under the Optimizer field the **Weight decay** field shows 0.01 chosen. The tip on that button reads "0.01 — this optimizer's own".
4. Set the [learning rate](train/lr), another [weight decay](train/weight-decay) if you like, and press **Train**.

The choice is kept in the project. The "?" button by the "Optimizer" label opens the section of the optimizer chosen.

### Optimizer (optimizer) {#optimizer}

Inside it is `torch.optim.AdamW` with PyTorch's default settings. All the optimizers are compared in [Optimizer](train/optimizer). In the [Hybrids](window/hybrids#optimizer) window AdamW is one of the eight optimizers the evolution tries by default, and the weight decay is searched there as a setting of its own.

### Learning rate (lr) {#lr}

The usual rate is 0.001. A new project starts at 0.01, ten times higher, and no hint appears then: it only shows when the gap is more than ten times. Keep in mind that in AdamW the rate multiplies the decay too: the share the weights shrink by in a step is the rate times the decay. Raise the rate ten times, and the decay per step gets ten times stronger as well.

### Weight decay (weight_decay) {#weight_decay}

0.01 by default. The buttons are 0, 0.0001, 0.001, 0.01, 0.05 and 0.1. The usual range is 0.01 to 0.1. If the network overfits, that is, its validation accuracy is clearly below its training accuracy, try more. If it underfits, try less. When you switch the optimizer to AdamW, the decay goes back to its own 0.01, even if another value was chosen before.

## Limits

- **PyTorch's settings are fixed.** β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸. Only the learning rate and the decay change. The list offers the AMSGrad variant only for Adam: the [Adam (AMSGrad)](opt/amsgrad) entry, without decoupled decay.
- **The decay goes from 0 to 1.** A zero is a real zero: the server passes it to PyTorch explicitly, which would otherwise put in its own 0.01.
- **The decay acts on every parameter.** The app hands the optimizer all of the network's parameters as one group. The decay pulls towards zero the weights, the shifts, the normalizations' scales and the embedding tables alike. Leaving some parameters out of the decay is not possible here.
- **On short runs it barely shows.** The decay per step is the rate times the decay, which is very little. Over a few hundred steps it hardly acts.
- **No rate schedule.** For a classifier and a regression the rate is the same in every epoch, with no warm-up. Only networks that rebuild or draw pictures get a cosine decrease to a tenth, and the decay per step falls along with the rate.
- **Memory.** Two numbers for every weight, as in Adam.
- **The averages are not saved.** A [checkpoint](train/checkpoints#resume) holds only the weights; when training resumes the averages start from zero.
- **The online version without a server.** A network trains only in [Google Colab](train/colab), with the app's own code and the same `torch.optim.AdamW`.

## How it works

AdamW's step for every weight. First the decay, apart from the gradient:

> w ← w − η · λ · w, that is the weight is multiplied by (1 − η · λ)

Then a normal Adam step along the gradient, with no decay in it:

> m ← β₁ · m + (1 − β₁) · g

> v ← β₂ · v + (1 − β₂) · g²

> m̂ = m / (1 − β₁^t),   v̂ = v / (1 − β₂^t)

> w ← w − η · m̂ / (√v̂ + ε)

What is what:

- **w** is one trainable parameter: a weight, a shift, a normalization's scale, a row of an embedding.
- **g** is the gradient of the loss with respect to it on the current batch, with no decay in it.
- **t** is the step's number: 1, 2, 3, …
- **m, v** are the running averages of the gradient and of its square, 0 at first. **m̂, v̂** are the same, corrected for starting at zero (see [Adam](opt/adam)).
- **β₁** = 0.9 and **β₂** = 0.999 set how slowly the averages change.
- **ε** = 0.00000001 keeps the division away from zero.
- **η** (eta) is the learning rate. AdamW's usual one is 0.001.
- **λ** (lambda) is the weight decay. 0.01 by default in the app, which is also the default of `torch.optim.AdamW`.

**How it differs from Adam.** In Adam the λ · w term joins the gradient and is then divided by √v̂. For a weight with big gradients √v̂ is big, and the decay almost vanishes. In AdamW the share η · λ is the same for every weight, whatever its gradients.

**In numbers.** At η = 0.001 and λ = 0.01 a weight is multiplied by 1 − 0.00001 = 0.99999 at every step. Over 1,000 steps that is 0.99999 to the power 1,000 ≈ 0.990, so 1% less. Over 10,000 steps ≈ 0.905, almost 10% less. At λ = 0.1 the same 10,000 steps give ≈ 0.368: the weight would shrink almost three times. That is for a weight the gradient does not support. A weight the answer needs is pulled back by the gradient, and it settles where the gradient's pull balances the decay.

**Why "almost Adam on short runs".** Over 500 steps at η = 0.001 and λ = 0.01 the decay shrinks the weights by only 0.5%. There is hardly any difference from Adam.

**Memory.** As in Adam: buffers m and v of the weights' shape, plus the step count.

**What goes to the server.** `"optimizer": "adamw"` and `"lr"`. `"weight_decay"` goes only if you chose a decay other than 0.01; without it the server takes 0.01. The server always passes the decay to PyTorch explicitly: `torch.optim.AdamW(parameters, lr=…, weight_decay=0.01)`.

**Export to PyTorch.** In the [.py file](train/export):

```python
OPTIMIZER = torch.optim.AdamW
OPTIMIZER_KW = {'weight_decay': 0.01}   # with a decay of 0: {'weight_decay': 0.0}
opt = OPTIMIZER(model.parameters(), lr=LR, **OPTIMIZER_KW)
```

The same step by hand, for one parameter:

```python
b1, b2, eps = 0.9, 0.999, 1e-8
w *= 1 - lr * wd                 # the decay, apart from the gradient
t += 1
m = b1 * m + (1 - b1) * g
v = b2 * v + (1 - b2) * g * g
m_hat = m / (1 - b1 ** t)
v_hat = v / (1 - b2 ** t)
w -= lr * m_hat / (v_hat.sqrt() + eps)
```

## Examples

### Simple example: a wide perceptron on MNIST and long training {#example-simple}

A perceptron of 784 pixels → 256 features → [ReLU](layer/ReLU) → 10 scores trains for 30 epochs. It has 203,530 parameters and 7,000 training pictures, so towards the end of long training it may start memorizing the pictures. Weight decay works against that, and AdamW applies it to all weights alike. The decay here is 0.1, the top of the usual range, so that it gets to act within this run.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "hidden", "type": "Linear", "params": {"out_features": 256}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "hidden"], ["hidden", "act"], ["act", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "samples": 10000, "epochs": 30, "batch_size": 64, "lr": 0.001, "optimizer": "adamw", "weight_decay": 0.1},
  "expect": {"params": 203530, "out": [10], "shapes": {"hidden": [256]}}
}
```

It has 784 · 256 + 256 = 200,960 and 256 · 10 + 10 = 2,570 parameters, 203,530 in all. That is 110 steps an epoch and 3,300 in 30 epochs. Over the run a weight the gradient does not support is multiplied by 0.9999 to the power 3,300 ≈ 0.72, so it ends up about 28% smaller. With the default 0.01 the factor would be ≈ 0.97, only 3% less. Train the example, then set the decay to 0 and train again. On the [curves](result/curves), compare the validation accuracy in the last epochs: that shows whether weight decay helps this network.

### Advanced example: a small GPT on Next token {#example-advanced}

A transformer in the style of today's language models. 16 token numbers from a vocabulary of 32 come in, and the network has to guess the 17th ([Next token](data/tokens)). [Embedding](layer/Embedding) turns the numbers into vectors of 64 numbers. [GQAttention](layer/GQAttention) lets every token look at the ones before it, [GatedMLP](layer/GatedMLP) works on every token, and [RMSNorm](layer/RMSNorm) evens out the scale. The [LM head](layer/LMHead) reads the last token (the connection `norm → head` is set to ["Sequence → one vector"](edge/seq_pool) in `last` mode) and gives 32 scores.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 32, "embedding_dim": 64}},
    {"id": "attn", "type": "GQAttention", "params": {"heads": 4, "kv_heads": 2}},
    {"id": "mlp", "type": "GatedMLP", "params": {"hidden": 128}},
    {"id": "norm", "type": "RMSNorm", "params": {}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 32}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "emb"], ["emb", "attn"], ["attn", "mlp"], ["mlp", "norm"], ["norm", "head"], ["head", "out"]],
  "edge_settings": [{"source": "norm", "target": "head", "transform": "seq_pool", "params": {"mode": "last"}}],
  "train": {"dataset": "tokens", "samples": 20000, "epochs": 20, "batch_size": 64, "lr": 0.001, "optimizer": "adamw"},
  "expect": {"params": 41152, "out": [32], "shapes": {"norm": [16, 64], "head": [32]}}
}
```

It has 41,152 parameters. The network trains on 14,000 of the 20,000 rows: 219 steps an epoch, 4,380 in 20 epochs. AdamW fits here for three reasons. It is a transformer, and for those AdamW is the standard. The gradients of the embedding table, the attention and the MLP come in very different sizes, so Adam's decay would act on them unevenly, while AdamW's is the same for all. And the run is long, so the decay gets to work. The decay here is the default 0.01. Note that it also pulls towards zero RMSNorm's scales, which start at 1: the app cannot leave them out of the decay. Try 0.1 as well and compare the validation curve.
