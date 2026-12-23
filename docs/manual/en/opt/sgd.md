---
id: opt/sgd
title: SGD — stochastic gradient descent
summary: The simplest optimizer: after every batch it moves each weight against its gradient by a step equal to the gradient times the learning rate.
group: opt
order: 10
keywords: SGD, gradient descent, stochastic, torch.optim.SGD, optimizer, learning rate, градиентный спуск, оптимизатор
---

## What it is

An optimizer is the rule by which a network changes its weights while it learns. Training goes in steps. At every step the network gets a batch: a small bunch of data rows, say 64 pictures. It answers them, and the app works out the loss: one number that says how far the answers are from the right ones. Then PyTorch finds the gradient: for every weight, a number that says how fast the loss grows if that weight goes up a little.

SGD (stochastic gradient descent) does the simplest thing: it moves every weight the way the loss goes down, by a step in proportion to the gradient. Think of a ball that rolls a little further down the slope at every step. "Stochastic" means "random": the gradient comes from a random batch, not from all the data. So every step is a little off, but it is fast.

## Why you need it

- **To see how a network learns.** SGD hides nothing: the new weight is the old one minus the learning rate times the gradient. Everything on the training curves follows from that one line.
- **Small and simple models.** Logistic regression, a small perceptron on a table: SGD finds a good answer quickly here.
- **A baseline.** To see how much better another optimizer does on your task, train the network with plain SGD first and compare.
- **Saving memory.** SGD keeps nothing between steps but the weights themselves. Adam keeps two more numbers for every weight.

When to take another one:

- Deep networks, transformers, recurrent networks, quick experiments: [Adam](opt/adam) or [AdamW](opt/adamw). They size the step for every weight themselves and depend less on the learning rate. A new project trains with Adam by default.
- Convolutional networks trained for many epochs: [SGD + momentum](opt/momentum) or [SGD + Nesterov](opt/nesterov). Momentum speeds up along slopes that are gentle but steady.

## How to use it

1. Open the **Training** section in the right panel. The **Optimizer** field is in the "Schedule" group, right under "Epochs".
2. Press the button with the current optimizer's name. A list opens, split into families. SGD is in the "SGD and momentum" family. Next to every name is the learning rate it usually starts well with.
3. Rest the pointer on a row and a card appears: what the optimizer does, its strengths, when to take it, what to watch out for and its usual learning rate. A click chooses it.
4. A short description appears under the field. "More about it" opens the strengths, the tasks it suits and the warnings.
5. Set the [learning rate](train/lr) and, if you like, the [weight decay](train/weight-decay), then press **Train**.

The choice is kept in the project with the other training settings. The "?" button by the "Optimizer" label opens the section about the optimizer chosen right now.

### Optimizer (optimizer) {#optimizer}

The list has 16 optimizers; they are all compared in [Optimizer](train/optimizer). SGD has no settings of its own in the app: its momentum is off. For momentum, choose the separate entries [SGD + momentum](opt/momentum) or [SGD + Nesterov](opt/nesterov). To have the optimizer picked for you, use the [Hybrids](window/hybrids#optimizer) window: SGD is one of the eight optimizers its evolution tries by default.

### Learning rate (lr) {#lr}

For SGD this is the setting that matters most: the step is the gradient times the rate. A new project starts at 0.01. SGD usually starts well at 0.05, and 0.01 to 0.1 is the range worth trying. Choosing an optimizer does not change the rate. If the rate set is more than ten times away from the usual one, a line "It usually starts well at a learning rate of 0.05." and a "Set 0.05" button appear under the field.

- The loss falls very slowly: raise the rate two or three times.
- The loss jumps about, grows, or training stopped because the loss stopped being a number: lower the rate.

### Weight decay (weight_decay) {#weight_decay}

SGD's default is 0: off. The buttons are 0, 0.0001, 0.001, 0.01, 0.05 and 0.1. Weight decay pulls every weight a tiny bit towards zero at every step. The weights stay small, the network stays simpler and overfits less: it is less likely to memorize the training rows instead of learning the general rules. Leave 0 for small models. For big networks and long training try 0.0001 to 0.001.

## Limits

- **The torch settings are fixed.** In the app SGD has momentum 0 and no momentum dampening. Only the learning rate and the weight decay can be changed.
- **The learning rate is above zero.** The slider walks a ladder from 0.00001 to 1, and the number box takes any positive number. The server refuses zero or a negative rate. Weight decay goes from 0 to 1.
- **The rate stays the same.** While a classifier or a regression trains, the rate is the same in every epoch: there is no schedule that lowers it. Only when a network learns to rebuild or draw pictures (an autoencoder, a VAE, diffusion) does the app lower the rate itself, smoothly along a cosine, to a tenth by the end.
- **Very sensitive to the rate.** The step grows with the gradient. With too high a rate the loss grows and may turn infinite or "not a number" (NaN). The app then stops training at that step and keeps the last weights that were still numbers.
- **Slow in ravines and on plateaus.** Where the loss changes steeply one way and gently another, SGD bounces across the steep slope and barely creeps along the gentle one. On a plateau, where the gradient is almost zero, it almost stands still. [Momentum](opt/momentum) helps with both.
- **The online version without a server.** The optimizer list and the choice are the same there, but a network can only train in [Google Colab](train/colab). The Colab notebook trains with the app's own code, so with the same `torch.optim.SGD`.

## How it works

After every batch the app does four things: it clears the old gradients, works out the loss on the batch, finds every weight's gradient with the backward pass, and calls the optimizer's step. For SGD that step is one formula for every weight:

> w ← w − η · g

With weight decay on, the weight itself is first added to the gradient:

> g ← g + λ · w, then w ← w − η · g. The same in one line: w ← (1 − η · λ) · w − η · g.

What is what:

- **w** is one trainable parameter of the network: a weight or a shift. The rule is applied to every parameter on its own.
- **g** is the gradient of the loss with respect to that parameter on the current batch. The loss is the mean over the batch's rows, so g is those rows' mean gradient.
- **η** (eta) is the learning rate, the "Learning rate" field. 0.01 in a new project; 0.05 is SGD's usual one.
- **λ** (lambda) is the weight decay, the "Weight decay" field. 0 by default.
- **←** means "replace with": the weight's new value is worked out from the old one.

This entry has no other hyperparameters: the app makes `torch.optim.SGD` with no momentum (momentum = 0) and no dampening (dampening = 0).

**One step.** A weight w = 0.5, a gradient g = 2, a rate η = 0.05. The new weight is 0.5 − 0.05 · 2 = 0.4. Had the gradient been −2, the weight would have grown to 0.6. With a zero gradient the weight stays put. With weight decay λ = 0.01 the weight is first multiplied by 1 − 0.05 · 0.01 = 0.9995 and then steps against the gradient.

**Why "stochastic".** In every epoch, that is every full pass over the training rows, the app shuffles the rows again and cuts them into batches. One batch's gradient is a noisy estimate of the gradient over all the data, so the weights' path jitters. An epoch has as many steps as batches: the number of training rows divided by the batch size, rounded up. For example, 7,000 rows in batches of 64 make 110 steps. If you set the [batch size](train/batch) to at least the number of training rows, every step sees every row. That is plain, not stochastic, gradient descent: the step is exact, but there is only one per epoch.

**Why the rate matters so much.** An SGD step is in proportion to the gradient. Where the gradient is big the step is big, and the weight may jump right over the loss's pit. Where it is small the step is tiny. [Adam](opt/adam) divides the step by the gradient's typical size, so it cares less about scale. SGD has no such correction.

**Memory.** SGD has no state: it keeps nothing between steps. So [resuming from a checkpoint](train/checkpoints#resume) loses nothing for it.

**What goes to the server.** The training settings carry `"optimizer": "sgd"` and `"lr"`. `"weight_decay"` goes only if you chose a decay other than 0. The server makes `torch.optim.SGD(parameters, lr=…)` and adds `weight_decay` when it is not 0.

**Export to PyTorch.** In the [.py file](train/export) the optimizer is written as two lines, and the training loop makes it the way the app does:

```python
OPTIMIZER = torch.optim.SGD
OPTIMIZER_KW = {}                 # with weight decay, e.g.: {'weight_decay': 0.0001}
opt = OPTIMIZER(model.parameters(), lr=LR, **OPTIMIZER_KW)
```

The same step by hand, with no optimizer:

```python
with torch.no_grad():
    for w in model.parameters():
        if w.grad is not None:
            w -= lr * w.grad      # w ← w − η · g
```

## Examples

### Simple example: logistic regression on MNIST digits {#example-simple}

A 28×28 picture of a digit goes straight into a [Linear](layer/Linear) with 10 outputs, one per digit. This model is called logistic regression. Its loss is convex: it has one pit and no smaller false pits, so plain descent has nowhere to get stuck. The model is small, and SGD spends no extra memory on it. A rate of 0.05 is SGD's usual one.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "samples": 10000, "epochs": 5, "batch_size": 64, "lr": 0.05, "optimizer": "sgd"},
  "expect": {"params": 7850, "out": [10]}
}
```

It has 7,850 parameters. Of the 10,000 pictures, 20% are held out for [validation](train/validation) and 10% for the [final test](train/final-test), so the network trains on 7,000. SGD takes 110 steps an epoch, 550 in 5 epochs. After training, look at the [curves](result/curves). Then change the rate ten times either way, to 0.5 and to 0.005, and compare the curves: you see with your own eyes how much SGD depends on the rate.

### Advanced example: a baseline for choosing an optimizer {#example-advanced}

A perceptron with a hidden layer: 784 pixels → 128 features → [ReLU](layer/ReLU) → 10 scores. Before deciding whether this network needs a fancier optimizer, train it with plain SGD. That is the baseline every other optimizer is compared with.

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
  "train": {"dataset": "mnist", "samples": 10000, "epochs": 10, "batch_size": 64, "lr": 0.05, "optimizer": "sgd"},
  "expect": {"params": 101770, "out": [10], "shapes": {"hidden": [128]}}
}
```

The hidden layer has 784 · 128 + 128 = 100,480 parameters and the last one 128 · 10 + 10 = 1,290, 101,770 in all. The experiment:

1. Open the example and press Train. Look at the loss and the validation accuracy curves.
2. Change only the optimizer: to [Adam](opt/adam) with its usual rate of 0.001. Leave the epochs, the batch and the rows as they were. Train again.
3. Compare the curves. If Adam does clearly better, the network needs a step sized for every weight. If they are about the same, SGD is enough, and it is simpler and lighter on memory.

SGD fits here because the network is small and the data simple: an honest check of "do I need Adam at all" is cheap. The next one to compare is [SGD + momentum](opt/momentum) at 0.01: it is almost as light, but it speeds up where the gradient keeps pointing the same way.
