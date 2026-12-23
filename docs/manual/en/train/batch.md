---
id: train/batch
title: Batch size
summary: The batch size is how many training rows the network sees in one step. It sets the number of steps per epoch and how noisy the loss curve is. A new project has 64.
group: train
order: 90
keywords: batch size, размер батча, batch, mini-batch, steps per epoch, noise, BATCH_SIZE
---

## What it is

A **batch** is the portion of training rows the network takes one step on. The network computes its answers and the loss on all the batch's rows at once and averages the loss, and then the [optimizer](train/optimizer) moves the weights once.

The **Batch size** field sets how many rows a portion holds. It sits in the **Schedule** group of the **Training** section, after the Learning rate. The hint under the field: "Rows per step." A new project has 64 there.

## Why you need it

The batch size is a trade between the number of steps and their accuracy.

- **A small batch** gives many steps per [epoch](train/epochs). But each step sees only a few rows, so its direction is noisy and the loss curve trembles.
- **A large batch** gives few steps per epoch. In return each step averages many rows, and its direction is closer to what all the data at once would give. A step needs more memory.
- **A batch of all the rows** means one step per epoch. That is how [Rprop](opt/rprop) and [L-BFGS](opt/lbfgs) learn: they are made for all the data at once.

## How to use it

- **The slider** moves over powers of two: 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024 and 2048.
- **The number box** next to the slider takes a whole number from 1 to 4,096, such as 100 or 3,500. It does not take a number outside these limits: when you leave the box, it sets the nearest limit, and rounds a fraction.
- **The live check's warning.** If the batch is bigger than the number of training rows, [Problems](check/diagnosis) shows "The batch is bigger than the data" with the fix "Use batches of …". The fix sets 64 or, with fewer than 64 training rows, their number. [Rprop](opt/rprop) and [L-BFGS](opt/lbfgs) get no such warning: a batch of all the rows is just what they need. For them the check warns about the opposite — a batch smaller than the training rows: "Rprop or L-BFGS with small batches", with the fixes "Use one batch of all … rows" and "Switch to Adam (learning rate 0.001)".
- **Search.** The [Hybrids](window/hybrids#batch_size) window can look for the batch size along with other settings.

### How much to set {#choose}

- **16–128** is the usual choice for most tasks. 64 is the default.
- **Below 16**, the steps are very noisy and there are many of them per epoch. The loss curve will tremble.
- **Hundreds and more**: few steps per epoch. You may need more [epochs](train/epochs).
- **All the training rows**: only if you chose Rprop or L-BFGS.

How many rows go to training depends on the [Samples](train/samples), [Check on new data](train/validation) and [Final test](train/final-test) fields. With the usual shares of the check (0.2) and the test (0.1), that is 70 % of the rows.

## Limits

- **From 1 to 4096.** The slider goes up to 2048; values up to 4096 can be typed into the number box. The server accepts no more than 4096.
- **A batch bigger than the data is cut down.** If a batch holds more rows than the training part, the server takes all the training rows, and an epoch has one step.
- **Rprop and L-BFGS with a batch smaller than all the rows** warn before training ("Rprop or L-BFGS with small batches") and in the outcome that their steps are noisy (see [Optimizer](train/optimizer)).
- **A batch of one row and BatchNorm1d.** The [BatchNorm1d](layer/BatchNorm1d) layer, when training, takes the mean over the batch's rows. On a vector, PyTorch cannot train it on a single row and stops training with an error — as happens with a batch of 1. An epoch's last batch is spared this: a single row left over joins the batch before it (see below).

## How it works

Say the training part has n rows and the batch size is b. The server takes bs = min(b, n). Every epoch it shuffles the rows into a new random order and cuts them in a row into portions of bs. That makes ⌈n / bs⌉ steps. The last portion may be shorter than the rest: for instance, 3,500 rows with a batch of 64 are 54 full batches and a 55th of 44 rows. A single row never makes a step of its own: if one row would be left for the last portion, it joins the one before, and there is one step fewer. For instance, 65 rows with a batch of 32 make two steps, of 32 and 33 rows. With a batch of 1 every row is a step of its own, as asked.

At every step the loss is the mean over the batch's rows. So the bigger the batch, the less a point of the loss curve depends on which rows happened to land in the portion.

The [BatchNorm1d](layer/BatchNorm1d) layer normalizes by the batch's own mean and spread when training, and by the running averages when measuring. So the batch size affects it too.

After every epoch the server measures the loss and the accuracy on all the training rows and on the check, without gradients. It reads the rows in slices of max(b, 512). This does not change the result: when measuring, every row is computed on its own.

An export turns the batch size into the constant `BATCH_SIZE`, and the training loop cuts the rows the same way:

```python
bs = min(BATCH_SIZE, n)
for epoch in range(EPOCHS):
    perm = torch.randperm(n)
    for i in range(0, n, bs):
        idx = perm[i : i + bs]
        ...
```

## Examples

### Simple example: batches of 16, 64 and 1024 on MNIST {#example-simple}

A fully connected network for digits, 5,000 pictures, 3 epochs.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 64}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "flat"], ["flat", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "mnist", "epochs": 3, "lr": 0.001, "batch_size": 64, "samples": 5000, "optimizer": "adam"},
  "expect": {"params": 50890, "out": [10], "shapes": {"flat": [784], "fc1": [64]}}
}
```

It has 50,890 parameters. With the usual shares of the check and the test, of the 5,000 pictures 500 go to the test part, 1,000 to the check and 3,500 to training.

Train the network three times with different batches and look at the Steps row in the outcome:

| Batch | Steps per epoch | Steps over 3 epochs | Points on the loss curve |
|---|---|---|---|
| 16 | 219 | 657 | 220 (2–3 steps per point) |
| 64 | 55 | 165 | 165 |
| 1024 | 4 | 12 | 12 |

What the loss curve shows:

- **Batch 16.** Each step sees only 16 rows, so the loss usually trembles from step to step more than with larger batches. There are more than 220 steps, and the chart averages neighbouring steps 2–3 to a point, which smooths part of the trembling.
- **Batch 64.** Each point is one step of 64 rows.
- **Batch 1024.** Only 12 points: over 3 epochs the network moved its weights only 12 times, but each step averaged 1,024 rows (the last one of an epoch 428).

Compare the final accuracies "On new data". If batch 1024's is noticeably lower, try giving it more epochs or a higher learning rate.

### Advanced example: a batch bigger than all the data {#example-advanced}

The same network, but only 500 pictures and a batch of 1024.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 64}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "flat"], ["flat", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "mnist", "epochs": 10, "lr": 0.001, "batch_size": 1024, "samples": 500, "optimizer": "adam"},
  "expect": {"params": 50890, "out": [10], "shapes": {"flat": [784], "fc1": [64]}}
}
```

With the usual shares of the check and the test, 350 of the 500 pictures go to training.

**Before training.** Problems shows "The batch is bigger than the data": the batch of 1024 is bigger than the 350 training rows. The card explains: "A batch bigger than the training rows means one step per epoch — the network learns very slowly."

**Train as it is.** The server cuts the batch down to 350 rows, and every epoch makes one step. The Steps row in the outcome says 10, and the loss curve has 10 points.

**Fix it.** Press "Use batches of 64" and train again. Now there are ⌈350 / 64⌉ = 6 steps per epoch and 60 steps over 10 epochs. Compare the two loss curves and the two accuracies "On new data".

**For Rprop and L-BFGS it is the other way round.** They need exactly one step over all the rows. Pick L-BFGS and set the batch to 350, exactly the number of training rows: there is no warning about too big a batch, and L-BFGS itself does not complain about noisy steps. With a batch smaller than 350 the check warns the other way: "Rprop or L-BFGS with small batches". Mind the learning rate too: L-BFGS's usual one is 1.
