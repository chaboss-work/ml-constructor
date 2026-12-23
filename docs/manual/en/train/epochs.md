---
id: train/epochs
title: Epochs
summary: An epoch is one full pass of the network over all the training rows. The Epochs field sets how many such passes training makes: from 1 to 100.
group: train
order: 50
keywords: epochs, epoch, эпохи, pass over the data, steps, overfitting, early stopping, training time
---

## What it is

An **epoch** is one pass over all the training rows. During an epoch the network sees every training row exactly once, in portions called [batches](train/batch). After each batch the weights move a little. That move is called a training step.

The **Epochs** field sets how many such passes training makes. It is the first field of the **Schedule** group in the **Training** section. A new project has 3 there.

## Why you need it

One pass over the data is usually not enough: each step moves the weights only slightly, and the network has no time to learn the rule. With every epoch it sees the same rows again, in a new order, and fits them more closely.

Too many epochs are bad too. The network starts memorizing the training rows themselves instead of the general rule. This is called overfitting: the accuracy on the training rows keeps rising, while on new data it stops rising or falls.

Choosing the number of epochs means finding the moment when the network has learned the rule but has not started cramming yet.

## How to use it

The field takes input in two ways:

- **the slider**, with the steps 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 16, 20, 25, 30, 40, 50, 60, 80 and 100;
- **the number box** next to the slider, for any whole number, such as 7.

The hint under the field reads "How many times it goes through the training rows."

### How many epochs to set {#choose}

- **For a quick check**, 1–3 epochs are enough: you see whether the loss falls at all.
- **If the outcome says "Not learned yet"** (the accuracy on new data is below 90 % and there is no overfitting), the verdict names "more epochs" among the things that may help.
- **If the outcome says "Overfitting"** (the accuracy on the training rows is more than 10 percentage points above the accuracy on new data), the verdict advises fewer epochs, a [Dropout](layer/Dropout) layer or more samples.
- **To avoid guessing**, set epochs to spare and switch on [early stopping](train/early-stop). It ends training once the loss on new data stops improving, and keeps the best epoch's weights.

## Limits

- **1 to 100 epochs.** The slider goes up to 100, and the server accepts no more than 100: training with a bigger number does not start. The number box keeps the same limits: when you leave it, it sets the nearest limit and rounds a fraction.
- **Time grows with the epochs.** The number of steps is the number of epochs times the steps per epoch, and the training time grows with it.
- **Training cannot be stopped between epochs:** there is no stop button. That is why [early stopping](train/early-stop) is handy for long runs.
- **Early stopping works only with the check.** If the [check on new data](train/validation) is off or there are too few rows, training runs every epoch, and the outcome warns about it. Early stopping does not work for networks that draw pictures either.
- **Snapshots for Inside the model.** With more than 30 epochs, the layer snapshots are taken not after every epoch but at even intervals, 31 at most. More in [Inside the model](result/inside#epoch).

## How it works

Say the training part has n rows and the batch size is b. An epoch then has ⌈n / b⌉ steps (the fraction is rounded up: the last batch may be short). In all:

> steps = epochs × ⌈n / b⌉.

For instance, 359 training rows with a batch of 64 give ⌈359 / 64⌉ = 6 steps per epoch, and 3 epochs give 18 steps.

Every epoch on the server goes the same way:

1. The training rows are shuffled into a new random order.
2. They are cut into batches, and each batch makes one step: forward pass, loss, gradients, moving the weights. Each step's loss goes to the editor and becomes a point of the loss curve.
3. After the epoch the server separately measures the loss and the accuracy on all the training rows and on the check. These are the accuracy curve's points: one per epoch on each of its two lines.
4. With a [checkpoint](train/checkpoints) switched on, the server saves the weights of the best epoch so far. With early stopping on, it decides whether it is time to finish.

For networks that reconstruct or draw pictures, the number of epochs also shapes the learning-rate schedule. The rate glides from the value set down to a tenth of it at the last step of the whole run. So with another number of epochs the rate at each step changes as well.

An export to PyTorch turns the number of epochs into the constant `EPOCHS`, and the file's loop looks like this:

```python
for epoch in range(EPOCHS):
    perm = torch.randperm(n)                   # a new order of the rows
    for i in range(0, n, bs):
        idx = perm[i : i + bs]
        ...                                    # one step on the batch
    print(f"epoch {epoch + 1}/{EPOCHS} ...")   # the loss and accuracy after the epoch
```

## Examples

### Simple example: one epoch against ten {#example-simple}

A small network for [Gaussian blobs](data/blobs) with one hidden layer.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [2]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 16}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "blobs", "epochs": 1, "lr": 0.01, "batch_size": 32, "samples": 512, "optimizer": "adam"},
  "expect": {"params": 99, "out": [3], "shapes": {"fc1": [16], "fc2": [3]}}
}
```

It has (2 · 16 + 16) + (16 · 3 + 3) = 48 + 51 = 99 parameters. With the usual shares of the check and the test, of the 512 rows 51 go to the test part, 102 to the check and 359 to training. With a batch of 32 that is ⌈359 / 32⌉ = 12 steps per epoch.

1. Train with 1 epoch. The loss curve has 12 points, while the accuracy curve gets only one measurement per line, after the only epoch.
2. Set 10 epochs and train again. There are now 120 steps. Usually the loss curve shows the loss falling and levelling off, and the accuracy curve the accuracy rising from epoch to epoch.
3. Compare the final accuracy on new data of the two runs. Both networks start from the same weights, since the seed is the same, so the difference comes from the number of epochs alone.

### Advanced example: many epochs on little data, and early stopping {#example-advanced}

A fully connected network for MNIST, only 1,000 pictures and 50 epochs. With that many epochs to spare, the network may have time to cram its training pictures.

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
  "train": {"dataset": "mnist", "epochs": 50, "lr": 0.001, "batch_size": 64, "samples": 1000, "optimizer": "adam", "early_stop": 5},
  "expect": {"params": 50890, "out": [10], "shapes": {"flat": [784], "fc1": [64]}}
}
```

It has 50,890 parameters. With the usual shares of the check and the test, of the 1,000 pictures 100 go to the test part, 200 to the check and 700 to training: ⌈700 / 64⌉ = 11 steps per epoch, up to 550 steps over 50 epochs. The example has early stopping on, with a patience of 5 epochs.

1. **First without early stopping.** Set the Early stopping field to "Off" and train. The network goes through all 50 epochs. Watch the accuracy curve: the solid line is new data, the dotted line the training rows. If the dotted line climbs while the solid one stays or sinks, the network is cramming. When the gap at the end is more than 10 percentage points, the verdict says "Overfitting".
2. **Now with early stopping.** Set it back to 5 and train again. The server watches the loss on the 200 check pictures. If for 5 epochs in a row it does not get better by at least 0.0001, training ends. The outcome then shows "Stopped early, after epoch N: the loss on new data had not improved for 5 epochs. The weights of epoch M were kept." The network goes back to the weights of epoch M, where the loss on new data was lowest.
3. Compare "Steps" and "Time" in the two outcomes. If early stopping fired, the second run is shorter, and the network keeps the weights of the epoch where the loss on new data was lowest.
