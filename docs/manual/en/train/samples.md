---
id: train/samples
title: Samples — how many rows to use
summary: How many example rows training makes or takes from the dataset; the check on new data and the final test are held out of these same rows.
group: train
order: 100
keywords: samples, rows, examples, dataset size, number of samples, строки, примеры, число примеров
---

## What it is

A sample is one row of data: what the network gets as input, and the right answer. For example, a picture of a digit and the digit itself. The Samples field says how many such rows training uses.

For the practice datasets the editor makes itself (Gaussian blobs, Concentric shells, Next token), it is the number of rows to make. For MNIST and CIFAR-10 it is how many pictures to pick from the real dataset. For Your text and Candles it is how many windows to take. Only Your data ignores it: there the rows are your table.

## Why you need it

- **More rows, more variety.** The network sees more different examples, so it is harder for it to simply memorise them. When a network memorises its training rows instead of learning the general rule, that is called overfitting.
- **Fewer rows, faster experiments.** An epoch is one pass over all the training rows. The more rows, the longer each epoch takes. So try out networks on a few rows, and do the final training on many.
- **Honest checks.** The [check on new data](train/validation) and the [final test](train/final-test) are held out of these same rows. With too few rows those parts come out tiny, and their numbers cannot be trusted.

If you train on your own table ([Your data](data/custom)), you do not need this field: change the table itself in the [Data window](window/data).

## How to use it

1. Open the Training section of the right panel.
2. Find the Samples field in the Schedule group.
3. Drag the slider, or type a number into the box next to it.
4. Press Train (in the online version, Train in Colab).

After training, the Result section shows how the rows were split: "Rows · train / check / test".

### Samples {#samples}

How many rows to use. A new project starts at 512, and the Defaults button at the bottom of the section sets 512 again.

- The slider moves in round steps: 16, 32, 64, 128, 256, 512, 1,000, 2,000 and so on up to 60,000.
- In the box you can type any whole number from 16 to 100,000.
- For first tries take a few hundred rows: an epoch is short, and you see the result almost at once.
- The whole MNIST training set is 60,000 pictures, the slider's last step. CIFAR-10 has 50,000.

The number is saved in the project with the other training settings.

## Limits

- **From 16 to 100,000.** The server refuses fewer than 16 or more than 100,000, and training does not start. The slider stops at 60,000; type larger numbers into the box. The box keeps these limits itself: when you leave it, it sets the nearest limit and rounds a fraction.
- **A real dataset does not stretch.** Ask MNIST or CIFAR-10 for more pictures than they have, and you get the whole dataset.
- **Your text.** If the text has fewer windows than you ask for, all of them are used.
- **Candles.** The newest windows are taken. If more windows could train, the [candles](window/candles) panel in the Data window says: "N windows could train; the newest M are taken (Samples in the training settings)".
- **Your data.** The number has no effect: training uses the rows of your table, and a table holds at most 10,000 rows.
- **A batch bigger than the training rows.** If the Batch size is larger than the number of training rows, [Problems](check/diagnosis) warns and offers "Use batches of …". [Rprop](opt/rprop) and [L-BFGS](opt/lbfgs) are the other way round: they need a batch of all the rows, and the check warns when it is smaller.
- **Too few rows for a test.** First every class keeps at least one row to train on. If no row is left for the test after that, the training result warns: "Too few rows to keep a test part aside as well". And Test on loaded weights refuses ("too few rows to keep a test part aside: add rows"), and [Problems](check/diagnosis) offers the fix "Use … rows": twice as many rows, but at least 1,024 and at most 100,000.
- **Memory.** The server keeps all the rows in memory at once. When training on the GPU they all sit in the GPU's memory.
- **The data fingerprint.** The number of rows is part of the data "fingerprint" kept with the weights. Change it after training, and Test warns that the check is not fair: some of the test rows may have been among the training rows. For Your data the fingerprint holds the table itself, not this number.
- **The online version without a server.** The field is there, and the number goes into the task file for [Colab](train/colab). The online version does not show the rows of a built-in dataset: the notebook makes or downloads them in Colab.

## How it works

Say the field holds N rows, the check takes 20 % and the final test 10 % (as in a new project). First the server makes or takes N rows:

- [blobs](data/blobs), [shells](data/shells) and [next token](data/tokens) are generated afresh from the seed number (0 by default), so the same settings give the same rows;
- for [MNIST](data/mnist) and [CIFAR-10](data/cifar10) it picks N random pictures from the dataset. The seed decides which, so the same settings pick the same ones. Pixel brightness becomes a number from 0 to 1;
- [Your text](data/text) is cut into windows inside blocks of the text, and if there are more than N windows, a random N are kept in text order;
- for [Candles](data/candles) it takes the N newest windows;
- for Your data it takes every usable row of the table: training leaves out a row without an answer.

Then the rows are split into parts and go to training:

1. The test part is held out: N · 0.1 rows, rounded to a whole number. Then, from the rest, the check part: N · 0.2 rows. Both shares are of all N rows. Each class is split in the same shares, and every class keeps at least one row to train on. Your text is split in whole blocks of text and Candles in stretches of time, so their numbers differ a little.
2. Everything else is the training rows. The network learns from these only.
3. Every epoch goes through the training rows in batches, in a new random order. An epoch has as many steps as batches fit into the training rows, rounded up.

> For N = 512: the test gets 51 rows, the check 102, training 512 − 51 − 102 = 359. With a batch of 64 an epoch is ⌈359 / 64⌉ = 6 steps.

In the [PyTorch export](train/export) the number becomes the line `SAMPLES = 512` at the top of the training part. For blobs, shells and MNIST the script makes the same rows and splits them exactly as the editor does.

## Examples

### Simple example: why 64 rows are too few {#example-simple}

The Concentric shells dataset: points on a plane lie near three circles, and the class is the circle's number. The network gets a point's two coordinates and has to name its circle.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [2]}},
    {"id": "hidden", "type": "Linear", "params": {"out_features": 16}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "hidden"], ["hidden", "act"], ["act", "fc"], ["fc", "out"]],
  "train": {"dataset": "shells", "samples": 64, "epochs": 30, "lr": 0.01, "batch_size": 16},
  "expect": {"params": 99, "out": [3]}
}
```

The network has 2 · 16 + 16 + 16 · 3 + 3 = 99 parameters. There are three circles because the network has three outputs: the dataset makes as many classes as the network has outputs. Open the example: it uses 64 rows. Check that "Check on new data" is at 20 % and "Final test" at 10 %: the example does not change these fields. Press Train.

Of the 64 rows, 6 go to the test, 13 to the check, and the network learns from 45. Instead of telling you whether the network generalises, the editor warns: "Only 13 rows held out for validation, so each one moves validation accuracy by 8 %". Set 2,000 rows and train again: now 200 rows go to the test, 400 to the check, 1,400 to training, and a verdict on how the network does on new data appears under the result.

### Advanced example: tune on 6,000 pictures, finish on 60,000 {#example-advanced}

A convolutional network for MNIST digits: two [Conv2d](layer/Conv2d) layers with [pooling](layer/MaxPool2d), then a [Linear](layer/Linear) to 10 classes.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "conv1", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 3, "padding": 1}},
    {"id": "relu1", "type": "ReLU", "params": {}},
    {"id": "pool1", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2}},
    {"id": "conv2", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "padding": 1}},
    {"id": "relu2", "type": "ReLU", "params": {}},
    {"id": "pool2", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv1"], ["conv1", "relu1"], ["relu1", "pool1"], ["pool1", "conv2"], ["conv2", "relu2"], ["relu2", "pool2"], ["pool2", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "samples": 6000, "epochs": 5, "lr": 0.001, "batch_size": 64, "optimizer": "adam"},
  "expect": {"params": 20490, "out": [10], "shapes": {"pool2": [32, 7, 7]}}
}
```

The network has 20,490 parameters; after the second pooling a 32 × 7 × 7 map is left. While you tune the layers, the learning rate and the epochs, 6,000 pictures are handy: 600 go to the test, 1,200 to the check, 4,200 to training. With a batch of 64 an epoch is ⌈4,200 / 64⌉ = 66 steps.

Once the settings are found, set 60,000, the whole MNIST training set. Now the test is 6,000 pictures, the check 12,000, training 42,000, and an epoch is ⌈42,000 / 64⌉ = 657 steps, almost 10 times longer. On a CPU that takes noticeably longer: if the server has a GPU, pick it in the [Device](train/device) field, or train in [Colab](train/colab). After changing the number of rows, always train again before pressing Test: the data fingerprint has changed, and the test cannot check the old weights fairly.
