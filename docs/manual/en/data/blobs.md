---
id: data/blobs
title: Gaussian blobs
summary: A practice dataset made on the fly: points gather in clouds around random centres, one cloud per class. It fits an Input of any shape.
group: data
order: 10
keywords: blobs, Gaussian blobs, гауссовы облака, synthetic dataset, synthetic, clusters, кластеры, classification, sanity check
---

## What it is

Gaussian blobs is a dataset that downloads nothing: the editor makes it afresh every time you train. Each class gets a random point, the centre of its cloud. Every row of the dataset is its class's centre plus a little random noise. The result is one cloud of points per class.

The clouds are well apart: the noise is half as strong as the spread of the centres. Almost any network learns them quickly. It is the dataset a new project starts with.

## Why you need it

- **To check that a network learns at all.** If accuracy does not climb on the blobs, the problem is in the network or the training settings, not in the data.
- **Any input shape.** The blobs take the shape of your Input: a vector of 2 numbers, a 1×28×28 picture or a 16×32 sequence. So they can test a [Linear](layer/Linear) model, a convolutional network or a transformer alike.
- **Any number of classes.** There are as many clouds as the last layer has outputs. You never set the class count separately.

When the blobs are the wrong choice:

- to see whether a network can draw curved boundaries, use [Concentric shells](data/shells) instead: blobs are split by straight lines, and a single Linear handles them;
- for real tasks, use [MNIST](data/mnist), [CIFAR-10](data/cifar10) or [your own table](data/custom).

## How to use it

1. On the right, in the Training section, under Data, pick "Gaussian blobs" in the Dataset field (more about the field in [Dataset](train/dataset)).
2. Build a network from Input to Output. The Input can have any shape. The last layer must give one score per class, for example a [Linear](layer/Linear#out_features) with K outputs.
3. Set Samples: how many points to make.
4. Press Train. The [curves](result/curves) show how it goes.

The Data button under the Dataset field opens a window with these very rows. A built-in dataset is read-only there; to edit the rows, press "Edit as my dataset" and a copy becomes [your own table](data/custom).

### Samples (samples)

How many points to make; each point is one row. A new project starts at 512. The field and its limits are covered in [Samples](train/samples).

Some of the rows are held out: for the [check on new data](train/validation) (20 % by default) and for the [final test](train/final-test) (10 % by default). The network trains on the rest.

## Limits

- **Classes only.** Every row is labelled with a class number from 0 to K − 1, where K is the network's number of outputs. You cannot predict a number with blobs.
- **Always separable by straight lines.** If you want to see a linear model lose to one with a hidden layer, the blobs will not show it.
- **The same data every run.** The dataset depends only on the Input's shape, the number of outputs, the number of samples and the random seed (0 by default). Change the Input's shape and you get different clouds.
- **The online version without a server** does not show the rows of a built-in dataset; the Data window says so. Training there happens in [Google Colab](train/colab), and the notebook makes this dataset itself. See [The online version](start/static-site).

## How it works

Say the Input has shape S (for example `[2]` or `[1, 28, 28]`) and the last layer has K outputs. The server:

1. Makes K centres of shape S, every number drawn from a normal distribution with mean 0 and spread 1.
2. Gives each of the N rows a class from 0 to K − 1, at random and with equal chances.
3. Draws noise of shape S for each row, again normal with spread 1.
4. Adds them up: a row = its class's centre + 0.5 · noise.

> x = centre[y] + 0.5 · noise

All the random numbers come from one generator seeded with the seed. That is why the Data window shows exactly the rows the network will train on.

```python
import torch

g = torch.Generator().manual_seed(0)              # the seed
centers = torch.randn(3, 2, generator=g)          # K = 3 classes, Input [2]
y = torch.randint(0, 3, (512,), generator=g)      # 512 rows
x = centers[y] + 0.5 * torch.randn(512, 2, generator=g)
```

The rows are then split into training, validation and test. The split is stratified: every class keeps its share in every part, and every class keeps at least one row to train on. The network learns with cross-entropy loss, like any classifier.

## Examples

### Simple example: three clouds on a plane {#example-simple}

Each point is two numbers, x and y. There are three clouds, one per output. A single [Linear](layer/Linear) draws straight boundaries between them, and that is enough.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [2]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc"], ["fc", "out"]],
  "train": {"dataset": "blobs", "epochs": 5, "samples": 512},
  "expect": {"params": 9, "out": [3]}
}
```

That is 2 · 3 + 3 = 9 parameters. After training, open Try it and type two numbers: the network tells you which cloud the point belongs to ([Try the model](result/try#row)).

### Advanced example: test a convolutional network before MNIST {#example-advanced}

You built a convolutional network for digits and want to know it learns before waiting for [MNIST](data/mnist) to download. With an Input of [1, 28, 28], the blobs become ten noisy "pictures", one per output. The network should learn them in a couple of epochs.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "conv", "type": "Conv2d", "params": {"out_channels": 8, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "pool", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv"], ["conv", "act"], ["act", "pool"], ["pool", "fc"], ["fc", "out"]],
  "train": {"dataset": "blobs", "epochs": 3, "samples": 2000},
  "expect": {"params": 15770, "out": [10], "shapes": {"conv": [8, 28, 28], "pool": [8, 14, 14]}}
}
```

[Conv2d](layer/Conv2d) makes 8 maps of 28×28 (8 · 9 + 8 = 80 parameters), [MaxPool2d](layer/MaxPool2d) halves them to 14×14, the connection flattens 8 · 14 · 14 = 1,568 numbers into a vector, and a [Linear](layer/Linear) turns them into 10 scores (1,568 · 10 + 10 = 15,690 parameters). 15,770 in all.

If accuracy climbs on the blobs, switch the Dataset to MNIST: the input shape is the same, and the network needs no change. If it does not climb, look for the mistake in the network or in the [learning rate](train/lr), not in the data.
