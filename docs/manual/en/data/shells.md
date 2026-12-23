---
id: data/shells
title: Concentric shells
summary: A practice dataset where a point's class is its distance from the centre: points lie on rings (spheres) of radius 1, 2, 3… The boundary is curved, so one Linear is not enough.
group: data
order: 20
keywords: shells, concentric shells, концентрические кольца, spheres, curved boundary, non-linear, hidden layer, MLP, synthetic dataset
---

## What it is

Concentric shells is a dataset the editor makes itself, with nothing to download. Every point lies on a ring around the origin, and the ring is the class: points of class 0 sit at distance 1 from the centre, class 1 at distance 2, and so on. Each point's direction from the centre is random, with a little noise on top.

With an input of two numbers these are rings on a plane; with more numbers they are spheres nested inside each other, hence the name "shells".

## Why you need it

- **To see why a hidden layer matters.** The boundaries between the rings are circles. A single [Linear](layer/Linear) can only draw straight (flat) boundaries, so it cannot separate the rings. Add a hidden layer with an activation such as [ReLU](layer/ReLU) and the network manages.
- **To compare architectures on a hard task that is still easy to understand.** The class depends on the length of the vector, that is on all its numbers at once; no single number gives it away.
- **Any input shape and any number of classes**, as with [Gaussian blobs](data/blobs).

To merely check that a network learns, [Gaussian blobs](data/blobs) are quicker. For real tasks, use [MNIST](data/mnist), [CIFAR-10](data/cifar10) or [your own table](data/custom).

## How to use it

1. On the right, in the Training section, under Data, pick "Concentric shells" in the Dataset field ([Dataset](train/dataset)).
2. Build a network from Input to Output. The Input can have any shape. The last layer gives one score per class: as many outputs, as many rings.
3. Set Samples: how many points to make ([Samples](train/samples)).
4. Press Train and watch the [curves](result/curves).

The rows are split into training, [validation](train/validation) and [final test](train/final-test) by class, as with any built-in dataset.

### How many rings

There is no field for it: there are as many rings as the last layer has outputs. With 3 outputs the radii are 1, 2 and 3; with 10 outputs, 1 to 10.

## Limits

- **Classes only.** A row's label is its ring number; you cannot predict a number with this dataset.
- **The noise goes onto every number of a point**, with a spread of 0.15 per coordinate. The more numbers the input has, the more the noise moves the vector's length.
- **The same data for the same settings.** The dataset depends on the Input's shape, the number of outputs, the number of samples and the seed (0 by default).
- **The online version without a server** does not show the rows. Training happens in [Google Colab](train/colab), and the notebook makes the dataset itself ([The online version](start/static-site)).

## How it works

Say the Input has shape S and the last layer has K outputs. For each of the N rows the server:

1. Picks a class y from 0 to K − 1, at random with equal chances.
2. Picks a direction: a random vector of shape S from a normal distribution.
3. Divides it by its length, which leaves a vector of length 1 (a direction with no size).
4. Multiplies it by the radius y + 1 and adds normal noise with a spread of 0.15.

> x = direction · (y + 1) + 0.15 · noise

The length of such a vector is about y + 1. So the rule behind the class is "how far is the point from the centre", the square root of the sum of the squares of all its numbers. No weighted sum of the inputs expresses that rule, which is why one Linear falls short.

```python
import torch

g = torch.Generator().manual_seed(0)
y = torch.randint(0, 3, (512,), generator=g)               # 3 rings
d = torch.randn(512, 2, generator=g)                       # Input [2]
unit = d / (d.norm(dim=1, keepdim=True) + 1e-8)            # length 1
x = unit * (y.float() + 1).unsqueeze(1) + 0.15 * torch.randn(512, 2, generator=g)
```

All the random numbers come from one generator seeded with the seed, so the Data window shows exactly the rows the network trains on.

## Examples

### Simple example: three rings and one hidden layer {#example-simple}

Points on a plane, three rings. A hidden layer of 32 neurons with [ReLU](layer/ReLU) builds curved boundaries around the centre out of straight pieces.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [2]}},
    {"id": "hidden", "type": "Linear", "params": {"out_features": 32}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "hidden"], ["hidden", "act"], ["act", "fc"], ["fc", "out"]],
  "train": {"dataset": "shells", "epochs": 20, "samples": 1000},
  "expect": {"params": 195, "out": [3], "shapes": {"hidden": [32]}}
}
```

That is (2 · 32 + 32) + (32 · 3 + 3) = 96 + 99 = 195 parameters. To compare, delete `hidden` and `act` and connect `in` straight to `fc`. What is left is one Linear with 9 parameters. It gives each class a region bounded by straight lines, and such a region cannot have a hole in the middle. A ring surrounds the inner disc on every side, so the two cannot be told apart that way.

### Advanced example: five spheres in 16 dimensions {#example-advanced}

Now every point is 16 numbers and there are five spheres. The direction is random, so no single number tells the class: the network has to put together the length of the whole vector. This one has two hidden layers of 64 neurons and more samples.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [16]}},
    {"id": "h1", "type": "Linear", "params": {"out_features": 64}},
    {"id": "a1", "type": "ReLU", "params": {}},
    {"id": "h2", "type": "Linear", "params": {"out_features": 64}},
    {"id": "a2", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 5}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "h1"], ["h1", "a1"], ["a1", "h2"], ["h2", "a2"], ["a2", "fc"], ["fc", "out"]],
  "train": {"dataset": "shells", "epochs": 20, "samples": 4000},
  "expect": {"params": 5573, "out": [5], "shapes": {"h1": [64], "h2": [64]}}
}
```

That is (16 · 64 + 64) + (64 · 64 + 64) + (64 · 5 + 5) = 1,088 + 4,160 + 325 = 5,573 parameters. Compare runs: drop the second hidden layer, or lower Samples, and watch the gap between the accuracy on the training rows and on new data ([curves and verdict](result/curves)). A network that learned its training rows but misses on new ones is overfitting.
