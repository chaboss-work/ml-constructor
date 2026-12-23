---
id: data/cifar10
title: CIFAR-10
summary: Colour pictures, 32 × 32, 10 classes from airplane to truck: the dataset downloads itself the first time you train, and a network with an Input of [3, 32, 32] learns to tell what a picture shows.
group: data
order: 80
keywords: CIFAR-10, CIFAR, images, картинки, colour, color, цветные, RGB, 32×32, classification, классификация, CNN, convolutional, свёрточная сеть, photo, фотография
---

## What it is

CIFAR-10 is a dataset of small colour pictures, 32 × 32 points. It has 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck. The network gets a picture and learns to tell what it shows.

Each point has three numbers, the red, green and blue channels, each from 0 to 1. That is why the network's Input is [3, 32, 32]: three channels, 32 rows and 32 columns ([Data shapes](start/shapes)).

## Why you need it

- **The next step after MNIST.** Here there are colours, backgrounds and things anywhere in the picture, not one white digit on black.
- **To compare convolutional networks.** There is plenty to compare here: depth, [BatchNorm2d](layer/BatchNorm2d), pooling, [Dropout](layer/Dropout). The [curves](result/curves) show the difference.
- **To try the network on your own photo.** Try it takes an uploaded picture: it is shrunk to 32 × 32, and you see what the network sees ([Try it](result/try)).
- **To see what gets mixed up with what.** In Inside the model, the table of mistakes is labelled with the class names ([Inside the model](result/inside)).

When not to use it: for a first network on pictures, [MNIST](data/mnist) is simpler, and to check only that a network learns, take [Gaussian blobs](data/blobs).

## How to use it

1. On the right, in the Training section, under Data, pick "CIFAR-10" in the Dataset field ([Dataset](train/dataset)). A hint appears under the field: "needs Input [3×32×32]".
2. Build a network with an Input of [3, 32, 32] and a last layer of 10 outputs.
3. Set Samples: how many pictures to take.
4. Press Train. The first time, the server downloads the dataset (about 170 MB); after that it reads it from disk. The dataset's description warns that it is heavy on a CPU. If the server has a graphics card, you can pick it in the Device field ([Device](train/device)).
5. The Data button shows the pictures themselves: the Pictures view, a class filter, and the Columns view with a summary.
6. After training, upload a picture of your own in Try it and open Inside the model.

### Samples (samples)

How many of the 50,000 pictures to take. They are picked at random, but by the seed: the same seed picks the same pictures. A new project starts at 512. Ask for more than 50,000 and you get them all. More in [Samples](train/samples).

Of the pictures taken, a share is held out for [validation](train/validation) (20 % by default) and for the [final test](train/final-test) (10 % by default). Each class is shared out among the parts in its own proportion.

## Limits

- **The Input must be exactly [3, 32, 32].** With any other Input, training does not start: "CIFAR-10 needs an Input of shape [3, 32, 32]; your graph's input is …".
- **At least 10 outputs.** Otherwise: "CIFAR-10 has 10 classes; your network outputs … — make the last layer output at least 10".
- **50,000 pictures.** That is CIFAR-10's training part. The dataset's own test part is not used: the editor's validation and test parts are held out from the same 50,000.
- **The first training needs the internet** and about 170 MB. The server downloads the dataset from its official address only and keeps it on disk.
- **It does not copy into a table of your own.** A row holds 3,072 numbers, and a table holds at most 1,000 columns ([Your data](data/custom)).
- **The online version without a server** does not show the dataset's pictures; the Data window says so. Training there happens in [Google Colab](train/colab), and the notebook downloads the dataset itself ([The online version](start/static-site)).

## How it works

1. **Download.** The server takes the cifar-10-python.tar.gz archive from its official address (www.cs.toronto.edu/~kriz/) and unpacks it into backend/data/cifar10. It reads the five files of the training part, data_batch_1 … data_batch_5: 50,000 pictures with their answers in all.
2. **Picking pictures.** Samples of the 50,000 are taken, in a random order fixed by the seed.
3. **Numbers.** Each channel's brightness of 0…255 is divided by 255 into a number from 0 to 1. The channels come in the order red, green, blue.
4. **Parts.** The pictures are split into training, validation and test so that each class is in every part in its own proportion.

**A picture in Try it** is brought to the Input's size: shrunk by averaging, enlarged by smoothing. If it does not have as many channels as the Input expects, it turns grey, and its brightness is repeated in all three channels. Before it is sent, an uploaded photo is shrunk to 128 points along its longer side.

## Examples

### Simple example: two convolutions {#example-simple}

Two [Conv2d](layer/Conv2d) layers, each followed by a [MaxPool2d](layer/MaxPool2d), shrink the 32 × 32 picture to an 8 × 8 map of 64 channels. A [Flatten](layer/Flatten) lays it out as 4,096 numbers, and a [Linear](layer/Linear) picks the class.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "c1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "a1", "type": "ReLU", "params": {}},
    {"id": "p1", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "c2", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "a2", "type": "ReLU", "params": {}},
    {"id": "p2", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "c1"], ["c1", "a1"], ["a1", "p1"], ["p1", "c2"], ["c2", "a2"], ["a2", "p2"], ["p2", "flat"], ["flat", "fc"], ["fc", "out"]],
  "train": {"dataset": "cifar10", "epochs": 5, "lr": 0.001, "batch_size": 64, "samples": 10000},
  "expect": {"params": 60362, "out": [10], "shapes": {"c1": [32, 32, 32], "p1": [32, 16, 16], "p2": [64, 8, 8], "flat": [4096]}}
}
```

That is 60,362 parameters: 896 and 18,496 in the convolutions, 4,096 · 10 + 10 = 40,970 in the Linear. Two thirds of the weights sit in the last layer. After training, compare on the [curves](result/curves) the accuracy on the training rows with the accuracy on new data: if the first climbs while the second stands still, the network is learning the pictures by heart.

### Advanced example: deeper, with BatchNorm and global pooling {#example-advanced}

Four convolutions with [BatchNorm2d](layer/BatchNorm2d). The two pairs of convolutions are separated by a [MaxPool2d](layer/MaxPool2d), and at the end an [AdaptiveAvgPool2d](layer/AdaptiveAvgPool2d) averages each 8 × 8 map into one number. The Linear gets only 128 numbers, one per channel, and during training [Dropout](layer/Dropout) switches off a quarter of them.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "c1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "b1", "type": "BatchNorm2d", "params": {}},
    {"id": "a1", "type": "ReLU", "params": {}},
    {"id": "c2", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "b2", "type": "BatchNorm2d", "params": {}},
    {"id": "a2", "type": "ReLU", "params": {}},
    {"id": "p1", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "c3", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "b3", "type": "BatchNorm2d", "params": {}},
    {"id": "a3", "type": "ReLU", "params": {}},
    {"id": "p2", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "c4", "type": "Conv2d", "params": {"out_channels": 128, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "b4", "type": "BatchNorm2d", "params": {}},
    {"id": "a4", "type": "ReLU", "params": {}},
    {"id": "gap", "type": "AdaptiveAvgPool2d", "params": {"output_size": [1, 1]}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "drop", "type": "Dropout", "params": {"p": 0.25}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "c1"], ["c1", "b1"], ["b1", "a1"], ["a1", "c2"], ["c2", "b2"], ["b2", "a2"], ["a2", "p1"], ["p1", "c3"], ["c3", "b3"], ["b3", "a3"], ["a3", "p2"], ["p2", "c4"], ["c4", "b4"], ["b4", "a4"], ["a4", "gap"], ["gap", "flat"], ["flat", "drop"], ["drop", "fc"], ["fc", "out"]],
  "train": {"dataset": "cifar10", "epochs": 10, "lr": 0.001, "batch_size": 64, "samples": 20000},
  "expect": {"params": 104298, "out": [10], "shapes": {"c2": [32, 32, 32], "p1": [32, 16, 16], "p2": [64, 8, 8], "c4": [128, 8, 8], "gap": [128, 1, 1], "flat": [128]}}
}
```

That is 104,298 parameters. The convolutions hold 896, 9,248, 18,496 and 73,856, the four BatchNorm2d layers 64, 64, 128 and 256, and the Linear just 128 · 10 + 10 = 1,290. The simple example was the other way round: most of its weights sat in the last layer. Here the weights went into the convolutions, which look at the picture, rather than into a layer that remembers where things lie.

Training is noticeably heavier than in the simple example. Start with fewer Samples and a couple of epochs to make sure the accuracy climbs, then add more.
