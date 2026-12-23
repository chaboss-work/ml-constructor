---
id: data/mnist
title: MNIST (digits)
summary: Handwritten digits, 28 × 28 grayscale, 10 classes: the dataset downloads itself the first time you train, and a network with an Input of [1, 28, 28] learns to tell the digit.
group: data
order: 70
keywords: MNIST, digits, цифры, handwritten, рукописные, images, картинки, 28×28, classification, классификация, CNN, convolutional, свёрточная сеть, drawing, рисунок
---

## What it is

MNIST is a dataset of handwritten digits from 0 to 9. Each picture is 28 × 28 points in shades of grey: a white digit on a black background. The network gets a picture and learns to tell which digit it shows. There are 10 classes.

The brightness of each point reaches the network as a number from 0 (black) to 1 (white). That is why the network's Input is [1, 28, 28]: one brightness channel, 28 rows and 28 columns ([Data shapes](start/shapes)).

## Why you need it

- **A first real task on pictures.** The pictures are small and grey, so the networks here are small too.
- **To compare networks on one task.** A single [Linear](layer/Linear), a network with a hidden layer and a convolutional network all learn the very same digits.
- **To draw a digit yourself.** In Try it you draw a digit with the mouse, and the "What the network sees" box shows what your drawing became ([Try it](result/try)).
- **To see what the network mixes up.** Inside the model has a 10 × 10 table of mistakes and the surest mistakes, with their pictures ([Inside the model](result/inside)).

The library also has models that learn to draw from the same digits: "Digit VAE (draws digits)" and "Digit diffusion (draws digits)" ([The architecture library](canvas/palette#architectures)).

When not to use it: to check only that a network learns, take [Gaussian blobs](data/blobs): they fit any Input and download nothing. Colour pictures are in [CIFAR-10](data/cifar10).

## How to use it

1. On the right, in the Training section, under Data, pick "MNIST (digits)" in the Dataset field ([Dataset](train/dataset)). A hint appears under the field: "needs Input [1×28×28]".
2. Build a network with an Input of [1, 28, 28] and a last layer of 10 outputs. The library on the left has "Simple CNN" and "ResNet" ready with that Input.
3. Set Samples: how many pictures to take.
4. Press Train. The first time, the server downloads the dataset (about 11 MB); after that it reads it from disk.
5. The Data button shows the pictures themselves. The Pictures view is a grid of digits, the class filter keeps one digit, and the Columns view sums up the brightness. "Edit as my dataset" makes the pictures your own table ([Your data](data/custom)).
6. After training, draw a digit in Try it and open Inside the model.

### Samples (samples)

How many pictures to take. They are picked at random, but by the seed: the same seed picks the same pictures. A new project starts at 512. Ask for more than the dataset holds and you get the whole dataset. More in [Samples](train/samples).

Of the pictures taken, a share is held out for [validation](train/validation) (20 % by default) and for the [final test](train/final-test) (10 % by default). Each digit is shared out among the parts in its own proportion.

## Limits

- **The Input must be exactly [1, 28, 28].** With any other Input, training does not start: "MNIST needs an Input of shape [1, 28, 28]; your graph's input is …". Even a flat [784] does not fit: flatten the picture inside the network with a [Flatten](layer/Flatten) layer.
- **At least 10 outputs.** Otherwise: "MNIST has 10 classes; your network outputs … — make the last layer output at least 10". Extra outputs simply never turn out to be the right answer.
- **The first training needs the internet.** The server downloads the dataset from its official address only and keeps it on disk.
- **A copy in your own table** takes 785 columns (784 points and the class), so it holds at most 1,273 rows.
- **The online version without a server** does not show the dataset's pictures; the Data window says so. Training there happens in [Google Colab](train/colab), and the notebook downloads the dataset itself ([The online version](start/static-site)).

## How it works

1. **Download.** The server takes two files of MNIST's training part from its official mirror (ossci-datasets.s3.amazonaws.com/mnist/): train-images-idx3-ubyte.gz with the pictures and train-labels-idx1-ubyte.gz with the answers. The files are kept in backend/data/mnist and read from disk the next time.
2. **Picking pictures.** Samples of them are taken, in a random order fixed by the seed.
3. **Numbers.** A brightness of 0…255 is divided by 255 into a number from 0 to 1. The picture gets a channel axis: [1, 28, 28].
4. **Parts.** The pictures are split into training, validation and test so that each digit is in every part in its own proportion.

```python
g = torch.Generator().manual_seed(seed)
pick = torch.randperm(len(images), generator=g)[:samples]
x = images[pick] / 255.0      # brightness 0 … 1
x = x.unsqueeze(1)            # [n, 1, 28, 28]
```

**A drawing in Try it** is prepared the way the MNIST digits themselves once were: white on black (a drawing with light edges is turned around), the digit cut out by its ink, fitted into 20 × 20 keeping its proportions, and placed with its centre of mass at the centre of the 28 × 28 field. A drawing is prepared this way only when the dataset is MNIST and the Input is [1, 28, 28].

## Examples

### Simple example: a single Linear {#example-simple}

The simplest network for digits: a [Flatten](layer/Flatten) lays the picture out as 784 numbers, and one [Linear](layer/Linear) gives 10 scores, one per digit.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "flat"], ["flat", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "epochs": 5, "lr": 0.01, "samples": 10000},
  "expect": {"params": 7850, "out": [10], "shapes": {"flat": [784]}}
}
```

That is 7,850 parameters: 784 · 10 weights and 10 biases. A digit's score is a weighted sum of all 784 points, so every digit has its own 784 weights, one per point of the picture. Train the network, draw a few digits in Try it, and open Inside the model → Mistakes: which digits get mixed up most?

### Advanced example: a convolutional network {#example-advanced}

This is how the library's "Simple CNN" is built. Two [Conv2d](layer/Conv2d) layers look for strokes and their combinations, [BatchNorm2d](layer/BatchNorm2d) keeps the numbers at a handy scale, and [MaxPool2d](layer/MaxPool2d) halves the map along each side. During training, [Dropout](layer/Dropout) switches off a quarter of the numbers before the last layer, so the network does not learn the pictures by heart.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "c1", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "b1", "type": "BatchNorm2d", "params": {}},
    {"id": "a1", "type": "ReLU", "params": {}},
    {"id": "p1", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "c2", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "b2", "type": "BatchNorm2d", "params": {}},
    {"id": "a2", "type": "ReLU", "params": {}},
    {"id": "p2", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 64}},
    {"id": "a3", "type": "ReLU", "params": {}},
    {"id": "drop", "type": "Dropout", "params": {"p": 0.25}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "c1"], ["c1", "b1"], ["b1", "a1"], ["a1", "p1"], ["p1", "c2"], ["c2", "b2"], ["b2", "a2"], ["a2", "p2"], ["p2", "flat"], ["flat", "fc1"], ["fc1", "a3"], ["a3", "drop"], ["drop", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "mnist", "epochs": 5, "lr": 0.001, "batch_size": 64, "samples": 20000},
  "expect": {"params": 105962, "out": [10], "shapes": {"c1": [16, 28, 28], "p1": [16, 14, 14], "p2": [32, 7, 7], "flat": [1568]}}
}
```

That is 105,962 parameters. The convolutions hold 160 and 4,640, the BatchNorm2d layers 32 and 64, and nearly all the rest is the first Linear: 1,568 · 64 + 64 = 100,416. The last Linear holds 650.

After training, open Inside the model → Activations: it shows what the convolutions' channels respond to in the chosen digit. The Mistakes tab shows the 10 × 10 table and the digits the network got wrong most surely.
