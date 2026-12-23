---
id: train/dataset
title: Dataset
summary: The dataset is the data a network learns from. There are eight kinds here: three made-up sets, MNIST, CIFAR-10, your text, your table and candles.
group: train
order: 40
keywords: dataset, датасет, data, данные, MNIST, CIFAR-10, blobs, shells, tokens, text, table, candles, rows, classes
---

## What it is

A **dataset** is the set of examples a network learns from. Each example is one row: what goes into the network and which answer is right. For MNIST a row is a picture of a digit and the digit itself. For a table it is the values of the columns and the value of the target column.

The **Dataset** field is the first one in the **Training** section on the right, in the **Data** group. Under it you see what input the dataset needs, such as "needs Input [1×28×28]".

## Why you need it

A network learns only what is in its data. The dataset sets the task: tell clouds of points apart, continue a text, recognize digits or predict a number from a table.

The datasets differ in difficulty. On the simple made-up ones you see within seconds whether the network learns at all. On MNIST and CIFAR-10 you can compare architectures on real pictures. Your own text and your own table let the network learn from your data.

## How to use it

1. Pick a dataset in the **Dataset** list. Hovering over an entry shows its description.
2. Make the network's input and output fit it: the shape of the [Input](layer/Input) must suit the dataset, and the number of outputs the number of classes.
3. Set [Samples](train/samples): how many examples to make or take.
4. Press the **Data** button under the field. The [Data](window/data) window opens with real rows of this dataset, as your network will see them. For "Your data", that window is where you open a file or paste a table.

The "?" next to the field opens the manual's topic on the chosen dataset.

### The eight datasets {#list}

| Dataset | What a row holds | What the network needs |
|---|---|---|
| [Gaussian blobs](data/blobs) | a point near its class's centre | any input shape; as many outputs as classes |
| [Concentric shells](data/shells) | a point on a shell: the bigger the class, the bigger the radius | any input shape; a hidden layer |
| [Next token](data/tokens) | a sequence of ids repeating a pattern; the answer is the next id | Input [L] with L at least 3, and an Embedding |
| [Your text](data/text) | a piece of your text; the answer is the next character or token | Input [L], an Embedding and an LM head |
| [Your data](data/custom) | a row of your table; the answer is the target column | an input as wide as the feature columns |
| [Candles](data/candles) | a window of the latest price candles; the answer is what the price does a few candles later | an input the size of the window |
| [MNIST (digits)](data/mnist) | a handwritten 28×28 grayscale digit | Input [1, 28, 28] and at least 10 outputs |
| [CIFAR-10](data/cifar10) | a 32×32 colour picture | Input [3, 32, 32] and at least 10 outputs |

"Candles" is a learning example, not a trading system and not financial advice.

### How to choose {#choose}

- **To check that a network learns at all**: Gaussian blobs. Straight boundaries separate the classes, so any network learns them fast.
- **To show why a hidden layer is needed**: Concentric shells. The boundary between classes is a circle, and one [Linear](layer/Linear) is not enough.
- **A language model in miniature**: Next token, and on your own words, Your text.
- **Real pictures**: MNIST. CIFAR-10 is harder and trains slowly on a processor.
- **Your own data**: Your data, a CSV, TSV or JSON table.

## Limits

- **The dataset and the network must fit each other.** The live check compares them after every edit and shows a mismatch in the [Problems](check/diagnosis) panel. For instance, if a network's input has another shape when MNIST is chosen, a card says "MNIST needs an Input of shape [1, 28, 28]…", with the fixes "Set the Input to 1×28×28, as MNIST needs" and "Use Gaussian blobs instead (they fit any shape)". With fewer than 10 outputs, the card offers to widen the last layer, one output per class.
- **The number of classes comes from the network.** For blobs, shells and next token there are as many classes as the network has outputs. MNIST and CIFAR-10 have 10 classes; with more outputs the extra ones are simply never the right answer.
- **The server downloads MNIST and CIFAR-10** the first time they are used, from their official addresses only: about 11 MB and about 170 MB. After that they come from a folder on the server. The first time, the server needs the internet.
- **No more rows than there are.** The Samples field allows 16 to 100,000, but MNIST gives at most 60,000 pictures and CIFAR-10 at most 50,000.
- **Your own data has size limits:** a table up to 10,000 rows, 1,000 columns and 1,000,000 cells; a text up to 1,000,000 characters.
- **Training does not start without data.** With "Your data" and no rows, "Your text" and no text, or "Candles" and no table, the editor sends nothing and tells you what to add.
- **Changing the dataset clears the last training's outcome** in the Result. The trained networks stay in [Try the model](result/try).

## How it works

The editor sends the server the dataset's name and whatever it needs: the number of rows, your text or your table. The server makes the rows itself, before training:

1. **It finds the input shape and the number of classes.** The shape comes from the Input. The number of classes is the width of the network's output: the server passes a zero example through it and counts the numbers that come out.
2. **It makes the rows.** It generates the made-up datasets from the random seed (`seed`, 0 by default): the same seed gives the same rows. From MNIST and CIFAR-10 it takes random pictures, also by the seed, and divides the pixel brightness by 255 so the numbers lie between 0 and 1.
3. **It splits the rows into three parts:** [training](train/overview), the [check on new data](train/validation) and the [final test](train/final-test). Ordinary rows are split so that every class keeps its share in every part. A text is split in whole pieces, so that the check never holds a near-copy of a training row. Candles are split in time order: the check and the test come after the training part, and a few windows before each held-out part are left out.

The made-up datasets' formulas:

- **Blobs:** each class k has a random centre c_k whose numbers are normal noise with mean 0 and spread 1. A row of class k is x = c_k + 0.5 · ε, where ε is the same kind of noise.
- **Shells:** a row of class k is x = (k + 1) · u + 0.15 · ε, where u is a random direction of length 1. Class 0 lies at distance 1 from the origin, class 1 at distance 2, and so on.
- **Next token:** each row has its own random pattern of 2 to 4 ids. It repeats along the whole length L, and the answer is the id that comes next.

```python
import torch

g = torch.Generator().manual_seed(0)                    # the seed
centers = torch.randn(num_classes, *in_shape, generator=g)
y = torch.randint(0, num_classes, (n,), generator=g)    # every row's class
X = centers[y] + 0.5 * torch.randn(n, *in_shape, generator=g)   # "Gaussian blobs"
```

## Examples

### Simple example: blobs and shells for one network {#example-simple}

A network without a hidden layer: two numbers in, three class scores out.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [2]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc"], ["fc", "out"]],
  "train": {"dataset": "blobs", "epochs": 10, "lr": 0.01, "batch_size": 32, "samples": 512, "optimizer": "adam"},
  "expect": {"params": 9, "out": [3], "shapes": {"fc": [3]}}
}
```

It has 2 · 3 + 3 = 9 parameters. Three outputs mean three classes.

1. Train it on **Gaussian blobs**. Straight lines separate the classes, and straight boundaries are exactly what this network draws. The accuracy on new data should rise high.
2. Switch the dataset to **Concentric shells** and train again. Now the class is the distance from the centre: an inner circle, a ring around it and another ring. Straight boundaries cannot cut a ring out, so the accuracy stays clearly lower.
3. Put a hidden layer between the Input and the last Linear: a Linear with 32 outputs followed by a [ReLU](layer/ReLU). The network can then draw curved boundaries, and it learns the shells better.

### Advanced example: a convolutional network on MNIST {#example-advanced}

Two "convolution + pooling" pairs for handwritten digits. A padding of 1 keeps the picture's size after a convolution, and the pooling halves it.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "conv1", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 3, "padding": 1}},
    {"id": "act1", "type": "ReLU", "params": {}},
    {"id": "pool1", "type": "MaxPool2d", "params": {"kernel_size": 2}},
    {"id": "conv2", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "padding": 1}},
    {"id": "act2", "type": "ReLU", "params": {}},
    {"id": "pool2", "type": "MaxPool2d", "params": {"kernel_size": 2}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv1"], ["conv1", "act1"], ["act1", "pool1"], ["pool1", "conv2"], ["conv2", "act2"], ["act2", "pool2"], ["pool2", "flat"], ["flat", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "epochs": 5, "lr": 0.001, "batch_size": 64, "samples": 5000, "optimizer": "adam"},
  "expect": {"params": 20490, "out": [10], "shapes": {"conv1": [16, 28, 28], "pool1": [16, 14, 14], "conv2": [32, 14, 14], "pool2": [32, 7, 7], "flat": [1568]}}
}
```

The shapes node by node: `16×28×28` → `16×14×14` → `32×14×14` → `32×7×7` → `1568` → `10`. It has 160 parameters in conv1 (1 · 16 · 3 · 3 + 16), 4,640 in conv2 (16 · 32 · 3 · 3 + 32) and 15,690 in fc (1,568 · 10 + 10), 20,490 in all.

What happens to the data:

- The server takes 5,000 random pictures out of 60,000. The test part gets 500 pictures, the check 1,000, training 3,500. Every digit takes the same share of each part as of all 5,000 pictures.
- A batch of 64 gives 55 steps per epoch, 275 steps over 5 epochs.
- Press Data: the window shows real rows of the dataset for this network.

Now switch the dataset to **CIFAR-10**. The live check at once shows a card: this dataset needs Input [3, 32, 32]. Press the fix "Set the Input to 3×32×32, as CIFAR-10 needs". The shapes are worked out again by themselves: the picture is in colour and bigger, so the vector after the Flatten gets longer and the parameters grow. The first training downloads CIFAR-10 to the server, about 170 MB. This dataset trains longer: its description says it is slow on a processor.
