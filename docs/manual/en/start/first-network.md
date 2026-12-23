---
id: start/first-network
title: Your first network, step by step
summary: Build a five-node network that reads handwritten digits, look at its shapes and parameters, and train it on the MNIST dataset.
group: start
order: 20
keywords: first network, start, tutorial, step by step, MNIST, digits, classifier, getting started, первая сеть, урок, пошагово, цифры
kind: guide
---

## What you will build

A network that looks at a picture of a handwritten digit, 28 × 28 dots in size, and says which digit it is, from 0 to 9. It has five nodes:

1. **Input**: the input, one picture of shape 1 × 28 × 28 (one brightness channel, 28 rows, 28 columns).
2. **Linear with 64 outputs**: a dense layer. Each of its 64 output numbers is a weighted sum of all 784 dots of the picture, plus an offset.
3. **ReLU**: an activation function that zeroes out negative numbers. Without it, two Linear layers in a row would work like one.
4. **Linear with 10 outputs**: one score per digit. The digit with the highest score is the network's answer.
5. **Output**: the network's answer.

You will train it on the [MNIST](data/mnist) dataset: pictures of handwritten digits with the right answers.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "hidden", "type": "Linear", "params": {"out_features": 64}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "scores", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["image", "hidden"], ["hidden", "act"], ["act", "scores"], ["scores", "out"]],
  "train": {"dataset": "mnist", "epochs": 3, "lr": 0.01, "batch_size": 64, "samples": 512},
  "expect": {"params": 50890, "out": [10], "shapes": {"image": [1, 28, 28], "hidden": [64], "act": [64], "scores": [10]}}
}
```

If you would rather not build it by hand, press "Open in the editor" under the diagram: the network opens as a new project. Building it yourself teaches you more, though: you see how the editor works.

## Build the network

### 1. Start an empty project {#new}

Press **New** in the header. If the open project has unsaved changes, the editor asks whether it may replace them. The canvas becomes empty and the project is called "Untitled".

### 2. Add the input {#input}

In the palette on the left, in the Layers list, find the "Input / output" family and click **Input**. You can also type `input` into the "Search layers…" box above the list. The node appears on the canvas, already selected, and its settings open on the right.

The Shape field already holds `1, 28, 28`, exactly what MNIST needs. Leave it as it is. More about the shape is in [Input](layer/Input#shape).

### 3. Add the layers one after another {#chain}

The handiest way to build a chain is the right-click menu: it puts the new layer right under the chosen node and draws the connection to it by itself.

1. Right-click the Input node and choose "Insert a layer after…".
2. Type `linear` and press Enter. A Linear appears under Input, already connected to it. Its "Out features" setting is 64 by default; keep it.
3. Right-click the Linear, "Insert a layer after…", type `relu` and click **ReLU** in the list. Enter will not do here: it takes the first layer in the list, and LeakyReLU comes first.
4. Right-click the ReLU, "Insert a layer after…", type `linear`, Enter. In this second Linear's "Out features" field on the right, put 10.
5. Right-click the second Linear, "Insert a layer after…", type `output`, Enter.

You get a column of five nodes, each under the one before. If it does not fit on the screen, press F ("Fit to the screen").

> You can also draw a connection with the mouse: drag from the bottom port (the circle at the bottom of a node) to another node. The nodes that fit light up as you drag. More in [connections](edge/connections).

### 4. Look at the shapes {#shapes}

The bottom of each node shows the shape of its output. The editor works the shapes out again after every change:

| Node | Output shape | What it means |
|---|---|---|
| Input | 1×28×28 | one picture |
| Linear | 64 | 64 numbers |
| ReLU | 64 | the same 64 numbers, negatives zeroed |
| Linear | 10 | 10 scores, one per digit |

Linear works on a vector, a flat list of numbers, while Input gives a picture with three axes. The connection between them is set to [Auto](edge/auto) and flattens the picture into a vector of 1 · 28 · 28 = 784 numbers by itself. You do not need to do anything for that. What shapes are and how they change from layer to layer is told in [data shapes](start/shapes).

## Check and train

### 5. Press Build {#build}

The **Build** button in the header builds the whole network. In the right panel, in the Result section, you will see "Parameters": how many numbers the network will tune while it trains. Here there are 50,890:

- the first Linear: 784 · 64 weights + 64 offsets = 50,240;
- the second Linear: 64 · 10 + 10 = 650;
- Input, ReLU and Output have no parameters.

If something is wrong, the Problems panel at the bottom left of the canvas explains what and offers a fix ([checking the network](check/diagnosis)).

### 6. Choose the data {#data}

In the right panel, open the Training section. In the Data group, in the Dataset field, choose "MNIST (digits)". A hint appears under the field, "needs Input [1×28×28]", and ours is exactly that. A new project has "Gaussian blobs" in that field: made-up points the editor creates by itself.

Leave the rest as it is. A new project starts with these settings:

| Setting | Value | What it is |
|---|---|---|
| [Epochs](train/epochs) | 3 | how many times the network goes through all the training rows |
| [Learning rate](train/lr) | 0.01 | how big each step of learning is |
| [Batch size](train/batch) | 64 | how many pictures the network sees in one step |
| [Samples](train/samples) | 512 | how many pictures to take from the dataset |
| [Optimizer](train/optimizer) | Adam | the rule that moves the weights |

Of the rows taken, 20% are held out for the [check on new data](train/validation) and 10% more for the [final test](train/final-test). The network does not train on them.

### 7. Press Train {#train}

The **Train** button in the header starts training. While it runs, the button reads "Training · NN%", the bottom right of the canvas shows the step and the epoch, and the [loss and accuracy curves](result/curves) grow in the Result section. The loss is a number that shows how wrong the network is: as the network learns, the loss falls.

When training is over, the accuracy appears on the Output node and in the Result section: "On new data" is on the held-out pictures the network never saw, and "On training rows" is on the ones it trained on.

MNIST downloads by itself the first time it is used, about 11 MB, so the first training takes a moment to start.

> The online version, with no server, has no Train button. In its place is **Train in Colab**: it saves a task file and opens a Google Colab notebook that trains this network ([the online version and the full version](start/static-site)).

## What next

- **Train longer.** Set Samples to 4096 and Epochs to 5 and train again: the network sees more digits. Compare the accuracy on new data before and after.
- **Try the network.** Draw a digit with the mouse and see what the network answers ([try the model](result/try)).
- **Look inside.** See what each layer sees ([inside the model](result/inside)).
- **Keep your work.** The project is saved in the browser by itself, but the **Save** button (Ctrl+S) puts it in the project list under its name ([projects](canvas/projects)).
- **Take a convolutional network.** It looks at neighbouring dots of the picture together. An example with [Conv2d](layer/Conv2d) is in [data shapes](start/shapes).
- **Take the code.** In the full version, the "Export .py" button in the Training section gives you this network as a file for PyTorch ([export](train/export)).
