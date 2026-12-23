---
id: train/run-once
title: The Run once button
summary: Run once passes two random examples through the network a single time and shows what comes out: the shape, the spread of the numbers, the first values and the time of the forward pass.
group: train
order: 30
keywords: run once, прогнать, forward pass, прямой проход, random inputs, NaN, infinity, time, check the network
---

## What it is

**Run once** is the button in the top bar between Build and Train.

The server builds the network with its starting weights, not trained yet. Then it feeds the network two random examples and passes them forward once, from [Input](layer/Input) to [Output](layer/Output). This trip of the data through the network is called the forward pass. The Result section then shows what came out: the output's shape, the mean, spread and range of its numbers, its first numbers and how long the pass took.

The network learns nothing here: the weights do not change, and no gradients are computed.

## Why you need it

- **To make sure the network really works.** [Build](train/build) only works out the shapes, while Run once really pushes numbers through every PyTorch layer.
- **To check a network that cannot train here.** For example, a network with several inputs (unless it is a diffusion model) cannot be trained on this server, but it can be run once.
- **To look at an untrained network's output.** How big the numbers are, and whether any of them is NaN ("not a number") or infinite.
- **To learn how long one forward pass takes** for two examples on the server's processor.

## How to use it

1. Put a graph together on the canvas.
2. Press **Run once** in the top bar. While the server works, the button reads "Running…".
3. Look at the **Result** section.

The button is unavailable while the canvas is empty, while a build, a training run or an earlier run is going on, and for a network of more than 25 million parameters. For such a network the button's tooltip says: "Real size: too big to run here — the mini version runs".

### What the Result shows {#result}

- **"Run once · … ms · 131 parameters"**: the time of the forward pass in milliseconds and the network's number of parameters. The time depends on the network and on the computer the server runs on.
- **"In:"**: every input of the network with its name and shape, such as `in [4]`. Hover over an input: its tooltip tells what filled it, "random numbers", "random token ids" or "random steps".
- **"Out:"**: the output's shape and the numbers of the first of the two examples: the mean, the spread (standard deviation), and "from" the smallest "to" the largest.
- **The first numbers of the output**: up to the first eight numbers of the first example.
- **"Some outputs are not finite numbers (NaN or infinity)."**: this line appears when the output holds such numbers. The mean, the spread and the range are then worked out from the finite numbers only.

The run's result stays until you change the graph. Run once does not clear the build's result or the training's outcome.

## Limits

- **Only with a server.** The online site has no such button: there is no PyTorch there to compute the network. More in [The online version](start/static-site).
- **Up to 25 million parameters**, as for training.
- **The weights are the starting ones.** Run once always takes the weights training would start from. It uses neither trained nor [loaded](train/load-weights) weights. To see how a trained network answers, open [Try the model](result/try).
- **The inputs are random, not from the dataset.** So the output says nothing about whether the network solves its task well. It only shows that the network computes and what numbers come out of it before training.
- **The time is the forward pass alone.** It leaves out building the network, sending the data over the network and any training. It is the time of two examples on the server's processor, even if your training runs on a GPU.
- **Errors.** If the network does not build or PyTorch cannot compute it, a message appears in the Result and a card with the explanation in the [Problems](check/diagnosis) panel.

## How it works

The editor sends the server the same graph as for training. The server then:

1. **Checks the size.** First it counts the parameters without making any weights. With more than 25 million, it answers with an error. It does not check here whether the network can be trained: a network that cannot train can still be run once.
2. **Builds the network** from the random seed (`seed`, 0 by default). The same seed gives the same starting weights a training run would begin with.
3. **Switches to evaluation mode** (`eval`). In it [Dropout](layer/Dropout) zeroes nothing, and normalization layers such as [BatchNorm1d](layer/BatchNorm1d) work as they do in the check after training.
4. **Prepares a batch of two examples for every input**, from the seed as well. What fills an input depends on where it leads (see below).
5. **Runs the forward pass without gradients** and times it.
6. **Sums up the first example:** the output's shape without the batch axis, the mean, the spread, the smallest and the largest number, the first eight numbers and whether any of them is not finite.

What fills the inputs:

- **"random token ids"** when the input leads into an [Embedding](layer/Embedding): whole numbers from 0 to the vocabulary size minus one;
- **"random steps"** when the input is a diffusion step, that is, it leads into a [TimestepEmbedding](layer/TimestepEmbedding) or into a layer's "timestep" input: whole steps from 0 to 999, or to that layer's number of steps minus one; when the TimestepEmbedding's "Time factor" is 100 or more, the steps are fractions from 0 to 1;
- **"random numbers"** in every other case: normal noise, numbers with mean 0 and spread 1.

```python
import torch

g = torch.Generator().manual_seed(0)
x = torch.randn(2, 4, generator=g)     # two examples of 4 numbers
model.eval()
with torch.no_grad():
    y = model(x)                       # one forward pass
first = y[0].flatten()                 # the first example
print(list(y.shape[1:]), first.mean(), first.std(), first.min(), first.max(), first[:8])
```

## Examples

### Simple example: running a small network once {#example-simple}

A network for [Gaussian blobs](data/blobs): 4 numbers in, 16 hidden features, 3 classes out.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [4]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 16}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "blobs", "epochs": 5, "lr": 0.01, "batch_size": 32, "samples": 512, "optimizer": "adam"},
  "expect": {"params": 131, "out": [3], "shapes": {"fc1": [16], "fc2": [3]}}
}
```

It has (4 · 16 + 16) + (16 · 3 + 3) = 80 + 51 = 131 parameters. Press Run once. The Result shows:

- the line "Run once · … ms · 131 parameters";
- "In: in [4]", with "random numbers" in the input's tooltip;
- "Out: [3]" with the mean, spread and range of the three numbers;
- those three numbers themselves in the line of first numbers.

These are the untrained network's scores for the three classes, for a random input. Press Run once again: the numbers are the same, because the weights and the inputs come from the same seed. After training the network would give other scores, but Run once does not show them: it always takes the starting weights.

### Advanced example: a network with two inputs that cannot train here {#example-advanced}

This network has two inputs: a 28×28 picture and a class number. The picture is flattened into a vector and squeezed into 64 features. The class number becomes a vector of 16 numbers through an Embedding layer. Then a [Concat](layer/Concat) joins both vectors, and the last layer gives 10 numbers.

```mlc-graph
{
  "nodes": [
    {"id": "img", "type": "Input", "params": {"shape": [1, 28, 28], "name": "image"}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "fc_img", "type": "Linear", "params": {"out_features": 64}},
    {"id": "lbl", "type": "Input", "params": {"shape": [1], "name": "label"}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 10, "embedding_dim": 16}},
    {"id": "flat2", "type": "Flatten", "params": {}},
    {"id": "cat", "type": "Concat", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["img", "flat"], ["flat", "fc_img"], ["lbl", "emb"], ["emb", "flat2"], ["fc_img", "cat"], ["flat2", "cat"], ["cat", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "epochs": 3, "lr": 0.001, "batch_size": 64, "samples": 2000, "optimizer": "adam"},
  "expect": {"params": 51210, "out": [10], "shapes": {"fc_img": [64], "emb": [1, 16], "flat2": [16], "cat": [80]}}
}
```

It has 50,240 parameters in fc_img (784 · 64 + 64), 160 in emb (10 · 16, an Embedding has no biases) and 810 in fc (80 · 10 + 10), 51,210 in all.

The Train button is unavailable for this network. Training here learns from one input or by the diffusion scheme, and this network has two inputs of another kind. The reason is in the button's tooltip and in the Result, where the button "Run once instead" waits too.

Press Run once. The "In:" line shows two inputs, `image [1×28×28]` and `label [1]`. Their tooltips differ:

- image: "random numbers", normal noise instead of a picture;
- label: "random token ids", whole numbers from 0 to 9, because this input leads into an Embedding with a vocabulary of 10 rows.

"Out: [10]" shows that both inputs got through to the end and the network gives 10 numbers. Such a network can also be [exported](train/export) and trained in your own PyTorch code.
