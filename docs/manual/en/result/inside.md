---
id: result/inside
title: Inside the model
summary: Three tabs after training: Mistakes shows which classes the network mixes up and where, Activations what the convolutions respond to, and Weights how each layer's weights and gradients change epoch by epoch.
group: result
order: 30
keywords: inside the model, внутри модели, mistakes, ошибки, confusion matrix, матрица ошибок, activations, активации, filters, фильтры, weights, веса, gradients, градиенты, vanishing, затухание, exploding, взрыв, epoch, эпоха
---

## What it is

Inside the model is a box that unfolds in the Result section, under the training curves. It shows not only the final number, but what lies behind it. There are three tabs:

- **Mistakes**: the table of mistakes, the accuracy of each class and the surest mistakes.
- **Activations**: what the convolutional layers see in one example, and the filters of the first convolution.
- **Weights**: how each layer's weights spread and how big its gradients are, epoch by epoch.

Two words for this page:

- An **activation** is what a layer puts out for a given example. For a convolution, it is a set of maps, one per channel.
- A **gradient** is training's hint to each weight: which way to move it and how far. If a layer's gradients are nearly zero, the layer does not learn.

## Why you need it

- **To see what the network gets wrong.** An accuracy of 0.9 can mean that every class is mixed up a little, or that one class is not recognised at all.
- **To find bad data.** The surest mistakes often turn out to be mislabelled or odd examples.
- **To see what the convolutions learned.** The first layer's filters and the activation maps show which strokes and patches the network looks for.
- **To find out why a network does not learn.** If the gradients fade or explode, the Weights tab shows in which layer it began.

## How to use it

1. Train a network ([Training curves and results](result/curves)).
2. Under the curves, click Inside the model: the box unfolds.
3. Pick a tab. For Mistakes and Activations, the server works the data out the first time you open them, while "Looking inside…" shows. Weights were recorded during training and open at once.

If the results carry a warning about gradients, the See the layers button opens the Weights tab straight away.

### Mistakes

At the top: how many rows were measured and what share of them is right. These are the validation rows, which the network did not see during training.

- **The table.** Rows are the right class, columns the network's answer. The number in a cell is how many times that happened. The diagonal holds the right answers, the rest are mistakes. The brighter a mistake's cell, the more often that mix-up happens, the most frequent being the brightest. Column labels are cut to four letters, with the full name in the tooltip. Click a cell off the diagonal to see only those mistakes; All mistakes brings the whole list back.
- **Each class.** The share of right answers for each class, and what it is taken for most often: "taken for 7 4×".
- **The surest mistakes.** The examples the network got wrong most surely: "right → answer · confidence". If the rows are pictures, you see the pictures too. Clicking a mistake opens Activations on that example.

### Activations

One example from the validation rows. The ‹ › arrows step through the examples: "Example 3 of 200". The My drawing button takes the example you last gave in Try it ([Try it](result/try)).

- Above the maps: the example itself (if it is a picture), "Right: …" and "Answer: … · …".
- **The maps.** For each convolution, its most active channels. Each map is scaled to its own range: light is a strong response, dark a weak one. The caption reads like "c1 · 16×28×28 · 16 of 16 channels".
- **The first layer's filters.** The small patterns the first convolution looks for. Grey is 0, light positive, dark negative.

### Epoch (epoch) {#epoch}

The Weights tab shows each layer with weights at one snapshot of training. The Epoch slider picks the snapshot: "before training", "after epoch 1", "after epoch 2" and so on. It starts at the last snapshot. Move it to see how a layer changed.

For each layer:

- **Weights**: a histogram of the weight values, from the smallest to the largest; the ends are written under it.
- **Gradients**: a histogram of the gradients' sizes by order of magnitude, from 1e-12 to 1e2. The further right the bars, the bigger the gradients.
- **Typical gradient**: a line over all the snapshots on a log scale, and the number for the chosen snapshot. Before training there are no gradients yet.

A layer whose gradients fade or explode is highlighted, and a warning with advice stands above the list.

## Limits

- **It needs the version with a server.** In [the online version](start/static-site) the network trains in [Google Colab](train/colab), and the editor has no such box.
- **Mistakes and Activations are only for networks that pick a class**, the same ones that have Try it. Networks that predict a number, and networks on text, tokens and candles, keep only Weights.
- **The table is drawn for up to 20 classes.** With more, the Each class list remains.
- **Up to 48 of the surest mistakes are shown.**
- **With validation off**, Mistakes are measured on the training rows. A note says so: such numbers flatter the network.
- **Only convolutions have maps**: Conv2d layers, including ones inside other layers, such as a block. In a network without convolutions, Activations show only the answer and a note.
- **Up to 16 convolutions and up to 16 channels** of each are shown. Up to 64 filters of the first convolution. If it has neither 1 nor 3 input channels, only the first one of each filter is shown.
- **Weights follow the first 40 layers with weights** and keep at most 31 snapshots. With many epochs, a snapshot is taken every few epochs rather than after each.
- **If the weights were trained on other data** or another split, Mistakes warn you: some of the measured rows may have been training rows, and the numbers look better than they are.

## How it works

**Mistakes.** The server loads the run's weights and builds the rows again with the same seed, so the validation part is the same as in training. The network answers every validation row, and the answers add up to the table.

```python
answer = probs.argmax(dim=1)                    # the network's answer for each row
for r, a in zip(right, answer):
    confusion[r][a] += 1                        # row: the right class, column: the answer
wrong = (answer != right).nonzero().flatten()   # the rows with a mistake
sure = probs[wrong, answer[wrong]]              # how sure the wrong answer was
surest = wrong[sure.argsort(descending=True)][:48]
```

**Activations.** The network runs on one example, and the server keeps the output of each convolution. The strongest channels are picked by the mean size of their values.

**Weights.** During training, the server keeps a record for each layer with weights. A snapshot is taken before the first step and after epochs, and a last one at the end of training. A snapshot holds:

- a weights histogram: 24 equal bins from the smallest weight to the largest;
- a histogram of the last step's gradients: 28 bins of half an order of magnitude, from 1e-12 to 1e2; zeros are counted apart;
- the typical gradient: the root mean square gradient of one weight, averaged over the steps since the last snapshot.

The warnings' rules:

- **exploding**: a layer's typical gradient is above 10, or its gradients stopped being numbers;
- **fading**: at the last snapshot, a layer nearer the input has a typical gradient 1,000 times smaller than the loudest layer's, or none at all.

The record only reads weights and gradients: training goes exactly as it would without it.

## Examples

### Simple example: mistakes and maps on MNIST {#example-simple}

One [Conv2d](layer/Conv2d) with six 5 × 5 filters and no padding, then a [MaxPool2d](layer/MaxPool2d).

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "c1", "type": "Conv2d", "params": {"out_channels": 6, "kernel_size": 5, "stride": 1, "padding": 0}},
    {"id": "a1", "type": "ReLU", "params": {}},
    {"id": "p1", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "c1"], ["c1", "a1"], ["a1", "p1"], ["p1", "flat"], ["flat", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "epochs": 3, "lr": 0.001, "samples": 5000},
  "expect": {"params": 8806, "out": [10], "shapes": {"c1": [6, 24, 24], "p1": [6, 12, 12], "flat": [864]}}
}
```

That is 8,806 parameters: 6 · 25 + 6 = 156 in the convolution and 864 · 10 + 10 = 8,650 in the Linear.

After training, open Inside the model:

1. **Mistakes.** Find the brightest cell off the diagonal and click it: which digits does the network mix up, and do they really look alike?
2. **Activations.** Click one of the mistakes. The six maps of c1 show where each filter responded on that digit. Below them are the six 5 × 5 filters.
3. **Weights.** Move the Epoch slider from "before training" to the last epoch: how did c1's weights histogram change?

### Advanced example: fading gradients {#example-advanced}

Six hidden layers in a row, each a [Linear](layer/Linear) of 64 and a [Sigmoid](layer/Sigmoid). Sigmoid squeezes the signal, and on the way back the gradient reaching the first layers can become very small.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "l1", "type": "Linear", "params": {"out_features": 64}},
    {"id": "s1", "type": "Sigmoid", "params": {}},
    {"id": "l2", "type": "Linear", "params": {"out_features": 64}},
    {"id": "s2", "type": "Sigmoid", "params": {}},
    {"id": "l3", "type": "Linear", "params": {"out_features": 64}},
    {"id": "s3", "type": "Sigmoid", "params": {}},
    {"id": "l4", "type": "Linear", "params": {"out_features": 64}},
    {"id": "s4", "type": "Sigmoid", "params": {}},
    {"id": "l5", "type": "Linear", "params": {"out_features": 64}},
    {"id": "s5", "type": "Sigmoid", "params": {}},
    {"id": "l6", "type": "Linear", "params": {"out_features": 64}},
    {"id": "s6", "type": "Sigmoid", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "flat"], ["flat", "l1"], ["l1", "s1"], ["s1", "l2"], ["l2", "s2"], ["s2", "l3"], ["l3", "s3"], ["s3", "l4"], ["l4", "s4"], ["s4", "l5"], ["l5", "s5"], ["s5", "l6"], ["l6", "s6"], ["s6", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "epochs": 5, "lr": 0.01, "samples": 2000},
  "expect": {"params": 71690, "out": [10], "shapes": {"flat": [784], "l1": [64], "l6": [64]}}
}
```

That is 71,690 parameters: 50,240 in l1, 4,160 in each of l2–l6 and 650 in fc.

After training, open Inside the model → Weights and compare the "typical gradient" line of l1 with that of fc. If the first layers' gradient is 1,000 times smaller than the loudest layer's, the editor warns that the gradients fade and highlights those layers.

Then replace every Sigmoid with [ReLU](layer/ReLU) and train again. Compare l1's gradients with the earlier run, and see whether the curves changed ([Training curves and results](result/curves)).
