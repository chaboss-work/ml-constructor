---
id: train/checkpoints
title: Checkpoints: save and resume
summary: Save checkpoint writes the best epoch's weights on the server; Resume from checkpoint starts the next training from them instead of from random weights.
group: train
order: 150
keywords: checkpoint, resume, save, continue training, best epoch, weights, чекпойнт, контрольная точка, продолжить
---

## What it is

A checkpoint is a file with the network's weights that the server writes by itself during training. The weights are the numbers inside the layers that the network adjusts while it learns. With random weights a network can do nothing; with well-chosen ones it solves the task.

The Checkpoints group of the Training section has two switches:

- **Save checkpoint** — after every epoch on which the network got better, its weights are written to the file;
- **Resume from checkpoint** — the next training starts from the weights in that file, not from random ones.

## Why you need it

- **To train a network further.** Five epochs were not enough. Switch on Resume and train some more: the network starts from what it has already learned, not from scratch.
- **Not to lose the best epoch.** Towards the end of training the accuracy on new data may drop: the network starts memorising its training rows. The checkpoint keeps the weights of the epoch where that accuracy was highest.
- **To try variants from one starting point.** For example, train the same weights further with different [learning rates](train/lr) and compare.

You do not need checkpoints when you compare different networks from scratch: resuming would mix one run into another.

## How to use it

1. Open the Training section of the right panel and find the Checkpoints group at the bottom.
2. Switch on Save checkpoint and press Train.
3. To train the network further, switch on Resume from checkpoint, change the [epochs](train/epochs) or the learning rate if you like, and press Train again.

Both switches are kept in the project. The Defaults button switches both off.

### Save checkpoint (checkpoint) {#save}

Off by default. When it is on, after every full epoch the server compares it with the best epoch of this run:

- by the accuracy on new data, that is, on the [check rows](train/validation);
- if the check is off, by the accuracy on the training rows;
- for a network that predicts a number, by R² (the closer to 1, the better).

If the epoch is better, its weights replace the ones in the file.

After training, the Result section shows the line "Checkpoint: saved · best on new data 0.953". The number is the best accuracy, from 0 to 1. Without the check the line ends in "· best 0.953".

### Resume from checkpoint (resume) {#resume}

Off by default. When it is on, before the first epoch the server looks for this network's checkpoint. If it finds one, the network starts from its weights, and the result shows the line "Resumed: from checkpoint". If not, the network trains from random weights with no warning: then there is no Resumed line.

## Limits

- **One checkpoint per network design, not per project.** The file's name comes from the layers' names and sizes. Two projects with the same network share one checkpoint. Change a layer's size, and it is another network, with its own checkpoint (or none).
- **Every run looks for its best epoch afresh.** Training with Save checkpoint overwrites the file after its very first epoch, even if the earlier checkpoint was better. There is no getting the earlier one back.
- **The checkpoint and Save weights hold different weights.** Save weights downloads, and [Test](train/final-test) checks, the run's weights: the last epoch's, or with [early stopping](train/early-stop) the epoch with the lowest loss. The checkpoint is the epoch with the best accuracy. These may be different epochs.
- **No button downloads the checkpoint.** It stays on the server, in the `backend/data/checkpoints` folder.
- **Only the weights come from the checkpoint.** Epochs are counted from 1 again, the curves start over, and the optimizer (Adam, say) starts with a clean slate too.
- **A checkpoint does not remember its data.** It has no record of which rows and which split the network learned from. If you resume from a checkpoint trained on other data, today's check and test rows may have been training rows for it. Test will not notice.
- **Loaded weights come first.** If the network starts from a [loaded weights file](train/load-weights) (the "Starts from …" strip under the Load weights button), Resume from checkpoint does nothing in that training: a checkpoint cannot overwrite loaded weights.
- **Networks that draw pictures** (autoencoders, VAEs, diffusion): the best epoch is the one with the lowest loss — on the check, or without it on the training rows. The result line is just "Checkpoint: saved", with no number.
- **The online version.** The switches are there, and their values go into the task file for [Colab](train/colab). But the notebook always switches Resume from checkpoint off: earlier runs' checkpoints are kept by the server, and in Colab the network learns from scratch. If Save checkpoint is on, the checkpoint stays on the Colab machine: the notebook downloads only the final weights.

## How it works

The server receives only the switches that are on: `"checkpoint": true` and `"resume": true`.

1. The file's name is a short fingerprint (hash) of the names and sizes of all the network's weights. That is why a checkpoint fits only the same network.
2. With Resume, before training the server looks for the file with that name and loads the weights into the network, straight onto the chosen [device](train/device). If the file does not load (if it is damaged, say), the network quietly keeps its random weights.
3. After every full epoch the server measures the accuracy. If it beats the best in this run, the weights are written to the file. The first epoch is always the best one so far, so the file is updated at once.
4. If no epoch made it into the file — training broke down before the end of the first epoch, for instance — the weights it stopped with are written.

> 10 epochs; the accuracy on new data after epochs 1–4 is 0.91, 0.94, 0.95, 0.93, and never above 0.95 after that. The file is overwritten after epochs 1, 2 and 3 and never changes again. The result shows "best on new data 0.950", while the run's weights come from epoch 10.

## Examples

### Simple example: five more epochs {#example-simple}

The [Concentric shells](data/shells) dataset: points on a plane, the class is the distance from the centre. A straight line cannot separate rings, so a hidden layer is needed.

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
  "train": {"dataset": "shells", "samples": 1000, "epochs": 5, "lr": 0.01, "batch_size": 32, "optimizer": "adam"},
  "expect": {"params": 99, "out": [3]}
}
```

Parameters: 2 · 16 + 16 + 16 · 3 + 3 = 99. Three outputs mean three rings.

1. Open the example. It does not touch the switches: switch on Save checkpoint yourself and press Train. Note "On new data".
2. Switch on Resume from checkpoint and press Train again.
3. The result shows "Resumed: from checkpoint". The loss curve usually starts lower than the first time: the network carried on from the best epoch's weights.

### Advanced example: the best weights as a starting point {#example-advanced}

A network with 203,530 parameters, only 700 [MNIST](data/mnist) training pictures and 30 epochs: towards the end it will most likely start memorising.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 256}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "mnist", "samples": 1000, "epochs": 30, "lr": 0.001, "batch_size": 32, "optimizer": "adam"},
  "expect": {"params": 203530, "out": [10], "shapes": {"fc1": [256]}}
}
```

Parameters: 784 · 256 + 256 + 256 · 10 + 10 = 203,530. Of the 1,000 pictures, 100 go to the test, 200 to the check, 700 to training.

1. Open the example, check the shares (the check at 20 %, the test at 10 %), switch on Save checkpoint and train.
2. Compare "On new data" — the last epoch's weights — with the number on the Checkpoint line. If the checkpoint's is higher, the network overtrained towards the end, and the best weights are in the checkpoint.
3. Switch off Save checkpoint and switch on Resume from checkpoint. Now the file stays as it is, and every run starts from the same best weights.
4. Set Epochs to 5 and the Learning rate to 0.0001 and train. Then try 0.001, again from the best weights, and compare "On new data".
5. Having picked the best variant, press Test: it checks this run's weights.
