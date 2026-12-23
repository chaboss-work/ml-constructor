---
id: train/early-stop
title: Early stopping
summary: Stops training once the loss on new data has not improved for a few epochs in a row, and keeps the weights of the best epoch.
group: train
order: 130
keywords: early stopping, early_stop, patience, stop training, best epoch, overfitting, ранняя остановка, терпение, лучшая эпоха
---

## What it is

Early stopping watches the network's loss on the [check rows](train/validation), the rows it does not learn from. The loss is a number that says how wrong the network is: the smaller, the better. If for several epochs in a row the loss on those rows has not dropped below its best, training stops ahead of time, and the network gets the weights of the epoch where the loss was lowest.

The number in the field is the "patience": how many epochs without improvement to wait.

## Why you need it

- **Not to overtrain the network.** At first the loss on new data falls along with the training loss. Then the network starts memorising its training rows, and the loss on new data goes up. Early stopping catches that moment by itself.
- **No guessing the number of epochs.** You can set epochs with room to spare: the extra ones are not run, and the weights come from the best epoch, not from the last.
- **To save time.** Epochs that no longer help are not spent.

You do not need early stopping when there are few epochs and the loss on new data keeps falling to the very end. Without the [check on new data](train/validation) it cannot work: it has nothing to watch.

## How to use it

1. Open the Training section of the right panel.
2. Make sure "Check on new data" is not off.
3. In the Checks group, set "Early stopping" to 2, 3 or 5.
4. Set the [epochs](train/epochs) with room to spare and press Train.

### Early stopping (early_stop) {#early_stop}

How many epochs in a row without improvement to wait before stopping. The default is Off.

- **Off** — training runs every epoch. The hint: "Off: training runs every epoch."
- **2** — stops quickly. Suits a large check part, where the loss changes smoothly.
- **3** — a middle choice.
- **5** — patient. Suits a small check part, where the loss jumps from epoch to epoch.

While the check is off, the hint under the field says: "Needs the check on new data: early stopping watches the loss there. Switch the check on."

The value is kept in the project with the other training settings. The Defaults button switches early stopping off.

After training, one of these lines appears in the Result section:

- "Stopped early, after epoch 12: the loss on new data had not improved for 3 epochs. The weights of epoch 9 were kept." — training stopped ahead of time;
- "Early stopping: the loss on new data was lowest after epoch 9; those weights were kept." — training ran every epoch, but the network got the best one's weights.

All the result's numbers — the accuracies, the losses, Save weights, Test — belong to the kept weights.

## Limits

- **Patience from 0 to 50 epochs.** The buttons are Off, 2, 3 and 5. Another number from a project file shows as a separate highlighted button.
- **No check, no early stopping.** If the check is off, or rows are so few that nothing can be held out, training runs every epoch, and the result says: "Early stopping watches the loss on the held-out rows, and this run keeps none (validation is off, or there are too few rows), so it ran every epoch."
- **Networks that draw pictures** (autoencoders, VAEs, diffusion) are not stopped early: they run every epoch, and the result explains why.
- **The last epoch.** Training does not "stop early" on its last epoch: it ends there anyway. The weights still come from the best epoch.
- **It watches the loss, not the accuracy.** The accuracy on new data may still creep up when the loss has already stopped falling.
- **A breakdown.** If the loss becomes infinite or not a number, training stops for another reason, with its own message, whatever this field says.
- **Export.** Early stopping does not go into the [PyTorch export](train/export): the script runs every epoch.
- **The online version.** The value goes into the task file for [Colab](train/colab), and the notebook stops the same way. It writes: "Early stop: the validation loss stopped falling; the weights of epoch … are kept."

## How it works

The server receives a number, such as `"early_stop": 3`. Then:

1. After every full epoch the server measures the loss on the check rows (in evaluation mode, with no gradients).
2. If it is below the best so far by at least 0.0001, that is an improvement: the epoch becomes the best one, a copy of its weights is kept in memory, and the count of epochs without improvement goes back to zero.
3. Otherwise the count grows by 1. Once it reaches the patience, and the epoch is not the last, training stops.
4. At the end, if the best epoch is not the last one run, its weights are put back into the network.
5. The final accuracies and losses are measured on these weights. They are also what the run keeps: Save weights downloads them, and Test checks them.

> Patience 3. The best loss comes after epoch 9. Epochs 10, 11 and 12 do not beat it — the count goes 1, 2, 3. After epoch 12 training stops, and the network gets the weights of epoch 9.

A [checkpoint](train/checkpoints#save) works on its own: it keeps the epoch with the best accuracy on the check, while early stopping picks the epoch with the lowest loss. Usually that is the same epoch, but not always.

## Examples

### Simple example: epochs with room to spare {#example-simple}

A network of one [Linear](layer/Linear) layer for [MNIST](data/mnist) digits, 30 epochs and a patience of 3.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "samples": 2000, "epochs": 30, "lr": 0.01, "batch_size": 64, "early_stop": 3},
  "expect": {"params": 7850, "out": [10], "shapes": {"fc": [10]}}
}
```

The network has 7,850 parameters. The example sets Early stopping to 3 by itself. Check that "Check on new data" is on (20 %) and press Train. Of the 2,000 pictures, 400 go to the check.

Then one of two things happens. If the loss on those 400 pictures does not drop below its best for three epochs in a row, training stops before epoch 30, and the result says after which epoch it stopped and whose weights were kept. If it keeps improving to the end, all 30 epochs run, and the result names the best epoch.

### Advanced example: stop the memorising {#example-advanced}

A network with 203,530 parameters and only 700 training pictures starts to memorise its rows. How many epochs it needs is not known in advance, so set 50 and a patience of 5.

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
  "train": {"dataset": "mnist", "samples": 1000, "epochs": 50, "lr": 0.001, "batch_size": 32, "optimizer": "adam", "early_stop": 5},
  "expect": {"params": 203530, "out": [10], "shapes": {"fc1": [256]}}
}
```

Parameters: 784 · 256 + 256 + 256 · 10 + 10 = 203,530. Of the 1,000 pictures, 100 go to the test, 200 to the check, 700 to training.

1. Open the example, check the shares (the check at 20 %, the test at 10 %) and press Train.
2. Look at the [curves](result/curves). If the accuracy on the training rows climbs towards 1 while on new data it has stopped rising, the network is memorising — exactly what early stopping cuts short.
3. Read the early stopping line: after which epoch training stopped, and which epoch's weights were kept.
4. Press Test: it checks exactly the kept weights.

Why 5 and not 2: there are only 200 check pictures, and on such a small set the loss can jump from epoch to epoch. With a patience of 2, training may stop on a chance jump while the network could still improve. Set 2 and train again — compare after which epoch it stops now.
