---
id: train/validation
title: Check on new data
summary: How much of the rows to hold out from training, so that after every epoch you see how the network does on examples it has never seen.
group: train
order: 110
keywords: validation, val_fraction, check on new data, held out, overfitting, generalisation, проверка, новые данные, отложенные строки, валидация
---

## What it is

"Check on new data" puts part of the rows aside. The network never trains on them. After every epoch (one full pass over the training rows) the editor measures on them the accuracy — the share of right answers — and the loss. The loss is a number that says how wrong the network is; training tries to make it smaller.

That shows how the network does on examples it has never seen. In machine learning this part is called the validation set. In the results its numbers are labelled "On new data".

## Why you need it

- **To catch overfitting.** Overfitting is when the network memorises its training rows instead of learning the general rule. Its accuracy on the training rows is then high, and on new rows clearly lower. Without the check you cannot see it: on the rows it learned from, a network always looks better than it is.
- **To get a verdict.** Comparing the two accuracies, the editor writes under the result: "Generalises", "Overfitting" or "Not learned yet", and what to try next.
- **To switch on what depends on it.** [Early stopping](train/early-stop) watches the loss on these rows. A [checkpoint](train/checkpoints#save) keeps the epoch that does best on them. The Mistakes tab of [Inside the model](result/inside) counts the network's mistakes on them.

Switch the check off only when rows are so few that every one is needed for training, or when you deliberately want to see whether the network can memorise all its rows.

The check is made for tuning: you change the network, look at the check's numbers, change it again. But after many such tries the settings may end up fitted to these very rows by chance. For one honest measurement at the end there is the [final test](train/final-test).

## How to use it

1. Open the Training section of the right panel.
2. Find "Check on new data" in the Checks group.
3. Pick a share: Off, 10 %, 20 %, 30 % or 50 %.
4. Press Train.

### Check on new data (val_fraction) {#val_fraction}

The share of all rows to hold out. The default is 20 %.

- **Off** — nothing is held out, and accuracy is measured on the very rows the network trained on.
- **10 %** — when rows are few but you still want a check.
- **20 %** — the usual choice.
- **30 % and 50 %** — when rows are plenty and you want a reliable reading: the more check rows, the less its numbers jump by chance.

The hint under the field explains the choice: "20 % of the rows are held out: the network never trains on them, so their accuracy shows how it does on new data." Change the share, and the last training result is cleared: it belonged to another split of the rows.

After training, the Result section shows:

- "On new data" — the accuracy on the check rows, from 0 to 1 (0.953 means 95.3 % right answers);
- "On training rows" — the accuracy on the rows the network trained on;
- "Loss · new / training" — the loss on both;
- "Rows · train / check / test" — how many rows each part has;
- a verdict on the fit, when there are at least 20 check rows.

The [accuracy curve](result/curves) draws the accuracy of both parts epoch by epoch: the solid line is new data, the dotted line the training rows. With the check off, the result shows "Accuracy (training rows)" and "Final loss" instead of these lines.

## Limits

- **A share from 0 to 50 %.** The buttons are Off, 10, 20, 30 and 50 %. A project file may bring another share, such as 25 %: it then shows as a separate highlighted button. A share outside 0…50 % becomes 20 % when the project opens.
- **At most 70 % together with the test.** The check and the [final test](train/final-test) together may take at most 70 % of the rows. The server refuses 50 % with 30 %: at least 30 % of the rows must stay for training.
- **Few rows.** Every class keeps at least one row to train on. If nothing can be held out that way, the check stays empty, and the result warns: "Too few rows to hold any out for validation…". Accuracy is then measured on the training rows.
- **Fewer than 20 check rows.** There is no verdict: each row moves the accuracy by 100 / N %, which is too coarse. A warning advising more rows comes instead.
- **Without the check** [early stopping](train/early-stop) cannot work (training runs every epoch, and the result says why), a checkpoint picks its epoch by the accuracy on the training rows, and the Mistakes tab of Inside the model counts on the training rows, with the note: "…these numbers come from the training rows: they flatter the network."
- **Changing the share after training.** The last training result is cleared, with its buttons. If you later check the old weights with the [final test](train/final-test) (say, by loading their file), the editor warns that the check is not fair: the weights were trained on another split of the rows.
- **The online version.** The share goes into the task file for [Colab](train/colab). The notebook splits the rows with the same code and says at the start how many rows teach the network, how many check it after every epoch and how many wait for the final test.

## How it works

Say there are N rows (set by the [Samples](train/samples) field), the check takes 20 % and the test 10 %.

1. First the test is held out, then the check from the rest: N · 0.2 rows, rounded to a whole number. Both shares are of all N rows, not of the rest.
2. The split is even across classes: each class goes into the check in about the same share as it has among all the rows. The seed decides which rows go where: the same settings give the same parts.
3. The network learns from the training rows only.
4. After every full epoch the network switches to evaluation mode: [Dropout](layer/Dropout) is off and BatchNorm layers use their running averages. Without computing gradients, the editor measures the accuracy on the training rows, and the loss and accuracy on the check rows. Rows go through in slices of max(batch, 512), so memory does not grow with the number of rows.
5. At the end of training the accuracies are compared. If the training accuracy is higher than the check's by more than 10 percentage points: "Overfitting". Otherwise, if the check reaches 90 % or more: "Generalises". Otherwise: "Not learned yet". For a network that predicts a number, R² replaces accuracy: overfitting is a gap above 0.15, and "generalises" starts at 0.8.

> For N = 1,000: the test gets 100 rows, the check 1,000 · 0.2 = 200, training 700.

Some data is split in its own way:

- **The network predicts a number** (regression): the rows are sorted into groups by the size of their answer (up to 5), and each group is split in the same shares, so every part holds small and large values alike.
- [Your text](data/text): the parts are made of whole blocks of the text, so neighbouring windows, which overlap, never end up on different sides.
- [Candles](data/candles): the parts follow time — the test is the latest, the check before it, training earlier still. Before each held-out part as many windows are left out as the forecast horizon: their answers reach into the next part.
- [Your data](data/custom): everything learned from the data itself (what fills empty cells, how columns are scaled) comes from the training rows only.

The server receives the share, such as `"val_fraction": 0.2`. In the [PyTorch export](train/export) it becomes the line `VAL_FRACTION = 0.2`. The script gets a word-for-word copy of the split functions, so it splits the rows exactly as the editor does, and prints `val_acc` after every epoch.

## Examples

### Simple example: with the check and without {#example-simple}

The simplest network for [MNIST](data/mnist) digits: one [Linear](layer/Linear) layer to 10 classes.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "samples": 2000, "epochs": 5, "lr": 0.01, "batch_size": 64},
  "expect": {"params": 7850, "out": [10], "shapes": {"fc": [10]}}
}
```

The network has 784 · 10 + 10 = 7,850 parameters. Open the example, set "Check on new data" to Off, keep "Final test" at 10 % and press Train. 200 pictures go to the test, and the network learns from 1,800. The result shows "Accuracy (training rows)" and warns that the check is off: this accuracy tells how well the network memorised its rows, not how it will do on new ones.

Now set 20 % and train again. The parts become 1,400 / 400 / 200. The result gains "On new data" and "On training rows", and a verdict on the fit under them: 400 check rows are enough for one.

### Advanced example: catch overfitting and test Dropout {#example-advanced}

A network with 200 thousand parameters and only 700 pictures to learn from: good conditions for it to start memorising.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 256}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "drop", "type": "Dropout", "params": {"p": 0.5}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "act"], ["act", "drop"], ["drop", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "mnist", "samples": 1000, "epochs": 30, "lr": 0.001, "batch_size": 32, "optimizer": "adam"},
  "expect": {"params": 203530, "out": [10], "shapes": {"fc1": [256]}}
}
```

Parameters: 784 · 256 + 256 + 256 · 10 + 10 = 203,530. Of the 1,000 pictures, 100 go to the test, 200 to the check, 700 to training; with batches of 32 that is 22 steps per epoch.

1. Open the example and check the shares: the check at 20 %, the test at 10 %.
2. Select the `drop` node and press Ctrl+B: [Dropout](layer/Dropout) switches off, and the data goes around it.
3. Press Train. Compare "On training rows" with "On new data". If the first is higher by more than 10 points, the editor writes "Overfitting…" and suggests fewer epochs, a Dropout layer or more samples.
4. Press Ctrl+B on `drop` again to switch Dropout back on, and train once more. Compare the new gap between the two accuracies with the old one.

The comparison is fair: the rows, the seed and the shares did not change, so both times the same 200 pictures make up the check. When you have picked the better version, press Test: the [final test](train/final-test) measures it once on 100 pictures that took part neither in training nor in the choice.
