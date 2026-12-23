---
id: train/final-test
title: Final test
summary: Rows used neither for training nor for judging epochs: the Test button measures the finished weights on them once, honestly.
group: train
order: 120
keywords: final test, test_fraction, test set, test part, test rows, honest check, финальный тест, итоговый тест, тестовая часть, тест
---

## What it is

"Final test" holds out one more part of the rows: the test part. The network does not learn from it, and the editor does not look at it after the epochs. These rows wait for a single measurement at the very end: you press Test, and the finished weights are measured on rows that were used for nothing else.

That gives an honest estimate: how well the network will do on data that neither it nor you saw while the settings were being chosen.

## Why you need it

The [check on new data](train/validation) also measures the network on rows it did not learn from. But you look at its numbers after every training and use them to choose layers, the learning rate, the number of epochs. After many tries the settings may end up fitted to those very rows by chance, and the check's accuracy becomes a little better than on truly new data.

The test part takes no part in the choice, so its number is honest. Press Test when you have finished tuning and want to know how good the network really is.

You do not need the test when rows are few and every one is needed for training, or when you are only trying out how a network works. Then choose Off.

## How to use it

1. Open the Training section of the right panel.
2. Find "Final test" in the Checks group and pick a share.
3. Press Train. Tune the settings by watching the [check](train/validation).
4. When the tuning is done, press Test in the Result section, next to Save weights.

### Final test (test_fraction) {#test_fraction}

The share of all rows to keep for the test. The default is 10 %.

- **Off** — no test rows, and no Test button after training.
- **10 %** — the usual choice.
- **20 % and 30 %** — when rows are plenty and you want a precise final number: the more test rows, the less it jumps by chance.

The hint under the field: "10 % more are kept for one final check: not trained on, not judged per epoch. Press Test when you are done tuning." Change the share, and the last training result is cleared.

### The Test button

It appears under the training result when the test part has rows. [Loaded weights](train/load-weights) have it too, next to the line "Loaded: … tensors, … parameters".

Pressing it adds the block "Final test · N rows used for nothing else":

- "On test rows" — the accuracy on the test, from 0 to 1;
- "On validation rows" — the accuracy on the check, for comparison;
- "Test loss";
- a verdict in words, and warnings if there are any.

For a network that predicts a number, accuracy gives way to "R² on the test rows", "R² on validation" and "Off by on average, test rows". For a network that draws pictures: "Error on test pictures" and "On validation pictures".

## Limits

- **A share from 0 to 50 %.** The buttons are Off, 10, 20 and 30 %. Another share from a project file shows as a separate highlighted button; a share outside 0…50 % becomes 10 % when the project opens.
- **At most 70 % together with the check.** The server refuses "Check on new data" at 50 % with a test of 30 %: at least 30 % of the rows must stay for training.
- **Few rows.** First every class keeps at least one row to train on. If not a single row is left for the test, training warns: "Too few rows to keep a test part aside as well, so Test has nothing to measure", and there is no Test button under the result. Test on loaded weights then refuses ("too few rows to keep a test part aside: add rows…"), and [Problems](check/diagnosis) offers the fix "Use … rows".
- **The test is off.** Test on loaded weights refuses ("there is no test part to measure: set Final test to 10 % or more and train again…"), and Problems offers the fix "Set Final test to 10 %".
- **Fewer than 20 test rows.** No verdict, only a warning: each row moves the test accuracy by 100 / N %.
- **The test follows the current settings.** The rows are made afresh from what the Training section holds now. If you change the dataset, the number of rows, the shares or the table after training, Test warns: "These weights were trained on other data or another split… this test is not a fair check." Then train again and test once more.
- **Weights with no record of their data.** A weights file not saved by this editor has no data "fingerprint". Test still measures, but says there is no telling whether the test rows were among the training rows.
- **The test runs on the CPU**, even when the network trained on the GPU.
- **The online version.** It neither trains nor loads weights itself, so it never shows a Test button. The [Colab](train/colab) notebook runs the final test by itself right after training, when the test share is above zero, and writes: "Final test: accuracy …% on … rows the network never saw."

## How it works

1. Of all N rows (the [Samples](train/samples) field) the test part is held out first: N · 0.1 rows, rounded to a whole number, evenly across classes. It is picked by its own random number generator, which depends on the seed, so the same settings give the very same test rows. The check is taken afterwards, from the rest.
2. After the split, training keeps only the training and check rows: it does not even hold on to the test rows. Neither early stopping, nor the choice of a checkpoint, nor the fit verdict ever sees them.
3. With the weights the server keeps a fingerprint of the data: the dataset, the seed, the number of rows, the input shape, the number of classes, both shares and a short fingerprint of the data itself — the table with its column wiring, the text, or the candles with their settings.
4. When you press Test, the server builds the network again from the current graph, loads the weights into it, makes the rows again from the current settings and splits them the same way. It then measures the accuracy and loss on the test rows, and for comparison the accuracy on the check and training rows.
5. The fingerprints are compared: if they differ, the test is marked as not fair.
6. Reading the result: if the test is lower than the check by more than 5 percentage points, "Lower than on validation… Trust the test number: it is the honest one." If higher by more than 5, "small parts vary by chance, so neither number is exact." Otherwise, "Confirmed: …". Without a check, just the accuracy on the test rows. For a network that predicts a number, the verdict gives R² on the test and on the check and the average error; it is marked as confirmed when those R² differ by at most 0.15.

> For N = 1,000 with shares of 20 % and 10 %: the test gets 100 rows, the check 200, training 700.

The server receives the share, such as `"test_fraction": 0.1`. In the [PyTorch export](train/export) it becomes the line `TEST_FRACTION = 0.1`. The script splits the rows with the same code and after the last epoch prints: `final test on 100 rows used for nothing else: test_acc …`.

## Examples

### Simple example: train, then test {#example-simple}

The [Gaussian blobs](data/blobs) dataset: every class has its own random centre, and a row is its class's centre plus a little noise. Here a row is 8 numbers, and there are 4 classes because the network has 4 outputs. A network of one [Linear](layer/Linear) layer has to tell which blob a row belongs to.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [8]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc"], ["fc", "out"]],
  "train": {"dataset": "blobs", "samples": 1000, "epochs": 5, "lr": 0.01, "batch_size": 64},
  "expect": {"params": 36, "out": [4]}
}
```

The network has 8 · 4 + 4 = 36 parameters. Open the example, check that "Check on new data" is at 20 % and "Final test" at 10 %, and press Train. Of the 1,000 rows, 100 go to the test, 200 to the check, 700 to training.

Under the result press Test. The block "Final test · 100 rows used for nothing else" appears with the accuracy on the test and check rows. If they differ by at most 5 points, it ends with "Confirmed: …": the check's numbers hold on rows used for nothing else as well.

### Advanced example: tune by the check, judge by the test {#example-advanced}

A convolutional network for [MNIST](data/mnist) digits: two [Conv2d](layer/Conv2d) layers with [pooling](layer/MaxPool2d) and a [Linear](layer/Linear) to 10 classes.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "conv1", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 3, "padding": 1}},
    {"id": "relu1", "type": "ReLU", "params": {}},
    {"id": "pool1", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2}},
    {"id": "conv2", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "padding": 1}},
    {"id": "relu2", "type": "ReLU", "params": {}},
    {"id": "pool2", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv1"], ["conv1", "relu1"], ["relu1", "pool1"], ["pool1", "conv2"], ["conv2", "relu2"], ["relu2", "pool2"], ["pool2", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "samples": 6000, "epochs": 5, "lr": 0.001, "batch_size": 64, "optimizer": "adam"},
  "expect": {"params": 20490, "out": [10], "shapes": {"pool2": [32, 7, 7]}}
}
```

The network has 20,490 parameters. Of the 6,000 pictures, 600 go to the test, 1,200 to the check, 4,200 to training.

1. Train the network and note "On new data".
2. Try a few variants: another [learning rate](train/lr), more [epochs](train/epochs), more channels in `conv2`. Each time compare "On new data". Do not press Test yet. Leave the number of rows, the shares and the dataset alone, and the 600 test pictures stay untouched.
3. Go back to the best variant, train it, and only now press Test.
4. Read the verdict. "Confirmed" means the check's numbers hold on the test too. "Lower than on validation" means the settings may have become fitted to the check pictures; trust the test number: it is the honest estimate on new digits.

If you keep tuning after the test and keep looking at it, it turns into one more check, and its number stops being honest. That is why the hint by the field asks you to press Test when the tuning is done.
