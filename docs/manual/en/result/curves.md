---
id: result/curves
title: Training curves and results
summary: How to read the Result section during and after training: the loss curve by step, the two accuracy curves by epoch, the final numbers and the verdict on whether the network learned the rule or memorised its rows.
group: result
order: 10
keywords: curves, кривые, loss, потери, accuracy, точность, R², overfitting, переобучение, generalises, обобщает, epoch, эпоха, results, итоги, verdict, вывод
---

## What it is

While the network trains, the Result section on the right shows how it is going. After training, the results stay there.

- **During training:** a line such as "Training live · epoch 3 / 10" with a percentage, a progress bar, the loss curve and the accuracy curve.
- **After training:** the main numbers, a verdict ("Generalises", "Overfitting" or "Not learned yet"), warnings, the number of steps, the time and the same curves in full.

A few words you need to read the curves:

- **Loss** is the number training makes smaller. The smaller it is, the closer the network's answers are to the right ones.
- **Accuracy** is the share of right answers, from 0 to 1. 0.95 means 95 answers in 100 are right.
- **R²** is the same for a network that predicts a number: 1 means every value is right, 0 means no better than always answering the mean.
- A **step** is one change of the weights on one batch of rows ([Batch size](train/batch)). An **epoch** is one pass over all the training rows ([Epochs](train/epochs)).
- **New data** are the rows held out for validation: the network does not train on them ([Validation](train/validation)).

## Why you need it

- **To see whether the network learns at all.** If the loss does not fall, change something before the next run: the learning rate, the data, the network.
- **To tell the rule from rote learning.** A network can memorise its training rows and still get new ones wrong. The two accuracy lines drifting apart show it.
- **To pick the settings.** How many epochs it needs, whether the [learning rate](train/lr) is too high, whether the network is big enough.

## How to use it

1. Build a network, pick the data and press Train ([How training runs](train/overview)).
2. Watch the Result section on the right. The badge on the Output node on the canvas shows the accuracy after the last epoch too: on new data, if there are any.
3. When training ends, read the final numbers and the verdict under them.
4. Change one setting, train again and compare. The curves show only the last training, so write the earlier numbers down, or compare the runs' answers in Try it ([Try it](result/try)).

### The loss curve

One point per step. Its caption reads "loss · 120 steps" during training and "loss curve · cpu" after it, the last word being the device training ran on.

The curve's height is stretched from the lowest loss to the highest. So look at its shape, not its height. The curve usually jitters: each point comes from its own batch of rows. What matters is where it heads overall.

### The accuracy curves

One point per epoch, from 0 at the bottom to 1 at the top. There are two lines:

- **━ new data**: the accuracy on the validation rows;
- **┅ training rows**: the accuracy on all the training rows. It is measured after every epoch, with [Dropout](layer/Dropout) switched off.

With validation off, there is one line. A network that predicts a number shows R² instead of accuracy; values below 0 are drawn at 0.

### The final numbers

A network that picks a class:

| Label | What it is |
|---|---|
| On new data | the accuracy on the validation rows: the main number |
| On training rows | the accuracy on the rows the network trained on |
| Loss · new / training | the loss on validation and on training |
| Rows · train / check / test | how many rows each part has |

A network that predicts a number: "R² on new data", "R² on the training rows" and "Off by on average, new / training": how far the answer is off on average, in the target's units.

With validation off, "Accuracy (training rows)" and "Final loss" remain. Below come Steps and Time: how many seconds training took on the server.

### The verdict

Under the main number, the editor gives a verdict in one sentence. The rule is simple:

| Verdict | When (accuracy) | When (R²) |
|---|---|---|
| Overfitting | training beats new data by more than 0.10 | by more than 0.15 |
| Generalises | otherwise, if new data is at least 0.90 | at least 0.8 |
| Not learned yet | everything else | everything else |

With fewer than 20 validation rows, there is no verdict. A warning stands in its place: each row moves the accuracy too much to judge.

### Warnings and buttons

- **"Training broke down at step …"**: the numbers became infinite. Training stopped and kept the weights of the step before. Lower the learning rate, for example to a tenth.
- **"The gradients explode" or "The gradients fade"**: the See the layers button opens the Weights tab ([Inside the model](result/inside)).
- **"Stopped early, after epoch …"**: [early stopping](train/early-stop) kicked in and kept the best epoch's weights.
- **Validation off, or too few rows**: the accuracy is measured on the training rows, or too few rows are held out.
- **Save weights** downloads the trained weights as a .pt file. You can load them back later ([Load weights](train/load-weights)).
- **Test** measures the weights on the test rows, which were used for nothing else ([Final test](train/final-test)).
- **"Checkpoint · saved"** and **"Resumed · from checkpoint"** are about saving training and carrying on with it ([Checkpoints](train/checkpoints)).

## Limits

- **Only the last training.** A new training wipes out the earlier curves and results.
- **At most 220 points.** With more steps, neighbouring points of the curve are averaged in groups.
- **An accuracy point only after a full epoch.** Until the first epoch ends, there is no accuracy curve.
- **The verdict is a rule over two numbers**, not a judgement of the whole task. It does not know whether 0.85 is good for your data.
- **Networks that draw** (VAE, diffusion) show "Error on new pictures" and pictures instead of accuracy.
- **The online version without a server** does not train in the editor, so it has no curves or results. Training happens in [Google Colab](train/colab) ([The online version](start/static-site)).

## How it works

The server trains the network and sends the page events as it goes:

1. **start**: how many steps there will be in all, which gives the percentage.
2. **step**: the step's number and the loss on its batch, after every step. The page gathers the steps and redraws the curve in batches, not at every step.
3. **epoch**: after every epoch, the accuracy and the loss on the training rows and on validation. That is a new point on the accuracy curves.
4. **done**: the results: numbers, verdict, warnings, the curves in full.

The server works out the verdict like this:

```python
gap = train_acc - val_acc          # accuracy on training minus on new data
if n_val < 20:
    verdict = None                 # too few validation rows: no verdict
elif gap > 0.10:
    verdict = "Overfitting"
elif val_acc >= 0.90:
    verdict = "Generalises"
else:
    verdict = "Not learned yet"
```

## Examples

### Simple example: healthy curves on blobs {#example-simple}

A small network on [Gaussian blobs](data/blobs): each row is two numbers, and there are three classes.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [2]}},
    {"id": "h", "type": "Linear", "params": {"out_features": 16}},
    {"id": "a", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "h"], ["h", "a"], ["a", "fc"], ["fc", "out"]],
  "train": {"dataset": "blobs", "epochs": 10, "lr": 0.01, "samples": 1000},
  "expect": {"params": 99, "out": [3], "shapes": {"h": [16]}}
}
```

That is 99 parameters: 2 · 16 + 16 = 48 and 16 · 3 + 3 = 51. Of 1,000 rows, with the usual settings about 200 go to validation: enough for a verdict.

What to look for: the loss curve heads down, and the two accuracy lines rise side by side. Then set the learning rate to 1 and train again: how did the loss curve change?

### Advanced example: overfitting on little data {#example-advanced}

A big network and few [MNIST](data/mnist) pictures: 300 rows, of which about 210 train, 60 validate and 30 test.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "h1", "type": "Linear", "params": {"out_features": 256}},
    {"id": "a1", "type": "ReLU", "params": {}},
    {"id": "h2", "type": "Linear", "params": {"out_features": 256}},
    {"id": "a2", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "flat"], ["flat", "h1"], ["h1", "a1"], ["a1", "h2"], ["h2", "a2"], ["a2", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "epochs": 40, "lr": 0.001, "batch_size": 32, "samples": 300},
  "expect": {"params": 269322, "out": [10], "shapes": {"flat": [784], "h1": [256], "h2": [256]}}
}
```

That is 269,322 parameters: nearly a thousand for each training picture. A network like this can simply memorise its 210 pictures.

What to look for: where the accuracy lines part. If the dotted one (training rows) climbs to 1 while the solid one (new data) trails by more than 0.10, the verdict will be "Overfitting". Then try, one at a time:

1. Samples: 5,000 instead of 300 ([Samples](train/samples)).
2. A [Dropout](layer/Dropout) layer after each ReLU.
3. [Early stopping](train/early-stop): it keeps the weights of the epoch where the loss on new data was lowest.

After each try, see how much closer the lines have come.
