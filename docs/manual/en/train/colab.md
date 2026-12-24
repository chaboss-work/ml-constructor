---
id: train/colab
title: Train in Google Colab
summary: The Colab button saves a task file and opens a Google Colab notebook that trains this network on a Google GPU. The weights come back to the editor as a file.
group: train
order: 180
keywords: Colab, Google Colab, notebook, GPU, T4, colab.json, weights.pt, train in Colab, online version, блокнот, видеокарта
---

## What it is

Google Colab is a Google service where Python programs run from the browser on Google's computers, GPUs included. A program there is called a notebook.

The Colab button in the top bar, next to Train, does two things:

- it saves a **task file** `<project name>.colab.json`: your network with its training settings, exactly what Train would send the server;
- it opens the **ML Constructor notebook** in your own Colab, in a new tab.

The notebook reads the task file, trains the network, shows the charts and the final test, and downloads a weights file. In the online version the button is called "Train in Colab" and is highlighted: there it is the only way to train a network.

## Why you need it

- **A GPU when you have none.** Colab can give you an NVIDIA T4 GPU. The editor's [Device](train/device) field looks only for the server's GPU, while Colab has its own.
- **To train from the online version.** The site without a server does not train by itself: Colab is its way to train a network.
- **To keep your computer free.** While Colab trains the network, your computer is free.

A check by the developers on 18.12.2026, on a free T4: 4,000 MNIST rows, 1 epoch — 8.6 s including the MNIST download.

You do not need Colab when the network is small and trains quickly on your server: the Train button is simpler.

## How to use it

1. Build the network and set up training, as for Train.
2. Press Colab ("Train in Colab" in the online version). The browser downloads the task file, and Colab opens in a new tab.
3. A note with the steps stays on screen: "Saved the task … and opened the notebook in Colab, in a new tab."
4. If you want a GPU, in Colab choose "Runtime → Change runtime type → T4 GPU".
5. Choose "Runtime → Run all", then "Run anyway": Colab warns that the notebook is not authored by Google.
6. When the "Choose files" button appears, pick the saved `.colab.json` file.
7. Watch the training in the notebook. At the end the browser downloads the weights file `<project name>.weights.pt` by itself.
8. To bring the network back into the editor, load that file with [Load weights](train/load-weights) in the full version.

The notebook speaks the editor's language. For the simple example below it prints:

- "Training on the CPU: 1400 rows teach the network, 400 check it after every epoch, 200 wait for the final test. Parameters: 7,850." — or "on the GPU" if Colab gave one;
- a line per epoch: "epoch 1/3: loss …, accuracy …%, on validation …%";
- "Training took … s.";
- "Final test: accuracy …% on 200 rows the network never saw."

## Limits

- **The button checks the data as Train does.** Your data with no rows or with wiring errors, Your text with no text, candles with no table: the file is not saved, and the Result section gives the reason. The button is unavailable while the canvas is empty, while something is running, for a network too big to train here, and for a network that cannot be trained here (for example, with a [PredictClean](layer/PredictClean) right before the Output). Hover over the unavailable button: its hint gives the reason.
- **You switch the GPU on.** Without it the notebook writes "No GPU attached — training on the CPU" and trains on the CPU. The notebook does not use the editor's Device field: it takes the GPU by itself when Colab gives one.
- **In Colab the network learns from scratch.** [Loaded weights](train/load-weights) stay with your server, and the notebook writes: "The project's starting weights stayed on your computer — here the network learns from scratch." The notebook always switches Resume from checkpoint off.
- **A checkpoint stays in Colab.** If the task has [Save checkpoint](train/checkpoints) on, the checkpoint lands on the Colab machine, and only the final weights file is downloaded.
- **Weights load only into the full version.** The online version has no Load weights button, and the note with the steps says so itself: the weights "load with Load weights in the full version of the constructor (from GitHub)". The full version runs on your own machine.
- **The notebook takes its code from GitHub.** It downloads the latest ML Constructor. A task file from another version of the editor may not be accepted: "This graph does not train: …".
- **The wrong file.** If you pick something other than a task file, the notebook stops: "Not a task file: use the *.colab.json that the constructor's Colab button saves".
- **A network that cannot train here** (one with several inputs, for example) does not train in the notebook either, and it says why in words.
- **Built-in datasets** the notebook makes or downloads by itself; your tables and text travel inside the task file.
- **The final test** runs only if Final test is not off; otherwise: "The task has no test part — the final test is skipped."

## How it works

1. The button saves the task file. Inside: the format `mlconstructor.colab`, version 1, the project's name, the editor's language, and the graph with its training settings.
2. The notebook opens at `colab.research.google.com/github/chaboss-work/ml-constructor/blob/main/colab/ml_constructor.ipynb`. If the browser blocked the new tab, the note adds that link in words.
3. Cell 1 downloads ML Constructor from GitHub — the same code the server trains with — and looks for a GPU.
4. Cell 2 asks for the task file and checks it. The device becomes "the GPU if there is one", Resume from checkpoint is switched off, and the starting weights are dropped.
5. Cell 3 does what the server does before Train: it checks the network, builds it with the same seed and trains it — with the same check and test shares and the same [early stopping](train/early-stop).
6. Cell 4 draws the charts: "Loss by step" and "Accuracy by epoch" (lines "training" and "validation").
7. Cell 5 runs the [final test](train/final-test) on rows the network never saw and prints the verdict.
8. Cell 6 saves the weights file `<project name>.weights.pt` and downloads it (the `download_weights` box), and next to it writes the PyTorch code `<project name>.py` — the same the [export](train/export) gives. The code waits in the Files panel on the left; the `download_code` box downloads it too.

## Examples

### Simple example: a first network in Colab {#example-simple}

A network of one [Linear](layer/Linear) layer for [MNIST](data/mnist) digits: 7,850 parameters, 2,000 pictures, 3 epochs.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "samples": 2000, "epochs": 3, "lr": 0.01, "batch_size": 64},
  "expect": {"params": 7850, "out": [10], "shapes": {"fc": [10]}}
}
```

1. Open the example, check the shares (Check on new data at 20 %, Final test at 10 %) and press Colab.
2. In Colab: "Runtime → Run all", "Run anyway", then "Choose files" and your `.colab.json`. For such a small network you may leave the GPU off.
3. The notebook says that 1,400 rows teach the network, 400 check it after every epoch, and 200 wait for the final test. Then come three epoch lines, the charts and the final test on 200 rows.
4. The browser downloads the weights file. In the full version load it with Load weights and press Test: the settings are the same, so the test in the editor is fair.

### Advanced example: CIFAR-10 on a Google GPU {#example-advanced}

Colour pictures from [CIFAR-10](data/cifar10): a convolutional network of 60,362 parameters, 20,000 pictures and up to 30 epochs with early stopping.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "conv1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "padding": 1}},
    {"id": "relu1", "type": "ReLU", "params": {}},
    {"id": "pool1", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2}},
    {"id": "conv2", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 3, "padding": 1}},
    {"id": "relu2", "type": "ReLU", "params": {}},
    {"id": "pool2", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv1"], ["conv1", "relu1"], ["relu1", "pool1"], ["pool1", "conv2"], ["conv2", "relu2"], ["relu2", "pool2"], ["pool2", "fc"], ["fc", "out"]],
  "train": {"dataset": "cifar10", "samples": 20000, "epochs": 30, "lr": 0.001, "batch_size": 64, "optimizer": "adam", "early_stop": 3},
  "expect": {"params": 60362, "out": [10], "shapes": {"pool1": [32, 16, 16], "pool2": [64, 8, 8]}}
}
```

Parameters: 896 in `conv1`, 18,496 in `conv2` and 40,970 in `fc` — 60,362 in all. The example sets early stopping to 3 epochs by itself.

1. Open the example, check the shares (20 % and 10 %) and press Colab.
2. In Colab first switch the GPU on: "Runtime → Change runtime type → T4 GPU". Then "Run all", and pick the task file.
3. The first line of cell 1 shows the GPU: "GPU: …". The notebook downloads CIFAR-10 by itself.
4. Read the epoch lines: "on validation …%". If the loss on the check does not drop for three epochs in a row, the notebook writes "Early stop: the validation loss stopped falling; the weights of epoch … are kept." and finishes before epoch 30.
5. The final test runs on 2,000 pictures the network never saw: an honest estimate.
6. To take the code too, tick `download_code` in the last cell and run it once more. The browser may ask whether to allow several downloads.
