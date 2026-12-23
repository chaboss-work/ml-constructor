---
id: train/export
title: Export to PyTorch (.py)
summary: The Export .py button turns the graph into a standalone PyTorch script: the network, the data and the same training loop. Run it and change it without the editor.
group: train
order: 170
keywords: export, PyTorch, .py, model.py, code, nn.Module, ONNX, model.pt, load_weights, script, экспорт, код
---

## What it is

Export .py shows the graph on the canvas as Python code for PyTorch, the library the editor trains networks with. The code holds:

- the `Model` class — your network: every layer became a line in `__init__`, and the connections between layers became lines in `forward`;
- the `load_weights` function — puts into the network the weights downloaded with Save weights;
- the data and the training loop with the settings from the Training section: the number of rows, the epochs, the learning rate, the batch size, the optimizer, the check and test shares;
- the `export_model` function — saves the trained weights to `model.pt` and, if it can, the network to `model.onnx` as well.

The script stands on its own: it needs PyTorch (`torch`), not this editor.

## Why you need it

- **To take the network with you.** You built the network with the mouse — you get code to drop into your own project and change as you like.
- **To learn to read PyTorch.** You see which line of code each block on the canvas becomes.
- **To train without the editor** — on your computer, on a server, anywhere with Python and PyTorch.
- **To hand the network to other programs** through ONNX, a common format for networks that many programs understand.

## How to use it

1. Build the network and set up training in the Training section.
2. In the Data group, press Export .py. The "Export · PyTorch" window opens with the code and the caption "Standalone model.py — depends only on torch."
3. Press Copy and save the code to a file `model.py`.
4. Install PyTorch (`pip install torch`) and run `python model.py`.

After every epoch the script prints a line such as `epoch 1/5  loss …  train_acc …  val_acc …`: the loss, the accuracy on the training rows and on the check. At the end comes the final test: `final test on … rows used for nothing else: test_acc …`. Then the script saves `model.pt` and `model.onnx`.

To use weights trained in the editor in the script, download them with Save weights and load them: `model = load_weights(Model(), "my-net-weights.pt")` — put your own file's name instead of `my-net`.

## Limits

- **The full version only.** The online version has no such button: the server writes the code. There [Colab](train/colab) gives the same code: the notebook puts a `.py` file in the Files panel, and the `download_code` box in the last cell downloads it.
- **The script trains on the CPU, every epoch.** The [device](train/device), [early stopping](train/early-stop) and [checkpoints](train/checkpoints) are not carried into the script.
- **The numbers may differ from the editor's.** The script splits the rows with the same code as the editor, but draws its random numbers — the starting weights and the order of the batches — in another order. So the accuracy after the same epochs may differ.
- **Not all data is built in.** [Next token](data/tokens), [CIFAR-10](data/cifar10), and a table or candles from which the network predicts a number do not go into the script. The script trains on [Gaussian blobs](data/blobs) instead, and a comment in the code says so.
- **NumPy.** For MNIST, candles and a growing network the script also needs NumPy.
- **A network that cannot train here** (one with several inputs, for example): instead of training, the script runs it once on random inputs — as the Run once button does — and prints the shapes of the inputs and the output and the number of parameters.
- **Networks that draw pictures** (autoencoders, VAEs, diffusion) get their own training loop, as in the editor. The script prints the loss per epoch and a final test on pictures, and draws new pictures into the file `samples.png`.
- **Switched-off layers** (Ctrl+B) do not go into the code: the data goes around them, as in the editor.
- **New layers.** If the export cannot yet write some layer as code, the window shows an error instead of the code.

## How it works

1. The editor sends the server the graph (without switched-off layers) and the training settings.
2. The server builds the network the way it does before training and turns every layer back into a line of code: ordinary PyTorch layers into `nn.Linear(…)`, `nn.Conv2d(…)` and so on, while the app's special blocks are copied into the script whole. That is why the network in the script has the same parameters and the same output shape.
3. `forward` follows the data's path through the graph: each layer takes the output of the one before, Add sums the outputs of its inputs, and Concat joins them.
4. The training block starts with a copy of the settings: `IN_SHAPE`, `SEED`, `SAMPLES`, `EPOCHS`, `LR`, `BATCH_SIZE`, `OPTIMIZER` and `OPTIMIZER_KW` (the optimizer and its settings, such as weight decay), `VAL_FRACTION` and `TEST_FRACTION`.
5. The row-splitting functions (`split_parts` and `split_rows`) are copied from the app word for word, so the rows are split the same way as in the editor.

Where the script gets its data:

- it makes [Gaussian blobs](data/blobs) and [Concentric shells](data/shells) the same way the editor does;
- it downloads [MNIST](data/mnist) into the folder `data/mnist` by itself and picks the same pictures;
- the rows of a [Your data](data/custom) table are built into the code already as numbers — the way the network sees them;
- [Your text](data/text) is built into the code if it is at most 100,000 characters long, and otherwise read from a file `text.txt` next to the script; after training the script also writes a continuation of the text;
- [Candles](data/candles) where the network guesses the price's direction are built in with their settings, and the windows and the split in time are made by the same code as in the editor. This is a learning example, not a trading system and not financial advice.

## Examples

### Simple example: which line each block became {#example-simple}

A network for [Concentric shells](data/shells): 99 parameters.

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

1. Open the example and press Export .py.
2. Find the layers in `__init__`. The `fc1` block became the line `self.n_fc1 = nn.Linear(in_features=2, out_features=16, bias=True)`, and `act` the line `self.n_act = nn.ReLU()`.
3. Below are the settings: `IN_SHAPE = (2,)`, `SAMPLES = 1000`, `EPOCHS = 5`, `LR = 0.01`, `BATCH_SIZE = 32`. With the default shares, `VAL_FRACTION = 0.2` and `TEST_FRACTION = 0.1`.
4. Close the window, select `act` and press Ctrl+B — the layer is switched off. Open the export again: the line with `nn.ReLU()` is gone, and `fc1` passes its output straight to `fc2`.

### Advanced example: weights there and back {#example-advanced}

A convolutional network for [MNIST](data/mnist): 20,490 parameters in 6 weight tensors.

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

From the editor to the script:

1. Train the network in the editor and press Save weights.
2. Save the export as `model.py` in the same folder as the weights file.
3. In Python, in that folder: `from model import Model, load_weights`, then `model = load_weights(Model(), "my-net-weights.pt")` with your own file's name. The tensor names in the script are a little different, so `load_weights` matches them by position — all six shapes agree.

From the script to the editor:

1. Run `python model.py`. The script downloads MNIST, trains the network for 5 epochs on the CPU, checks it on 600 test pictures (with Final test at 10 %) and saves `model.pt`.
2. In the editor press [Load weights](train/load-weights) and choose `model.pt`. The message: "Weights loaded by position: the names differ (as in a file saved by the exported script), but all 6 shapes match. The file does not say which data it was trained on."
3. Press Test. If the settings did not change after the export, the script split the pictures the same way as the editor, and these 600 test pictures took no part in training. But `model.pt` holds no record of the data, and Test honestly says it cannot check that.
