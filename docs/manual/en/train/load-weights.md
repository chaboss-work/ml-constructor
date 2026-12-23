---
id: train/load-weights
title: Load weights (.pt)
summary: The Load weights button puts the weights from a .pt file into the network, to check them with Test or to train on from them instead of from random weights.
group: train
order: 160
keywords: load weights, weights, .pt, state_dict, weights file, save weights, continue training, model.pt, загрузить веса, файл весов
---

## What it is

The weights are the numbers inside the layers that the network adjusts while it trains. A weights file (.pt, the PyTorch format) keeps those numbers, so a trained network does not have to be trained again.

The Load weights button takes such a file and puts the weights into the network on the canvas. Then you can:

- press Test and find out how well these weights work;
- press Train: the network starts from the loaded weights instead of random ones.

## Why you need it

- **To come back to a trained network.** The server keeps the weights of the last 30 runs only. Download the weights you need with Save weights, and you can always load them back.
- **To bring a network back from Colab.** The [Colab](train/colab) notebook downloads a `.weights.pt` file; this button loads it.
- **To bring weights from your own code.** The `model.pt` file that the [exported script](train/export) writes fits too.
- **To train a ready network further** with other settings: with a lower [learning rate](train/lr), for example.

## How to use it

1. Build on the canvas the same network the weights were saved from: the same layers with the same sizes.
2. In the Training section, in the Data group, press Load weights and choose a .pt or .pth file.
3. A message appears, such as: "Weights loaded: all 2 tensors match this graph by name. Test checks them; Train continues from them." A tensor is one table of numbers inside a layer: a Linear has two, its weights and its biases.
4. The Result section shows the line "Loaded: 2 tensors, 7,850 parameters" and a Test button.
5. Under the Load weights button a strip appears: "Starts from …" with the file's name. Its cross ("Train from fresh weights instead") cancels the loading: Train starts from random weights again.

Loading clears the last training result: the Result section now speaks about the loaded weights.

## Limits

- **The full version only.** The online version has no such button: there is no server there to take the file. Weights from Colab are loaded into the full version, run on your own machine.
- **The file is at most 64 MB.** Otherwise: "… is over 64 MB — too big to load here."
- **The network must match.** If the layers' names are the same but the sizes differ, the file does not load, and the message names up to three tensors that differ: "conv2.weight is [32, 16, 3, 3] in the file but [64, 16, 3, 3] here". If the number of tensors differs too, the message says: "these weights belong to a different network".
- **Weights only, no code.** The file is read so that nothing in it can run. If it holds anything besides tensors (the whole model saved, say, rather than its `state_dict`), it is refused: "this file holds more than weights … nothing in it was run".
- **A file from a newer version** of the app cannot be read by this one.
- **A network too big.** Weights cannot go into a network of more than 25,000,000 parameters, just as it cannot train here.
- **One training.** Loaded weights are the starting point for one press of Train. After it the "Starts from …" strip goes away: the weights went into the new run, and the next Train starts from random weights again. To train further from the result, save its weights and load them again, or switch on [checkpoints](train/checkpoints).
- **A checkpoint does not overwrite loaded weights.** While the network starts from a loaded file, Resume from checkpoint does nothing.
- **Weights are not kept in the project.** Opening a project clears the loading: load the file again.
- **The server keeps the last 30 runs**, and a loaded file is one of them. If it has been pushed out, Test and Train say "These weights are gone" and offer the fixes "Train again" and "Load another weights file".
- **Before training there is only Test.** Save weights and [Try it](result/try) appear after Train.
- **A fair test.** If the weights were trained on other data or with another split, loading warns: "They were trained on other data or another split, so Test will not be a fair check." For a file with no record of its data (`model.pt` from the script, say): "The file does not say which data it was trained on."

## How it works

The editor checks the file's size and sends it to the server along with the current graph. The server reads the file in PyTorch's safe mode, which lets through only tensors and plain values. A Save weights file fits (besides the weights it records a fingerprint of the data: the dataset, the seed, the number of rows, the shares), and so does a plain `state_dict` saved with `torch.save`.

Then the server builds the network from the graph and matches the tensors:

- **by name** — if the names in the file are this network's names and every size agrees;
- **by position** — if the names differ (as in a file from the exported script), but the number of tensors and every size match in order;
- otherwise — an error that explains what differs.

Then the server compares the data fingerprint in the file with the current settings and keeps the weights as a new run. The editor remembers that run: Test measures it, and Train starts from it (in the task for the server it is `"init_run"`).

If after loading you change the network so the weights no longer fit, Train and Test show the card "These weights do not fit this network" in [Problems](check/diagnosis). If the outputs of a Linear or the channels of a Conv2d changed, it carries the fix "Set the layers back to the sizes in the file".

## Examples

### Simple example: save and load back {#example-simple}

A network of one [Linear](layer/Linear) layer for [MNIST](data/mnist) digits: 2 tensors and 7,850 parameters.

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

The tensors here are `fc.weight` (10 × 784 = 7,840 numbers) and `fc.bias` (10 numbers).

1. Open the example, press Train, then Save weights. The browser downloads a file named after the project, ending in `-weights.pt`.
2. Press Load weights and choose that file. The message says that both tensors matched by name.
3. Press Test. The settings did not change, so the data fingerprint matches, and the test is fair.

### Advanced example: weights and a changed network {#example-advanced}

A convolutional network for MNIST: 6 tensors (weights and biases for `conv1`, `conv2` and `fc`) and 20,490 parameters.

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
  "expect": {"params": 20490, "out": [10], "shapes": {"pool2": [32, 7, 7], "fc": [10]}}
}
```

1. Train the network and press Save weights.
2. Load that file: "Loaded: 6 tensors, 20,490 parameters".
3. Now select `conv2` and set [out_channels](layer/Conv2d#out_channels) to 64. Press Test.
4. The test fails: Problems shows the card "These weights do not fit this network". The error text says what differs: "conv2.weight is [32, 16, 3, 3] in the file but [64, 16, 3, 3] here; conv2.bias is [32] in the file but [64] here; fc.weight is [10, 1568] in the file but [10, 3136] here". The input of `fc` doubled, because after `pool2` there are now 64 · 7 · 7 = 3,136 numbers instead of 1,568.
5. Press the fix "Set the layers back to the sizes in the file". `conv2` has 32 channels again, the input of `fc` is 1,568 again — the weights fit. Press Test once more: now it runs.

To really train a network with 64 channels, cancel the loading with the cross on the "Starts from …" strip and train it from scratch: the file has no numbers for the new sizes.
