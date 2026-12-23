---
id: train/device
title: Device: CPU or GPU
summary: Where the network trains: on the processor (CPU) or on an NVIDIA graphics card (GPU, CUDA). The field shows only when the server has a GPU.
group: train
order: 140
keywords: device, GPU, CPU, CUDA, graphics card, processor, speed up, cuda, auto, устройство, видеокарта, процессор
---

## What it is

The Device field chooses where training is computed: on the computer's processor (CPU) or on an NVIDIA graphics card (GPU). A graphics card can do a great many identical multiplications at once, and training a network consists almost entirely of those. CUDA is the way PyTorch computes on NVIDIA cards.

By default the network trains on the CPU. The GPU has to be chosen on purpose.

## Why you need it

- **Big networks and many rows.** A convolutional network on tens of thousands of pictures trains slowly on a CPU. A GPU is built for exactly this kind of work. In the developers' check on a laptop RTX 3060, a small convolutional network for MNIST ran 3 epochs in 0.63 s, against 6.15 s on the CPU. The Time line in the result shows how much faster it is for you.
- **Heavy datasets.** The description of [CIFAR-10](data/cifar10) says it outright: heavy on CPU.

For small networks and a few hundred rows, training on the CPU is quick anyway, so a GPU is not needed there. If your server has no GPU, train in [Colab](train/colab): there Google provides one.

## How to use it

1. Open the Training section of the right panel.
2. Find the Device field in the Checks group. If it is not there, the server has no GPU it can use.
3. Press "GPU (CUDA)".
4. Press Train.

After training, the caption under the loss curve shows where it ran: "loss curve · cuda" or "… · cpu". The training time is on the Time line.

### Device (device) {#device}

- **CPU** — the default. Training runs on the processor and does not touch the GPU at all.
- **GPU (CUDA)** — training on the graphics card.

The hint under the field: "CPU by default; pick GPU to train on CUDA." The choice is kept in the project; Defaults brings back CPU.

A project file may also hold a third value, `auto`: "the GPU if there is one". There is no button for it: neither button is highlighted then, and the server takes the GPU when one is available.

## Limits

- **The field shows only when the server has a GPU** that PyTorch can use. A server started with every GPU hidden (`CUDA_VISIBLE_DEVICES=-1`, empty or `none`) never trains on a GPU and does not show the field.
- **A project from another machine.** If a project was saved with "GPU (CUDA)" and this server has no GPU, the network trains on the CPU: the editor does not send the GPU choice where there is none. The choice itself stays in the project.
- **The GPU went away.** If the server is still asked to train on a GPU it does not have, training does not start: "There is no GPU to train on". Problems then offers the fix "Train on the CPU".
- **GPU memory.** The network and all the data rows move to the GPU at once. If its memory runs out, lower the number of [samples](train/samples) or train on the CPU.
- **Training only.** The [final test](train/final-test), [Try it](result/try) and [Inside the model](result/inside) always compute on the CPU.
- **Export.** The [PyTorch export](train/export) script trains on the CPU; this field does not affect it.
- **The online version.** The field is not there: nothing trains in the browser. The [Colab](train/colab) notebook takes the GPU by itself when Colab provides one (Runtime → Change runtime type → T4 GPU), and the CPU otherwise; it does not use the editor's choice.

## How it works

1. On loading, the editor asks the server whether it has a GPU (`cuda_available` in the `/health` answer). Only if it does, the Device field appears.
2. When training, the editor sends `"device": "cuda"` (or `"auto"` from a project file), and only when there is a GPU. With CPU chosen, no `device` is sent, and the server takes the processor.
3. The server moves the network and all the rows to the GPU, and trains and measures the epochs there.
4. After training the network goes back to the computer's memory, the rows are dropped, and the GPU frees its memory cache (`torch.cuda.empty_cache()`): the card is shared, and the server does not hold it longer than needed.
5. The weights are written to the file from the computer's memory, so a Save weights file also opens where there is no GPU.

> On Windows a server started with `CUDA_VISIBLE_DEVICES=-1` even removes that variable at start: the NVIDIA driver, started with no visible card, used to crash the process. Training on the CPU takes no video memory then.

## Examples

### Simple example: the same network on the GPU {#example-simple}

A convolutional network for [MNIST](data/mnist) digits: two [Conv2d](layer/Conv2d) layers with [pooling](layer/MaxPool2d) and a [Linear](layer/Linear) to 10 classes, on 6,000 pictures.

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

The network has 20,490 parameters. Open the example and train it on the CPU — note the Time. Then press "GPU (CUDA)" and train again. The caption under the curve changes to "loss curve · cuda"; compare the Time of the two runs.

### Advanced example: CIFAR-10 on the GPU {#example-advanced}

Colour pictures of 32 × 32 and 10 classes. The network is wider and there are more rows: a job for a GPU.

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
  "train": {"dataset": "cifar10", "samples": 20000, "epochs": 10, "lr": 0.001, "batch_size": 64, "optimizer": "adam"},
  "expect": {"params": 60362, "out": [10], "shapes": {"pool1": [32, 16, 16], "pool2": [64, 8, 8]}}
}
```

Parameters: 3 · 32 · 9 + 32 = 896 in the first convolution, 32 · 64 · 9 + 64 = 18,496 in the second and 64 · 8 · 8 · 10 + 10 = 40,970 in the Linear — 60,362 in all. Of the 20,000 pictures, 14,000 go to training: with batches of 64 that is 219 steps per epoch, 2,190 over 10 epochs.

1. Open the example. On the first training the server downloads CIFAR-10 by itself (about 170 MB).
2. If the Device field is there, press "GPU (CUDA)" and Train.
3. If it is not, press Colab: the notebook trains the same network on a Google GPU, if you switch one on in Colab, and the weights come back to the editor with [Load weights](train/load-weights).
4. If the GPU runs out of memory, lower Samples or the Batch size.
