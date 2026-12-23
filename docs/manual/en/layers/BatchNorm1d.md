---
id: layer/BatchNorm1d
title: BatchNorm1d — batch normalization for vectors and signals
summary: Brings every feature (or channel) to mean 0 and spread 1 over the whole batch, then stretches and shifts it by learned numbers.
group: layer/norm
order: 10
keywords: batch normalization, BN, normalization, nn.BatchNorm1d, running mean, running variance, MLP, Conv1d
---

## What it is

BatchNorm1d evens out the scale of the numbers inside a network. A network does not learn from one example at a time but from small packs called batches: say, 64 rows of a table at once. The layer looks at the whole batch and works out each feature's mean and spread. It then recomputes the feature so that its mean becomes 0 and its spread 1, and finally multiplies it by a learned scale and adds a learned shift.

The shape stays the same: what comes in goes out, only with other numbers. The layer takes a vector (F), such as a table row after a Linear, or a one-dimensional feature map (C, L): C channels of L values each, as a [Conv1d](layer/Conv1d) convolution gives out.

## Why you need it

- **To train MLPs on tables faster and more smoothly.** When the numbers entering every layer stay near zero with a spread near 1, you can use a larger [learning rate](train/lr), and the loss falls more evenly.
- **Convolutional networks for signals.** After a Conv1d on sound, sensor data or prices, BatchNorm1d normalizes every channel.
- **Deep networks.** Normalization helps the gradients — the corrections training sends back from the output towards the input — neither fade away nor blow up on the way.
- **A little regularization.** The mean and the spread depend on which examples landed in the batch. This slight noise keeps the network from memorizing its training examples.

When to take something else:

- small batches (fewer than 16 examples): [LayerNorm](layer/LayerNorm), which works out the mean inside one example and does not depend on the batch;
- a sequence of tokens (L, F) in a transformer: [LayerNorm](layer/LayerNorm) with "Each position", or [RMSNorm](layer/RMSNorm);
- pictures (C, H, W) after a Conv2d: [BatchNorm2d](layer/BatchNorm2d).

## How to use it

1. Find **BatchNorm1d** in the palette on the left, in the "Normalization" family, or type its name into the search box. A click puts the layer on the canvas.
2. Put it right after a layer with weights and before the activation function: Linear → BatchNorm1d → ReLU, or Conv1d → BatchNorm1d → ReLU. The Linear in front of it can have its [Bias](layer/Linear#bias) switched off: the normalization subtracts the mean anyway, so the shift would be lost.
3. Press **Build**. The node shows its shape — the same as its input's — and its number of parameters: 2 per feature or channel.

The layer has no settings. It finds the number of features from the input's shape. Everything else is PyTorch's default: ε = 0.00001 and a momentum of 0.1 for the running averages (explained under "How it works").

## Limits

- **The input is a vector (F) or (C, L).** An "[auto](edge/auto)" connection silently [flattens](edge/flatten) a picture (C, H, W) into a vector, and the layer then normalizes every pixel on its own: for 1×28×28 that is 784 features and 1,568 parameters. After a Conv2d, take [BatchNorm2d](layer/BatchNorm2d). If the connection is pinned to a transform that keeps three axes, the build stops with the error "BatchNorm1d … reads a vector or a sequence, but receives …".
- **The first axis is always taken as the channels.** For (C, L) after a Conv1d that is right. But in a sequence of tokens (L, F) the first axis is the positions, so the layer normalizes every position instead of every feature. For tokens, take LayerNorm.
- **A batch must hold more than one example.** In training the layer divides by the spread over the batch. A vector from a single example has no spread, and PyTorch stops training with an error: a channel needs more than one value. This happens when the number of training rows leaves a remainder of 1 when divided by the [batch size](train/batch): the epoch's last batch is a single row. Change the batch size or the number of samples. An input (C, L) with L above 1 is safe: every channel has enough values.
- **Training and use behave differently.** In training the layer uses the current batch's mean and spread; when measured and in use, the running averages it has gathered. If new data differ noticeably from the training data, the answers shift.
- **A small batch gives noisy statistics.** With only a few examples per batch, the mean and the spread jump from batch to batch. The layer's hint recommends batches of 16 rows or more, and [LayerNorm](layer/LayerNorm) for tiny ones.
- **The server's limit.** The layer is small, but it counts towards the total: a network of more than 25 million parameters does not train on this server.

## How it works

Say a batch holds B examples, each a vector x of F features. For every feature j the layer works out, over the batch, the mean μ and the variance σ² — the average squared distance from the mean:

> μ_j = (x_1j + x_2j + … + x_Bj) / B,   σ²_j = ((x_1j − μ_j)² + … + (x_Bj − μ_j)²) / B

It then normalizes and applies a learned scale γ_j and shift β_j:

> y_ij = γ_j · (x_ij − μ_j) / √(σ²_j + ε) + β_j,   where ε = 0.00001

The small ε guards against dividing by zero when a feature is the same across the whole batch.

**An input (C, L).** The same, but the feature is the channel — the first axis — and the mean and variance of channel c are taken over all its B · L numbers: over the batch's examples and over every position. After a convolution that makes sense: a convolution looks for the same pattern along the whole signal, so a channel's numbers at different positions are alike.

**Parameters.** γ and β hold one number per feature or channel: 2 · C in all. For 64 features that is 128 parameters. They do not change the shape.

**Running averages.** Besides its parameters, the layer keeps two vectors that the gradient does not touch: a running mean and a running variance. They start at 0 and 1. After every training batch they are updated:

> running = 0.9 · running + 0.1 · the batch's value

For the running variance PyTorch takes the unbiased estimate, dividing the sum of squares by B − 1 rather than B. When measured and in use, the layer puts the running values in place of μ and σ², so an example's answer does not depend on its neighbours in the batch. These vectors are saved together with the weights, for example in [checkpoints](train/checkpoints).

**Starting values.** γ = 1 and β = 0: at first the layer only normalizes.

**Training.** The gradient flows through the mean and the variance too: PyTorch takes into account that every example affects the whole batch's statistics. The optimizer changes γ and β like any other weights.

**Which mode when.** Training steps run in training mode, with the batch's statistics. The accuracy after every epoch, the final test, [Try it](result/try), [Inside the model](result/inside) and the [Run once](train/run-once) button work in evaluation mode, with the running averages. In a network not yet trained they are 0 and 1, so Run once barely changes the numbers at this layer.

**What the editor does.**

- When building, it checks that a vector or (C, L) arrives and takes the number of channels C — the first axis.
- The output's shape is the input's shape; there are 2 · C parameters.
- When exporting to PyTorch, the layer becomes the line `nn.BatchNorm1d(C, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)`.

```python
import torch, torch.nn as nn

bn = nn.BatchNorm1d(4)                # 4 features: γ and β of 4 numbers each = 8 parameters
x = torch.randn(32, 4) * 5 + 3        # a batch of 32 vectors: mean about 3, spread about 5
y = bn(x)                             # training mode: this batch's statistics
print(y.mean(0), y.std(0))            # about 0 and about 1 for every feature
print(bn.running_mean)                # 0.1 · the batch's mean: about 0.3
```

## Examples

### Simple example: an MLP on concentric shells {#example-simple}

In the [Concentric shells](data/shells) dataset the class is a point's distance from the centre: class 0 lies on a sphere of radius 1, class 1 on one of radius 2, and so on. The higher the class, the larger the input numbers. A Linear turns the 16 input numbers into 64 hidden features, BatchNorm1d brings each of them to mean 0 and spread 1 over the batch, ReLU adds a non-linearity, and the last Linear scores each of the 4 classes. The first Linear has its bias switched off: BatchNorm1d subtracts the mean anyway.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [16]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 64, "bias": false}},
    {"id": "bn", "type": "BatchNorm1d", "params": {}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "bn"], ["bn", "act"], ["act", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "shells"},
  "expect": {"params": 1412, "out": [4], "shapes": {"bn": [64]}}
}
```

It has 16 · 64 + 2 · 64 + (64 · 4 + 4) = 1,024 + 128 + 260 = 1,412 parameters, and only 128 of them belong to the normalization. Train the network, then remove BatchNorm1d (or switch its node off) and train again with the same settings — compare the loss curves.

### Advanced example: a convolutional network for a signal {#example-advanced}

A signal comes in: one channel of 128 values, say a sensor's recording. Two [Conv1d](layer/Conv1d) convolutions look for short patterns in it; after each, BatchNorm1d normalizes the channels and ReLU adds a non-linearity. The second convolution, with stride 2, makes the signal half as long. At the end an "auto" connection flattens 32 channels of 64 values into a vector of 2,048 numbers, and a Linear picks one of 4 classes. With [Gaussian blobs](data/blobs) every class has a signal pattern of its own, with noise added.

```mlc-graph
{
  "nodes": [
    {"id": "signal", "type": "Input", "params": {"shape": [1, 128]}},
    {"id": "conv1", "type": "Conv1d", "params": {"out_channels": 16, "kernel_size": 5, "stride": 1, "padding": 2}},
    {"id": "bn1", "type": "BatchNorm1d", "params": {}},
    {"id": "act1", "type": "ReLU", "params": {}},
    {"id": "conv2", "type": "Conv1d", "params": {"out_channels": 32, "kernel_size": 5, "stride": 2, "padding": 2}},
    {"id": "bn2", "type": "BatchNorm1d", "params": {}},
    {"id": "act2", "type": "ReLU", "params": {}},
    {"id": "head", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["signal", "conv1"], ["conv1", "bn1"], ["bn1", "act1"], ["act1", "conv2"], ["conv2", "bn2"], ["bn2", "act2"], ["act2", "head"], ["head", "out"]],
  "train": {"dataset": "blobs"},
  "expect": {"params": 10980, "out": [4], "shapes": {"bn1": [16, 128], "bn2": [32, 64]}}
}
```

Here the layer's input is (C, L), so BatchNorm1d normalizes every channel over all the batch's examples and all positions at once: `bn1` has 16 channels and 32 parameters, `bn2` 32 channels and 64 parameters. The whole network has 10,980 parameters, most of them in the head: 2,048 · 4 + 4 = 8,196. Put BatchNorm1d after convolutions over a picture, and the connection flattens the picture into a vector: the layer then normalizes every pixel on its own, and the idea of a "channel" is lost.
