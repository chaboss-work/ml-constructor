---
id: layer/Conv1d
title: Conv1d — a 1-D convolution
summary: Slides short learned filters along time and finds typical patterns in a signal: spikes, steps, sounds. The input is channels × time.
group: layer/conv
order: 20
keywords: convolution, 1-D convolution, Conv1d, time series, signal, audio, spectrogram, sensors, Whisper, kernel, stride, padding, nn.Conv1d
---

## What it is

Conv1d is a convolution along a single axis, usually time. It reads data of shape (C, L): C channels and L time steps. A channel is one row of numbers recorded over time. For example, a phone's accelerometer records three channels (acceleration along x, y and z), and 128 readings make a 3 × 128 input.

The layer has filters, also called kernels. A filter is a strip of weights k steps wide that covers all the channels at once. The layer slides the filter along time; at every position it multiplies the numbers under it by the weights and adds them up. The result is a new row: the filter's response at every moment. Where the signal holds the filter's pattern, the response is large. There are as many output rows as filters.

It is the same as [Conv2d](layer/Conv2d), except that the filter moves along one axis instead of two. The network finds the filters' weights itself during training.

## Why you need it

- **Signals over time.** Audio, sensors, heart rate, prices, and any series where neighbouring readings belong together.
- **To find a short pattern wherever it is.** One and the same filter crosses the whole recording and finds a spike at the start just as at the end.
- **To be faster than a recurrent network.** An [LSTM](layer/LSTM) reads the steps one by one, while a convolution handles all positions at once.
- **To shorten a long sequence.** A convolution with stride 2 halves the length. Whisper, a speech recognition model, puts two Conv1d layers in front of its transformer, and the second one, with stride 2, halves the audio's length.
- **Text.** After an [Embedding](layer/Embedding) and a [Transpose](layer/Transpose), a convolution looks at several neighbouring words at once.

When not to use it. Pictures need a [Conv2d](layer/Conv2d), volumes and videos a [Conv3d](layer/Conv3d). If links between distant moments matter, [attention](layer/MultiheadAttention) or an LSTM fit better: a convolution only sees its own window.

## How to use it

1. Find **Conv1d** in the palette on the left, in the "Convolution" family, or type its name into the search box.
2. Feed it data of shape (C, L): channels first, then time. For example, an Input with the shape "3, 128" holds three channels of 128 steps.
3. Set the number of filters, the kernel size, the stride and the padding.
4. Press **Build**. The node shows the output's shape (C_out, L_out) and the number of parameters.

You do not set the number of input channels: the layer reads it from the input's shape.

### Out channels (out_channels) {#out_channels}

How many filters the layer has, that is, how many rows it gives out. 64 by default, at least 1.

- Usually 16 to 128. Further on in a network the channels often grow while the length shrinks.
- The layer's parameters grow with the product of the input and output channels.

### Kernel size (kernel_size) {#kernel_size}

The filter's width in time steps. 3 by default, at least 1.

- **3–7** is the usual choice: the filter sees a few neighbouring readings.
- **Larger**: the filter catches longer patterns but has more weights. Several narrow filters in a row are often used instead of one wide one.
- **1**: the filter does not look at the neighbours and only mixes the channels at every moment.

The kernel cannot be longer than the signal plus its padding; otherwise the build stops with an error.

### Stride (stride) {#stride}

How many time steps the filter moves at a time. 1 by default, at least 1.

- **1**: the filter stops at every position, and the length stays the same or shrinks a little.
- **2**: the length is roughly halved. The palette has no pooling for 1-D data, so this is the way to shorten it.

### Padding (padding) {#padding}

How many zeros to add at each end of the signal before the convolution. **1** by default, at least 0.

With a kernel of 3 and stride 1, padding 1 keeps the length: 128 steps in, 128 out. To keep the length with another odd kernel, set (k − 1) / 2: 2 for a kernel of 5, 3 for 7. If you change the kernel, remember to change the padding too.

## Limits

- **The input must have exactly two axes, (C, L), and the order matters: channels first, then time.** The rest of the editor keeps a sequence the other way round, as (L, F): steps, then features. That is how an Input of shape (L, F), an [Embedding](layer/Embedding) and the attention layers give it out. Conv1d reads such a sequence wrongly: the steps become channels and the features become time. The network builds, but it looks for patterns in the wrong place. Put a [Transpose](layer/Transpose) in front of Conv1d, and after it, before attention or an LSTM, another Transpose back.
- **What an "auto" connection does.** A vector of n numbers becomes one channel of length n, that is (1, n). A picture (C, H, W) is read row by row: (H, C · W). So every row of the picture becomes a channel. Use Conv2d for pictures. A four-axis volume cannot be adapted to Conv1d at all.
- **The kernel has to fit.** If L + 2 · padding is smaller than the kernel, the build stops with an error. For example, with 30 steps, a kernel of 40 and padding 1 the message is "Conv1d ('c1'): a 40-wide kernel does not fit in 30", with the hint "Use a smaller kernel or more padding." and the fixes "Add padding 20" and "Use a 32-wide kernel".
- **The values are checked when building.** Channels, kernel and stride start at 1, padding at 0. Otherwise there is an error such as "Conv1d “…”: “Stride” must be at least 1, got 0", with a fix that sets the default value (and, when it differs, the nearest limit).
- **The padding is always the same at both ends.** So at every point the filter also sees a few of the following steps. There is no causal convolution that only looks into the past, as in WaveNet. There is also no dilated kernel and no channel groups.
- **There is no pooling for Conv1d.** A [MaxPool2d](layer/MaxPool2d) after Conv1d does not fit: an "auto" connection folds (C, L) into a 1 × C × L picture, and the pooling halves not only the time but the number of channels too. Shorten with the convolution's stride instead.
- **Normalization.** A [BatchNorm1d](layer/BatchNorm1d) fits after Conv1d: it takes (C, L) and normalizes every channel.
- **Training limit.** A network of more than 25 million parameters does not train on this server: you can build it and look at it.

## How it works

Say data of shape (C_in, L) comes in, and the layer has C_out filters, a kernel k, a stride s and a padding p. First, p zeros are added at each end of the signal; call the result x. Then, for every output channel o and every position t:

> y[o, t] = b[o] + the sum of W[o, c, u] · x[c, t·s + u] over all input channels c and all u from 0 to k − 1.

Filter o is laid on the signal starting at position t·s: every weight is multiplied by the number under it in every input channel, everything is added up, and the shift b[o] is added.

**Output length:**

> L_out = ⌊(L + 2·p − k) / s⌋ + 1, where ⌊ ⌋ rounds down.

For 128 steps: kernel 3, stride 1, padding 1 give 128; kernel 5, stride 1, padding 2 give 128; kernel 5, stride 2, padding 2 give 64; kernel 3, stride 1, no padding give 126.

**Parameters.** Every filter has C_in · k weights and one shift:

> parameters = C_in · C_out · k + C_out

For 3 input channels, 16 filters and a kernel of 5: 3 · 16 · 5 + 16 = 256. The signal's length is not in the formula.

**Receptive field** is the part of the input one output number depends on. It is worked out as for [Conv2d](layer/Conv2d), only along one axis: r = 1 + (k₁ − 1) + (k₂ − 1) · s₁ + … Two convolutions with a kernel of 5, the first with stride 1, see 9 steps. To see a long piece of a signal, convolutions are stacked one after another and the signal is shortened with a stride.

**Starting values.** The editor builds the layer as PyTorch's `nn.Conv1d` and keeps its starting values: every weight and shift is drawn at random, evenly, from −1/√n to 1/√n, where n = C_in · k.

**What the editor does.**

- It takes the shape that arrives through the connection and checks that it has two axes. The number of input channels C_in is the first axis.
- It checks the settings and works out L_out with the formula above. If the output would be empty, it shows an error with fixes.
- It shows the output's shape and the number of parameters on the node and in the right panel.
- When exporting to PyTorch, the layer becomes the line `nn.Conv1d(C_in, C_out, kernel_size=k, stride=s, padding=p)`.

```python
import torch
import torch.nn as nn

conv = nn.Conv1d(3, 16, kernel_size=5, stride=2, padding=2)
x = torch.randn(8, 3, 128)                           # a batch of 8 recordings: 3 channels × 128 steps
print(conv(x).shape)                                 # torch.Size([8, 16, 64])
print(sum(p.numel() for p in conv.parameters()))     # 256 = 3·16·5 + 16
```

## Examples

### Simple example: telling a movement from sensors {#example-simple}

A phone records acceleration along three axes, 128 readings per recording, and the task is to tell what the person was doing: walking, running, sitting — 6 kinds of movement in all. The first convolution, with a kernel of 5, looks for short patterns in all three channels at once and keeps the length. The second one, with stride 2, builds longer patterns out of them and shortens the recording to 64 steps. The connection into Linear flattens 32 × 64 = 2,048 numbers into a vector.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [3, 128]}},
    {"id": "c1", "type": "Conv1d", "params": {"out_channels": 16, "kernel_size": 5, "stride": 1, "padding": 2}},
    {"id": "r1", "type": "ReLU", "params": {}},
    {"id": "c2", "type": "Conv1d", "params": {"out_channels": 32, "kernel_size": 5, "stride": 2, "padding": 2}},
    {"id": "r2", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 6}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "c1"], ["c1", "r1"], ["r1", "c2"], ["c2", "r2"], ["r2", "fc"], ["fc", "out"]],
  "train": {"dataset": "blobs"},
  "expect": {"params": 15142, "out": [6], "shapes": {"c1": [16, 128], "c2": [32, 64]}}
}
```

It has 256 + 2,592 + 12,294 = 15,142 parameters. The constructor has no real sensor recordings, so the example trains on the ["Gaussian blobs"](data/blobs) dataset: it fits any input shape and checks that the network is built correctly and learns. To keep Linear from growing with the recording's length, you can keep one number per channel. Insert a [Transpose](layer/Transpose) node between `r2` and `fc`, and on the connection from it to `fc` choose ["Sequence → one vector"](edge/seq_pool) in max mode. Linear then receives 32 numbers instead of 2,048: for every filter, its strongest response over the whole recording.

### Advanced example: how Whisper reads audio {#example-advanced}

Whisper first turns audio into a spectrogram, a table of "frequency band × moment in time". Every frequency band is a channel here: 40 bands × 200 moments. The real Whisper has 80 bands and 3,000 moments per 30 seconds of audio; everything here is smaller so that the network computes quickly. Two Conv1d layers with a [GELU](layer/GELU) activation read the spectrogram, and the second one, with stride 2, shortens it to 100 moments. [Transpose](layer/Transpose) turns (channels, time) into the sequence (time, features) that a [TransformerEncoderLayer](layer/TransformerEncoderLayer) expects. The connection after the transformer averages all 100 moments into one vector, and Linear picks one of 10 voice commands.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [40, 200]}},
    {"id": "c1", "type": "Conv1d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "g1", "type": "GELU", "params": {}},
    {"id": "c2", "type": "Conv1d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 2, "padding": 1}},
    {"id": "g2", "type": "GELU", "params": {}},
    {"id": "tr", "type": "Transpose", "params": {}},
    {"id": "enc", "type": "TransformerEncoderLayer", "params": {"nhead": 4, "dim_feedforward": 128, "dropout": 0.1, "activation": "gelu"}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "c1"], ["c1", "g1"], ["g1", "c2"], ["c2", "g2"], ["g2", "tr"], ["tr", "enc"], ["enc", "fc"], ["fc", "out"]],
  "edge_settings": [{"source": "enc", "target": "fc", "transform": "seq_pool", "params": {"mode": "mean"}}],
  "train": {"dataset": "blobs"},
  "expect": {"params": 54218, "out": [10], "shapes": {"c1": [64, 200], "c2": [64, 100], "tr": [100, 64], "enc": [100, 64]}}
}
```

It has 54,218 parameters: 7,744 and 12,352 in the convolutions, 33,472 in the transformer and 650 in Linear. The stride-2 convolution matters here: attention compares every moment with every other, and 100 moments instead of 200 means four times fewer pairs. Try deleting `tr`, connecting `g2` to `enc` directly, and press "Build". The network builds, but the transformer now treats the 64 channels as steps and the 100 moments as features. There is no error; the meaning of the axes is simply mixed up. Here too, the "Gaussian blobs" dataset only checks that the network learns.
