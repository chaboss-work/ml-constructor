---
id: layer/Transpose
title: Transpose — swap the two axes
summary: Swaps the two axes of each example: (A, B) becomes (B, A). That is how features over time (channels, time) turn into a sequence (time, channels).
group: layer/shape
order: 20
keywords: transpose, транспонирование, swap axes, channels and time, каналы и время, sequence, Conv1d, GRU, attention, Whisper
---

## What it is

Transpose takes an example with two axes — an A × B table — and flips it so that the rows become the columns. The shape (A, B) turns into (B, A). The numbers stay the same; only their order changes.

Why flip a table? Different layers expect time on different axes. A [Conv1d](layer/Conv1d) convolution reads the shape (channels, time): first which features, then when. Recurrent layers and attention read (time, features): a sequence of steps, each with its own set of numbers. Transpose turns one into the other.

## Why you need it

- **Convolution first, then attention.** That is how Whisper's audio encoder is built: two Conv1d layers read the spectrogram (frequencies, time), Transpose makes it a sequence (time, features), and attention takes over from there.
- **Data lying the "wrong way round".** If each of your examples has the features along the rows and time along the columns, and the layer expects the opposite, Transpose fixes that for free.
- **Going back.** After attention or a recurrent layer you can return to (channels, time) to apply a Conv1d again.

When not to use it. To change the shape while keeping the order of the numbers, use the ["Reshape (same values)"](edge/reshape) connection: turning (6, 4) into (4, 6) without moving any numbers is not the same as Transpose. A picture (C, H, W) does not fit Transpose; to read it as a sequence, there is the ["Read the image as a sequence"](edge/image_to_sequence) connection.

## How to use it

1. Find **Transpose** in the palette on the left, under "Reshape", or type its name into the search box. A click puts it on the canvas.
2. Connect a layer that gives a two-axis shape to the Transpose, and the Transpose to the next layer.
3. The layer has no settings: it always swaps the example's two axes.
4. Press **Build** and check on the node that the shape has flipped, for example (64, 50) into (50, 64).

## Limits

- **Exactly two axes.** Transpose takes only the shape (A, B). If a picture (C, H, W) arrives, an Auto connection first reads it row by row as a sequence (H, C · W), and (C · W, H) comes out. A vector (n) becomes a one-step sequence (1, n) on an Auto connection, and (n, 1) comes out. If the connection is set to a transform that does not give two axes, the build stops.
- **You cannot pick the axes.** It is always the example's two axes that swap. The batch axis — the example's number within the pack — is not involved.
- **The editor does not know where time is.** A GRU accepts both (8, 30) and (30, 8): it reads 8 steps of 30 numbers in the first case and 30 steps of 8 in the second. Neither is an error. Which axis is time is up to you, and Transpose is what you need when time sits on the wrong one.
- **No parameters**, so the layer does not count towards the 25-million-parameter limit.

## How it works

Say an example of shape (A, B) arrives. The output has the shape (B, A), and each number moves to its mirrored place:

> y[j, i] = x[i, j] for every i from 0 to A − 1 and j from 0 to B − 1

Row i of the input becomes column i of the output. If the input is audio features (80 frequencies, 100 moments), the output is 100 moments with 80 numbers each.

**Parameters.** None: 0.

**Computation.** In PyTorch the layer is `x.transpose(1, 2)`: axes 1 and 2 of the tensor swap, and axis 0 (the batch) stays where it is. No number is recomputed.

**Training.** The gradient goes back the same way, with its axes swapped too.

**What the editor does.** It checks that exactly two axes arrive, picks the connection's transform if needed (Auto), and shows the new shape (B, A) on the node. PyTorch has no ready-made layer for this, so in the export Transpose becomes `Transpose()`, and the constructor's module code, which contains this small class, is copied into the file.

```python
import torch

x = torch.randn(2, 8, 30)        # a batch of 2 examples: 8 features × 30 moments
y = x.transpose(1, 2)            # axis 0 is the batch; leave it alone
print(y.shape)                   # torch.Size([2, 30, 8])
print(torch.equal(x[0, 3, 7], y[0, 7, 3]))   # True: the number moved from (3, 7) to (7, 3)
```

## Examples

### Simple example: features over time for a GRU {#example-simple}

Each example is 8 features recorded at 30 moments, shape (8, 30): features along the rows, time along the columns. A [GRU](layer/GRU) is a recurrent layer: it reads a sequence step by step and remembers what it has read. It needs the shape (time, features), so a Transpose goes in front of it.

```mlc-graph
{
  "nodes": [
    {"id": "feats", "type": "Input", "params": {"shape": [8, 30]}},
    {"id": "swap", "type": "Transpose", "params": {}},
    {"id": "gru", "type": "GRU", "params": {"hidden_size": 32}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["feats", "swap"], ["swap", "gru"], ["gru", "fc"], ["fc", "out"]],
  "train": {"dataset": "blobs"},
  "expect": {"params": 4131, "out": [3], "shapes": {"swap": [30, 8], "gru": [32]}}
}
```

Transpose turns (8, 30) into (30, 8): 30 steps of 8 numbers. The GRU goes through all 30 steps and hands over its state after the last one — 32 numbers — and the Linear picks one of 3 classes. Transpose has no parameters, the GRU has 4,032 and the Linear 99, 4,131 in all. The constructor has no dataset of this shape, so Gaussian blobs, which adapt to any shape, will do for a try.

Delete the Transpose and connect `feats` straight to `gru`. The build still passes, but the GRU now reads 8 steps of 30 numbers — it walks along the features instead of along time. It even gets more parameters, 6,144 instead of 4,032, because every step now carries 30 numbers.

### Advanced example: a Whisper-style audio encoder {#example-advanced}

Here the sound comes as a spectrogram: 40 frequency bands (channels) at 100 moments, shape (40, 100). Two Conv1d convolutions read it along time, and the second one, with a stride of 2, halves the time axis. Transpose turns (64, 50) into the sequence (50, 64): 50 moments of 64 features. Then a [Position embedding](layer/PositionEmbedding) adds a mark of its place to every moment, and an [attention block](layer/AttentionBlock) lets every moment look at all the others.

```mlc-graph
{
  "nodes": [
    {"id": "audio", "type": "Input", "params": {"shape": [40, 100], "name": "audio"}},
    {"id": "conv1", "type": "Conv1d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "gelu1", "type": "GELU", "params": {}},
    {"id": "conv2", "type": "Conv1d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 2, "padding": 1}},
    {"id": "gelu2", "type": "GELU", "params": {}},
    {"id": "to_seq", "type": "Transpose", "params": {}},
    {"id": "pos", "type": "PositionEmbedding", "params": {"length": 50, "kind": "sinusoidal"}},
    {"id": "attn", "type": "AttentionBlock", "params": {"heads": 4}},
    {"id": "head", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["audio", "conv1"], ["conv1", "gelu1"], ["gelu1", "conv2"], ["conv2", "gelu2"], ["gelu2", "to_seq"], ["to_seq", "pos"], ["pos", "attn"], ["attn", "head"], ["head", "out"]],
  "edge_settings": [{"source": "attn", "target": "head", "transform": "seq_pool", "params": {"mode": "mean"}}],
  "train": {"dataset": "blobs"},
  "expect": {"params": 40714, "out": [10], "shapes": {"conv2": [64, 50], "to_seq": [50, 64], "attn": [50, 64]}}
}
```

This is how the Whisper encoder in the library begins: Conv1d, GELU, Conv1d with a stride of 2, GELU, Transpose, Position embedding. Here, after the attention, a ["Sequence → one vector"](edge/seq_pool) connection averages the 50 moments into one vector of 64 numbers, and the Linear picks one of 10 words or sounds. The network has 40,714 parameters. Of these, 50 · 64 = 3,200 are the Position embedding's table of sinusoids: it is stored along with the weights but never trained.

Without the Transpose the network would not build: the Position embedding of length 50 expects 50 positions, but 64 would arrive. It is worse when the two lengths are equal: then the build passes, and the attention compares channels with each other instead of moments in time.
