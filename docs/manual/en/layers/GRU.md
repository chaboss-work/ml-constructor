---
id: layer/GRU
title: GRU — a recurrent layer with gates
summary: Reads a sequence step by step like an RNN, but at every step two "gates" decide how much of the old memory to keep and how much to replace with something new.
group: layer/sequence
order: 50
keywords: GRU, gated recurrent unit, recurrent network, gate, hidden state, nn.GRU, CRNN, sequence
---

## What it is

A GRU (gated recurrent unit) reads a sequence one step at a time and keeps a memory — a hidden state of H numbers — like a simple [RNN](layer/RNN). The difference is in how the memory is updated. A GRU has two "gates": sets of numbers between 0 and 1 that work like taps. The update gate decides which part of the memory stays as it is and which part is replaced with something new. The reset gate decides how much of the old memory counts when that new content is worked out.

Thanks to the gates, a GRU can carry a needed number through many steps almost unchanged, while a simple RNN stirs its whole memory anew at every step.

The input is a sequence (L, F): L steps of F numbers each. The output is the last state (H,) or the states after every step (L, H).

## Why you need it

- **Sequences with distant links.** A text, a signal over time, a digit read row by row: the answer may depend on something many steps back.
- **Recognition with convolutions and memory.** Convolutions find the strokes in a picture, and a GRU reads them column by column, left to right. This scheme is used for reading lines of text.
- **A thriftier alternative to LSTM.** A GRU has three groups of weights instead of four and one memory instead of two: with the same sizes it has a quarter fewer parameters than an [LSTM](layer/LSTM).

When to take something else:

- the simplest teaching model: [RNN](layer/RNN);
- a separate long memory, as in classic language models built on recurrent networks: [LSTM](layer/LSTM);
- long texts and fast training: attention ([AttentionBlock](layer/AttentionBlock)), which handles all positions at once.

## How to use it

1. Find **GRU** in the palette on the left, in the "Sequence" family, or type its name into the search box. A click puts the layer on the canvas.
2. Connect it to a source of a sequence (L, F): an [Embedding](layer/Embedding), an Input of shape (L, F), or a picture, which the "auto" connection reads row by row.
3. Set the hidden size, the number of layers and the output's form.
4. Press **Build**. The node shows the output's shape — (H,) or (L, H) — and the number of parameters.

### Hidden size (hidden_size) {#hidden_size}

H, the number of numbers in the memory. It is also the length of the output vector. 64 by default, at least 1.

The larger H, the more the layer can remember, but the parameters grow almost as 3 · H². With F = 28 and H = 64 there are 18,048 of them, with H = 128 already 60,672.

### Layers (num_layers) {#num_layers}

How many GRUs are stacked on top of each other. 1 by default, at least 1.

The second layer reads the sequence of the first layer's states — L steps of H numbers — and so on. Every layer has a memory and weights of its own. The output is the top layer's states. There is no Dropout between the layers.

### Return sequence (return_sequence) {#return_sequence}

What to give out. Off by default.

- **Off**: (H,), the state after the last step. Suits classification.
- **On**: (L, H), the states after every step. Needed before another recurrent layer, attention, a Linear with ["Every position"](layer/Linear#per_token), or a language model's output.

If the "on" output (L, H) goes into an ordinary Linear, the "auto" connection flattens it into a vector of L · H numbers. To take the mean, the maximum or the last step, set the connection to [Sequence → one vector](edge/seq_pool).

## Limits

- **The input is a sequence (L, F).** An "[auto](edge/auto)" connection turns a vector (F) into a sequence of one step (1, F), and the memory is of no use. To read a vector one number per step, set the connection to [Vector → sequence](edge/to_sequence) with "Steps (L)" = F. "Auto" [reads a picture](edge/image_to_sequence) (C, H, W) by rows, giving (H, C · W); on the connection you can also pick columns or pixels.
- **Left to right only.** There is no bidirectional mode.
- **The memory starts from scratch every time.** The starting state is zeros, anew for every sequence; you cannot set your own.
- **The steps go in turn.** Step t cannot be computed before step t − 1, so long sequences take longer than with attention.
- **The server's limit.** A network of more than 25 million parameters does not train on this server.

## How it works

At step t the layer takes the input x_t (F numbers) and the previous state h_{t−1} (H numbers); at the start h_0 = 0. The sigmoid σ turns any number into a number between 0 and 1, and ⊙ is element-wise multiplication.

> reset gate:     r_t = σ(W_ir · x_t + b_ir + W_hr · h_{t−1} + b_hr)

> update gate:    z_t = σ(W_iz · x_t + b_iz + W_hz · h_{t−1} + b_hz)

> new content:    n_t = tanh(W_in · x_t + b_in + r_t ⊙ (W_hn · h_{t−1} + b_hn))

> memory:         h_t = (1 − z_t) ⊙ n_t + z_t ⊙ h_{t−1}

How to read it:

- **r_t** is how much of the past memory counts when the new content n_t is computed. If r is close to 0, n_t hardly depends on the past.
- **z_t** is the share of the old memory that passes into the new one unchanged. If z is close to 1, h_t ≈ h_{t−1}: the number is carried through the step as it is. If z is close to 0, the memory is replaced by the new content.

Each gate has matrices of its own: W_i… of H × F and W_h… of H × H, plus two biases of H.

**The output.** With "Return sequence" off: h_L of the top layer, (H,). With it on: h_1, …, h_L, (L, H).

**Parameters.** The first layer: 3 · H · (F + H + 2) — three groups (r, z, n), each with W_i (H · F), W_h (H · H) and two biases. Every further layer: 3 · H · (H + H + 2). For example, F = 28 and H = 64 give 3 · 64 · 94 = 18,048.

**Starting values.** All weights and biases are random numbers, uniform between −1/√H and 1/√H, as in PyTorch.

**Training.** The gradient — the correction training sends backwards — passes through all the steps in reverse order. Through z_t ⊙ h_{t−1} it can cross many steps barely weakened, as long as the update gate keeps the memory open. That is why a GRU learns links between distant steps better than a simple RNN.

**What the editor does.**

- When building, it checks that a sequence (L, F) arrives and gives out (H,) or (L, H).
- When exporting to PyTorch, the layer becomes the line `Recurrent(nn.GRU(28, 64, batch_first=True), False)`. The export file declares the `Recurrent` class itself: it runs the GRU and returns the whole sequence (True) or the last step (False).

```python
import torch, torch.nn as nn

gru = nn.GRU(28, 64, batch_first=True)          # F = 28, H = 64
x = torch.randn(2, 28, 28)                      # 2 pictures read row by row
out, h_n = gru(x)                               # out: (2, 28, 64)
print(out[:, -1].shape)                         # torch.Size([2, 64]), the last step
print(sum(p.numel() for p in gru.parameters())) # 3 · 64 · (28 + 64 + 2) = 18048
```

## Examples

### Simple example: a digit row by row {#example-simple}

The "auto" connection reads a 28×28 picture of a digit by rows: 28 steps of 28 numbers. A GRU with a memory of 64 numbers goes through it row by row, top to bottom, and gives out its last state, and a Linear picks one of the 10 digits.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "gru", "type": "GRU", "params": {"hidden_size": 64}},
    {"id": "head", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["image", "gru"], ["gru", "head"], ["head", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 18698, "out": [10], "shapes": {"gru": [64], "head": [10]}}
}
```

It has 18,698 parameters: 3 · 64 · (28 + 64 + 2) = 18,048 in the GRU and 650 in the head. By the last row the memory must still hold what was at the top of the digit: the loop of a six or the top bar of a seven. Replace the GRU with an [RNN](layer/RNN) of the same hidden size and compare the accuracy.

### Advanced example: convolutions and a GRU over the columns {#example-advanced}

A [Conv2d](layer/Conv2d) convolution finds 16 kinds of strokes in the digit, [BatchNorm2d](layer/BatchNorm2d) and ReLU even them out and clean them up, and [MaxPool2d](layer/MaxPool2d) shrinks the map to 14×14. The connection to the GRU is set to [Read the image as a sequence](edge/image_to_sequence) by columns (`columns`): each of the 14 columns becomes a step of 16 · 14 = 224 numbers. The GRU reads the columns left to right, the way an eye reads a line of text, and a Linear picks the digit.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "conv", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "bn", "type": "BatchNorm2d", "params": {}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "pool", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2}},
    {"id": "gru", "type": "GRU", "params": {"hidden_size": 64}},
    {"id": "head", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["image", "conv"], ["conv", "bn"], ["bn", "act"], ["act", "pool"], ["pool", "gru"], ["gru", "head"], ["head", "out"]],
  "edge_settings": [
    {"source": "pool", "target": "gru", "transform": "image_to_sequence", "params": {"mode": "columns"}}
  ],
  "train": {"dataset": "mnist"},
  "expect": {"params": 56522, "out": [10], "shapes": {"pool": [16, 14, 14], "gru": [64]}}
}
```

It has 56,522 parameters, 3 · 64 · (224 + 64 + 2) = 55,680 of them in the GRU: every step's input is now 224 numbers. The convolution has 160, the normalization 32, the head 650. Switch the connection from `columns` to `rows` — the GRU will read rows top to bottom — and compare the accuracy.
