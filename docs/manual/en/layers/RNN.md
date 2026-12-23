---
id: layer/RNN
title: RNN — a simple recurrent network
summary: Reads a sequence step by step and keeps a memory — a hidden state of H numbers that every step recomputes from the new input and the previous memory.
group: layer/sequence
order: 40
keywords: RNN, recurrent network, Elman, hidden state, sequence, nn.RNN, tanh, relu
---

## What it is

An RNN (recurrent neural network) reads a sequence one step at a time, the way a person reads a text word by word. It has a memory — the hidden state, a vector of H numbers. At every step the layer takes the new input and the previous state and computes a new state from them. The last state holds everything read so far, in compressed form.

The input is a sequence (L, F): L steps of F numbers each. The output is either just the last state (H,) or the states after every step (L, H). The "Return sequence" setting decides which.

This RNN is the simplest one, called the Elman RNN: one formula, no "gates". [GRU](layer/GRU) and [LSTM](layer/LSTM) are its improved versions, which hold on to the distant past better.

## Why you need it

- **Sequences where order matters.** The next token in a short window, an MNIST digit read row by row, a short signal.
- **To understand how recurrent networks work.** The formula fits on one line, and it has the fewest parameters: with the same sizes a GRU has three times as many, an LSTM four times.
- **To squeeze a sequence into one vector.** The last state is a ready description of the whole sequence for a classifier.

When to take something else:

- you need to remember what was far behind: [LSTM](layer/LSTM) or [GRU](layer/GRU), whose gates decide what to keep and what to forget;
- long texts and fast training: attention ([AttentionBlock](layer/AttentionBlock)), which handles all positions at once, while an RNN goes strictly in turn;
- the order does not matter: a [Linear](layer/Linear) or convolutions will do.

## How to use it

1. Find **RNN** in the palette on the left, in the "Sequence" family, or type its name into the search box. A click puts the layer on the canvas.
2. Connect it to a source of a sequence (L, F): an [Embedding](layer/Embedding), an Input of shape (L, F), or a picture, which the "auto" connection reads row by row.
3. Set the hidden size, the number of layers, the output's form and the nonlinearity.
4. Press **Build**. The node shows the output's shape — (H,) or (L, H) — and the number of parameters.

### Hidden size (hidden_size) {#hidden_size}

H, the number of numbers in the memory. It is also the length of the output vector. 64 by default, at least 1.

The larger H, the more the layer can remember, but the parameters grow almost as H²: the memory matrix is H × H. With H = 64 that is 4,096 weights, with H = 128 already 16,384.

### Layers (num_layers) {#num_layers}

How many RNNs are stacked on top of each other. 1 by default, at least 1.

The second layer reads the sequence of the first layer's states — L steps of H numbers — the third reads the second, and so on. Every layer has a memory and weights of its own. The output is the top layer's states. There is no Dropout between the layers.

### Return sequence (return_sequence) {#return_sequence}

What to give out. Off by default.

- **Off**: (H,), the state after the last step. Suits classification: the connection leads straight into a Linear.
- **On**: (L, H), the states after every step. Needed if another recurrent layer follows, or attention, a Linear with ["Every position"](layer/Linear#per_token), or a language model's output with "Every position".

If the "on" output (L, H) goes into an ordinary Linear, the "auto" connection flattens it into a vector of L · H numbers. To take the mean over the steps or the last step, set the connection to [Sequence → one vector](edge/seq_pool).

### Nonlinearity (nonlinearity) {#nonlinearity}

The function the sum goes through at every step: `tanh` (the default) or `relu`.

`tanh` keeps every number of the state between −1 and 1. `relu` puts no upper bound on it, and the state can grow from step to step. Any other value is an error: "RNN 'rnn': nonlinearity must be 'tanh' or 'relu', got 'sigmoid'". The editor offers to set `tanh` or `relu` with one click.

## Limits

- **The input is a sequence (L, F).** An "[auto](edge/auto)" connection turns a vector (F) into a sequence of one step (1, F): the RNN takes one step, and the memory is of no use. To read a vector one number per step, set the connection to [Vector → sequence](edge/to_sequence) with "Steps (L)" = F, which gives (F, 1). "Auto" [reads a picture](edge/image_to_sequence) (C, H, W) by rows: (H, C · W). Columns or pixels can be chosen too.
- **Left to right only.** The layer has no bidirectional mode that would also read the sequence from the end.
- **The memory starts from scratch every time.** The starting state is zeros, anew for every sequence. You cannot set your own, and the state is not carried over between batches.
- **The steps go in turn.** Step t cannot be computed before step t − 1, so long sequences take longer than with attention.
- **A short memory.** In training, the corrections that travel back through many steps usually fade quickly in a simple RNN. So it learns links between distant steps poorly — that is what LSTM and GRU are for.
- **The server's limit.** A network of more than 25 million parameters does not train on this server.

## How it works

At step t (t = 1, …, L) the layer takes the step's input x_t — F numbers — and the previous state h_{t−1} — H numbers. At the start h_0 = 0.

> h_t = tanh(W_ih · x_t + b_ih + W_hh · h_{t−1} + b_hh)

W_ih is an H × F matrix, W_hh an H × H matrix, b_ih and b_hh hold H numbers each. The weights are the same at every step: the layer applies one formula L times in a row. With `relu`, relu takes the place of tanh.

**Several layers.** Layer k takes the states h_t of layer k − 1 as its input: for it, F is replaced by H.

**The output.** With "Return sequence" off: h_L of the top layer, shape (H,). With it on: h_1, …, h_L of the top layer, shape (L, H).

**Parameters.** The first layer: H · (F + H + 2) — that is W_ih (H · F), W_hh (H · H) and two biases of H. Every further layer: H · (H + H + 2). For example, with F = 28, H = 128 and two layers: 128 · 158 = 20,224 and 128 · 258 = 33,024.

**Starting values.** All weights and biases are random numbers, uniform between −1/√H and 1/√H, as in PyTorch. With H = 64 that is between −0.125 and 0.125.

**Training.** The gradient — the correction training sends backwards — passes through all the steps in reverse order; this is called backpropagation through time. The weights are shared by all steps, so the corrections from every step add up.

**What the editor does.**

- When building, it checks that a sequence (L, F) arrives, takes F from the second axis, and gives out (H,) or (L, H).
- When exporting to PyTorch, the layer becomes the line `Recurrent(nn.RNN(16, 64, batch_first=True), False)`. The export file declares the small `Recurrent` class itself: it runs the RNN and returns the whole sequence (True) or only the last step (False).

```python
import torch, torch.nn as nn

rnn = nn.RNN(28, 64, batch_first=True)          # F = 28, H = 64
x = torch.randn(2, 28, 28)                      # 2 pictures read row by row
out, h_n = rnn(x)                               # out: (2, 28, 64), every step
last = out[:, -1]                               # (2, 64), as with "Return sequence" off
print(sum(p.numel() for p in rnn.parameters())) # 64 · (28 + 64 + 2) = 6016
```

## Examples

### Simple example: the next token {#example-simple}

The [Next token](data/tokens) dataset gives 16 numbers with a repeating pattern, and the answer is the number that comes next. Embedding turns every number into a vector of 16 numbers, the RNN reads the 16 vectors in turn and gives out its last state of 64 numbers. A Linear turns it into scores for the 16 possible tokens.

```mlc-graph
{
  "nodes": [
    {"id": "tokens", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 16, "embedding_dim": 16}},
    {"id": "rnn", "type": "RNN", "params": {"hidden_size": 64}},
    {"id": "head", "type": "Linear", "params": {"out_features": 16}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["tokens", "emb"], ["emb", "rnn"], ["rnn", "head"], ["head", "out"]],
  "train": {"dataset": "tokens"},
  "expect": {"params": 6544, "out": [16], "shapes": {"emb": [16, 16], "rnn": [64]}}
}
```

It has 6,544 parameters: the table 256, the RNN 64 · (16 + 64 + 2) = 5,248, the head 1,040. To continue the pattern, the network has to remember the last few tokens. Set "Hidden size" to 8 and train again: there is less memory now — compare the curves.

### Advanced example: two RNNs read a digit row by row {#example-advanced}

A 28×28 picture of a digit is read as 28 steps of 28 numbers: the connection from the Input is set to [Read the image as a sequence](edge/image_to_sequence) by rows (`rows`). Two RNNs are stacked, each with a memory of 128 numbers. "Return sequence" is on, so the output is (28, 128). The connection into the head is set to [Sequence → one vector](edge/seq_pool) with "Keep" = `mean`: the Linear gets the state averaged over all rows, not just the last one.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "rnn", "type": "RNN", "params": {"hidden_size": 128, "num_layers": 2, "return_sequence": true}},
    {"id": "head", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["image", "rnn"], ["rnn", "head"], ["head", "out"]],
  "edge_settings": [
    {"source": "image", "target": "rnn", "transform": "image_to_sequence", "params": {"mode": "rows"}},
    {"source": "rnn", "target": "head", "transform": "seq_pool", "params": {"mode": "mean"}}
  ],
  "train": {"dataset": "mnist"},
  "expect": {"params": 54538, "out": [10], "shapes": {"rnn": [28, 128], "head": [10]}}
}
```

It has 54,538 parameters: the first RNN layer 20,224, the second 33,024, the head 1,290. The mean over the steps gives the head the states after every row, not only after the last: the digit's top rows reach the answer directly, not only through the memory. Change "Keep" to `last` and compare the accuracy.
