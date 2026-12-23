---
id: layer/LSTM
title: LSTM — long short-term memory
summary: A recurrent layer with two memories — a long-term cell and a working state — and three gates that decide what to forget, what to write and what to give out at every step.
group: layer/sequence
order: 60
keywords: LSTM, long short-term memory, recurrent network, gate, cell, cell state, nn.LSTM, language model, sequence
---

## What it is

An LSTM (long short-term memory) reads a sequence one step at a time, like an [RNN](layer/RNN), but it has two memories. The cell c is the long-term memory: it can be carried through many steps almost unchanged. The state h is the working memory: what the layer gives out at every step. Both are vectors of H numbers.

At every step three "gates" — sets of numbers between 0 and 1 that work like taps — settle three questions. The forget gate: what to erase from the cell. The input gate: what new to write into it. The output gate: which part of the cell to show in the state h.

The input is a sequence (L, F): L steps of F numbers each. The output is the last state h (H,) or the states after every step (L, H).

## Why you need it

- **Long dependencies.** The cell can keep what is needed for a long time: an open bracket, the topic of a phrase, the start of a signal.
- **Language models built on recurrent networks.** The classic character-level language model is Embedding → LSTM → a score for the next character at every position. With it you can teach a network to continue [Your text](data/text).
- **Sequences of any kind.** Token numbers after an [Embedding](layer/Embedding), series of numbers, rows of a picture.

When to take something else:

- you need a simpler and smaller model: [GRU](layer/GRU), which with the same sizes has a quarter fewer parameters;
- the simplest teaching version: [RNN](layer/RNN);
- long texts and fast training: attention ([AttentionBlock](layer/AttentionBlock)), which handles all positions at once, while an LSTM goes in turn.

## How to use it

1. Find **LSTM** in the palette on the left, in the "Sequence" family, or type its name into the search box. A click puts the layer on the canvas.
2. Connect it to a source of a sequence (L, F): an [Embedding](layer/Embedding), an Input of shape (L, F), or a picture, which the "auto" connection reads row by row.
3. Set the hidden size, the number of layers and the output's form.
4. Press **Build**. The node shows the output's shape — (H,) or (L, H) — and the number of parameters.

### Hidden size (hidden_size) {#hidden_size}

H, the number of numbers in each of the two memories. It is also the length of the output vector. 64 by default, at least 1.

The parameters grow almost as 4 · H²: each of the four sets of weights has an H × H matrix. With F = 16 and H = 64 there are 20,992 of them, with H = 128 already 74,752.

### Layers (num_layers) {#num_layers}

How many LSTMs are stacked on top of each other. 1 by default, at least 1.

The second layer reads the sequence of the first layer's states h — L steps of H numbers — and so on. Every layer has its own cell, state and weights. The output is the top layer's states. There is no Dropout between the layers.

### Return sequence (return_sequence) {#return_sequence}

What to give out. Off by default.

- **Off**: (H,), the state h after the last step. Suits classification and the task "guess one next token".
- **On**: (L, H), the states after every step. Needed before another recurrent layer, attention, a Linear with ["Every position"](layer/Linear#per_token), or a language model's [LM head](layer/LMHead).

If the "on" output (L, H) goes into an ordinary Linear, the "auto" connection flattens it into a vector of L · H numbers. To take the mean or the last step, set the connection to [Sequence → one vector](edge/seq_pool).

## Limits

- **The input is a sequence (L, F).** An "[auto](edge/auto)" connection turns a vector (F) into a sequence of one step (1, F), and the memory is of no use. To read a vector one number per step, set the connection to [Vector → sequence](edge/to_sequence) with "Steps (L)" = F. "Auto" [reads a picture](edge/image_to_sequence) (C, H, W) by rows, giving (H, C · W); on the connection you can also pick columns or pixels.
- **The cell does not come out.** The layer gives out only the states h. It drops the cell c, as well as the last state for a next call.
- **Left to right only.** There is no bidirectional mode.
- **The memory starts from scratch every time.** The cell and the state start as zeros, anew for every sequence; you cannot set your own.
- **The steps go in turn.** Step t cannot be computed before step t − 1, so long sequences take longer than with attention.
- **The server's limit.** A network of more than 25 million parameters does not train on this server.

## How it works

At step t the layer takes the input x_t (F numbers), the previous state h_{t−1} and the previous cell c_{t−1} (H numbers each); at the start both are zeros. The sigmoid σ turns any number into a number between 0 and 1, and ⊙ is element-wise multiplication.

> input gate:     i_t = σ(W_ii · x_t + b_ii + W_hi · h_{t−1} + b_hi)

> forget gate:    f_t = σ(W_if · x_t + b_if + W_hf · h_{t−1} + b_hf)

> new content:    g_t = tanh(W_ig · x_t + b_ig + W_hg · h_{t−1} + b_hg)

> output gate:    o_t = σ(W_io · x_t + b_io + W_ho · h_{t−1} + b_ho)

> cell:           c_t = f_t ⊙ c_{t−1} + i_t ⊙ g_t

> state:          h_t = o_t ⊙ tanh(c_t)

How to read it:

- **f_t** close to 1 means the cell keeps the past; close to 0, it erases it.
- **i_t** is how much of the new content g_t to write into the cell.
- **o_t** is which part of the cell to show outside. The cell can hold something not needed now and give it out later.

The cell is updated by addition rather than by stirring through a matrix, as in a simple RNN. So with f ≈ 1 and i ≈ 0 a number in the cell passes through a step almost unchanged.

**The output.** With "Return sequence" off: h_L of the top layer, (H,). With it on: h_1, …, h_L, (L, H).

**Parameters.** The first layer: 4 · H · (F + H + 2) — four sets (i, f, g, o), each with W_i (H · F), W_h (H · H) and two biases of H. Every further layer: 4 · H · (H + H + 2). For example, F = 16 and H = 64 give 4 · 64 · 82 = 20,992.

**Starting values.** All weights and biases, the forget gate's biases included, are random numbers, uniform between −1/√H and 1/√H, as in PyTorch.

**Training.** The gradient — the correction training sends backwards — passes through all the steps in reverse order. Through the cell, as long as the forget gate stays open, it can cross many steps barely weakened. This is what gives the LSTM its long memory.

**What the editor does.**

- When building, it checks that a sequence (L, F) arrives and gives out (H,) or (L, H).
- When exporting to PyTorch, the layer becomes the line `Recurrent(nn.LSTM(16, 64, batch_first=True), False)`, and with two layers `Recurrent(nn.LSTM(16, 64, num_layers=2, batch_first=True), False)`. The export file declares the `Recurrent` class itself: it runs the LSTM, drops the last step's h and c, and returns the whole sequence (True) or the last step (False).

```python
import torch, torch.nn as nn

lstm = nn.LSTM(16, 64, batch_first=True)         # F = 16, H = 64
x = torch.randn(2, 32, 16)                       # 2 sequences of 32 steps
out, (h_n, c_n) = lstm(x)                        # out: (2, 32, 64); the layer drops h_n and c_n
print(out[:, -1].shape)                          # torch.Size([2, 64]), the last step
print(sum(p.numel() for p in lstm.parameters())) # 4 · 64 · (16 + 64 + 2) = 20992
```

## Examples

### Simple example: the next token in a long window {#example-simple}

The [Next token](data/tokens) dataset gives 32 numbers with a repeating pattern, and the answer is the number that comes next. The vocabulary equals the output size — 32 tokens — so the Embedding has 32 rows of 16 numbers. The LSTM reads 32 steps and gives out its last state of 64 numbers, and a Linear turns it into 32 scores.

```mlc-graph
{
  "nodes": [
    {"id": "tokens", "type": "Input", "params": {"shape": [32]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 32, "embedding_dim": 16}},
    {"id": "lstm", "type": "LSTM", "params": {"hidden_size": 64}},
    {"id": "head", "type": "Linear", "params": {"out_features": 32}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["tokens", "emb"], ["emb", "lstm"], ["lstm", "head"], ["head", "out"]],
  "train": {"dataset": "tokens"},
  "expect": {"params": 23584, "out": [32], "shapes": {"emb": [32, 16], "lstm": [64]}}
}
```

It has 23,584 parameters: the table 512, the LSTM 4 · 64 · (16 + 64 + 2) = 20,992, the head 2,080. Replace the LSTM with a [GRU](layer/GRU) of the same hidden size: the recurrent layer gets a quarter fewer parameters. Train both versions and compare the curves.

### Advanced example: a character-level language model {#example-advanced}

The network learns to continue [Your text](data/text) character by character. The window is 64 characters, the vocabulary the text's 96 most frequent characters. Embedding makes a vector of 128 numbers out of every number, two stacked LSTMs read the window, and "Return sequence" is on: the output is (64, 128), the state after every character. The [LM head](layer/LMHead) with "Tie to the Embedding" turns every state into 96 scores for the next character. The [Output](layer/Output#per_token) with "Every position" trains the network to guess the next character at all 64 positions at once.

```mlc-graph
{
  "nodes": [
    {"id": "text", "type": "Input", "params": {"shape": [64]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 96, "embedding_dim": 128}},
    {"id": "lstm", "type": "LSTM", "params": {"hidden_size": 128, "num_layers": 2, "return_sequence": true}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 96, "tie_embedding": true}},
    {"id": "out", "type": "Output", "params": {"per_token": true}}
  ],
  "edges": [["text", "emb"], ["emb", "lstm"], ["lstm", "head"], ["head", "out"]],
  "train": {"dataset": "text"},
  "expect": {"params": 276480, "out": [64, 96], "shapes": {"emb": [64, 128], "lstm": [64, 128], "head": [64, 96]}}
}
```

It has 276,480 parameters: the table 96 · 128 = 12,288, each of the two LSTM layers 4 · 128 · (128 + 128 + 2) = 132,096, and the head 0 — it uses the Embedding's table. For tying, the sizes must match: the LSTM gives out vectors of 128 numbers, and the Embedding's table is 96 × 128 too. Set "Hidden size" to 64, and the build stops with an error about the sizes not matching. Paste a text into the Data window, train the network and open "Write with your model": the network continues your phrase.
