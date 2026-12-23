---
id: layer/PositionEmbedding
title: PositionEmbedding — position numbers for tokens
summary: Adds to every token the vector of its position from a table — learned or made of sinusoids — so that attention knows the order of the tokens.
group: layer/sequence
order: 20
keywords: position embedding, positions, token order, sinusoids, sinusoidal, learned, CLIP, Whisper, transformer
---

## What it is

Attention compares every token with every other one, but by itself it does not know in what order they stand. A token is one element of a sequence — a character, a word, a frame of sound — written as a vector of numbers. Shuffle the tokens, and ordinary, non-causal attention gives every token the same result as before, only in its new place: the sequences "1 2 3" and "3 2 1" are the same set to it.

PositionEmbedding fixes this. The layer has a table in which every position — 0, 1, 2… — has a vector of its own, as long as a token. The layer adds the vector of position 0 to the first token, the vector of position 1 to the second, and so on. Now equal tokens in different places have different vectors.

The input is a sequence (L, D): L tokens of D numbers each. The output has the same shape. The table is either learned — the network picks the position vectors itself — or sinusoidal: fixed sines and cosines of different frequencies, as in Whisper's audio encoder.

## Why you need it

- **Transformers.** Positions almost always follow an [Embedding](layer/Embedding) for text or the convolutions for sound. In the library the text part of CLIP has a learned table, and Whisper has sinusoids for the sound and a learned table for the text.
- **Tasks where order matters.** Predicting the next token, continuing a text, making sense of a signal over time.

When you do not need it:

- [RNN](layer/RNN), [LSTM](layer/LSTM) and [GRU](layer/GRU) read a sequence step by step and know the order by themselves;
- [PatchEmbed](layer/PatchEmbed) already has a position table of its own (its "Position table" setting), so a second one is not needed;
- a similar layer with fixed sinusoids and a built-in Dropout is [PositionalEncoding](layer/PositionalEncoding).

## How to use it

1. Find **Position embedding** in the palette on the left, in the "Sequence" family, or type its name into the search box. A click puts the layer on the canvas.
2. Put it after a layer that gives out a sequence (L, D): an Embedding, a [Linear](layer/Linear#per_token) with "Every position", or a [Transpose](layer/Transpose) after Conv1d convolutions.
3. Pick the kind of table. The length can usually stay at 0.
4. Press **Build**. The node shows the input's shape and the number of parameters: table length × D.

### Table length (length) {#length}

How many positions the table holds. 0 by default — as many as the sequence has tokens; at least 0.

- **Longer than L.** Allowed: the layer takes the first L rows. This is handy when you change the Input's length: a table of 77 positions also serves a sequence of 16 tokens. All of the table counts as parameters.
- **Shorter than L.** Not allowed: the build stops with the error "the table has 8 positions, but the sequence is 16 long" and the hint "Make the table at least as long as the sequence (0 = the same length)". One-click fixes: "Set the table length to 0 (the sequence's length)" or "Set the table length to 16".

### Kind (kind) {#kind}

Which table. `learned` by default.

- **`learned`** — learned. At first it holds small random numbers, and then the network picks the position vectors along with everything else. This is how CLIP and Whisper's text part do it.
- **`sinusoidal`** — sinusoids. The table is computed by a formula (given below) and does not learn. This is how Whisper's audio encoder does it.

A learned table is more flexible and adapts to the task. A sinusoidal one learns nothing, so it works at once, from the first training step.

## Limits

- **The input is a sequence (L, D).** If something else arrives, an "[auto](edge/auto)" connection picks a transform. A vector (F) becomes a sequence of one step (1, F) — with a single position the layer achieves almost nothing. A picture (C, H, W) is read [by rows](edge/image_to_sequence), giving (H, C · W). Check the shape on the node.
- **The table is at least as long as the sequence.** If it is shorter, "auto" does not help: the build stops with the error from "Table length".
- **Sinusoids count too.** A sinusoidal table does not learn, but its numbers count as parameters — length × D — and towards the limit: a network of more than 25 million parameters does not train on this server.

## How it works

Say the table P has n rows of D numbers; n is the table length, or L itself when the length is 0. For a sequence x of L tokens:

> y[k] = x[k] + P[k],   k = 0, 1, …, L − 1

The layer multiplies nothing: it adds to token number k its position vector.

**A learned table.** It starts as random numbers from a normal distribution with mean 0 and spread 0.02. The gradient — the correction training sends backwards — reaches all L rows at every step, and the optimizer changes them like any other weights.

**A sinusoidal table**, as in Whisper. The first half of every row is sines, the second half cosines. For position p and index i from 0 to D/2 − 1 (the formula is for D of at least 4):

> f_i = 10000^(−i / (D/2 − 1))

> P[p, i] = sin(p · f_i),   P[p, D/2 + i] = cos(p · f_i)

The first numbers of a row change quickly from position to position, the last ones slowly, like the hands of a clock. All values lie between −1 and 1. With an odd D the last column is zeros.

**Parameters.** n · D for both kinds. In a sinusoidal table they are frozen: the optimizer does not touch them, but they count towards the total.

**What the editor does.**

- When building, it checks that a sequence (L, D) arrives and that the table is not shorter than L.
- The output's shape is the input's shape.
- When exporting to PyTorch, the layer becomes the line `PositionEmbedding(length=16, dim=32, kind='learned')`. The export copies this class's code into the file from the editor's sources.

```python
import math, torch

def sinusoids(length, dim):                    # the table, as in Whisper and in the editor
    inc = math.log(10000) / max(dim // 2 - 1, 1)
    inv = torch.exp(-inc * torch.arange(dim // 2))
    scaled = torch.arange(length)[:, None] * inv[None, :]
    return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=1)

table = sinusoids(50, 64)                      # 50 positions of 64 numbers
x = torch.randn(2, 50, 64)                     # a batch of 2 sequences
y = x + table[:50]                             # what the layer does
print(table[0, :3], table[0, 32:35])           # position 0: sines are zeros, cosines ones
```

## Examples

### Simple example: attention learns the order {#example-simple}

The [Next token](data/tokens) dataset gives 16 numbers with a repeating pattern, and the answer is the number that comes next. Embedding turns the numbers into vectors of 32 numbers, PositionEmbedding adds the positions, and an [attention block](layer/AttentionBlock) compares the tokens with each other. The connection into the head is set to [Sequence → one vector](edge/seq_pool) with "Keep" = `last`: the Linear gets the last position's vector and picks one of the 16 tokens.

```mlc-graph
{
  "nodes": [
    {"id": "tokens", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 16, "embedding_dim": 32}},
    {"id": "pos", "type": "PositionEmbedding", "params": {}},
    {"id": "attn", "type": "AttentionBlock", "params": {"heads": 4}},
    {"id": "head", "type": "Linear", "params": {"out_features": 16}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["tokens", "emb"], ["emb", "pos"], ["pos", "attn"], ["attn", "head"], ["head", "out"]],
  "edge_settings": [
    {"source": "attn", "target": "head", "transform": "seq_pool", "params": {"mode": "last"}}
  ],
  "train": {"dataset": "tokens"},
  "expect": {"params": 5840, "out": [16], "shapes": {"pos": [16, 32], "attn": [16, 32], "head": [16]}}
}
```

It has 5,840 parameters, 16 · 32 = 512 of them in the position table. To continue the pattern, the network has to know which token stood where. Without positions, the last position would see all the tokens but not their order. Delete the `pos` node, connect the Embedding straight to the attention block, train again and compare the accuracy.

### Advanced example: an audio encoder as in Whisper {#example-advanced}

A spectrogram of a sound comes in: 16 frequency bands of 100 frames, shape (16, 100). As in Whisper, two [Conv1d](layer/Conv1d) convolutions with [GELU](layer/GELU) read it over time, and the second, with stride 2, shortens 100 frames to 50. [Transpose](layer/Transpose) swaps the axes: (64, 50) → (50, 64), that is 50 tokens of 64 numbers. PositionEmbedding with sinusoids adds every frame's time, followed by an [attention block](layer/AttentionBlock), an [MLP block](layer/MLPBlock) and [LayerNorm](layer/LayerNorm). So that this part can be trained on its own, the connection into the head averages the 50 tokens into one vector, and a Linear picks one of 4 sound classes. The [Gaussian blobs](data/blobs) dataset stands in for real recordings here: every class has a random "spectrogram" pattern of its own, with noise added.

```mlc-graph
{
  "nodes": [
    {"id": "mel", "type": "Input", "params": {"shape": [16, 100]}},
    {"id": "conv1", "type": "Conv1d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "act1", "type": "GELU", "params": {}},
    {"id": "conv2", "type": "Conv1d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 2, "padding": 1}},
    {"id": "act2", "type": "GELU", "params": {}},
    {"id": "frames", "type": "Transpose", "params": {}},
    {"id": "pos", "type": "PositionEmbedding", "params": {"kind": "sinusoidal"}},
    {"id": "attn", "type": "AttentionBlock", "params": {"heads": 4}},
    {"id": "mlp", "type": "MLPBlock", "params": {"hidden": 256}},
    {"id": "norm", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "head", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["mel", "conv1"], ["conv1", "act1"], ["act1", "conv2"], ["conv2", "act2"], ["act2", "frames"], ["frames", "pos"], ["pos", "attn"], ["attn", "mlp"], ["mlp", "norm"], ["norm", "head"], ["head", "out"]],
  "edge_settings": [
    {"source": "norm", "target": "head", "transform": "seq_pool", "params": {"mode": "mean"}}
  ],
  "train": {"dataset": "blobs"},
  "expect": {"params": 69060, "out": [4], "shapes": {"conv2": [64, 50], "frames": [50, 64], "pos": [50, 64]}}
}
```

It has 69,060 parameters, and 3,200 of them (50 · 64) are the sinusoidal table: it counts towards the total but does not learn. A table length of 0 means "as long as the sequence" — 50, the number of frames after the second convolution. The library's Whisper is built the same way: in its audio part the table length is half the number of input frames.
