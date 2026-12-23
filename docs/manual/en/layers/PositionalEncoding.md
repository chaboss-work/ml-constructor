---
id: layer/PositionalEncoding
title: PositionalEncoding — sinusoidal positions
summary: Adds a mark of its place, made of sinusoids of different frequencies, to every token of a sequence; the (L, E) shape stays, no learnable parameters.
group: layer/attention
order: 20
keywords: positional encoding, positions, sinusoids, sin, cos, token order, transformer, max_len, позиции, позиционное кодирование
---

## What it is

PositionalEncoding adds a mark of its place to every token of a sequence. A sequence is L vectors of E numbers, shape (L, E), and each vector is called a token. The mark is E numbers too. It depends only on the position's number: the first token gets one mark, the second another, and so on. The layer adds the mark to the token's numbers, so the shape stays the same.

The marks are made of sines and cosines of different frequencies. They need no training: the layer works out the table of marks from a formula once and then only adds. It has no learnable parameters.

## Why you need it

- **Attention does not see order.** [MultiheadAttention](layer/MultiheadAttention), [TransformerEncoderLayer](layer/TransformerEncoderLayer) and the [Attention block](layer/AttentionBlock) mix tokens by what they hold. Swap the tokens around and the result swaps the same way, unchanged otherwise. To them "the cat ate the mouse" and "the mouse ate the cat" are the same thing. After PositionalEncoding the same token looks different in different places, and the order becomes visible.
- **Texts, series, rows of a picture.** Anywhere it matters what comes earlier and what later, with attention further down the network.
- **Any length with no training.** The formula gives a mark for any position, and there is nothing to learn.

When not to use it:

- In front of recurrent layers and convolutions. They read the data in order and see it themselves.
- If the positions should be learned for your data, take [Position embedding](layer/PositionEmbedding) with the "learned" kind: its table of marks trains.
- For the patches of a picture, [Patch embedding](layer/PatchEmbed) has a position table of its own.
- [Attention (GQA + RoPE)](layer/GQAttention) takes the positions into account inside, by rotating the queries and keys, and needs no separate marks.

## How to use it

1. Find **PositionalEncoding** in the palette, in the "Attention" family.
2. Put it right after the layer that makes the tokens: after an [Embedding](layer/Embedding) for word numbers, or after a [Linear](layer/Linear#per_token) with "Every position" for plain numbers. Put attention next.
3. Usually there is nothing to change in the settings.
4. Press **Build**. The output has the same shape as the input, with 0 parameters.

### Max length (max_len) {#max_len}

How many positions the layer prepares its table of marks for. 512 by default, at least 1.

The layer works out a table of max_len rows in advance and takes the first L of them. If the sequence is longer than max_len, the table grows to L by itself when building, with no error. So inside the editor this setting changes nothing.

It matters for export. The PyTorch file gets a table of "the larger of max_len and L" rows. If the finished model is later given a longer sequence, the shapes will not match when adding, and PyTorch stops with an error. If you mean to feed long sequences later, give max_len some room. The table takes max_len × E numbers, 512 × 64 = 32,768 for example. Those are not parameters: the table is stored with the weights but does not train.

### Dropout (dropout) {#dropout}

The share of numbers replaced by zero at random during training, after the token and its mark are added. 0 by default, anything from 0 to 1. The right panel shows it as a slider.

The remaining numbers are divided by 1 − p so that the average stays the same. Dropout keeps the network from leaning on single numbers and so reduces overfitting: remembering the training examples instead of the general rules. During validation and in the finished model it is off.

## Limits

- **The input is a sequence (L, E).** It needs two axes. An "auto" connection turns a vector (F) into a sequence of one position, (1, F) ([vector → sequence](edge/to_sequence)). It reads a picture (C, H, W) by rows: (H, C·W) ([image as a sequence](edge/image_to_sequence)).
- **The marks do not train.** The table is always the same. A trainable table is in [Position embedding](layer/PositionEmbedding).
- **E had better be even.** The marks come in "sine and cosine" pairs. With an odd E the last number of every token gets no pair and no mark.
- **Only the number in the sequence.** The layer does not know that the tokens were rows or cells of a grid: to it they are just positions 0, 1, 2…
- **The marks are added, not attached.** The token does not grow longer. The marks' numbers lie between −1 and 1 and are added to the token's numbers.
- **The length is fixed in export.** Inside the editor the table grows by itself, while in the exported model its size is fixed (see [max_len](layer/PositionalEncoding#max_len)).
- **Size.** 0 parameters: the layer does not count toward the 25-million-parameter limit past which a network does not train on this server.

## How it works

Positions are numbered from zero: pos = 0, 1, …, L − 1. The token's numbers are split into pairs: columns 0 and 1, 2 and 3, and so on. Pair number i gets the sine and the cosine of the same angle.

> PE(pos, 2i) = sin(pos / 10000^(2i/E)), PE(pos, 2i + 1) = cos(pos / 10000^(2i/E)), i = 0, 1, …, E/2 − 1. The output: y = Dropout(x + PE[0 : L]).

Think of each pair as a clock hand that turns by its own angle at every position. The first pair (i = 0) turns by 1 radian per position and goes full circle in about 6.3 positions. Every next pair turns more slowly. The last one goes full circle in almost 2π · 10,000 ≈ 62,832 positions. From the angles of all the hands together the position can be read, the way the time is read from the hour, minute and second hands.

An example for E = 4. The second pair turns by 1 / 10000^(2/4) = 0.01 radian per position:

| pos | column 0: sin(pos) | column 1: cos(pos) | column 2: sin(0.01·pos) | column 3: cos(0.01·pos) |
|---|---|---|---|---|
| 0 | 0 | 1 | 0 | 1 |
| 1 | 0.841 | 0.540 | 0.010 | 1.000 |
| 2 | 0.909 | −0.416 | 0.020 | 1.000 |

Why a sine and a cosine in a pair. A shift by k positions turns every pair by the same angle, wherever it stands. So "the token 3 places to the left" looks the same at the start and at the end of the sequence, and the linear layers inside attention learn such a link easily.

**Shapes.** The input is (L, E), the rows (L, E) are taken from the table, the output is (L, E). During training the data comes in a batch, a pack of B examples: (B, L, E) + (1, L, E). One table is added to every example.

**Parameters.** 0. The table of max_len × E numbers is kept as a buffer: it is saved with the weights, but the optimizer does not change it.

**Starting values.** The table is worked out from the formula once, when building, and never changes.

**Training.** Adding passes the gradient to the layer before unchanged. The gradient tells how the error changes if each number moves a little. So an [Embedding](layer/Embedding) in front of this layer learns just as it would without it, and attention after it learns with the places in view.

**What the editor does.**

- It checks that the input has two axes and gives the same shape at the output.
- When building, it makes the table from the larger of two numbers: max_len or L.
- With an "auto" connection it turns a vector into a sequence (1, F) and reads a picture by rows ([how "auto" works](edge/auto)).
- When exporting, it adds a short `PositionalEncoding` class to the file and writes the line `PositionalEncoding(E, table_size, dropout)` ([export](train/export)).

```python
import math, torch

E, max_len = 64, 512
pe = torch.zeros(max_len, E)
pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
div = torch.exp(torch.arange(0, E, 2, dtype=torch.float) * (-math.log(10000.0) / E))
pe[:, 0::2] = torch.sin(pos * div)
pe[:, 1::2] = torch.cos(pos * div)
# x: (B, L, E)  ->  y = x + pe[:L]   (the same shape)
```

## Examples

### Simple example: the next token, with places in view {#example-simple}

The task is the [next token](data/tokens): a row of 16 numbers repeats a short pattern, and the network has to guess the next number. An [Embedding](layer/Embedding) turns the numbers into vectors of 32, PositionalEncoding adds the place marks to them, and attention with 4 heads mixes the tokens. The connection into the Linear takes the last token ([sequence → vector](edge/seq_pool), "last"), and the Linear gives 16 scores, one for every possible number.

```mlc-graph
{
  "nodes": [
    {"id": "tokens", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 16, "embedding_dim": 32}},
    {"id": "pos", "type": "PositionalEncoding", "params": {}},
    {"id": "attn", "type": "MultiheadAttention", "params": {"num_heads": 4}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 16}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["tokens", "emb"], ["emb", "pos"], ["pos", "attn"], ["attn", "fc"], ["fc", "out"]],
  "edge_settings": [{"source": "attn", "target": "fc", "transform": "seq_pool", "params": {"mode": "last"}}],
  "train": {"dataset": "tokens"},
  "expect": {"params": 5264, "out": [16], "shapes": {"emb": [16, 32], "pos": [16, 32], "attn": [16, 32]}}
}
```

The parameters: the Embedding 16 · 32 = 512, attention 4 · 32² + 4 · 32 = 4,224, the Linear 32 · 16 + 16 = 528: 5,264 in all. PositionalEncoding has 0. To see what it does, delete it and wire the Embedding straight into attention. Without the marks the last token sees which numbers the row holds, but not where each one stands, and the pattern is all about order.

### Advanced example: a transformer reads a digit row by row {#example-advanced}

An MNIST picture of 28×28 is read as 28 tokens, one row of pixels each: the connection from Input is pinned to reading by rows ([image as a sequence](edge/image_to_sequence)). A [Linear](layer/Linear#per_token) with "Every position" turns each row of 28 numbers into a token of 64. PositionalEncoding marks the row's number. Then a [Repeat block](layer/Repeat) runs two [TransformerEncoderLayer](layer/TransformerEncoderLayer)s in a row, each with weights of its own. The connection into the last Linear averages all 28 tokens ([sequence → vector](edge/seq_pool), "mean"), and the Linear gives 10 scores.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "rows", "type": "Linear", "params": {"out_features": 64, "per_token": true}},
    {"id": "pos", "type": "PositionalEncoding", "params": {"max_len": 28}},
    {"id": "enc", "type": "Repeat", "params": {"repeat": 2, "layers": [
      {"type": "TransformerEncoderLayer", "params": {"nhead": 4, "dim_feedforward": 128, "dropout": 0.1, "activation": "gelu"}}
    ]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "rows"], ["rows", "pos"], ["pos", "enc"], ["enc", "fc"], ["fc", "out"]],
  "edge_settings": [
    {"source": "in", "target": "rows", "transform": "image_to_sequence", "params": {"mode": "rows"}},
    {"source": "enc", "target": "fc", "transform": "seq_pool", "params": {"mode": "mean"}}
  ],
  "train": {"dataset": "mnist"},
  "expect": {"params": 69450, "out": [10], "shapes": {"rows": [28, 64], "pos": [28, 64], "enc": [28, 64], "fc": [10]}}
}
```

The parameters: the row Linear 28 · 64 + 64 = 1,856, two encoder layers of 33,472 each, the final Linear 64 · 10 + 10 = 650: 69,450 in all. "Max length" is 28 here: a picture always gives 28 rows, and the exported model needs no more.

Without PositionalEncoding this network could not tell a digit from its top-to-bottom mirror image. The Linear handles every row on its own, encoder layers with no marks do not notice the rows being shuffled, and an average does not depend on order. So the flipped picture would give the same 10 scores. With the marks the top row and the bottom row differ.
