---
id: edge/to_sequence
title: Vector → sequence
summary: A connection transform that cuts a vector into L equal steps, making an L×F sequence for LSTM, GRU, RNN and transformers.
group: edge
order: 80
keywords: sequence, steps, vector, time series, unflatten, LSTM, GRU, connection, transform, последовательность, шаги
---

## What it is

"Vector → sequence" is a connection transform that cuts a vector into L equal pieces. Each piece becomes a step of a sequence. A vector of length n becomes an L×F sequence, where F = n / L is how many numbers each step holds.

The numbers are neither changed nor shuffled: the vector's first F numbers become step one, the next F step two, and so on. For example, a vector of 24 numbers can be cut into 24 steps of one number, into 8 steps of 3 numbers, or left as one step of 24 numbers. The transform has no weights.

On the wire it shows as an arrow and the new shape, for example `→ 24×1`.

## Why you need it

Sequence layers — [LSTM](layer/LSTM), [GRU](layer/GRU), [RNN](layer/RNN), [TransformerEncoderLayer](layer/TransformerEncoderLayer) — read data step by step and do not take a plain vector. The connection makes steps out of a vector.

- **A time series written in a row.** A day's hourly temperatures are 24 numbers. For a recurrent layer to read them in order, an hour per step, you need 24 steps of one number.
- **Several sensors.** If each moment records the readings of several sensors in a row, cut the vector so that a step holds all the readings of one moment.
- **A short sequence of features.** A feature vector can be cut into a few "tokens", and a transformer can look at how they relate.

[Auto](edge/auto) also turns a vector into a sequence when the next layer expects one, but it takes the simplest option — **one** step holding every number. A recurrent layer then makes exactly one step, and attention looks at a single step: there is no order left for the layer to read. So for real series, set the number of steps yourself.

When something else fits better:

- **The data lies by feature, not by step** (all the values of the first sensor, then of the second). Plain cutting would mix them up. Fold the vector into a "features × steps" shape with ["Reshape (same values)"](edge/reshape) and turn it around with a [Transpose](layer/Transpose) layer.
- **There is a sequence already.** If two axes arrive along the connection, the entry is not in the list.

## How to use it

1. Click a wire that carries a vector. The Connection panel opens on the right.
2. In the Transform field, choose "Vector → sequence". The entry is there only when a vector arrives along the connection.
3. Two buttons appear — `1 step` and, for example, `24 steps` (one number per step) — and the Steps (L) field. Type any other number of steps into the field.
4. The top of the panel shows what came in and what goes out, for example `24` and `24×1`; the wire shows `→ 24×1`.

### Steps (L) (length) {#length}

How many steps to cut the vector into. A whole number from 1, 1 by default. The vector's length must divide by it with no remainder: each step gets n / L numbers.

- **1** — one step holding every number. This is what Auto does. The sequence layer makes exactly one step and sees no order inside the vector.
- **n** (the vector's length) — one number per step. The usual choice for a single series of values: a temperature, a price, a signal.
- **In between** — several numbers per step. Set as many steps as the data has moments in time: each step then holds all the readings of one moment.

## Limits

- **Vectors only.** The data must have exactly one axis. A picture is read as a sequence with ["Read the image as a sequence"](edge/image_to_sequence), and a sequence needs nothing.
- **The number of steps must divide the length.** Otherwise the build stops: Problems shows "The connection's transform does not fit" with the reason, for example "the number of steps must divide 24; 5 does not", and offers to set the connection back to Auto or to pick a transform that fits.
- **The numbers are only rearranged.** Steps follow one another: the first F numbers are step one. If the data lies otherwise, cutting does not reorder it.
- **Only two buttons.** The ready-made options are one step and one number per step; anything else goes into the field.
- **A sequence is not an answer.** LSTM, GRU and RNN with "Return sequence" off give a vector again. If a layer gives out every step and you need one answer, pool the steps on the next connection: ["Sequence → one vector"](edge/seq_pool).

## How it works

Say a vector of n numbers arrives, the field holds L, and n divides by L. Then F = n / L, and the number at place k (counting from zero) lands at step t and feature f:

> t = k div F (how many whole times F fits into k), f = k mod F (the remainder).

For example, with n = 24 and L = 8 you get F = 3, and the number at place 10 lands at step 3, feature 1: 10 = 3 · 3 + 1.

**What goes to the server.** The connection is written into the `edge_settings` list:

```json
{"source": "in", "target": "norm", "transform": "to_sequence", "params": {"length": 24}}
```

**Building and export.** `nn.Unflatten(1, (L, F))` is put on the connection: it splits axis 1 into two axes. Axis 0 is the batch — the pack of examples the network processes in one training step — and the module leaves it alone. In the exported file:

```python
self.e0_in__norm = nn.Unflatten(1, (24, 1))
```

**Training.** The gradient — how the loss depends on each number — goes back through the connection unchanged, to the same places in the vector.

## Examples

### Simple example: a series of 24 values, one per step {#example-simple}

Each example is 24 numbers in a row, like the temperature every hour for a day. The connection `in → norm` cuts the vector into 24 steps of one number. [LayerNorm](layer/LayerNorm) evens out the scale of the numbers and keeps the shape, and [GRU](layer/GRU) reads the steps in order and gives out a vector of 16 numbers — its final hidden state.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [24]}},
    {"id": "norm", "type": "LayerNorm", "params": {}},
    {"id": "gru", "type": "GRU", "params": {"hidden_size": 16}},
    {"id": "head", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "norm"], ["norm", "gru"], ["gru", "head"], ["head", "out"]],
  "edge_settings": [{"source": "in", "target": "norm", "transform": "to_sequence", "params": {"length": 24}}],
  "train": {"dataset": "blobs"},
  "expect": {"params": 1011, "out": [3], "shapes": {"in": [24], "norm": [24, 1], "gru": [16]}}
}
```

A vector of 24 numbers arrives along the connection and a 24×1 sequence leaves it. LayerNorm has 48 parameters (two for each of the 24 numbers), GRU 912 (3 · 16 · (1 + 16 + 2)) and Linear 51 (16 · 3 + 3): 1,011 in all. The network trains on [Gaussian blobs](data/blobs), which fit any Input shape.

Set the connection back to Auto and LayerNorm gets the vector as it is, while in front of GRU Auto makes one step of all 24 numbers. The network still builds, but GRU makes a single step and cannot read the order of the hours.

### Advanced example: three sensors, 32 moments {#example-advanced}

Each example is 96 numbers: 32 moments in time, each recording the readings of three sensors in a row. The connection `in → drop` cuts the vector into 32 steps of 3 numbers: each step holds all the readings of one moment. During training [Dropout](layer/Dropout) switches off random single readings, so the network does not lean on any one of them, and keeps the shape. [LSTM](layer/LSTM) reads the moments in order.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [96]}},
    {"id": "drop", "type": "Dropout", "params": {"p": 0.1}},
    {"id": "lstm", "type": "LSTM", "params": {"hidden_size": 32}},
    {"id": "head", "type": "Linear", "params": {"out_features": 2}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "drop"], ["drop", "lstm"], ["lstm", "head"], ["head", "out"]],
  "edge_settings": [{"source": "in", "target": "drop", "transform": "to_sequence", "params": {"length": 32}}],
  "train": {"dataset": "blobs"},
  "expect": {"params": 4802, "out": [2], "shapes": {"in": [96], "drop": [32, 3], "lstm": [32]}}
}
```

A vector of 96 numbers arrives along the connection and a 32×3 sequence leaves it. LSTM has 4,736 parameters (4 · 32 · (3 + 32 + 2)) and Linear 66 (32 · 2 + 2): 4,802 in all.

Here the number of steps decides everything, and there is no button for it: only one step, or one number per step. Type 32 into the Steps (L) field. With one step, LSTM would see no time at all. With a step per number, the three sensors' readings would stand in one queue, and the network would have to guess which sensor is which. With three steps, each "step" would be a third of the record rather than a moment in time.

If instead the data is written by sensor — all 32 readings of the first sensor, then the second, then the third — cutting into 32 steps would mix sensors and moments up. That case is worked through in ["Reshape (same values)"](edge/reshape#example-advanced).
