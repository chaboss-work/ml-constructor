---
id: edge/reshape
title: Reshape (same values)
summary: A connection transform that rearranges the same numbers into another shape of one, two or three axes holding the same count of numbers.
group: edge
order: 100
keywords: reshape, shape, view, unflatten, rearrange, connection, transform, изменить форму, форма
---

## What it is

"Reshape (same values)" is the most general connection transform that only rearranges numbers. You give a new shape — one, two or three numbers — and the numbers arriving are laid out into it in order. The new shape must hold exactly as many numbers as arrive: 64 numbers, for example, can be rearranged into 8×8, 4×16 or 1×8×8.

No number is changed, lost or shuffled. Picture the numbers laid out in one row: that row stays the same, and only where one line ends and the next begins changes. The transform has no weights.

On the wire it shows as an arrow and the new shape, for example `→ 3×32`.

## Why you need it

The other rearranging transforms — ["Flatten to a vector"](edge/flatten), ["Fold into an image"](edge/to_image), ["Vector → sequence"](edge/to_sequence) — are special cases of this one. Reshape is for when none of them fits:

- **A sequence into another sequence.** Glue neighbouring steps in pairs, for instance: 16 steps of 4 numbers become 8 steps of 8 numbers. The sequence is half as long, and each step sees more.
- **Data written "by feature".** If a vector holds all the readings of the first sensor, then all of the second, you can rearrange it into "sensors × time" and then turn it around with a [Transpose](layer/Transpose) layer.
- **Branches of a merge.** [Add](layer/Add) only adds data of the same shape. If the branches hold the same count of numbers in different shapes, Auto puts a reshape on the connection by itself.

When it does not fit:

- **The counts differ.** Rearranging cannot change how many numbers there are. To get a different count, take the ["Learnable projection"](edge/project) or a [Linear](layer/Linear) layer.
- **You need to swap axes.** Reshape does not swap axes: it can make B×A out of A×B only as a new cut of the same row, not as a turned table. Turning takes a [Transpose](layer/Transpose) layer. More under "Limits".

## How to use it

1. Click a wire. The Connection panel opens on the right.
2. In the Transform field, choose "Reshape (same values)". The entry is there for data of any shape.
3. A ready shape is set at once: the one Auto would bring this connection to, or, for an input of a merge, the other branch's shape. If Auto found nothing but the numbers arriving exactly fill a shape the layer takes, that one is set: 64 numbers in front of [Unpatchify](layer/Unpatchify) are `4×16`, 4 tokens of 16 numbers. If there is more than one option, buttons such as `64` or `8×8` appear.
4. Type the shape you want into the Shape field.
5. The top of the panel shows what came in and what goes out, for example `96` and `3×32`; the wire shows `→ 3×32`.

### Shape (shape) {#shape}

The new shape of one example: one to three positive whole numbers separated by commas, for example `64`, `8, 8` or `1, 8, 8`. Their product must equal the number of values arriving. An empty field means a vector — one long row.

Leave out the batch axis — the pack of examples the network processes in one training step: every shape in the editor is written without it.

## Limits

- **The count must match.** If the product is not the number of values arriving, the build stops: Problems shows "The connection's transform does not fit" with the reason, for example "the new shape must hold the same 96 values; 4×32 holds 128", and offers to set the connection back to Auto or to pick a transform that fits. The same happens if you later change the layers before the connection.
- **One to three axes.** A shape of four or more numbers, a zero or a negative number will not do.
- **Reshape is not turning.** The numbers are always read and laid out row by row. A 2×3 table with rows (1, 2, 3) and (4, 5, 6), reshaped to 3×2, becomes (1, 2), (3, 4), (5, 6) — not (1, 4), (2, 5), (3, 6) as a turn would give. To turn a table, put a [Transpose](layer/Transpose) layer after the connection.
- **The same shape does nothing.** If the new shape equals the one arriving, no module is put on the connection at all.

## How it works

Picture the numbers arriving laid out in one row — row after row, as in [flattening](edge/flatten). The new shape cuts that row afresh: for an A×B shape the first B numbers make row one, the next B row two, and so on. For an A×B×C shape, first come the B rows of C numbers of the first "layer", then those of the second.

**What goes to the server.** The connection is written into the `edge_settings` list:

```json
{"source": "in", "target": "norm", "transform": "reshape", "params": {"shape": [3, 32]}}
```

**Building and export.** What goes on the connection depends on the shape:

- the same shape as arrives — nothing;
- one axis — `nn.Flatten()`;
- two or three axes — `nn.Sequential(nn.Flatten(), nn.Unflatten(1, shape))`: first laid out in a row, then cut afresh.

In the exported file, for example:

```python
self.e0_in__norm = nn.Sequential(nn.Flatten(), nn.Unflatten(1, (3, 32)))
```

**Training.** The gradient — how the loss depends on each number — goes back through the connection unchanged, to the same places.

## Examples

### Simple example: glue neighbouring steps in pairs {#example-simple}

Each example is a sequence of 16 steps of 4 numbers. The connection `in → norm` rearranges it into 8 steps of 8 numbers: a new step is two neighbouring old steps in a row. The [LSTM](layer/LSTM) reads a sequence half as long. [LayerNorm](layer/LayerNorm) with ["Each position"](layer/LayerNorm#last_axis) on evens out the numbers of each step and keeps the shape.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [16, 4]}},
    {"id": "norm", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "lstm", "type": "LSTM", "params": {"hidden_size": 16}},
    {"id": "head", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "norm"], ["norm", "lstm"], ["lstm", "head"], ["head", "out"]],
  "edge_settings": [{"source": "in", "target": "norm", "transform": "reshape", "params": {"shape": [8, 8]}}],
  "train": {"dataset": "blobs"},
  "expect": {"params": 1731, "out": [3], "shapes": {"in": [16, 4], "norm": [8, 8], "lstm": [16]}}
}
```

16×4 arrives along the connection and 8×8 leaves it. LayerNorm has 16 parameters (two for each of a step's 8 numbers), the LSTM 1,664 (4 · 16 · (8 + 16 + 2)) and Linear 51 (16 · 3 + 3): 1,731 in all. The network trains on [Gaussian blobs](data/blobs), which fit any Input shape.

Here you must set the shape yourself: on Auto the connection would change nothing, because LayerNorm and the LSTM take the 16×4 sequence as it is. The gluing works because the numbers run row by row: the first 8 numbers are steps 1 and 2, the next 8 steps 3 and 4.

### Advanced example: sensors written one after another {#example-advanced}

Each example is 96 numbers from three sensors, but they are written by sensor, not by moment: all 32 readings of the first sensor, then 32 of the second, then 32 of the third. An LSTM, though, needs steps that are moments, with three readings each.

The connection `in → norm` rearranges the vector into 3×32: a row is one sensor. [LayerNorm](layer/LayerNorm) with ["Each position"](layer/LayerNorm#last_axis) evens out each sensor's series on its own — handy, since sensors may measure different things in different units. The [Transpose](layer/Transpose) layer turns the table into 32×3: now a row is one moment. The [LSTM](layer/LSTM) reads the 32 moments in order.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [96]}},
    {"id": "norm", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "tr", "type": "Transpose", "params": {}},
    {"id": "lstm", "type": "LSTM", "params": {"hidden_size": 32}},
    {"id": "head", "type": "Linear", "params": {"out_features": 2}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "norm"], ["norm", "tr"], ["tr", "lstm"], ["lstm", "head"], ["head", "out"]],
  "edge_settings": [{"source": "in", "target": "norm", "transform": "reshape", "params": {"shape": [3, 32]}}],
  "train": {"dataset": "blobs"},
  "expect": {"params": 4866, "out": [2], "shapes": {"in": [96], "norm": [3, 32], "tr": [32, 3], "lstm": [32]}}
}
```

96 numbers arrive along the connection and 3×32 leaves it; Transpose makes 32×3 out of that. LayerNorm has 64 parameters (two for each of the series' 32 readings), the LSTM 4,736 (4 · 32 · (3 + 32 + 2)) and Linear 66 (32 · 2 + 2): 4,866 in all.

The key here is the order "reshape, then Transpose". Try doing without the turn: delete Transpose and type `32, 3` into the connection's Shape field. The network still builds, but each "moment" is then made of three neighbouring readings of the same sensor, not of three sensors at one moment. Only the turn puts the readings of different sensors side by side. If the data is written by moment instead, as in the advanced example of ["Vector → sequence"](edge/to_sequence#example-advanced), no turn is needed — cutting into steps is enough.
