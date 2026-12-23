---
id: edge/image_to_sequence
title: Read the image as a sequence
summary: A connection transform that turns a C×H×W picture into a sequence of steps: by rows, by columns, by pixels or by square patches, as in a Vision Transformer.
group: edge
order: 90
keywords: image to sequence, rows, columns, pixels, patches, ViT, Vision Transformer, connection, transform, картинка как последовательность, патчи
---

## What it is

"Read the image as a sequence" is a connection transform that makes a sequence of steps out of a C×H×W picture. A sequence is what [LSTM](layer/LSTM), [GRU](layer/GRU), [RNN](layer/RNN) and transformers read: step by step, a few numbers per step.

A step can be a row of the picture, a column, a single pixel or a small square — a patch. The numbers do not change; only how they are grouped and in which order they come changes. The transform has no weights.

On the wire it is labelled by the way of reading: `rows`, `columns`, `pixels` or, for example, `patches 7²`.

## Why you need it

- **A recurrent network over a picture.** An LSTM can read a digit row by row, top to bottom, the way a person reads text. It is a classic exercise that shows recurrent layers work on more than text.
- **A transformer for pictures.** A Vision Transformer (ViT) cuts a picture into patches, and each patch becomes a step — a "token". The transformer looks at how the patches relate to each other.
- **A feature map after convolutions.** Convolutions find features, then a transformer or an LSTM reasons over them: each point of the map ("pixels" mode) becomes a step, with its channels as its features.

[Auto](edge/auto) can read a picture too: if the next layer expects a sequence, Auto tries rows, then pixels, then columns, and takes the first that fits. Auto never picks patches. If you want a particular way of reading, set it yourself.

When something else fits better:

- **You need one vector, not steps.** Take ["Flatten to a vector"](edge/flatten) or ["Pool each channel to one value"](edge/global_pool).
- **You want patches together with a class token and a position table.** The [Patch embedding](layer/PatchEmbed) layer cuts a picture into patches and turns them into tokens in one node.

## How to use it

1. Click a wire that carries a C×H×W picture. The Connection panel opens on the right.
2. In the Transform field, choose "Read the image as a sequence". The entry is there only when a picture arrives along the connection.
3. Buttons appear — `rows`, `pixels`, `columns` and the patch sizes that fit, such as `patches 7²` (six at most) — along with two fields: Read by and Patch size.
4. The top of the panel shows what came in and what goes out, for example `1×28×28` and `28×28`.

### Read by (mode) {#mode}

What becomes a step. `rows` by default. Say a C×H×W picture arrives:

| Mode | A step | How many steps | Numbers per step |
|---|---|---|---|
| `rows` | one row, all channels | H | C · W |
| `columns` | one column, all channels | W | C · H |
| `pixels` | one point, all channels | H · W | C |
| `patches` | a p×p square, all channels | (H / p) · (W / p) | C · p · p |

- **rows** — top to bottom, a row per step. A good start for an LSTM over a picture.
- **columns** — left to right, a column per step. The same, for data where moving sideways matters more: a sound spectrum, say, whose columns are moments in time.
- **pixels** — each point is a step of its own, and the step's numbers are its channels. It suits feature maps after convolutions, which have many channels and few points. For a large raw picture there are very many steps: a 28×28 one has 784.
- **patches** — p×p squares, left to right and top to bottom. This is how ViT reads a picture.

### Patch size (patch) {#patch}

The side of a square patch, in pixels. Used only in `patches` mode; in the other modes the field has no effect. A whole number from 1, 4 by default. The picture's height and width must both divide by it with no remainder.

The buttons offer the sizes 2, 4, 7, 8, 14 and 16 — those that divide both the height and the width and are smaller than them. For a 28×28 picture that is 2, 4, 7 and 14. The bigger the patch, the fewer the steps and the more numbers per step: patch 7 gives 16 steps of 49 numbers, patch 4 gives 49 steps of 16 numbers. A transformer compares every step with every other, so its work grows roughly as the square of the number of steps.

## Limits

- **Pictures only.** The data must have exactly three axes: C×H×W. For a vector there is ["Vector → sequence"](edge/to_sequence), and a sequence needs nothing.
- **The patch must divide the picture.** If the height or the width does not divide by the patch size, the build stops: Problems shows "The connection's transform does not fit" with the reason, for example "the patch size must divide the image height 28 and width 28; 5 does not", and offers to set the connection back to Auto or to pick a transform that fits. The same happens with an unknown way of reading in a project file.
- **The order inside a step is fixed.** A step's numbers go channel by channel. In a row: first the whole row of channel one, then the same row of channel two. In a patch: channel one's patch row by row, then channel two's.
- **The position is lost.** The steps themselves do not know where in the picture they came from. An LSTM learns it from the reading order, but a transformer needs [PositionalEncoding](layer/PositionalEncoding) — otherwise it cannot tell a top patch from a bottom one.
- **Steps are not an answer.** An LSTM with "Return sequence" off already gives a vector. After a transformer the steps must be pooled: ["Sequence → one vector"](edge/seq_pool).

## How it works

Say a picture of shape C×H×W arrives. The steps are put together like this:

> rows: step h is row h of the first channel, then the same row of the second channel, and so on up to channel C.
>
> columns: step w is column w of the first channel, then the same column of the second, and so on up to channel C.
>
> pixels: the steps run over the picture's points row by row, left to right; a step holds that point's values in all C channels.
>
> patches: the picture is split into p×p squares that do not overlap; the steps run over the squares row by row, left to right; a step holds the first channel's square row by row, then the same square of the second channel, and so on up to channel C.

**What goes to the server.** The connection is written into the `edge_settings` list:

```json
{"source": "in", "target": "pn", "transform": "image_to_sequence", "params": {"mode": "patches", "patch": 7}}
```

**Building and export.** A small `ImageToSeq` module is put on the connection. When you export to PyTorch, its class is written right into the file, so the file needs nothing but `torch`, and the connection is created as `ImageToSeq('patches', 7)`:

```python
class ImageToSeq(nn.Module):
    """Read a (B, C, H, W) feature map as a sequence: rows, columns, pixels or patches."""

    def __init__(self, mode, patch=4):
        super().__init__()
        self.mode = mode
        self.patch = patch

    def forward(self, x):
        b, c, h, w = x.shape
        if self.mode == "rows":
            return x.permute(0, 2, 1, 3).reshape(b, h, c * w)
        if self.mode == "columns":
            return x.permute(0, 3, 1, 2).reshape(b, w, c * h)
        if self.mode == "pixels":
            return x.flatten(2).transpose(1, 2)
        p = self.patch
        x = x.unfold(2, p, p).unfold(3, p, p).permute(0, 2, 3, 1, 4, 5)
        return x.reshape(b, (h // p) * (w // p), c * p * p)
```

B is the batch: the pack of examples the network processes in one training step. `permute` reorders the axes, `reshape` lays the numbers out in a new shape, and `unfold` cuts p×p squares out of the picture with a stride of p, without overlaps.

**Training.** The gradient — how the loss depends on each number — goes back through the connection to the very pixels the numbers came from.

## Examples

### Simple example: an LSTM reads a digit row by row {#example-simple}

An LSTM reads an MNIST digit top to bottom, a row per step. The connection `in → drop` turns the 1×28×28 picture into a 28×28 sequence: 28 steps, each holding the 28 numbers of one row. During training [Dropout](layer/Dropout) switches off random single pixels and keeps the shape. The LSTM gives out a vector of 64 numbers, and Linear 10 digit scores.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "drop", "type": "Dropout", "params": {"p": 0.1}},
    {"id": "lstm", "type": "LSTM", "params": {"hidden_size": 64}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "drop"], ["drop", "lstm"], ["lstm", "fc"], ["fc", "out"]],
  "edge_settings": [{"source": "in", "target": "drop", "transform": "image_to_sequence", "params": {"mode": "rows"}}],
  "train": {"dataset": "mnist", "epochs": 3},
  "expect": {"params": 24714, "out": [10], "shapes": {"in": [1, 28, 28], "drop": [28, 28], "lstm": [64]}}
}
```

The LSTM has 24,064 parameters (4 · 64 · (28 + 64 + 2)) and Linear 650 (64 · 10 + 10): 24,714 in all.

Set the connection back to Auto and Dropout gets the picture as it is, while in front of the LSTM Auto picks reading by rows by itself — the result is the same. Press the `columns` button: the network reads the digit left to right, and the shape stays 28×28 because the picture is square.

### Advanced example: a small Vision Transformer {#example-advanced}

An MNIST digit is cut into 16 patches of 7×7: the connection `in → pn` gives a 16×49 sequence. From there on it is ViT. [LayerNorm](layer/LayerNorm) with ["Each position"](layer/LayerNorm#last_axis) on evens out the numbers of each patch. Linear with ["Every position"](layer/Linear#per_token) turns each patch into a token of 32 numbers. [PositionalEncoding](layer/PositionalEncoding) tells the tokens where in the picture they stand, and [TransformerEncoderLayer](layer/TransformerEncoderLayer) lets each patch look at all the others. A second connection, `enc → drop`, averages the 16 tokens into one vector.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "pn", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "emb", "type": "Linear", "params": {"out_features": 32, "per_token": true}},
    {"id": "pos", "type": "PositionalEncoding", "params": {}},
    {"id": "enc", "type": "TransformerEncoderLayer", "params": {"nhead": 4, "dim_feedforward": 64}},
    {"id": "drop", "type": "Dropout", "params": {"p": 0.1}},
    {"id": "head", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "pn"], ["pn", "emb"], ["emb", "pos"], ["pos", "enc"], ["enc", "drop"], ["drop", "head"], ["head", "out"]],
  "edge_settings": [
    {"source": "in", "target": "pn", "transform": "image_to_sequence", "params": {"mode": "patches", "patch": 7}},
    {"source": "enc", "target": "drop", "transform": "seq_pool", "params": {"mode": "mean"}}
  ],
  "train": {"dataset": "mnist", "epochs": 5},
  "expect": {"params": 10572, "out": [10], "shapes": {"in": [1, 28, 28], "pn": [16, 49], "emb": [16, 32], "enc": [16, 32], "drop": [32]}}
}
```

LayerNorm has 98 parameters (two for each of a patch's 49 numbers), the patch embedding 1,600 (49 · 32 + 32), the transformer 8,544 and the head 330 (32 · 10 + 10): 10,572 in all.

Here the setting cannot be left to Auto. On Auto, LayerNorm with "Each position" would take the picture as it is: it accepts data of any shape. There would be no patches at all: Auto never picks them.

The patch size is the main choice in a ViT. Press `patches 4²`: the patches get smaller, the steps more numerous, and each step holds fewer numbers. The network sees finer detail, but the transformer has to compare several times as many pairs of steps. Train both versions for the same number of epochs and compare the accuracy on [held-out data](train/validation).
