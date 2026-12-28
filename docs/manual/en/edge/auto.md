---
id: edge/auto
title: Auto — the connection fits the shape by itself
summary: A connection's default mode: the editor picks the simplest transform that lets the next layer take the data, and changes nothing when the shapes already fit.
group: edge
order: 20
keywords: auto, automatic, shape fitting, shape, transform, connection, flatten, авто, автоматически
---

## What it is

Auto is the mode every new connection works in. The editor itself picks the simplest transform that lets the next layer take what the previous one gives. If the shapes already fit, Auto changes nothing.

The choice is not made once and for all: Auto picks the transform afresh after every edit to the graph. Change a layer, and the choice is made again.

On the wire, a transform chosen by Auto is labelled in *italics*: that shows it is the editor's choice, not yours. Transforms you chose are labelled in upright type.

## Why you need it

So that ordinary cases need no thought about shapes. Typical choices Auto makes:

- **Convolutions → [Linear](layer/Linear) or [Output](layer/Output).** The feature picture is flattened into a vector (["Flatten to a vector"](edge/flatten)).
- **A picture → [LSTM](layer/LSTM) or a transformer.** The picture is read row by row (["Read the image as a sequence"](edge/image_to_sequence)).
- **A vector → LSTM.** The vector becomes a sequence of one step (["Vector → sequence"](edge/to_sequence)).
- **A vector → [Conv2d](layer/Conv2d).** The vector is folded into a square picture (["Fold into an image"](edge/to_image)).
- **A sequence → Conv2d or [Patch embedding](layer/PatchEmbed).** The sequence becomes a one-channel picture or, if the layer cannot take that one, a picture of another shape made of the same numbers.
- **Branches into [Concat](layer/Concat).** Pictures and sequences are flattened into vectors if they cannot be joined otherwise.
- **Branches into [Add](layer/Add).** A branch is rearranged (["Reshape (same values)"](edge/reshape)) or projected (["Learnable projection"](edge/project)) into the other branch's shape.

When to choose yourself:

- **Auto does not know what your data means.** It does not know that 96 numbers are three sensors over 32 moments, that a picture is better cut into patches, or a digit read by columns. If it matters *how* the numbers are rearranged, set the transform yourself.
- **You want something other than the simplest.** In front of a Linear, Auto always flattens a picture rather than pooling its channels with [global pooling](edge/global_pool); it flattens a sequence too, rather than taking [the last step or the mean](edge/seq_pool).
- **A fix would be a mistake.** If the shapes are meant to match, set ["Direct"](edge/none): a mismatch then becomes an error instead of a silent fix.

## How to use it

New connections are already on Auto; there is nothing to do. To see the choice and change it:

1. **While you drag a connection.** Over the layer you lead it to, a hint appears: first "Checking the shapes…", then "Fits as it is: …" (nothing needs changing), "Adapts by itself: … → …" (Auto picked a transform), or the reason the layer will not take the data. If nothing fits, the hint says: "Nothing fits here as it is — connect it, and Problems shows the fix."
2. **On the wire.** A label in italics is Auto's choice, for example `flatten`.
3. **In the Connection panel.** Click the wire. In the Transform field, the first entry is "Auto (recommended)" with a note: "— now: no change needed" or, for example, "— now: Flatten to a vector → 1568". Under the field there is a line explaining how Auto chooses.
4. **Back to Auto.** Choose "Auto (recommended)" in the same field. If a transform you set stops fitting, Problems has a button "Set the connection … back to Auto".

#### What Auto tries, in order

Auto takes the first thing the next layer accepts:

| What arrives | What Auto tries, in order |
|---|---|
| a vector | direct → one sequence step → pictures of various shapes (square ones with few channels first) → one number per step → a learnable projection into a 1×8×8 picture, if it needs no more than a million weights |
| an L×F sequence | direct → flatten into a vector → a 1×L×F picture → the last step → pictures of other shapes (square ones with few channels first) |
| a C×H×W picture | direct → flatten into a vector → read by rows → by pixels → by columns → the mean of each channel |

Merges have rules of their own:

- **Add.** Auto first tries to feed all branches as they are. If the shapes differ, the model shape is that of the first branch with a set transform or, if there is none, of the branch connected to the Add first. Branches on Auto are fitted to it: the same shape — nothing changes; the same count of numbers — a rearrangement; otherwise — a learnable projection, if it needs no more than a million weights.
- **Concat.** If the branches cannot be joined as they are, Auto flattens into vectors every branch on Auto that has two or more axes.

## Limits

- **Simplest is not always best.** Auto chooses by order, not by meaning. The network builds, but may not be built the way you meant. Watch the italic labels.
- **Projections up to a million weights only.** Auto will not add a costlier one. For an Add you then get the problem "The branches cannot be combined" with the reason "a learnable projection … would need … weights — too many to add automatically".
- **Not everything can be fitted.** If nothing fits, Problems shows "Nothing can adapt this connection by itself" with a message like "… cannot take what … sends (…), and no automatic transform fits: …" and the advice "Change the layer's settings, or connect it to a layer with a fitting output." Fix buttons, if any are found, offer concrete steps.
- **Auto does not repair a layer's own settings.** If a layer's own settings are in the way, Problems says just that — with fixes for the layer, not for the connection.
- **The choice can change.** Since Auto decides afresh at every edit, changing a layer further up can change the transform on a connection too. If you do not want that, set the transform.

## How it works

At every edit the editor checks the graph anew: on the server or, in the online version, right in the browser, with the same order of tries. For each connection on Auto it takes the shape arriving and tries the transforms from the table above one by one. For each, it works out the resulting shape and asks the next layer whether it takes it. The first that fits is the choice.

**What goes to the server.** Connections on Auto are written nowhere: the graph's description (the `edge_settings` list) and the project file hold only the connections with a transform you chose. So a network whose connections are all on Auto is just a list of layers and connections.

**PyTorch export.** On export the graph is built anew, and the file gets what Auto picks at that moment. The file itself has no "auto" in it: only concrete modules, such as `nn.Flatten()`, on the connections that need them.

## Examples

### Simple example: a convolution the size of the picture {#example-simple}

A convolution with a 28 by 28 kernel looks at the whole digit at once. Its ten filters of 784 weights each give one number apiece — scores for the ten digits. The result is a 10×1×1 picture, while [Output](layer/Output) expects a vector. The connection `conv → out`, on Auto, flattens it into a vector of 10 numbers. Nothing needs setting.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "conv", "type": "Conv2d", "params": {"out_channels": 10, "kernel_size": 28}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv"], ["conv", "out"]],
  "train": {"dataset": "mnist", "epochs": 3},
  "expect": {"params": 7850, "out": [10], "shapes": {"in": [1, 28, 28], "conv": [10, 1, 1]}}
}
```

7,850 parameters: 10 filters of 1 · 28 · 28 = 784 weights, plus 10 shifts. Open the example and click the wire `conv → out`: the Transform field says "Auto (recommended) — now: Flatten to a vector → 10", and the wire reads `flatten` in italics.

### Advanced example: three of Auto's choices in one network {#example-advanced}

An MNIST digit goes along two branches. The convolution branch finds strokes: a convolution, ReLU and [MaxPool2d](layer/MaxPool2d) give 8 maps of 14×14. The recurrent branch — an [LSTM](layer/LSTM) — reads the original picture. [Concat](layer/Concat) joins both branches, and a Linear makes 10 scores. No connection is set — Auto decides everything.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "conv", "type": "Conv2d", "params": {"out_channels": 8, "kernel_size": 3, "padding": 1}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "pool", "type": "MaxPool2d", "params": {}},
    {"id": "lstm", "type": "LSTM", "params": {"hidden_size": 32}},
    {"id": "cat", "type": "Concat", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv"], ["conv", "act"], ["act", "pool"], ["pool", "cat"], ["in", "lstm"], ["lstm", "cat"], ["cat", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "epochs": 3},
  "expect": {"params": 24026, "out": [10], "shapes": {"in": [1, 28, 28], "pool": [8, 14, 14], "lstm": [32], "cat": [1600]}}
}
```

Click the wires and see what Auto chose:

1. **`in → lstm`.** An LSTM does not take a 1×28×28 picture, so Auto reads it by rows: 28 steps of 28 numbers. The LSTM gives out a vector of 32 numbers.
2. **`pool → cat`.** An 8×14×14 picture and a vector of 32 numbers cannot be joined: they have different numbers of axes. Auto flattens the picture into a vector.
3. **`lstm → cat`.** This is a vector already, and Auto changes nothing. Concat gives a vector of 1,600 numbers.

The convolution has 80 parameters, the LSTM 7,936 (4 · 32 · (28 + 32 + 2)) and Linear 16,010 (1,600 · 10 + 10): 24,026 in all.

All three choices are sensible, but not the only possible ones. On the connection `pool → cat`, for example, you could choose ["Pool each channel to one value"](edge/global_pool): the convolution branch would then leave one number per channel, and Linear would get much smaller. Auto never makes that choice — you do.
