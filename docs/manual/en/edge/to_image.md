---
id: edge/to_image
title: Fold into an image (C×H×W)
summary: A connection transform that lays the numbers arriving out into channels, rows and columns, making a C×H×W picture for the convolutional layers.
group: edge
order: 70
keywords: image, picture, C×H×W, channels, height, width, unflatten, fold, decoder, connection, картинка, каналы
---

## What it is

"Fold into an image (C×H×W)" is a connection transform that lays the numbers arriving out into channels, rows and columns. The result is a C×H×W picture: C channels, each with H rows of W numbers. That is the shape the convolutional layers read — [Conv2d](layer/Conv2d), [MaxPool2d](layer/MaxPool2d), [ConvTranspose2d](layer/ConvTranspose2d) and others.

The numbers are neither changed nor shuffled: they simply fall into place in order. First the first row of the first channel fills up, then the second row, and so on to the end of the channel; then the second channel fills up the same way. For example, 128 numbers can be folded into a 2×8×8 picture. The transform has no weights.

On the wire it shows as an arrow and the new shape, for example `→ 2×8×8`.

## Why you need it

- **A picture laid out in a row.** If your examples arrive as a row of numbers but are really a picture — a sound spectrum, a map, a frame — the connection gives them their shape back. Then a convolution sees which numbers are neighbours.
- **A decoder.** An autoencoder squeezes a picture into a short vector, and then a [Linear](layer/Linear) makes a long one out of it again. The connection folds that long vector into a small picture with many channels, and [ConvTranspose2d](layer/ConvTranspose2d) or [Upsample](layer/Upsample) enlarge it to the original size. Decoders and picture generators are built this way.
- **A sequence as a picture.** An L×F sequence can be folded into a 1×L×F picture and scanned with [Conv2d](layer/Conv2d): the steps become rows and the features columns.

[Auto](edge/auto) can fold too. If the next layer expects a picture and a vector arrives, Auto takes the first option that fits: a square picture with as few channels as possible (for a sequence, it tries 1×L×F first). But Auto does not know how your data is laid out. If the shape matters, set it yourself.

When something else fits better:

- **You need a shape that is not three axes.** To rearrange numbers into a vector, a sequence or a picture, there is ["Reshape (same values)"](edge/reshape).
- **You need a picture of a given shape, but there are too few or too many numbers for it.** Rearranging cannot help here. Take the ["Learnable projection"](edge/project): it learns to turn the data into the shape you give.

## How to use it

1. Click a wire. The Connection panel opens on the right.
2. In the Transform field, choose "Fold into an image (C×H×W)". The entry is there for data of any shape. If the next layer will not take a picture, it is marked "— does not fit here".
3. Ready-made option buttons appear (at most six, labelled like `2×8×8`), along with three fields: Channels (C), Height (H) and Width (W). The buttons are the splits where C × H × W equals the number of values arriving. Square pictures with few channels come first; tiny pictures, under four rows, come last. For an L×F sequence, 1×L×F is offered first.
4. As soon as you choose the transform, the first option the next layer accepts is set. For another one, press its button or type the numbers into the fields.
5. The top of the panel shows what came in and what goes out, for example `96` and `1×6×16`; the wire shows `→ 1×6×16`.

### Channels (C) (channels) {#channels}

How many channels the picture gets — how many maps lie on top of each other. A whole number from 1. The channels fill up in turn: the first H · W numbers make channel one, the next H · W channel two.

If the data is a single ordinary greyscale picture, set 1. Many channels are needed when the vector comes from a Linear in a decoder: each channel becomes a feature map of its own, which the next layers enlarge and mix.

### Height (H) (height) {#height}

How many rows each channel has. A whole number from 1.

### Width (W) (width) {#width}

How many numbers each row has. A whole number from 1. A row fills up from left to right, then the next one starts.

C × H × W must equal the number of values arriving. Check the order too: if your data is laid out column by column rather than row by row, swap H and W. The picture comes out mirrored along its diagonal — rows and columns trade places — but neighbouring numbers stay neighbours.

## Limits

- **The count must match.** If C × H × W is not the number of values arriving, the build stops: Problems shows "The connection's transform does not fit", names both numbers (for example, "C×H×W must multiply to 96 (the number of values arriving); 2×6×16 = 192") and offers to set the connection back to Auto or to pick a transform that fits. The same happens if you later change the layers before the connection so that a different number of values arrives.
- **Whole numbers from 1 only.** Zero and negative numbers will not do in the fields.
- **The numbers are only rearranged.** The transform does not stretch, squeeze or pad the data. 100 numbers cannot become a 1×10×12 picture.
- **The order is fixed.** Rows within a channel first, then channels. If your data lies differently, the transform does not reorder it.
- **The next layer must take the picture.** A Conv2d, for example, needs enough rows and columns for its window (kernel). If none of the ready-made options suits the next layer, the entry is marked "— does not fit here", and its tooltip tells why.

## How it works

Say n numbers arrive and the fields hold C, H and W, with C · H · W = n. The number at place k (counting from zero) lands in channel c, row h and column w, where

> k = c · H · W + h · W + w.

For example, with the shape 1×6×16 the number at place 40 lands in channel 0, row 2, column 8: 0 · 96 + 2 · 16 + 8 = 40.

This is the reverse of [flattening](edge/flatten): flatten the picture you get and you have the original row of numbers back. If what arrives is not a vector but, say, a sequence or another picture, its numbers are first laid out in a row — in the same order — and only then folded again.

**What goes to the server.** The connection is written into the `edge_settings` list:

```json
{"source": "in", "target": "norm", "transform": "to_image", "params": {"channels": 1, "height": 6, "width": 16}}
```

**Building and export.** For a vector, `nn.Unflatten(1, (C, H, W))` is put on the connection: it splits axis 1 into three axes. Axis 0 is the batch — the pack of examples the network processes in one training step — and the module leaves it alone. For data with two or more axes two modules go in a row: `nn.Sequential(nn.Flatten(), nn.Unflatten(1, (C, H, W)))`. In the exported file it looks like this:

```python
self.e0_in__norm = nn.Unflatten(1, (1, 6, 16))
```

**Training.** The gradient — how the loss depends on each number — goes back through the connection unchanged, to the same places.

## Examples

### Simple example: give a picture its shape back {#example-simple}

Each example arrived as a row of 96 numbers. Really it is a one-channel picture: 6 rows of 16 numbers, laid out row after row — the way you might record, say, 6 frequency bands of a sound at 16 moments. The connection `in → norm` folds the row back into 1×6×16. [BatchNorm2d](layer/BatchNorm2d) evens out the scale of the numbers, and the convolution looks for patterns among neighbouring cells.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [96]}},
    {"id": "norm", "type": "BatchNorm2d", "params": {}},
    {"id": "conv", "type": "Conv2d", "params": {"out_channels": 8, "kernel_size": 3, "padding": 1}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "pool", "type": "MaxPool2d", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "norm"], ["norm", "conv"], ["conv", "act"], ["act", "pool"], ["pool", "fc"], ["fc", "out"]],
  "edge_settings": [{"source": "in", "target": "norm", "transform": "to_image", "params": {"channels": 1, "height": 6, "width": 16}}],
  "train": {"dataset": "blobs"},
  "expect": {"params": 854, "out": [4], "shapes": {"in": [96], "norm": [1, 6, 16], "conv": [8, 6, 16], "pool": [8, 3, 8]}}
}
```

A vector of 96 numbers arrives along the connection and a 1×6×16 picture leaves it. BatchNorm2d has 2 parameters, the convolution 80 (8 filters of 3 · 3 weights, plus 8 shifts) and Linear 772 (8 · 3 · 8 · 4 + 4): 854 in all. The network trains on [Gaussian blobs](data/blobs), which fit any Input shape.

Here you must set the shape yourself. On Auto, the connection would fold the 96 numbers into a square picture with as few channels as possible. The network would build, but neighbouring cells of that picture would not be neighbours in your data, and the convolution would have nothing to find.

### Advanced example: an autoencoder's decoder {#example-advanced}

An autoencoder learns to squeeze an MNIST digit into 32 numbers and to rebuild it. The encoder is a single Linear: the connection `in → enc`, on Auto, flattens the 1×28×28 picture into a vector. The decoder starts with a Linear of 1,568 outputs. The connection `dec → a2` folds them into 32 maps of 7×7, and two [ConvTranspose2d](layer/ConvTranspose2d) double their size twice: to 16×14×14 and to 1×28×28. [Sigmoid](layer/Sigmoid) keeps each output number between 0 and 1. The Output has ["Any shape"](layer/Output#any_shape) on and the output matches the input's shape, so training picks the reconstruction task by itself.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "enc", "type": "Linear", "params": {"out_features": 32}},
    {"id": "a1", "type": "ReLU", "params": {}},
    {"id": "dec", "type": "Linear", "params": {"out_features": 1568}},
    {"id": "a2", "type": "ReLU", "params": {}},
    {"id": "up1", "type": "ConvTranspose2d", "params": {"out_channels": 16}},
    {"id": "a3", "type": "ReLU", "params": {}},
    {"id": "up2", "type": "ConvTranspose2d", "params": {"out_channels": 1}},
    {"id": "sig", "type": "Sigmoid", "params": {}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["in", "enc"], ["enc", "a1"], ["a1", "dec"], ["dec", "a2"], ["a2", "up1"], ["up1", "a3"], ["a3", "up2"], ["up2", "sig"], ["sig", "out"]],
  "edge_settings": [{"source": "dec", "target": "a2", "transform": "to_image", "params": {"channels": 32, "height": 7, "width": 7}}],
  "train": {"dataset": "mnist", "epochs": 5},
  "expect": {"params": 78993, "out": [1, 28, 28], "shapes": {"enc": [32], "dec": [1568], "a2": [32, 7, 7], "up1": [16, 14, 14]}}
}
```

The encoder has 25,120 parameters (28 · 28 · 32 + 32), `dec` 51,744 (32 · 1,568 + 1,568), and the two ConvTranspose2d 2,064 and 65: 78,993 in all.

Why the setting cannot be left to Auto here. On Auto the connection `dec → a2` would do nothing: [ReLU](layer/ReLU) takes data of any shape. The folding would fall to the next connection, in front of ConvTranspose2d, and Auto would choose a square picture with as few channels as possible. After two enlargements the output would then be bigger than the input, and the network could not learn to rebuild the digits: the editor explains that for this the output must have the input's shape. The 32×7×7 shape is chosen for two doublings: 7 → 14 → 28.
