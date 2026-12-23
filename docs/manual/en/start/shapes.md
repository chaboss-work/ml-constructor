---
id: start/shapes
title: Data shapes
summary: What 1×28×28, (L, F) and other shapes mean, why they have no batch axis, and how the shape changes from layer to layer.
group: start
order: 40
keywords: shape, shapes, dimensions, axes, batch, batch axis, vector, picture, sequence, 1×28×28, (L, F), tensor shape, форма, оси, ось батча
kind: guide
---

## What a shape is

A network works with numbers. A shape says how many numbers one example has and how they are laid out along axes. An axis is a direction along which numbers stand in a row: a table row has one axis, a text of tokens with many features each has two, a picture has three.

A shape is written as the list of its axes' lengths. A digit picture from [MNIST](data/mnist) is 1 brightness channel, 28 rows and 28 columns. Its shape is (1, 28, 28), and it holds 1 · 28 · 28 = 784 numbers in all. On the canvas the editor writes the same shape with "×": `1×28×28`. In the Shape field of an [Input](layer/Input#shape) you type it with commas: `1, 28, 28`.

Shapes are what lets you connect layers. Every layer expects data of a certain shape: [Linear](layer/Linear) a flat list of numbers, [Conv2d](layer/Conv2d) a picture, [LSTM](layer/LSTM) a sequence. The editor works out the shape at every layer's output by itself, starting from the Input's shape, and checks it against what the next layer expects.

## How many axes, and what they mean

| Axes | Shape | What it is | Example |
|---|---|---|---|
| 1 | (F) | a vector: F numbers in a row, such as a table row | (4): a row of four numbers |
| 1 | (L) | the ids of L tokens (pieces of text) in a row | (64): 64 characters of text |
| 2 | (L, F) | a sequence: L steps, F numbers at each | (16, 32): 16 tokens of 32 features each |
| 3 | (C, H, W) | a picture: C channels, H rows, W columns | (1, 28, 28): an MNIST digit; (3, 32, 32): a colour CIFAR-10 picture |
| 4 | (C, D, H, W) | a volume: C channels, D layers deep, H rows, W columns | (1, 16, 32, 32) |

The letters are the usual short names:

- **F** (features): how many numbers describe one example or one step;
- **L** (length): the length of a sequence, how many steps it has;
- **C** (channels): 1 for a black-and-white picture, 3 for a colour one (red, green, blue), and inside a convolutional network, how many filters the previous convolution had;
- **H** and **W**: height and width;
- **D**: the depth of a volume.

A vector (F) and token ids (L) have the same shape: one axis. The difference is in the meaning. A vector holds any numbers, while token ids are whole numbers that an [Embedding](layer/Embedding) layer turns into feature vectors.

## The batch axis

A network learns not one example at a time but in packs, called batches. A batch of 64 MNIST pictures is an array of shape (64, 1, 28, 28): one more axis, the batch axis, goes in front of the example's shape. Its length is the [batch size](train/batch) from the training settings.

The editor's shapes have no batch axis. An Input's shape and the shapes on the nodes are always the shape of one example. That way the same network works with any batch size. If you type `64, 1, 28, 28` into an Input, the editor reads it as one example made of 64 pictures, and MNIST will not take that input.

The batch axis shows up in code. In the exported PyTorch model every input and output carries the batch axis in front: `(B, 1, 28, 28)`, where B is the batch size. The Run once button runs the network on a batch of two random examples.

## How the shape changes from layer to layer

| Layer | Takes | Gives |
|---|---|---|
| [Linear](layer/Linear) | (F) | (out_features) |
| [Linear](layer/Linear#per_token) with "Every position" | (L, F) | (L, out_features) |
| [Conv2d](layer/Conv2d) | (C, H, W) | (out_channels, H′, W′) |
| [MaxPool2d](layer/MaxPool2d) | (C, H, W) | (C, H′, W′) |
| [Flatten](layer/Flatten) | any | (the product of all axes) |
| [ReLU](layer/ReLU) and other activations | any | the same |
| [Embedding](layer/Embedding) | (L): token ids | (L, embedding_dim) |
| [LSTM](layer/LSTM), [GRU](layer/GRU), [RNN](layer/RNN) | (L, F) | (hidden_size): the last step, or (L, hidden_size): the whole sequence |
| [MultiheadAttention](layer/MultiheadAttention) | (L, E) | (L, E) |

The new height and width after a convolution or a pooling come out like this (k is the kernel, s the stride, p the padding; the division rounds down):

> H′ = (H + 2 · p − k) / s + 1, and the same for W′

For example, a convolution with kernel 3, stride 1 and no padding shrinks a 28 × 28 picture to 26 × 26, and a pooling with kernel 2 and stride 2 halves it, to 13 × 13.

## Where you see the shape

- **On a node**: at the bottom, the shape of its output. If the network does not build yet, the editor shows the shapes it managed to work out up to the error.
- **On a connection**: a badge with the shape when the connection changes the data's shape. In the detailed node view every connection shows its shape ([view](canvas/view)).
- **In the right panel**: choose a connection, and the Connection section shows what shape arrives, what shape leaves and how many weights the change has ([connections](edge/connections)).
- **In the Run once result**: the shapes of the network's input and output ([run once](train/run-once)).

## When shapes do not match

Often one layer's output shape is not what the next layer needs. Then the connection between them helps. A new connection is set to [Auto](edge/auto): it tries simple changes and takes the first one after which the next layer accepts the data. If the shapes already fit, Auto changes nothing. For example:

- a picture (C, H, W) goes into a Linear: the connection [flattens](edge/flatten) it into a vector of C · H · W numbers;
- a sequence (L, F) goes into a Linear: the connection flattens it too, into a vector of L · F numbers;
- a vector goes into a layer that needs a picture: the connection can [fold it into a picture](edge/to_image).

You can also pick the change yourself, in the right panel for the chosen connection: for example, boil each channel of a picture down to one number ([global pooling](edge/global_pool)) or take the last step of a sequence ([sequence → one vector](edge/seq_pool)).

If nothing fits, the build stops at that layer. The [Problems](check/diagnosis) panel explains what shape arrived and what shape the layer expects, and offers fixes.

## Examples

### A picture: a convolutional network for MNIST {#cnn}

Follow how the shape of a 1×28×28 digit changes:

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "conv", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 3, "stride": 1, "padding": 0}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "pool", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "scores", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["image", "conv"], ["conv", "act"], ["act", "pool"], ["pool", "scores"], ["scores", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 27210, "out": [10], "shapes": {"image": [1, 28, 28], "conv": [16, 26, 26], "act": [16, 26, 26], "pool": [16, 13, 13], "scores": [10]}}
}
```

1. **Input** gives (1, 28, 28).
2. **Conv2d** with 16 filters of 3 × 3 turns one channel into 16. With no padding the edge loses one dot on each side: (28 − 3) / 1 + 1 = 26. The output is (16, 26, 26).
3. **ReLU** keeps the shape: (16, 26, 26).
4. **MaxPool2d** with kernel 2 and stride 2 halves each side: (26 − 2) / 2 + 1 = 13. The output is (16, 13, 13).
5. The Auto connection into **Linear** flattens 16 · 13 · 13 = 2,704 numbers into a vector. Linear gives (10).

The convolution has 1 · 16 · 9 + 16 = 160 parameters, the Linear 2,704 · 10 + 10 = 27,050, 27,210 in all. Set the convolution's Padding to 1: the map stays 28 × 28, becomes 14 × 14 after pooling, and the Linear grows to 16 · 14 · 14 · 10 + 10 = 31,370 parameters.

### A sequence: which token comes next {#sequence}

The [Next token](data/tokens) dataset gives rows of 16 token ids in which a short pattern repeats. The network has to guess the id that comes next. The number of possible ids (the vocabulary) equals the number of the network's outputs, 32 here.

```mlc-graph
{
  "nodes": [
    {"id": "tokens", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 32, "embedding_dim": 32}},
    {"id": "lstm", "type": "LSTM", "params": {"hidden_size": 64, "num_layers": 1, "return_sequence": false}},
    {"id": "next", "type": "Linear", "params": {"out_features": 32}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["tokens", "emb"], ["emb", "lstm"], ["lstm", "next"], ["next", "out"]],
  "train": {"dataset": "tokens"},
  "expect": {"params": 28192, "out": [32], "shapes": {"tokens": [16], "emb": [16, 32], "lstm": [64], "next": [32]}}
}
```

1. **Input** gives (16): 16 token ids.
2. **Embedding** swaps each id for a row of its 32 × 32 table. The output is (16, 32): a sequence of 16 steps of 32 features each.
3. **LSTM** reads the steps in order. "Return sequence" is off, so only the last step goes on: (64).
4. **Linear** gives (32): one score for each possible next token.

The Embedding has 32 · 32 = 1,024 parameters, the LSTM 4 · 64 · (32 + 64) + 2 · 4 · 64 = 25,088, the Linear 64 · 32 + 32 = 2,080, 28,192 in all. Switch the LSTM's "Return sequence" on: its output becomes (16, 64), and the connection into Linear flattens it into 1,024 numbers.

## Common mistakes

- **The batch axis in the Input's shape.** The shape `64, 1, 28, 28` is not a batch but an example made of 64 pictures. Write the shape of one example.
- **The Input's shape does not match the data.** MNIST needs exactly (1, 28, 28), [CIFAR-10](data/cifar10) (3, 32, 32), Next token (L) with L at least 3. The check shows the error and offers a fix ([Input](layer/Input#shape)).
- **The picture vanishes.** If a convolution's or a pooling's kernel is bigger than the picture, the output comes out empty and the build stops at that layer. Make the kernel or the stride smaller, or add padding.
- **The vector is too long.** After a big picture is flattened, tens of thousands of numbers reach the Linear, and the parameter count gets very large. Shrink the picture before the Linear with strided convolutions, pooling or [global pooling](edge/global_pool).
