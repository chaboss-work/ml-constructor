---
id: layer/Input
title: Input — where the data comes in
summary: Declares the shape of one example the network receives; the editor works out every later layer's shape from it and checks it against the data.
group: layer/io
order: 10
keywords: input, вход, shape, форма, dimensions, batch, several inputs, multiple inputs, input name, forward argument
---

## What it is

Input is where the data enters the network. It has no weights and computes nothing. All it does is declare the shape of one example: how many numbers it holds and how they are laid out along the axes. An MNIST digit is one brightness channel of 28 × 28 pixels, so its shape is (1, 28, 28). A table row of four numbers has the shape (4).

Everything starts from this shape. The editor walks from the Input along the connections and, for every layer, works out what shape arrives and what shape leaves. If a layer cannot take what reaches it, the build stops at exactly that layer.

Most networks have one Input. Some have several: a diffusion model, for instance, receives a noisy picture, a step number and a class number. Then each input gets a name.

## Why you need it

- **To start a network.** Without an Input nothing builds.
- **To describe the data.** The Input's shape must match the shape of the dataset's examples. [MNIST](data/mnist) needs (1, 28, 28), [CIFAR-10](data/cifar10) needs (3, 32, 32), text ([Your text](data/text), [Next token](data/tokens)) needs (L), where L is the length of a snippet. [Gaussian blobs](data/blobs) and [Concentric shells](data/shells) adapt to any shape.
- **To feed the network several different things.** Each Input becomes a separate argument of the model: a picture, a diffusion step, a class number.

You do not need a second Input to send the same data to several layers. Draw several connections out of one Input instead — that is how skip connections are made, as in the advanced example of [Linear](layer/Linear).

## How to use it

1. Find **Input** in the palette on the left, under "Input / output", or type its name into the search box. A click puts it on the canvas.
2. Type the shape into the "Shape" field as comma-separated numbers, for example `1, 28, 28`.
3. Connect the Input to the first layer. It can have as many outgoing connections as you like, but nothing can connect into it.
4. If there are several inputs, give each one a "Name".
5. Press **Build**. Every layer now shows the shapes worked out from the Input's shape.

### Shape (shape) {#shape}

The shape of one example, without the batch axis. A batch is the pack of examples the network processes in one training step. Its size is a training setting ([batch size](train/batch)) and never part of the Input's shape. The default is 1, 28, 28 — an MNIST picture.

| Data | Shape | Example |
|---|---|---|
| A table row of F numbers | (F) | (4); for [your data](data/custom), as many numbers as a row has features |
| A picture: C channels of H × W pixels | (C, H, W) | (1, 28, 28) for MNIST, (3, 32, 32) for CIFAR-10 |
| Text of L tokens (character numbers) | (L) | (64): 64 characters in a row |
| A sequence: L steps of D numbers | (L, D) | (32, 64): 32 tokens of 64 features |

Every number must be a whole number above zero. The data dictates the shape: choose the dataset first, then give the Input its shape. If they disagree, the check shows an error with one-click fixes: set the Input to the shape the data needs, or switch to Gaussian blobs, which fit any shape. For [candles](data/candles), the window works flattened into one vector (candles × features) or as the pair of axes (candles, features) in either order.

### Name (name) {#name}

A label for the input. It is empty by default, which is fine for a network with a single input.

- A named node reads "Input · name" on the canvas.
- Run once lists the input by its name, or by its node id when it has none.
- In the PyTorch export the name becomes the name of a `forward()` argument.

Use Latin letters. Only Latin letters and digits survive in the argument name. Everything else — spaces, dashes, Cyrillic — turns into `_`, leftover `_` at the ends are dropped, and the letters go lowercase: `noisy image` becomes `noisy_image`. If nothing is left, the argument gets a fallback name: `x` in a single-input network, and `x1`, `x2`, … by position when there are several. A name that starts with a digit gets an `x` in front. A name that clashes with a Python keyword, with `self`, with `h` or with another input's name gets a trailing `_`.

The name has no effect on training. The editor tells an input's role (picture, step, class) from what it is connected to.

## Limits

- **The shape must be whole numbers above zero, at least one of them.** Otherwise the build stops with "the Input “…” needs a shape of positive whole numbers (e.g. 784, or 1, 28, 28)". The one-click fix keeps the positive numbers, or sets 1, 28, 28 if there are none.
- **Leave the batch axis out.** A shape of 64, 1, 28, 28 says that one example is 64 pictures. MNIST will refuse such a network: it needs an Input of exactly (1, 28, 28).
- **Nothing connects into an Input.** The editor will not draw such a connection: "An Input takes no connection: it is where the data comes in." If one arrives from a file, the build stops and the fix removes it.
- **No Input, no network.** The build stops with "the graph has no Input node", and the check offers to add one, guessing its shape from the dataset or from the first layer.
- **The shape must fit the data.** MNIST needs exactly (1, 28, 28), CIFAR-10 exactly (3, 32, 32). Next token needs (L) with L of at least 3. Your text needs (L), and the text itself must be at least 8 · (L + 1) characters long. Your data needs as many numbers as a row has features.
- **Several inputs train here only as a diffusion model.** A network with several Inputs builds, runs once on random inputs (Run once) and exports. It trains here only if it is shaped like diffusion: exactly one step input, one input with the output's shape (the noisy picture) and at most one class input (a single number feeding an Embedding). There must be no other inputs, and the [Output](layer/Output) must have "Any shape" on. If something is off, the editor names what stands in the way.
- **An Input cannot be switched off or placed inside a block** (Repeat).

## How it works

**Shape and parameters.** The Input's output is exactly the shape you set. In the PyTorch model, what passes through the Input is a tensor (a multi-dimensional array of numbers) of shape (B, …shape), where B is the batch size. The Input has no module of its own and 0 parameters.

**Shape inference.** The editor walks the graph so that every layer comes after all of its inputs, starting from the Inputs. For each layer it takes the shape arriving along the connection, changes it with the connection's transform if needed ([Auto](edge/auto)), and computes the output shape.

**The model's input order.** The network's inputs are all its Input nodes, in the order they appear in the graph's node list. A new node is appended to the end of that list, so in practice this is the order in which the Inputs were placed on the canvas. The model takes its `forward()` arguments in this order.

**A layer's input order.** This is a different order. A layer with several inputs (a U-Net, [Add](layer/Add), [Concat](layer/Concat)) receives them in the order its incoming connections were drawn. A new connection goes last; to change the order, delete a connection and draw it again. When a layer with named inputs would fit with its inputs in another order, the check offers "Reconnect its inputs in this order" by itself. It picks the order by meaning, the name in an Input's settings included, so a name like "timestep" or "noise" helps. When the shapes fit as they are but by the names the inputs are mixed up, the check warns: "The inputs seem to be in the wrong order".

**Input roles in training.** In a single-input network, the dataset's examples go straight into the Input in batches of shape (B, …shape). In a diffusion model, each input's role comes from its connection:

- an input that feeds an Embedding is the class number;
- an input that feeds a TimestepEmbedding, or another layer's "timestep" input (a U-Net's, for example), is the diffusion step;
- the input with the same shape as the network's output is the noisy picture.

**Run once.** The network runs once on random inputs, two examples each. The values suit each input's role: random token numbers from 0 to the vocabulary size minus one for an input that feeds an Embedding, random steps for a step input, and random numbers from a normal distribution with mean 0 and spread 1 for the rest. The result shows "In: name [shape]" for every input.

**PyTorch export.** An Input does not become a layer. It becomes an argument of `forward()`, and inside the method its value is simply stored in the dictionary `h` under the node's id:

```python
class Model(nn.Module):
    ...
    def forward(self, noisy_image, timestep, digit):   # inputs in the Input nodes' order
        h = {}
        h['noisy'] = noisy_image
        h['timestep'] = timestep
        h['digit'] = digit
        ...
```

When the network does not train here, the file ends with an `INPUTS` list — the name, shape and kind of each input — and with code that runs the network once on random inputs, just like the Run once button.

## Examples

### Simple example: points on a plane {#example-simple}

Each example is a point on a plane: two numbers, x and y. So the Input's shape is (2). The [Concentric shells](data/shells) dataset places the points on rings around the origin, and a point's class is the number of its ring. The dataset takes the number of rings from the number of network outputs: with four outputs the rings have radii 1, 2, 3 and 4.

```mlc-graph
{
  "nodes": [
    {"id": "point", "type": "Input", "params": {"shape": [2]}},
    {"id": "hidden", "type": "Linear", "params": {"out_features": 16}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "scores", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["point", "hidden"], ["hidden", "act"], ["act", "scores"], ["scores", "out"]],
  "train": {"dataset": "shells"},
  "expect": {"params": 116, "out": [4], "shapes": {"point": [2], "hidden": [16]}}
}
```

There are (2 · 16 + 16) + (16 · 4 + 4) = 48 + 68 = 116 parameters. The border between two rings is a circle, not a straight line, which is why a [ReLU](layer/ReLU) sits between the two Linear layers. Press Train and the accuracy appears on the Output node. Now change the Input's shape to 3. The points move into space, the rings become spheres, and the first layer grows to 3 · 16 + 16 = 64 parameters. Nothing else has to change: the editor recomputes the shapes itself.

### Advanced example: the three named inputs of a diffusion model {#example-advanced}

This is "Digit diffusion" from the library. The network learns to see the noise in a noisy digit, then turns pure noise into the digit you ask for, step by step. It needs three inputs, each with a name:

- `noisy` ("noisy image", shape (1, 28, 28)) — the noisy digit;
- `timestep` ("timestep", shape (1)) — the step number, i.e. how much noise was added;
- `digit` ("digit", shape (1)) — which digit to draw. It feeds an Embedding with 11 rows: the 10 digits and one "no digit" row.

```mlc-graph
{
  "nodes": [
    {"id": "noisy", "type": "Input", "params": {"shape": [1, 28, 28], "name": "noisy image"}},
    {"id": "timestep", "type": "Input", "params": {"shape": [1], "name": "timestep"}},
    {"id": "digit", "type": "Input", "params": {"shape": [1], "name": "digit"}},
    {"id": "digit_emb", "type": "Embedding", "params": {"num_embeddings": 11, "embedding_dim": 64}},
    {"id": "unet", "type": "UNet2D", "params": {"out_channels": 1, "block_channels": [16, 32, 32], "layers_per_block": 1, "attention_levels": [0, 0, 1], "heads": 4, "groups": 8}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["digit", "digit_emb"], ["noisy", "unet"], ["timestep", "unet"], ["digit_emb", "unet"], ["unet", "out"]],
  "edge_settings": [{"source": "digit_emb", "target": "unet", "transform": "flatten", "params": {}}],
  "train": {"dataset": "mnist", "epochs": 16, "lr": 0.002, "batch_size": 64, "samples": 20000, "seed": 0},
  "expect": {"params": 368881, "out": [1, 28, 28], "shapes": {"digit_emb": [1, 64], "unet": [1, 28, 28]}}
}
```

The U-Net receives its three inputs in the order the connections were drawn: `noisy` as "latent", `timestep` as "timestep", `digit_emb` as "context". The Embedding turns the digit number into shape (1, 64), and the connection with the ["Flatten to a vector"](edge/flatten) transform makes that a vector of 64. The U-Net treats such a vector as a class and adds it to its description of the step. The Inputs themselves have no parameters: the whole network is the Embedding's 11 · 64 = 704 parameters plus the U-Net's 368,177, 368,881 in total.

In training, the editor hands out the roles by connection, not by name. `noisy` has the output's shape (1, 28, 28), so it gets the noisy MNIST pictures. `timestep` feeds the U-Net's "timestep" input, so it is the step. `digit` is a single number feeding an Embedding, so it is the class. Rename `digit` to `label` and training stays the same; only the argument name in the code changes.

The example uses the library's training settings: 16 epochs over 20,000 pictures (an epoch is one pass over all the training pictures). After that much training, the Draw button draws digits you can recognize. With less training, say 8 epochs, the digits come out rougher.

In the export the model takes `forward(self, noisy_image, timestep, digit)`: the order of the Input nodes, the names from the "Name" field. The file also has `INPUTS = ['noisy image', 'timestep', 'digit']`, `IMAGE = 0`, `TIMESTEP = 1` and `CLASS = 2`, which tell the training loop what to put into each argument. Add a fourth input, say "style", and training here is no longer available, because diffusion has nothing to fill it with. The network still builds, runs once and exports.
