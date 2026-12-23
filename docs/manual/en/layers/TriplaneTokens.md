---
id: layer/TriplaneTokens
title: Triplane tokens — three learned planes
summary: A learned triplane: three planes of cells (xy, xz, yz) with a feature vector in every cell, given out as one sequence of tokens — one token per cell.
group: layer/3d
order: 10
keywords: triplane, triplanes, TripoSR, 3D, 3-D, tokens, NeRF, image to 3D, image-to-3D, TriplaneTokens
---

## What it is

A triplane describes a 3-D object with three flat pictures. Picture a cube with the object inside it, and three planes through it at right angles to each other — xy, xz and yz, like the floor and two walls meeting in the corner of a room. Each plane is divided into cells, like squared paper. A cell holds not a colour but a feature vector: a list of numbers the network learns to fill in. To find out something about a point inside the cube, you project it onto all three planes and read the features in the three cells it lands in.

"Triplane tokens" keeps such a triplane as learned parameters and gives it out as a sequence of tokens. A token is one vector in a sequence, like a word in a sentence for a language model. Here a token is a cell: there are 3·size·size of them, with channels numbers each. A transformer knows how to work with a sequence like that.

The layer does not read its input. From it, the layer only learns the batch size — how many examples the network handles in one step — and gives every example the same copy of the triplane. This is the starting, "empty" triplane; the [Triplane transformer](layer/TriplaneTransformer) fills it in by looking at a picture.

## Why you need it

- **Picture-to-3D models.** In TripoSR the triplane starts here: learned tokens that a transformer fills in from a single photo of an object. A ready TripoSR flagship is in the architecture library ([palette and flagships](canvas/palette)).
- **The memory of one scene.** Without a picture, a triplane is just a table of numbers fitted to describe one object. Add a [Triplane upsample](layer/TriplaneUpsample), a [Triplane sample](layer/TriplaneSample) and a small MLP, and you get a network that answers a question about any point of the scene.
- **Saving space.** A full 3-D grid of s×s×s cells holds s³ vectors; a triplane with the same detail holds 3·s². For s = 32 that is 32,768 against 3,072 vectors; for s = 64, 262,144 against 12,288.

When you do not need it:

- The task is not about a 3-D object. Pictures, text and tables do not need triplanes.
- The planes already arrive ready-made, for example as an input of their own (3, C, H, W). Then go straight to a [Triplane sample](layer/TriplaneSample): it reads any planes of that shape.

## How to use it

1. Find **Triplane tokens** in the palette, in the "3D" family, or type its name into the search box. A click puts it on the canvas.
2. Draw a connection into it from any node: an Input with a picture, the picture's tokens, an Input with points. Nothing that flows along this connection is read; the layer only takes the batch size from it. Without the connection, though, the build stops.
3. Set "Cells per side" and "Token size".
4. Connect its output, as the **first** connection, to a [Triplane transformer](layer/TriplaneTransformer), or straight to a [Triplane upsample](layer/TriplaneUpsample).
5. Press **Build**. The panel on the right shows the output's shape (3·size·size, channels) and the number of parameters.

### Cells per side (size) {#size}

How many cells there are along each side of each plane. 32 by default, at least 1. A plane has size × size cells, and 3·size·size tokens come out: 3,072 for 32, 192 for 8.

- More cells mean finer detail the triplane can remember, but a longer sequence. The attention in the Triplane transformer compares every token with every other one, so that part of the work grows with the square of the number of tokens: doubling size gives four times the tokens and 16 times the token pairs.
- 32 is what the real TripoSR uses. For experiments on this server, take 4 to 16.
- A [Triplane upsample](layer/TriplaneUpsample) later makes the planes twice as fine: 32 cells per side become 64.

### Token size (channels) {#channels}

How many numbers each cell holds. 1,024 by default, as in TripoSR, at least 1.

- This is the token's width, the one the transformer works with. If a [Triplane transformer](layer/TriplaneTransformer) comes next, the token size has to divide by its [norm groups](layer/TriplaneTransformer#groups) (32 by default).
- The layer has 3·size²·channels parameters, so their number grows in direct proportion to the token size.
- 32 to 128 is plenty for learning networks.

## Limits

- **An input is needed but not read.** Any shape will do. With no connection coming in, the build stops with the error "expects an input but has none".
- **Both settings are whole numbers of at least 1.** The build refuses a smaller value ("TriplaneTokens “…”: “Cells per side” must be at least 1, got 0"), and the editor offers the default value or 1.
- **There are always three planes, and they are square.** You cannot give the axes different numbers of cells.
- **One triplane for every example.** Each example of the batch gets the same copy. The triplane only becomes different for different pictures after the layer that reads the picture — the Triplane transformer.
- **Size.** It has 3·size²·channels parameters: 3,145,728 with the default settings, over three million for one layer. A network of more than 25 million parameters is neither trained nor run on this server; you can only build it and look at it.
- **There is nothing to train a 3-D network on here.** None of the datasets holds 3-D objects, and training in the editor only does classification, regression, reconstructing the input and diffusion. A network with a triplane builds, [runs once](train/run-once) on random inputs and [exports to PyTorch](train/export), so you can train it on your own machine.

## How it works

The layer keeps one learned tensor E of shape (3, C, s, s), where s is "Cells per side" and C is "Token size". These are the three planes in the order xy, xz, yz, each with C layers of features of size s × s.

> Token number p·s² + i·s + j is the vector E[p, :, i, j]: the features of the cell in row i and column j of plane p.

So all the cells of the xy plane come first, row by row, then all the cells of xz, then yz. The [Triplane upsample](layer/TriplaneUpsample) expects the same order when it lays the tokens back out into planes.

**Shapes, step by step.**

1. The input (B, …) can be anything. Only B, the batch size, is taken from it.
2. Every plane is unrolled into a row of cells: (3, C, s, s) → (3, s², C).
3. The planes are put one after another: (3·s², C).
4. Every example of the batch gets that very copy: (B, 3·s², C).

**Parameters.** 3·s²·C. That is 6,144 for s = 8 and C = 32, and 3,145,728 with TripoSR's settings (s = 32, C = 1,024).

**Starting values.** Every number of E is drawn at random from a normal distribution with mean 0 and standard deviation 1/√C. So every token starts out about 1 long: the sum of the squares of C numbers with a spread of 1/√C is close to C · 1/C = 1.

**Training.** The loss's gradient reaches every token from the layers further on, and adds up over all the examples of the batch, since they all use the same E. The optimizer moves the numbers of E against that gradient. No gradient goes back to the input: the output does not depend on it.

**What the editor does.**

- When building, it checks that a connection comes in and that both settings are at least 1. It does not check the input's shape.
- It works out the output's shape (3·s², C) and the number of parameters and shows them on the node and in the right panel.
- When exporting to PyTorch, the layer becomes the line `TriplaneTokens(planes=3, size=…, channels=…)`, and the class itself is copied into the model file from the editor's code.

```python
import math
import torch
import torch.nn as nn

class TriplaneTokens(nn.Module):
    def __init__(self, planes=3, size=32, channels=1024):
        super().__init__()
        self.embeddings = nn.Parameter(torch.randn(planes, channels, size, size) / math.sqrt(channels))

    def forward(self, x):
        c = self.embeddings.shape[1]
        tokens = self.embeddings.flatten(2).permute(0, 2, 1).reshape(-1, c)  # (3·s², C)
        return tokens.unsqueeze(0).expand(x.shape[0], -1, -1)                # (B, 3·s², C)
```

## Examples

### Simple example: an empty triplane {#example-simple}

A 3×64×64 picture comes in, but the layer does not read it. Out come 192 tokens of 32 numbers each: three planes of 8 × 8 = 64 cells. The output has "Any shape" on, since the network gives out a sequence of tokens, not class scores.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [3, 64, 64]}},
    {"id": "triplane", "type": "TriplaneTokens", "params": {"size": 8, "channels": 32}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["image", "triplane"], ["triplane", "out"]],
  "expect": {"params": 6144, "out": [192, 32], "shapes": {"triplane": [192, 32]}}
}
```

It has 3 · 8 · 8 · 32 = 6,144 parameters. Press "Run once": the network gets random pictures and shows the output's mean and spread. The mean comes out near 0 and the spread near 1/√32 ≈ 0.18: these are the triplane's starting numbers, and the picture has no effect on them at all. Set size to 16 and there are four times as many tokens, 768, and four times as many parameters.

### Advanced example: one scene in a triplane {#example-advanced}

This is how networks that remember one 3-D object entirely in a triplane are built. The input is 512 points (x, y, z) from the cube from −1 to 1. The triplane tokens take only the batch size from this input and hold the scene: three 16 × 16 planes of 32 numbers. A [Triplane upsample](layer/TriplaneUpsample) turns them into 32 × 32 planes with 16 features. A [Triplane sample](layer/TriplaneSample) with radius 1 finds 16 features for each point in each of the three planes, 48 in all. A small MLP — two Linear layers with a [SiLU](layer/SiLU) between them, applied to every point separately — gives 4 numbers per point. In TripoSR these 4 numbers are the density (how much matter fills the point) and the three parts of the colour.

```mlc-graph
{
  "nodes": [
    {"id": "points", "type": "Input", "params": {"shape": [512, 3], "name": "points"}},
    {"id": "triplane", "type": "TriplaneTokens", "params": {"size": 16, "channels": 32}},
    {"id": "planes", "type": "TriplaneUpsample", "params": {"out_channels": 16}},
    {"id": "sample", "type": "TriplaneSample", "params": {"radius": 1.0}},
    {"id": "mlp", "type": "Linear", "params": {"out_features": 64, "per_token": true}},
    {"id": "act", "type": "SiLU", "params": {}},
    {"id": "head", "type": "Linear", "params": {"out_features": 4, "per_token": true}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["points", "triplane"], ["triplane", "planes"], ["planes", "sample"], ["points", "sample"], ["sample", "mlp"], ["mlp", "act"], ["act", "head"], ["head", "out"]],
  "expect": {"params": 30036, "out": [512, 4], "shapes": {"triplane": [768, 32], "planes": [3, 16, 32, 32], "sample": [512, 48], "head": [512, 4]}}
}
```

It has 30,036 parameters, and 24,576 of them are the triplane itself (3 · 16 · 16 · 32). The scene lives in the planes; the MLP is small and shared by every point: 48 · 64 + 64 = 3,136 and 64 · 4 + 4 = 260 parameters. The order of the connections into the Triplane sample matters: the one from the planes comes first, the one from the points second. This network cannot be trained here: its output (512, 4) does not match its input, and there is nothing to compare it with — that takes photos of the object and rendering along rays, which the editor does not have. Export it to PyTorch and train it there on your own data.
