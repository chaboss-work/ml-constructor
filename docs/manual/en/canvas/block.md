---
id: canvas/block
title: Your own block: a chain of layers as one layer
summary: How to keep a chosen chain of layers among My layers under a name of your own, and then put it in with one click as one block.
group: canvas
order: 30
keywords: own block, custom block, save as a layer, my layers, chain of layers, block, Repeat, layer library, layers file, свой блок, сохранить как слой, мои слои, цепочка слоёв
---

## What it is

**Your own block** is a chain of layers you saved under a name of your own, for example "Linear → ReLU" or "Linear → LayerNorm → GELU". The block goes into the My layers group of the palette. From there you can put it on the canvas with one click, in this project and in any other.

On the canvas your block is one [Repeat](layer/Repeat) node with your name, holding the saved chain.

## Why you need it

- **No building the same thing again.** A combination of layers that works only has to be built once.
- **Reading a big network in large pieces.** Instead of three or four nodes, the canvas has one, with a clear name.
- **Sharing what you found.** All your layers can be saved to a file and added from the file in another browser.

If you only want to fold a chain into one node in this project, without keeping it among My layers, "Wrap in a Repeat block" (Ctrl+G) is enough.

## How to use it

1. On the canvas, select layers that run one after another: Shift+click each one, or Shift+drag a box around them ([layers on the canvas](canvas/nodes)).
2. Right-click one of them and choose "Save as a layer…". If the item is inactive, point at it: the tooltip says what is in the way (see Limits).
3. In the "Save as a layer" window fill in the fields and press **Save**. The line "The chain: …" shows which layers go into the block.

The block appears among My layers, with the notice: "«…» is among My layers: one click puts it in as one block." Point at it in the palette: the card shows "A block of N layers", the chain and the description.

**What you can do with your block in the palette:**

- a click puts the block on the canvas. It comes in as one node, with "Repeat ×N" = 1;
- the pencil changes its name and description;
- the cross deletes the block from My layers.

To run the chain several times in a row, select the block's node and change "Repeat ×N" in the right panel. The inner layers are shown and set there too ([Repeat](layer/Repeat#repeat)).

### Name (name) {#name}

What the block is called among My layers and on the canvas. For example `MLP-64` or "My MLP". Without a name the Save button is inactive.

The name becomes the block node's name: the canvas shows "name", and with "Repeat ×N" above 1, "name ×N".

### Description (description) {#description}

An optional note: what the block does and where it fits. The description shows in the block's card when you point at it in the palette, and the "Search layers…" box finds it.

### Put it in the graph as one block (replace) {#replace}

The switch "Put it in the graph as one block, in place of the chosen layers". It is there only when you save a new block, and it is on by default.

- **On:** the chosen layers on the canvas are replaced at once by one block node. The connections that went into the first layer and out of the last one move to the block. The network computes the same thing, and the parameter count does not change.
- **Off:** the canvas stays as it was, and the block only goes into My layers.

The replacement is one step of the history: Ctrl+Z brings back the separate layers, and the block stays among My layers.

## Limits

Only a straight chain can be saved, by the same rules as "Wrap in a Repeat block". Otherwise the menu item is inactive, and its tooltip says why:

- **It cannot hold** an Input, an Output, merges ([Add](layer/Add), [Concat](layer/Concat)) or other Repeat blocks: "… cannot go inside a block (no inputs, outputs, merges or blocks there)."
- **Switched-off layers** must be switched on first: "… is switched off — switch it on first."
- **No branches:** "The layers must run in one line, each feeding the next."
- **From outside**, only one connection may come into the chain, and only into the first layer; only the last layer may send its output outside.
- **Connections inside** must be on Auto: "A connection inside has a transform of its own; a block joins its layers directly."

Also:

- **The layers and their settings are kept, but not the weights.** A block from My layers always learns from scratch.
- **The pencil changes only the name and the description.** To change the chain, build it again and save it under a new name.
- **Blocks on the canvas are not tied to My layers.** Editing or deleting a block in the palette does not change the nodes already on the canvas. And the other way round: editing the layers inside a node does not change the saved block.
- **Deleting is immediate, with no question.** The cross takes the block out of this browser's My layers and out of the open project. Ctrl+Z does not bring it back.
- **"Defaults" resets the name too.** The Defaults button of a block node puts "Repeat ×N" back to 2 and clears the name on the node. The inner layers stay.
- **My layers live in this browser and in the project.** Another browser does not have them until you open a project that has them there, or add them from a file.

## How it works

**What is kept.** The name, the description, and the list of layers in order: each layer's type and all its settings. The block is written in two places: among this browser's My layers and into the open project. That is why a project saved to a file carries its blocks with it ([projects](canvas/projects)). When you open a project, its blocks are added to the browser's My layers too.

**The node on the canvas.** A click on the block in the palette puts a [Repeat](layer/Repeat) node with your name, the saved chain and "Repeat ×N" = 1. It is an ordinary Repeat block: you can connect it, repeat it, switch it off, copy it. The connection into the block works as the connection into its first layer: on [Auto](edge/auto) it picks the shape for the whole chain by itself.

**The inner key.** Each layer of yours gets a key made of the Latin letters and digits of its name, for example `mlp-64`. If the name has no Latin letters or digits, the key is `layer`. If that key is already taken, `-2`, `-3` and so on is added. The key tells apart layers with the same name.

**The My layers file.** The "To a file" button under My layers saves all your layers, formulas and blocks, to the file `my-layers.mlc-layers.json`. "From a file…" adds the layers from such a file:

- a layer that is already there exactly as it is is not doubled. The notice says, for example: "Added 2 layers; 1 was already there.";
- a layer with the same key but different contents is added under a new key;
- a block with a layer this app does not have is left out: "Left out: … (a layer this app does not have)";
- a file from a newer version of the app is not read: "This file comes from a newer version (format N): update the app to read it."

About your formula layers: [your own layer](window/formula) and [my layers](window/my-layers).

## Examples

### Simple example: the hidden layer of the first network {#example-simple}

Take the network from [the first network](start/first-network): Input → Linear with 64 outputs → ReLU → Linear with 10 outputs → Output.

1. Click the first Linear, then Shift+click the ReLU: both are selected.
2. Right-click one of them, "Save as a layer…".
3. The name is `MLP-64`, the description "a hidden layer of 64 with ReLU". The line below shows "The chain: Linear → ReLU". Leave the "Put it in the graph as one block…" switch on.
4. Press **Save**. Instead of two nodes, the canvas now has one: "MLP-64".

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "hidden", "type": "Repeat", "params": {"repeat": 1, "name": "MLP-64", "layers": [
      {"type": "Linear", "params": {"out_features": 64}},
      {"type": "ReLU", "params": {}}
    ]}},
    {"id": "scores", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["image", "hidden"], ["hidden", "scores"], ["scores", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 50890, "out": [10], "shapes": {"image": [1, 28, 28], "hidden": [64], "scores": [10]}}
}
```

5. Press **Build**: still 50,890 parameters, and the block's shape is `64`. The same network, just shorter on the canvas.
6. Press **New**. In the palette, under My layers, click "MLP-64": the block lands on the empty canvas with one click.

### Advanced example: a three-layer block, repeated three times {#example-advanced}

The block "Linear with 32 outputs → [LayerNorm](layer/LayerNorm) → [GELU](layer/GELU)" is a common combination in modern networks. Let us save it and stack three such blocks.

1. Start a new project. Place an Input with the shape `20`, and under it, with "Insert a layer after…", a Linear with "Out features" 32, a LayerNorm and a GELU. Pick each layer in the list with a click: searching for `layernorm` puts "Adaptive LayerNorm" first in the list, and Enter would take it.
2. Draw a box around these three layers (Shift+drag on the canvas), right-click one of them, "Save as a layer…".
3. The name is `Dense-32`, the description "Linear 32 + LayerNorm + GELU". Press **Save**: the canvas has one "Dense-32" node.
4. Select it and set "Repeat ×N" to 3 in the right panel. The node becomes "Dense-32 ×3".
5. After the block, add a Linear with "Out features" 5 and an Output.

```mlc-graph
{
  "nodes": [
    {"id": "x", "type": "Input", "params": {"shape": [20]}},
    {"id": "body", "type": "Repeat", "params": {"repeat": 3, "name": "Dense-32", "layers": [
      {"type": "Linear", "params": {"out_features": 32}},
      {"type": "LayerNorm", "params": {}},
      {"type": "GELU", "params": {}}
    ]}},
    {"id": "head", "type": "Linear", "params": {"out_features": 5}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["x", "body"], ["body", "head"], ["head", "out"]],
  "train": {"dataset": "blobs"},
  "expect": {"params": 3141, "out": [5], "shapes": {"x": [20], "body": [32], "head": [5]}}
}
```

6. Press **Build**: 3,141 parameters. In the first repeat the Linear reads 20 numbers: 20 · 32 + 32 = 672, plus 64 in the LayerNorm, 736 in all. In the second and the third it reads 32 numbers: 32 · 32 + 32 = 1,056, with the LayerNorm 1,120. The block: 736 + 1,120 + 1,120 = 2,976. The last Linear: 32 · 5 + 5 = 165.
7. Press "To a file" under My layers: the browser downloads `my-layers.mlc-layers.json` with all your layers, for example "MLP-64" from the simple example and "Dense-32". In another browser, "From a file…" adds them to My layers.
