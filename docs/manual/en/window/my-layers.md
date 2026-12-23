---
id: window/my-layers
title: My layers — your own library of layers
summary: The My layers group of the palette: your formula layers and saved blocks. Kept in the browser and with the project, moved as a file, put into the graph with one click.
group: window
order: 20
keywords: my layers, library, layer of your own, block, layers file, import, export, share, мои слои, библиотека, mlc-layers
---

## What it is

My layers is your own shelf in the palette on the left, above the built-in layers. It holds the layers you made yourself: formulas from [the formula editor](window/formula), and blocks — chains of layers saved from the graph as one layer ([a block of your own](canvas/block)).

A layer from the shelf goes into the graph with one click, like a built-in one. The shelf is kept in this browser and with the project, and as a file it moves to another computer or to another person.

## Why you need it

- **Not writing the same thing twice.** Keep a good activation or a proven set of layers once, then use it in any project.
- **Building a network from bigger parts.** A block of three or four layers goes in as one node, and the graph stays readable.
- **Sharing.** Send the file of My layers to a friend: they add your layers to theirs.

If you need a layer only once, there is no need to keep it: a [Formula](layer/Formula) node can go straight into the graph from the formula editor.

## How to use it

My layers is the topmost group of the palette; the number beside its title is how many layers it holds.

- **"A layer of your own…"** opens [the formula editor](window/formula) for a new layer.
- **Clicking a layer's row** puts it into the graph: a new, selected node appears on the visible part of the canvas. A formula layer becomes a [Formula](layer/Formula) node, a block becomes a [Repeat](layer/Repeat) node with the chain inside. Draw its connections yourself.
- **Hover over a row** to see its card: the name, the mark "One of My layers" or "One of My layers · a block", the formula and the description, and for a block "A block of N layers" with the chain itself, e.g. "Linear → MyNorm".
- **The pencil "Change"** opens the formula editor for a formula layer, and the sheet "Change the name and description" for a block.
- **The cross "Remove from My layers"** asks first: "Remove «…» from My layers? The networks that already use it keep it, but the list cannot get it back." The layer goes only if you answer OK.
- **The palette's search** ("Search layers…") filters My layers too: by name, formula and description.

The shelf fills two ways: "Save to My layers" in the formula editor, and "Save as a layer…" in the menu that a right click on a chosen chain of layers opens (see [a block of your own](canvas/block)). After saving, a message shows under the group, e.g. «Swish-β» is among My layers.

### To a file and From a file…

Two buttons sit under the list:

- **"To a file"** downloads `my-layers.mlc-layers.json` with all your layers: this browser's and the open project's. With none, it says "No layers of yours to save yet."
- **"From a file…"** adds the layers of such a file to yours. Afterwards a summary shows under the group, e.g. "Added 1 layer; 2 were already there. Left out: Broken (its formula cannot be read)".

## Limits

- **The browser keeps its shelf to itself.** Another browser, another computer or clearing the site's data means no layers from the browser. A project keeps only the layers saved or changed while it was open, and those that came with it. If the browser's storage is blocked or full, the shelf simply starts empty, and the project still has its own layers.
- **A node in the graph is a copy.** Changing or removing a layer on the shelf later leaves the nodes already placed as they were.
- **Removing asks, and it is for good.** After OK the cross takes the layer out of the browser and out of the project's list, and Ctrl+Z does not bring it back: the editor's undo is about the graph. The layer's nodes already in the graph stay as they were.
- **Only its own kind of file.** Not JSON: "This file is not a file of layers (not JSON)." Some other JSON: "This file is not a file of My layers." A file from a newer version of the app is refused: "This file comes from a newer version (format N): update the app to read it."
- **Layers that cannot be used are left out**, with the reason: "not a layer"; "its formula cannot be read"; "a layer this app does not have" — a block holding a layer this version lacks.
- **Layers from a file go into this browser's library.** They get into a project once you save or change them with that project open.

## How it works

**What is kept.** Each layer of yours is a record with a key, a name, a description and a family. A formula layer also has its formula and coefficients and, when set, its slope of its own, weights and output size. A block has a chain of layers with their settings instead of a formula.

**The key** comes from the name: Latin letters and digits in lower case, anything else a hyphen, at most 30 characters; with no Latin letters at all it is `layer`. A key already taken gets a tail: `-2`, `-3` and so on. So two layers with the same name never overwrite each other.

**Two places.**

- The browser's library: `localStorage`, under `mlc.myLayers`.
- The project's list: the field `layers` of the project file ([projects](canvas/projects)).

The palette shows both together, by key; when a key is in both places, the project's version wins. Opening a project also adds its layers to the browser's library, and saving from the editor puts a layer in both places at once.

**Into the graph.** A formula layer gives a Formula node its settings: the name, the formula, the coefficients, the slope of its own, the weights, the output size. A block gives a Repeat node with a single repeat: `{"repeat": 1, "name": …, "layers": […]}`. The node gets a copy and lives a life of its own from then on.

**The file** is plain JSON:

```json
{
 "format": "mlc-my-layers",
 "version": 1,
 "layers": [
  {"key": "swish", "name": "Swish-β", "description": "", "family": "activation", "parent": null,
   "formula": "x * sigmoid(b * x)", "coeffs": [{"name": "b", "value": 1, "trainable": true, "min": 0.1, "max": 5}]}
 ]
}
```

On reading, each layer is checked: a formula must read, a block must hold only layers the app has. A layer with the same key and exactly the same content as one on your shelf is not doubled — it counts as "already there". When its key is taken by a different layer, the new one gets a key of its own from its name.

## Examples

### Simple example: your activation in a new project {#example-simple}

1. Press "A layer of your own…", name the layer "Swish-β", tick "Learned" for the coefficient `b` and press "Save to My layers". The message «Swish-β» is among My layers appears under the group.
2. Start a new project. "Swish-β" is still on the shelf: the browser keeps it.
3. Build a network from an Input, two Linear layers and an Output. Click "Swish-β" and a node with that name appears on the canvas. Put it between the two Linear layers and draw the connections.

If you now change "Swish-β" on the shelf, the node in the graph stays as it is. To change its formula, open the editor from the node itself.

### Advanced example: the block "My pair" — keep it, move it, use it {#example-advanced}

Say you have a pair of layers that works well: a Linear with 12 outputs followed by your own normalization — a layer with weights from the starter "Your normalization (as LayerNorm)", named "MyNorm". You want it on another computer.

1. Select both nodes, right-click one of them and choose "Save as a layer…". Name the block "My pair" and press "Save". The block goes on the shelf, and with "Put it in the graph as one block…" ticked it also takes the chain's place in the graph.
2. Press "To a file": `my-layers.mlc-layers.json` downloads.
3. On the other computer press "From a file…" and pick that file: "Added 1 layer".
4. Click "My pair": a Repeat node with your chain goes into the graph.

A network with this block:

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [8]}},
    {"id": "pair", "type": "Repeat", "params": {"repeat": 1, "name": "My pair", "layers": [{"type": "Linear", "params": {"out_features": 12}}, {"type": "Formula", "params": {"name": "MyNorm", "formula": "(x - mean(x)) / sqrt(var(x) + 1e-5) * g + b", "coeffs": [], "weights": [{"name": "g", "shape": ["in"], "init": "ones", "trainable": true}, {"name": "b", "shape": ["in"], "init": "zeros", "trainable": true}]}}]}},
    {"id": "head", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "pair"], ["pair", "head"], ["head", "out"]],
  "train": {"dataset": "blobs"},
  "expect": {"params": 184, "out": [4], "shapes": {"pair": [12]}}
}
```

The block holds 132 parameters: the Linear has 8 · 12 + 12 = 108, and MyNorm has the vectors `g` and `b` of 12 numbers each, 24 in all. The last Linear adds 12 · 4 + 4 = 52, so the whole network has 184. On the other computer the block builds the same way, as long as every layer in the file reads.
