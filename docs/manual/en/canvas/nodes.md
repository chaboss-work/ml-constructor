---
id: canvas/nodes
title: Layers on the canvas
summary: How to add a layer to the canvas, connect layers, select and move them, switch one off, copy, duplicate and delete them.
group: canvas
order: 20
keywords: node, layer on the canvas, connect, connection, port, select, box, move, switch off, duplicate, copy, paste, delete, нода, узел, соединить, выделить, выключить, дублировать, удалить
---

## What it is

Each layer of the network stands on the canvas as a separate **node**: a card with its family's icon. The connections between nodes show where the data goes: from top to bottom, from one layer's output to another layer's input.

A node shows:

- **the title**: the layer's type, for example Linear. An Input with a name shows "Input · name", a Repeat block shows its name or "Block ×N";
- **the line under the title**: the node's id, for example `linear_2`. In the detailed node view it also has the key settings ([view](canvas/view));
- **the footer**: the shape of the data the layer sends on, for example `1×28×28`. A switched-off layer shows "off", the Output shows the result during and after training, and the detailed view shows the parameter count;
- **a red "!" dot** if something is wrong with this layer. The details are in the Problems panel ([checking the network](check/diagnosis));
- **the ports**: the input is the circle at the top, the output the circle at the bottom.

## Why you need it

Nodes and connections are what the network is made of: what stands on the canvas, wired the way it is wired, is what gets built, trained and exported. All the editing happens here: add a layer, move it, rewire it, take it out for a while, copy a piece that works.

## How to use it

**Add a layer.**

- Click a layer in the palette, or drag it onto the canvas ([the palette](canvas/palette)).
- Right-click an empty spot on the canvas and choose "Add a layer here…": the layer lands where you clicked.
- Right-click a node and choose "Insert a layer after…". The new layer lands under it, gets its output and takes over its old connections: if the node fed another layer, the new layer ends up between them.
- Right-click a connection and choose "Insert a layer here…": the layer lands in the middle of the connection.

In the last three cases a list opens with a "Find a layer…" search. Type part of a name: the list shows up to 12 matching layers, and Enter takes the first one. Input is only in the canvas menu.

**Connect two layers.** Drag from one node's bottom port to another node. While you drag, the nodes give hints:

- "Fits as it is": the shapes match;
- "Adapts by itself: …": the connection reshapes the data by itself, for example flattens an image into a vector ([Auto](edge/auto));
- "Nothing fits here as it is — connect it, and Problems shows the fix."

You can also do it without dragging: click the bottom port, then another node's top port. A click on the empty canvas cancels. What a connection does to the data's shape and how to set it up is in [connections](edge/connections).

**Select.**

- A click on a node selects it, and its settings open in the right panel.
- Shift+click or Ctrl+click adds a node to the selection or takes it out.
- Shift+drag on the empty canvas draws a box around nodes. Ctrl+Shift+drag adds the boxed nodes to the ones already selected.
- Ctrl+A selects every node, Esc clears the selection.

When several nodes are selected, the right panel shows "N layers": the "Line up" buttons (edges in a line, in a column or in a row, evenly spaced), "Together" ("Wrap in a block", "Switch off", "Duplicate") and "Delete N layers".

**Move.** Drag a node with the mouse: every selected node moves with it. The arrow keys move the selected nodes by one grid cell, with Shift by 1 pixel. Dragging the empty canvas moves the whole canvas, and the mouse wheel zooms.

**Switch a layer off.** "Switch off" in the node's menu, in the right panel, or Ctrl+B. A switched-off layer stays on the canvas marked "off", but the network is built without it: its input passes straight through. That is a handy way to check whether a layer is needed, without deleting it or rewiring anything. Ctrl+B again switches the layer back on.

**Copy, cut, paste.** Ctrl+C, Ctrl+X, Ctrl+V, or the menu items. The selected nodes are copied with the connections between them. A paste puts the copy a little to the right and down, and each next paste goes further. "Paste here" in the canvas menu puts the copy where you clicked. What you copied can also be pasted into the editor in another tab.

**Duplicate.** Ctrl+D or "Duplicate": a copy of the selected nodes, with the connections between them, appears next to them and is selected at once.

**Delete.** Delete, Backspace, "Delete" in the menu, or "Delete node" in the right panel. The node goes together with all its connections. If a connection is selected, Delete removes only the connection.

**A layer's settings.** In the right panel: "Settings", "Options" and "Advanced". The "Defaults" button puts every setting of the layer back to its default; its connections stay.

Ctrl+Z undoes any edit ([keyboard shortcuts](canvas/shortcuts)).

## Limits

- **No connection goes into an Input.** It is where the data comes into the network.
- **Most layers take one input.** Trying to connect a second one gives "… takes one input. To combine branches, use a merge layer (Add or Concat)." The merges [Add](layer/Add) and [Concat](layer/Concat) take any number of inputs. A layer with several named inputs takes as many as it has ports.
- **There are no loops.** The editor will not draw a connection that would send data back: "That would make a loop: the data has to flow one way." A layer cannot connect to itself, and the same pair cannot be connected twice.
- **Not everything can be switched off.** Inputs and outputs stay on. A layer can be switched off only if exactly one connection goes into it.
- **Only the editor's nodes are pasted.** Ctrl+V pastes nodes copied in the editor, in this tab or another one. At most 500 nodes come over from another tab at a time.
- **New nodes get their id by themselves:** the layer's type in small letters and a number, for example `relu_4`. A pasted copy keeps its old id if it is free, and gets a new one otherwise.

## How it works

**Shapes on the nodes.** After every edit, with a short delay, the editor works out the shapes of the whole network again and writes them on the nodes. If the network does not fit together somewhere, the shapes are shown up to that point, and the node with the error gets a "!".

**A switched-off layer.** Before building, training and sending to Colab, the editor takes the switched-off layers out of the graph and connects their input to whatever they fed. The order of the next layer's inputs does not change. In the project file the switched-off layer stays, marked `"disabled": true` ([projects](canvas/projects)).

**Where "Insert a layer after…" puts the layer.** If the node already has a next node below it, with enough room in between, the new layer goes in the middle. Otherwise it goes one row lower, 112 pixels down.

**A copy.** "Duplicate" moves the copy 44 pixels to the right and down. An ordinary paste moves each next copy 44 pixels further than the one before. The nodes go to the clipboard as text, which is why they can move to another tab.

**Undo.** Every edit is a step of the history: dragging nodes is one step, typing in a field is one step after a 0.4-second pause. More in [keyboard shortcuts](canvas/shortcuts).

## Examples

### Simple example: a four-node network with the mouse {#example-simple}

A network that sorts points of 8 numbers into 4 classes.

```mlc-graph
{
  "nodes": [
    {"id": "x", "type": "Input", "params": {"shape": [8]}},
    {"id": "hidden", "type": "Linear", "params": {"out_features": 16}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "scores", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["x", "hidden"], ["hidden", "act"], ["act", "scores"], ["scores", "out"]],
  "train": {"dataset": "blobs"},
  "expect": {"params": 212, "out": [4], "shapes": {"x": [8], "hidden": [16], "act": [16], "scores": [4]}}
}
```

1. Drag **Input** from the palette onto the canvas. In the right panel, in the "Shape" field, type `8`.
2. Right-click the empty spot under the Input, choose "Add a layer here…", type `linear`, press Enter. Set "Out features" to 16.
3. Drag from the Input's bottom port to the Linear node. The connection appears, and the Linear shows the shape `16`.
4. Right-click the Linear, "Insert a layer after…", type `relu` and click ReLU in the list.
5. In the same way add a second Linear after the ReLU, with "Out features" 4, and an Output after it.
6. Press **Build**: 212 parameters. The first Linear has 8 · 16 + 16 = 144, the second 16 · 4 + 4 = 68.

The "Gaussian blobs" dataset fits any input shape, and it has as many classes as the network has outputs ([Gaussian blobs](data/blobs)).

### Advanced example: a skip branch and switching a layer off {#example-advanced}

A skip (residual) connection, as in ResNet: the branch's input is added to its output.

```mlc-graph
{
  "nodes": [
    {"id": "x", "type": "Input", "params": {"shape": [16]}},
    {"id": "a", "type": "Linear", "params": {"out_features": 16}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "b", "type": "Linear", "params": {"out_features": 16}},
    {"id": "sum", "type": "Add", "params": {}},
    {"id": "head", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["x", "a"], ["a", "act"], ["act", "b"], ["b", "sum"], ["x", "sum"], ["sum", "head"], ["head", "out"]],
  "train": {"dataset": "blobs"},
  "expect": {"params": 612, "out": [4], "shapes": {"x": [16], "a": [16], "act": [16], "b": [16], "sum": [16], "head": [4]}}
}
```

1. Place an Input with the shape `16`, and under it, with "Insert a layer after…", a Linear with "Out features" 16 and a ReLU.
2. Select that Linear and press Ctrl+D: its copy appears next to it, without connections. Drag the copy under the ReLU and draw a connection to it from the ReLU.
3. Right-click the copy, "Insert a layer after…", type `add` and click **Add** in the list.
4. Drag a connection from the Input's bottom port to the Add node. The Add now has two inputs: the branch's output and the input itself.
5. After the Add, add a Linear with "Out features" 4 and an Output. Press L to arrange the graph neatly.
6. Press **Build**: 612 parameters. The two Linear layers in the branch have 16 · 16 + 16 = 272 each, the last one 16 · 4 + 4 = 68.
7. Select the Linear copy (it is `b` in the diagram above) and press Ctrl+B. The node becomes "off". Press Build again: 340 parameters. The network is built without that node, and the ReLU goes straight into the Add. Ctrl+B again brings the layer back.
