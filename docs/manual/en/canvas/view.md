---
id: canvas/view
title: The canvas view: nodes, theme, language, mini-map
summary: Compact and detailed nodes, zoom, Fit and Arrange, the mini-map, finding a layer on the canvas, snapping to the grid, animations, the theme and the language.
group: canvas
order: 40
keywords: view, detailed nodes, compact nodes, zoom, mini-map, fit, arrange, find on the canvas, snap to grid, animations, theme, dark theme, language, вид, подробные ноды, масштаб, мини-карта, тема, язык
---

## What it is

Settings for how the canvas and the editor itself look. They do not change the network, only how you see it.

Almost all of them are on the **view bar** in the top right corner of the canvas:

| Button | What it does |
|---|---|
| Two node view buttons | "Compact nodes: the layer and its output shape" or "Detailed nodes: key settings, parameter counts, the shape on every wire" |
| Animations | turns the motion on the canvas on and off |
| Snap to the grid | nodes land on the grid's cells, or anywhere |
| "The mini-map" | shows or hides the whole graph in miniature |
| "Fit the graph to the screen (F)" | picks the zoom so that the whole graph is visible |
| "Arrange the graph neatly (L)" | sets the nodes out in even rows |
| "Keyboard shortcuts (?)" | opens the cheat sheet |
| A percentage | the current zoom |

The theme and the language are in the header, on the right: three theme buttons ("Light theme", "As the system: light or dark", "Dark theme") and the EN / RU language switch.

## Why you need it

- **The compact view** shows how the whole network is built, without extra numbers.
- **The detailed view** is for checking the network: how many parameters each layer has, what its settings are, and what shape goes along each connection.
- **Fit, Arrange, the mini-map and the search** keep you from getting lost in a big network.
- **The theme and the animations** are there for your eyes and your computer.

## How to use it

**The node view.**

- **Compact** (the default): a node shows the layer's type, its id and its output shape. A connection shows its shape only if it reshapes the data, or when you point at the connection or one of its nodes, or select the connection.
- **Detailed**: after the id come the key settings, for example `ch 16 · k 3 · s 1 · pad 0` on a Conv2d (channels, kernel, stride, padding). The footer has the layer's parameter count: `448`, `4.6K` (thousands), `1.2M` (millions). Every connection shows its shape.

**Zoom.** The mouse wheel zooms the canvas in and out around the pointer, the + and − keys around the middle of the screen. The zoom goes from 30 to 250%. Dragging the empty canvas moves it.

**Fit to the screen**: the button, the F key, or "Fit to the screen" in the canvas menu. The zoom is picked so that the whole graph fits with a small margin, but no larger than 120%.

**Arrange neatly**: the button, the L key, or "Arrange neatly" in the canvas menu. The nodes line up in rows from top to bottom, in the order the data flows; each row is centred. The graph stays in the same corner of the canvas. Ctrl+Z undoes it.

**The mini-map** sits in the corner of the canvas when there is at least one node. It shows the whole graph and a frame around the visible part. Click it or drag across it to look there.

**Find a layer on the canvas**: Ctrl+F or /. A "Find a layer: its name or kind…" box appears.

- Type part of an id or a type, for example `conv`. The counter shows how many nodes were found, for example `1 / 3`. The first match is selected, and the canvas moves to it.
- Enter goes to the next match, Shift+Enter to the previous one. The arrows next to the counter do the same.
- Esc or the cross closes the search.

**Snap to the grid** (on by default). The nodes you place and move land on the cells of a 22-pixel grid. Turn it off to place nodes anywhere.

**Animations** (on by default). On the connections under the pointer you can see the data moving, which shows where it goes. Fit and Arrange move the canvas and the nodes smoothly, and during training a wave runs through the nodes. Turn the animations off if they distract you or the computer is slow: everything then happens at once.

**The theme.** Light, dark, or "as the system" (the default): the editor then follows the system's setting.

**The language.** EN or RU in the header. The first time, the editor picks Russian if the browser's languages include Russian, and English otherwise. The language changes at once, without reloading the page. The labels of the layers, datasets and architectures, and the texts of problems and hints come in the new language. Your own names and descriptions are not translated.

## Limits

- **The browser remembers the view, not the project.** The theme, the language, the node view, the animations, snapping and the mini-map are kept in this browser. In another browser or on another computer everything is at its default. The zoom and the position of the canvas, on the other hand, are saved in the project.
- **Find on the canvas looks at the id, the type and the layer's label.** It does not see a name you gave a block or an input. It does not find layers inside Repeat blocks either, only the block itself.
- **Fit does not zoom out below 30%.** A very big graph may not fit whole. Use the mini-map then.
- **The motion on the connections is not always shown.** It shows only on connections under the pointer or selected, not during training, and not in graphs with more than 150 connections.
- **The system's "reduce motion" setting** wins over the button: with it, Fit and Arrange happen at once, and the training wave stands still.
- **A narrow window.** In a window narrower than 1360 pixels, the New, Open, Save, Clear, Growing network and Hybrids buttons show only their icons. Narrower than 1180 pixels, the save status disappears ([the editor's screen](start/screen)).

## How it works

**Shapes and parameters on the nodes** appear by themselves: after every edit, with a short delay, the editor checks the network in the background and writes the result on the nodes. You do not need to press Build for that. If the network does not fit together somewhere, the shapes are shown up to the error.

**A node's colour and icon** depend on the layer's family, as in the palette. In the bottom right corner of the canvas is a legend: up to 10 families that the network has. During training it gives way to "forward pass", "backward pass (gradients)" and the step and epoch numbers.

**Where the choice is kept.** In the browser's storage, under the keys `mlc.theme`, `mlc.lang`, `mlc.view`, `mlc.motion`, `mlc.snap` and `mlc.minimap`. If the browser forbids storage, the choice lasts until the page is reloaded.

**Smoothness.** Fit takes about 0.2 seconds, Arrange about 0.3 seconds. A theme change recolours the screen smoothly. With the animations off, everything happens instantly.

## Examples

### Simple example: how much each layer weighs {#example-simple}

The convolutional network from [data shapes](start/shapes).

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

1. Press "Open in the editor" under the diagram.
2. On the view bar, turn on the detailed nodes.
3. The conv node shows `conv · ch 16 · k 3 · s 1 · pad 0` and the parameter count `160`, the scores node `27.1K`. Almost all of the network's 27,210 parameters are in the last Linear: it reads 16 · 13 · 13 = 2,704 numbers.
4. Every connection shows its shape: between conv and act, for example, `16×26×26`.

### Advanced example: finding your way in a bigger network {#example-advanced}

A convolutional network for [CIFAR-10](data/cifar10) in three stages: a convolution, a ReLU, halving the picture.

```mlc-graph
{
  "nodes": [
    {"id": "img", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "c1", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "r1", "type": "ReLU", "params": {}},
    {"id": "p1", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "c2", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "r2", "type": "ReLU", "params": {}},
    {"id": "p2", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "c3", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "r3", "type": "ReLU", "params": {}},
    {"id": "p3", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["img", "c1"], ["c1", "r1"], ["r1", "p1"], ["p1", "c2"], ["c2", "r2"], ["r2", "p2"], ["p2", "c3"], ["c3", "r3"], ["r3", "p3"], ["p3", "fc"], ["fc", "out"]],
  "train": {"dataset": "cifar10"},
  "expect": {"params": 33834, "out": [10], "shapes": {"img": [3, 32, 32], "c1": [16, 32, 32], "p1": [16, 16, 16], "c2": [32, 16, 16], "p2": [32, 8, 8], "c3": [64, 8, 8], "p3": [64, 4, 4], "fc": [10]}}
}
```

1. Open the network in the editor and press F: all 12 nodes fit on the screen.
2. Press Ctrl+F and type `conv`. The counter shows `1 / 3`, and c1 is selected. Enter: c2, Enter again: c3. Each time the canvas moves to the node found. Esc closes the search.
3. Turn on the detailed nodes. The convolutions have `448`, `4.6K` and `18.5K` parameters: 3 · 16 · 9 + 16 = 448, 16 · 32 · 9 + 32 = 4,640, 32 · 64 · 9 + 64 = 18,496. The fc node has `10.3K`: 64 · 4 · 4 = 1,024 numbers to 10 outputs, 10,250 parameters. 33,834 in all.
4. Zoom in on the fc node with the wheel. The mini-map shows with its frame where you are; click its top part to go back to the input.
5. Drag a few nodes aside and press L: the graph lines up in an even column again. Ctrl+Z puts the nodes back where they were.
