---
id: start/screen
title: How the screen is laid out
summary: The header with the project and the run buttons, the layer palette on the left, the canvas with the network in the middle, and the right panel with settings, training and results.
group: start
order: 30
keywords: screen, layout, interface, header, palette, canvas, right panel, inspector, windows, экран, интерфейс, шапка, палитра, холст, правая панель
kind: guide
---

## What is where

The editor's screen has four parts:

- **The header**: the strip at the top, with the project, saving, language, theme and the buttons that run the network.
- **The palette**: the column on the left, with ready architectures and every layer.
- **The canvas**: the middle, with the network drawn as nodes (boxes, one per layer) and the connections between them.
- **The right panel**: the column on the right, with the settings of the chosen layer or connection, training and results.

Work usually goes round in a circle. You take a layer from the palette, place and connect it on the canvas, set it up in the right panel and check it with the buttons in the header. When something is wrong, the editor shows it on the canvas.

## The header

The header, from left to right:

| Item | What it does |
|---|---|
| "ML Constructor" | the program's name |
| "Editor" and "Manual" | switch between the editor and this manual |
| The project's name | opens the Projects window: rename, save, open ([projects](canvas/projects)) |
| The save note | where the project is, for example "✓ saved in browser" or "● edited · autosaved" |
| "New" | a new, empty project |
| "Open" | the Projects window: recent projects and opening a file |
| "Save" | save the project (Ctrl+S) |
| "Clear" | take everything off the canvas; Ctrl+Z brings it back |
| Two arrows | undo (Ctrl+Z) and redo (Ctrl+Shift+Z) |
| EN / RU | the interface language ([view](canvas/view)) |
| Three theme buttons | light, as the system, dark ([view](canvas/view)) |
| "Growing network" | the [growing network](window/growing) window; full version only |
| "Hybrids" | the [Hybrids](window/hybrids) window: evolution picks the training settings; full version only |
| "GitHub" | online version only: a link to the full version |
| "Build" | work out every layer's shape and parameters ([build](train/build)) |
| "Run once" | run the network once on random inputs ([run once](train/run-once)); full version only |
| "Train" | train the network ([training](train/overview)); full version only |
| "Colab" | train the network in Google Colab ([Colab](train/colab)); in the online version this is the main button, called "Train in Colab" |

While the canvas has no node at all, Build, Run once, Train and Colab are inactive. During training the Train button shows the progress: "Training · NN%".

## The palette

The palette has two lists ([the palette](canvas/palette)):

- **Architectures**: ready networks. Templates (MLP, a simple CNN, ResNet, a tiny GPT and more) and small copies of well-known models: Qwen3, DeepSeek-V3, Llama 3, ViT, Stable Diffusion, Whisper and others. A click opens the architecture as a new project.
- **Layers**: every layer, by family: "Input / output", "Dense", "Convolution", "Activation" and so on. On top are the "Search layers…" box and the "My layers" group with your own layers ([my layers](window/my-layers), [your own block](canvas/block)).

A click on a layer puts it on the canvas, in the part you are looking at. You can also drag a layer onto the canvas: it lands where you let go of the mouse button. Point at a layer and a card appears next to it: what the layer does and when to use it.

## The canvas

The canvas is the work area with a grid of dots. On it you find:

- **Nodes**: the layers. Each node has its family's colour and icon, the layer's name, a line with its id (the node's name in the graph) and, at the bottom, the shape of its output, for example `1×28×28`. A node's input port is on top, its output port at the bottom.
- **Connections**: lines from one node's bottom port to another node's top port. A connection may carry a badge: it means the connection changes the shape of the data, for example flattens a picture into a vector ([connections](edge/connections)).
- **The view bar**: at the top right. Compact or detailed nodes, animations, snapping to the grid, the mini-map, "Fit to the screen", "Arrange neatly", the shortcuts and the zoom ([view](canvas/view)).
- **The mini-map**: under the view bar, when it is on. The whole graph, small.
- **The Problems panel**: at the bottom left. It appears when something is wrong in the network: what happened, why, and what to do, often with a one-click fix ([checking the network](check/diagnosis)).
- **The legend**: at the bottom right, the colours of the families on the canvas. During training it gives way to the step and the epoch.
- **Notices**: at the top in the middle, the editor's short messages.

You move the canvas by dragging an empty spot and zoom with the wheel. You select nodes with a click, move them by dragging, and the right mouse button opens a menu of actions ([layers on the canvas](canvas/nodes)). Drop a `.mlc.json` project file onto the canvas and it opens.

## The right panel

The right panel has three sections. Each folds up with a click on its heading.

**The top section** changes its heading and contents with what is chosen on the canvas:

| Chosen | Heading | Inside |
|---|---|---|
| nothing | "Inspector" | a short hint on how to start |
| one node | "Layer" | the layer's settings, a "?" button with this layer's manual topic, "What does this layer do?", "Switch off", "Duplicate", "Delete node" |
| several nodes | "2 layers", "5 layers"… | line up, wrap in a block, switch off, duplicate or delete them all at once |
| a connection | "Connection" | what shape arrives, what shape leaves and how the connection changes it ([connections](edge/connections)) |

**Training**: the data ("Dataset", the Data button), the schedule (epochs, optimizer, learning rate, batch size, samples), the checks and the checkpoints ([training](train/overview)). These settings are kept with the project.

**Result**: what Build, Run once and Train gave: the parameter count, the training curves, the accuracy, and after training the "Try it" and "Inside the model" blocks ([results](result/curves)).

## Windows

Some of the work happens in windows over the editor. Each window has a button that closes it, and a "?" by its title that opens the topic about that window. While the manual is open, the window is put aside with the editor and comes back when you return to the Editor tab. The Projects, Training data and Export · PyTorch windows and the cheat sheet also close with Esc.

- **Projects**: the project's name and description, saving, recent projects, opening a file ([projects](canvas/projects)).
- **Training data**: opens with the Data button. The dataset's rows, your table, a text or price candles ([the Data window](window/data), [candles](window/candles)).
- **Export · PyTorch**: the network's Python code; opens with the "Export .py" button, full version only ([export](train/export)).
- **A layer of your own**: an activation written as a formula ([your own layer](window/formula)).
- **Save as a layer**: a chain of layers saved as one block ([your own block](canvas/block)).
- **Keyboard and mouse**: the cheat sheet, opened with the ? key ([shortcuts](canvas/shortcuts)).
- **Growing network** and **Hybrids**: full version only ([growing network](window/growing), [hybrids](window/hybrids)).

## When the window is narrow

- When the browser window is 1360 pixels wide or less, the New, Open, Save, Clear, Growing network and Hybrids buttons keep only their icons. What a button does shows in its tooltip.
- When the window is 1180 pixels wide or less, the save note hides.
- The palette and the right panel keep their width, so on a narrow screen the canvas is what gets less room. "Fit to the screen" (F) and the mini-map help.
