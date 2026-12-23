---
id: canvas/palette
title: The palette: layers and ready architectures
summary: The editor's left column: a library of ready networks, including mini versions of flagship models, and every layer by family, with search.
group: canvas
order: 10
keywords: palette, layers, layer search, library, architectures, templates, flagships, real size, mini version, палитра, слои, поиск слоя, библиотека, архитектуры, шаблоны, флагманы
---

## What it is

The palette is the column on the left of the screen. It holds two lists.

At the top are the **Architectures**: ready networks. Some are teaching templates such as an MLP or a small GPT. Others are small copies of well-known models: Qwen3, DeepSeek-V3, Llama 3, Stable Diffusion, Whisper and more. A click on a card opens that network as a new project.

Below are the **Layers**: every layer of the editor, sorted into families: "Input / output", "Dense", "Convolution", "Activation", "Attention" and so on. The search and your own layers are here too.

## Why you need it

- **To start from a ready network.** A template gives you a working network with fitting training settings right away. Changing it is easier than building everything from scratch.
- **To see how big models are built.** A flagship has a mini version you can run here and a real size you can build and take apart layer by layer.
- **To find the layer you need.** The search narrows a list of several dozen layers quickly, and the hint card explains what a layer does and when to take it.

If the layer you need is already on the canvas, it is simpler to copy it there ([layers on the canvas](canvas/nodes)). If you know the layer's name, you can skip the palette: right-click the canvas and choose "Add a layer here…".

## How to use it

### Architectures (architectures) {#architectures}

Each card is one network: an icon, a name and a short description. The full description shows in the tooltip.

1. Click a card, or reach it with Tab and press Enter.
2. If the open project has unsaved changes, the editor asks: "«…» has unsaved changes. Replace it anyway? (Save first to keep them.)"
3. The network opens as a new project with the template's name and description. A notice says: "New project from the «…» template."

The list has three parts:

- **Templates**: teaching networks. MLP, Simple CNN, ResNet, GPT (tiny), Your GPT (your text), a VAE and a diffusion model that draw digits, and an encoder with a growing network.
- **Flagship language models**: mini versions of Qwen3, Qwen3-MoE, DeepSeek-V3, Llama 3, Mistral, Mixtral, Gemma 3 and Phi-4. Each one trains here.
- **Flagships: images, 3D, sound, vision**: mini versions of ViT, CLIP, Stable Diffusion, DiT, FLUX.1, TripoSR and Whisper. Each one can run here with Run once (in the full version).

A flagship's card has two more buttons:

- **The real size**: a button with the real model's name and its parameter count, for example "Qwen3-8B · 8.2B". B stands for billions, M for millions. It opens the model at its real size, for inspection only.
- **HF**: a link to the model card on Hugging Face, in a new tab.

### Layers (layers) {#layers}

1. Find the layer in the list. Layers are sorted into families, and next to each family's name is how many layers it has.
2. Click the layer, and it appears on the canvas, in the part you are looking at. The new node is selected at once, and its settings open in the right panel.
3. Or drag the layer onto the canvas: it lands where you let go of the mouse button.
4. Point at a layer, and a card appears next to it: what the layer does, "Strengths", "When to take it".

**Search.** The "Search layers…" box above the list keeps only the matching layers. It looks at the layer's label, its type (for example `Conv2d`) and its family's inner key: `conv` finds every convolutional layer, `attention` the attention layers. If nothing matches, the list says "Nothing found". The search also filters My layers, but not the architectures.

**My layers.** This group sits above the families:

- "A layer of your own…" opens a window where you write an activation as a formula ([your own layer](window/formula));
- below it are your layers: formulas and saved blocks ([your own block](canvas/block)). A click puts a layer on the canvas, the pencil opens it for editing, the cross deletes it;
- "To a file" and "From a file…" save all your layers to a file and add layers from such a file ([my layers](window/my-layers)).

## Limits

- **An architecture replaces the project.** A template opens as a new project; it is not added to the current one. Save your work first so as not to lose it.
- **The real size is for inspection only.** You can build it, look at every layer and shape, and export the code. It cannot be trained or run here: the server works with networks of up to 25 million parameters. Its Run once, Train and Colab buttons are inactive, and the Train tooltip says: "Real size: too big to train here — the mini version trains".
- **The search knows the families by their inner keys.** A family's displayed name, such as "Convolution", will not work in the search. Search by a layer's name or by the key: `conv`, `pool`, `norm`, `attention`.
- **Clicks put new nodes close together.** Each next node lands a little to the right of and below the one before, and nodes may overlap. Drag them apart or press L ("Arrange neatly").
- **In the full version there is no palette without the server.** The layer list comes from the server. If the server does not answer, an error message appears above the list. The online version takes the list from the site's own files ([the online version](start/static-site)).

## How it works

**A template.** When you click a card, the editor fetches the architecture's graph and opens it as a new project:

- the nodes are laid out by themselves, and the connections keep the template's settings: in a language model, for example, the head reads the last token;
- training takes the template's epochs, learning rate, batch size and number of samples, plus the optimizer if the template sets one;
- the dataset changes only if the template needs its own: the flagships learn to predict the next token. Otherwise your choice stays. Your table and your text stay in the project;
- the canvas zoom is 80%.

After that, every node is an ordinary layer: you can move it, change its settings and delete it.

**The real size.** The model is built on PyTorch's "meta" device. In this mode every layer has its real shapes and parameter count, but no memory is set aside for the weights. That is why even DeepSeek-V3, with 671 billion parameters, builds without using memory. The notice gives the exact parameter count: "Real size: …, … parameters, built on the "meta" device — every layer and shape, no memory. Inspect it here; the mini version trains." The project's description gets a link to the model card.

**The order of layers.** Within a family, layers go in alphabetical order of their type, as the server sends them. A layer's family comes from its category; a layer with an unknown category goes to "Other".

**Where a layer lands.** On a click, the node is placed in the middle of the visible part of the canvas across, and a third of the way down. So that nodes do not land exactly on top of each other, it is moved right and down by 0, 22, 44 or 66 pixels, depending on how many nodes the canvas has; every four nodes the shift starts again. When snapping to the grid is on, the spot is rounded to the 22-pixel grid ([view](canvas/view)). A new node gets an id made of the layer's type and a number, for example `linear_3`.

## Examples

### Simple example: the MLP template {#example-simple}

1. In Architectures, click **MLP**: a classifier made of three dense layers.
2. The notice says: "New project from the «MLP» template." A ready network is on the canvas.
3. Press **Build**: the parameter count appears in the Result section.
4. Press **Train** in the full version, or **Train in Colab** in the online version.
5. Change something, for example the first [Linear](layer/Linear#out_features)'s "Out features", and press Build again: the parameter count changes.

### Advanced example: Llama 3, the mini version and the real size {#example-advanced}

How Llama 3 is built, and how the mini version differs from the real model:

1. Click the **Llama 3 (mini)** card in the "Flagship language models" group. The mini version opens, and the dataset becomes "Next token".
2. Press **Build** and look at the parameter count and the shapes on the nodes. This network can be trained.
3. Press the **Llama-3.1-8B · 8B** button on the card. If the mini version was changed and not saved, the editor asks whether it may replace it.
4. The real model opens. The notice gives its parameter count: 8,030,261,248.
5. Look at the shapes on the nodes: they are now the real model's sizes. The detailed node view also shows each node's key settings and parameter count ([view](canvas/view)).
6. Train and Colab are inactive here. In the full version the network can be exported to PyTorch code with the "Export .py" button ([export](train/export)).
