---
id: start/intro
title: What ML Constructor is
summary: A visual neural-network builder: you put the network together from layers on a canvas, and the editor works out shapes and parameters, trains it and gives it back as PyTorch code.
group: start
order: 10
keywords: overview, introduction, what it is, neural network builder, ML Constructor, обзор, введение, конструктор нейросетей, PyTorch, manual
kind: guide
---

## What it is

ML Constructor is an editor where you build a neural network with the mouse instead of writing code. A neural network is a program that learns from examples. It is shown an input and the right answer many times, and bit by bit it tunes its numbers to answer correctly. Those tuned numbers are called parameters, or weights.

A network is made of layers. A layer takes a set of numbers, does something with them and hands new numbers to the next layer. In the editor each layer is a box on the canvas, called a node. The lines between nodes are connections: the data travels along them from the network's input to its output. The result is a diagram, and that diagram is the model.

The editor keeps an eye on the diagram for you. After every change it works out what shape of data reaches each layer, that is, how many numbers there are and how they are laid out. It counts each layer's parameters and tells you what is wrong in the network. When the diagram is ready, you can train the network, see how it answers and take it away as a Python file for the PyTorch library.

## Why you need it

- **To understand how neural networks work.** Every layer shows its output shape and its parameter count. An error does not hide deep in code: the editor points at the layer where it happened, explains it in plain words and often offers a one-click fix.
- **To try ideas quickly.** Change a layer, its size or a connection, and you see at once whether the network builds and how much it grew. A small network can be trained right away to see how it does.
- **To skip boilerplate code.** A built network becomes a self-contained `model.py` file that needs only PyTorch ([export](train/export)).
- **To look inside big models.** The library has Qwen3, DeepSeek-V3, Llama 3, Stable Diffusion, ViT, Whisper and more. Each comes in a small version you can run here and in its real size, which you can build and inspect layer by layer ([the library](canvas/palette#architectures)).

## How it is put together

### The graph: layers and connections {#graph}

Every network starts with an [Input](layer/Input) node: it declares the shape of one example of the data. The network ends with an [Output](layer/Output) node: whatever reaches it is the network's answer. Between them stand layers from the palette: dense, convolutional, recurrent, attention, language-model blocks, generative, 3D and more. Layers are joined by [connections](edge/connections). The data flows along them one way, and loops are not allowed. Branches can split and be joined again with [Add](layer/Add) and [Concat](layer/Concat) layers.

### Shapes and parameters {#shapes}

Each layer takes data of a certain shape: a vector, a picture, a sequence. A shape is written as numbers joined by "×", for example `1×28×28`. The editor works it out for every layer by itself, starting from the Input's shape ([data shapes](start/shapes)). When a shape does not fit, a connection set to [Auto](edge/auto) adjusts the data itself: it flattens a picture into a vector, folds a sequence into one vector and so on. Whatever cannot be adjusted goes to the [Problems](check/diagnosis) panel, with an explanation and fixes.

### Training and results {#training}

Training is many small steps. At each step the network gets a pack of examples (a batch) and answers, and the error of its answers is boiled down to one number, the loss. Then the optimizer nudges every weight a little so that the loss gets smaller. One pass over all the training examples is called an epoch. More in [how training works](train/overview).

You can train on built-in datasets ([MNIST](data/mnist), [CIFAR-10](data/cifar10), synthetic tasks) or on your own: a [table](data/custom), a [text](data/text), [price candles](data/candles). After training you see [the loss and accuracy curves](result/curves). You can [try the model](result/try), for example by drawing a digit with the mouse, and see [what each layer sees](result/inside).

### Two versions: full and online {#versions}

**The full version** is a Python server (FastAPI and PyTorch) running on your computer, plus the editor page in the browser. The server builds the network, trains it on the processor or on a graphics card, and exports it.

**The online version** is a website with no server. It works out shapes, parameters, problems and fixes right in the browser, and trains networks only in Google Colab, on a Google graphics card in your account. How the two differ is told in [the online version and the full version](start/static-site).

## What else the editor does

- **Projects.** Your work is saved in the browser by itself and comes back after a page reload. A project can be saved, downloaded as a `.mlc.json` file and opened on another computer ([projects](canvas/projects)).
- **Your own layers.** You can write your own activation as a formula, with coefficients that learn along with the weights ([your own layer as a formula](window/formula)). A chain of layers that works well can be saved as one block ([your own block](canvas/block)).
- **Growing networks.** Networks that grow from the data itself: GNG, SOINN, ESOINN or evolution ([growing networks](grow/overview)).
- **Hybrids.** Evolution picks how to train the network: learning rate, batch size, optimizer, weight decay, Dropout rate ([the Hybrids window](window/hybrids)).
- **Two languages.** The whole interface is in English and in Russian, with the EN / RU switch in the header.

## Where to start

1. Build and train [your first network](start/first-network): it takes a few minutes.
2. See [how the screen is laid out](start/screen): the header, the palette, the canvas and the right panel.
3. Read about [data shapes](start/shapes): the main thing to understand to connect layers.
4. Open a ready network from [the architecture library](canvas/palette#architectures) and change it to suit you.

### How to use the manual {#manual}

- **The Manual tab** is in the header, next to Editor. On the left are the search and the contents by group. At the top of a topic are buttons that take you to its parts and links to its settings; at the bottom, the way to the previous and the next topic. The Back button returns you to where you came from. Meanwhile the editor waits as it was: the selection, an open window and unsaved changes stay, and the Editor button takes you back to them. While the manual is open, the editor's keys do nothing, except Ctrl+S: you can save the project from here too.
- **The "?" button** sits by fields, switches and headings. It opens the topic about that very thing, right at the spot. Ctrl+click on "?" opens the topic in a new browser tab.
- **"What does this layer do?"** is a button in the right panel for the chosen layer. It shows a short description and a "More in the manual" link.
- **"Open in the editor"** is a button by an example's network. It opens that network as a new project, together with its training settings. If the current project has unsaved changes, the editor asks first.

## Limits

- **Networks of up to 25 million parameters train.** A bigger network can be built, inspected and exported, but its Train and Colab buttons are inactive. That is why the flagships in the library come with mini versions.
- **Not every network that builds can be trained, here or through Colab.** What trains: classifiers (the answer is a score per class, or the next token), regression (the answer is a number), networks that rebuild their own input (an autoencoder and a VAE), and diffusion. For example, a network with several inputs trains here only if it is laid out as a diffusion model. The rest can be built, [run once](train/run-once) on random inputs and exported. The editor says in words why a network does not train.
- **The online version does not train in the browser.** For training it prepares a task file for Google Colab.
