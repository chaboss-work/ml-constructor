---
id: edge/connections
title: Connections between layers
summary: How to draw a connection between layers, how many inputs a layer takes, how branches, merges and ports work, and what flows along a connection.
group: edge
order: 10
keywords: connection, wire, edge, port, input, output, branch, merge, Add, Concat, connect, связь, провод, порт
---

## What it is

A connection is a wire from one layer's output to another layer's input. The data travels through the network along such wires: from the [Input](layer/Input), where it enters, to the [Output](layer/Output), where the network gives its answer.

Every node on the canvas has two ports. The **top** one is the input: connections come into it. The **bottom** one is the output: connections leave from it. A connection always runs from one node's bottom port into another's top port, and the data flows one way only — from the output to the input.

What flows along a connection is a set of numbers of a certain shape: a vector, a sequence, a picture. The wire shows the shape. Each connection also has a transform — a way to fit the shape to the next layer. By default it is [Auto](edge/auto).

## Why you need it

Connections set the order in which layers process the data. A network is a graph: the layers are its nodes, the connections its edges.

- **A chain.** Each layer hands its result to the next. Most simple networks are built like this.
- **Branching.** Any number of connections can leave one output: the same data goes into several layers at once. That way one picture can go into convolutions with different kernels at the same time.
- **Merging.** Branches are joined with merge layers: [Add](layer/Add) adds data of the same shape number by number, [Concat](layer/Concat) puts it side by side. Residual connections (ResNet, transformers) and multi-branch blocks (Inception) are built this way.
- **Several different inputs.** Some layers read several *different* things — the [cross-attention block](layer/CrossAttentionBlock), for example, takes tokens and a context. Such layers have named input ports.

## How to use it

### Draw a connection

There are two ways:

1. **Drag.** Press on a node's bottom port (its tooltip: "Drag to another layer to connect") and, holding the button, move to another node — onto the node itself or onto its top port. Let go, and the connection is made.
2. **Two clicks.** Click a bottom port, then another node's top port. While you choose, a hint at the top says: "Click another node's top port (input) to connect · click the canvas to cancel".

While you lead a connection over a node, the editor checks the shapes in advance and shows "Checking the shapes…", then "Fits as it is: …", "Adapts by itself: … → …", or why the layer will not take this data. If no way fits, the hint says: "Nothing fits here as it is — connect it, and Problems shows the fix." You can connect even then — [Problems](check/diagnosis) suggests what to change.

The editor refuses a connection when:

- a layer would lead into itself — "A layer cannot feed itself.";
- it would lead into an [Input](layer/Input) — "An Input takes no connection: it is where the data comes in.";
- the two layers are already connected — "These two are already connected.";
- a one-input layer already has its input — "… takes one input. To combine branches, use a merge layer (Add or Concat).";
- a layer with several input ports has them all taken — "… takes N inputs and has them all.";
- it would make a loop — "That would make a loop: the data has to flow one way."

### How many inputs a layer has

- **An ordinary layer** — one input. To feed several branches into it, first join them with an Add or a Concat.
- **Add and Concat** — any number of inputs, but at least two.
- **A layer with ports** — exactly as many inputs as it has ports. Which connection goes into which port the editor tells **by the order in which the connections were drawn**: the first goes into the first port, the second into the second. The wire shows the port's name.
- **[Input](layer/Input)** — none: nothing flows into it.

### Select, set up, delete

- **Clicking a wire** selects the connection and opens the Connection panel on the right: the shapes at the connection's two ends, the Transform field and the "Delete connection" button. Transforms are covered in [Auto](edge/auto), ["Direct"](edge/none), ["Flatten to a vector"](edge/flatten) and the sections after them.
- **Hovering** shows a tooltip: where the connection runs from and to, its transform and the shapes before and after — "… — click to set up".
- **Delete** removes the selected connection (or node).
- **Right-clicking a wire** opens a menu: "Insert a layer here…" and "Delete the connection". Inserting puts a new layer in the middle: the old connection is replaced by two new ones on Auto, and the new connection into the old target takes the old one's place among its inputs. If a transform was set on the old connection, it is dropped.

### What the wire shows

- **The shape** of the data that reaches the next layer, for example `8×14×14`.
- **The transform's label**, if it does something, for example `flatten` or `→ 2×8×8`. A label Auto chose is in italics. For layers with ports the port's name stands next to it.
- **The colour.** A wire with a problem is red, one with a warning yellow.

If the network does not fit together somewhere, the shapes and labels stay on every wire up to that place. They show where the shape went wrong: for example, that a sequence was folded into another picture than you expected.

In the canvas's compact view the labels show only on wires with a transform and on highlighted ones — selected, or under the pointer.

## Limits

- **One way only.** Loops are not allowed: data flows from the Input to the Output, and a layer cannot wait for its own output. If there is a loop anyway (in a project file, say), Problems shows "The connections go round in a circle".
- **One input for an ordinary layer.** Several connections into such a layer are the problem "Several connections go into a layer that takes one", with the advice to connect the branches into an Add or a Concat.
- **A layer with no input.** A layer nothing leads into is the problem "This layer has no input": connect the layer before it. Without an input the shapes of every layer after it are unknown too.
- **Merges need two branches.** An Add or a Concat with one branch is the problem "Add / Concat needs at least two branches".
- **Ports go by the order of connections.** If not all ports are connected, or too many connections are, the problem is "This layer needs a different number of inputs", with the hint "Connect them in this order: … (the first connection feeds “…”)." A mixed-up order may still build if the shapes fit — but the inputs swap roles. To change the order, delete the connections and draw them again in the order you need.
- **Training with several Inputs.** A network with several input nodes trains here only as a diffusion model. Other such networks can be built, [run once](train/run-once) on random inputs and [exported](train/export).
- **The online version.** On the site without a server, connections, shapes and hints are checked right in the browser, by the same rules. Export to PyTorch needs the full version with a server — see [the online and the full version](start/static-site).

## How it works

**What goes to the server.** The graph is sent as a list of nodes and a list of connections. Each connection is a pair "from, to":

```json
{"edges": [["in", "c3"], ["in", "c5"], ["c3", "cat"], ["c5", "cat"]]}
```

The order in that list is the order in which the connections were drawn, and it matters: it sets the order of the inputs of merges and of layers with ports. Connections with a transform you chose are also written into the `edge_settings` list; connections on Auto are left out of it.

**Building.** The editor puts the layers in an order where each comes after every layer it gets data from, and goes through them in turn. For each connection it takes the previous layer's output shape, applies the connection's transform and checks that the next layer takes the result. That is how it knows the shape on every wire. Whenever you change something, the check runs again — a moment after you stop editing.

**The PyTorch model.** Merges work like this: Add adds its inputs, Concat joins them along its axis — `torch.cat(inputs, dim=axis + 1)`, where the "+ 1" skips the batch axis (the pack of examples the network processes in one training step). If a connection's transform needs a module, the module gets a name: the letter `e`, its number among such connections, and the two nodes' names. In the exported file:

```python
self.e0_pool__fc = nn.Flatten()
# ...
h['fc'] = self.n_fc(self.e0_pool__fc(h['pool']))
```

A connection without a module simply passes the value on: `h['act'] = self.n_act(h['cat'])`.

## Examples

### Simple example: two branches and a Concat {#example-simple}

A digit picture goes into two convolutions at once: one with a 3 kernel, one with a 5 kernel. Both find 8 kinds of features, but look at areas of different sizes. [Concat](layer/Concat) along axis 0 — the channel axis — puts their maps side by side: 16 maps of 28×28. That is the idea of an Inception block.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "c3", "type": "Conv2d", "params": {"out_channels": 8, "kernel_size": 3, "padding": 1}},
    {"id": "c5", "type": "Conv2d", "params": {"out_channels": 8, "kernel_size": 5, "padding": 2}},
    {"id": "cat", "type": "Concat", "params": {"dim": 0}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "pool", "type": "MaxPool2d", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "c3"], ["in", "c5"], ["c3", "cat"], ["c5", "cat"], ["cat", "act"], ["act", "pool"], ["pool", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "epochs": 3},
  "expect": {"params": 31658, "out": [10], "shapes": {"in": [1, 28, 28], "c3": [8, 28, 28], "c5": [8, 28, 28], "cat": [16, 28, 28], "pool": [16, 14, 14]}}
}
```

Two connections leave the bottom port of `in` — that is branching. Two enter the top port of `cat` — that is merging. Both branches give 8×28×28: the paddings of 1 and 2 are chosen so the convolutions do not shrink the picture; otherwise the maps would not fit side by side. `c3` has 80 parameters (8 · 3 · 3 + 8), `c5` 208 (8 · 5 · 5 + 8) and Linear 31,370: 31,658 in all. The connection `pool → fc`, on Auto, flattens 16×14×14 into a vector.

### Advanced example: a layer with named inputs {#example-advanced}

The [cross-attention block](layer/CrossAttentionBlock) reads two different sequences: the tokens "ask", the context "answers". This is how, for example, a speech recogniser's decoder looks at the sound. The block has two input ports — `tokens` and `context` — and the editor tells which is which by the order of the connections.

```mlc-graph
{
  "nodes": [
    {"id": "tok", "type": "Input", "params": {"shape": [8, 32], "name": "tokens"}},
    {"id": "ctx", "type": "Input", "params": {"shape": [20, 16], "name": "context"}},
    {"id": "xa", "type": "CrossAttentionBlock", "params": {"heads": 4}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["tok", "xa"], ["ctx", "xa"], ["xa", "out"]],
  "expect": {"params": 3264, "out": [8, 32], "shapes": {"tok": [8, 32], "ctx": [20, 16], "xa": [8, 32]}}
}
```

The connection `tok → xa` was drawn first and goes into the `tokens` port; `ctx → xa` was second and goes into `context`. The wires show the port names. The tokens are 8 steps of 32 numbers, the context 20 steps of 16. The block's output has the tokens' shape: 8×32. Parameters: 3,264 — the normalization 64, the queries from the tokens 1,056 (32 · 32 + 32), the keys and the values from the context 544 each (16 · 32 + 32), the output projection 1,056.

Draw the connections in the opposite order and the network still builds, since both sequences suit both ports. But the roles swap: the context does the asking, and the output takes the context's shape. The editor will not notice — the order of connections matters, and keeping it right is up to you.

This network cannot be trained here: with several Inputs, training supports diffusion models only. It can be [built](train/build), run once and exported.
