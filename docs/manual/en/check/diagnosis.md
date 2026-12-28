---
id: check/diagnosis
title: Problems and fixes
summary: The Problems panel on the canvas: what keeps the network from building or training, why, and how to fix it in one click. It also has warnings that the network may not be built the way you meant.
group: check
order: 10
keywords: problems, error, warning, fix, diagnosis, check, Ctrl+Z, проблемы, ошибка, предупреждение, исправление
---

## What it is

Problems is a panel in the bottom left corner of the canvas. The editor checks the network by itself after every edit and lists there everything it finds:

- **Problems** (a red icon) — what keeps the network from building or training: shapes that do not meet, a layer with no input, data that does not fit the Input.
- **Warnings** (a yellow icon) — the network builds, but seems not to be built the way you meant: two Linear layers in a row, for example. The kinds of warnings are listed in [Suggestions](check/suggestions).

Each entry has a title, a message saying what exactly is wrong and where, an explanation under "Why?", advice after "What to do:" and, when there are any, buttons that fix it in one click.

## Why you need it

To find mistakes before training and fix them without making sense of PyTorch's messages. The check runs by itself while you build: a problem shows at once and where it arises — on a layer or on a connection.

The fix buttons can be trusted: the editor tries each one on a copy of the network first and shows only those that really remove the problem.

## How to use it

1. **Build the network as usual.** As soon as you stop editing for a moment, the editor checks the network again. If all is well, the panel is not shown.
2. **Look at the panel's header.** It says how many problems and warnings there are, for example "1 problem" or "2 warnings". Clicking the header collapses and expands the panel. The first three entries show; "Show all N" opens the rest.
3. **Find the place.** A layer with a problem has a "!" mark on the canvas: red for a problem, yellow for a warning. A wire with a problem is red or yellow too. The "Show" button in an entry (or a click on the entry itself) selects that layer or connection and brings the canvas to it. If a connection is at fault, the Connection panel opens on the right at once.
4. **Read the explanation.** "Why?" unfolds where the problem comes from. The terms in the explanation and in the advice can be clicked — the entry then shows what they mean.
5. **Fix it.** Click a fix button: the change is made at once, and a "✓" with the button's label shows at the top of the panel for a few seconds. If you do not like the result, press Ctrl+Z — the whole fix is undone in one step.

If you pressed Build and the network did not build, a line like "… — see Problems on the canvas, with fixes." shows on the right, and the panel opens on that problem.

#### Common problems

| Title | When it shows |
|---|---|
| "The connection's transform does not fit" | the connection is set to a transform that does not take this data, or gives what the next layer will not take |
| "Nothing can adapt this connection by itself" | [Auto](edge/auto) found no transform that fits |
| "The branches cannot be combined" | the branches' shapes do not suit [Add](layer/Add) or [Concat](layer/Concat) |
| "The data does not fit this layer" | the data has the right form but the wrong size: for example, a picture's side does not split into whole patches |
| "Two settings do not divide evenly" | for example, a size does not divide by the number of attention heads |
| "This layer has no input" | no connection leads into the layer |
| "Several connections go into a layer that takes one" | the branches are not joined by a merge layer |
| "The connections go round in a circle" | the connections make a loop |
| "The data does not fit the Input" | the chosen dataset needs another Input shape: [MNIST](data/mnist), for example, needs 1×28×28 |

## Limits

- **At most four buttons.** First come the fixes that leave no problem in the network at all, then those that remove this problem but leave others. If there is nothing better, a button may carry the note " — then this layer still has one problem to fix": the layer will need another fix. If no fitting change is found at all, there are no buttons — the "What to do:" advice remains.
- **Some buttons cannot be tried in advance.** These are the editor's own actions, such as "Open Data" or "Open the formula editor". They come last.
- **Warnings get safe buttons only:** after them the warning is gone and no problem appears.
- **Warnings wait.** While the network has no Input, its connections go round in a circle, or it has more than one end, no warnings show — that has to be sorted out first.
- **No problems is no promise of success.** The check finds what keeps the network from building or training, and a few common slips. Whether the network learns your data well, it cannot know.
- **If the network has changed** and a button is out of date, instead of the fix you get "The graph has changed since — the check runs again."

## How it works

**The check.** After every edit (with a short delay, so as not to check at every keystroke) the editor sends the network to be checked: to the server or, in the online version, to the engine right in the browser. The check goes through the network the way a build does: it orders the layers, works out the shape on every connection, picks [Auto](edge/auto) transforms, and checks that the chosen data fits. Every error found gets a code (for example `pinned_transform`), and by the code a title, an explanation and advice.

**The fixes.** For each error the editor gathers possible changes: set a setting, insert a layer, pick a connection transform, remove an extra connection. If the shape went wrong before the layer that could not take it, a transform on a connection further up is offered too. It tries each change on a copy of the network and checks it again. If the problem is still there, the change is dropped. The rest are sorted: first those after which the network has no problem at all.

**Applying.** A button carries a list of changes. The editor applies them to the canvas as one step of history — which is why Ctrl+Z undoes a fix as a whole — and runs the check again straight away.

## Examples

### Simple example: a warning and an "Insert a ReLU" button {#example-simple}

Two [Linear](layer/Linear) layers in a row, with nothing between them. The network builds and even trains, but two Linear layers without a non-linearity between them work as one: the extra layer adds nothing.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [20]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 32}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "blobs"},
  "expect": {"params": 771, "out": [3], "shapes": {"in": [20], "fc1": [32]}}
}
```

Open the example. The panel shows the warning "Two Linear layers in a row" with the message "“fc1” feeds “fc2” directly: two Linear layers in a row act as one". The wire `fc1 → fc2` is yellow, and `fc2` has a yellow "!".

Click "Insert a ReLU between “fc1” and “fc2”". A [ReLU](layer/ReLU) goes in between, the warning disappears, and "✓ Insert a ReLU between “fc1” and “fc2”" flashes at the top of the panel. There are still 771 parameters: 672 in `fc1` (20 · 32 + 32), 99 in `fc2` (32 · 3 + 3), and ReLU has none of its own. Ctrl+Z takes the ReLU out again.

### Advanced example: a set connection breaks and is mended {#example-advanced}

The network from ["Direct"](edge/none): the connection `in → fc1` is set to Direct, so it changes nothing. While the Input is a vector of 20 numbers, all works. Let us break the network on purpose and see what Problems suggests.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [20]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 32}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]],
  "edge_settings": [{"source": "in", "target": "fc1", "transform": "none", "params": {}}],
  "train": {"dataset": "blobs"},
  "expect": {"params": 771, "out": [3], "shapes": {"in": [20], "fc1": [32]}}
}
```

1. **Break it.** Open the example, select `in` and type three numbers into its Shape field: 1, 28, 28. The Input now gives a picture the size of an MNIST digit.
2. **Read.** A moment later the panel shows the problem "The connection's transform does not fit". The message begins: "the connection in → fc1 is set to “Direct — no change”, which gives 1×28×28, but fc1 (Linear) cannot take that…". The wire `in → fc1` is red, and `fc1` has a red "!". "Why?" explains: a transform was chosen for the connection by hand, and the data comes out of it in a form the next layer does not take.
3. **Choose a fix.** The first two buttons are "Set the connection in → fc1 back to Auto" and "Set the connection in → fc1 to “Flatten to a vector”". Both flatten the picture into a vector. The difference is who decides: with the first it is Auto, which may decide otherwise after later edits; with the second it is you, and the choice stays.
4. **Click the second.** The problem disappears, and the wire shows `flatten` in upright type — your choice. The Linear `fc1` gets much bigger: each of its 32 outputs now looks at every number of the picture.
5. **Undo.** Ctrl+Z sets the connection back to Direct, and the problem comes back.

That is the very reason the connection was set: on Auto the picture would have been flattened silently and `fc1` would have grown without a word. With Direct, the editor stopped and asked.
