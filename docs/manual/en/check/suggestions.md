---
id: check/suggestions
title: Suggestions
summary: The editor's advice on what to improve in a network: warnings with fix buttons, hints while you drag a connection, and the Smart adapter.
group: check
order: 20
keywords: suggestions, warning, hint, advice, smart adapter, dropout, Linear, Softmax, подсказки, предупреждение, умный адаптер
---

## What it is

Suggestions are the editor's advice on what is worth changing in a network, before any training. They come in three kinds:

- **Warnings** in the [Problems](check/diagnosis) panel (a yellow icon). The network builds, but it seems to have a slip: too strong a dropout, a bottleneck, a useless layer. Most warnings come with buttons that fix them in one click.
- **Hints while you drag a connection.** As you lead a connection over a layer, the editor says whether the shapes will fit and what the connection will do.
- **The Smart adapter.** An offer to insert a Flatten layer. It shows only when a build error arrives without its explanation in Problems.

## Why you need it

Warnings catch what does not stop the network from building but does hamper training, or bloats the network for nothing. Such slips are hard to see: the network learns, only worse than it could. Hints while dragging save time: you see what a connection will do before you let go of it.

## How to use it

Nothing needs switching on: suggestions appear by themselves. A warning works like a problem in the Problems panel: "Show" finds the place on the canvas, "Why?" explains, a button fixes it, and Ctrl+Z undoes the fix.

#### The kinds of warnings

| Title | When it shows | Buttons |
|---|---|---|
| "A very high dropout" | a [Dropout](layer/Dropout) has p of 0.7 or more; a dropout setting on other layers is checked the same way | for Dropout — "Set p to 0.5" and "Set p to 0.2" |
| "A very narrow layer in the middle" | in a classification task a hidden [Linear](layer/Linear) gives out fewer than 8 numbers and fewer than there are classes, and another Linear follows it | "Set out_features to 64" and a second one, with twice the number of classes (but at least 16) |
| "Two Linear layers in a row" | a Linear feeds another Linear directly: for the first it is the only next layer, for the second the only input | "Insert a ReLU between “…” and “…”" |
| "A branch leads nowhere" | the result of some layers never reaches the Output | "Remove the unused node (…)" or "Remove the unused branch (…)" |
| "Layers come after the Output" | the Output is not at the end of the network | "Move the Output to the end (after “…”)", "Remove the … after the Output" |
| "Softmax just before the Output" | in a classification task a [Softmax](layer/Softmax) stands right before the Output | "Remove “…”" |
| "There is no Output node" | the network ends without an Output | "Add an Output after “…”" |
| "An unusual learning rate" | the [learning rate](train/lr) is above 0.1 (for optimizers whose usual rate is itself 0.1 or more — above ten times the usual) or below 0.00001 | "Set the learning rate to …" — the usual one for the chosen optimizer |
| "The batch is bigger than the data" | the [batch size](train/batch) is bigger than the number of training rows (except with [Rprop](opt/rprop) and [L-BFGS](opt/lbfgs): they need all the rows) | "Use batches of …" — the number of training rows, but no more than 64 |
| "Rprop or L-BFGS with small batches" | Rprop or L-BFGS is chosen, and the batch size is smaller than the number of training rows | "Use one batch of all … rows" (with at most 4,096 rows) and "Switch to Adam (learning rate 0.001)" |
| "L-BFGS with Dropout" | L-BFGS is chosen, and the network has a [Dropout](layer/Dropout) with p above 0 or a layer whose dropout setting is above 0 | "Turn the dropout off in “…”" and "Switch to Adam (learning rate 0.001)" |
| "One expert per token does not teach the router" | an [MoE](layer/MoE) has "Experts per token" at 1 with the weights renormalized, on the canvas or inside a [Repeat](layer/Repeat) block | "Turn renormalization off" and, with more than one expert, "Send each token to 2 experts" |
| "The inputs seem to be in the wrong order" | the shapes of a several-input layer fit, but by the names of the nodes and the layers the connections come from they belong to other inputs: an Input named "tokens" goes into the "context" input of a [CrossAttentionBlock](layer/CrossAttentionBlock), for example | "Reconnect its inputs in this order: …" |

The [Formula](layer/Formula) layer has warnings of its own, about the formula itself. Their button is "Open the formula editor".

#### Hints while you drag a connection

Lead a connection from a layer's bottom port to another layer. Over the layer under the pointer a hint appears:

- **At once** — the reason, if the two cannot be connected at all, such as "These two are already connected." (all such cases are listed in [Connections](edge/connections)).
- **"Checking the shapes…"** — while the editor checks the shapes.
- **"Fits as it is: …"** — the data suits the layer unchanged; after the colon is its shape.
- **"Adapts by itself: … → …"** — [Auto](edge/auto) will pick a transform; you see which, and the shape it gives.
- **A reason, or "Nothing fits here as it is — connect it, and Problems shows the fix."** — the layer will not take this data. You can connect anyway: the fixes appear in the Problems panel.
- **"Drop it to connect"** — the check could not be made; you can connect.

#### The Smart adapter

If you pressed Build and the error arrived without its explanation in Problems (which happens with an older version of the server), the editor asks the server for an adapter. A Smart adapter block shows on the right: an explanation like "Linear expects a 1-D input, but receives … — Flatten collapses it to a …-feature vector" and an "Insert Flatten" button. A click puts a [Flatten](layer/Flatten) layer on that connection and builds the network again.

## Limits

- **Warnings do not know what you mean.** They are rules, not understanding. If a slip is on purpose — two Linear layers in a row, say, to replace one big layer with two small ones — you may ignore the warning: it does not stop training.
- **"A very narrow layer" is for classification only:** the classes are what tells that the layer is too narrow.
- **Warnings wait.** While the network has no Input, its connections go round in a circle, or it has more than one end, no warnings show.
- **Warnings get safe buttons only:** the editor keeps just those after which the warning is gone and no problem appears.
- **The Smart adapter knows only Flatten**, and only for a connection into a one-input layer. With the current server, build errors are explained in the Problems panel, and it is the panel that offers fixes.

## How it works

**Warnings.** At every check of the network the editor also runs a set of rules over it. Each rule looks at the layer types, the connections between them, their settings and the training settings: for example, "a Linear whose only next layer is also a Linear, which has no other inputs". For each button the editor applies the change to a copy of the network and checks the copy again. The button stays only if the warning is gone and no problem has appeared.

**Hints while dragging.** When a connection reaches a layer, the editor takes the network together with this would-be connection and asks what can be done with it. It is the same request the Connection panel uses for its list of transforms. The hint shows what Auto would pick.

**The Smart adapter.** The server goes through the errors that point at a connection and, for each, tries to flatten the arriving data into a vector. If the layer takes that vector, the result is an offer to insert a Flatten.

## Examples

### Simple example: a dropout that stops learning {#example-simple}

A [Dropout](layer/Dropout) with p = 0.9 zeroes, on average, nine numbers out of ten at every training step. The network builds, but learns next to nothing.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [20]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 64}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "drop", "type": "Dropout", "params": {"p": 0.9}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "act"], ["act", "drop"], ["drop", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "blobs"},
  "expect": {"params": 1539, "out": [3], "shapes": {"in": [20], "fc1": [64], "drop": [64]}}
}
```

Open the example. The Problems panel shows the warning "A very high dropout": "“drop” drops 90% of its numbers at every training step". The advice: "Use 0.1–0.5." The buttons are "Set p to 0.5" and "Set p to 0.2". Click either, and the warning is gone.

1,539 parameters: 1,344 in `fc1` (20 · 64 + 64) and 195 in `fc2` (64 · 3 + 3). Dropout has no parameters, and p does not change their count — it only changes how training goes.

### Advanced example: two warnings in one network {#example-advanced}

An [MNIST](data/mnist) digit classifier: the picture is flattened into a vector, a hidden Linear squeezes it to 4 numbers, a second Linear gives 10 scores, and a [Softmax](layer/Softmax) stands at the end. The network builds and trains, but it has two slips at once.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 4}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 10}},
    {"id": "sm", "type": "Softmax", "params": {}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "sm"], ["sm", "out"]],
  "train": {"dataset": "mnist", "epochs": 3},
  "expect": {"params": 3190, "out": [10], "shapes": {"in": [1, 28, 28], "fc1": [4], "fc2": [10]}}
}
```

The connection `in → fc1`, on Auto, flattens the picture into a vector. `fc1` has 3,140 parameters (784 · 4 + 4) and `fc2` 50 (4 · 10 + 10): 3,190 in all. The panel's header says "2 warnings":

1. **"A very narrow layer in the middle".** "“fc1” squeezes everything into 4 numbers, fewer than the 10 classes the network must tell apart". Everything the network knows about a digit has to pass through these 4 numbers. The buttons: "Set out_features to 64" and "Set out_features to 20". The second follows the rule "twice the number of classes, but at least 16".
2. **"Softmax just before the Output".** "“sm” turns the class scores into probabilities, and training does it again inside its loss". The double work slows training down. The button "Remove “sm”" takes the Softmax out and connects `fc2` straight to the Output.

Fix both, and for a few seconds the panel shows "No problems". Each fix is a step of its own: Ctrl+Z undoes them one at a time, the last first.
