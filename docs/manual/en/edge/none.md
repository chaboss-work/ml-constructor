---
id: edge/none
title: Direct — no change
summary: A connection transform that passes the data on exactly as it is and never adapts the shape by itself: any mismatch becomes an error instead of a silent fix.
group: edge
order: 30
keywords: direct, none, no change, no transform, residual, skip connection, connection, напрямую, без изменений
---

## What it is

"Direct — no change" is a connection transform that does nothing: the data leaves exactly as it came. The shape is the same at both ends of the connection, there is no module on it and no weights. On the wire it has no label of its own — you see only the shape of the data.

[Auto](edge/auto) picks the very same thing when the shapes already fit. There is one difference: a connection set to Direct never adapts by itself. If the shapes stop fitting, it does not fix them — it reports an error.

## Why you need it

- **No silent fixes.** Auto does its best to make the network build: it flattens a picture into a vector, folds a vector into a picture, and at the input of an [Add](layer/Add) may even add a [learnable projection](edge/project) — new weights you never asked for. If the shapes are meant to match, Direct turns any mismatch into a clear error in Problems.
- **An honest residual connection.** In transformers and residual networks a block's input is added to its output. The point of such a connection is to pass the input on unchanged. Direct on both inputs of the Add makes sure it does.
- **Checking yourself.** Setting Direct checks that the data reaches a layer in exactly the shape you expect.

When you do not need it: in an ordinary chain of layers Auto changes nothing anyway while the shapes fit — the list shows it as "Auto (recommended) — now: no change needed". Set Direct where a fix would be a mistake.

## How to use it

1. Click a wire. The Connection panel opens on the right.
2. In the Transform field, choose "Direct — no change". If the next layer does not take the data as it is, the entry is marked "— does not fit here" and cannot be chosen; its tooltip tells why.
3. The transform has no settings. The top of the panel shows two identical shapes, for example `20` and `20`.

To let the editor choose again, pick "Auto (recommended)".

## Limits

- **The shapes must fit.** If a mismatch appears later — say you changed the layer before the connection — the build stops. Problems shows "The connection's transform does not fit", explained like "the connection in → fc1 is set to “Direct — no change”, which gives …, but fc1 (Linear) cannot take that", with a button that sets the connection back to Auto. If other transforms fit, buttons for them appear too.
- **On an Add, set every input.** For an Add, the model shape is that of the first branch with a set transform. If only one branch is set to Direct, Auto fits the others to it — with a learnable projection if need be. You get an error instead of a fix only if every input of the Add is set to Direct.
- **No flattening before a Concat.** In front of a [Concat](layer/Concat), Auto flattens inputs with two or more axes into vectors when they cannot be joined otherwise. With Direct the inputs go as they are, and Concat joins them along its [axis](layer/Concat#dim): then the inputs must have the same number of axes and the same sizes on every axis but the one they are joined along.
- **It adds nothing.** No modules, no weights. It really is just a wire.

## How it works

**Building.** The connection gives out the shape it got and asks the next layer whether it takes it. If yes, no module is needed. If not, that is an error; the connection tries nothing else.

**What goes to the server.** A connection set to Direct is written into the `edge_settings` list:

```json
{"source": "in", "target": "fc1", "transform": "none", "params": {}}
```

Connections on Auto are left out of that list altogether: their choice is made afresh at every build. So even when Auto also passes the data straight through right now, a network with a set connection and one with a connection on Auto behave differently after your next edit.

**PyTorch export.** The connection has no module, and in `forward` one node's output is simply handed to the next:

```python
h['fc1'] = self.n_fc1(h['in'])
```

## Examples

### Simple example: a connection that will not adapt {#example-simple}

A small network for vector data: a vector of 20 numbers, a hidden [Linear](layer/Linear) with 32 outputs and a head for 3 classes. The connection `in → fc1` is set to Direct.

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

A vector of 20 numbers arrives along the connection and the same vector leaves it. `fc1` has 672 parameters (20 · 32 + 32) and `fc2` 99 (32 · 3 + 3): 771 in all.

While the Input is a vector, Direct is no different from Auto. The difference shows when you make the Input a picture. On Auto the connection would silently flatten the picture into a vector, and `fc1` would grow many times over. With Direct the build stops, and Problems shows "The connection's transform does not fit" and offers to set the connection back to Auto or to pick a transform that fits. The choice is yours. This scenario is walked through step by step in ["Problems and fixes"](check/diagnosis#example-advanced).

### Advanced example: an honest residual connection in a transformer {#example-advanced}

Each example is a sequence of 16 tokens of 32 numbers. A transformer-style block: [LayerNorm](layer/LayerNorm), widening to 64 numbers at every step, [GELU](layer/GELU), and narrowing back to 32. The residual connection `tokens → add` adds the block's input to its output. Both connections into the [Add](layer/Add) are set to Direct, and a third set connection, `add → drop`, averages the steps into one vector.

```mlc-graph
{
  "nodes": [
    {"id": "tokens", "type": "Input", "params": {"shape": [16, 32]}},
    {"id": "ln", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "up", "type": "Linear", "params": {"out_features": 64, "per_token": true}},
    {"id": "act", "type": "GELU", "params": {}},
    {"id": "down", "type": "Linear", "params": {"out_features": 32, "per_token": true}},
    {"id": "add", "type": "Add", "params": {}},
    {"id": "drop", "type": "Dropout", "params": {"p": 0.1}},
    {"id": "head", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["tokens", "ln"], ["ln", "up"], ["up", "act"], ["act", "down"], ["down", "add"], ["tokens", "add"], ["add", "drop"], ["drop", "head"], ["head", "out"]],
  "edge_settings": [
    {"source": "down", "target": "add", "transform": "none", "params": {}},
    {"source": "tokens", "target": "add", "transform": "none", "params": {}},
    {"source": "add", "target": "drop", "transform": "seq_pool", "params": {"mode": "mean"}}
  ],
  "train": {"dataset": "blobs"},
  "expect": {"params": 4388, "out": [4], "shapes": {"tokens": [16, 32], "up": [16, 64], "down": [16, 32], "add": [16, 32], "drop": [32]}}
}
```

16×32 arrives along both connections into the Add and leaves them unchanged; the Add gives 16×32 too. LayerNorm has 64 parameters, `up` 2,112 (32 · 64 + 64), `down` 2,080 (64 · 32 + 32) and the head 132 (32 · 4 + 4): 4,388 in all.

Now suppose you change the number of outputs of `down`. With Direct on both inputs of the Add, the build stops with the problem "The branches cannot be combined", and you see at once that the block no longer gives back the width of its input. Had the connections been on Auto, the editor would silently have put a learnable projection on one of them. The network would build, but the residual connection would no longer pass the input on unchanged — which is its whole point. Set Direct on only one connection, and the projection simply moves to the other.
