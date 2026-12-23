---
id: edge/seq_pool
title: Sequence → one vector
summary: A connection transform that brings an L×F sequence down to one vector of F numbers: it keeps the last or the first step, or the mean or the maximum over the steps.
group: edge
order: 60
keywords: sequence, last step, first step, mean, max, pooling, connection, transform, последовательность, последний шаг
---

## What it is

A sequence is data split into steps: the words of a sentence, a sensor's readings over time, the rows of a picture. Its shape is written L×F: L steps, with F numbers — features — at each step. [LSTM](layer/LSTM), [GRU](layer/GRU) and [RNN](layer/RNN) with "Return sequence" on, [TransformerEncoderLayer](layer/TransformerEncoderLayer) and the attention layers all give out such data.

"Sequence → one vector" is a connection transform that makes one vector of F numbers out of an L×F sequence. It can keep the last step, the first step, the mean over all the steps or the maximum over all the steps. The transform has no weights.

On the wire it is labelled by the chosen mode: `last step`, `first step`, `mean` or `max`.

## Why you need it

- **One answer for the whole sequence.** A classifier needs one vector per example: "a good review or a bad one", "which gesture is it". The connection brings the steps down to one vector and hands it to [Linear](layer/Linear).
- **A transformer in a classifier.** [TransformerEncoderLayer](layer/TransformerEncoderLayer) always gives out a sequence as long as the one it got. To get one answer out of it, the steps have to be pooled.
- **Choosing what to keep of the steps.** A recurrent layer with ["Return sequence"](layer/LSTM#return_sequence) off gives only its last step. Switch that setting on and put `mean` or `max` on the connection, and the network leans on all the steps at once.

When you do not need it:

- **The recurrent layer already gives a vector.** If "Return sequence" is off for LSTM, GRU or RNN (the default), there is nothing to pool.
- **You need an answer at every step.** A language model, for instance, guesses the next token after every position. Then the steps must not be pooled: switch on Linear's ["Every position"](layer/Linear#per_token) and Output's ["Every position"](layer/Output#per_token).
- **You need every number of every step.** Take ["Flatten to a vector"](edge/flatten): it gives L · F numbers and keeps the order of the steps.

## How to use it

1. Click a wire that carries an L×F sequence. The Connection panel opens on the right.
2. In the Transform field, choose "Sequence → one vector". The entry is in the list only when a sequence arrives along the connection.
3. Under the description four quick-pick buttons appear — `last`, `mean`, `max`, `first` — and the Keep field.
4. The top of the panel shows what came in and what goes out, for example `12×32` and `32`.

To let the editor choose again, pick "Auto (recommended)".

### Keep (mode) {#mode}

What to do with the steps. `last` by default.

- **last — the last step.** Takes the numbers of the last step and drops the rest. It suits recurrent layers: they read the steps in order, and by the last step they have taken in all the earlier ones.
- **first — the first step.** Takes the numbers of the first step. It helps when the layers before the connection can gather facts about the whole sequence into the first step — in a transformer, for example, every step sees all the others. After an LSTM the first step is of little use: it has seen only the first value.
- **mean — the mean.** Adds up the steps and divides by their number L. Every step counts equally, so the answer does not hang on one chance step. A common choice after a transformer.
- **max — the maximum.** For each of the F features on its own, takes the largest value over all the steps. It answers "did this feature show up anywhere at all". Different numbers of the result can come from different steps.

Tip: after an LSTM or a GRU start with `last`, after a transformer with `mean`. If in doubt, train the network with both and compare the accuracy on [held-out data](train/validation).

## Limits

- **Sequences only.** The data must have exactly two axes: steps × features. A picture (three axes) is pooled with [global pooling](edge/global_pool), and a vector has nothing left to pool. If something other than a sequence arrives, the entry is not in the list.
- **The order of the steps is lost.** `mean` and `max` do not know in which order the steps came. `last` and `first` see only one step. Whatever the network needs to know about the order, the layers before the connection must gather.
- **Four modes only.** The field offers `last`, `first`, `mean` and `max`. Any other value, say one typed into a project file by hand, stops the build: Problems shows "The connection's transform does not fit" and offers to set the connection back to Auto.
- **The last step is simply the last one.** The transform knows nothing about padding: if short rows are padded with empty steps at the end, `last` takes an empty step and `mean` counts the empty steps in its average.
- **Auto does not always pick it.** For a sequence, Auto first tries "Direct", then flattening, then a 1×L×F picture, and only then the last step. In front of [Linear](layer/Linear) and [Output](layer/Output) Auto flattens the sequence into a vector. If you want a summary over the steps, choose the transform yourself.

## How it works

Say a sequence x of shape L×F arrives along the connection: x[t] holds the numbers of step t, for t from 1 to L. Then:

> last: y = x[L]
>
> first: y = x[1]
>
> mean: y = (x[1] + x[2] + … + x[L]) / L
>
> max: y_f = the largest of x[1, f], x[2, f], …, x[L, f] — for each feature f on its own

**Training.** The gradient — how the loss depends on each number — flows back only to where the numbers came from. With `last` and `first` one step gets it, with `mean` all steps share it equally (times 1 / L), with `max`, for each feature, the step that held the maximum.

**What goes to the server.** The connection is written into the `edge_settings` list:

```json
{"source": "lstm", "target": "drop", "transform": "seq_pool", "params": {"mode": "mean"}}
```

**Building and export.** A small `SeqPool` module is put on the connection. When you export to PyTorch, its class is written right into the file, so the file needs nothing but `torch`:

```python
class SeqPool(nn.Module):
    """Collapse a (B, L, F) sequence to (B, F): the last or first step, the mean or the max."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, x):
        if self.mode == "last":
            return x[:, -1]
        if self.mode == "first":
            return x[:, 0]
        if self.mode == "mean":
            return x.mean(dim=1)
        return x.amax(dim=1)
```

B is the batch: the pack of examples the network processes in one training step. It runs along axis 0 and the steps along axis 1, so the module pools axis 1. In the model class the connection is created as `SeqPool('mean')`.

## Examples

### Simple example: the mean over an LSTM's steps {#example-simple}

Each example is 12 steps of 8 numbers. [Gaussian blobs](data/blobs) fit any Input shape, so they do for a try-out. The LSTM has "Return sequence" on and gives out all 12 steps, 32 numbers per step. The connection `lstm → drop` takes the mean over the steps, which gives a vector of 32 numbers.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [12, 8]}},
    {"id": "lstm", "type": "LSTM", "params": {"hidden_size": 32, "return_sequence": true}},
    {"id": "drop", "type": "Dropout", "params": {"p": 0.2}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "lstm"], ["lstm", "drop"], ["drop", "fc"], ["fc", "out"]],
  "edge_settings": [{"source": "lstm", "target": "drop", "transform": "seq_pool", "params": {"mode": "mean"}}],
  "train": {"dataset": "blobs"},
  "expect": {"params": 5508, "out": [4], "shapes": {"lstm": [12, 32], "drop": [32]}}
}
```

The LSTM has 5,376 parameters (4 · 32 · (8 + 32 + 2)) and Linear 132 (32 · 4 + 4): 5,508 in all. Set the connection back to Auto and Dropout gets the whole sequence as it is, while in front of Linear Auto flattens it into one long vector. The network still builds, but Linear then looks at each step separately instead of at a summary of the steps.

### Advanced example: a transformer guesses the next token {#example-advanced}

The ["Next token"](data/tokens) dataset gives rows of 16 token ids in which a short pattern repeats; the answer is the token that comes next. [Embedding](layer/Embedding) turns each id into a vector of 32 numbers, [PositionalEncoding](layer/PositionalEncoding) adds where in the row it stands, and [TransformerEncoderLayer](layer/TransformerEncoderLayer) lets every step look at all the others. The connection `enc → drop` keeps the last step: the next token comes right after it.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 16, "embedding_dim": 32}},
    {"id": "pos", "type": "PositionalEncoding", "params": {}},
    {"id": "enc", "type": "TransformerEncoderLayer", "params": {"nhead": 4, "dim_feedforward": 64}},
    {"id": "drop", "type": "Dropout", "params": {"p": 0.1}},
    {"id": "head", "type": "Linear", "params": {"out_features": 16}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "emb"], ["emb", "pos"], ["pos", "enc"], ["enc", "drop"], ["drop", "head"], ["head", "out"]],
  "edge_settings": [{"source": "enc", "target": "drop", "transform": "seq_pool", "params": {"mode": "last"}}],
  "train": {"dataset": "tokens"},
  "expect": {"params": 9584, "out": [16], "shapes": {"enc": [16, 32], "drop": [32]}}
}
```

16×32 arrives along the connection and 32 numbers leave it. Embedding has 512 parameters (16 · 32), the transformer 8,544 and the head 528 (32 · 16 + 16): 9,584 in all. The head gives 16 scores, one per possible token: in this dataset the vocabulary is as large as the network's output.

Here the choice of mode matters. The answer depends on which token stands last: the network looks for where that token appeared before and what followed it. With `last` that step reaches the head whole. With `mean` all 16 steps are blended into one average, and the transformer has to keep the facts about the last token inside that average. Press the `mean` button on the connection, train again and compare the accuracy.
