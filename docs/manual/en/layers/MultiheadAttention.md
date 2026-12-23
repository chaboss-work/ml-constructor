---
id: layer/MultiheadAttention
title: MultiheadAttention — multi-head self-attention
summary: Every token of a sequence gathers information from all the tokens at once, in several "heads" side by side; the (L, E) shape stays the same.
group: layer/attention
order: 10
keywords: attention, self-attention, multi-head, heads, query key value, transformer, nn.MultiheadAttention, внимание, самовнимание
---

## What it is

MultiheadAttention is an attention layer. It works on a sequence: L vectors of E numbers each, shape (L, E). Each of those vectors is called a token. A token can be a word of a text, a row of a picture or a frame of a sound.

The layer lets every token look at all the tokens of the sequence, itself included, and decide which of them matter to it. The token's new vector is a mix of all the tokens' vectors, with the important ones getting a bigger share. The layer works out the shares itself from what the tokens hold, so every example gets shares of its own.

"Multi-head" means there are several such mixes, running side by side. Each head can look for links of its own: one for neighbours, another for repeats. What comes out is a sequence of the same shape (L, E).

## Why you need it

- **Links between far-apart elements.** In "The cat that we found in the yard last winter is asleep", "is asleep" belongs to "the cat", with many words in between. Attention links them in a single step. A convolution needs many layers for that, a recurrent network many steps.
- **Texts, series, sets.** A sequence of words, a series of measurements, a set of points.
- **Pictures.** The rows of a picture, or its patches (small squares), can be tokens too.
- **The core of the transformer.** GPT, BERT and ViT are built from attention, dense layers, normalization and residual connections.

On its own the layer does not know the tokens' order, and it has no residual connection and no normalization. For a whole transformer layer the ready ones are handier: [TransformerEncoderLayer](layer/TransformerEncoderLayer), with everything inside, or the [Attention block](layer/AttentionBlock), with a norm in front and an "earlier tokens only" mode. Modern language models have [Attention (GQA + RoPE)](layer/GQAttention). If a single vector comes in rather than a sequence, attention has nothing to mix: take a [Linear](layer/Linear).

## How to use it

1. Find **MultiheadAttention** in the palette on the left, in the "Attention" family, or type its name into the search box. A click puts it on the canvas.
2. Draw a connection from the layer before it. Usually an [Embedding](layer/Embedding) and a position layer, [PositionalEncoding](layer/PositionalEncoding), come before attention. If a picture (C, H, W) arrives, an "auto" connection reads it as a sequence of rows by itself ([image as a sequence](edge/image_to_sequence)).
3. Set the number of heads. The token size E has to divide by it evenly.
4. Press **Build**. The node and the right panel show the output's shape and the number of parameters.

### Heads (num_heads) {#num_heads}

How many heads work side by side. 4 by default, at least 1.

Each head gets its own slice of every token: E / num_heads numbers. A token of 64 numbers with 4 heads gives 16 numbers per head. That is why E must divide by num_heads with nothing left over.

- **1 head** — a single mix over the whole vector.
- **More heads** — more different links at once, but each head sees fewer numbers.
- **The parameter count does not depend on the heads.** The heads share the same matrices; each one just takes its own slice.

There cannot be more heads than E: a head would get less than one number.

### Dropout (dropout) {#dropout}

The share of attention links switched off at random during training. 0 by default, anything from 0 to 1. The right panel shows it as a slider.

Here dropout acts on the attention shares. At every training step each share is replaced by zero with probability p, and the rest are divided by 1 − p, so that the sum stays the same on average. That way the network does not lean on one single link and overfits less: it remembers the training examples less and learns the general rules more. During validation and in the finished model dropout is off. Small datasets often try 0.1.

## Limits

- **The input is a sequence (L, E).** It needs a shape with two axes. An "auto" connection first reads a picture (C, H, W) by rows: (H, C·W). If that size does not divide by the number of heads, it tries pixels (H·W, C), then columns (W, C·H). A vector (F) becomes a sequence of one position, (1, F) ([vector → sequence](edge/to_sequence)). Attention over one token mixes nothing.
- **E divides by num_heads.** Otherwise the build stops with an error like "…its vectors of 30 numbers (embed_dim) do not split into 4 equal heads (num_heads)". In Problems the editor offers the two nearest head counts that work, 5 and 3 for 30, each a one-click fix ([problems and fixes](check/diagnosis)).
- **No mask.** Every token sees every token, earlier and later. So the layer does not suit a model that learns to guess the next token at every position at once, as GPT does: such a model would peek at the answer. For that, take the [Attention block](layer/AttentionBlock#causal) in causal mode.
- **No order.** Swap the input tokens around and the output tokens swap the same way, unchanged otherwise. Positions add the order: [PositionalEncoding](layer/PositionalEncoding) or [Position embedding](layer/PositionEmbedding).
- **No residual connection and no normalization.** They are added separately, from [Add](layer/Add) and [LayerNorm](layer/LayerNorm) (the advanced example does that), or you take a ready transformer layer.
- **The work grows with the square of the length.** For every head the layer works out an L × L table of scores: 10,000 numbers for 100 tokens, a million for 1,000. The parameters stay the same: they do not depend on L.
- **Size.** The layer has 4E² + 4E parameters, more than 4 million at E = 1,024. A network of more than 25 million parameters does not train on this server: you can only build it and look at it.

## How it works

Say a sequence X of L tokens with E numbers each comes in, there are h heads, and each head gets d = E / h numbers.

1. **Queries, keys and values.** The layer multiplies every token by three weight matrices of size E × E and adds shifts. That gives three sequences of the same shape (L, E): the queries Q ("what I am looking for"), the keys K ("what I have") and the values V ("what I will hand over").
2. **Split into heads.** Every Q, K and V vector is cut into h slices of d numbers. Head i only works with its own slices.
3. **Scores.** For every pair of tokens t and s a head takes the dot product of query t and key s, that is the sum of their numbers multiplied pairwise, and divides it by √d. That makes an L × L table.
4. **Softmax.** In each row of the table the scores turn into shares: all positive, adding up to 1. The higher the score, the bigger the share.
5. **Mixing.** Token t's new slice in head i is the sum of every token's value, weighted by those shares.
6. **Joining the heads.** The slices of all the heads are glued back into a vector of E numbers. A last E × E matrix with a shift mixes the heads with each other.

> One head: Attention(Q, K, V) = softmax(Q · Kᵀ / √d) · V. The whole layer: output = Concat(head_1, …, head_h) · W_O + b_O.

Why divide by √d. A dot product adds up d numbers, so the bigger d is, the larger the scores get. Softmax turns very large scores into "almost everything to one token", and the other links nearly stop learning. Dividing by √d keeps the scores in a sensible range.

**Shapes at every step.** (L, E) → Q, K, V of (L, E) each → h heads of (L, d) → score tables h × (L, L) → mixes h × (L, d) → joined (L, E) → output (L, E). During training the network handles a batch, a pack of B examples, at once, and every shape gets a B axis in front.

**Parameters.** The three input projections have 3 · E · E weights and 3 · E shifts, the output one E · E weights and E shifts. That is 4E² + 4E in all: 4 · 4,096 + 256 = 16,640 for E = 64. The count depends neither on the heads nor on the length L.

**Starting values.** The editor builds the layer as PyTorch's `nn.MultiheadAttention` and keeps its starting values. The weights of the three input projections are drawn at random, evenly, from ±√(6 / (4E)): the Xavier rule. The output projection's weights come evenly from ±1/√E, as in a plain [Linear](layer/Linear). Every shift starts at zero.

**Training.** On the backward pass the gradient flows through the softmax into all four matrices. The gradient tells how the error changes if each weight moves a little. The optimizer moves the weights so that queries and keys "match" for the pairs of tokens whose link helps the task. During training the shares go through dropout, if it is set.

**What the editor does.**

- When building, it takes the shape that arrives through the connection, checks that it has two axes and finds E itself: the size of the last axis.
- It checks that E divides by num_heads, and on an error offers head counts that work.
- With an "auto" connection it picks a transform: a sequence goes as it is, a picture is read by rows, pixels or columns ([how "auto" works](edge/auto)).
- It works out the output shape (L, E) and the parameter count 4E² + 4E and shows them on the node.
- When exporting to PyTorch the layer becomes the line `SelfAttention(E, num_heads, dropout)`. The file gets a short `SelfAttention` class: it makes an `nn.MultiheadAttention(..., batch_first=True)`, feeds it the same input as Q, K and V, and does not return the table of shares ([export](train/export)).

```python
import torch.nn as nn

attn = nn.MultiheadAttention(64, 4, dropout=0.0, batch_first=True)
print(sum(p.numel() for p in attn.parameters()))   # 16640 = 4·64² + 4·64
# x: (B, L, 64);  out, _ = attn(x, x, x, need_weights=False)   ->   out: (B, L, 64)
```

## Examples

### Simple example: MNIST digits read row by row {#example-simple}

A 28×28 picture becomes a sequence of 28 tokens: every row of pixels is a token of 28 numbers. The connection from Input to attention does that by itself: "auto" reads the picture by rows. Attention with 4 heads, 7 numbers per head, lets every row gather what the other rows hold. The top bar of a seven, say, can "learn" that a slanted stroke runs below it. A Linear brings the result down to 10 scores, one per digit.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "attn", "type": "MultiheadAttention", "params": {"num_heads": 4}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "attn"], ["attn", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 11098, "out": [10], "shapes": {"attn": [28, 28]}}
}
```

Attention has 4 · 28² + 4 · 28 = 3,248 parameters and the Linear 784 · 10 + 10 = 7,850: 11,098 in all. The connection from attention to the Linear flattens the 28 × 28 numbers into one vector by itself. Set 8 heads: 28 does not divide by 8, no way of reading the picture fits, and the build stops with an error. With 7 heads the network builds again, 4 numbers per head.

### Advanced example: a transformer layer from separate parts {#example-advanced}

The task is the [next token](data/tokens): a sequence of 16 token numbers repeats a short pattern, and the network has to guess which token comes next. It is built from parts, the same way a transformer encoder layer is made:

1. An [Embedding](layer/Embedding) turns the numbers into vectors of 64, and [PositionalEncoding](layer/PositionalEncoding) adds the positions to them.
2. MultiheadAttention with 4 heads mixes the tokens.
3. [Add](layer/Add) adds the result to attention's input. That is the residual connection: attention only has to learn a correction. A [LayerNorm](layer/LayerNorm) with "Each position" on normalizes every token on its own.
4. Two [Linear](layer/Linear#per_token) layers with "Every position", and a [ReLU](layer/ReLU) between them, widen each token to 128 numbers and narrow it back to 64. Then Add and LayerNorm again.
5. The connection into the last Linear keeps only the last token ([sequence → vector](edge/seq_pool), "last"). The Linear gives 16 scores, one for every possible next token.

```mlc-graph
{
  "nodes": [
    {"id": "tokens", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 16, "embedding_dim": 64}},
    {"id": "pos", "type": "PositionalEncoding", "params": {}},
    {"id": "attn", "type": "MultiheadAttention", "params": {"num_heads": 4}},
    {"id": "add1", "type": "Add", "params": {}},
    {"id": "norm1", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "up", "type": "Linear", "params": {"out_features": 128, "per_token": true}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "down", "type": "Linear", "params": {"out_features": 64, "per_token": true}},
    {"id": "add2", "type": "Add", "params": {}},
    {"id": "norm2", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 16}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["tokens", "emb"], ["emb", "pos"], ["pos", "attn"], ["attn", "add1"], ["pos", "add1"], ["add1", "norm1"], ["norm1", "up"], ["up", "act"], ["act", "down"], ["down", "add2"], ["norm1", "add2"], ["add2", "norm2"], ["norm2", "fc"], ["fc", "out"]],
  "edge_settings": [{"source": "norm2", "target": "fc", "transform": "seq_pool", "params": {"mode": "last"}}],
  "train": {"dataset": "tokens"},
  "expect": {"params": 35536, "out": [16], "shapes": {"attn": [16, 64], "norm2": [16, 64], "fc": [16]}}
}
```

The parameters: the Embedding 16 · 64 = 1,024, attention 16,640, two LayerNorms of 128, the widening 64 · 128 + 128 = 8,320, the narrowing 128 · 64 + 64 = 8,256, the head 64 · 16 + 16 = 1,040. That is 35,536. Without the Embedding and the head 33,472 are left: exactly as many as one [TransformerEncoderLayer](layer/TransformerEncoderLayer) has with "FFN dim" 128. It is built exactly like this: add the residual first, then normalize. That order is called post-norm. Remove PositionalEncoding, wiring the Embedding straight into attention and the first Add: the network still builds, but it can no longer tell where in the sequence each token is.
