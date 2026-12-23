---
id: layer/TransformerEncoderLayer
title: TransformerEncoderLayer — a transformer encoder layer
summary: A whole transformer layer in one node: self-attention and a feed-forward part, each with a residual and a LayerNorm after the sum; the (L, D) shape stays.
group: layer/attention
order: 30
keywords: transformer encoder layer, transformer, encoder, self-attention, FFN, feed-forward, post-norm, residual, LayerNorm, nn.TransformerEncoderLayer, BERT, трансформер, энкодер
---

## What it is

TransformerEncoderLayer is a ready transformer layer packed into one node. It works on a sequence: L vectors of D numbers, shape (L, D). Each vector is called a token.

There are two parts inside. The first is self-attention: every token gathers information from all the tokens of the sequence. The second is a feed-forward part, the FFN: two [Linear](layer/Linear) layers with an activation between them. It handles every token on its own, widening it and narrowing it back.

Each part has a residual connection: the part's result is added to its input, so the part only learns a correction. After each sum comes a [LayerNorm](layer/LayerNorm). It is the same layer as `nn.TransformerEncoderLayer` in PyTorch. The output has the same shape as the input, so such layers can follow each other as many times as you like.

## Why you need it

- **Encoders of text, series and sets.** The layer links every token with all the others and works the result over. Several of them in a row make a transformer encoder.
- **A whole layer without assembling the parts.** Attention, the FFN, two residuals and two norms sit in one node, and the wiring cannot go wrong. How the same layer looks built from separate parts is shown in the [advanced example of MultiheadAttention](layer/MultiheadAttention#example-advanced).
- **Deep stacks.** Put several layers in a row or wrap one in a [Repeat block](layer/Repeat): every repeat gets weights of its own.

When to take something else:

- **The model guesses the next token at every position, as GPT does.** This layer has no mask, and every token sees the later ones. Take the [Attention block](layer/AttentionBlock#causal) in causal mode and the [MLP block](layer/MLPBlock).
- **You want the norm in front of the parts (pre-norm), as in ViT, CLIP and Whisper.** The [Attention block](layer/AttentionBlock) and the [MLP block](layer/MLPBlock) give that. They let you set the norm epsilon and the bias on keys, and the MLP block has more activations.
- **One sequence has to read another.** Take the [Cross-attention block](layer/CrossAttentionBlock).

## How to use it

1. Find **TransformerEncoderLayer** in the palette, in the "Attention" family.
2. Connect it to the layer before. Usually an [Embedding](layer/Embedding) and [PositionalEncoding](layer/PositionalEncoding) come first: the layer itself does not see the tokens' order. An "auto" connection reads a picture as a sequence of rows ([image as a sequence](edge/image_to_sequence)).
3. Set the heads, the FFN size, dropout and the activation.
4. Press **Build**. The node shows the shape (L, D) and the parameter count.

### Heads (nhead) {#nhead}

How many heads the self-attention inside the layer has. 4 by default, at least 1.

Each head gets its own slice of every token, D / nhead numbers, and looks for links of its own between the tokens. So D must divide by nhead with nothing left over. With D = 64 and 4 heads that is 16 numbers per head. The parameter count does not depend on the heads. More about heads is in [MultiheadAttention](layer/MultiheadAttention#num_heads).

### FFN dim (dim_feedforward) {#dim_feedforward}

How many numbers the feed-forward part widens every token to before narrowing it back to D. 256 by default, at least 1.

Usually it is 2–4 times D: 128–256 for D = 64, for example. A bigger FFN means more parameters, memory and work: this setting accounts for 2 · D · FFN + FFN of the layer's parameters.

### Dropout (dropout) {#dropout}

The share of numbers replaced by zero at random during training. 0.1 by default, anything from 0 to 1. The right panel shows it as a slider.

In this layer dropout sits in four places: on the attention shares, on attention's output, after the FFN activation and on the FFN's output. The remaining numbers are divided by 1 − p so that the average stays the same. Dropout keeps the network from memorizing the training examples instead of learning the general rules. During validation and in the finished model it is off. If there is plenty of data or the network underfits, set 0.

### Activation (activation) {#activation}

The function between the two FFN layers. `relu` by default. It is a text field: type `relu` or `gelu`.

- **relu** — max(0, x): negative numbers become zero, positive ones pass as they are.
- **gelu** — a smooth version: x is multiplied by the probability that a normal random value is below x. Small negative numbers are hardly lost.

Any other word, such as `silu`, the build will not accept. In Problems the editor offers to set `relu` or `gelu` in one click ([problems and fixes](check/diagnosis)).

## Limits

- **The input is a sequence (L, D).** It needs two axes. An "auto" connection reads a picture (C, H, W) by rows, (H, C·W). If that length does not divide by the number of heads, it tries pixels (H·W, C), then columns (W, C·H). A vector (F) becomes a sequence of one position, (1, F) ([how "auto" works](edge/auto)).
- **D divides by nhead.** Otherwise the build stops with an error like "…its vectors of 30 numbers (d_model) do not split into 4 equal heads (nhead)". In Problems the editor offers the two nearest head counts that work.
- **The activation is relu or gelu only.**
- **No mask.** Every token sees the whole sequence, past and future. For tasks where the model must not see the next tokens the layer does not fit (see above).
- **No order.** The layer itself does not know where each token is. Add positions: [PositionalEncoding](layer/PositionalEncoding) or [Position embedding](layer/PositionEmbedding).
- **The norm comes after the sum (post-norm).** Its place does not change. The LayerNorm epsilon inside is fixed at 0.00001. For another order or another epsilon, build the layer from the [Attention block](layer/AttentionBlock) and the [MLP block](layer/MLPBlock).
- **The work grows with the square of the length.** For every head attention works out an L × L table of scores. The parameters do not grow with L.
- **Size.** A layer with D = 512 and an FFN of 2,048 has 3,152,384 parameters. Eight of them are already more than 25 million, and such a network does not train on this server: you can only build it and look at it.

## How it works

Say a sequence x of shape (L, D) comes in.

1. **Self-attention.** Multi-head attention with nhead heads mixes the tokens. How it works is told in [MultiheadAttention](layer/MultiheadAttention).
2. **The first residual and norm.** Attention's result goes through dropout, is added to x, and the sum is normalized.
3. **The FFN.** The first Linear widens every token from D to FFN numbers, then come the activation and dropout, and the second Linear narrows it back to D.
4. **The second residual and norm.** The FFN's result goes through dropout, is added to the output of step 2, and the sum is normalized again.

> x₁ = LayerNorm₁(x + Dropout(Attention(x))), y = LayerNorm₂(x₁ + Dropout(W₂ · Dropout(act(W₁ · x₁ + b₁)) + b₂)).

LayerNorm works on every token on its own. It subtracts the mean of the token's D numbers, divides by the standard deviation, that is the typical spread of the numbers around the mean, then multiplies by a learned γ and adds a learned β. After it the numbers of every token have a mean near 0 and a spread near 1, and the next layer gets its data at a handy scale.

> LayerNorm(h) = γ · (h − mean(h)) / √(variance(h) + 0.00001) + β.

**Shapes at every step.** (L, D) → attention (L, D) → sum and norm (L, D) → first Linear (L, FFN) → activation (L, FFN) → second Linear (L, D) → sum and norm (L, D). During training the data comes in a batch, a pack of B examples, and every shape gets a B axis in front.

**Parameters.**

- attention: 4D² + 4D;
- the first Linear: D · FFN + FFN;
- the second Linear: FFN · D + D;
- two LayerNorms: 2D each (γ and β).

That is 4D² + 2 · D · FFN + 9D + FFN in all. For D = 64 and FFN = 256: 16,384 + 32,768 + 576 + 256 = 49,984.

**Starting values.** The editor takes PyTorch's `nn.TransformerEncoderLayer` with its starting values. Attention starts as [MultiheadAttention](layer/MultiheadAttention) does. The weights and shifts of both Linears are drawn at random, evenly, from ±1/√(number of inputs), as in a plain [Linear](layer/Linear). In the LayerNorms γ = 1 and β = 0.

**Training.** The gradient tells how the error changes if each weight moves a little. Through the residual sums it reaches the layers before directly, without fading in attention and the FFN. That is why a stack of many such layers trains. Dropout works during training only.

**What the editor does.**

- When building, it checks that the input has two axes and takes D from the last one.
- It checks that D divides by nhead and that the activation is `relu` or `gelu`. On an error it offers fixes.
- With an "auto" connection it picks a transform so that a sequence with a fitting token size arrives.
- It shows the shape (L, D) and the parameter count on the node.
- When exporting, it writes the ready PyTorch layer: `nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=256, dropout=0.1, activation='relu', batch_first=True)`. No extra classes are needed ([export](train/export)).

```python
import torch.nn as nn

layer = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=256,
                                   dropout=0.1, activation='relu', batch_first=True)
print(sum(p.numel() for p in layer.parameters()))   # 49984
# x: (B, L, 64)  ->  layer(x): (B, L, 64)
```

## Examples

### Simple example: MNIST digits read row by row {#example-simple}

The connection from Input reads a 28×28 picture by rows by itself: 28 tokens of 28 numbers. An encoder layer with 4 heads (7 numbers per head) and an FFN of 128 links the rows with each other. A Linear brings the result down to 10 scores.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "enc", "type": "TransformerEncoderLayer", "params": {"nhead": 4, "dim_feedforward": 128}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "enc"], ["enc", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 18534, "out": [10], "shapes": {"enc": [28, 28]}}
}
```

The parameters: the encoder layer 4 · 28² + 2 · 28 · 128 + 9 · 28 + 128 = 10,684, the Linear 784 · 10 + 10 = 7,850: 18,534 in all. The connection into the Linear flattens the 28 × 28 numbers into a vector by itself. There are no positions here, and the layer does not know which row is on top. The Linear after it sees the rows in their order, so the network can still take the order into account. Add [PositionalEncoding](layer/PositionalEncoding) between Input and the encoder, and the links between rows will depend on their places too.

### Advanced example: convolutions and a transformer on CIFAR-10 {#example-advanced}

Colour pictures of 32×32 from [CIFAR-10](data/cifar10), 10 classes. Two [Conv2d](layer/Conv2d) convolutions with [ReLU](layer/ReLU) and [MaxPool2d](layer/MaxPool2d) find small features and shrink the picture to 64 channels on an 8×8 grid. The connection into PositionalEncoding is pinned to "pixels" ([image as a sequence](edge/image_to_sequence)): each of the 64 grid cells becomes a token of 64 numbers. PositionalEncoding numbers the cells from 0 to 63, row after row. The encoder layer links far-apart cells, the connection into the Linear averages the tokens ([sequence → vector](edge/seq_pool), "mean"), and the Linear gives 10 scores.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "conv1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "padding": 1}},
    {"id": "act1", "type": "ReLU", "params": {}},
    {"id": "pool1", "type": "MaxPool2d", "params": {}},
    {"id": "conv2", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 3, "padding": 1}},
    {"id": "act2", "type": "ReLU", "params": {}},
    {"id": "pool2", "type": "MaxPool2d", "params": {}},
    {"id": "pos", "type": "PositionalEncoding", "params": {"max_len": 64}},
    {"id": "enc", "type": "TransformerEncoderLayer", "params": {"nhead": 4, "dim_feedforward": 128, "dropout": 0.1, "activation": "gelu"}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv1"], ["conv1", "act1"], ["act1", "pool1"], ["pool1", "conv2"], ["conv2", "act2"], ["act2", "pool2"], ["pool2", "pos"], ["pos", "enc"], ["enc", "fc"], ["fc", "out"]],
  "edge_settings": [
    {"source": "pool2", "target": "pos", "transform": "image_to_sequence", "params": {"mode": "pixels"}},
    {"source": "enc", "target": "fc", "transform": "seq_pool", "params": {"mode": "mean"}}
  ],
  "train": {"dataset": "cifar10"},
  "expect": {"params": 53514, "out": [10], "shapes": {"pool2": [64, 8, 8], "pos": [64, 64], "enc": [64, 64], "fc": [10]}}
}
```

The parameters: the first convolution 3 · 32 · 9 + 32 = 896, the second 32 · 64 · 9 + 64 = 18,496, the encoder layer 4 · 64² + 2 · 64 · 128 + 9 · 64 + 128 = 33,472, the Linear 64 · 10 + 10 = 650: 53,514 in all. Without the pinned mode "auto" would read the picture by rows: 8 tokens of 512 numbers. The network would still build, but the encoder layer would grow to 1,184,384 parameters. To make the encoder deeper, wrap it in a [Repeat block](layer/Repeat) and set "Repeat ×N" to 2 or more.
