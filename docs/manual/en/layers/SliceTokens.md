---
id: layer/SliceTokens
title: SliceTokens — a slice of the tokens
summary: Keeps a piece of a sequence: consecutive tokens starting at "From token", "How many" of them (0 means to the end). The numbers inside the tokens do not change; there are no weights.
group: layer/sequence
order: 30
keywords: slice tokens, slice, class token, CLS, FLUX, part of a sequence
---

## What it is

SliceTokens cuts a piece of consecutive tokens out of a sequence. A token is one element of a sequence written as a vector of numbers: a character, a word, a piece of a picture. You say which token to start from and how many to take, and the layer drops the remaining tokens. The numbers inside the kept tokens do not change, and the layer has no weights.

A sequence (L, D) — L tokens of D numbers each — becomes (k, D), where k is how many tokens were taken. Tokens are numbered from zero: the first one is number 0.

## Why you need it

- **To take the class token.** In ViT and CLIP a special class token (called CLS) is put in front of the sequence of picture pieces. During attention it gathers information about the whole picture. The slice "from token 0, one token" keeps only it.
- **To separate the picture from the text.** In FLUX the text and the picture travel as one joint sequence: first the text, then the picture. After the joint blocks, SliceTokens with "From token" = the text's length keeps only the picture's tokens. This is how FLUX is built in the library.
- **To take the end of a window.** For example, the last 4 tokens of a sequence of 16: "From token" = 12, "How many" = 0.

When to take something else:

- you need one vector — the first, the last, the mean or the maximum over the tokens: it is simpler to set the connection to [Sequence → one vector](edge/seq_pool). That gives a vector (D,), while SliceTokens keeps the shape of a sequence, for example (1, D);
- you need to join or reorder tokens: that is [Concat](layer/Concat) and [Transpose](layer/Transpose).

## How to use it

1. Find **Slice tokens** in the palette on the left, in the "Sequence" family, or type "SliceTokens" into the search box. A click puts the layer on the canvas.
2. Put it after a layer that gives out a sequence: an attention block, PatchEmbed, Concat.
3. Set "From token" and "How many".
4. Press **Build**. The node shows the shape — (how many were taken, D) — and 0 parameters.

### From token (start) {#start}

The number of the first token to keep, counting from zero. 0 by default, at least 0. It must be smaller than the sequence's length.

### How many (length) {#length}

How many consecutive tokens to keep, starting at "From token". 0 by default, meaning to the end of the sequence. "From token" + "How many" must not exceed the sequence's length.

A few examples for a sequence of 24 tokens:

| From token | How many | Tokens kept | Output shape with D = 64 |
|---|---|---|---|
| 0 | 1 | 0 | (1, 64) |
| 8 | 0 | 8…23 | (16, 64) |
| 4 | 8 | 4…11 | (8, 64) |

## Limits

- **The first axis is cut.** In a sequence (L, D) that is the tokens. The layer takes data of any shape but always cuts the first axis: in a vector of token numbers (L,) the numbers, in a picture (C, H, W) the channels.
- **The slice must fit.** "From token" must be smaller than the length, and "From token" + "How many" no larger than it. If the connection is pinned to "Direct — no change", the build stops with an error like "tokens 10…19 do not fit in a sequence of 16", the hint "Pick a start and a length inside the sequence" and the fix "Take tokens 10…15".
- **"Auto" may get round the error in a way you do not expect.** In "[auto](edge/auto)" mode the connection looks for a transform under which the slice fits and may silently [flatten the sequence into a vector](edge/flatten). Then for (16, 32) with "From token" 10 and "How many" 10 the layer cuts out 10 numbers of 512, not 10 tokens. Check the shape on the node.
- **No step and no counting from the end.** You cannot take every second token or write "−1". The last k tokens are "From token" = L − k.
- **The numbers do not adjust.** If you change the Input's length, "From token" and "How many" stay as they were — check them again.

## How it works

For a sequence x of L tokens:

> y = (x[start], x[start + 1], …, x[end − 1]),   where end = start + length, or end = L when length = 0

The output's shape is (end − start, the other axes unchanged).

**Parameters.** None: the layer only picks tokens.

**Training.** The gradient — the correction training sends backwards, to the earlier layers — reaches only the kept tokens. The dropped tokens learn only through the way they affected the kept ones before the slice, for example in attention.

**What the editor does.**

- When building, it takes the length of the first axis, checks that the slice fits, and gives out the shape (end − start, …).
- When exporting to PyTorch, the layer becomes the line `SliceTokens(start=8, length=0)`. The export copies the class's code into the file from the editor's sources. Inside it is `x[:, start:start + length]`, or `x[:, start:]` when length = 0: a slice along the first axis after the batch axis.

```python
import torch

x = torch.randn(2, 24, 64)       # a batch of 2: 8 text tokens + 16 picture tokens
image = x[:, 8:]                 # SliceTokens(start=8, length=0)
cls = x[:, 0:1]                  # SliceTokens(start=0, length=1)
print(image.shape, cls.shape)    # torch.Size([2, 16, 64]) torch.Size([2, 1, 64])
```

## Examples

### Simple example: the class token in a small ViT {#example-simple}

[PatchEmbed](layer/PatchEmbed) cuts an MNIST digit into 16 pieces of 7×7, makes a token of 64 numbers out of each, and puts a class token in front: 17 tokens in all. An [attention block](layer/AttentionBlock) lets the class token look at every piece. SliceTokens with "From token" 0 and "How many" 1 keeps only it, shape (1, 64). The "auto" connection flattens it into a vector of 64 numbers, and a Linear picks the digit.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "patches", "type": "PatchEmbed", "params": {"patch_size": 7, "dim": 64, "cls_token": true}},
    {"id": "attn", "type": "AttentionBlock", "params": {"heads": 4}},
    {"id": "cls", "type": "SliceTokens", "params": {"start": 0, "length": 1}},
    {"id": "head", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["image", "patches"], ["patches", "attn"], ["attn", "cls"], ["cls", "head"], ["head", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 21770, "out": [10], "shapes": {"patches": [17, 64], "cls": [1, 64], "head": [10]}}
}
```

It has 21,770 parameters: PatchEmbed 4,352, the attention 16,768, the head 650, and SliceTokens 0. The same can be done without the layer: delete `cls` and set the connection from the attention to the head to "Sequence → one vector" with "Keep" = `first`.

### Advanced example: a joint sequence as in FLUX {#example-advanced}

This is how FLUX joins text and a picture. The text is 8 tokens of 32 numbers, the picture 16 tokens of 4 numbers (a latent, a compressed picture). Each stream is brought to 64 numbers by its own [Linear](layer/Linear#per_token) with "Every position". [Concat](layer/Concat) along axis 0 puts them into one sequence of 24 tokens: first the text, then the picture. The attention and the [MLP block](layer/MLPBlock) work over it together — the picture "reads" the text. Then SliceTokens with "From token" 8 drops the text, and the last Linear gives every one of the 16 picture tokens back its 4 numbers. The [Output](layer/Output#any_shape) with "Any shape" hands out (16, 4) as it is.

```mlc-graph
{
  "nodes": [
    {"id": "text", "type": "Input", "params": {"shape": [8, 32]}},
    {"id": "image", "type": "Input", "params": {"shape": [16, 4]}},
    {"id": "txt_in", "type": "Linear", "params": {"out_features": 64, "per_token": true}},
    {"id": "img_in", "type": "Linear", "params": {"out_features": 64, "per_token": true}},
    {"id": "joint", "type": "Concat", "params": {"dim": 0}},
    {"id": "attn", "type": "AttentionBlock", "params": {"heads": 4}},
    {"id": "mlp", "type": "MLPBlock", "params": {"hidden": 128}},
    {"id": "image_only", "type": "SliceTokens", "params": {"start": 8}},
    {"id": "final", "type": "Linear", "params": {"out_features": 4, "per_token": true}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["text", "txt_in"], ["image", "img_in"], ["txt_in", "joint"], ["img_in", "joint"], ["joint", "attn"], ["attn", "mlp"], ["mlp", "image_only"], ["image_only", "final"], ["final", "out"]],
  "expect": {"params": 36164, "out": [16, 4], "shapes": {"joint": [24, 64], "image_only": [16, 64], "final": [16, 4]}}
}
```

It has 36,164 parameters. The order of Concat's inputs matters: the text is connected first, so it takes tokens 0…7 and the picture 8…23. The library's FLUX does the same: the "From token" of its SliceTokens equals the text's length. The graph is shown here for building: press "Build" and follow the shapes — (24, 64) after Concat, (16, 64) after the slice.
