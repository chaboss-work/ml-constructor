---
id: layer/PatchEmbed
title: Patch embedding — a picture as a sequence of patches
summary: Cuts a picture into square patches and turns each one into a token a transformer can read; optionally adds a class token and a position table.
group: layer/vision
order: 10
keywords: patch embedding, patches, ViT, vision transformer, CLIP, DiT, DINO, class token, CLS token, position table, position embedding, sincos
---

## What it is

A transformer reads a sequence of tokens. A token is a vector: a row of numbers, all of the same length. A picture is built differently: it is a grid of pixels, and every pixel has several channels (a colour picture has three: red, green and blue). Patch embedding turns the one into the other.

The layer cuts the picture into equal square pieces, called patches, and makes one token out of each patch. A 32×32 picture with 4×4 patches gives an 8×8 grid, that is 64 tokens. The layer works out each token from all the numbers of its patch with learned weights, the same weights for every patch.

If you ask it to, the layer also puts one more token in front, the class token, which gathers a summary of the whole picture, and adds a position table to the tokens, so that the network knows where on the picture each patch was.

## Why you need it

- **A transformer for pictures (ViT).** The picture becomes a sequence of patches, attention blocks compare the patches with each other, and at the end the class token gives the answer.
- **The picture half of CLIP.** A picture is read the same way, and later compared with a text in the [Similarity (CLIP)](layer/Similarity) layer.
- **Diffusion transformers (DiT).** A noisy picture is cut into patches, [DiT](layer/DiTBlock) blocks remove the noise, and [Unpatchify](layer/Unpatchify) puts the patches back together into a picture.
- **FLUX-style blocks.** The picture's patches join the text's tokens in one sequence before a [double-stream block](layer/DoubleStreamBlock).
- **A shorter sequence.** Attention compares every token with every other one, so its work grows as the square of the number of tokens. A 32×32 picture read pixel by pixel is 1,024 tokens; 4×4 patches give 64, which is 256 times fewer pairs to compare.

When not to use it:

- Networks of convolutions ([Conv2d](layer/Conv2d)) work on the picture as it is and do not need patches.
- If all you need is pieces of the picture with no learned weights, a connection can do it: the [Read the image as a sequence](edge/image_to_sequence) transform in its patches mode cuts the same way, but multiplies by no weights and adds no positions.

## How to use it

1. Find **Patch embedding** in the palette on the left, in the "Vision" family, or type its name into the search box. A click puts the layer on the canvas.
2. Draw a connection from an Input holding a picture of shape (C, H, W), such as [3, 32, 32] for CIFAR-10 or [1, 28, 28] for MNIST.
3. Set the patch size and the token size. For a classifier, switch the class token on.
4. Put transformer blocks after it: an [Attention block](layer/AttentionBlock) and an [MLP block](layer/MLPBlock), [DiT](layer/DiTBlock) blocks, or FLUX blocks.
5. Press **Build**. The node shows its output shape (N, dim) and its number of parameters.

Ready networks with this layer — ViT, CLIP, DiT and TripoSR — are in the palette, under "Flagships: images, 3D, sound, vision" ([the palette and the flagships](canvas/palette)).

### Patch size (patch_size) {#patch_size}

The side of a square patch, in pixels. 16 by default, at least 1.

- The picture's height and width must divide by it with nothing left over: a 28×28 picture can be cut into patches of 2, 4, 7 or 14, but not 16.
- The number of tokens is (H / p) · (W / p). A patch half as big gives four times as many tokens, and the attention's work grows faster still, as the square of the number of tokens.
- Usual values: 16 in ViT-B/16 and DINO (a 224×224 picture gives 14×14 = 196 patches), 14 in CLIP ViT-L/14, 2 in DiT, which cuts a small 32×32 latent. For 28×28 and 32×32 pictures, 4 and 7 are handy.
- A patch of 1 makes every pixel a token.

### Token size (dim) {#dim}

How many numbers each token holds. 768 by default, as in ViT-B/16; at least 1.

Every block after the layer works with tokens of this size, so their number of attention heads must divide dim exactly. Small learning networks do well with 32 to 128. The bigger dim, the more weights this layer and every block after it have.

### Class token in front (ViT, CLIP) (cls_token) {#cls_token}

Whether to put one more token at the start of the sequence. Off by default.

The class token belongs to no patch. It is a learned vector that gathers information from the whole picture through attention, and at the end of the network only this token is taken. To take it, set the connection into the classifier's head to [Sequence → one vector](edge/seq_pool) in its first mode.

With the class token the sequence is one longer: N + 1. DiT and FLUX leave it off: they need exactly one token per patch, and [Unpatchify](layer/Unpatchify) cannot put a picture together from N + 1 tokens.

### Position table (position) {#position}

Attention by itself does not know where a token came from: shuffle the patches and the results get shuffled the same way. A position table adds a vector to every token, a different one for every place on the picture. learned by default.

- **learned** — a learned table, as in ViT and CLIP. The network finds by itself how to mark each place.
- **sincos** — a fixed table of sines and cosines, as in DiT. It does not learn, and it marks the places the same way in any network.
- **none** — no table. Choose it when something else gives the positions. The FLUX blocks ([double-stream](layer/DoubleStreamBlock) and [single-stream](layer/SingleStreamBlock)), for example, rotate their vectors by each patch's coordinates themselves (RoPE).

With a table (learned or sincos) the grid of patches must be square: H / p = W / p.

### Table made for a grid of (pos_grid) {#pos_grid}

Which grid of patches the position table is made for. 0 by default, meaning the picture's own grid; at least 0.

If you set a number g, the table is stored for a g×g grid and stretched to the picture's grid on every pass. This lets a network trained on pictures of one size read pictures of another. TripoSR gives DINO, whose table is made for a 14×14 grid, a 512×512 picture — a 32×32 grid — and the table is stretched to fit it.

With position set to none, this setting changes nothing.

### Bias (bias) {#bias}

Whether to add a learned shift to every number of a token. On by default.

The shift is the free term b in y = k·x + b: it lets a token be non-zero when its patch is all black. CLIP cuts its patches without a shift, so a copy of CLIP switches this off. Switching it off saves dim parameters.

## Limits

- **The input must be a picture (C, H, W).** If a vector or a sequence arrives, an "auto" connection tries to [fold it into a picture](edge/to_image). If no fitting picture comes out, the build stops with an error.
- **The height and the width must divide by the patch size.** Otherwise the build stops with the error "the image H×W does not split into p×p patches", and the editor offers a fitting patch size in one click.
- **With a position table, the grid of patches is square.** A 32×64 picture with patches of 8 gives a 4×8 grid, and with a table the error is "a position table needs a square grid of patches". The editor offers to drop the table (position: none).
- **Patches do not overlap.** The cutting step always equals the patch size; another step cannot be set.
- **The sequence gets long fast.** A 512×512 picture with patches of 16 is already 1,024 tokens. Attention compares every pair of tokens, and that is more than a million pairs for every head and every example.
- **Big networks can only be inspected here.** A network of more than 25 million parameters does not train on the server and does not run with "Run once": you can build it and look at it. On the online version of the site the network is built and checked in the browser, and trains only in [Google Colab](train/colab).

## How it works

**Cutting and weighing are one convolution.** Inside the layer sits a [Conv2d](layer/Conv2d) convolution with a p×p kernel and a stride of p. The kernel is a window that slides over the picture; a stride of p means the windows sit side by side without overlapping, so each window covers exactly one patch. For every patch the convolution works out dim numbers, each a weighted sum of all C·p·p numbers of the patch plus a shift:

> token(i, j) = W · patch(i, j) + b, where patch(i, j) is C·p·p numbers and W is a dim × (C·p·p) matrix shared by all patches.

This is the same as laying every patch out as a vector and passing it through one shared [Linear](layer/Linear).

**The shapes, step by step.**

1. The input is (C, H, W).
2. After the convolution, (dim, H / p, W / p): a grid of patches, dim numbers each.
3. The grid is laid out row by row — left to right, top to bottom — into a sequence (N, dim), where N = (H / p) · (W / p).
4. With the class token, it goes first: (N + 1, dim).
5. The position table is added to every token, the class token included. The shape stays the same.

**Parameters.**

> convolution: dim · C · p · p + dim (without the bias, drop the last term); class token: dim; position table: (g · g + 1) · dim with the class token or g · g · dim without it, where g is pos_grid or the side of the picture's grid.

For ViT-B/16 (a 3×224×224 picture, patches of 16, dim 768): the convolution has 768 · 3 · 16 · 16 + 768 = 590,592, the class token 768, the table (14 · 14 + 1) · 768 = 151,296. 742,656 in all.

A sincos table is counted among the parameters too — the official DiT code counts it that way — but it does not learn.

**Starting values.**

- The convolution's weights are those of PyTorch's `nn.Conv2d`: random, and the smaller the more numbers a patch has.
- The class token starts at zeros.
- A learned table starts as small random numbers from a normal distribution with a standard deviation of 0.02.
- A sincos table is computed from a formula. Half the numbers of each row encode the patch's row, half its column. For a row or column number pos come first the sines sin(pos · ω), then the cosines cos(pos · ω), for a set of frequencies ω falling from 1 to almost 1/10,000. Nearby places get similar vectors, distant ones different vectors. The class token's row in such a table is zeros.

**Training.** The convolution's weights and shifts, the class token and a learned table all learn. A sincos table is frozen: no gradient — the correction training makes to each weight — is worked out for it.

**Stretching the table (pos_grid).** The patches' part of the table becomes a small g×g "picture" with dim channels, is stretched by bicubic interpolation — a smooth fit through neighbouring points — to the picture's grid, and is laid out again in rows. The class token's row is kept as it is.

**What the editor does.**

- It checks that a picture arrives, that the patch size divides its sides, and that the grid is square when there is a table.
- It works out the output's shape and the number of parameters and shows them on the node.
- If the network has no Input and starts with this layer, a fix adds an Input [1, 28, 28], or [3, 32, 32] when the CIFAR-10 dataset is chosen.
- On [export to PyTorch](train/export) the layer becomes a line like `PatchEmbed(in_channels=3, dim=64, patch=4, grid=8, cls_token=True, position='learned', bias=True, pos_grid=0)`, and the code of the `PatchEmbed` class is copied into the file whole.

```python
import torch
import torch.nn as nn

proj = nn.Conv2d(3, 64, kernel_size=4, stride=4)   # 4×4 patches, tokens of 64 numbers
x = torch.randn(1, 3, 32, 32)                      # one CIFAR-10 picture
tokens = proj(x).flatten(2).transpose(1, 2)        # an 8×8 grid → 64 tokens
print(tokens.shape)                                # torch.Size([1, 64, 64])
```

## Examples

### Simple example: a small ViT on CIFAR-10 {#example-simple}

The network tells what is in a 32×32 colour picture: a plane, a cat, a ship, or one of 7 more classes. Patch embedding cuts the picture into 4×4 patches — an 8×8 grid, 64 tokens of 64 numbers — and puts a class token in front: 65 tokens in all. The [Attention block](layer/AttentionBlock) lets every token look at all the others, the [MLP block](layer/MLPBlock) reworks every token on its own, and [LayerNorm](layer/LayerNorm) evens the numbers out. The connection from `norm` to `head` takes only the first token, the class token, and a [Linear](layer/Linear) gives 10 scores, one per class.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "patches", "type": "PatchEmbed", "params": {"patch_size": 4, "dim": 64, "cls_token": true, "position": "learned"}},
    {"id": "attn", "type": "AttentionBlock", "params": {"heads": 4}},
    {"id": "mlp", "type": "MLPBlock", "params": {"hidden": 128}},
    {"id": "norm", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "head", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["image", "patches"], ["patches", "attn"], ["attn", "mlp"], ["mlp", "norm"], ["norm", "head"], ["head", "out"]],
  "edge_settings": [{"source": "norm", "target": "head", "transform": "seq_pool", "params": {"mode": "first"}}],
  "train": {"dataset": "cifar10"},
  "expect": {"params": 41610, "out": [10], "shapes": {"patches": [65, 64], "head": [10]}}
}
```

After "Build" the `patches` node shows [65, 64] and 7,360 parameters: the convolution's 64 · 3 · 4 · 4 + 64 = 3,136, the class token's 64 and the position table's 65 · 64 = 4,160. The whole network has 41,610. Open the example, choose the CIFAR-10 dataset and press "Train"; the first time, the dataset is downloaded (about 170 MB). Then try patches of 8: the tokens drop to 4 · 4 + 1 = 17, the network computes faster, but sees the picture more coarsely.

### Advanced example: TripoSR's image encoder (DINO ViT-B/16) {#example-advanced}

TripoSR builds a 3-D model of an object from one photo. First the 512×512 photo is read by DINO, a ViT-B/16 transformer trained on 224×224 pictures, so its position table is made for a 14×14 grid. Setting `pos_grid` to 14 stores the table for that grid and stretches it to the picture's 32×32 grid. That gives 1,024 patch tokens and a class token: 1,025 tokens of 768 numbers. Then come 12 transformer layers (a [Block](layer/Repeat) ×12 of an attention block and an MLP block) and a [LayerNorm](layer/LayerNorm). In TripoSR those 1,025 tokens are then read by the triplane transformer.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [3, 512, 512]}},
    {"id": "patches", "type": "PatchEmbed", "params": {"patch_size": 16, "dim": 768, "cls_token": true, "position": "learned", "pos_grid": 14}},
    {"id": "layers", "type": "Repeat", "params": {"repeat": 12, "layers": [{"type": "AttentionBlock", "params": {"heads": 12, "eps": 1e-12}}, {"type": "MLPBlock", "params": {"hidden": 3072, "eps": 1e-12}}]}},
    {"id": "norm", "type": "LayerNorm", "params": {"last_axis": true, "eps": 1e-12}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["image", "patches"], ["patches", "layers"], ["layers", "norm"], ["norm", "out"]],
  "expect": {"params": 85798656, "out": [1025, 768], "shapes": {"patches": [1025, 768], "layers": [1025, 768]}}
}
```

The layer has 742,656 parameters — exactly as many as ViT-B/16 has on a 224×224 picture, because the table is stored for a 14×14 grid whatever the picture. With `pos_grid` at 0 the table would be made for a 32×32 grid and take (32 · 32 + 1) · 768 = 787,200 numbers instead of 151,296, and DINO's weights, trained on a 14×14 grid, would not fit it. The whole network has 85,798,656 parameters, more than 25 million, so you can build it and look at it, but not train it here. A mini version of TripoSR that does run is among the [flagships in the palette](canvas/palette).
