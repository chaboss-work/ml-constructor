---
id: layer/Unpatchify
title: Unpatchify — patch tokens back into a picture
summary: Puts a sequence of patch tokens back together into a picture (C, H, W), laying each token out as a small square of pixels; the layer has no weights.
group: layer/vision
order: 20
keywords: unpatchify, patches to image, tokens to pixels, picture from tokens, DiT, masked autoencoder, MAE
---

## What it is

Some transformers answer with a picture. DiT, for example, tells for every pixel of a noisy picture how much noise is in it. Inside, though, a transformer works on a sequence of tokens, one per patch — one small square piece of the picture. Unpatchify does the reverse of [Patch embedding](layer/PatchEmbed): it turns the tokens back into a picture.

The layer takes N tokens, lays each one out as a p×p square of pixels with c channels, and places the squares in a grid row by row — left to right, top to bottom. 49 tokens of 16 numbers, with patches of 4 and one channel, give a 28×28 picture. The grid is usually square; for a picture that is not, you set the number of rows.

The layer has no weights: it computes nothing and only moves numbers around. So every token must already hold exactly p·p·c numbers. Usually a [Linear](layer/Linear) that works on each token separately prepares them just before it.

## Why you need it

- **DiT's last step.** [DiT](layer/DiTBlock) blocks remove the noise from patch tokens, a Linear turns each token into the pixels of its patch, and Unpatchify puts them together into a picture of the noise.
- **A transformer autoencoder.** Picture → patches → attention → each patch's pixels → picture. Masked autoencoders are built this way.
- **FLUX-style designs.** After the joint sequence [text; picture], [Slice tokens](layer/SliceTokens) keeps only the picture's tokens, and Unpatchify puts them together into a picture.

When not to use it:

- If the network answers with classes or a number, it needs no picture at the end.
- A [U-Net](layer/UNet2D) and networks of convolutions ([Conv2d](layer/Conv2d)) already work on a picture and have no patches.
- If you only need to change the shape and the patch order does not matter, a connection can do it: [Fold into an image](edge/to_image) and [Reshape](edge/reshape). They lay the numbers out in a row, not in squares.

## How to use it

1. Find **Unpatchify** in the palette on the left, in the "Vision" family, or type its name into the search box. A click puts the layer on the canvas.
2. Draw a connection from a layer that gives a sequence (N, F). Usually that is a [Linear](layer/Linear) with "Every position (last axis)" on and p·p·c outputs.
3. Set the patch size and the channels so that p·p·c equals F. If the picture that was cut into patches was not square, set the number of rows too.
4. Draw a connection to the [Output](layer/Output) and switch on its "Any shape (a picture, a latent…)".
5. Press **Build**. The node shows the picture's shape (c, H, W).

A ready network with this layer — DiT — is in the palette, under "Flagships: images, 3D, sound, vision" ([the palette and the flagships](canvas/palette)).

### Patch size (patch_size) {#patch_size}

The side of the square each token is laid out as, in pixels. 2 by default, as in DiT; at least 1.

It usually equals the Patch embedding's patch size at the start of the network: then the picture comes out the same size as it went in. The layer itself knows nothing about the Patch embedding and takes the size from this setting only. The output picture is as many pixels high as there are rows times p, and as wide as there are columns times p: 49 tokens are a 7×7 grid, and with patches of 4 that is 28×28.

### Image channels (channels) {#channels}

How many channels the output picture has. 4 by default — the number of channels in Stable Diffusion's and DiT's latent; at least 1.

Use 1 for MNIST digits and 3 for colour pictures. The token size must be exactly p·p·c. It is easiest to pick the patch and the channels first, then give the Linear before the layer exactly that many outputs: 16 for patches of 4 and one channel, 32 for patches of 2 and eight channels.

### Rows of patches (rows) {#rows}

How many rows of patches the output picture has. 0 by default: as many rows as columns, so the picture comes out square.

Set a number when the picture that was cut into patches was not square. A 32×96 picture with patches of 16 is 2 rows of 6 patches, 12 tokens in all. 12 patches do not form a square, but with 2 rows the layer puts them back: 2 rows of 12 / 2 = 6 columns.

Use as many rows as there were when the picture was cut: its height divided by the patch size. With another number that divides N the network builds too, but the patches land in the wrong places.

## Limits

- **The input must be a sequence (N, F).** The layer takes neither a picture nor a vector.
- **The token size equals p·p·c.** Otherwise the build stops with the error "each token must hold p×p×c = … numbers (patch × patch × channels), got F" and a hint to fit the channels.
- **The tokens form a grid.** While the number of rows is not set, there must be as many tokens as a square has cells: 16, 49, 64, 256… Otherwise the error is "12 patches do not form a square: that takes 9 or 16". With a number of rows set, the tokens must split into that many equal rows.
- **One token per patch.** The class token and any text tokens must be gone before this layer: leave the Patch embedding's class token off, or cut the extra tokens away with [Slice tokens](layer/SliceTokens).
- **No weights.** The layer cannot fit the token size by itself — the layer before it does that.
- **The order of numbers in a token.** The layer reads a token's numbers as: row within the patch, then column, then channel — channels last, as in DiT. The [Read the image as a sequence](edge/image_to_sequence) connection in its patches mode puts the channels first. With one channel the two orders are the same; with several they are not: put Unpatchify straight after such a connection and the channels get mixed up. If at least one learning layer stands between them, it learns the right order by itself.
- **An Output with "Any shape".** Without it the [Output](layer/Output) expects a vector of class scores, and an "auto" connection silently flattens the picture into a long vector.

## How it works

**Moving numbers.** Say the N tokens lie in a grid of gh rows and gw columns, gh · gw = N (in a square gh = gw = √N). Each token holds p · p · c numbers. Token number k = i · gw + j stands for the patch in row i and column j. Inside a token the numbers go by the pixel's row in the patch py, its column px and the channel ch. The layer puts every number in its place:

> pixel(ch, i · p + py, j · p + px) = token(i · gw + j)[(py · p + px) · c + ch]

Nothing is added or multiplied: every number just moves to its place.

**The shapes, step by step.**

1. The input is (N, p · p · c).
2. Each token is split into (p, p, c) and the N tokens into a gh×gw grid: (gh, gw, p, p, c).
3. The axes are reordered into (c, gh, p, gw, p): channel, patch row, row within the patch, patch column, column within the patch.
4. Neighbouring axes are merged: (c, gh · p, gw · p).

**Parameters.** 0. The layer learns nothing.

**Training.** The gradient — the correction training makes to each weight — passes back through the layer unchanged, only moved back into token order. The layer before it learns: the Linear that makes pixels out of tokens.

**What the editor does.**

- It checks that a sequence arrives, that the token size equals p·p·c and that the tokens form a grid.
- If they do not, [Problems](check/diagnosis) offers several ways out: put the patches together as a rectangle — the way the Patch embedding cut them, or without one the nearest to a square; fold the picture another way on the connection before it is cut, so that it becomes square; or put a [learnable projection](edge/project) on the connection. A wrong token size can be put right in the layer before Unpatchify, with a projection like that, or with the number of channels. If a whole picture arrives instead of tokens, a button puts a [Patch embedding](layer/PatchEmbed) in front of the layer to cut it.
- It works out the output picture's shape and shows it on the node.
- On [export to PyTorch](train/export) the layer becomes the line `Unpatchify(patch=2, channels=4)` — with a number of rows, `Unpatchify(patch=2, channels=4, rows=2)` — and the code of the `Unpatchify` class is copied into the file whole.

```python
import torch

x = torch.randn(1, 49, 16)        # 49 tokens of 4 · 4 · 1 = 16 numbers
b, n, _ = x.shape
gh, gw, p, c = 7, 7, 4, 1         # 7 rows of 7 patches, patches of 4, one channel
img = x.reshape(b, gh, gw, p, p, c).permute(0, 5, 1, 3, 2, 4).reshape(b, c, gh * p, gw * p)
print(img.shape)                  # torch.Size([1, 1, 28, 28])
```

## Examples

### Simple example: a patch autoencoder for MNIST {#example-simple}

The network learns to repeat a digit. Patch embedding cuts the 28×28 picture into 7×7 patches — a 4×4 grid, 16 tokens — and squeezes each patch's 49 pixels into 32 numbers. The [Attention block](layer/AttentionBlock) lets the patches share what they know. A [Linear](layer/Linear) with "Every position" on turns each token back into 7 · 7 = 49 pixels, and Unpatchify puts the 16 patches together into a 28×28 picture.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "patches", "type": "PatchEmbed", "params": {"patch_size": 7, "dim": 32}},
    {"id": "attn", "type": "AttentionBlock", "params": {"heads": 4}},
    {"id": "to_pixels", "type": "Linear", "params": {"out_features": 49, "per_token": true}},
    {"id": "unpatchify", "type": "Unpatchify", "params": {"patch_size": 7, "channels": 1}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["image", "patches"], ["patches", "attn"], ["attn", "to_pixels"], ["to_pixels", "unpatchify"], ["unpatchify", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 8017, "out": [1, 28, 28], "shapes": {"patches": [16, 32], "to_pixels": [16, 49], "unpatchify": [1, 28, 28]}}
}
```

After "Build" the nodes show the shapes [16, 32] → [16, 49] → [1, 28, 28]. Unpatchify has 0 parameters; the whole network has 8,017. There is one input and the output has the input's shape, so the editor teaches the network to rebuild the picture and measures the error as the mean squared difference of the pixels. After every epoch it shows 8 digits from the dataset and the network's 8 copies of them. Try patches of 4 (the Linear then needs 16 outputs): there are 49 tokens, the network computes more slowly, and the squeeze gets weaker — 16 pixels into 32 numbers.

### Advanced example: the output of the library's mini DiT {#example-advanced}

This is the mini version of the DiT flagship from the palette. The network takes a noisy 4×8×8 latent, a diffusion timestep and a class. Patch embedding cuts the latent into 2×2 patches — 16 tokens of 64 numbers — with a fixed sincos position table. The timestep and the class become vectors and are added up into one condition. Two [DiT](layer/DiTBlock) blocks and an [Adaptive LayerNorm](layer/AdaLayerNorm) work by that condition. Then a Linear makes 2 · 2 · 8 = 32 numbers out of each token, and Unpatchify with 8 channels puts them together into an 8×8×8 picture.

```mlc-graph
{
  "nodes": [
    {"id": "latent", "type": "Input", "params": {"shape": [4, 8, 8], "name": "noisy latent"}},
    {"id": "patches", "type": "PatchEmbed", "params": {"patch_size": 2, "dim": 64, "cls_token": false, "position": "sincos"}},
    {"id": "timestep", "type": "Input", "params": {"shape": [1], "name": "timestep"}},
    {"id": "t_embed", "type": "TimestepEmbedding", "params": {"dim": 64, "freq_dim": 256}},
    {"id": "label", "type": "Input", "params": {"shape": [1], "name": "class"}},
    {"id": "y_embed", "type": "Embedding", "params": {"num_embeddings": 11, "embedding_dim": 64}},
    {"id": "condition", "type": "Add", "params": {}},
    {"id": "blocks", "type": "Repeat", "params": {"repeat": 2, "layers": [{"type": "DiTBlock", "params": {"heads": 4, "mlp_ratio": 4.0}}]}},
    {"id": "final_norm", "type": "AdaLayerNorm", "params": {}},
    {"id": "final", "type": "Linear", "params": {"out_features": 32, "per_token": true}},
    {"id": "unpatchify", "type": "Unpatchify", "params": {"patch_size": 2, "channels": 8}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["latent", "patches"], ["timestep", "t_embed"], ["label", "y_embed"], ["t_embed", "condition"], ["y_embed", "condition"], ["patches", "blocks"], ["condition", "blocks"], ["blocks", "final_norm"], ["condition", "final_norm"], ["final_norm", "final"], ["final", "unpatchify"], ["unpatchify", "out"]],
  "expect": {"params": 183200, "out": [8, 8, 8], "shapes": {"patches": [16, 64], "final": [16, 32], "unpatchify": [8, 8, 8]}}
}
```

After "Build" you see [16, 64] after the Patch embedding, [16, 32] after the Linear and [8, 8, 8] after Unpatchify; the whole network has 183,200 parameters. The output has 8 channels while the input has 4 — and so does the real DiT-XL/2 this flagship copies. That is why this network does not train here: to learn diffusion, the output must have the noisy input's shape. You can build it, run it once on random inputs ("Run once") and [export](train/export) it. A similar network that learns to draw MNIST digits is worked through in the [DiT block](layer/DiTBlock#example-advanced) section.
