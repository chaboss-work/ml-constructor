---
id: layer/TriplaneUpsample
title: Triplane upsample — from tokens back to planes
summary: Lays triplane tokens back out into three planes and makes each twice as fine with a transposed convolution: (3·s², C) → (3, features, 2s, 2s).
group: layer/3d
order: 30
keywords: triplane upsample, TripoSR, 3D, triplane, transposed convolution, ConvTranspose2d, upsample, planes, увеличение триплана, TriplaneUpsample
---

## What it is

Triplane upsample turns a sequence of triplane tokens back into three planes and makes each of them twice as fine. A triplane is three planes at right angles, xy, xz and yz, divided into cells, with a feature vector in every cell (more in [Triplane tokens](layer/TriplaneTokens)). While a transformer works on the triplane, it is kept as a sequence: one token per cell. This layer puts the tokens back in their places, and planes of s × s cells become planes of 2s × 2s.

The planes are enlarged by a transposed convolution. An ordinary convolution slides a small window (the kernel) over a picture and, at every position, adds the numbers under the window up with weights into one number. A transposed one does the opposite: from every input number it paints a whole window in the output. Here the window is 2 × 2 and the step is 2, so every cell turns into its own 2 × 2 square of new cells, and the squares do not overlap. Along the way the layer changes the number of features in a cell: for example, it makes 40 out of 1,024 numbers.

## Why you need it

- **The last step before the triplane is read in TripoSR.** The transformer gives a triplane of 32 × 32 cells with 1,024 numbers each, and this layer makes three 64 × 64 planes of 40 features out of it. The detail doubles, and every cell becomes far more compact. Planes like these are read by a [Triplane sample](layer/TriplaneSample), and the small network after it turns the features into a point's density and colour.
- **The move from the "sequence" form to the "planes" form.** Transformers like a sequence of tokens (L, D), while reading features at points is easiest from planes (3, C, H, W). This layer is the bridge between them.

When you do not need it:

- The planes are already there, with shape (3, C, H, W). Then go straight to a [Triplane sample](layer/TriplaneSample).
- You need to enlarge an ordinary picture, not a triplane. That is what [ConvTranspose2d](layer/ConvTranspose2d) is for: the same operation is inside this layer, only applied to three planes at once.

## How to use it

1. Find **Triplane upsample** in the palette, in the "3D" family, or type its name into the search box.
2. Draw a connection into it from a [Triplane transformer](layer/TriplaneTransformer), from [Triplane tokens](layer/TriplaneTokens), or from another layer that gives triplane tokens (3·s², C).
3. Set "Features per plane".
4. Connect the output, as the **first** connection, to a [Triplane sample](layer/TriplaneSample). The points will be its second connection.
5. Press **Build**. The right panel shows the output's shape (3, features, 2s, 2s) and the number of parameters.

### Features per plane (out_channels) {#out_channels}

How many numbers each cell of the new planes will hold. 40 by default, as in TripoSR, at least 1.

- A [Triplane sample](layer/TriplaneSample) will then give every point that many features from each of the three planes: with 40 that is 3 · 40 = 120 numbers per point. That is how many inputs the first Linear after the sample will have.
- The layer has 4·C·out_channels + out_channels parameters, where C is the size of an input token.
- Fewer features mean more compact planes and a smaller network after the sample. More mean a richer description of each cell. The "TripoSR (mini)" flagship uses 8.

## Limits

- **The input is triplane tokens (L, C) with L = 3·s² for a whole number s:** 3, 12, 27, 48, 75, 192, 768, 3,072… With any other length the build stops: "100 tokens are not three square planes".
- **The layer will not take a picture or a vector.** The "auto" connection usually finds nothing that fits, and the build stops with the error "no automatic transform fits".
- **The layer does not check the order of the tokens.** It assumes they come plane after plane, row after row — the way [Triplane tokens](layer/TriplaneTokens) and the [Triplane transformer](layer/TriplaneTransformer) give them. It lays out any other sequence of a suitable length the same way, without knowing what it means.
- **The enlargement is always exactly twofold, and the planes are always square.** You cannot set another factor.
- **The three planes are enlarged with the same weights.**
- **Size.** With TripoSR's settings (tokens of 1,024 numbers, 40 features) the layer has 163,880 parameters. A network of more than 25 million parameters cannot be trained on this server.
- **There is nothing to train a 3-D network on here.** None of the datasets holds 3-D objects. A network with this layer can be built, [run once](train/run-once) and [exported to PyTorch](train/export).

## How it works

Call the input X, of shape (3·s², C), and "Features per plane" O.

**Steps.**

1. The input (3·s², C).
2. The tokens are laid out into planes and cells: (3, s, s, C). Token number p·s² + i·s + j goes to plane p, row i, column j.
3. The features are moved to the front: (3, C, s, s). These are now three pictures of C channels. A channel is one layer of a picture's features, like the red, green or blue of a colour photo.
4. Each plane separately, but with the same weights, goes through a transposed convolution with a 2 × 2 window and step 2: (C, s, s) → (O, 2s, 2s).
5. The planes are put back together: output (3, O, 2s, 2s).

> Y[p, o, 2i + a, 2j + b] = β[o] + Σ_c W[c, o, a, b] · X[p, c, i, j], where a and b are 0 or 1.

So every cell (i, j) becomes a 2 × 2 square, and each of the square's four cells has its own C → O matrix, applied to one and the same feature vector. Neighbouring squares do not overlap, so this layer does not smooth the transitions between cells. Mixing neighbouring cells smoothly is left to the [Triplane sample](layer/TriplaneSample).

**Parameters.** The weights W are C · O · 2 · 2 numbers, the shifts β are O. In total, 4·C·O + O. That is 4,112 for C = 64 and O = 16, and 163,880 for C = 1,024 and O = 40.

**Starting values.** The editor leaves them as they are: the layer starts like PyTorch's `nn.ConvTranspose2d`. Weights and shifts are drawn at random, evenly, from −1/√n to 1/√n, and for a transposed convolution PyTorch takes n = 4·O, not the number of inputs.

**Training.** Every token gets the gradient from its 2 × 2 square and passes it further back, to the transformer and the triplane tokens. W and β learn from all three planes at once.

**What the editor does.**

- It checks that the input is a sequence and that its length is 3·s² for a whole number s.
- It works out the output's shape (3, O, 2s, 2s) and the number of parameters.
- When exporting to PyTorch, the layer becomes the line `TriplaneUpsample(in_channels=…, out_channels=…, planes=3)`, and the class itself is copied into the model file.

```python
class TriplaneUpsample(nn.Module):
    def __init__(self, in_channels=1024, out_channels=40, planes=3):
        super().__init__()
        self.planes = int(planes)
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)

    def forward(self, x):                                   # x: (B, 3·s², C)
        b, n, c = x.shape
        s = int(round((n // self.planes) ** 0.5))
        h = x.reshape(b, self.planes, s, s, c).permute(0, 1, 4, 2, 3).reshape(b * self.planes, c, s, s)
        h = self.upsample(h)                                # (B·3, O, 2s, 2s)
        return h.reshape(b, self.planes, *h.shape[1:])      # (B, 3, O, 2s, 2s)
```

## Examples

### Simple example: tokens become planes {#example-simple}

192 tokens of 64 numbers come in — this is what the output of a triplane transformer with three 8 × 8 planes looks like. The layer lays them out into planes and enlarges them: three 16 × 16 planes of 16 features come out.

```mlc-graph
{
  "nodes": [
    {"id": "tokens", "type": "Input", "params": {"shape": [192, 64]}},
    {"id": "planes", "type": "TriplaneUpsample", "params": {"out_channels": 16}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["tokens", "planes"], ["planes", "out"]],
  "expect": {"params": 4112, "out": [3, 16, 16, 16], "shapes": {"planes": [3, 16, 16, 16]}}
}
```

It has 4 · 64 · 16 + 16 = 4,112 parameters. Press "Build" and the editor shows an output of shape (3, 16, 16, 16). Give the input 100 tokens instead of 192 and the build stops: 100 tokens do not make three square planes.

### Advanced example: from a picture to triplane planes {#example-advanced}

This is the first half of TripoSR, from the photo to the finished planes. A [Patch embedding](layer/PatchEmbed) cuts a 3×64×64 picture into 64 squares of 8×8 and adds a class token in front — 65 tokens of 48 numbers. A picture encoder of two "[Attention block](layer/AttentionBlock) + [MLP block](layer/MLPBlock)" pairs in a [Repeat block](layer/Repeat) and a [LayerNorm](layer/LayerNorm) give the picture's tokens. A two-layer [Triplane transformer](layer/TriplaneTransformer) uses them to fill in a triplane of three 8 × 8 planes of 64 numbers. The triplane upsample lays it out into three 16 × 16 planes of 16 features — exactly what a [Triplane sample](layer/TriplaneSample) reads next.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [3, 64, 64], "name": "image"}},
    {"id": "patches", "type": "PatchEmbed", "params": {"patch_size": 8, "dim": 48, "cls_token": true}},
    {"id": "encoder", "type": "Repeat", "params": {"repeat": 2, "layers": [{"type": "AttentionBlock", "params": {"heads": 4, "eps": 1e-6}}, {"type": "MLPBlock", "params": {"hidden": 96, "eps": 1e-6}}]}},
    {"id": "image_tokens", "type": "LayerNorm", "params": {"last_axis": true, "eps": 1e-6}},
    {"id": "triplane", "type": "TriplaneTokens", "params": {"size": 8, "channels": 64}},
    {"id": "backbone", "type": "TriplaneTransformer", "params": {"layers": 2, "heads": 4, "head_dim": 16, "groups": 8}},
    {"id": "planes", "type": "TriplaneUpsample", "params": {"out_channels": 16}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["image", "patches"], ["patches", "encoder"], ["encoder", "image_tokens"], ["image_tokens", "triplane"], ["triplane", "backbone"], ["image_tokens", "backbone"], ["backbone", "planes"], ["planes", "out"]],
  "expect": {"params": 237216, "out": [3, 16, 16, 16], "shapes": {"patches": [65, 48], "image_tokens": [65, 48], "triplane": [192, 64], "backbone": [192, 64], "planes": [3, 16, 16, 16]}}
}
```

It has 237,216 parameters in all. The upsample's share is the same 4,112 as in the simple example: the input token size (64) and the number of features (16) are the same, and the weights do not depend on the number of cells. The picture's tokens here have 48 numbers and the triplane's 64: the transformer takes the picture's width by itself. This network cannot be trained here: its output (3, 16, 16, 16) does not match its input and does not look like class scores. Press "Run once" to pass a random picture through it and see the numbers that come out, or export it to PyTorch.
