---
id: layer/TriplaneTransformer
title: Triplane transformer — fills the triplane from a picture
summary: The heart of TripoSR: triplane tokens look at each other again and again, and at the picture's tokens through cross-attention, and so turn into a description of the object in the photo.
group: layer/3d
order: 20
keywords: triplane transformer, TripoSR, 3D, attention, cross-attention, GroupNorm, GEGLU, image to 3D, image-to-3D, трансформер триплана, TriplaneTransformer
---

## What it is

The triplane transformer is the main part of TripoSR, a model that builds a 3-D object from a single photo. It takes two inputs: the starting triplane from [Triplane tokens](layer/TriplaneTokens), and a picture cut into tokens. A token is a vector of numbers describing one piece of the data: a cell of the triplane or a small square of the picture.

The layer refines every triplane token many times over. At each step the triplane tokens first look at each other: this is how the cells of the three planes agree on the object's shape. Then they look at the picture's tokens: this is how what the photo shows gets into the triplane. Finally, each token goes on its own through a small fully connected network.

"Looking" here means attention. For every pair of tokens the network works out how much one matters to the other, and a token receives a weighted mix of the others. When the tokens of one sequence look at the tokens of another, it is called cross-attention. What comes out is a triplane of the same shape as the one that came in, but now it describes the object in the picture.

## Why you need it

- **3-D reconstruction from one picture.** This is the core of TripoSR: in the real model it has 16 layers and over 329 million parameters. The ready-made design is the TripoSR flagship in the architecture library ([palette and flagships](canvas/palette)).
- **Learned tokens that read another sequence.** The second input can be any sequence of tokens (L, D): most often the picture's tokens after a [Patch embedding](layer/PatchEmbed) and an encoder.

When you do not need it:

- There is no triplane. If one ordinary sequence has to read another, build the same chain from separate blocks: an [Attention block](layer/AttentionBlock), a [Cross-attention block](layer/CrossAttentionBlock) and an [MLP block](layer/MLPBlock).
- The computer is weak and the triplane large. Attention compares every triplane token with every other one, and with 32 cells per side there are 3,072 tokens.

## How to use it

1. Find **Triplane transformer** in the palette, in the "3D" family, or type its name into the search box.
2. Draw the **first** connection from [Triplane tokens](layer/TriplaneTokens): this is the `triplane` input.
3. Draw the **second** from the picture's tokens, for example from a [Patch embedding](layer/PatchEmbed) or a picture encoder: this is the `image` input. The inputs differ only in the order of the connections: a new connection always goes last. Mix them up and the layer refines the picture's tokens instead of the triplane, and the output takes their shape. To change the order, delete both connections and draw them again.
4. Set the number of layers, the heads, the head size and the norm groups.
5. Connect the output to a [Triplane upsample](layer/TriplaneUpsample) and press **Build**: the right panel shows the output's shape and the number of parameters.

### Layers (layers) {#layers}

How many times in a row the block "the triplane's attention to itself → cross-attention to the picture → the fully connected part" repeats. 16 by default, as in TripoSR, at least 1.

- Every layer adds 18·I² + 2·C·I + 17·I parameters, where I = heads · head_dim and C is the size of a picture token. With the default settings and picture tokens of 768 numbers, that is over 20 million per layer.
- More layers mean the triplane tokens reread the picture and each other more times, but the network gets heavier and slower.
- For experiments on this server, take 1 to 4.

### Heads (heads) {#heads}

How many independent "heads" the attention is split into. 16 by default, at least 1.

- Each head compares tokens by its own set of head_dim numbers, so different heads can keep track of different things.
- The layer's inner width is I = heads · head_dim. By default that is 16 · 64 = 1,024. It need not match the size of a triplane token: on the way in and on the way out the layer moves tokens from one width to the other.
- Nothing has to divide here: any pair of heads and head_dim will do.

### Head size (head_dim) {#head_dim}

How many numbers each head has. 64 by default, at least 1. Together with "Heads" it sets the inner width I. Before tokens are compared, their product is divided by √head_dim, so the numbers do not grow with the size of the head. The real TripoSR uses heads of 64 numbers; the "TripoSR (mini)" flagship uses 16.

### Norm groups (groups) {#groups}

How many groups the numbers of a triplane token are split into by the group normalization at the layer's entrance. 32 by default, at least 1.

- Group normalization (GroupNorm) splits the numbers of every token into groups consecutive groups. For each group, the mean and spread are taken over all the triplane tokens of one example, and the numbers are brought to mean 0 and spread 1. Then each of the token's D numbers is multiplied by its own learned scale and gets its own learned shift, shared by all the tokens.
- The size of a triplane token has to divide by groups. Otherwise the build stops: "token size 64 does not divide by the 48 norm groups". The editor offers the two nearest divisors, here "Set “Norm groups” to 64" and "Set “Norm groups” to 32".
- groups = 1 means one group for all the token's numbers; groups equal to the token size means every number is normalized on its own.

## Limits

- **Exactly two inputs, in the order `triplane` → `image`.** The editor will not let you draw a third connection: "takes 2 inputs and has them all". If only one is connected, the build stops: "takes 2 inputs — “triplane”, “image” — but 1 is connected", with the hint "Connect them in this order: triplane → image". In the diagnosis the editor offers to connect an Input or another layer's output to the free input, or to add a new Input.
- **Both inputs are sequences of tokens (L, D).** The length and token size of the picture can be anything and need not match the triplane. If a picture (C, H, W) comes into an input, the "auto" connection reads it row by row: H tokens of C·W numbers ([picture as a sequence](edge/image_to_sequence)). Usually the picture is first cut into small squares by a [Patch embedding](layer/PatchEmbed).
- **The size of a triplane token divides by "Norm groups".** Otherwise there is an error and fixes to choose from; see [norm groups](#groups).
- **The output has the same shape as the `triplane` input.** The layer changes neither the number of tokens nor their size.
- **Weight.** The real TripoSR transformer (16 layers, 16 heads of 64, triplane tokens of 1,024 numbers, picture tokens of 768) has 329,535,488 parameters. A network of more than 25 million parameters is neither trained nor run on this server; you can only build it and look at it.
- **There is nothing to train "picture → 3-D" on here.** None of the datasets holds 3-D objects, and training here does not accept a network with two inputs (a picture and points). You can build it, [run it once](train/run-once) on random inputs and [export it to PyTorch](train/export).

## How it works

Notation: x is the triplane tokens, of shape (N, D), where N = 3·s²; c is the picture's tokens, of shape (M, C); I = heads · head_dim.

**Steps.**

1. **Group normalization** of x over groups groups of numbers, across all N tokens of the example (eps = 10⁻⁶). Shape (N, D).
2. **Projection in**: a Linear D → I applied to every token. This gives h of shape (N, I).
3. **The block**, repeated layers times; what is inside is below. The shape stays (N, I).
4. **Projection out**: a Linear I → D.
5. **A residual connection around the whole layer**: output = x + the result of step 4. Shape (N, D).

**Inside the block** there are three steps. Each has its own LayerNorm (LN) in front, and after each the result is added to what was there before (a residual connection):

- attention to itself: h = h + Attention(LN(h), LN(h));
- cross-attention: h = h + Attention(LN(h), c), with keys and values taken from the picture's tokens;
- the GEGLU fully connected part: a Linear I → 8·I, whose result is cut in half into a and g of 4·I numbers each, and h = h + a Linear 4·I → I of a · GELU(g). GELU is a smooth activation function: it nearly silences negative numbers and leaves positive ones almost unchanged.

Attention is worked out for every head separately:

> Attention(h, c) = softmax(Q·Kᵀ / √head_dim) · V, where Q = h·W_q, K = c·W_k, V = c·W_v; the heads' answers are joined together and go through the output Linear I → I.

W_q, W_k and W_v have no shifts; the output Linear does. There is no mask: every triplane token sees all the triplane tokens and all the picture's tokens.

**Parameters.**

| Part | Parameters |
|---|---|
| GroupNorm | 2·D |
| Projections in and out | (D·I + I) + (I·D + D) |
| Attention to itself, in each layer | 4·I² + I |
| Cross-attention, in each layer | 2·I² + 2·C·I + I |
| GEGLU, in each layer | 12·I² + 9·I |
| Three LayerNorms, in each layer | 6·I |

In total, 3·D + 2·D·I + I + layers · (18·I² + 2·C·I + 17·I). For example, with D = 64, I = 64, C = 64 and two layers it is 8,448 + 2 · 83,008 = 174,464.

**Starting values.** The editor leaves them as they are: every Linear starts like PyTorch's `nn.Linear` — weights and shifts are drawn at random, evenly, from −1/√n to 1/√n, where n is the matrix's number of inputs. The scales of GroupNorm and LayerNorm start at 1 and their shifts at 0. The output projection is not zeroed, so from the very start the layer adds a random correction to the triplane.

**Training.** The gradient reaches both inputs: the triplane tokens through the residual connection and the attention, the picture's tokens through the keys and values of the cross-attention. So the starting triplane and the picture encoder in front of the transformer learn along with it.

**What the editor does.**

- It checks that exactly two inputs are connected and that both are sequences (L, D).
- It checks that the size of a triplane token divides by groups; it takes the size of a picture token by itself.
- It gives the output the shape of the `triplane` input and counts the parameters by the formula above.
- When exporting to PyTorch, the layer becomes the line `TriplaneTransformer(dim=…, context_dim=…, layers=…, heads=…, head_dim=…, groups=…)`, and the class and its blocks are copied into the model file.

```python
class TriplaneTransformer(nn.Module):
    def __init__(self, dim, context_dim, layers=16, heads=16, head_dim=64, groups=32):
        super().__init__()
        inner = heads * head_dim
        self.norm = nn.GroupNorm(groups, dim, eps=1e-6)
        self.proj_in = nn.Linear(dim, inner)
        self.blocks = nn.ModuleList([BasicTransformerBlock(inner, heads, head_dim, context_dim) for _ in range(layers)])
        self.proj_out = nn.Linear(inner, dim)

    def forward(self, x, context):                                      # x: (B, N, D), context: (B, M, C)
        h = self.proj_in(self.norm(x.transpose(1, 2)).transpose(1, 2))  # (B, N, I)
        for blk in self.blocks:
            h = blk(h, context)        # attention to itself, cross-attention, GEGLU
        return x + self.proj_out(h)    # (B, N, D)
```

## Examples

### Simple example: the triplane reads a picture {#example-simple}

A [Patch embedding](layer/PatchEmbed) cuts a 3×32×32 picture into 8×8 squares: 16 tokens of 32 numbers. [Triplane tokens](layer/TriplaneTokens) give a starting triplane of three 4 × 4 planes — 48 tokens of 64 numbers. One transformer layer with 4 heads of 16 numbers lets each of the 48 triplane tokens look at all 48 triplane tokens and at the picture's 16 tokens. The token sizes differ, 64 and 32: the cross-attention itself moves the picture's tokens to width 64.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [3, 32, 32], "name": "image"}},
    {"id": "patches", "type": "PatchEmbed", "params": {"patch_size": 8, "dim": 32}},
    {"id": "triplane", "type": "TriplaneTokens", "params": {"size": 4, "channels": 64}},
    {"id": "backbone", "type": "TriplaneTransformer", "params": {"layers": 1, "heads": 4, "head_dim": 16, "groups": 8}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["image", "patches"], ["patches", "triplane"], ["triplane", "backbone"], ["patches", "backbone"], ["backbone", "out"]],
  "expect": {"params": 97120, "out": [48, 64], "shapes": {"patches": [16, 32], "triplane": [48, 64], "backbone": [48, 64]}}
}
```

It has 97,120 parameters, and 87,360 of them are the transformer: 3 · 64 + 2 · 64 · 64 + 64 = 8,448 for the normalization and the two projections, and 18 · 64² + 2 · 32 · 64 + 17 · 64 = 78,912 for the block. Note the connections: `patches` is connected twice — to the Triplane tokens (only for the batch size) and as the transformer's second input. Unlike bare Triplane tokens, the output now depends on the picture: every triplane token has received a mix of its tokens.

### Advanced example: TripoSR in miniature {#example-advanced}

This is the same design as the "TripoSR (mini)" flagship in the library. A 3×64×64 picture is cut into 64 squares of 8×8, and a class token is added in front — 65 tokens of 64 numbers. Two layers of a picture encoder (an [Attention block](layer/AttentionBlock) and an [MLP block](layer/MLPBlock), repeated by a [Repeat block](layer/Repeat)) and a [LayerNorm](layer/LayerNorm) give the picture's tokens. A two-layer triplane transformer fills in a triplane of three 8 × 8 planes (192 tokens). Then a [Triplane upsample](layer/TriplaneUpsample) gives three 16 × 16 planes of 8 features, a [Triplane sample](layer/TriplaneSample) finds 24 features for each of 256 points, and a small MLP with [SiLU](layer/SiLU) gives 4 numbers per point: the density and the colour.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [3, 64, 64], "name": "image"}},
    {"id": "patches", "type": "PatchEmbed", "params": {"patch_size": 8, "dim": 64, "cls_token": true, "position": "learned", "pos_grid": 0}},
    {"id": "image_layers", "type": "Repeat", "params": {"repeat": 2, "layers": [{"type": "AttentionBlock", "params": {"heads": 4, "causal": false, "k_bias": true, "eps": 1e-6}}, {"type": "MLPBlock", "params": {"hidden": 128, "activation": "gelu", "eps": 1e-6}}]}},
    {"id": "image_tokens", "type": "LayerNorm", "params": {"last_axis": true, "eps": 1e-6}},
    {"id": "triplane", "type": "TriplaneTokens", "params": {"size": 8, "channels": 64}},
    {"id": "backbone", "type": "TriplaneTransformer", "params": {"layers": 2, "heads": 4, "head_dim": 16, "groups": 8}},
    {"id": "planes", "type": "TriplaneUpsample", "params": {"out_channels": 8}},
    {"id": "points", "type": "Input", "params": {"shape": [256, 3], "name": "points"}},
    {"id": "sample", "type": "TriplaneSample", "params": {"radius": 0.87}},
    {"id": "mlp_in", "type": "Linear", "params": {"out_features": 32, "per_token": true}},
    {"id": "mlp_act", "type": "SiLU", "params": {}},
    {"id": "mlp_hidden", "type": "Repeat", "params": {"repeat": 2, "layers": [{"type": "Linear", "params": {"out_features": 32, "per_token": true}}, {"type": "SiLU", "params": {}}]}},
    {"id": "density_rgb", "type": "Linear", "params": {"out_features": 4, "per_token": true}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["image", "patches"], ["patches", "image_layers"], ["image_layers", "image_tokens"], ["image_tokens", "triplane"], ["triplane", "backbone"], ["image_tokens", "backbone"], ["backbone", "planes"], ["planes", "sample"], ["points", "sample"], ["sample", "mlp_in"], ["mlp_in", "mlp_act"], ["mlp_act", "mlp_hidden"], ["mlp_hidden", "density_rgb"], ["density_rgb", "out"]],
  "expect": {"params": 275500, "out": [256, 4], "shapes": {"image_tokens": [65, 64], "triplane": [192, 64], "backbone": [192, 64], "planes": [3, 8, 16, 16], "sample": [256, 24]}}
}
```

It has 275,500 parameters, and 174,464 of them are the triplane transformer: more than everything else put together. The real TripoSR is the same: of its 418,685,036 parameters (as the library's flagship counts them), 329,535,488 belong to the triplane transformer. Each further transformer layer would add another 83,008 parameters. The network has two inputs, a picture and points, so training here will not accept it. Press "Run once": the network makes one pass on random inputs and shows an output of shape 256 × 4 — its mean, spread, smallest and largest number.
