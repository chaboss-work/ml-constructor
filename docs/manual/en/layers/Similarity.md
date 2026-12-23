---
id: layer/Similarity
title: Similarity (CLIP) — how well a picture matches a text
summary: Compares a picture's embedding with a text's embedding by the angle between them and gives one number, a score of how well they match, as CLIP does.
group: layer/vision
order: 30
keywords: similarity, CLIP, cosine, cosine similarity, temperature, logit scale, image and text, embedding, zero-shot
---

## What it is

An embedding is a vector — a row of numbers — that describes a thing: a picture, a word, a phrase. Similar things get similar vectors. CLIP has two halves: one reads the picture and gives its vector, the other reads the text and gives a vector of the same length. The Similarity layer compares the two vectors and gives one number: the bigger it is, the better the text matches the picture.

The layer compares the vectors' directions, not their lengths. First it shrinks or stretches each vector to a length of 1, then works out the cosine of the angle between them: 1 means the vectors point the same way, 0 at a right angle, −1 in opposite directions. Finally the cosine is multiplied by a factor called the temperature. It learns along with the network.

## Why you need it

- **CLIP-style models.** Searching pictures by text and texts by picture: the higher the score, the better the pair.
- **Classifying with no training examples (zero-shot).** A picture is compared with several captions — "a photo of a cat", "a photo of a dog" — and the caption with the highest score wins. The layer compares one pair at a time.
- **Taking CLIP apart.** The CLIP flagship in the palette is built with this layer.

When not to use it:

- If you want to train a network to match pictures and texts right here — the constructor has no such training. A network with this layer can be built, run and [exported to PyTorch](train/export), and trained with your own code.
- If two vectors need to be combined rather than compared, use [Concat](layer/Concat) or [Add](layer/Add).

## How to use it

1. Find **Similarity (CLIP)** in the palette on the left, in the "Vision" family, or type its name into the search box. A click puts the layer on the canvas.
2. Draw the first connection from the picture's branch — it goes into the "image" input. Draw the second from the text's branch, into "text". After "Build" the connections carry labels with the inputs' names.
3. Both branches must end in vectors of the same length. Usually each ends in a [Linear](layer/Linear) with the same number of outputs, called a projection.
4. Turn a sequence of tokens into one vector first: set its connection to [Sequence → one vector](edge/seq_pool). For a picture the first token — the class token — is taken; CLIP takes a text's last token; the mean works too.
5. Draw a connection to the [Output](layer/Output). The score is a vector of one number, so the Output needs no settings.
6. Press **Build**.

A ready network with this layer — CLIP — is in the palette, under "Flagships: images, 3D, sound, vision" ([the palette and the flagships](canvas/palette)).

### Temperature (log) (logit_scale) {#logit_scale}

The logarithm of the factor the cosine is multiplied by: score = cosine · e to the power of this number. 2.6592 by default — CLIP's starting value: it is log(1 / 0.07), and the factor e^2.6592 ≈ 14.3. So at the start the scores lie between −14.3 and 14.3.

The setting has no bounds. It is a starting value: from there the number learns with the network. The bigger the factor, the sharper the difference between scores: if you then pick the best caption with a [Softmax](layer/Softmax), the pick is more confident. At 0 the factor is 1, and the score is the plain cosine, from −1 to 1.

The logarithm is stored instead of the factor itself because e to any power is above zero: however the number changes in training, the factor never turns negative.

## Limits

- **Exactly two inputs, both vectors.** With one connection or three the build stops with an error: the layer takes 2 inputs, "image" and "text", and a different number of connections is attached. A hint gives the order, and the editor offers fixes: connect a fitting source or remove the extra connection.
- **Vectors of one length.** Otherwise the error is "the image and the text embeddings must have the same size, got a and b", with a hint to give both projections the same output size.
- **A sequence must be reduced by hand.** If a sequence (L, D) arrives, an "auto" connection flattens it into one long vector of L·D numbers instead of taking the class token. Set the connection to "Sequence → one vector" in the mode you need.
- **The order of the connections does not change the score.** The cosine is the same both ways, so swapped "image" and "text" give the same number — only the labels on the connections change.
- **One pair per example.** The layer compares the i-th picture of a batch only with the i-th text. The real CLIP compares every picture of a batch with every text while it trains — the layer builds no such table of scores.
- **It does not train here.** A network with this layer has two inputs, and a network with several inputs trains here only as a diffusion model. You can build it, run it once on random inputs ("Run once") and export it.
- **The temperature has no ceiling.** The layer sets no upper bound on it: in training the factor can grow as large as it likes.

## How it works

**The computation.** Let a be the picture's vector and b the text's, both of length D, and s the temperature (logit_scale).

> â = a / |a|, b̂ = b / |b|; score = (â₁ · b̂₁ + â₂ · b̂₂ + … + â_D · b̂_D) · e^s

Here |a| is the vector's length: the square root of the sum of its numbers squared. Divided by their lengths, both vectors have a length of 1, and the sum of their numbers' products equals the cosine of the angle between them.

**Shapes.** The "image" input (D) and the "text" input (D) → the output (1).

**Parameters.** One — the temperature s itself. The real CLIP ViT-L/14, for example, has 427,616,513 parameters, and one of them is this temperature.

**Starting values.** s equals the setting, 2.6592 by default.

**Training.** s learns, and through the layer the gradient — the correction training makes to each weight — flows into both branches: into the weights of the picture half and of the text half.

**What the editor does.**

- It checks that exactly two connections are attached, that both carry vectors and that their lengths are equal.
- After "Build" it labels the connections with the inputs' names: "image" and "text".
- When the number of connections is wrong, it offers fixes.
- On [export to PyTorch](train/export) the layer becomes the line `Similarity(logit_scale=2.6592)`, and the code of the `Similarity` class is copied into the file whole.

```python
import torch
import torch.nn.functional as F

a = torch.randn(1, 32)                  # the picture's embedding
b = torch.randn(1, 32)                  # the text's embedding
s = torch.tensor(2.6592)                # logit_scale
score = (F.normalize(a, dim=-1) * F.normalize(b, dim=-1)).sum(-1, keepdim=True) * s.exp()
print(score.shape)                      # torch.Size([1, 1])
```

## Examples

### Simple example: the shortest CLIP design {#example-simple}

The network scores whether a text matches a picture. The picture's branch is one [Linear](layer/Linear) straight from the pixels: an "auto" connection flattens the 3×32×32 picture into a vector, and the Linear squeezes it to 32 numbers. The text's branch: 16 token numbers → an [Embedding](layer/Embedding) (a vocabulary of 128 tokens, 32 numbers each) → the mean over the tokens on a "Sequence → one vector" connection → a Linear down to 32 numbers. Similarity compares the two vectors and gives one number.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [3, 32, 32], "name": "image"}},
    {"id": "image_proj", "type": "Linear", "params": {"out_features": 32}},
    {"id": "text", "type": "Input", "params": {"shape": [16], "name": "text"}},
    {"id": "tokens", "type": "Embedding", "params": {"num_embeddings": 128, "embedding_dim": 32}},
    {"id": "text_proj", "type": "Linear", "params": {"out_features": 32}},
    {"id": "score", "type": "Similarity", "params": {}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["image", "image_proj"], ["text", "tokens"], ["tokens", "text_proj"], ["image_proj", "score"], ["text_proj", "score"], ["score", "out"]],
  "edge_settings": [{"source": "tokens", "target": "text_proj", "transform": "seq_pool", "params": {"mode": "mean"}}],
  "expect": {"params": 103489, "out": [1], "shapes": {"image_proj": [32], "tokens": [16, 32], "text_proj": [32], "score": [1]}}
}
```

After "Build" both branches end in vectors [32], and the layer gives [1] and adds 1 parameter, the temperature. The whole network has 103,489 parameters, almost all of them in the Linear from the pixels: 3 · 32 · 32 · 32 + 32 = 98,336. This network cannot train here: it has two inputs. "Run once" feeds two random pictures and two random texts and shows the output's shape and the numbers that came out. Try swapping the order of the connections into `score`: the labels on the connections change, and the score stays the same.

### Advanced example: the library's mini CLIP {#example-advanced}

This is the mini version of the CLIP flagship from the palette: two small transformer halves. The picture: a [Patch embedding](layer/PatchEmbed) cuts it into 8×8 patches with no bias and puts a class token in front — 17 tokens of 64 numbers. Then a [LayerNorm](layer/LayerNorm), 2 transformer layers (a [Block](layer/Repeat) of an attention block and an MLP block), the class token taken on a "first" connection, another LayerNorm, and a Linear down to 32 numbers with no bias. The text: 16 tokens → an Embedding → a [position table](layer/PositionEmbedding) → 2 transformer layers in which every token sees only itself and the tokens before it → a LayerNorm → the last token taken on a "last" connection → a Linear down to 32 numbers with no bias.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [3, 32, 32], "name": "image"}},
    {"id": "patches", "type": "PatchEmbed", "params": {"patch_size": 8, "dim": 64, "cls_token": true, "position": "learned", "bias": false}},
    {"id": "pre_norm", "type": "LayerNorm", "params": {"last_axis": true, "eps": 1e-05}},
    {"id": "vision_layers", "type": "Repeat", "params": {"repeat": 2, "layers": [{"type": "AttentionBlock", "params": {"heads": 4, "eps": 1e-05}}, {"type": "MLPBlock", "params": {"hidden": 128, "activation": "quick_gelu", "eps": 1e-05}}]}},
    {"id": "post_norm", "type": "LayerNorm", "params": {"last_axis": true, "eps": 1e-05}},
    {"id": "image_proj", "type": "Linear", "params": {"out_features": 32, "bias": false}},
    {"id": "text", "type": "Input", "params": {"shape": [16], "name": "text"}},
    {"id": "tokens", "type": "Embedding", "params": {"num_embeddings": 128, "embedding_dim": 64}},
    {"id": "positions", "type": "PositionEmbedding", "params": {"length": 16, "kind": "learned"}},
    {"id": "text_layers", "type": "Repeat", "params": {"repeat": 2, "layers": [{"type": "AttentionBlock", "params": {"heads": 4, "causal": true, "eps": 1e-05}}, {"type": "MLPBlock", "params": {"hidden": 128, "activation": "quick_gelu", "eps": 1e-05}}]}},
    {"id": "text_norm", "type": "LayerNorm", "params": {"last_axis": true, "eps": 1e-05}},
    {"id": "text_proj", "type": "Linear", "params": {"out_features": 32, "bias": false}},
    {"id": "score", "type": "Similarity", "params": {"logit_scale": 2.6592}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["image", "patches"], ["patches", "pre_norm"], ["pre_norm", "vision_layers"], ["vision_layers", "post_norm"], ["post_norm", "image_proj"], ["text", "tokens"], ["tokens", "positions"], ["positions", "text_layers"], ["text_layers", "text_norm"], ["text_norm", "text_proj"], ["image_proj", "score"], ["text_proj", "score"], ["score", "out"]],
  "edge_settings": [{"source": "vision_layers", "target": "post_norm", "transform": "seq_pool", "params": {"mode": "first"}}, {"source": "text_norm", "target": "text_proj", "transform": "seq_pool", "params": {"mode": "last"}}],
  "expect": {"params": 161025, "out": [1], "shapes": {"patches": [17, 64], "vision_layers": [17, 64], "post_norm": [64], "text_layers": [16, 64], "image_proj": [32], "text_proj": [32], "score": [1]}}
}
```

After "Build" you see where the sequences become vectors: [17, 64] → [64] for the picture and [16, 64] → [32] for the text. The whole network has 161,025 parameters. Why the text is reduced to its last token: because of the mask, only the last token has seen the whole text. The picture is reduced to its class token, which gathered information from every patch through attention. This network cannot train here either — it is built, run and exported. The real size of CLIP can be inspected in the flagship in the [palette](canvas/palette).
