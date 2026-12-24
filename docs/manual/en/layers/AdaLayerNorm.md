---
id: layer/AdaLayerNorm
title: Adaptive LayerNorm (AdaLayerNorm) — a normalization steered by a condition
summary: Normalizes every token, and takes the shift and the scale not from its own weights but from a condition vector (a diffusion step, a class). The last norm of a DiT or FLUX denoiser.
group: layer/diffusion
order: 70
keywords: AdaLayerNorm, adaLN, adaptive layer norm, LayerNorm, condition, modulate, shift, scale, DiT, FLUX, final_norm, diffusion, адаптивная нормализация, условие, сдвиг, масштаб
---

## What it is

[LayerNorm](layer/LayerNorm) brings the numbers of every token to a mean of 0 and a spread of 1. Usually it then multiplies them by its own scale and adds its own shift. Those are trainable weights, the same for every example.

Adaptive LayerNorm takes the scale and the shift from a condition vector. A small Linear computes them, from a diffusion step and a class, for example. So the same network handles the tokens differently when the condition changes: differently at an early step than at a late one, differently for the digit 3 than for the digit 7.

The layer has two inputs: "tokens", what to normalize, and "condition", the condition vector.

## Why you need it

- **The last norm of a DiT or FLUX denoiser.** Before the last Linear, the tokens are adjusted to the step and the class once more. The "DiT (mini)" and "FLUX.1 (mini)" flagships in the [library](canvas/palette#architectures) are built that way: there it is the `final_norm` node.
- **A network that behaves differently under different conditions.** Any vector can be the condition: a step from a [Timestep embedding](layer/TimestepEmbedding), a class from an [Embedding](layer/Embedding), or their sum.
- **It is cheap.** One Linear computes all the shifts and scales.

When not to use it:

- **A [DiT block](layer/DiTBlock) already has such a normalization inside**, before the attention and before the MLP. In DiT a separate layer stands only after the last block.
- **If there is no condition**, use an ordinary [LayerNorm](layer/LayerNorm).
- **The layer does not suit C×H×W pictures**; see "Limits".

## How to use it

1. Find **Adaptive LayerNorm** in the palette on the left, in the "Generative" family, or type LayerNorm or AdaLayerNorm into the search box. A click adds it to the canvas.
2. First connect the tokens: the "tokens" input. For example, from DiT blocks (an L×D sequence) or from a Linear (a vector of D).
3. Second, the condition vector: the "condition" input. For example, from a Timestep embedding or from an [Add](layer/Add) that summed the step and the class. The order of the connections is the order of the inputs.
4. Press **Build**. The output has the tokens' shape.

### Norm epsilon (eps) {#eps}

A small number added to the variance before dividing. It protects against division by zero when all the numbers of a token are equal. The default is 0.000001 (1e-6), as in DiT and FLUX.

The smallest value is 0: the check lets no negative number through. It does let 0 through, but at 0 a token of equal numbers, all zeros for example, gives NaN (not a number).

## Limits

- **Exactly two inputs: "tokens" first, then "condition".** With only one connection the build stops with the error "… takes 2 inputs — “tokens”, “condition” — but 1 is connected".
- **The condition is a vector.** If something other than a vector arrives at "condition", the [Auto](edge/auto) transform on the connection makes a vector of it: it flattens a 4×8×8 picture into a vector of 256 numbers, for example. If you set that connection to "Direct — no change", the build stops with an error about the shape of the "condition" input.
- **The condition can have any length.** The Linear inside converts it to the size needed. The parameter count grows with the condition's length.
- **The tokens' last axis is normalized.** An L×D sequence (each token on its own) and a vector of D both fit.
- **A C×H×W picture does not fit.** The shift and the scale are meant for a sequence or a vector and do not line up with a picture's axes. So an [Auto](edge/auto) connection flattens the picture into a vector: 4×8×8 becomes a vector of 256 numbers. If you set that connection to "Direct — no change", the build stops with the error "its input “tokens” must be a vector (D) or a sequence of tokens (L, D)". The editor offers to set the connection back to Auto or to "Flatten to a vector", "Pool each channel to one value" or "Read the image as a sequence". To keep the picture's layout, turn it into tokens first: a [Patch embedding](layer/PatchEmbed) or a connection with the ["Read the image as a sequence"](edge/image_to_sequence) transform.
- **The epsilon is at least 0**; see the setting above.

## How it works

Let x be the tokens, with a last axis of length D, and c the condition vector. The layer computes:

> shift, scale = Linear( SiLU(c) ): the Linear outputs 2·D numbers, the first half is the shift and the second the scale;

> x̂ = (x − mean) / √(variance + eps): over the last axis, for each token separately, with no weights of its own;

> y = x̂ · (1 + scale) + shift.

The scale enters as 1 + scale. If the Linear outputs zeros, the layer just normalizes the tokens.

There is one condition per example. So in an L×D sequence all L tokens of one example get the same shift and scale. Different examples in a batch get their own, if their conditions differ.

**Shapes.** Tokens (…, D) and a condition (K) → an output of the tokens' shape.

**Parameters.** One Linear from K numbers to 2·D: 2·D·K + 2·D. For example, 8,320 with D = 64 and K = 64, and 66,048 with D = 256 and K = 128.

**Initial weights.** The Linear is created with the usual random initial weights. That is the difference from a [DiT block](layer/DiTBlock): there, such a Linear (adaLN-Zero) starts at zero.

**On export** the layer becomes a line such as `AdaLayerNorm(dim=256, cond_dim=128, eps=1e-06)`. The class is copied into `model.py` whole.

```python
import torch
import torch.nn.functional as F

x = torch.randn(2, 49, 64)                       # 2 examples of 49 tokens, 64 numbers each
c = torch.randn(2, 64)                           # the condition: a vector per example
linear = torch.nn.Linear(64, 2 * 64)
shift, scale = linear(F.silu(c)).chunk(2, dim=-1)                       # (2, 64) each
y = F.layer_norm(x, (64,), eps=1e-6) * (1 + scale[:, None]) + shift[:, None]   # (2, 49, 64)
```

## Examples

### Simple example: a diffusion step shifts and scales the features {#example-simple}

A small digit denoiser made of Linear layers. A noisy 1×28×28 digit becomes 256 features. Through a [Timestep embedding](layer/TimestepEmbedding), the step number becomes a vector of 128 numbers. Adaptive LayerNorm normalizes the features and shifts and scales them by that vector. The last Linear outputs 784 numbers, and the connection to the output folds them into a 1×28×28 picture (the ["Fold into an image (C×H×W)"](edge/to_image) transform). That is the guess of the noise.

```mlc-graph
{
  "nodes": [
    {"id": "noisy", "type": "Input", "params": {"shape": [1, 28, 28], "name": "noisy image"}},
    {"id": "h1", "type": "Linear", "params": {"out_features": 256}},
    {"id": "timestep", "type": "Input", "params": {"shape": [1], "name": "timestep"}},
    {"id": "temb", "type": "TimestepEmbedding", "params": {"dim": 128, "freq_dim": 64}},
    {"id": "norm", "type": "AdaLayerNorm", "params": {}},
    {"id": "act", "type": "SiLU", "params": {}},
    {"id": "h2", "type": "Linear", "params": {"out_features": 784}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["noisy", "h1"], ["timestep", "temb"], ["h1", "norm"], ["temb", "norm"], ["norm", "act"], ["act", "h2"], ["h2", "out"]],
  "edge_settings": [{"source": "h2", "target": "out", "transform": "to_image", "params": {"channels": 1, "height": 28, "width": 28}}],
  "train": {"dataset": "mnist", "epochs": 16, "lr": 0.002, "batch_size": 64, "samples": 20000, "seed": 0},
  "expect": {"params": 493328, "out": [1, 28, 28], "shapes": {"h1": [256], "temb": [128], "norm": [256], "h2": [784]}}
}
```

That is 493,328 parameters, 66,048 of them in the Adaptive LayerNorm: a condition of 128 numbers is turned into 256 shifts and 256 scales. The features and the condition have different lengths, and that is fine. Compare it with the [simple example under Timestep embedding](layer/TimestepEmbedding#example-simple): there the step's vector is added to the features, here it steers their shift and scale.

The editor recognizes this network as diffusion by itself, and the Train button teaches it to guess the noise. The training settings are those of "Digit diffusion" in the library. During training the gallery shows ten new pictures drawn by the network.

### Advanced example: a small DiT for CIFAR-10 colour pictures {#example-advanced}

The same layers and connections as in the "DiT (mini)" flagship, but for 3×32×32 [CIFAR-10](data/cifar10) pictures. [Patch embedding](layer/PatchEmbed) cuts the picture into 64 patches of 4×4, and each becomes a token of 96 numbers. The step and the class are summed into one condition of 96 numbers. Six [DiT blocks](layer/DiTBlock) process the tokens. The Adaptive LayerNorm in the `final_norm` node normalizes them by the condition one last time. A Linear turns each token into 48 numbers (4 × 4 pixels × 3 channels), and [Unpatchify](layer/Unpatchify) puts the picture back together.

```mlc-graph
{
  "nodes": [
    {"id": "noisy", "type": "Input", "params": {"shape": [3, 32, 32], "name": "noisy image"}},
    {"id": "patches", "type": "PatchEmbed", "params": {"patch_size": 4, "dim": 96, "cls_token": false, "position": "sincos"}},
    {"id": "timestep", "type": "Input", "params": {"shape": [1], "name": "timestep"}},
    {"id": "t_embed", "type": "TimestepEmbedding", "params": {"dim": 96, "freq_dim": 256}},
    {"id": "label", "type": "Input", "params": {"shape": [1], "name": "class"}},
    {"id": "y_embed", "type": "Embedding", "params": {"num_embeddings": 11, "embedding_dim": 96}},
    {"id": "condition", "type": "Add", "params": {}},
    {"id": "blocks", "type": "Repeat", "params": {"repeat": 6, "layers": [{"type": "DiTBlock", "params": {"heads": 6, "mlp_ratio": 4.0}}]}},
    {"id": "final_norm", "type": "AdaLayerNorm", "params": {}},
    {"id": "final", "type": "Linear", "params": {"out_features": 48, "per_token": true}},
    {"id": "unpatchify", "type": "Unpatchify", "params": {"patch_size": 4, "channels": 3}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["noisy", "patches"], ["timestep", "t_embed"], ["label", "y_embed"], ["t_embed", "condition"], ["y_embed", "condition"], ["patches", "blocks"], ["condition", "blocks"], ["blocks", "final_norm"], ["condition", "final_norm"], ["final_norm", "final"], ["final", "unpatchify"], ["unpatchify", "out"]],
  "train": {"dataset": "cifar10", "epochs": 16, "lr": 0.002, "batch_size": 64, "samples": 20000, "seed": 0},
  "expect": {"params": 1073136, "out": [3, 32, 32], "shapes": {"patches": [64, 96], "condition": [96], "blocks": [64, 96], "final_norm": [64, 96], "final": [64, 48]}}
}
```

That is 1,073,136 parameters: 18,624 of them in the Adaptive LayerNorm (D = 96, K = 96), 1,003,968 in the six DiT blocks, 33,984 in the Timestep embedding. The `condition` goes to two places: into the DiT blocks and into `final_norm`. So the same condition steers every block and the last normalization too.

The Embedding has 11 rows: the ten CIFAR-10 classes and a "no class" row. That is why, after training, you can pick a class and the Guidance strength in the "Draw with your model" block. During training the gallery draws one picture of each class. The training settings are those of "Digit diffusion" in the library, with another dataset. This network has more than three times the parameters of the [advanced example under Timestep embedding](layer/TimestepEmbedding#example-advanced), and 64 tokens instead of 49.
