---
id: layer/TimestepEmbedding
title: Timestep embedding — a diffusion step number as a vector
summary: Turns a diffusion step number (one number) into a vector: sinusoids of different frequencies, then Linear → SiLU → Linear. This is how a denoiser learns how much noise its input holds (DiT, FLUX).
group: layer/diffusion
order: 40
keywords: timestep, timestep embedding, time embedding, sinusoidal, sinusoid features, DiT, FLUX, t_embedder, time_in, condition, diffusion, шаг диффузии, эмбеддинг шага, синусоиды, условие
---

## What it is

The denoiser of a diffusion model gets a noisy picture and a step number, that is, how much noise has been mixed into it. The step number is a single number, from 0 to 999 for example. Timestep embedding turns that number into a vector of many numbers, which is easier for a network to work with.

It does so in two stages:

1. It computes sinusoids of different frequencies from the step number: cosines and sines. This is a formula without weights, similar to the sinusoidal positions in [PositionalEncoding](layer/PositionalEncoding).
2. It passes them through a small network of two layers: Linear → SiLU → Linear. Its weights learn together with the whole model.

The output is a vector of size "Vector size". It goes as the condition into [DiT blocks](layer/DiTBlock) or an [Adaptive LayerNorm](layer/AdaLayerNorm), or it is added to a picture's features. This is how DiT (`t_embedder`) and FLUX (`time_in`) encode the step.

## Why you need it

- **The network has to know how much noise its input holds.** In diffusion training every example has its own random step. On a nearly clean picture the noise looks different from what it is in nearly pure noise, and the network has to guess it differently.
- **One number becomes many features.** Fast sinusoids tell neighbouring steps apart; slow ones change smoothly across the whole schedule. Close steps get similar vectors, distant steps different ones.
- **A condition for transformer blocks.** A [DiT block](layer/DiTBlock) and an [Adaptive LayerNorm](layer/AdaLayerNorm) take a condition vector. The step and the class can be summed into one such vector with an [Add](layer/Add) layer, as in DiT.
- **FLUX.** Its steps run from 0 to 1, so "Time factor" is set to 1,000. In the "FLUX.1 (mini)" flagship the step is encoded by this layer with that factor. The real FLUX.1 [dev] model encodes the guidance strength the same way, too.

When not to use it:

- **You don't need this layer before a [U-Net](layer/UNet2D).** A U-Net takes the step as one number on its "timestep" input and turns it into a vector inside, in the same way. A vector does not fit that input.

## How to use it

1. Find **Timestep embedding** in the palette on the left, in the "Generative" family, or type timestep into the search box. A click adds it to the canvas.
2. Connect an Input of shape [1] to it: the step number, one number per example.
3. Connect the output wherever a condition is needed: the "condition" input of a DiT block or an Adaptive LayerNorm, an [Add](layer/Add) together with a class embedding, or an Add together with a picture's features.
4. Set "Vector size": it has to match whatever the vector is added to.
5. Press **Build**. The output is a vector of length "Vector size".

### Vector size (dim) {#dim}

The length of the output vector and the width of both Linear layers inside. The default is 256; the smallest value is 1. If the vector is summed in an [Add](layer/Add) with a class embedding or with features, the lengths must match. A DiT block and an Adaptive LayerNorm accept a vector of any length: they convert it to their own size themselves.

This setting affects the parameter count the most: the formula has dim².

### Sinusoid features (freq_dim) {#freq_dim}

How many sinusoids are computed from the step number: half are cosines and half are sines. The default is 256, as in DiT and FLUX; the smallest value is 2. With an odd number, a column of zeros is added at the end. This is the input width of the first Linear, so it adds freq_dim × dim weights.

### Time factor (time_factor) {#time_factor}

What the step number is multiplied by before the sinusoids. The default is 1: the steps are whole numbers from 0 to 999, as in DDPM, DiT and the editor's built-in training. The field's hint: "FLUX: 1000 (its timesteps run from 0 to 1)". With a factor of 1,000, steps from 0 to 1 give the same angles as steps from 0 to 1,000 with a factor of 1.

The factor also changes what the Run once button feeds. If it is 100 or more, the step input gets random fractions from 0 to 1; otherwise random whole numbers from 0 to 999.

The built-in diffusion training always feeds whole steps from 0 to 999. For a network you train with the Train button, keep 1; otherwise the sinusoids' angles are 1,000 times larger than intended.

The value is not checked. At 0 all angles are zero, and the vector no longer depends on the step.

## Limits

- **The input is one number per example**, an Input of shape [1] for example. Otherwise the build stops: "it takes one number per example — the timestep, Input [1] — got 4".
- **"Vector size" is a whole number from 1, "Sinusoid features" a whole number from 2.** Otherwise an error like "TimestepEmbedding “…”: “Sinusoid features” must be at least 2, got 1".
- **The slowest frequency cannot be set.** The frequencies run from 1 down to almost 1/10,000. In the export this is the argument `max_period=10000.0`, which you can change only in code.
- **Training understands exactly one step input.** If two different Inputs lead into two Timestep embeddings (the step and the guidance strength, as in FLUX.1 [dev], for example), the Train button refuses: "it has more than one timestep input". The graph still builds, and Run once and export work.
- **The time factor is not checked**; see the setting above.

## How it works

Let t be the step number and h = freq_dim / 2 (rounded down). First the layer computes the frequencies

> f_k = exp(−ln(10,000) · k / h), k = 0, 1, …, h − 1,

that is, from 1 down to almost 1/10,000. Then the angles and the features:

> a_k = t · time_factor · f_k,

> features = [cos a₀, …, cos a_{h−1}, sin a₀, …, sin a_{h−1}].

With an odd freq_dim a 0 is added at the end. For example, at step 0 all the cosines equal 1 and all the sines 0. Then the features pass through a small network:

> output = Linear₂( SiLU( Linear₁(features) ) ),

where Linear₁ maps freq_dim numbers to dim, and Linear₂ maps dim to dim.

**Shapes.** The input is one number per example, [1] for example; the output is [dim].

**Parameters.** freq_dim × dim + dim in the first Linear and dim × dim + dim in the second. With the defaults (256 and 256): 131,584.

**In training.** The built-in diffusion training fills the step input by itself. It gives each example a random whole step from 0 to 999, mixes in that step's noise and teaches the network to guess the noise. When the network draws, the step input gets steps from 999 down to 0, 50 of them by default.

**On export** the layer becomes `TimestepEmbedding(dim=256, freq_dim=256, time_factor=1.0, max_period=10000.0)`. The class is copied into `model.py` whole.

```python
import math, torch

t = torch.tensor([[0.0], [10.0], [999.0]])        # three steps, one number each
h = 256 // 2
freqs = torch.exp(-math.log(10000) * torch.arange(h) / h)
args = t * freqs                                   # (3, 128) angles
feats = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)   # (3, 256) features
# then: linear_2(silu(linear_1(feats))) → (3, dim)
```

## Examples

### Simple example: a denoiser made of Linear layers that learns to draw digits {#example-simple}

The simplest trainable diffusion with this layer. A noisy 1×28×28 digit passes through a Linear to 256 numbers. The step number becomes a vector of the same length, 256, and the two vectors are summed. Two more Linear layers give 784 numbers, and the connection to the output folds them back into a 1×28×28 picture (the ["Fold into an image (C×H×W)"](edge/to_image) transform). That is the guess of the noise.

```mlc-graph
{
  "nodes": [
    {"id": "noisy", "type": "Input", "params": {"shape": [1, 28, 28], "name": "noisy image"}},
    {"id": "h1", "type": "Linear", "params": {"out_features": 256}},
    {"id": "timestep", "type": "Input", "params": {"shape": [1], "name": "timestep"}},
    {"id": "temb", "type": "TimestepEmbedding", "params": {"dim": 256, "freq_dim": 64}},
    {"id": "sum", "type": "Add", "params": {}},
    {"id": "act1", "type": "SiLU", "params": {}},
    {"id": "h2", "type": "Linear", "params": {"out_features": 256}},
    {"id": "act2", "type": "SiLU", "params": {}},
    {"id": "h3", "type": "Linear", "params": {"out_features": 784}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["noisy", "h1"], ["timestep", "temb"], ["h1", "sum"], ["temb", "sum"], ["sum", "act1"], ["act1", "h2"], ["h2", "act2"], ["act2", "h3"], ["h3", "out"]],
  "edge_settings": [{"source": "h3", "target": "out", "transform": "to_image", "params": {"channels": 1, "height": 28, "width": 28}}],
  "train": {"dataset": "mnist", "epochs": 16, "lr": 0.002, "batch_size": 64, "samples": 20000, "seed": 0},
  "expect": {"params": 550672, "out": [1, 28, 28], "shapes": {"h1": [256], "temb": [256], "sum": [256], "h3": [784]}}
}
```

That is 550,672 parameters, 82,432 of them in the Timestep embedding: "Sinusoid features" is 64 here, not 256. The training settings are those of "Digit diffusion" in the library. The editor recognizes this network as diffusion by itself: one input holding a picture of the output's shape, and one step input that goes into a Timestep embedding. The loss is called "error in seeing the noise (mean squared)". During training the gallery shows ten new pictures drawn by the network. After training you can draw more in the "Draw with your model" block, setting "How many" and "Steps".

### Advanced example: a small DiT for digits, with a class {#example-advanced}

The same layers and connections as in the "DiT (mini)" flagship, but for 1×28×28 MNIST pictures. [Patch embedding](layer/PatchEmbed) cuts the noisy digit into 49 patches of 4×4, and each becomes a token of 64 numbers. Timestep embedding turns the step into a vector of 64 numbers, an [Embedding](layer/Embedding) turns the digit's label into a vector of the same size, and [Add](layer/Add) sums them into one condition. Four [DiT blocks](layer/DiTBlock) in a [Repeat](layer/Repeat) process the tokens, steered by the condition. An [Adaptive LayerNorm](layer/AdaLayerNorm) normalizes them once more by the condition. A Linear turns each token into 16 numbers, and [Unpatchify](layer/Unpatchify) puts them back together into a 1×28×28 picture.

```mlc-graph
{
  "nodes": [
    {"id": "noisy", "type": "Input", "params": {"shape": [1, 28, 28], "name": "noisy image"}},
    {"id": "patches", "type": "PatchEmbed", "params": {"patch_size": 4, "dim": 64, "cls_token": false, "position": "sincos"}},
    {"id": "timestep", "type": "Input", "params": {"shape": [1], "name": "timestep"}},
    {"id": "t_embed", "type": "TimestepEmbedding", "params": {"dim": 64, "freq_dim": 256}},
    {"id": "digit", "type": "Input", "params": {"shape": [1], "name": "digit"}},
    {"id": "y_embed", "type": "Embedding", "params": {"num_embeddings": 11, "embedding_dim": 64}},
    {"id": "condition", "type": "Add", "params": {}},
    {"id": "blocks", "type": "Repeat", "params": {"repeat": 4, "layers": [{"type": "DiTBlock", "params": {"heads": 4, "mlp_ratio": 4.0}}]}},
    {"id": "final_norm", "type": "AdaLayerNorm", "params": {}},
    {"id": "final", "type": "Linear", "params": {"out_features": 16, "per_token": true}},
    {"id": "unpatchify", "type": "Unpatchify", "params": {"patch_size": 4, "channels": 1}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["noisy", "patches"], ["timestep", "t_embed"], ["digit", "y_embed"], ["t_embed", "condition"], ["y_embed", "condition"], ["patches", "blocks"], ["condition", "blocks"], ["blocks", "final_norm"], ["condition", "final_norm"], ["final_norm", "final"], ["final", "unpatchify"], ["unpatchify", "out"]],
  "train": {"dataset": "mnist", "epochs": 16, "lr": 0.002, "batch_size": 64, "samples": 20000, "seed": 0},
  "expect": {"params": 333648, "out": [1, 28, 28], "shapes": {"patches": [49, 64], "t_embed": [64], "y_embed": [1, 64], "condition": [64], "blocks": [49, 64], "final_norm": [49, 64], "final": [49, 16]}}
}
```

That is 333,648 parameters: 20,608 in the Timestep embedding, 704 in the Embedding, 298,752 in the four DiT blocks, 8,320 in the Adaptive LayerNorm. Here "Vector size" has to be 64: the step's vector is summed with the digit's vector from the Embedding.

The Embedding has 11 rows: ten digits and a "no class" row. Training sometimes puts that row in place of the real digit, with probability 0.1. That is why, after training, the "Draw with your model" block has not only "Class" but also Guidance: how strongly the digit steers the picture. During training the gallery draws one picture of each digit.
