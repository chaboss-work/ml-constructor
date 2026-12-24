---
id: layer/AddNoise
title: Add noise (AddNoise) — a diffusion training step
summary: Mixes a clean latent with noise in the proportions the noise schedule sets for a timestep: how a diffusion model's training example is made. No parameters.
group: layer/diffusion
order: 50
keywords: diffusion, noise, DDPM, Stable Diffusion, noise schedule, beta, alphas_cumprod, timestep, scaled_linear, linear, диффузия, шум, расписание шума
---

## What it is

A diffusion model learns to remove noise. It is taught like this: take a clean picture, mix random noise into it and ask the network which noise was mixed in. So that the network learns to handle both nearly clean and very noisy pictures, the amount of noise differs every time. A step number sets it: at step 0 there is almost no noise, at the last step there is almost nothing but noise.

Add noise is exactly that "mix the noise in" operation. The layer takes three inputs: a clean latent (a picture or a compressed version of it), noise of the same shape, and the step number. It outputs their mixture. How much of the picture and how much of the noise go into it is decided by the noise schedule, a table of proportions for every step.

The layer has no trainable weights: it is just a formula.

## Why you need it

- **To show a diffusion training step right on the graph.** Picture → latent → noise → the network guesses the noise. The "Stable Diffusion" flagship in the [library](canvas/palette#architectures) is built that way.
- **To check with Run once that the shapes fit**, and to look at the numbers of a noisy example: the mean, the spread and the first numbers of the output.
- **To export to PyTorch** a graph that adds noise inside the model, and train it with your own code.
- **To get to know noise schedules.** The schedules of Stable Diffusion (scaled_linear) and DDPM (linear) are set right here.

When not to use it:

- **You don't need this layer to train diffusion with the Train button.** The editor's training mixes noise into the pictures by itself. It needs a network that takes a noisy picture, a step number and, if you like, a class, and outputs its guess of the noise in the same shape. "Digit diffusion (draws digits)" in the library is built that way. The Train button does not train a graph with this layer and a separate noise input; see "Limits".
- To get a clean picture back from a guessed noise you need the reverse layer, [Predict the clean latent](layer/PredictClean).

## How to use it

1. Find **Add noise** in the palette on the left, in the "Generative" family, or type "noise" or AddNoise into the search box. A click adds it to the canvas.
2. First connect the clean latent: this is the "clean latent" input. For example, from an Input holding a picture or from a [VAE encoder](layer/VAEEncoder).
3. Second, the noise of the same shape: the "noise" input. Usually it is an Input of its own.
4. Third, the step number: the "timestep" input, an Input of shape [1], one number per example. The order of the connections is the order of the inputs. If there are not three connections, the editor tells you in which order to make them.
5. Keep the default schedule (Stable Diffusion) or set your own.
6. Press **Build**. The output has the clean latent's shape.
7. Press **Run once** to push random inputs through the graph and look at the output.

### Steps in the schedule (steps) {#steps}

How many steps the noise schedule has, that is, how many rows the table of proportions has. The default is 1,000; the smallest value is 1. The step number at the "timestep" input should lie between 0 and steps − 1: the layer rounds it to a whole number and clips it into that range. Stable Diffusion and DDPM both use 1,000 steps.

### Noise at the first step (beta_start) {#beta_start}

β at step 0: which share of the variance is replaced by fresh noise at the very first step. The default is 0.00085, as in Stable Diffusion; DDPM uses 0.0001. The number is from 0 to 0.999, and it is usually small: during the first steps the picture is almost clean.

### Noise at the last step (beta_end) {#beta_end}

β at the last step. The default is 0.012, as in Stable Diffusion; DDPM uses 0.02. The larger β is at the end, the less of the picture is left by the last step. The number is from 0 to 0.999.

Why these limits: if β were above 1 at some step, the signal's share ā would be negative from that step on, and the square root of a negative number is NaN (not a number), so at those steps the output would be NaN. If β equalled 1, nothing of the picture would be left from that step on. A negative β breaks the schedule too.

### Schedule (schedule) {#schedule}

How β changes from the first step to the last. The field's hint: "scaled_linear (Stable Diffusion) or linear (DDPM)". The default is scaled_linear.

- **linear**: β grows from beta_start to beta_end in equal steps. That is DDPM, the first paper on diffusion models.
- **scaled_linear**: the square root of β grows in equal steps, and β is its square. β grows more slowly at the start and faster towards the end. That is Stable Diffusion.

## Limits

- **Exactly three inputs, in the order "clean latent" → "noise" → "timestep".** With another number of connections the build stops with an error like "… takes 3 inputs — “clean latent”, “noise”, “timestep” — but 2 are connected" and a hint about the order. If a shape doesn't fit an input, the editor may offer the fix "Reconnect its inputs in this order". It picks the order by meaning: it compares the nodes' names (for an Input, also the name in its settings) with the words of the inputs, and it takes the VAE encoder's output as the clean latent. When the shapes fit as they are but the names belong to other inputs, the editor warns: "The inputs seem to be in the wrong order".
- **The editor cannot tell a picture from noise.** They have the same shape. If you swap the first two connections, the build passes, but the layer mixes the picture into the noise instead of the other way round.
- **The noise has the latent's shape.** Otherwise you get an error such as "the noise (1×14×14) must have the latent's shape (1×28×28)".
- **The step number is one number per example.** An Input of shape [1] fits. Otherwise: "its input “timestep” is one number per example (Input [1])…".
- **The latent can have any non-empty shape:** a vector, a sequence or a picture.
- **"Steps in the schedule" is a whole number from 1.** Otherwise: "AddNoise “…”: “Steps in the schedule” must be at least 1, got 0". The schedule is scaled_linear or linear only.
- **β is from 0 to 0.999.** Otherwise the check stops the build, for example: "AddNoise “…”: “Noise at the last step” must be from 0 to 0.999, got 1.5", with a fix back to the default. With β = 1 nothing of the picture would be left, and [PredictClean](layer/PredictClean) would divide by zero.
- **The Train button does not train such a graph.** Diffusion training here fills only three inputs by itself: the noisy picture, the step number and the class. A graph with this layer also has a clean picture and the noise, so Train refuses and explains: "it also takes …, which diffusion training here cannot fill". The graph builds, and Run once and export work.
- **The schedule's settings do not carry over to training.** The built-in diffusion training uses its own schedule (DDPM: linear, 0.0001 → 0.02, 1,000 steps), not this layer's settings.

## How it works

Let T be the number of steps and β₀, β₁, …, β_{T−1} the value of β at each step. For the linear schedule

> β_t = beta_start + (beta_end − beta_start) · t / (T − 1),

and for scaled_linear

> β_t = ( √beta_start + (√beta_end − √beta_start) · t / (T − 1) )².

From the β values the layer computes, once, when it is created, a table of the signal's share:

> ā_t = (1 − β₀) · (1 − β₁) · … · (1 − β_t).

ā_t is the share of the clean signal's variance left after t + 1 steps (the variance is the spread squared). It falls from almost 1 to almost 0. Then, for every example:

> x_t = √ā_t · x₀ + √(1 − ā_t) · ε,

where x₀ is the clean latent, ε the noise, and t the step number rounded to a whole number and clipped into [0, T − 1]. The shares are chosen so that ā_t + (1 − ā_t) = 1. If the latent and the noise are independent numbers with spread 1, the mixture has spread 1 at every step too: only how much of the picture it holds changes.

Approximate values (worked out from these formulas):

| Schedule | ā at step 0 | ā at the last step | √ā at the last step |
|---|---|---|---|
| scaled_linear, 0.00085 → 0.012 (default) | 0.99915 | about 0.0047 | about 0.068 |
| linear, 0.0001 → 0.02 (DDPM) | 0.9999 | about 0.00004 | about 0.006 |

So at Stable Diffusion's last step about 7 % of the picture's amplitude is left, and less than 1 % in DDPM.

**Shapes.** A clean latent (…), noise of the same shape, a step number [1] → an output of the latent's shape.

**Parameters.** None. The ā table is kept inside the layer, but it is not weights: it does not learn and is not saved in the weights file; it is recomputed from the settings when the model is created.

**How Add noise and Predict the clean latent fit together.** [Predict the clean latent](layer/PredictClean) solves the same formula for x₀: x₀ = (x_t − √(1 − ā_t) · ε) / √ā_t. Given the same noise and the same step, it returns the original latent. In real diffusion, the noise the network guessed goes there instead of the true noise ε.

**What training compares.** The denoising network gets x_t and the step number and outputs its guess of the noise, ε̂. The loss is the mean squared error between ε̂ and the true noise ε that went into the mixture. The editor's built-in training does this step by itself: it picks a random whole step from 0 to 999 and random noise for each picture, mixes them by this same formula with the DDPM schedule, and compares the network's answer with the noise. Before that it maps pictures from 0…1 to −1…1. Its loss is named accordingly: "error in seeing the noise (mean squared)".

**What the editor does.**

- On Build it assigns the connections to the inputs in the order they were made, checks the shapes and the step, and outputs the latent's shape.
- For Run once it feeds the input that goes into "timestep" random whole numbers from 0 to steps − 1, and the other inputs random numbers from N(0, 1). The batch has two examples.
- On export to PyTorch the layer becomes `AddNoise(steps=1000, beta_start=0.00085, beta_end=0.012, schedule='scaled_linear')`. The class is copied into `model.py` whole.

```python
import torch

steps, b0, b1 = 1000, 0.00085, 0.012
betas = torch.linspace(b0 ** 0.5, b1 ** 0.5, steps, dtype=torch.float64) ** 2   # scaled_linear
a = torch.cumprod(1.0 - betas, dim=0).float()       # ā_t
x0 = torch.randn(2, 4, 8, 8)                         # two clean latents
eps = torch.randn_like(x0)                           # the noise
t = torch.tensor([10, 900])                          # each example has its own step
at = a[t].view(-1, 1, 1, 1)
xt = at.sqrt() * x0 + (1 - at).sqrt() * eps          # nearly clean, and nearly noise
```

## Examples

### Simple example: mixing a picture with noise {#example-simple}

The shortest graph with this layer: three inputs, the layer and an output. The connections come in the right order: `image`, then `noise`, then `timestep`. The output has the picture's 1×28×28 shape, and there are no parameters.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [1, 28, 28], "name": "image"}},
    {"id": "noise", "type": "Input", "params": {"shape": [1, 28, 28], "name": "noise"}},
    {"id": "timestep", "type": "Input", "params": {"shape": [1], "name": "timestep"}},
    {"id": "add", "type": "AddNoise", "params": {}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["image", "add"], ["noise", "add"], ["timestep", "add"], ["add", "out"]],
  "expect": {"params": 0, "out": [1, 28, 28], "shapes": {"add": [1, 28, 28]}}
}
```

Press Build, then Run once. The editor feeds `image` and `noise` random numbers from N(0, 1), and `timestep` random steps from 0 to 999. The output's spread comes out near 1 whatever the step: that is how the shares are chosen. Then delete the connection from `noise` and draw it again. Now it is the third one, the build stops with an error, and the editor offers to reconnect the inputs in the right order. If you add [Predict the clean latent](layer/PredictClean) after the layer, with the same noise and step, the picture comes back unchanged: that is the [simple example there](layer/PredictClean#example-simple).

### Advanced example: a DDPM training step for digits {#example-advanced}

The graph shows one whole training step of a diffusion model for digits. `add` has the DDPM schedule: linear from 0.0001 to 0.02 over 1,000 steps. With these settings the layer does exactly what the built-in training does. The noisy digit goes into a [U-Net](layer/UNet2D) together with the step number and the digit's label. The label passes through an [Embedding](layer/Embedding) of 11 rows: ten digits and one "no class" row. The U-Net outputs its guess of the noise, in the same 1×28×28 shape.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [1, 28, 28], "name": "image"}},
    {"id": "noise", "type": "Input", "params": {"shape": [1, 28, 28], "name": "noise"}},
    {"id": "timestep", "type": "Input", "params": {"shape": [1], "name": "timestep"}},
    {"id": "add", "type": "AddNoise", "params": {"steps": 1000, "beta_start": 0.0001, "beta_end": 0.02, "schedule": "linear"}},
    {"id": "digit", "type": "Input", "params": {"shape": [1], "name": "digit"}},
    {"id": "digit_emb", "type": "Embedding", "params": {"num_embeddings": 11, "embedding_dim": 64}},
    {"id": "unet", "type": "UNet2D", "params": {"out_channels": 1, "block_channels": [16, 32, 32], "layers_per_block": 1, "attention_levels": [0, 0, 1], "heads": 4, "groups": 8}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["image", "add"], ["noise", "add"], ["timestep", "add"], ["digit", "digit_emb"], ["add", "unet"], ["timestep", "unet"], ["digit_emb", "unet"], ["unet", "out"]],
  "edge_settings": [{"source": "digit_emb", "target": "unet", "transform": "flatten", "params": {}}],
  "expect": {"params": 368881, "out": [1, 28, 28], "shapes": {"add": [1, 28, 28], "digit_emb": [1, 64], "unet": [1, 28, 28]}}
}
```

That is 368,881 parameters: 704 in the Embedding and 368,177 in the U-Net. The loss for such a graph would be the mean squared error between the output and the `noise` input. The network builds, and Run once and export work, but Train does not train it: diffusion training fills only the noisy picture, the step number and the class by itself, and here the clean picture and the noise are two separate inputs. To train the same network, open "Digit diffusion (draws digits)" in the library. It is this graph without `image`, `noise` and `add`: the noisy picture, an Input "noisy image" of shape 1×28×28, enters the U-Net first. The noise that `add` mixes in here is mixed in there by the training itself.
