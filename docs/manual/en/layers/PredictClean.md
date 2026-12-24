---
id: layer/PredictClean
title: Predict the clean latent (PredictClean) — removing the noise in one step
summary: The reverse of adding noise: from a noisy latent and the guessed noise, it computes a guess of the clean latent in one step. No parameters.
group: layer/diffusion
order: 60
keywords: diffusion, predict x0, x0, denoise, clean latent, DDPM, DDIM, Stable Diffusion, timestep, noise schedule, диффузия, чистый латент, шумоподавление, расписание шума
---

## What it is

A diffusion model does not draw a picture directly. Its denoiser, a [U-Net](layer/UNet2D) for example, looks at a noisy latent and guesses which noise is in it. Predict the clean latent turns that guess into a picture: it subtracts the guessed noise in the right proportion and stretches what is left back. The result is a guess of the clean latent in one step.

The layer is the exact reverse of [Add noise](layer/AddNoise). Given the true noise, the same step number and the same schedule, it returns the original latent unchanged. If the noise is guessed imprecisely, the error goes into the result too, and at late steps it is greatly magnified.

The layer has no trainable weights: it is just a formula.

## Why you need it

- **To see what the denoiser sees.** A guess of the noise turns straight into a guess of the picture, which you can look at and judge.
- **To build a whole Stable Diffusion step on the graph.** Picture → latent + noise → the U-Net guesses the noise → clean latent → picture. The "Stable Diffusion" flagship in the [library](canvas/palette#architectures) is built that way.
- **To understand how the sampler draws.** At every step, drawing in the editor does this same computation, clips the result to −1…1 and mixes it with the guessed noise again, but in a smaller share.
- **To export to PyTorch** a model that outputs a picture right away, and compute your own loss on it in your own code.

When not to use it:

- **Don't put this layer before the Output of a network you train with the Train button.** Diffusion training compares the network's output with the noise. With this layer at the output, the network would fit a picture to the noise and learn the wrong thing. So the Train button is unavailable for such a network. The reason is in the button's tooltip and in the Result section, along with the button "Remove “…” and connect “…” in its place". It takes the layer out and connects the layer that gave the guessed noise to the Output, with the same transform on the connection.
- You don't need the layer to draw in the editor: the sampler computes the clean picture by itself.

## How to use it

1. Find **Predict the clean latent** in the palette on the left, in the "Generative" family, or type "latent" or PredictClean into the search box. A click adds it to the canvas.
2. First connect the noisy latent: the "noisy latent" input. This is what the denoiser got, for example the output of [Add noise](layer/AddNoise).
3. Second, the denoiser: the "predicted noise" input, its guess of the noise in the same shape.
4. Third, the same step number: the "timestep" input, an Input of shape [1]. The order of the connections is the order of the inputs.
5. Set the same schedule the noise was added with. If the graph has an Add noise layer, copy its settings.
6. Press **Build**. The output has the latent's shape.

### Steps in the schedule (steps) {#steps}

How many steps the noise schedule has. The default is 1,000; the smallest value is 1. The layer rounds the step number to a whole number and clips it into the range from 0 to steps − 1. The value must match the one the noise was added with.

### Noise at the first step (beta_start) {#beta_start}

β at step 0. The default is 0.00085, as in Stable Diffusion; DDPM uses 0.0001. It must match the schedule the noise was added with. The number is from 0 to 0.999; the check lets no other through.

### Noise at the last step (beta_end) {#beta_end}

β at the last step. The default is 0.012, as in Stable Diffusion; DDPM uses 0.02. It must match the schedule the noise was added with. The number is from 0 to 0.999; the check lets no other through.

Why these limits: if β equalled 1 at some step, the signal's share ā would be zero from that step on, and the layer would divide by zero. If β were above 1, ā would be negative, and the square root of a negative number is NaN (not a number). At those steps the output would be infinities or NaN. A negative β breaks the schedule too.

### Schedule (schedule) {#schedule}

How β changes from step to step: scaled_linear (Stable Diffusion, the default) or linear (DDPM). Schedules are explained in detail under [Add noise](layer/AddNoise#schedule).

If you want to use this layer with a denoiser trained by the editor's Train button, set that training's schedule: linear, 0.0001 → 0.02, 1,000 steps.

## Limits

- **Exactly three inputs, in the order "noisy latent" → "predicted noise" → "timestep".** With another number of connections the build stops with an error about the number of inputs and a hint about the order. When the connections are mixed up, the button "Reconnect its inputs in this order" picks the order by meaning. It compares the nodes' names (for an Input, also the name in its settings) with the words of the inputs, and it takes Add noise's output as the noisy latent and the U-Net's output as the guessed noise. When the shapes fit as they are but the names belong to other inputs, the editor warns: "The inputs seem to be in the wrong order".
- **The noisy latent and the noise cannot be told apart by shape.** If you swap the first two connections, the build passes, but the result is meaningless.
- **The noise has the latent's shape**, otherwise the error "the noise (…) must have the latent's shape (…)". **The step number is one number per example**, otherwise the error "its input “timestep” is one number per example (Input [1])…".
- **The schedule must match** the one the noise was added with. The editor does not check this: with another schedule even the true noise won't give back the original latent.
- **The result is not clipped.** The editor's sampler clips the picture to −1…1 after this same computation; the layer passes the numbers on as they are.
- **At late steps the error grows.** An error in the guessed noise is multiplied by √((1 − ā_t) / ā_t). With the Stable Diffusion schedule that is about 0.03 at step 0 and about 14.6 at the last step; with the DDPM schedule it is about 157 at the last step.
- **The Train button does not train a graph with Add noise and a separate noise input**, nor a network with this layer before the Output: it would teach the wrong thing (see above). The graph builds, and Run once and export work.

## How it works

Add noise computes

> x_t = √ā_t · x₀ + √(1 − ā_t) · ε,

where x₀ is the clean latent, ε the noise, and ā_t the signal's share at step t from the schedule (how it comes from β is described under [Add noise](layer/AddNoise)). This layer solves the same equation for x₀, but takes the guessed noise ε̂ instead of the true one:

> x̂₀ = ( x_t − √(1 − ā_t) · ε̂ ) / √ā_t.

The layer rounds the step number to a whole number and clips it into [0, T − 1], just like Add noise.

**Why the error grows.** Say the network is off by δ: ε̂ = ε + δ. Substitute:

> x̂₀ = x₀ − √((1 − ā_t) / ā_t) · δ.

At early steps ā_t is close to 1, the factor is small, and the guess is almost exact. At late steps ā_t is small, and even a small error in the noise distorts the picture a lot. That is why the sampler draws not in one step but in several dozen. At every step it computes x̂₀, clips it to −1…1 and mixes it with the guessed noise again, but in the share of an earlier step, which has less noise. After the last step no noise is left. The default is 50 steps: the Steps field in the "Draw with your model" block.

**Shapes.** A noisy latent (…), the guessed noise in the same shape, a step number [1] → an output of the latent's shape.

**Parameters.** None. The ā table is kept inside the layer, but it does not learn and is not saved in the weights file: it is recomputed from the settings when the model is created. In the code the layer is a subclass of Add noise, with the same table and another formula.

**What the editor does.**

- On Build it assigns the connections to the inputs in the order they were made, checks the shapes and the step number, and outputs the latent's shape.
- When by their names the connections belong to other inputs, it warns and offers to reconnect them.
- When the network learns by diffusion and this layer stands before the Output, it does not let it train and offers to connect the guessed noise to the Output.
- For Run once it feeds the input that goes into "timestep" random whole steps, and the other inputs random numbers from N(0, 1).
- On export to PyTorch the layer becomes `PredictClean(steps=1000, beta_start=0.00085, beta_end=0.012, schedule='scaled_linear')`. The classes of Add noise and Predict the clean latent are copied into `model.py` whole.

```python
import torch

add, clean = AddNoise(), PredictClean()        # classes from the exported model.py
x0 = torch.randn(2, 4, 8, 8)                    # two clean latents
eps = torch.randn_like(x0)                      # the noise
t = torch.tensor([10.0, 900.0])                 # each example has its own step
xt = add(x0, eps, t)
print(torch.allclose(clean(xt, eps, t), x0, atol=1e-4))   # True: the same noise gives the same latent
```

## Examples

### Simple example: adding noise and taking it away again {#example-simple}

A picture is mixed with noise in [Add noise](layer/AddNoise), and Predict the clean latent gets the same mixture, the same noise and the same step. Both layers keep their default settings, so the schedule is the same. That means the output is the original 1×28×28 picture. There are no parameters.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [1, 28, 28], "name": "image"}},
    {"id": "noise", "type": "Input", "params": {"shape": [1, 28, 28], "name": "noise"}},
    {"id": "timestep", "type": "Input", "params": {"shape": [1], "name": "timestep"}},
    {"id": "add", "type": "AddNoise", "params": {}},
    {"id": "clean", "type": "PredictClean", "params": {}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["image", "add"], ["noise", "add"], ["timestep", "add"], ["add", "clean"], ["noise", "clean"], ["timestep", "clean"], ["clean", "out"]],
  "expect": {"params": 0, "out": [1, 28, 28], "shapes": {"add": [1, 28, 28], "clean": [1, 28, 28]}}
}
```

Press Build and Run once. The editor feeds `image` and `noise` random numbers from N(0, 1), and the output turns out the same as `image`, up to rounding: a mean near 0 and a spread near 1. To compare the numbers directly, export the graph and run the snippet from the section above. Then set `clean`'s schedule to linear: the noise is no longer subtracted exactly, and the output drifts away from the picture, more so at late steps.

### Advanced example: one Stable Diffusion step from picture to picture {#example-advanced}

This is the "Stable Diffusion" flagship in miniature, with a picture's class instead of text. A [VAE encoder](layer/VAEEncoder) compresses a 3×32×32 picture into a 4×8×8 latent. [Add noise](layer/AddNoise) mixes in the noise for the step number. A [U-Net](layer/UNet2D) gets the noisy latent, the step and the class through an [Embedding](layer/Embedding), and guesses the noise. Predict the clean latent subtracts the guessed noise from the same mixture, and a [VAE decoder](layer/VAEDecoder) turns the result back into a 3×32×32 picture.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [3, 32, 32], "name": "image"}},
    {"id": "enc", "type": "VAEEncoder", "params": {"latent_channels": 4, "block_channels": [32, 64, 64], "layers_per_block": 1, "groups": 8}},
    {"id": "noise", "type": "Input", "params": {"shape": [4, 8, 8], "name": "noise"}},
    {"id": "timestep", "type": "Input", "params": {"shape": [1], "name": "timestep"}},
    {"id": "add", "type": "AddNoise", "params": {}},
    {"id": "label", "type": "Input", "params": {"shape": [1], "name": "class"}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 11, "embedding_dim": 64}},
    {"id": "unet", "type": "UNet2D", "params": {"out_channels": 4, "block_channels": [32, 64], "layers_per_block": 1, "attention_levels": [0, 1], "heads": 4, "groups": 8}},
    {"id": "clean", "type": "PredictClean", "params": {}},
    {"id": "dec", "type": "VAEDecoder", "params": {"out_channels": 3, "block_channels": [32, 64, 64], "layers_per_block": 1, "groups": 8}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["image", "enc"], ["enc", "add"], ["noise", "add"], ["timestep", "add"], ["label", "emb"], ["add", "unet"], ["timestep", "unet"], ["emb", "unet"], ["add", "clean"], ["unet", "clean"], ["timestep", "clean"], ["clean", "dec"], ["dec", "out"]],
  "edge_settings": [{"source": "emb", "target": "unet", "transform": "flatten", "params": {}}],
  "expect": {"params": 1965419, "out": [3, 32, 32], "shapes": {"enc": [4, 8, 8], "unet": [4, 8, 8], "clean": [4, 8, 8], "dec": [3, 32, 32]}}
}
```

That is 1,965,419 parameters: 367,344 in the encoder, 704 in the Embedding, 1,010,148 in the U-Net and 587,223 in the decoder. Note the connections: `timestep` goes to three places at once and `add` to two, and Predict the clean latent takes them in this order: the mixture, the U-Net's guess, the step. The graph builds, and Run once and export work. The Train button does not train it: it has four inputs, and training cannot fill the `noise` input. With untrained weights, Run once only checks the shapes and the data's path. To get meaningful pictures, such a model has to be trained with your own code after export.
