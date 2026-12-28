---
id: layer/Reparameterize
title: VAE sampling (Reparameterize)
summary: Splits its input into means and log-variances and passes on a random code near the mean: the step that makes a variational autoencoder (VAE) trainable, so it can later draw new pictures.
group: layer/diffusion
order: 10
keywords: VAE, variational autoencoder, reparameterization trick, sampling, KL, beta-VAE, latent, code, autoencoder, generation, сэмплирование, вариационный автоэнкодер
---

## What it is

VAE sampling is the middle of a variational autoencoder (VAE). An autoencoder is a network in two halves. The encoder squeezes a picture into a short code of a few numbers, and the decoder draws the picture back from that code. A plain autoencoder gives every picture one exact code. A VAE gives a small "cloud" instead of a point: a mean for every number of the code and a spread around it.

This layer receives both descriptions from the encoder at once: the first half of its input holds the means, the second half the log-variances (the variance is the spread squared). During training it picks a random point inside the cloud and hands it to the decoder. It also computes a KL penalty: how far the clouds are from plain noise, that is, from random numbers with mean 0 and spread 1. The penalty is added to the loss, so the codes of all pictures gather in one region. That is why, after training, you can take random noise, give it to the decoder and get a new picture.

The layer has no parameters of its own: the encoder and the decoder around it do the learning.

## Why you need it

- **Drawing new pictures.** A trained VAE turns a random code into a picture that looks like the training ones: a new digit or a new object. The editor's **Draw** button does exactly that.
- **Turning an autoencoder into a generator.** Put this layer between the encoder and the decoder and make the encoder's output twice as long.
- **Making a VAE out of Stable Diffusion's encoder.** The [VAE encoder](layer/VAEEncoder) returns only the mean. Give it twice the latent channels and put this layer after it, and you get a real VAE you can train. The [advanced example of the VAE decoder](layer/VAEDecoder#example-advanced) is built that way.

When you don't need it:

- If you only want to compress and rebuild pictures, not draw new ones, a plain autoencoder is enough. The setting's hint in the editor says a strong KL penalty gives smoother but blurrier pictures.
- It is useless for classification: the KL penalty reaches the loss only when the network learns to reconstruct.
- The other way to draw is diffusion: a [U-Net](layer/UNet2D) or [DiT blocks](layer/DiTBlock) together with a [Timestep embedding](layer/TimestepEmbedding).

## How to use it

1. Find **VAE sampling** in the palette on the left, in the "Generative" family, or type "VAE" or Reparameterize into the search box. A click adds it to the canvas.
2. Put the layer between the encoder and the decoder. The encoder must output twice as many numbers as the code needs: for a code of 16 numbers its last layer is a [Linear](layer/Linear) with 32 outputs.
3. The decoder must give back a picture of the input's shape. Switch on ["Any shape (a picture, a latent…)"](layer/Output#any_shape) in the Output node. If the pixels lie in 0…1, as in MNIST and CIFAR-10, put a [Sigmoid](layer/Sigmoid) right before the Output.
4. Press **Build**. The layer's node shows the code's shape: its first axis is half as long as the input's.
5. Pick a dataset and press **Train**. The editor recognises a VAE by itself and adds the KL penalty to the reconstruction error.
6. After training, the right panel shows a "Draw with your model" box. Choose how many pictures you want and press **Draw**.

### KL weight (beta) (kl_weight) {#kl_weight}

How strongly the KL penalty pulls the codes towards plain noise N(0, I), the usual name for independent random numbers with mean 0 and spread 1. The default is 1. The smallest value is 0 (the check lets no negative one through); there is no upper bound.

- **1**: a standard VAE.
- **0**: no penalty. The layer still adds randomness to the code, but nothing keeps the codes near the noise any more. The network learns almost like a plain autoencoder, and the noise fed in when drawing may land far from where the codes of real pictures lie.
- **Above 1**: the codes are pressed harder towards the noise. This variant is called a beta-VAE. As the editor's hint says, the pictures come out smoother but blurrier.

Tip: start with 1. If the reconstructions are too blurry, try a smaller weight. If new pictures drawn from noise don't look like the data, try a larger one.

## Limits

- **The input's first axis must be even.** The layer cuts it in half. If it is odd, the build stops with "its first axis (15) must be even: half a mean, half a log-variance", and the hint suggests giving the layer before twice the code size, while the button puts a [learnable projection](edge/project) on the connection, which makes the axis one longer.
- **It always splits the example's first axis.** For a vector (2k) that is the numbers themselves, and the output is (k). For a picture (2C, H, W) it is the channels, and the output is (C, H, W). For a sequence (L, D) it is the positions, not the features: you get (L/2, D), which is rarely what you want for tokens.
- **The KL penalty only works when the network learns to reconstruct.** That needs one Input and an Output with "Any shape" switched on and the input's shape. If the network learns classification, the layer still adds noise to the code, but KL never reaches the loss.
- **The log-variance is clipped** to the range −30 to 20, so that e raised to it cannot overflow. You cannot change these bounds.
- **The KL weight is at least 0.** A negative weight would turn the penalty into a reward and push the codes away from the noise. That is why the check lets none through: "Reparameterize “…”: “KL weight (beta)” must be at least 0, got -1", with the fix "Set “KL weight (beta)” to 1 (the default)".
- **You may use several of these layers.** Their KL penalties add up. The layer also works inside a [Repeat block](layer/Repeat).
- **Training limit.** The layer adds no parameters, but the whole network must stay within 25 million parameters; a bigger one can only be built and inspected.

## How it works

Say an example of shape (2k, …) arrives. The layer cuts its first axis in half:

> μ = the first half (the means), s = the second half (the log-variances, ln σ²); s is clipped to [−30, 20].

What happens next depends on the mode:

> training: z = μ + e^(s/2) · ε, where ε is random numbers from N(0, 1) of μ's shape;
> evaluation, Run once and the reconstructions in the gallery: z = μ;
> Draw: z = ε, and the layer's input is ignored.

Here e^(s/2) = σ, the spread. The output has shape (k, …): for example (32) → (16), or (8, 8, 8) → (4, 8, 8).

**Why not just "pick a random number".** If the layer drew z straight from the cloud, the gradient could not pass through that choice: there is no telling how a change in μ moves a random point. A gradient is the hint of which way to move each weight to lower the loss. Here the randomness sits in ε, and z is an ordinary formula of μ and σ. So PyTorch knows that ∂z/∂μ = 1 and ∂z/∂σ = ε, and the gradient reaches the encoder. This is the reparameterization trick the layer is named after.

**The KL penalty.** On every pass the layer records

> KL = kl_weight · mean over the batch ( Σ over all numbers of the code ½ · (μ² + σ² − 1 − ln σ²) ).

A batch is the bundle of examples the network handles in one step. The term in brackets is never negative and is zero only when μ = 0 and σ = 1. So the penalty pulls the means to zero and the spreads to one: every cloud towards plain noise.

**The training loss.** The editor adds the reconstruction error and the penalty:

> loss = reconstruction error (mean over all numbers of the picture) + KL / (the number of numbers in the output).

The reconstruction error is binary cross-entropy when a Sigmoid sits right before the Output and the data lies in 0…1; otherwise it is the mean squared error. Dividing KL by the output's size (784 for a 1×28×28 picture) puts the penalty in the same "per number" units as the reconstruction error.

**Parameters.** None, so there are no initial values either.

**What the editor does.**

- On Build it checks that the first axis is even and shows the code's shape.
- Before training it looks for this layer in the graph, inside blocks too. If the layer is there and the task is reconstruction, the network counts as a VAE. The loss is called "reconstruction error (…) + KL", and the results gain a "Reconstruction · KL" line: the error and the penalty per number.
- After every epoch the gallery shows 8 originals, 8 reconstructions and 8 new pictures.
- For the Draw button it switches every such layer to "from noise", feeds the network zeros of the input's shape, then switches the mode back.
- On export to PyTorch the layer becomes `Reparameterize(kl_weight=1.0)`. Its class is copied into `model.py` whole, and the training script repeats the editor's loss and drawing.

```python
import torch

x = torch.randn(4, 32)                  # a batch of 4 examples: 16 means + 16 log-variances
mu, logvar = x.chunk(2, dim=1)          # 16 numbers each
logvar = logvar.clamp(-30.0, 20.0)
z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)   # the gradient reaches both mu and logvar
kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).flatten(1).sum(1).mean()
print(z.shape)                          # torch.Size([4, 16])
```

## Examples

### Simple example: a digit VAE from dense layers {#example-simple}

The encoder is two Linear layers. The "auto" connection flattens the 28×28 picture into 784 numbers, the first Linear squeezes them to 256 and the second to 32: 16 means and 16 log-variances. VAE sampling passes on a code of 16 numbers. The decoder mirrors the encoder: 16 → 256 → 784. The connection from `dec` to `squash` is set to ["vector → picture"](edge/to_image), which folds the 784 numbers back into a 1×28×28 picture. The Sigmoid maps the numbers into 0…1, like MNIST's pixels.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [1, 28, 28], "name": "image"}},
    {"id": "enc", "type": "Linear", "params": {"out_features": 256}},
    {"id": "act1", "type": "ReLU", "params": {}},
    {"id": "to_code", "type": "Linear", "params": {"out_features": 32}},
    {"id": "sample", "type": "Reparameterize", "params": {"kl_weight": 1.0}},
    {"id": "from_code", "type": "Linear", "params": {"out_features": 256}},
    {"id": "act2", "type": "ReLU", "params": {}},
    {"id": "dec", "type": "Linear", "params": {"out_features": 784}},
    {"id": "squash", "type": "Sigmoid", "params": {}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["image", "enc"], ["enc", "act1"], ["act1", "to_code"], ["to_code", "sample"], ["sample", "from_code"], ["from_code", "act2"], ["act2", "dec"], ["dec", "squash"], ["squash", "out"]],
  "edge_settings": [{"source": "dec", "target": "squash", "transform": "to_image", "params": {"channels": 1, "height": 28, "width": 28}}],
  "train": {"dataset": "mnist", "epochs": 20, "lr": 0.001, "batch_size": 128, "samples": 20000, "seed": 0},
  "expect": {"params": 415024, "out": [1, 28, 28], "shapes": {"to_code": [32], "sample": [16], "dec": [784]}}
}
```

That is 415,024 parameters: 200,960 in `enc`, 8,224 in `to_code`, 4,352 in `from_code` and 201,488 in `dec`. Open the example: MNIST and the training settings are picked for you. They are those of "Digit VAE" in the library: 20 epochs, a learning rate of 0.001, batches of 128, 20,000 examples. Press Train. The loss is called "reconstruction error (cross-entropy) + KL" because a Sigmoid stands before the Output. After every epoch the gallery shows originals, reconstructions and new digits from random codes. Then press Draw. Try a KL weight of 0 and compare the new pictures.

### Advanced example: a convolutional digit VAE {#example-advanced}

This is the same network as "Digit VAE (draws digits)" in the library. Two convolutions with stride 2 halve the picture on each side: 28 → 14 → 7. A convolution looks at neighbouring pixels together and uses the same weights all over the picture. The result is 64 channels of 7×7, or 3,136 numbers. The "auto" connection flattens them for a Linear with 32 outputs, and VAE sampling again gives a code of 16 numbers. The decoder walks the way back: a Linear to 3,136 numbers, a connection that folds them into a 64×7×7 picture, and two transposed convolutions that enlarge it to 14×14 and 28×28.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [1, 28, 28], "name": "image"}},
    {"id": "enc1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 4, "stride": 2, "padding": 1}},
    {"id": "act1", "type": "SiLU", "params": {}},
    {"id": "enc2", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 4, "stride": 2, "padding": 1}},
    {"id": "act2", "type": "SiLU", "params": {}},
    {"id": "to_code", "type": "Linear", "params": {"out_features": 32}},
    {"id": "sample", "type": "Reparameterize", "params": {"kl_weight": 1.0}},
    {"id": "from_code", "type": "Linear", "params": {"out_features": 3136}},
    {"id": "act3", "type": "SiLU", "params": {}},
    {"id": "dec1", "type": "ConvTranspose2d", "params": {"out_channels": 32, "kernel_size": 4, "stride": 2, "padding": 1}},
    {"id": "act4", "type": "SiLU", "params": {}},
    {"id": "dec2", "type": "ConvTranspose2d", "params": {"out_channels": 1, "kernel_size": 4, "stride": 2, "padding": 1}},
    {"id": "squash", "type": "Sigmoid", "params": {}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["image", "enc1"], ["enc1", "act1"], ["act1", "enc2"], ["enc2", "act2"], ["act2", "to_code"], ["to_code", "sample"], ["sample", "from_code"], ["from_code", "act3"], ["act3", "dec1"], ["dec1", "act4"], ["act4", "dec2"], ["dec2", "squash"], ["squash", "out"]],
  "edge_settings": [{"source": "act3", "target": "dec1", "transform": "to_image", "params": {"channels": 64, "height": 7, "width": 7}}],
  "train": {"dataset": "mnist", "epochs": 20, "lr": 0.001, "batch_size": 128, "samples": 20000, "seed": 0},
  "expect": {"params": 220385, "out": [1, 28, 28], "shapes": {"enc1": [32, 14, 14], "enc2": [64, 7, 7], "to_code": [32], "sample": [16], "from_code": [3136], "dec1": [32, 14, 14]}}
}
```

That is 220,385 parameters, almost half of the dense VAE in the simple example. Most of the weights sit in the Linear `to_code` (100,384), not in the convolutions. The example opens with the same training settings as in the library: 20 epochs, a learning rate of 0.001, batches of 128, 20,000 examples. After training, compare its new digits with the simple example's. You can also widen the code: give `to_code` 64 outputs, and the code becomes 32 numbers.
