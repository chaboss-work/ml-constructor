---
id: layer/VAEEncoder
title: VAE encoder (VAEEncoder) from Stable Diffusion
summary: Squeezes a picture into a small latent, as Stable Diffusion does: levels of ResNet blocks that halve the size and an attention in the middle; with 4 levels the latent is 8 times smaller per side.
group: layer/diffusion
order: 20
keywords: VAE, encoder, Stable Diffusion, latent, ResNet, GroupNorm, image compression, latent diffusion, scaling factor, 0.18215, энкодер, латент
---

## What it is

The VAE encoder turns a picture into a latent: a small "picture of features". A latent has few channels (4 by default), and its sides are several times shorter than the picture's. With the default settings, for example, a 3×512×512 picture becomes a 4×64×64 latent. That is 48 times fewer numbers, yet the latent keeps what the eye cares about: shapes, colours, where things are.

The layer is built like the VAE encoder of Stable Diffusion. It is made of levels. On each level residual ResNet blocks do the work, then the picture is halved on each side. The narrowest part has an attention that links every point of the latent with every other. At the end the layer returns the latent's mean, multiplied by a scale.

Its partner is the [VAE decoder](layer/VAEDecoder), which turns a latent back into a picture.

## Why you need it

- **Latent diffusion.** Stable Diffusion removes noise not from the picture itself but from its latent, which has 48 times fewer numbers. The encoder makes that latent.
- **An autoencoder for pictures.** An encoder followed by a decoder learns to compress a picture and rebuild it.
- **A VAE that draws.** Give the encoder twice the latent channels and put [VAE sampling](layer/Reparameterize) after it, and you have a variational autoencoder. Once trained, it draws new pictures from noise.
- **A look at a real architecture.** With the default settings the encoder and the [decoder](layer/VAEDecoder) together reproduce the VAE of Stable Diffusion 1.5: 83,653,863 parameters, as many as its published weights.

When not to use it:

- Small pictures can make do with a couple of [Conv2d](layer/Conv2d) layers with stride 2, as in the [convolutional digit VAE](layer/Reparameterize#example-advanced).
- Image classification needs no latent: use a convolutional network with a [Linear](layer/Linear) head.

## How to use it

1. Find **VAE encoder** in the palette on the left, in the "Generative" family, or type "VAE" or VAEEncoder into the search box. A click adds it to the canvas.
2. Connect an Input holding a picture (C, H, W) to it, or a layer that outputs a picture.
3. Set the channels per level so that every number divides by the norm group count. The picture's height and width must divide by 2 to the power (number of levels − 1).
4. Press **Build**. The node shows the latent's shape and the parameter count.
5. What usually follows is a [VAE decoder](layer/VAEDecoder), [VAE sampling](layer/Reparameterize), or [Add noise](layer/AddNoise) for diffusion.

### Latent channels (latent_channels) {#latent_channels}

How many channels the output latent has. The default is 4, as in Stable Diffusion; the smallest value is 1.

More channels mean more numbers in the latent and a more faithful rebuild, but less compression. If [VAE sampling](layer/Reparameterize) follows the encoder, set twice the channels the code needs: 8 channels become a code of 4, made of 4 means and 4 log-variances.

### Channels per level (block_channels) {#block_channels}

A comma-separated list: the channels of each level. The default is `128, 256, 512, 512`. The list's length is the number of levels.

- After every level except the last, the picture is halved on each side. With 4 levels the latent is 8 times smaller per side, with 3 levels 4 times, with 2 levels 2 times, and with 1 level the size stays.
- Every number must divide by "Norm groups".
- Wider levels mean more parameters: a 3×3 convolution's weights grow with the square of the channel count. The examples below use `32, 64, 64` for MNIST and CIFAR-10.

### ResNet blocks per level (layers_per_block) {#layers_per_block}

How many residual ResNet blocks work on each level before it shrinks. The default is 2; the smallest value is 1. Each block is two 3×3 convolutions with normalization. More blocks make the network deeper and bigger. The examples below use 1 for 28×28 and 32×32 pictures.

### Norm groups (groups) {#groups}

Into how many groups each GroupNorm inside the layer splits the channels. GroupNorm is a normalization that brings the numbers within each group of channels to mean 0 and spread 1, and it does not depend on the batch size. The default is 32; the smallest value is 1. Every level's channels must divide by it. For narrow levels such as 32 or 64 channels, use 8.

### Latent scale (scaling) {#scaling}

What the output latent is multiplied by. The default is 0.18215: Stable Diffusion does this so that the latent's numbers are about as large as diffusion noise. As the field's hint says, the decoder divides by the same number before it starts.

When the encoder and the decoder follow each other with the same scale, the multiplication and the division cancel and the value changes nothing. When the latent goes on into [VAE sampling](layer/Reparameterize), or into a diffusion model you train from scratch, 1 is handy: the latent leaves unchanged. The smallest value is 0.001, and the check lets no smaller one through: the decoder divides by this number, and 0 would make the latent all zeros.

## Limits

- **The input is a picture (C, H, W).** If a vector arrives, the "auto" connection tries to fold it into a picture ([vector → picture](edge/to_image)). If that fails, the build stops with a shape error.
- **The sides must divide by 2 to the power (levels − 1).** Otherwise you get an error such as "the image 30×30 must divide by 4 (it is halved 2 times)". Change the Input's size or the number of levels. Or take the fix in Problems: a [learnable projection](edge/project) on the connection stretches the picture to the nearest size that fits, 32×32 here.
- **The channels must divide by the groups.** Otherwise: "every level's channels must divide by the 32 norm groups, got [24, 64]". The editor offers a group count that fits, one click away.
- **The list of levels cannot be empty**, and it must hold whole numbers above zero.
- **Only the mean comes out.** The last convolutions compute 2 · latent_channels channels, a mean and a log-variance, as in Stable Diffusion, but the layer drops the second half. For a VAE with a random code, put [VAE sampling](layer/Reparameterize) after it.
- **The norm epsilon is fixed inside** at 10⁻⁶.
- **Size.** With the default settings the encoder has 34,163,664 parameters. That is over 25 million, so it can be built and inspected here, but not trained or run. Shrink the channels to train it.
- **The attention in the middle** compares every point of the latent with every other one. The work grows with the square of the number of points: a 64×64 latent has 4,096 points and 4,096 × 4,096 pairs.

## How it works

Say a picture (C, H, W) arrives, the levels have c₁, c₂, …, c_L channels, each level has b ResNet blocks and the latent has k channels. The shrink factor is f = 2^(L−1).

1. **In.** A 3×3 convolution turns C channels into c₁. Shape (c₁, H, W).
2. **Levels.** On level i, b ResNet blocks work; the first one moves the channels to cᵢ. Then, unless it is the last level, the picture gets one row and one column of zeros on the right and at the bottom, and a 3×3 convolution with stride 2 halves it. After all the levels the shape is (c_L, H/f, W/f).
3. **Middle.** A ResNet block, the attention, another ResNet block. The shape stays.
4. **Out.** GroupNorm, SiLU, a 3×3 convolution to 2k channels and a 1×1 convolution. The first k channels are the mean; the layer multiplies them by the scale and returns them: (k, H/f, W/f).

**A ResNet block** is two stages of "GroupNorm → SiLU → 3×3 convolution" plus a residual connection: the input is added to the result. When the channel count changes, the input passes through a 1×1 convolution before the addition. SiLU is the activation x · sigmoid(x).

**The attention** in the middle has one head over all points: Linear layers make a query, a key and a value from each point, and each point gathers the others' values weighted by how well its query matches their keys. A GroupNorm comes first, and the result is added to the input.

> output = (the mean from the convolutions) · scaling, shape (k, H/f, W/f).

**Parameters.** A 3×3 convolution from a channels to b has 9ab weights and b biases. A GroupNorm over c channels has 2c (a scale and a shift per channel). So the parts have:

| Part | Parameters |
|---|---|
| in: a 3×3 convolution from C to c₁ | 9 · C · c₁ + c₁ |
| a ResNet block from a to b | 2a + 9ab + b + 2b + 9b² + b, plus ab + b when a ≠ b |
| the shrink on a level of c | 9c² + c |
| the attention over c channels | 2c + 4 · (c² + c) |
| out | 2c_L + 9 · c_L · 2k + 2k + 2k · 2k + 2k |

For example, the input convolution for a 1×28×28 picture and c₁ = 32 has 9 · 1 · 32 + 32 = 320 parameters, and a ResNet block from 32 to 32 has 18,624.

**Initial values.** Convolutions and Linear layers take PyTorch's usual initial values: random numbers within ±1/√n, where n is the number of inputs of one output number (9 · the input channels for a 3×3 convolution). GroupNorm starts with a scale of 1 and a shift of 0.

**Training.** The encoder learns together with the whole network: the gradient arrives from the loss through the decoder or through the diffusion part. The layer has no loss of its own.

**What the editor does.**

- On Build it checks that the input is a picture, that its sides divide by f and that the channels divide by the groups. It shows the latent's shape and the parameter count.
- If a vector arrives, the "auto" connection tries to fold it into a picture.
- On export to PyTorch the layer becomes a line like `VAEEncoder(in_channels=1, latent_channels=2, block_channels=[32, 64, 64], layers_per_block=1, groups=8, eps=1e-06, scaling_factor=0.18215)`. The class is copied into `model.py` whole, along with the ResNet blocks and the attention.

```python
import torch

enc = VAEEncoder(in_channels=3, latent_channels=4, block_channels=[32, 64, 64],
                 layers_per_block=1, groups=8)   # the class from the exported model.py
x = torch.rand(2, 3, 32, 32)                      # a batch of two pictures
print(enc(x).shape)                               # torch.Size([2, 4, 8, 8]): 3 levels, f = 4
```

## Examples

### Simple example: a digit autoencoder from Stable Diffusion's blocks {#example-simple}

An encoder with three levels, `32, 64, 64`, shrinks a 28×28 digit four times per side: a 2×7×7 latent, which is 98 numbers instead of 784, 8 times fewer. A decoder with the same levels rebuilds a 1×28×28 picture, and the Sigmoid maps the numbers into 0…1, like MNIST's pixels. Both layers have the same scale, so it cancels out. The norm groups are 8: with 32 groups, a level of 32 channels would leave one channel per group.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [1, 28, 28], "name": "image"}},
    {"id": "enc", "type": "VAEEncoder", "params": {"latent_channels": 2, "block_channels": [32, 64, 64], "layers_per_block": 1, "groups": 8}},
    {"id": "dec", "type": "VAEDecoder", "params": {"out_channels": 1, "block_channels": [32, 64, 64], "layers_per_block": 1, "groups": 8}},
    {"id": "squash", "type": "Sigmoid", "params": {}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["image", "enc"], ["enc", "dec"], ["dec", "squash"], ["squash", "out"]],
  "train": {"dataset": "mnist", "epochs": 20, "lr": 0.001, "batch_size": 128, "samples": 20000, "seed": 0},
  "expect": {"params": 949887, "out": [1, 28, 28], "shapes": {"enc": [2, 7, 7], "dec": [1, 28, 28]}}
}
```

That is 949,887 parameters: 364,408 in the encoder and 585,479 in the decoder. The training settings are those of "Digit VAE" in the library. Open the example and press Train. The loss is called "reconstruction error (cross-entropy)", and after every epoch the gallery shows originals and reconstructions. This network cannot draw new digits: Draw shows originals with their reconstructions and suggests adding "VAE sampling". Try a latent of 1 channel or of 4 and compare the reconstructions.

### Advanced example: a training step of latent diffusion {#example-advanced}

This is how Stable Diffusion learns, in miniature. The encoder squeezes a 3×32×32 CIFAR-10 picture into a 4×8×8 latent. [Add noise](layer/AddNoise) mixes the latent with random noise of the same shape, in proportions set by the step number. The [U-Net](layer/UNet2D) receives the noisy latent, the step number and the picture's class through an [Embedding](layer/Embedding), and guesses the noise. Its guess is the network's output, of shape 4×8×8.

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
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["image", "enc"], ["enc", "add"], ["noise", "add"], ["timestep", "add"], ["label", "emb"], ["add", "unet"], ["timestep", "unet"], ["emb", "unet"], ["unet", "out"]],
  "edge_settings": [{"source": "emb", "target": "unet", "transform": "flatten", "params": {}}],
  "expect": {"params": 1378196, "out": [4, 8, 8], "shapes": {"enc": [4, 8, 8], "add": [4, 8, 8], "unet": [4, 8, 8]}}
}
```

That is 1,378,196 parameters: 367,344 in the encoder, 704 in the Embedding and 1,010,148 in the U-Net. Training such a network compares the U-Net's guess with the `noise` input by the mean squared error. The Train button does not train this graph: it has four inputs, and diffusion training here can only fill a noisy picture, a timestep and a class. The editor says so: "it also takes image, which diffusion training here cannot fill". The graph builds, and Run once and export work. To train diffusion in the editor, start from "Digit diffusion (draws digits)" in the library: there the training itself adds the noise to the pictures.
