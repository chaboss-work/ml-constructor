---
id: layer/VAEDecoder
title: VAE decoder (VAEDecoder) from Stable Diffusion
summary: Turns a small latent back into a picture, as Stable Diffusion does: an attention in the middle and levels of ResNet blocks that double the size; with 4 levels the picture is 8 times larger per side.
group: layer/diffusion
order: 30
keywords: VAE, decoder, Stable Diffusion, latent, ResNet, GroupNorm, upsampling, image generation, scaling factor, 0.18215, декодер, латент
---

## What it is

The VAE decoder makes a picture out of a latent. A latent is a small "picture of features" with a few channels. The decoder enlarges it several times per side and turns it into pixel colours. With the default settings a 4×64×64 latent becomes a 3×512×512 picture.

The layer is built like the VAE decoder of Stable Diffusion and mirrors the [VAE encoder](layer/VAEEncoder). First, in the smallest part, an attention links every point of the latent with every other. Then come the levels: residual ResNet blocks on each, after which the picture doubles on each side. The last convolution gives the channel count you need: 3 for a colour picture, 1 for a black-and-white one.

The decoder is the part that draws. In Stable Diffusion it turns the denoised latent into a picture. In a variational autoencoder it turns a random code into a picture.

## Why you need it

- **The end of latent diffusion.** Diffusion works on a latent with 48 times fewer numbers, and the decoder makes the picture from it at the end.
- **Generation in a VAE.** Together with [VAE sampling](layer/Reparameterize), the decoder learns to draw from a random code. The Draw button feeds it noise and shows the new pictures.
- **An autoencoder.** Paired with an encoder, the decoder rebuilds the compressed picture.
- **A real architecture.** With the default settings the decoder has 49,490,199 parameters. Together with the encoder that is 83,653,863, as many as the published VAE of Stable Diffusion 1.5.

When not to use it:

- To simply double a small feature picture, an [Upsample](layer/Upsample) or a [ConvTranspose2d](layer/ConvTranspose2d) is enough.
- If the code is a vector rather than a picture, the connection first folds it into a picture. Simple networks are easier to build from a [Linear](layer/Linear) and transposed convolutions, as in the [convolutional digit VAE](layer/Reparameterize#example-advanced).

## How to use it

1. Find **VAE decoder** in the palette on the left, in the "Generative" family, or type "VAE" or VAEDecoder into the search box. A click adds it to the canvas.
2. Connect it to the layer that outputs the latent (C, h, w): a [VAE encoder](layer/VAEEncoder), [VAE sampling](layer/Reparameterize) or convolutions.
3. Set "Picture channels": 1 for MNIST, 3 for CIFAR-10. The channels per level must divide by the group count.
4. If the data's pixels lie in 0…1, put a [Sigmoid](layer/Sigmoid) after the decoder. The decoder itself has no activation at its output.
5. Press **Build**. The node shows the picture's shape and the parameter count.

### Picture channels (out_channels) {#out_channels}

How many channels the output picture has. The default is 3; the smallest value is 1. Use 3 for colour pictures (red, green, blue) and 1 for black-and-white ones. If the network learns to rebuild its input, the number must match the input's channels: the output's shape has to equal the input's.

### Channels per level (block_channels) {#block_channels}

A comma-separated list. The default is `128, 256, 512, 512`. You write it as for the encoder, from the narrow level to the wide one, and the decoder walks it backwards: it starts with the last, widest level on the small picture and ends with the first on the big one. That way one list fits both layers.

- After every level except the last, the picture doubles on each side: 8 times with 4 levels, 4 times with 3, 2 times with 2, and with 1 level the size stays.
- Every number must divide by "Norm groups".
- Wider levels mean more parameters. The examples below use `16, 32, 32` and `32, 64, 64` for MNIST and CIFAR-10.

### ResNet blocks per level (layers_per_block) {#layers_per_block}

How many residual ResNet blocks work on each level. The decoder puts one block more than you set: a value of 1 gives 2 blocks, 2 gives 3. That is how Stable Diffusion's decoder is built. The default is 2; the smallest value is 1. Each block is two 3×3 convolutions with normalization.

### Norm groups (groups) {#groups}

Into how many groups each GroupNorm inside the layer splits the channels. GroupNorm brings the numbers within each group of channels to mean 0 and spread 1, and it does not depend on the batch size. The default is 32; the smallest value is 1. Every level's channels must divide by it. For narrow levels such as 16 or 32 channels, use 8.

### Latent scale (scaling) {#scaling}

What the decoder divides the latent by before it starts. The default is 0.18215, the number the [VAE encoder](layer/VAEEncoder) multiplies the latent by in Stable Diffusion. The division brings the latent back to its original size.

Use the same scale as the encoder you pair it with. If the decoder follows convolutions or [VAE sampling](layer/Reparameterize) rather than a VAE encoder, 1 is handy: the latent enters unchanged. The build does not check this value. Zero means dividing by zero: the outputs become infinities and NaN, and Run once warns "Some outputs are not finite numbers (NaN or infinity)."

## Limits

- **The input is a latent (C, h, w).** If a vector arrives, the "auto" connection folds it into a picture ([vector → picture](edge/to_image)): 64 numbers, for example, become a 1×8×8 latent. To choose the shape yourself, set it on the connection.
- **No divisibility needed.** The decoder only enlarges, so a latent of any size fits.
- **The channels must divide by the groups.** Otherwise the build stops with "every level's channels must divide by the … norm groups", and the editor offers a group count that fits.
- **The list of levels cannot be empty**, and it must hold whole numbers above zero.
- **The norm epsilon is fixed inside** at 10⁻⁶.
- **No activation at the output.** The numbers can be anything, so add a Sigmoid for pixels in 0…1.
- **The size does not depend on the latent's sides.** Only convolutions and normalizations have parameters, so the default decoder weighs 49,490,199 parameters for any 4-channel latent. That is over 25 million: such a layer can be built and inspected, but not trained or run here.
- **The attention in the middle** works on the latent and compares each of its points with every other. The work grows with the square of the number of points.

## How it works

Say a latent (C, h, w) arrives, the levels have c₁, c₂, …, c_L channels, there are b blocks per level and the picture has k channels. The enlargement factor is f = 2^(L−1).

1. **Scale.** The latent is divided by scaling.
2. **In.** A 1×1 convolution from C channels to C, then a 3×3 convolution from C to c_L. Shape (c_L, h, w).
3. **Middle.** A ResNet block, the attention, another ResNet block.
4. **Levels, backwards:** c_L, …, c₂, c₁. Each runs b + 1 ResNet blocks; the first moves the channels to the level's count. Then, unless it is the last level, the picture doubles: each point is repeated as a 2×2 square ("nearest neighbour" upsampling), and a 3×3 convolution smooths the result. After all the levels the shape is (c₁, h·f, w·f).
5. **Out.** GroupNorm, SiLU and a 3×3 convolution down to k channels: (k, h·f, w·f).

**A ResNet block** is two stages of "GroupNorm → SiLU → 3×3 convolution" plus a residual connection: the input is added to the result, through a 1×1 convolution when the channel count changes. **The attention** has one head over all points of the latent, with a GroupNorm before it and a residual connection.

> output = convolutions( latent / scaling ), shape (k, h·f, w·f).

**Parameters.** A 3×3 convolution from a channels to b has 9ab + b, a 1×1 convolution ab + b, a GroupNorm over c channels 2c.

| Part | Parameters |
|---|---|
| in: the 1×1 and the 3×3 convolution | C² + C + 9 · C · c_L + c_L |
| a ResNet block from a to b | 2a + 9ab + b + 2b + 9b² + b, plus ab + b when a ≠ b |
| the attention over c channels | 2c + 4 · (c² + c) |
| the enlargement on a level of c | 9c² + c |
| out | 2c₁ + 9 · c₁ · k + k |

For example, in the decoder of the simple example below the way in from 4 channels to 32 costs 4² + 4 + 9 · 4 · 32 + 32 = 1,204 parameters.

**Initial values.** Convolutions and Linear layers take PyTorch's usual initial values: random numbers within ±1/√n, where n is the number of inputs of one output number. GroupNorm starts with a scale of 1 and a shift of 0.

**Training.** The decoder learns together with the whole network: the gradient arrives from the reconstruction error at the output. The layer has no loss of its own.

**What the editor does.**

- On Build it checks that the input has three axes and that the channels divide by the groups. It shows the picture's shape and the parameter count.
- It takes the latent's channel count C from the input's shape; there is no field for it.
- If a vector arrives, the "auto" connection folds it into a picture.
- On export to PyTorch the layer becomes a line like `VAEDecoder(out_channels=1, latent_channels=4, block_channels=[16, 32, 32], layers_per_block=1, groups=8, eps=1e-06, scaling_factor=1.0)`. The class is copied into `model.py` whole.

```python
import torch

dec = VAEDecoder(out_channels=3, latent_channels=4, block_channels=[32, 64, 64],
                 layers_per_block=1, groups=8)   # the class from the exported model.py
z = torch.randn(2, 4, 8, 8)                       # two latents
print(dec(z).shape)                               # torch.Size([2, 3, 32, 32]): 3 levels, f = 4
```

## Examples

### Simple example: rebuilding a digit from a 4×7×7 latent {#example-simple}

The encoder here is as simple as it gets: two convolutions with a kernel of 4 and stride 2 shrink a 28×28 digit to a 4×7×7 latent, 196 numbers instead of 784. A decoder with levels `16, 32, 32` enlarges the latent four times per side into a 1×28×28 picture, and the Sigmoid maps the numbers into 0…1. The decoder's scale is 1: there is no VAE encoder before it to multiply the latent by 0.18215.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [1, 28, 28], "name": "image"}},
    {"id": "c1", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 4, "stride": 2, "padding": 1}},
    {"id": "a1", "type": "SiLU", "params": {}},
    {"id": "c2", "type": "Conv2d", "params": {"out_channels": 4, "kernel_size": 4, "stride": 2, "padding": 1}},
    {"id": "dec", "type": "VAEDecoder", "params": {"out_channels": 1, "block_channels": [16, 32, 32], "layers_per_block": 1, "groups": 8, "scaling": 1.0}},
    {"id": "squash", "type": "Sigmoid", "params": {}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["image", "c1"], ["c1", "a1"], ["a1", "c2"], ["c2", "dec"], ["dec", "squash"], ["squash", "out"]],
  "train": {"dataset": "mnist", "epochs": 20, "lr": 0.001, "batch_size": 128, "samples": 20000, "seed": 0},
  "expect": {"params": 149481, "out": [1, 28, 28], "shapes": {"c1": [16, 14, 14], "c2": [4, 7, 7], "dec": [1, 28, 28]}}
}
```

That is 149,481 parameters, 148,181 of them in the decoder: it is almost the whole network. The training settings are those of "Digit VAE" in the library. Open the example and press Train. The loss is called "reconstruction error (cross-entropy)", and after every epoch the gallery shows originals and reconstructions. Try giving the latent 1 or 8 channels instead of 4 (the "Out channels" setting of `c2`) and compare the reconstructions.

### Advanced example: a Stable Diffusion style VAE draws CIFAR-10 pictures {#example-advanced}

Here Stable Diffusion's encoder and decoder stand at the two ends of a real variational autoencoder. The [VAE encoder](layer/VAEEncoder) outputs an 8-channel 8×8 latent. [VAE sampling](layer/Reparameterize) cuts it in half, 4 channels of means and 4 of log-variances, and passes on a random 4×8×8 latent. The decoder turns it into a 3×32×32 colour picture. Both scales are 1, so that the KL penalty is computed straight on the encoder's output.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [3, 32, 32], "name": "image"}},
    {"id": "enc", "type": "VAEEncoder", "params": {"latent_channels": 8, "block_channels": [32, 64, 64], "layers_per_block": 1, "groups": 8, "scaling": 1.0}},
    {"id": "sample", "type": "Reparameterize", "params": {"kl_weight": 1.0}},
    {"id": "dec", "type": "VAEDecoder", "params": {"out_channels": 3, "block_channels": [32, 64, 64], "layers_per_block": 1, "groups": 8, "scaling": 1.0}},
    {"id": "squash", "type": "Sigmoid", "params": {}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["image", "enc"], ["enc", "sample"], ["sample", "dec"], ["dec", "squash"], ["squash", "out"]],
  "train": {"dataset": "cifar10", "epochs": 20, "lr": 0.001, "batch_size": 128, "samples": 20000, "seed": 0},
  "expect": {"params": 959383, "out": [3, 32, 32], "shapes": {"enc": [8, 8, 8], "sample": [4, 8, 8], "dec": [3, 32, 32]}}
}
```

That is 959,383 parameters: 372,160 in the encoder and 587,223 in the decoder. Open the example: CIFAR-10 is picked for you, with the training settings of "Digit VAE" in the library. Press Train. The loss is called "reconstruction error (cross-entropy) + KL". After every epoch the gallery shows originals, reconstructions and new pictures; the decoder draws the new ones from a random 4×8×8 latent. After training, press Draw in the "Draw with your model" box. Compare how the new pictures change with a "KL weight" of 0.5 or 2.
