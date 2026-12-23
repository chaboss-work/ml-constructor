---
id: layer/UNet2D
title: U-Net (Stable Diffusion) — a convolutional denoiser with a path down and back up
summary: Stable Diffusion's denoiser: from a noisy picture or latent, its diffusion timestep and a context (a text or a class) it predicts the noise; levels of convolutions go down and back up with skip connections.
group: layer/diffusion
order: 80
keywords: U-Net, UNet, Stable Diffusion, denoiser, latent, ResNet, cross-attention, skip connections, diffusion
---

## What it is

A U-Net is a network of convolutions shaped like the letter U. The left half is the path down: at every level the picture shrinks by half while the channels grow, and the network sees ever larger features. The right half is the path up: the picture grows back to its original size. Skip connections carry what each level saw on the way down across to the same level on the way up — so fine detail is not lost.

In Stable Diffusion the U-Net removes noise. It gets a noisy latent — a compressed picture — the diffusion timestep (how much noise was mixed in) and a text, and answers what noise is in the latent. The timestep reaches every convolutional block, and transformer blocks read the text by cross-attention: on the levels whose flag is on, and in the middle.

In the constructor the whole U-Net is one layer with three inputs: the latent, the timestep and the context. The context is a text (a sequence of tokens) or a class (one vector).

## Why you need it

- **Diffusion denoisers of pictures.** Stable Diffusion is built this way; its flagship is in the palette. A small U-Net can learn to draw MNIST digits by class.
- **Inspecting a real U-Net.** The default settings repeat the U-Net of Stable Diffusion 1.5.

When not to use it:

- If the noise is easier to remove with a transformer over patches, use the [DiT block](layer/DiTBlock) or the FLUX blocks ([double-stream](layer/DoubleStreamBlock) and [single-stream](layer/SingleStreamBlock)).
- If you only need to compress a picture into a latent and back, there are the [VAE encoder](layer/VAEEncoder) and the [VAE decoder](layer/VAEDecoder).
- If the network must answer with a class rather than a picture, it needs no U-Net: [convolutions](layer/Conv2d) and a [Linear](layer/Linear) will do.

## How to use it

1. Find **U-Net (Stable Diffusion)** in the palette on the left, in the "Generative" family, or type its name into the search box. A click puts the layer on the canvas.
2. With the first connection feed the latent — a noisy picture (C, H, W), such as an Input [1, 28, 28].
3. With the second feed the timestep — an Input [1] straight into the U-Net. No [Timestep embedding](layer/TimestepEmbedding) is needed: it is already inside.
4. With the third feed the context — a text (L, D) from a text encoder, or a class: Input [1] → [Embedding](layer/Embedding), with [Flatten to a vector](edge/flatten) on the connection into the U-Net.
5. Set "Out channels" — for training, as many as the latent has.
6. Set the channels per level and the attention flags; check that the channels divide by the number of groups and of heads.
7. Draw a connection to the [Output](layer/Output) and switch on its "Any shape (a picture, a latent…)".
8. Press **Build**. The connections get the labels "latent", "timestep" and "context".

A ready network with this layer — Stable Diffusion — is in the palette, under "Flagships: images, 3D, sound, vision" ([the palette and the flagships](canvas/palette)).

### Out channels (out_channels) {#out_channels}

How many channels the U-Net's answer has. 4 by default — the number of channels in Stable Diffusion's latent; at least 1.

The answer's height and width are the latent's, and the U-Net takes its number of input channels from the latent itself. To train diffusion, the output must have the input's shape: use 1 for MNIST digits and 3 for CIFAR-10. Otherwise the network only builds and runs.

### Channels per level (block_channels) {#block_channels}

How many channels each level has — a list of numbers separated by commas. 320, 640, 1280, 1280 by default, as in Stable Diffusion 1.5.

The number of levels is the list's length. Every level but the last halves the picture: with four levels a 64×64 latent becomes 32×32, 16×16 and 8×8. Every number must divide by the number of groups and by the number of heads. The first number c₀ also sets the size of the timestep vector: 4 · c₀. The more channels, the more parameters — roughly as the square. For MNIST digits, 32, 64 is enough.

### ResNet blocks per level (layers_per_block) {#layers_per_block}

How many ResNet blocks each level has on the way down. 2 by default, at least 1.

On the way up each level has one block more: each of them joins its input with one result put aside on the way down, and on the way down the input convolution's output, the blocks' outputs and the downsamplings' outputs are all put aside. A ResNet block is two 3×3 convolutions with the diffusion timestep added between them. If attention is on for the level, a transformer block follows every ResNet block.

### Cross-attention per level (attention_levels) {#attention_levels}

One flag, 0 or 1, per level, in the same order as the channels. 1, 1, 1, 0 by default.

1 — a transformer block follows every ResNet block of the level: attention of the pixels to each other, cross-attention to the context and an MLP. 0 — convolutions only. In the middle of the U-Net there is always a transformer, whatever the flags. Attention over pixels is expensive: a 64×64 level has 4,096 pixels, and each is compared with each. For MNIST digits, 0, 1 does well: attention only on the 14×14 level.

### Heads (heads) {#heads}

How many heads each transformer block inside has. 8 by default, at least 1.

Every level's channels must divide by the number of heads; a head's size is the level's channels divided by the number of heads. The number of heads does not change the number of parameters.

### Norm groups (groups) {#groups}

How many groups the channels are split into by the GroupNorm normalization. 32 by default, at least 1.

GroupNorm evens out the numbers within each group of channels over all pixels at once. Every level's channels must divide by the number of groups. Small networks do well with 8. The number of groups does not change the number of parameters.

## Limits

- **Three inputs in a strict order:** latent (C, H, W), timestep (one number), context (a sequence (L, D) or a vector). All three are needed: with a different number of connections the build stops with a hint to connect them in the order latent → timestep → context. If the order is mixed up, the shapes usually do not fit, and the editor offers to reconnect the inputs.
- **The context is always needed.** The transformer in the middle of the U-Net reads it whatever the flags. Even to draw with no condition, something must go into the context input — a class, for example.
- **The timestep is one number per example.** Otherwise the error is "its input “timestep” is one number per example (Input [1]), got …".
- **The channels divide by the groups.** Otherwise the error is "every level's channels must divide by the … norm groups, …", with one-click fixes using a fitting number of groups.
- **As many flags as levels.** Otherwise the build stops, and the editor offers the fix "Use one flag per level: …".
- **The channels divide by the heads.** Otherwise the error is "channels … do not split into … heads", with fixes using a fitting number of heads.
- **The height and the width divide by 2 to the power (levels − 1).** Otherwise the error is "the latent H×W must divide by … (it is halved … times)". A 28×28 picture takes at most three levels: 28 divides by 4 but not by 8.
- **It trains only as diffusion:** an output of the latent's shape, an Output with "Any shape", an Input [1] with the timestep straight into the "timestep" input, and at most one Input [1] with the class through an Embedding — handy to feed into the "context" input. There must be no other inputs. Training here cannot fill a text input — such a network is only built, run and exported.
- **Size.** Stable Diffusion 1.5's U-Net has 859,520,964 parameters: it is only built and inspected here. Training and "Run once" work up to 25 million parameters. On the online version of the site the network trains only in [Google Colab](train/colab).

## How it works

**The timestep → a vector.** The timestep t is turned into c₀ numbers — cosines and sines of t at different frequencies — and goes through Linear → [SiLU](layer/SiLU) → Linear: out comes a timestep vector of 4 · c₀ numbers. If the context is one vector (a class), a Linear also turns it into 4 · c₀ numbers and adds it to the timestep vector. That is how the class reaches every ResNet block. Besides, this vector becomes one token for cross-attention.

**The input.** A 3×3 convolution turns the latent's C channels into c₀. Its output is put aside for a skip connection.

**The path down.** Each level has layers_per_block ResNet blocks (each followed by a transformer if the flag is 1). Every block's output is put aside for a skip connection. At the end of every level but the last, a 3×3 convolution with a stride of 2 halves the picture; its output is put aside too.

**The middle.** A ResNet block → a transformer → a ResNet block.

**The path up.** The levels go in reverse order. Each has layers_per_block + 1 ResNet blocks: before each one, its input is joined along the channels with the last result put aside on the way down. Transformers follow the same flags. At the end of every level but the last, the picture is doubled (each pixel repeated 2×2) and goes through a 3×3 convolution.

**The output.** GroupNorm → SiLU → a 3×3 convolution from c₀ channels to out_channels.

**A ResNet block.** GroupNorm → SiLU → 3×3 convolution → plus a Linear of SiLU(the timestep vector) — one number per channel, the same for every pixel → GroupNorm → SiLU → 3×3 convolution → plus the block's input (through a 1×1 convolution if the number of channels changes).

**A transformer block** on a level with ch channels. A GroupNorm and a 1×1 convolution, then every pixel becomes a token of ch numbers. Then three steps, each after a [LayerNorm](layer/LayerNorm) and with the input added back: attention of the pixels to each other; cross-attention, where the queries come from the pixels and the keys and values from the context's tokens; a GEGLU MLP — Linear(ch → 8 · ch), one half multiplied by the [GELU](layer/GELU) of the other, Linear(4 · ch → ch). Then the tokens are folded back into a picture, a 1×1 convolution, and the input added back.

**The shapes** in the simple example below: [1, 28, 28] → input [32, 28, 28] → level 1 [32, 28, 28] → downsampling [32, 14, 14] → level 2 [64, 14, 14] → middle [64, 14, 14] → up: level 2 [64, 14, 14] → upsampling [64, 28, 28] → level 1 [32, 28, 28] → output [1, 28, 28].

**Parameters.** Let c₀ be the first level's channels, D the size of a context token, C the latent's channels.

> a ResNet block from in to out channels: 9 · in · out + 9 · out² + 4 · c₀ · out + 2 · in + 5 · out, plus in · out + out if in ≠ out;
> a transformer on a level with ch channels: 20 · ch² + 2 · D · ch + 21 · ch;
> the timestep vector: 20 · c₀² + 8 · c₀; the class vector: 4 · c₀ · D + 4 · c₀; the input: 9 · C · c₀ + c₀; the output: 2 · c₀ + 9 · c₀ · out_channels + out_channels; each downsampling and upsampling on a level with c channels: 9 · c² + c.

For example, a ResNet block from 32 to 32 channels with c₀ = 32 has 22,752 parameters, and a transformer on 64 channels with a context of 32 numbers has 87,360. The default settings, on a 4×64×64 latent and a 77×768 text, give 859,520,964 — exactly Stable Diffusion 1.5's U-Net.

**Starting values.** Convolutions and Linears get PyTorch's usual random weights, GroupNorms and LayerNorms ones and zeros. There are no special zero starting values like the DiT block's.

**Training.** As for any diffusion network here: the editor takes a picture from the dataset, maps its pixels from 0…1 to −1…1, picks a random step, mixes in noise and teaches the U-Net to name that noise; the error is the mean squared difference. It draws by starting from pure noise and taking it away bit by bit, step by step. If the class's Embedding has a spare "no class" row, guidance works — as in the [DiT block example](layer/DiTBlock#example-advanced).

**What the editor does.**

- It checks the three inputs, the groups, the heads, the number of flags and the latent's size.
- It labels the connections with the inputs' names: "latent", "timestep", "context".
- On [export to PyTorch](train/export) the layer becomes a line like `UNet2DCondition(in_channels=1, out_channels=1, block_channels=[32, 64], layers_per_block=1, attention_levels=[0, 1], heads=4, context_dim=32, groups=8, eps=1e-05, class_dim=32)`, and the U-Net's classes are copied into the file whole.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

x = torch.randn(1, 32, 28, 28)            # 32 channels, a 28×28 picture
temb = torch.randn(1, 128)                # the timestep vector: 4 · 32 numbers
norm1, conv1 = nn.GroupNorm(8, 32), nn.Conv2d(32, 32, 3, padding=1)
time = nn.Linear(128, 32)
norm2, conv2 = nn.GroupNorm(8, 32), nn.Conv2d(32, 32, 3, padding=1)
h = conv1(F.silu(norm1(x))) + time(F.silu(temb))[:, :, None, None]   # the timestep: one number per channel
out = x + conv2(F.silu(norm2(h)))         # a ResNet block with its skip
print(out.shape)                          # torch.Size([1, 32, 28, 28])
```

## Examples

### Simple example: a U-Net draws a digit by class {#example-simple}

The network learns to draw an MNIST digit of the class you ask for. The "noisy digit" input is a noisy digit [1, 28, 28]; the "timestep" input is the step number, straight into the U-Net. The "class" input is the digit's number; an [Embedding](layer/Embedding) with 11 rows (the spare one means "no class") turns it into [1, 32], and a Flatten to a vector connection into a vector [32]. The U-Net adds it to the timestep vector, so every ResNet block knows the class. The U-Net has two levels — 32 channels at 28×28 and 64 at 14×14 — and attention only on the second level and in the middle. The output has 1 channel, like the input.

```mlc-graph
{
  "nodes": [
    {"id": "noisy", "type": "Input", "params": {"shape": [1, 28, 28], "name": "noisy digit"}},
    {"id": "timestep", "type": "Input", "params": {"shape": [1], "name": "timestep"}},
    {"id": "label", "type": "Input", "params": {"shape": [1], "name": "class"}},
    {"id": "class_embed", "type": "Embedding", "params": {"num_embeddings": 11, "embedding_dim": 32}},
    {"id": "unet", "type": "UNet2D", "params": {"out_channels": 1, "block_channels": [32, 64], "layers_per_block": 1, "attention_levels": [0, 1], "heads": 4, "groups": 8}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["label", "class_embed"], ["noisy", "unet"], ["timestep", "unet"], ["class_embed", "unet"], ["unet", "out"]],
  "edge_settings": [{"source": "class_embed", "target": "unet", "transform": "flatten", "params": {}}],
  "train": {"dataset": "mnist"},
  "expect": {"params": 988289, "out": [1, 28, 28], "shapes": {"class_embed": [1, 32], "unet": [1, 28, 28]}}
}
```

After "Build" the U-Net has 987,937 parameters and the whole network 988,289. Without Flatten to a vector the class would arrive as a sequence of one token [1, 32]: only cross-attention would read it, and the Linear from the class to the timestep vector would not appear — 4,224 parameters fewer. The editor recognises diffusion with a class in this design: after every epoch it draws one digit of each class, and once trained, the "Draw with your model" panel lets you pick the class, the number of steps and the guidance.

### Advanced example: the library's mini Stable Diffusion {#example-advanced}

This is the mini version of the Stable Diffusion flagship: one denoising step from start to finish — picture → latent + noise → the U-Net's guess → picture. The [VAE encoder](layer/VAEEncoder) compresses a 3×32×32 picture into a 4×16×16 latent. [Add noise](layer/AddNoise) mixes in noise for the timestep. A small transformer reads a 16-token text, as in CLIP: Embedding → [position table](layer/PositionEmbedding) → 2 masked layers → LayerNorm. The U-Net gets the noisy latent, the timestep and the text — 16 tokens of 64 numbers — and predicts the noise. [Predict the clean latent](layer/PredictClean) works out a guess of the clean latent from the noisy one and the predicted noise, and the [VAE decoder](layer/VAEDecoder) unfolds it back into a 3×32×32 picture.

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [3, 32, 32], "name": "image"}},
    {"id": "vae_encoder", "type": "VAEEncoder", "params": {"latent_channels": 4, "block_channels": [32, 64], "layers_per_block": 1, "groups": 8, "scaling": 0.18215}},
    {"id": "noise", "type": "Input", "params": {"shape": [4, 16, 16], "name": "noise"}},
    {"id": "timestep", "type": "Input", "params": {"shape": [1], "name": "timestep"}},
    {"id": "add_noise", "type": "AddNoise", "params": {}},
    {"id": "text", "type": "Input", "params": {"shape": [16], "name": "text"}},
    {"id": "tokens", "type": "Embedding", "params": {"num_embeddings": 128, "embedding_dim": 64}},
    {"id": "positions", "type": "PositionEmbedding", "params": {"length": 16, "kind": "learned"}},
    {"id": "text_layers", "type": "Repeat", "params": {"repeat": 2, "layers": [{"type": "AttentionBlock", "params": {"heads": 4, "causal": true, "eps": 1e-05}}, {"type": "MLPBlock", "params": {"hidden": 128, "activation": "quick_gelu", "eps": 1e-05}}]}},
    {"id": "text_norm", "type": "LayerNorm", "params": {"last_axis": true, "eps": 1e-05}},
    {"id": "unet", "type": "UNet2D", "params": {"out_channels": 4, "block_channels": [32, 64], "layers_per_block": 1, "attention_levels": [1, 0], "heads": 4, "groups": 8}},
    {"id": "predict_clean", "type": "PredictClean", "params": {}},
    {"id": "vae_decoder", "type": "VAEDecoder", "params": {"out_channels": 3, "block_channels": [32, 64], "layers_per_block": 1, "groups": 8, "scaling": 0.18215}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["image", "vae_encoder"], ["vae_encoder", "add_noise"], ["noise", "add_noise"], ["timestep", "add_noise"], ["text", "tokens"], ["tokens", "positions"], ["positions", "text_layers"], ["text_layers", "text_norm"], ["add_noise", "unet"], ["timestep", "unet"], ["text_norm", "unet"], ["add_noise", "predict_clean"], ["unet", "predict_clean"], ["timestep", "predict_clean"], ["predict_clean", "vae_decoder"], ["vae_decoder", "out"]],
  "expect": {"params": 1537867, "out": [3, 32, 32], "shapes": {"vae_encoder": [4, 16, 16], "add_noise": [4, 16, 16], "text_norm": [16, 64], "unet": [4, 16, 16], "predict_clean": [4, 16, 16], "vae_decoder": [3, 32, 32]}}
}
```

After "Build" you see the latent [4, 16, 16] go through a U-Net of the same shape, and the text arrive as [16, 64]. The U-Net has 803,204 parameters here, the whole network 1,537,867. Attention is on at the first level (16×16) and off at the last — just as in Stable Diffusion's U-Net with its flags 1, 1, 1, 0. This network cannot train here: diffusion training cannot fill the "noise" and "text" inputs. It is built, run once on random inputs and exported. The real size of Stable Diffusion 1.5 can be inspected in the flagship in the [palette](canvas/palette).
