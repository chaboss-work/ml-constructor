"""Stage 31 (addition) — a hint for every layer of the palette: what it is good at and when to take it.

The editor shows them when the pointer rests on a layer (in the palette and in the inspector), under
the layer's one-line description. Every layer of the registry has one — a test keeps it so.
"""

from __future__ import annotations

from .i18n import N_

#: layer type -> (its strengths, the tasks and places it suits)
LAYER_GUIDE: dict[str, tuple[str, str]] = {
    "AdaLayerNorm": (
        N_("Lets a condition (the timestep, a class, a text) steer every token cheaply: one small Linear makes the shift and the scale."),
        N_("The last norm of a DiT or FLUX denoiser, or wherever a network must behave differently for each condition."),
    ),
    "AdaptiveAvgPool2d": (
        N_("Always gives the same output size whatever the size of the picture, so the network stops depending on the input resolution."),
        N_("Before the classifier head of a CNN (an output of 1×1 is global average pooling), when pictures come in different sizes."),
    ),
    "Add": (
        N_("Merges branches with no new weights and no wider shape; with a skip input it makes a residual connection, which keeps gradients flowing in deep networks."),
        N_("Residual (skip) connections as in ResNet and transformers; summing branches of the same shape."),
    ),
    "AddNoise": (
        N_("Makes the noisy training example of a diffusion model inside the graph, with the standard noise schedule and no code."),
        N_("Training a diffusion model: a clean latent and a timestep in, a noisy latent out, in front of the denoiser."),
    ),
    "AttentionBlock": (
        N_("Every token sees every other one; the norm in front and the residual let deep stacks train steadily."),
        N_("Encoders of pictures, text and audio (ViT, CLIP, Whisper); followed by an MLP block it makes a whole transformer layer."),
    ),
    "AvgPool2d": (
        N_("Shrinks the picture (by half with stride 2) with no weights, keeping a smooth summary of each window; less touchy about noise than max pooling."),
        N_("Shrinking feature maps in CNNs where every pixel counts a little: smooth textures, LeNet-style networks."),
    ),
    "BatchNorm1d": (
        N_("Keeps every feature near mean 0 and variance 1 over the batch: larger learning rates, faster and steadier training."),
        N_("Between the Linear (or Conv1d) layers of an MLP on tables, with batches of 16 rows or more; for tiny batches take LayerNorm."),
    ),
    "BatchNorm2d": (
        N_("Normalizes every channel over the batch and the picture: the classic speed-up of CNN training, and a little regularization too."),
        N_("After convolutions in CNNs (Conv → BatchNorm → ReLU), with batches of 16 or more; for tiny batches take GroupNorm."),
    ),
    "Concat": (
        N_("Keeps everything its inputs carry, side by side; the next layers decide what to combine."),
        N_("U-Net skip connections; joining features from different branches or sources (a picture and a table)."),
    ),
    "Conv1d": (
        N_("Learns short patterns along time, shared over the whole sequence: few weights, fast, sees the local context."),
        N_("Audio, sensors, price series, text by characters; the front end in front of attention, as in Whisper."),
    ),
    "Conv2d": (
        N_("Learns small filters shared over the whole picture: few weights, finds a thing wherever it is, builds edges → shapes → objects layer by layer."),
        N_("Pictures and anything laid out on a grid: classification, detection, segmentation, denoisers."),
    ),
    "Conv3d": (
        N_("Learns patterns in space and time (or depth) together."),
        N_("Video, CT and MRI scans, other 3-D volumes; it is heavy, so keep its channels few."),
    ),
    "ConvTranspose2d": (
        N_("Learns how to make a picture larger: a trainable up-sampling."),
        N_("Decoders and generators (autoencoders, GANs, segmentation heads); if a checkerboard pattern shows, try Upsample + Conv2d."),
    ),
    "CrossAttentionBlock": (
        N_("Lets one sequence read another of any length: the way to steer a network by a text, a picture or a sound."),
        N_("Decoders that look at an encoder (translation, speech to text), text-to-image models, TripoSR."),
    ),
    "DiTBlock": (
        N_("A transformer block whose every part is steered by the condition; adaLN-Zero starts it as doing nothing, so deep stacks train steadily."),
        N_("Diffusion transformers (DiT): removing the noise from a latent's patch tokens, given the timestep and the class."),
    ),
    "DoubleStreamBlock": (
        N_("The text and the picture keep weights of their own yet see each other in one attention: the picture follows the text closely."),
        N_("FLUX-style text-to-image denoisers: the first blocks of the stack."),
    ),
    "Dropout": (
        N_("Cheap and strong regularization: the network cannot lean on any single unit, so it overfits less."),
        N_("When the training accuracy runs far ahead of the one on new data; after big Linear layers, p = 0.1–0.5. It is off when the network is measured or used."),
    ),
    "Embedding": (
        N_("Turns token ids into learned vectors, where similar tokens end up close; far cheaper than one-hot vectors."),
        N_("The first layer for text, characters, categories with many values, item ids in recommendations."),
    ),
    "Flatten": (
        N_("Reshapes for free: no weights, the numbers stay as they are."),
        N_("Between the convolutions and the Linear head of a CNN, or wherever a vector is needed."),
    ),
    "Formula": (
        N_("Any activation you can write down: an idea tried in a minute, with coefficients the network can learn."),
        N_("Experiments with activations (Swish-β, a learned ReLU slope), checking an idea from a paper."),
    ),
    "GELU": (
        N_("A smooth ReLU: lets small negative values through a little, which often trains slightly better in deep networks."),
        N_("Transformers (BERT, GPT, ViT) and the MLP blocks of modern models."),
    ),
    "GQAttention": (
        N_("Rotary positions carry over to longer texts; grouped key/value heads take much less memory per token at almost the same quality."),
        N_("Modern decoder LLMs (Llama 3, Qwen3, Mistral) and any model of long sequences."),
    ),
    "GRU": (
        N_("Remembers across long sequences with fewer weights than an LSTM, and trains a little faster."),
        N_("Sequences of middle length: series, sensor data, small text models when a transformer is too big."),
    ),
    "GatedMLP": (
        N_("The gate lets every token choose what passes: better quality than a plain MLP of the same size."),
        N_("The feed-forward part of modern LLMs (SwiGLU in Llama and Qwen, GeGLU in Gemma)."),
    ),
    "GroupNorm": (
        N_("Normalizes groups of channels within each example, so it works with any batch size, even 1."),
        N_("CNNs trained with small batches: diffusion U-Nets, detection, segmentation, large pictures."),
    ),
    "Input": (
        N_("Says the shape of one example; every layer after it is checked against it."),
        N_("Every network starts here: (features,) for a table, (C, H, W) for pictures, (L,) for token ids."),
    ),
    "LMHead": (
        N_("One score for every token of the vocabulary: a Linear without bias, as in GPT and Llama."),
        N_("The last layer of a language model, which picks the next token."),
    ),
    "LSTM": (
        N_("Memory cells with gates keep information over long stretches: the classic cure for vanishing gradients in recurrent networks."),
        N_("Series and text where order matters and sequences are long: speech, forecasting."),
    ),
    "LatentAttention": (
        N_("Keys and values squeezed through a small latent: the cache shrinks many times over while the quality stays that of full attention."),
        N_("Large LLMs with long contexts, where the key/value cache is the bottleneck (DeepSeek-V2 and V3)."),
    ),
    "LayerNorm": (
        N_("Normalizes every example on its own: does not depend on the batch and works the same in training and in use."),
        N_("Transformers and recurrent networks (each position on its own), small batches, sequences of any length."),
    ),
    "LeakyReLU": (
        N_("Like ReLU, but negative inputs keep a small slope, so units cannot die."),
        N_("When many ReLU units fall silent (dead ReLU); GAN discriminators."),
    ),
    "Linear": (
        N_("The workhorse: every input number feeds every output, so it learns any linear mix; simple and fast."),
        N_("Tables and flattened features, classifier heads, projections inside attention and MLPs."),
    ),
    "MLPBlock": (
        N_("Works on every token alone after attention has mixed them; the norm in front and the residual keep deep stacks steady."),
        N_("The second half of every transformer layer (ViT, CLIP, Whisper), after an attention block."),
    ),
    "MaxPool2d": (
        N_("Shrinks the picture with no weights, keeping the strongest response of each window; tolerant to small shifts."),
        N_("Shrinking feature maps in classifier CNNs (VGG, the stem of ResNet)."),
    ),
    "MoE": (
        N_("Many experts, but each token runs through only a few: much more capacity for the same compute per token."),
        N_("Large LLMs (DeepSeek, Mixtral, Qwen3-MoE), where capacity matters more than memory."),
    ),
    "MultiheadAttention": (
        N_("Every token gathers from every other one, in several heads at once: links between distant elements in a single step."),
        N_("Sequences where far-apart elements matter: text, sets, patches of a picture. Add positions, a norm and a residual around it, or take the attention block."),
    ),
    "Output": (
        N_("Marks what the network answers, so training knows what to compare with the right answer."),
        N_("The end of every network."),
    ),
    "PatchEmbed": (
        N_("Turns a picture into a short sequence of tokens a transformer can read; the class token gathers a summary."),
        N_("Vision transformers: ViT, the image side of CLIP, DiT, DINO."),
    ),
    "PositionEmbedding": (
        N_("Tells a transformer the order of the tokens: a learned table fits your data, sinusoids need no weights and take any length."),
        N_("After an embedding or patch tokens, in front of attention: text encoders, ViT, Whisper."),
    ),
    "PositionalEncoding": (
        N_("Fixed sinusoids: positions with no weights, for sequences of any length."),
        N_("The classic transformer and small sequence models."),
    ),
    "PredictClean": (
        N_("Turns the predicted noise into a guess of the clean latent in one step, so you can see and score what the model sees."),
        N_("Diffusion models: after the denoiser, to train on or check the clean result."),
    ),
    "RMSNorm": (
        N_("Cheaper than LayerNorm (no mean, no bias) and just as steadying: the standard of LLMs."),
        N_("Modern LLMs (Llama, Qwen, Mistral, DeepSeek), in front of attention and the MLP."),
    ),
    "RNN": (
        N_("The simplest recurrent layer: few weights, easy to follow."),
        N_("Short sequences and learning how recurrence works; for long ones take an LSTM or a GRU."),
    ),
    "ReLU": (
        N_("Fast and simple, does not saturate for positive numbers: deep networks train well with it."),
        N_("The default activation of MLPs and CNNs."),
    ),
    "Reparameterize": (
        N_("Draws a random latent so that gradients still flow through it: the trick that makes a VAE trainable."),
        N_("The middle of a variational autoencoder (VAE), between the encoder and the decoder."),
    ),
    "GrowingNet": (
        N_("A layer whose size is not drawn but grows from the vectors that reach it: GNG, SOINN or ESOINN inside the graph."),
        N_("Clustering an encoder's features, prototypes for a classifier (RBF units), quantizing an embedding."),
    ),
    "Repeat": (
        N_("Stacks the same block N times in one node: a deep network with no layers copied by hand."),
        N_("Transformer stacks, ResNet stages, any block that repeats."),
    ),
    "SiLU": (
        N_("Smooth and lets small negative values through; often a little better than ReLU in deep networks."),
        N_("Diffusion models, EfficientNet, YOLO, the gates of LLMs."),
    ),
    "Sigmoid": (
        N_("Squeezes any number into 0…1, which reads as a probability or a gate."),
        N_("Yes/no answers, gates, pictures in 0…1 at the end of a decoder; deep inside a network it saturates, so take ReLU or GELU there."),
    ),
    "Similarity": (
        N_("Scores how well a picture matches a text by the angle between their embeddings, with a learned temperature."),
        N_("CLIP-style models: searching pictures by text and back, zero-shot classification."),
    ),
    "SingleStreamBlock": (
        N_("One set of weights for text and picture together, attention and MLP side by side: fewer weights and faster than the double-stream block."),
        N_("FLUX-style denoisers: the later blocks, after the double-stream ones."),
    ),
    "SliceTokens": (
        N_("Keeps only the part of a sequence you need, with no weights."),
        N_("After joint text and picture blocks (keeping the picture tokens), taking the class token, cutting a context."),
    ),
    "Softmax": (
        N_("Turns scores into probabilities that add up to 1."),
        N_("Showing the probabilities of the classes; to train a classifier it is not needed, because the loss applies it itself."),
    ),
    "Tanh": (
        N_("Squeezes numbers into -1…1 around zero: steadier than Sigmoid inside a network."),
        N_("Recurrent cells, answers in -1…1 (GAN pictures scaled to -1…1), small networks."),
    ),
    "TimestepEmbedding": (
        N_("Turns the timestep number into a rich vector, so the network knows how noisy its input is."),
        N_("Every diffusion model: it feeds the condition of DiT, FLUX and U-Net blocks."),
    ),
    "TransformerEncoderLayer": (
        N_("A whole transformer layer in one node: attention and an MLP, with residuals and norms."),
        N_("Encoders of text, series and sets; stack several of them (or wrap one in a repeated block)."),
    ),
    "Transpose": (
        N_("Swaps two axes for free, with no weights."),
        N_("Turning (channels, time) into (time, channels) in front of attention or a recurrent layer, and back."),
    ),
    "TriplaneSample": (
        N_("Reads 3-D features at any point cheaply, from three flat planes instead of a full 3-D grid."),
        N_("NeRF-style 3-D reconstruction (TripoSR): asking for density and colour at points."),
    ),
    "TriplaneTokens": (
        N_("A compact learned 3-D representation, as tokens a transformer can work on."),
        N_("Picture-to-3D models (TripoSR): the triplane they start from."),
    ),
    "TriplaneTransformer": (
        N_("Fills the triplane from a single picture by attending to it."),
        N_("3-D reconstruction from one picture (the backbone of TripoSR)."),
    ),
    "TriplaneUpsample": (
        N_("Turns triplane tokens back into planes twice as fine: finer 3-D detail."),
        N_("After the triplane transformer, before sampling (TripoSR)."),
    ),
    "UNet2D": (
        N_("A path down and a path up with skips: sees the whole picture and keeps the fine detail, steered by the timestep and a context."),
        N_("Diffusion denoisers of pictures (Stable Diffusion) and tasks like segmentation."),
    ),
    "Unpatchify": (
        N_("Puts patch tokens back together into a picture, with no weights."),
        N_("The end of a vision transformer that answers with a picture (DiT, masked autoencoders)."),
    ),
    "Upsample": (
        N_("Enlarges a feature map with no weights and no checkerboard pattern."),
        N_("Decoders and U-Nets: Upsample + Conv2d instead of ConvTranspose2d."),
    ),
    "VAEDecoder": (
        N_("Turns a small latent back into a full picture, so the rest of the network works in a space 48 times smaller."),
        N_("The end of latent diffusion (Stable Diffusion) and of VAE generation."),
    ),
    "VAEEncoder": (
        N_("Squeezes a picture into a small latent (8 times smaller per side) that keeps what the eye cares about."),
        N_("In front of latent diffusion (Stable Diffusion) and in VAE training."),
    ),
}
