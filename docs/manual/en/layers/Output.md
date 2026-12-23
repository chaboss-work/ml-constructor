---
id: layer/Output
title: Output — the network's answer
summary: Marks what the network answers and picks what it learns: classes, the next token at every position, or an output of any shape such as a picture or a latent.
group: layer/io
order: 20
keywords: output, выход, end of the network, classes, logits, per_token, every position, каждая позиция, any_shape, any shape, любая форма, language model, autoencoder, VAE, diffusion
---

## What it is

Output is the end of the network. It marks what the network answers and tells training what to compare that answer with. It has no weights, and the numbers pass through it unchanged.

The Output is also where you choose the kind of answer. By default it is one score per class: the network decides which class an example belongs to. "Every position" gives scores for the next token at every position of a text — the way a language model learns. "Any shape" allows a picture, a latent or any other array of numbers — the way an autoencoder, a VAE and a diffusion model learn.

While the network trains, a progress ring runs around the Output's icon. Afterwards the node shows the result: accuracy, R² or an error.

## Why you need it

- **A classifier.** The network gives n numbers, one score per class: 10 for MNIST digits, 2 for a yes/no answer. Training teaches it to give the right class the highest score.
- **Predicting a number (regression).** A price, a return, a temperature. The network gives one number, and the node shows R².
- **A language model.** With "Every position" on, the network guesses the next character at every position of a text — that is how a GPT learns.
- **A generative model.** With "Any shape" on, the network gives back a picture. An autoencoder and a VAE learn to return their input; a diffusion model learns to see the noise in a noisy picture.

A network has exactly one Output. If it ends in several branches, join them with a [Concat](layer/Concat) or an [Add](layer/Add) into one Output.

## How to use it

1. Find **Output** in the palette on the left, under "Input / output", or type its name into the search box. A click puts it on the canvas.
2. Connect the last layer to the Output. Nothing connects out of an Output.
3. Pick the kind of answer. For a classifier, leave both switches off. Turn on "Every position" for a language model, or "Any shape" for a picture or a latent.
4. Press **Build**. The Output shows the shape of the answer. Then press Train: the ring runs on the node and the result appears at the end.

### Every position (a language model) (per_token) {#per_token}

Off by default.

- **Off.** The Output takes a vector (n): one score per class.
- **On.** The Output takes a sequence (L, V): L positions with V scores each, one for every token in the vocabulary. A token is a piece of text the network sees as one unit; in Your text it is usually a single character. Position t learns to guess token t + 1, so a snippet of L characters gives L lessons at once instead of one.

Use it together with the [Your text](data/text) dataset: it is the only one that gives an answer for every position. The last layer of such a network is an [LM head](layer/LMHead), which outputs (L, V). If "Any shape" is on as well, "Every position" has no effect.

### Any shape (a picture, a latent…) (any_shape) {#any_shape}

Off by default. When on, the Output takes data of any shape and leaves it as it is.

What the network then learns is decided by its inputs:

- **One input, and the output has the input's shape.** That is reconstruction: an autoencoder learns to give back its input. If the network has a [Reparameterize](layer/Reparameterize) layer, it is a VAE, and it can draw new pictures from random codes.
- **Several inputs: a noisy picture, a step and maybe a class.** That is diffusion: the network learns to see the noise mixed into the picture. How the editor tells the inputs' roles apart is explained under [Input](layer/Input).
- **Anything else** — for example, an output whose shape differs from the input's. Such a network builds, runs once on random inputs (Run once) and exports, but does not train here. The editor says why.

A classifier does not need "Any shape": with it on, the network's output no longer counts as class scores.

## Limits

- **With no switch on, the Output takes only a vector.** An Auto connection flattens a picture or a sequence into a vector by itself: it picks the ["Flatten to a vector"](edge/flatten) transform. If the connection is set to a transform that keeps the data multi-dimensional, the build stops: the Output "takes a vector (one row of numbers)" but gets something else.
- **With "Every position", exactly two axes (L, V).**
- **A network has exactly one end.** With several ends the build stops: "the graph must end in one Output, but it has … ends". The fixes are "Join the ends with a Concat into one Output" or deleting the extra branch.
- **No layers after the Output.** The editor warns "the Output … is followed by …" and offers to move the Output to the end or to remove everything after it.
- **Without an Output node the network still builds, with a warning**: "the network ends at …, with no Output node". The fix adds an Output, with "Any shape" already on if the network's end is not a vector.
- **The dataset decides the number of outputs.** MNIST and CIFAR-10 need at least 10 scores. A number as the target (your table with a numeric column, the return of candles) needs exactly one number out. With "Every position", only Your text trains. Other datasets give the error "the network scores every position, but this dataset gives one label per row", with the fixes "Switch the Output's “Every position” off" and "Train on Your text instead".
- **No Softmax before the Output.** Training a classifier turns the scores into probabilities by itself. If a [Softmax](layer/Softmax) sits right before the Output, the editor warns that the probabilities are computed twice and offers to remove it.
- **An Output cannot be switched off or placed inside a block** (Repeat).
- **The server's limit.** A network of more than 25 million parameters does not train or run here; it can only be built and inspected.

## How it works

**Module and parameters.** The Output has no PyTorch module and 0 parameters. It only checks the shape and passes the data on. In the export it becomes one line, `h['out'] = h['head']` — the previous layer's value — and `forward()` returns `h['out']`.

**What the Output takes.**

| Mode | Takes | What an Auto connection does | What the network learns |
|---|---|---|---|
| Default | a vector (n) | flattens a picture or a sequence into a vector | to pick one of n classes; with a number as the target, to give one number |
| "Every position" | (L, V) | nothing when (L, V) arrives | to guess the next token at each of the L positions |
| "Any shape" | any shape | nothing | to reconstruct its input, or to see the noise |

**Classes.** The number of classes is the length of the vector that reaches the Output. Say the network gives the scores s_1, …, s_n and the right class is y. The loss — the number training drives down — is the cross-entropy:

> p_k = e^(s_k) / (e^(s_1) + … + e^(s_n)),  loss = −ln p_y

The first formula is softmax: it turns the scores into probabilities that add up to 1. The loss is small when the right class's probability is close to 1. Accuracy is the share of examples whose highest score belongs to the right class. The Try button shows these probabilities p_k for your own example. When the target is a number, the network must give exactly one number, and the loss is the mean squared error (MSE) or the mean absolute error (MAE), depending on how the data is set up.

**Every position.** The network gives a batch of shape (B, L, V), and Your text gives answers of shape (B, L): the character that follows each position. Training lays all positions of all snippets out as one long list of B · L examples and computes the same cross-entropy, averaged over all of them. The accuracy on the node is the share of characters guessed right over all positions. If "Every position" is off but the answers are the same, training takes only the last one: the character right after the snippet.

For this to be fair, position t must not see the characters after it, or the network learns to copy the answer. That is why a language model's attention is causal: in [GQAttention](layer/GQAttention) it is the ["Causal (only earlier tokens)"](layer/GQAttention#causal) setting, on by default.

**Any shape: reconstruction.** An example x goes through the network and comes out as x̂ of the same shape. If a Sigmoid sits right before the Output and the data lies between 0 and 1 (as MNIST does), the error is the binary cross-entropy; otherwise it is the mean squared difference between x̂ and x. A VAE adds the KL term — a penalty for how far its codes are from plain random noise — divided by the number of values in the output. After training the node shows "err …", the error on new pictures.

**Any shape: diffusion.** Pictures with brightness between 0 and 1 (like MNIST) are first moved to the range −1 to 1. For each picture, training takes a random step t (out of 1,000 by default) and random noise ε, and mixes them:

> x_t = √ᾱ_t · x + √(1 − ᾱ_t) · ε

Here ᾱ_t says how much of the picture is left at step t: the later the step, the more noise. The network gets x_t, the step and the class, and learns to give back ε; the loss is the mean squared difference. If the class Embedding has a spare row, the class is replaced by "no class" in 10 % of the examples, so the network also learns to draw without a hint.

**What the editor does.**

- At build time it checks the shape arriving at the Output against the chosen mode. On an Auto connection it picks the transform itself.
- It looks for the network's end: among the nodes with no outgoing connection it takes the Output node, or, if there is none, that single end.
- Before training it decides the task from the Output and the inputs, and checks that the dataset fits.
- While training it draws the progress ring on the node, and the result afterwards.

```python
import torch, torch.nn.functional as F

scores = torch.tensor([[2.0, 0.5, -1.0]])   # one example, 3 classes
label = torch.tensor([0])                    # the right class is 0
print(F.softmax(scores, dim=1))              # probabilities: 0.79, 0.18, 0.04
print(F.cross_entropy(scores, label))        # loss: -ln 0.79 ≈ 0.24
```

## Examples

### Simple example: an autoencoder for digits {#example-simple}

The network squeezes an MNIST picture of 784 numbers into 32 and rebuilds it. The Output has "Any shape" on. The connection `squash → out` is set to "Fold into an image (C×H×W)": it folds the 784 numbers back into the input's shape (1, 28, 28).

```mlc-graph
{
  "nodes": [
    {"id": "image", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "enc", "type": "Linear", "params": {"out_features": 32}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "dec", "type": "Linear", "params": {"out_features": 784}},
    {"id": "squash", "type": "Sigmoid", "params": {}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["image", "enc"], ["enc", "act"], ["act", "dec"], ["dec", "squash"], ["squash", "out"]],
  "edge_settings": [{"source": "squash", "target": "out", "transform": "to_image", "params": {"channels": 1, "height": 28, "width": 28}}],
  "train": {"dataset": "mnist"},
  "expect": {"params": 50992, "out": [1, 28, 28], "shapes": {"enc": [32], "dec": [784]}}
}
```

There are (784 · 32 + 32) + (32 · 784 + 784) = 25,120 + 25,872 = 50,992 parameters. The network has one input and its output has the same shape, so the editor picks reconstruction: the right answer for every picture is the picture itself. A Sigmoid sits before the Output, so every output lies between 0 and 1, like MNIST's pixels, and the error is the binary cross-entropy. After training the node shows "err …", and the Draw button puts the originals next to their reconstructions. This network does not draw new digits. For that it needs a Reparameterize layer between `enc` and `dec`, as in "Digit VAE" from the library.

### Advanced example: a small GPT that learns at every position {#example-advanced}

The network reads 64 characters of text. The Embedding turns each character's number into a vector of 64 numbers. The attention and the Gated MLP rework those vectors; both blocks already contain their normalization and skip connection. The LM head gives 96 scores at each of the 64 positions, one for every character in the vocabulary. "Every position" is on, so the Output takes (64, 96) as it is.

```mlc-graph
{
  "nodes": [
    {"id": "chars", "type": "Input", "params": {"shape": [64]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 96, "embedding_dim": 64}},
    {"id": "attn", "type": "GQAttention", "params": {"heads": 4, "kv_heads": 2}},
    {"id": "mlp", "type": "GatedMLP", "params": {"hidden": 192}},
    {"id": "norm", "type": "RMSNorm", "params": {}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 96}},
    {"id": "out", "type": "Output", "params": {"per_token": true}}
  ],
  "edges": [["chars", "emb"], ["emb", "attn"], ["attn", "mlp"], ["mlp", "norm"], ["norm", "head"], ["head", "out"]],
  "train": {"dataset": "text"},
  "expect": {"params": 61632, "out": [64, 96], "shapes": {"emb": [64, 64], "head": [64, 96]}}
}
```

The network has 61,632 parameters, and their number does not depend on the snippet length: the same weights work at every position. Before training, open Data, paste your text (or use the example) and press Apply. The "Fit vocabulary" button sets the Embedding's and the LM head's vocabulary to the number of different characters in the text.

Your text gives 64 answers for every snippet. Position 0 learns to guess character 1, position 1 learns character 2, and position 63 the character right after the snippet. The loss is averaged over all 64 positions, so every snippet is 64 lessons. The attention is causal, so position t sees only characters 0 to t. After training the Output node shows the share of characters guessed right. The Write button continues your phrase: the network reads the last 64 characters, takes the last position's scores, picks a character, appends it and repeats.

Turn "Every position" off and the Output expects a vector, so an Auto connection flattens (64, 96) into 6,144 numbers. The network becomes a classifier with 6,144 "classes", which makes no sense here. To learn only the last character, set the `head → out` connection to "Sequence → one vector" with the last step. The output becomes (96), and every snippet gives one lesson instead of 64.
