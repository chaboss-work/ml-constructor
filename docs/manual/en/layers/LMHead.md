---
id: layer/LMHead
title: LM head — a score for every token of the vocabulary
summary: The last layer of a language model: turns a token's vector into scores for every token of the vocabulary and can take the Embedding table as its weights.
group: layer/llm
order: 20
keywords: LMHead, LM head, language model head, vocabulary, scores, logits, weight tying, tie embeddings, unembedding, голова языковой модели, словарь
---

## What it is

The LM head is the last layer of a language model. It takes a token's vector of D numbers and gives one score for every token of the vocabulary. The vocabulary is every token the model knows: characters, words or pieces of words. The higher a token's score, the more likely the model thinks it comes next.

Inside is one weight matrix: it has as many rows as there are tokens in the vocabulary, with D numbers in each row. A token's score is the dot product of the vector and that token's row, that is the sum of the products of matching numbers. There is no bias. In effect it is a [Linear](layer/Linear) without bias.

The head can be tied to the [Embedding](layer/Embedding), the table at the start of the network that turns a token id into a vector. Then the head has no weights of its own: it uses the same table. Gemma, small Qwen3 models and Llama 3.2 do this.

## Why you need it

- **The output of any language model.** The Embedding at the start turns token ids into vectors, and the LM head at the end turns vectors back into scores over the vocabulary. "Your GPT" and all the flagship language models in the [library](canvas/palette) end this way.
- **Fewer parameters.** With tying, one table does two jobs. Gemma 3 1B has a vocabulary of 262,144 tokens at D = 1,152: the table is 301,989,888 numbers, almost a third of the whole model. Tying saves a second matrix of the same size.
- **The editor knows it is the output.** If a dataset needs a different number of answers, a fix in the list of problems changes this head's "Vocabulary size".

When to take something else:

- Classifying pictures and tables sometimes needs a bias: take a [Linear](layer/Linear).
- If the model has to give a single number (a price, say) rather than scores, a [Linear](layer/Linear#out_features) with one output is the natural choice too.

## How to use it

1. Find **LM head** in the palette on the left, in the "Language model" family, or type "LMHead" into the search box. A click puts the layer on the canvas.
2. Put it at the end of the network, usually after the final [RMSNorm](layer/RMSNorm), and connect it to the Output.
3. Set "Vocabulary size". It must match the number of rows of the Embedding at the start of the network.
4. If you need one answer per row of data, as in the ["Next token"](data/tokens) dataset, set the connection before the head to ["Sequence → one vector"](edge/seq_pool) in `last` mode. Then the head reads only the last token.
5. If you need an answer at every position, as in the ["Your text"](data/text) dataset, switch on ["Every position"](layer/Output#per_token) on the Output.
6. Press **Build**. The last axis of the shape becomes the vocabulary size.

### Vocabulary size (vocab) {#vocab}

How many scores the head gives, that is how many tokens the vocabulary has. 256 by default, at least 1.

- The head holds vocab · D weights. With a vocabulary of 32 and D = 64 that is 2,048.
- Use the same number as the Embedding's rows ([number of tokens](layer/Embedding#num_embeddings)). In the "Next token" dataset the token ids run from 0 to vocab − 1, and the dataset's vocabulary equals the network's number of outputs. If the Embedding has fewer rows, an id is taken modulo their number, and different tokens get the same vector.
- In "Your text", the vocabulary is up to vocab of the text's most frequent characters. If the text has more different characters, the rarest share one common sign. If it has fewer, the extra scores are not used when generating.

In the library's real models the vocabulary ranges from 32,000 (Mixtral) to 262,144 (Gemma 3).

### Tie to the Embedding (tie_embedding) {#tie_embedding}

Use the Embedding table as the head's weights. Off by default.

- **On:** the head takes the table of the first Embedding in the network. It is the very same matrix, not a copy: the head has 0 parameters of its own, and training changes the table from both ends at once.
- **The sizes must match:** the Embedding has as many rows as the head's vocabulary, and as many numbers per row as arrive at the head (D).
- **Off:** the head has its own vocab × D matrix.

Switch it on when the vocabulary is large and the network small: there the head is a noticeable share of all the parameters. Gemma 3, small Qwen3 models and Llama 3.2 do this.

## Limits

- **Any input shape;** the head works along the last axis: (D) → (vocab), (L, D) → (L, vocab).
- **No bias,** and there is no way to switch one on.
- **An Output without "Every position" expects one vector.** If the head gives scores at every position (L, vocab) while "Every position" is off on the Output, an "auto" connection flattens them into one vector of L · vocab numbers ([flatten](edge/flatten)). The network builds, but these are no longer scores over the vocabulary. That is why the flagships put "Sequence → one vector" before the head.
- **Tying without an Embedding.** The build stops with the error "LM head 'head' is tied to the Embedding, but the graph has no Embedding" and the fix "Switch off “Tie to the Embedding”".
- **Tying with different sizes.** The error is "LM head 'head' is tied to the Embedding 'emb', but their sizes differ: the embedding is 32 x 64 (vocabulary x size) and the head needs 64 x 64". If only the vocabulary differs, the editor offers "Set the head's vocabulary to 32, as the embedding's", and switching the tie off as well.
- **Several Embeddings.** The head ties to the first of them in graph order.
- **A tied head starts from different numbers.** The head's own matrix starts with small random numbers (a spread of 0.02), while the Embedding table starts with a spread of 1.
- **Size.** The head of Llama 3.1 8B is 128,256 × 4,096 = 525,336,576 weights, 21 times the server's training limit of 25 million parameters. Such a network can be built and inspected, not trained.
- **The number of answers does not match the data.** If the dataset needs, say, 10 classes, the editor offers the fix "Give “head” 10 outputs (one per class)", which changes "Vocabulary size".

## How it works

Let W be the head's matrix of size vocab × D. For a token's vector x of D numbers, the score of token t is:

> s_t = W[t, 0] · x_0 + W[t, 1] · x_1 + … + W[t, D−1] · x_(D−1), for t = 0, 1, …, vocab − 1.

**Shapes.** (D) → (vocab). For a sequence, (L, D) → (L, vocab): the same matrix is applied at every position.

**Parameters.** vocab · D. A tied head has 0: its matrix is the Embedding table itself, and the network's total counts it once.

**Starting values.** The head's own matrix is filled with random numbers from a normal distribution with mean 0 and standard deviation 0.02. A tied head takes the Embedding table as it is: PyTorch's `nn.Embedding` starts with a standard deviation of 1.

**From scores to probabilities.** Scores are not probabilities yet: they can have any sign and do not add up to 1. The softmax turns them into probabilities:

> p_t = e^(s_t) / (e^(s_0) + e^(s_1) + … + e^(s_(vocab−1))).

During training the loss function does this, cross-entropy (`nn.CrossEntropyLoss`): loss = −log p of the right token. So no separate Softmax layer is needed after the head.

**Training.** The gradient of the loss with respect to row t of the matrix is (p_t − y_t) · x, where y_t = 1 for the right token and 0 for the others. With plain gradient descent the step goes against the gradient: the right token's row moves towards the vector x, and the other rows move away from it, the more so the higher their probability was. With tying, a table row gets gradient from both ends: as the token's vector at the input and as the pattern for its score at the output.

**Generation.** After training on "Your text", the "Write with your model" panel takes the last position's scores and picks the next character. At "Boldness" 0 it takes the most likely one. Otherwise the scores are divided by the boldness and go through the softmax. Only the top-k most likely characters stay (0 means all), and of those only the most likely ones until their probabilities add up to top-p (1 means all). The character is drawn at random from the rest, by their probabilities.

**What the editor does.**

- It shows the output shape (…, vocab) and the number of parameters; a tied head shows 0 on its node.
- When building, it finds the Embedding to tie to and checks the sizes; errors appear in the list of [problems](check/diagnosis) with fixes.
- When exporting to PyTorch, the `LMHead` class is copied into `model.py`, and the node becomes the line `LMHead(dim=64, vocab=32, tie=True)`. The tie itself is a separate line at the end of `__init__`: `self.n_head.weight = self.n_emb.emb.weight`.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

vocab, D = 32, 64
emb = nn.Embedding(vocab, D)
x = torch.randn(16, D)                 # 16 positions after the final RMSNorm
scores = F.linear(x, emb.weight)       # a tied head: its weights are the Embedding table
probs = scores[-1].softmax(-1)         # probabilities of the token after the last position
print(scores.shape, probs.shape)       # torch.Size([16, 32]) torch.Size([32])
```

## Examples

### Simple example: a character-pair model {#example-simple}

The smallest possible language model: an Embedding and a head, nothing in between. It trains on the ["Your text"](data/text) dataset, in windows of 32 characters, with a vocabulary of up to 96 characters. "Every position" is on at the Output: at every position the model guesses the next character. There is no attention, so every character knows only itself. All such a model can learn is which character usually follows which.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [32]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 96, "embedding_dim": 64}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 96}},
    {"id": "out", "type": "Output", "params": {"per_token": true}}
  ],
  "edges": [["in", "emb"], ["emb", "head"], ["head", "out"]],
  "train": {"dataset": "text"},
  "expect": {"params": 12288, "out": [32, 96], "shapes": {"emb": [32, 64], "head": [32, 96]}}
}
```

It has 12,288 parameters: 96 · 64 = 6,144 in the Embedding table and as many in the head. The output is [32, 96]: at each of the 32 positions, a score for every character of the vocabulary. Switch on "Tie to the Embedding" on the head and press "Build": the head's node shows 0 parameters, and the network 6,144. To train it, open "Data", paste your text or press "Use the example", then "Apply & preview" and "Train".

### Advanced example: a small LLaMA with a tied head {#example-advanced}

Two Llama-3-style layers in a [Repeat](layer/Repeat) block: [attention](layer/GQAttention) with a RoPE base of 500,000, as in Llama 3, and a [gated MLP](layer/GatedMLP). The head is tied to the Embedding table, as in Llama 3.2. The dataset is ["Next token"](data/tokens): from 16 tokens, guess the 17th, so the connection `norm → head` is set to "Sequence → one vector" in `last` mode.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 32, "embedding_dim": 64}},
    {"id": "layers", "type": "Repeat", "params": {"repeat": 2, "layers": [
      {"type": "GQAttention", "params": {"heads": 4, "kv_heads": 2, "head_dim": 16, "rope_theta": 500000.0}},
      {"type": "GatedMLP", "params": {"hidden": 192}}
    ]}},
    {"id": "norm", "type": "RMSNorm", "params": {}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 32, "tie_embedding": true}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "emb"], ["emb", "layers"], ["layers", "norm"], ["norm", "head"], ["head", "out"]],
  "edge_settings": [{"source": "norm", "target": "head", "transform": "seq_pool", "params": {"mode": "last"}}],
  "train": {"dataset": "tokens"},
  "expect": {"params": 100672, "out": [32], "shapes": {"layers": [16, 64], "norm": [16, 64], "head": [32]}}
}
```

It has 100,672 parameters, and the head has 0. The Embedding table, 32 × 64 = 2,048 numbers, works twice: at the start it turns a token id into a vector, and at the end it scores every token of the vocabulary against those same vectors. Without tying the network would have 102,720 parameters. The saving here is about 2 %, because the vocabulary is tiny; in Gemma 3 1B it is almost a third of the model. Set the head's "Vocabulary size" to 64 and press "Build": an error about the sizes appears, with the fix "Set the head's vocabulary to 32, as the embedding's".
