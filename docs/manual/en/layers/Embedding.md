---
id: layer/Embedding
title: Embedding — a table of vectors for tokens
summary: Turns token numbers into learned vectors: every number of the vocabulary has its own row in a table, and a sequence of L numbers becomes an (L, D) matrix.
group: layer/sequence
order: 10
keywords: embedding, token, vocabulary, vocab, nn.Embedding, lookup table, language model, GPT, class number
---

## What it is

A neural network works with numbers, while a text is made of letters and words. So the text is first cut into tokens — characters, words or pieces of words — and every token gets a number in a vocabulary: say, the space is 0, "e" is 1, "t" is 2. Embedding is a table with a row for every number of the vocabulary, and in each row a vector of D numbers. The layer takes a sequence of numbers and replaces every number by its row.

The input is L numbers, shape (L,). The output is (L, D): L vectors of D numbers each. The table's numbers are learned parameters: during training, tokens that turn up in similar places get similar vectors.

A token's number means nothing by itself: token 17 is not "more" than token 3. Feed the numbers straight into a Linear, and the network will believe that 3 and 4 are almost the same. The table gives every token a vector of its own, independent of the others.

## Why you need it

- **Language models.** The first layer of every GPT is an Embedding: token numbers → vectors, followed by attention and MLP blocks. In the library this is how "Your GPT" and the text parts of the flagships — CLIP and Whisper — begin.
- **The [Next token](data/tokens) and [Your text](data/text) datasets.** Both feed token numbers in, so a network for them starts with Input [L] → Embedding.
- **A class number as a hint.** In the library's diffusion model for digits, an Input [1] holding the digit's number goes into an Embedding of 11 rows: 10 digits plus one "no class" row. The resulting vector tells the network which digit to draw.

When you do not need it:

- the input is ordinary numbers — pixels, prices, table features. Embedding would drop their fractional parts and look rows up by number. Take a [Linear](layer/Linear);
- you need to tell the network the order of the tokens — that is what [PositionEmbedding](layer/PositionEmbedding) is for. Embedding answers "which token is this", PositionEmbedding "where does it stand".

## How to use it

1. Put an [Input](layer/Input#shape) with a one-dimensional shape [L], say [32]: the network will read windows of 32 tokens.
2. Find **Embedding** in the palette on the left, in the "Sequence" family, or type its name into the search box. Connect the Input to it.
3. Set "Vocab size" — how many different tokens there are — and "Embedding dim", the vector's length.
4. Follow it with layers for sequences: attention, [RNN](layer/RNN), [LSTM](layer/LSTM), [GRU](layer/GRU), or a [Linear](layer/Linear#per_token) with "Every position".
5. Press **Build**. The node shows the shape (L, D) and the number of parameters: vocab size × embedding dim.

### Vocab size (num_embeddings) {#num_embeddings}

How many rows the table has, that is how many different token numbers the layer tells apart. 1,000 by default, at least 1.

- **Make it equal to the data's vocabulary.** In the Next token and Your text datasets the vocabulary equals the network's output size — the number of scores it gives out: the "Out features" of the last Linear or the "Vocabulary size" of the [LM head](layer/LMHead#vocab).
- **Smaller than needed.** Too large a number causes no error: the layer takes the remainder after dividing by the vocab size. With 16 rows, tokens 3 and 19 get the same row, and the network can no longer tell them apart.
- **Larger than needed.** The extra rows are never picked: they are just wasted parameters.
- **With a tied head** (the LM head's ["Tie to the Embedding"](layer/LMHead#tie_embedding) switched on) the vocab size must match the head's vocabulary exactly, or the build stops.

### Embedding dim (embedding_dim) {#embedding_dim}

The length of every token's vector, D. 32 by default, at least 1.

The larger D, the more about a token fits into its vector, but the more parameters the table and the layers after it have. If attention follows, D must divide by its number of heads: 64 with 4 heads gives 16 numbers per head.

## Limits

- **The input is only a vector of numbers (L,).** An "[auto](edge/auto)" connection [flattens](edge/flatten) a sequence (L, F) or a picture into a vector, and the layer reads every number as a token number — almost never what you want. Put Embedding right after a one-dimensional Input.
- **Numbers are whole.** A fractional number loses its fractional part: 3.7 → 3. Negative and too large numbers wrap around (the remainder after dividing by the vocab size): −1 becomes the last row. No error comes up.
- **Layers in front of Embedding do not learn.** Picking a row by its number cannot be "nudged a little", so the gradient — the correction training sends backwards, to the earlier layers — does not pass through the numbers. Put a layer with weights in front of Embedding, and those weights stay at their starting values.
- **The Next token dataset needs an Input [L] with L at least 3.** Otherwise training stops: "the 'next token' dataset needs an Input of token ids, shape [L]… — put an Embedding after a 1-D Input".
- **A large vocabulary means a large table.** A vocabulary of 50,000 tokens with D = 768 is 38,400,000 parameters, above the limit: a network of more than 25 million parameters does not train on this server.

## How it works

The table E has the shape (N, D): N is the vocab size, D the embedding dim. For an input (t_1, …, t_L):

> i_k = the remainder of (the whole part of t_k) divided by N

> y_k = E[i_k] — row number i_k,   k = 1, …, L

The output is (L, D). There is no multiplication: the layer just picks rows.

**Parameters.** N · D. A 1,000 × 32 table has 32,000 parameters.

**Starting values.** Every number of the table is drawn at random from a normal distribution with mean 0 and spread 1, as with PyTorch's `nn.Embedding`.

**Training.** The gradient reaches only the rows of the tokens that occurred in the batch; the other rows get zero at that step. So the rows of rare tokens get corrections less often than those of frequent ones.

**The link with the LM head.** The [LM head](layer/LMHead) is a language model's last layer: for every position it gives a score for every token of the vocabulary. Its weights have the same shape as the table, (N, D). "Tie to the Embedding" makes the head use the table itself. The head then has 0 parameters of its own, and the tokens' vectors at the input and at the output are the same. The editor takes the network's first Embedding in order. If there is none, or the sizes differ, the build stops: "LM head … is tied to the Embedding …, but their sizes differ…".

**What the editor does.**

- When building, it checks that a vector (L,) arrives and gives out (L, D).
- For the [Run once](train/run-once) button it feeds such an input not random fractions but random numbers from 0 to N − 1.
- When exporting to PyTorch, the layer becomes the line `TokenEmbedding(1000, 32)`. The export file declares this small class itself: inside is an ordinary `nn.Embedding`, preceded by turning the numbers into whole ones and taking the remainder.

```python
import torch, torch.nn as nn

emb = nn.Embedding(16, 4)                       # a vocabulary of 16 tokens, vectors of 4 numbers
ids = torch.tensor([[3.0, 7.0, 3.0, 19.0]])     # numbers arrive as fractions
idx = torch.remainder(ids.long(), 16)           # as in the editor: 19 → 3
print(idx)                                      # tensor([[3, 7, 3, 3]])
y = emb(idx)                                    # shape (1, 4, 4)
print(torch.equal(y[0, 0], y[0, 3]))            # True: tokens 3 and 19 got the same row
```

## Examples

### Simple example: guess the next token {#example-simple}

The [Next token](data/tokens) dataset gives rows of 16 numbers in which a short random pattern of 2–4 tokens repeats, and the answer is the number that comes next. The vocabulary equals the network's output size, 16, so the Embedding has 16 rows. Every number becomes a vector of 32 numbers. The "auto" connection flattens (16, 32) into 512 numbers, in order of position, and an MLP of two Linear layers picks one of the 16 tokens.

```mlc-graph
{
  "nodes": [
    {"id": "tokens", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 16, "embedding_dim": 32}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 64}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 16}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["tokens", "emb"], ["emb", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "tokens"},
  "expect": {"params": 34384, "out": [16], "shapes": {"emb": [16, 32], "fc1": [64]}}
}
```

It has 34,384 parameters: 16 · 32 = 512 in the table, 512 · 64 + 64 = 32,832 in the first Linear, 1,040 in the second. Try removing the Embedding and connecting the Input straight to the Linear: the network then gets the numbers as ordinary numbers. Train both versions and compare the curves.

### Advanced example: a small GPT on your text {#example-advanced}

A language model that learns to continue [Your text](data/text) character by character. The window is 32 characters, the vocabulary the text's 96 most frequent characters; the rest share one "unknown" token. Embedding turns the numbers into vectors of 64 numbers, and [PositionEmbedding](layer/PositionEmbedding) adds each position's number to them. An [attention block](layer/AttentionBlock) with "Causal" switched on lets every position look only at the characters before it, an [MLP block](layer/MLPBlock) works on every position separately, and [LayerNorm](layer/LayerNorm) normalizes. The [LM head](layer/LMHead) with "Tie to the Embedding" gives, for each of the 32 positions, 96 scores — which character comes next. The Output with "Every position" trains the network at all positions at once.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [32]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 96, "embedding_dim": 64}},
    {"id": "pos", "type": "PositionEmbedding", "params": {}},
    {"id": "attn", "type": "AttentionBlock", "params": {"heads": 4, "causal": true}},
    {"id": "mlp", "type": "MLPBlock", "params": {"hidden": 256}},
    {"id": "norm", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 96, "tie_embedding": true}},
    {"id": "out", "type": "Output", "params": {"per_token": true}}
  ],
  "edges": [["in", "emb"], ["emb", "pos"], ["pos", "attn"], ["attn", "mlp"], ["mlp", "norm"], ["norm", "head"], ["head", "out"]],
  "train": {"dataset": "text"},
  "expect": {"params": 58304, "out": [32, 96], "shapes": {"emb": [32, 64], "pos": [32, 64], "head": [32, 96]}}
}
```

It has 58,304 parameters. The table holds 96 · 64 = 6,144, the positions 2,048, the attention 16,768, the MLP 33,216, LayerNorm 128 — and the head 0: it uses the Embedding's table. Without tying, the head would have another 96 · 64 = 6,144 weights of its own. The Embedding's vocab size, the LM head's vocabulary and the number of scores at the output are one and the same number, 96. Paste a text into the Data window, train the network, then open "Write with your model": the network continues your phrase.
