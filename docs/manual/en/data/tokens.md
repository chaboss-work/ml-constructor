---
id: data/tokens
title: Next token
summary: The language-model task in miniature: each row is a sequence of token ids repeating a short pattern, and the label is the token that comes next.
group: data
order: 30
keywords: tokens, next token, следующий токен, language model, языковая модель, Embedding, sequence, attention, внимание, synthetic dataset
---

## What it is

Next token is a small practice task for a language model. A token is a piece of text with a number: a letter, a syllable or a word. There is no real text here: the numbers themselves are the tokens.

Every row is a sequence of token ids that repeats a short random pattern of 2 to 4 tokens, such as `7 2 9 7 2 9 7 2`. The label is the id that comes next, here `9`. The network sees the sequence and learns to name what follows.

The dataset is made on the fly and downloads nothing. The vocabulary, how many different tokens there are, equals the network's number of outputs.

## Why you need it

- **To test a language model before real text.** If a network with an [Embedding](layer/Embedding) and [attention](layer/AttentionBlock) cannot learn to continue a pattern, it will not learn a book either.
- **To see a model "copy from its context".** The task is solved the way real models continue text: find where the current token appeared before and take what followed it.
- **It is quick.** The rows are short and there is nothing to download.

When not to use it: to train a model on real text, use [Your text](data/text). It does not suit pictures or tables either: it needs an input of token ids.

## How to use it

1. On the right, in the Training section, under Data, pick "Next token" in the Dataset field ([Dataset](train/dataset)).
2. Start the network with an [Input](layer/Input#shape) of shape `[L]`: L token ids. L must be at least 3.
3. Put an [Embedding](layer/Embedding) right after the Input: it turns every id into a vector of numbers. Its vocabulary size must be at least the network's number of outputs.
4. Then any sequence layers: [attention](layer/AttentionBlock), [MLPBlock](layer/MLPBlock), [Linear](layer/Linear).
5. At the end, one score per possible token: a last layer with K outputs, K being the vocabulary size. Leave "Every position" off on the [Output](layer/Output#per_token): a row has a single label.
6. Press Train.

### Sequence length (the Input's shape)

This is the L in `[L]`. The longer the sequence, the more repeats of the pattern the network sees. A pattern is 2 to 4 tokens long, but never longer than L − 1, so with L = 3 it is always two tokens.

### Vocabulary size (the number of outputs)

How many different tokens the rows hold. The ids run from 0 to K − 1, where K is the last layer's number of outputs. Give the [Embedding](layer/Embedding#num_embeddings) the same size.

## Limits

- **The input must be `[L]` with L ≥ 3.** With an Input of any other shape the network check stops training and suggests an Embedding after a one-dimensional Input. An L below 3 is an error too.
- **One label per row.** If "Every position" is on at the Output, the network check stops training: this dataset labels only the next token. A label at every position comes with [Your text](data/text).
- **An Embedding smaller than the vocabulary fails silently.** The Embedding takes an id modulo its size: with a size of 8, tokens 3 and 11 get the same vector. Nothing reports an error, but the network cannot tell them apart.
- **Try it does not work** for networks that read token ids: there is no picture or row of numbers to show them. Inside the model offers only the Weights tab ([Inside the model](result/inside)).
- **The online version without a server** does not show the rows; training happens in [Google Colab](train/colab) ([The online version](start/static-site)).

## How it works

Say the Input has shape `[L]` and the network has K outputs. For each of the N rows the server:

1. Picks a pattern length p, a random whole number from 2 to min(4, L − 1).
2. Picks 4 random tokens from 0 to K − 1; the pattern is the first p of them. A pattern may repeat a token.
3. Builds a sequence of L + 1 tokens: position i holds pattern token number i mod p.
4. The first L tokens are the row's input, the last one its label.

> x = (pattern[0 mod p], pattern[1 mod p], …, pattern[(L − 1) mod p]), y = pattern[L mod p]

The ids reach the network as numbers (the Embedding makes whole numbers of them). The network learns with cross-entropy loss: the right token should get the highest score. All the random numbers come from a generator seeded with the seed.

```python
import torch

g = torch.Generator().manual_seed(0)
L, K, N = 8, 10, 4
p = torch.randint(2, min(4, L - 1) + 1, (N,), generator=g)   # pattern length
pattern = torch.randint(0, K, (N, 4), generator=g)
seq = pattern.gather(1, torch.arange(L + 1)[None, :] % p[:, None])
x, y = seq[:, :L], seq[:, L]                                   # input and label
```

The rows are split into training, [validation](train/validation) and [test](train/final-test) by class, that is by the next token.

## Examples

### Simple example: an Embedding and one Linear {#example-simple}

A sequence of 8 tokens, a vocabulary of 10. The Embedding turns each id into a vector of 16 numbers. The connection flattens them into one vector of 8 · 16 = 128 numbers, and a [Linear](layer/Linear) gives 10 scores, one per token.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [8]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 10, "embedding_dim": 16}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "emb"], ["emb", "fc"], ["fc", "out"]],
  "train": {"dataset": "tokens", "epochs": 10, "samples": 2000},
  "expect": {"params": 1450, "out": [10], "shapes": {"emb": [8, 16]}}
}
```

That is 10 · 16 = 160 parameters in the Embedding and 128 · 10 + 10 = 1,290 in the Linear, 1,450 in all. Such a network sees every position at once and can learn rules like "whatever sits at position i comes next" for each pattern length.

### Advanced example: a small transformer {#example-advanced}

This is how real language models are built. A sequence of 32 tokens, a vocabulary of 64. [PositionEmbedding](layer/PositionEmbedding) adds each token's place in the row. An [AttentionBlock](layer/AttentionBlock) with the causal mask on lets every position look only backwards, to find where the current token appeared before. An [MLPBlock](layer/MLPBlock) works on what it found. The connection into the last Linear is set to ["sequence → vector"](edge/seq_pool) in "last" mode: the last position scores the next token.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [32]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 64, "embedding_dim": 64}},
    {"id": "pos", "type": "PositionEmbedding", "params": {}},
    {"id": "attn", "type": "AttentionBlock", "params": {"heads": 4, "causal": true}},
    {"id": "mlp", "type": "MLPBlock", "params": {"hidden": 128}},
    {"id": "norm", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "head", "type": "Linear", "params": {"out_features": 64}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "emb"], ["emb", "pos"], ["pos", "attn"], ["attn", "mlp"], ["mlp", "norm"], ["norm", "head"], ["head", "out"]],
  "edge_settings": [
    {"source": "norm", "target": "head", "transform": "seq_pool", "params": {"mode": "last"}}
  ],
  "train": {"dataset": "tokens", "epochs": 10, "lr": 0.003, "samples": 4000},
  "expect": {"params": 43904, "out": [64], "shapes": {"emb": [32, 64], "attn": [32, 64], "head": [64]}}
}
```

That is 43,904 parameters: 4,096 in the Embedding, 16,768 in the attention, 16,704 in the MLPBlock, and the rest in the positions, the normalization and the head. Set the connection to "mean" instead of "last" and the network averages every position, losing the one thing that matters: which token comes last.
