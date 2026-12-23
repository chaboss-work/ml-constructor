---
id: data/text
title: Your text
summary: Your own text for a language model: the network learns to continue it token by token (a character each, or words and pieces of words with BPE), then writes from your prompt.
group: data
order: 40
keywords: text, your text, ваш текст, language model, языковая модель, GPT, tokenizer, токенизатор, BPE, vocabulary, словарь, characters, generate, write
---

## What it is

Your text is a dataset made from any text you give it: a book, notes, letters, code. A language model trains on it, a network that guesses how a text goes on. Once trained, it writes new text starting from your prompt.

The network does not read letters but tokens. A token is a piece of text with a number. There are two ways to cut a text into tokens: one character each, or with BPE, where frequent words and pieces of words become tokens of their own.

Every row of the dataset is a window of L tokens in a row. At every position of the window the network learns to guess the next token, the way a GPT learns.

## Why you need it

- **To train a small GPT of your own.** Paste a text, train the library's "Your GPT" or your own network, and see what it writes.
- **To understand how language models work.** You see how a text becomes tokens, how many tokens the network tells apart, and how the window length and the vocabulary change the result.
- **To compare tokenizers.** A character model is simpler; BPE fits more text into a window.

When not to use it: to check quickly that a model on token ids learns at all, [Next token](data/tokens) is simpler. For tables, use [Your data](data/custom).

## How to use it

1. On the right, in the Training section, under Data, pick "Your text" in the Dataset field ([Dataset](train/dataset)).
2. Build a language model: an [Input](layer/Input#shape) of shape `[L]` → an [Embedding](layer/Embedding) → sequence layers → an [LM head](layer/LMHead) → an [Output](layer/Output#per_token) with "Every position" on. The library on the left has one ready: "Your GPT".
3. Press Data. The Training data window opens.
4. Paste the text into the box, open a file with "Open .txt, PDF or DOCX", or press "Use the example".
5. Choose how the text is cut into tokens (Tokens) and press "Apply & preview". Below the box you see how many characters and tokens the text has and how many tokens the network tells apart.
6. If a "Fit vocabulary (N)" button appears, press it: the network gets a token for every character or piece.
7. Press Train. When it is done, the Result section shows "Write with your model".

### Tokens (tokenizer) {#tokenizer}

How the text is cut into tokens. "characters" by default.

- **Characters.** Every character is one token: a letter, a space, a sign, a line break. The vocabulary is small, usually a few dozen tokens. A window of 64 tokens holds exactly 64 characters.
- **BPE: words and pieces.** The vocabulary is learned from your own text. Frequent words and pieces of words become tokens, so a window of the same length holds several times more text. The price is a bigger vocabulary, and more weights in the [Embedding](layer/Embedding#num_embeddings) and the [LM head](layer/LMHead#vocab).

Tip: start with characters. Move to BPE when the window is too short for the model: it writes plausible words but loses the thread of a sentence.

Switching the tokenizer clears the last training result and redraws the preview.

### Vocabulary (bpe_vocab) {#bpe_vocab}

How many tokens the BPE learns from the text. The field shows only with BPE. 512 by default. The list offers 256, 512, 1,024, 2,048 and 4,096, plus the size a project file brings. Anything from 64 to 16,384 is allowed.

The BPE may learn fewer tokens than you ask for: it stops when no pair of neighbouring tokens occurs at least twice in the text any more. The line under the box says how many it really learned: "the BPE learned … tokens".

A bigger vocabulary means longer tokens and more text in a window, but each token occurs less often, so the model needs more text to learn them. The network tells apart as many tokens as it has outputs; the "Fit vocabulary" button sets that number for you.

### Fit vocabulary

The "Fit vocabulary (N)" button appears when the text has more tokens than the network tells apart. It sets N both as the Embedding's vocabulary size and as the LM head's vocabulary. N is the text's number of different characters, or with BPE the number of tokens learned. "the network scores V" shows the network's vocabulary: its LM head's, or its Embedding's when there is no LM head.

### The token preview

After "Apply & preview", the first 400 tokens of the text are shown below the counts, each in its own colour. That is the text as the network reads it. A line break shows as ↵.

## Limits

- **The input must be `[L]`.** Otherwise training stops and suggests taking a language model from the library.
- **The text must not be empty, and long enough.** It needs at least 8 · (L + 1) characters, and with BPE as many tokens too. For L = 64 that is 520. With less, the editor asks for more text, a shorter Input or, with BPE, reading by characters.
- **Up to 1,000,000 characters.** The box does not take a longer text. A PDF or DOCX gives its first 1,000,000 characters.
- **The network tells apart fewer characters than the text has.** Then the rarest characters read as one shared token, "�". Training still runs, and its warnings suggest "Fit vocabulary".
- **The BPE learns nothing** if the text has at least as many different characters as the Vocabulary: there is no room left for merges. If the network tells apart fewer tokens than the learned BPE has characters, it reads the text by characters.
- **Try it does not work:** a language model is tried with Write. Inside the model offers only the Weights tab.
- **The online version without a server** shows the character counts but not the tokens: the BPE and the token preview are worked out by the training in [Google Colab](train/colab). It reads no PDF or DOCX there, only a .txt or pasted text ([The online version](start/static-site)).

## How it works

**Character tokens.** The server counts how often every character occurs and sorts them from frequent to rare. If there are more different characters than the network's vocabulary, the rarest ones are replaced by one token, "�". A token's number is the character's place in that list.

**BPE tokens.** First the text is cut into pieces: a word with the space before it, a number, a run of signs, spaces. A piece longer than 64 characters is cut. Then the BPE repeats one rule: find the most frequent pair of neighbouring tokens inside a piece and make it a new token. Pairs never join across a word boundary. This goes on until the vocabulary reaches the Vocabulary size or no pair repeats; on a tie, the pair with the smaller numbers wins. The network takes the first K tokens of the learned vocabulary, K being its own vocabulary.

**Windows and labels.** The text becomes a long chain of numbers. The chain is split into blocks of about a twentieth of the text (no shorter than 2 · (L + 1) and no longer than 32 · (L + 1) tokens). Windows of L tokens are cut inside the blocks. A window's label is the same window moved one token ahead:

> x = tokens[i … i + L − 1], y = tokens[i + 1 … i + L]

A network with "Every position" on learns to guess the next token at all L positions at once. A network with a single output takes the last label only. If there are more windows than Samples ([Samples](train/samples)), a random share of them is taken, fixed by the seed.

**The split.** Training, [validation](train/validation) and [test](train/final-test) get whole blocks. Neighbouring windows are almost the same; if one went to training and its neighbour to validation, validation would be dishonest.

**Writing.** "Write with your model" sends the prompt and the settings to the server. The server cuts the prompt into tokens, gives the network the last L of them and takes the scores at the last position. A next token is picked from them, appended, and it all repeats.

- **Length:** how many tokens to write, 1 to 2,000, 200 by default.
- **Boldness** (temperature): 0, 0.5, 0.8 or 1.2, 0.8 by default. At 0 the most likely token is always taken. Otherwise a token is drawn at random, and the bolder it is, the more often unlikely tokens come up.
- **Top-k:** draw only among the k most likely tokens: all, 5, 10, 20, 40 or 100.
- **Top-p:** draw only among the most likely tokens that together make up a share p of the chances: all, 0.95, 0.9, 0.8 or 0.5.

```python
import torch

def pick(scores, temperature=0.8, top_k=0, top_p=1.0):
    if temperature <= 0:
        return int(scores.argmax())                 # the most likely
    s = scores / temperature
    if 0 < top_k < s.numel():
        s[s < torch.topk(s, top_k).values[-1]] = float("-inf")
    p = torch.softmax(s, dim=-1)
    if top_p < 1:
        order = torch.argsort(p, descending=True)
        before = torch.cumsum(p[order], 0) - p[order]
        p[order[before >= top_p]] = 0
        p = p / p.sum()
    return int(torch.multinomial(p, 1))
```

If the network is fixed to a length L and the prompt is shorter, it is padded with spaces on the left.

## Examples

### Simple example: a character GPT {#example-simple}

A window of 64 characters and a vocabulary of 96. [PositionEmbedding](layer/PositionEmbedding) tells the network where each character sits, an [AttentionBlock](layer/AttentionBlock) with the causal mask looks only backwards, and the [LM head](layer/LMHead) scores every character at every position.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [64]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 96, "embedding_dim": 64}},
    {"id": "pos", "type": "PositionEmbedding", "params": {}},
    {"id": "attn", "type": "AttentionBlock", "params": {"heads": 4, "causal": true}},
    {"id": "mlp", "type": "MLPBlock", "params": {"hidden": 256}},
    {"id": "norm", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 96}},
    {"id": "out", "type": "Output", "params": {"per_token": true}}
  ],
  "edges": [["in", "emb"], ["emb", "pos"], ["pos", "attn"], ["attn", "mlp"], ["mlp", "norm"], ["norm", "head"], ["head", "out"]],
  "train": {"dataset": "text", "epochs": 6, "lr": 0.003, "samples": 4000},
  "expect": {"params": 66496, "out": [64, 96], "shapes": {"emb": [64, 64], "head": [64, 96]}}
}
```

That is 66,496 parameters. The output has shape [64, 96]: 96 scores at each of 64 positions. Open the example, press Data → "Use the example" (or paste your own text) and, if it appears, "Fit vocabulary". Then Train and Write. Try boldness 0 first: the model repeats the text's most frequent phrases. At 0.8 the text gets livelier, with mistakes creeping in.

### Advanced example: BPE and two transformer layers {#example-advanced}

The same idea, but the tokens are words and pieces of words. A window of 64 BPE tokens holds several times more text than 64 characters. The vocabulary is 512, there are two transformer layers in a [Repeat](layer/Repeat) block, and the [LM head](layer/LMHead#tie_embedding) shares its weights with the Embedding, so a 512-token vocabulary does not double the weights.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [64]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 512, "embedding_dim": 128}},
    {"id": "pos", "type": "PositionEmbedding", "params": {}},
    {"id": "layers", "type": "Repeat", "params": {"repeat": 2, "layers": [
      {"type": "AttentionBlock", "params": {"heads": 4, "causal": true}},
      {"type": "MLPBlock", "params": {"hidden": 512}}
    ]}},
    {"id": "norm", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 512, "tie_embedding": true}},
    {"id": "out", "type": "Output", "params": {"per_token": true}}
  ],
  "edges": [["in", "emb"], ["emb", "pos"], ["pos", "layers"], ["layers", "norm"], ["norm", "head"], ["head", "out"]],
  "train": {"dataset": "text", "epochs": 8, "lr": 0.002, "samples": 8000},
  "expect": {"params": 470528, "out": [64, 512], "shapes": {"emb": [64, 128], "layers": [64, 128], "head": [64, 512]}}
}
```

That is 470,528 parameters. The Embedding holds 512 · 128 = 65,536 of them, and the LM head has no weights of its own: it uses the Embedding's matrix.

Steps:

1. Open the example and press Data. Paste a long text: the bigger the vocabulary, the more text it needs.
2. Under Tokens pick "BPE: words and pieces", under Vocabulary 512.
3. Press "Apply & preview". Below the box you see how many tokens the BPE learned and how many characters a token holds on average. The coloured preview shows which words became a single token.
4. If the BPE learned more tokens than the network tells apart, press "Fit vocabulary".
5. Train, then Write. Compare with the character model on the same text.
