---
id: layer/AttentionBlock
title: Attention block (AttentionBlock)
summary: Multi-head self-attention with a norm in front and a residual, x + attention(LayerNorm(x)), as in ViT, CLIP and Whisper; it has an "earlier tokens only" mode.
group: layer/attention
order: 40
keywords: attention block, self-attention, pre-norm, causal, mask, GPT, ViT, CLIP, Whisper, residual, блок внимания, каузальное
---

## What it is

The attention block is the first half of a transformer layer in one node. It works on a sequence: L vectors of D numbers, shape (L, D). Each vector is called a token.

Inside, the block first normalizes every token ([LayerNorm](layer/LayerNorm)), then lets every token gather information from all the others (multi-head self-attention), and adds the result to the original input. The last step is a residual connection: the block only learns a correction to its input. The norm comes before attention rather than after the sum, which is why this order is called pre-norm. That is how attention is built in ViT, CLIP and Whisper.

The block has a causal mode: every token sees only itself and the tokens to its left. Language models that guess the next token need it. The output has the same shape as the input.

## Why you need it

- **Encoders of pictures, text and sound.** The attention block with an [MLP block](layer/MLPBlock) after it makes a whole transformer layer. ViT, CLIP and Whisper are built that way.
- **Language models like GPT.** In causal mode the model learns to guess the next token at every position at once without peeking at the answer.
- **Deep stacks.** The sum x + correction is not normalized, so a straight path from the input to the output through all the blocks remains. That is why deep stacks of these blocks train steadily.

When to take something else:

- You want a whole layer with the norm after the sum, as in the first transformer: [TransformerEncoderLayer](layer/TransformerEncoderLayer).
- You want bare attention with no norm and no residual: [MultiheadAttention](layer/MultiheadAttention).
- One sequence has to read another: the [Cross-attention block](layer/CrossAttentionBlock).
- Modern large language models with RoPE and shared keys have [Attention (GQA + RoPE)](layer/GQAttention).

## How to use it

1. Find the **Attention block** in the palette, in the "Attention" family.
2. Connect it to the layer before. Tokens and positions usually come first: an [Embedding](layer/Embedding) and a [Position embedding](layer/PositionEmbedding) for text, or a [Patch embedding](layer/PatchEmbed) for a picture. The block itself does not see the tokens' order.
3. Set the number of heads. For a language model, switch on "Causal".
4. Put an [MLP block](layer/MLPBlock) next. To make the network deeper, wrap the pair in a [Repeat block](layer/Repeat).
5. Press **Build**. The node shows the shape (L, D) and the parameter count.

### Heads (heads) {#heads}

How many attention heads work side by side. 8 by default, at least 1.

Each head gets its own slice of every token, D / heads numbers, and looks for links of its own between the tokens. So D must divide by the number of heads with nothing left over. With D = 64 and 4 heads that is 16 numbers per head. The parameter count does not depend on the heads.

If D does not divide by heads, the build stops. The editor does not pick head counts that work: choose one yourself among the divisors of D. For D = 64, say, 1, 2, 4, 8, 16 and 32 fit.

### Causal (only earlier tokens) (causal) {#causal}

A switch in the "Options" group. Off by default.

- **Off.** Every token sees all the tokens of the sequence. That is how encoders work: ViT, Whisper's audio encoder.
- **On.** The token at position t sees only positions 0, 1, …, t: itself and those to its left. A mask hides the later tokens from it. That is how models that read text left to right work: GPT, CLIP's text encoder, Whisper's decoder.

Causal mode is a must when the network guesses the next token at every position, as with the ["Your text"](data/text) dataset and an output with "Every position". There the answer for position t is token t + 1, and it is right there in the input. Without the mask the network can simply copy it from the neighbouring position. The training error will look small, but at those positions the network does not learn to guess the next token.

### Bias on keys (k_bias) {#k_bias}

Whether the key projection has a shift. A switch in the "Advanced" group. On by default.

The shift does not change the result. It adds one and the same number to a token's whole row of scores, and softmax does not change from such an addition (see "How it works"). Switch it off to match a model that has no such shift exactly: Whisper has none. Switching it off removes D parameters.

### Norm epsilon (eps) {#eps}

A small number in the norm in front. 0.00001 by default, at least 0. A field in the "Advanced" group.

LayerNorm divides the token's numbers by the square root of their variance plus epsilon. Epsilon guards against dividing by zero when all the numbers of a token are equal. Change it only to match a ready model with another value. At 0 a token of equal numbers would divide by zero.

## Limits

- **The input is a sequence (L, D).** It needs two axes. An "auto" connection reads a picture (C, H, W) by rows: (H, C·W). If C·W does not divide by the number of heads, the build stops right away: "auto" does not work around a settings error and tries no other way of reading. To read by pixels or patches, pin that mode on the connection ([image as a sequence](edge/image_to_sequence)) or put a [Patch embedding](layer/PatchEmbed) in front. "Auto" turns a vector (F) into one position, (1, F).
- **D divides by heads.** Otherwise the error is "Attention block (…): token size 30 does not split into 4 heads". In Problems the only possible fix is "reset to the default settings", and only when it really helps ([problems and fixes](check/diagnosis)).
- **No dropout.** If the network overfits, put a [Dropout](layer/Dropout) as a separate node.
- **No order.** The block itself does not know where each token is: separate layers add the positions.
- **Only the causal mask.** There are no other masks, for example for skipping empty positions.
- **The work grows with the square of the length.** For every head the block works out an L × L table of scores. The parameters do not grow with L.
- **Size.** 4D² + 6D parameters. At D = 768, as in ViT-Base, that is 2,363,904 for one block. A network of more than 25 million parameters does not train on this server: you can only build it and look at it.

## How it works

Say a sequence x of shape (L, D) comes in, there are h heads, and each head gets d = D / h numbers.

1. **Normalization.** LayerNorm brings every token's numbers to a mean of 0 and a spread of 1, then multiplies by a learned γ and adds a learned β.
2. **Queries, keys, values.** Three Linear layers of D → D make queries q, keys k and values v from the normalized tokens. The keys have a shift only if "Bias on keys" is on.
3. **Heads.** q, k and v are cut into h slices of d numbers.
4. **Attention.** In every head the score of a pair of tokens t and s is the dot product of query t and key s, divided by √d. Softmax turns a row of scores into shares adding up to 1. Token t's new slice is a mix of the values with those shares.
5. **The mask.** In causal mode the scores for s > t are replaced by −∞ before softmax, and their shares become zero.
6. **Output.** The heads' slices are glued into a vector of D numbers, a last Linear of D → D mixes the heads, and the result is added to the original x.

> y = x + W_O · Concat(head_1, …, head_h) + b_O, where head_i = softmax(q_i · k_iᵀ / √d + M) · v_i, q, k, v come from LayerNorm(x), and M is the mask: 0 where looking is allowed and −∞ where it is not.

The causal mask for 4 tokens. A row is the one looking, a column the one looked at; "+" means "sees":

| | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| token 0 | + | | | |
| token 1 | + | + | | |
| token 2 | + | + | + | |
| token 3 | + | + | + | + |

Why the bias on keys changes nothing. A key with a shift is k_s + b. The score of the pair t, s is q_t · k_s / √d + q_t · b / √d. The second part depends on t only, is the same for every s and is added to the whole row. Softmax does not change when one number is added to the whole row.

**Shapes at every step.** (L, D) → LayerNorm (L, D) → q, k, v of (L, D) each → h heads of (L, d) → tables h × (L, L) → mixes h × (L, d) → joined (L, D) → output Linear (L, D) → plus x (L, D). During training every shape gets a batch axis B in front.

**Parameters.** LayerNorm 2D, four Linears of D² + D each. That is 4D² + 6D in all, 4D² + 5D without the bias on keys. For D = 64: 16,384 + 384 = 16,768.

**Starting values.** The weights and shifts of all the Linears are drawn at random, evenly, from ±1/√D, as in a plain PyTorch [Linear](layer/Linear). In the LayerNorm γ = 1 and β = 0.

**Training.** The gradient tells how the error changes if each weight moves a little. Through the sum with x it reaches the layers before directly. Attention is computed by PyTorch's `scaled_dot_product_attention` function.

**What the editor does.**

- When building, it checks that the input has two axes and takes D from the last one.
- It checks that D divides by the number of heads. That is a settings error: an "auto" connection stops on it.
- It shows the shape (L, D) and the parameter count on the node.
- When exporting, it writes the line `AttentionBlock(dim=64, heads=4, causal=False, k_bias=True, eps=1e-05)` and copies the block's code into the file as it is in the editor ([export](train/export)).

```python
import torch.nn as nn, torch.nn.functional as F

class AttentionBlock(nn.Module):           # shortened
    def __init__(self, dim, heads, causal=False, k_bias=True, eps=1e-5):
        super().__init__()
        self.heads, self.causal = heads, causal
        self.norm = nn.LayerNorm(dim, eps=eps)
        self.q_proj, self.v_proj, self.out_proj = (nn.Linear(dim, dim) for _ in range(3))
        self.k_proj = nn.Linear(dim, dim, bias=k_bias)

    def forward(self, x):                   # x: (B, L, D)
        h = self.norm(x)
        split = lambda t: t.view(t.shape[0], t.shape[1], self.heads, -1).transpose(1, 2)
        q, k, v = split(self.q_proj(h)), split(self.k_proj(h)), split(self.v_proj(h))
        out = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return x + self.out_proj(out.transpose(1, 2).flatten(2))
```

## Examples

### Simple example: a tiny ViT on MNIST {#example-simple}

A [Patch embedding](layer/PatchEmbed) cuts a 28×28 picture into 16 squares of 7×7 and turns each into a token of 32 numbers, and its position table marks where the square was. The attention block with 4 heads (8 numbers per head) lets every square look at the others. The connection into the Linear flattens the 16 × 32 numbers into a vector, and the Linear gives 10 scores.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "patch", "type": "PatchEmbed", "params": {"patch_size": 7, "dim": 32}},
    {"id": "attn", "type": "AttentionBlock", "params": {"heads": 4}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "patch"], ["patch", "attn"], ["attn", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 11530, "out": [10], "shapes": {"patch": [16, 32], "attn": [16, 32]}}
}
```

The parameters: the Patch embedding 1 · 7 · 7 · 32 + 32 = 1,600 plus a position table of 16 · 32 = 512, the attention block 4 · 32² + 6 · 32 = 4,288, the Linear 512 · 10 + 10 = 5,130. That is 11,530. Switch off "Bias on keys": there are 32 parameters fewer, and with the other weights the same the network's answers do not change.

### Advanced example: a tiny GPT on your own text {#example-advanced}

A language model learns to continue the text of the ["Your text"](data/text) dataset: before training, paste a text in the [Data](window/data) window or take the example. Every example is 32 tokens in a row (by default a token is one character), and at every position the network guesses the next one. The vocabulary is the text's characters, at most 96: that is how many scores the network gives. If there are more different characters, the rarest share one common token.

1. An [Embedding](layer/Embedding) turns the character numbers into vectors of 64, and a [Position embedding](layer/PositionEmbedding) adds learned place marks.
2. A [Repeat block](layer/Repeat) runs the pair "attention block + [MLP block](layer/MLPBlock)" twice, with weights of its own each time. The attention block has "Causal" on.
3. A [LayerNorm](layer/LayerNorm) with "Each position" normalizes every token, and a [Linear](layer/Linear#per_token) with "Every position" gives 96 scores at every position, one per character of the vocabulary.
4. An output with "Every position (a language model)" trains the network on all 32 positions at once.

```mlc-graph
{
  "nodes": [
    {"id": "tokens", "type": "Input", "params": {"shape": [32]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 96, "embedding_dim": 64}},
    {"id": "pos", "type": "PositionEmbedding", "params": {"kind": "learned"}},
    {"id": "layers", "type": "Repeat", "params": {"repeat": 2, "layers": [
      {"type": "AttentionBlock", "params": {"heads": 4, "causal": true}},
      {"type": "MLPBlock", "params": {"hidden": 256}}
    ]}},
    {"id": "norm", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "head", "type": "Linear", "params": {"out_features": 96, "per_token": true}},
    {"id": "out", "type": "Output", "params": {"per_token": true}}
  ],
  "edges": [["tokens", "emb"], ["emb", "pos"], ["pos", "layers"], ["layers", "norm"], ["norm", "head"], ["head", "out"]],
  "train": {"dataset": "text"},
  "expect": {"params": 114528, "out": [32, 96], "shapes": {"emb": [32, 64], "pos": [32, 64], "layers": [32, 64], "head": [32, 96]}}
}
```

The parameters: the Embedding 96 · 64 = 6,144, the position table 32 · 64 = 2,048. The attention block has 16,768, the MLP block 2 · 64 · 256 + 256 + 3 · 64 = 33,216, and the Repeat holds two repeats of the pair, 99,968. The LayerNorm 128, the last Linear 64 · 96 + 96 = 6,240. That is 114,528 in all. The pair of blocks has 49,984 — as many as a [TransformerEncoderLayer](layer/TransformerEncoderLayer) with D = 64 and an FFN of 256. The parts are the same; the place of the norm and the mask differ.

Do not switch "Causal" off. Without the mask, at every position but the last the answer sits in the input with the neighbour on the right, and the network can simply copy it. The training error will seem small, though only the last of the 32 positions gives an honest lesson in guessing.
