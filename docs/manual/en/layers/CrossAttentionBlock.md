---
id: layer/CrossAttentionBlock
title: Cross-attention block (CrossAttentionBlock)
summary: A layer with two inputs: the tokens ask, another sequence, the context, answers; a norm in front and a residual, the tokens' (L, D) shape stays.
group: layer/attention
order: 60
keywords: cross-attention, context, tokens, two inputs, ports, decoder, Whisper, encoder-decoder, pre-norm, residual, перекрёстное внимание, контекст
---

## What it is

The cross-attention block is a layer with two inputs. The first input, "tokens", gets a sequence of tokens: L vectors of D numbers, shape (L, D). The second, "context", gets another sequence, the context: L' vectors of C numbers. The lengths and sizes may differ.

Every token of the first sequence asks a question, and the context answers: the token gathers information from the places of the context that fit its question. The result is added to the token itself. That is a residual connection: the block only learns a correction. Before the questions the tokens are normalized ([LayerNorm](layer/LayerNorm)); the context is not.

What comes out is a sequence of the same shape as what came into "tokens". That is how Whisper's decoder reads the sound and how "text → picture" models read the text.

## Why you need it

- **One sequence reads another.** Translation: every word of the translation looks at the words of the original phrase. Speech recognition: every text token looks at the frames of the sound.
- **Steering a network from outside.** That is how a network is steered by a text, a picture or a sound: they go into "context", and the network takes them into account at every step.
- **A context of any length.** The context length L' does not change the number of parameters: the same weights work with 10 positions and with 1,000.

When to take something else:

- One sequence plays both roles: that is self-attention, the [Attention block](layer/AttentionBlock).
- The context is a single vector, a class number for example. It can be fed in: "auto" makes a sequence of one position from a vector. But then there is nothing to choose from: the whole attention share goes to that position, and the block simply adds one and the same vector, made from the context, to every token.

## How to use it

1. Find the **Cross-attention block** in the palette, in the "Attention" family.
2. First draw the connection from the sequence that asks. The first connection goes into the "tokens" input.
3. Then draw the connection from the context. The second connection goes into the "context" input. The order of the inputs is the order the connections were drawn in. A connection shows the name of the input it goes into.
4. Set the number of heads. The token size D has to divide by it evenly.
5. Press **Build**. The node shows the shape (L, D) and the parameter count.

If the connections are swapped, delete the first one and draw it again: a new connection goes last.

**If only one connection is drawn.** The build stops with an error like "cross (CrossAttentionBlock) takes 2 inputs — “tokens”, “context” — but 1 is connected". In Problems the editor offers ways to feed the free "context" input. First it looks for data the network already has:

- **A loose Input.** An Input of yours that is not connected anywhere yet, if its shape fits.
- **The output of a layer nearby.** A layer close to the block that is not connected to it yet and does not come after it. Branches whose output leads nowhere yet come first. If needed, a transform is put on the connection: a sequence goes as it is, a vector as a sequence of one position, a picture row by row. There are at most two such options, from layers with different output shapes.
- **The same data again, through a new Linear.** What came into "tokens" is fed into "context" as well, through a transform on the connection and a new [Linear](layer/Linear#per_token) with "Every position". The new layer is needed because only one connection can go between two layers. The editor does not lead a picture through a Linear.

A new empty Input for "context" is offered only if none of that fits. The editor first tries every fix on a copy of the network and shows at most four, those that leave no problems first ([problems and fixes](check/diagnosis)).

### Heads (heads) {#heads}

How many attention heads work side by side. 8 by default, at least 1.

Each head gets its own slice of the numbers, D / heads, and looks for matches of its own in the context. D here is the size of the tokens from the "tokens" input. The context's size C does not have to divide by the heads: the block first turns the context into size D. If D does not divide by heads, the build stops, and you choose a head count yourself among the divisors of D.

### Bias on keys (k_bias) {#k_bias}

Whether the key projection has a shift. A switch in the "Advanced" group. On by default.

The shift does not change the result. It adds one and the same number to a token's whole row of scores, and softmax does not change from such an addition. It is switched off to match a model without such a shift exactly, Whisper for example. Switching it off removes D parameters.

### Norm epsilon (eps) {#eps}

A small number in the tokens' norm. 0.00001 by default, at least 0. A field in the "Advanced" group.

LayerNorm divides the token's numbers by the square root of their variance plus epsilon. Epsilon guards against dividing by zero when all the numbers of a token are equal. Change it only to match a ready model with another value.

## Limits

- **Exactly two inputs, in order.** The first connection is "tokens", the second "context". A third connection is an error, and the editor offers to remove it.
- **Both inputs are sequences with two axes.** "Auto" is worked out for every input separately. A vector (F) becomes a sequence of one position, (1, F); a picture (C, H, W) is read by rows, (H, C·W).
- **D divides by heads.** Otherwise the error is "Cross-attention block (…): token size 30 does not split into 4 heads". The editor does not pick head counts that work: in Problems the only possible fix is resetting the default settings, and only when it helps.
- **The context is not normalized.** If the context's numbers can be very large or of different scales, put a [LayerNorm](layer/LayerNorm) with "Each position" on its branch.
- **No mask.** Every token sees the whole context. That is fine: the context is known in advance.
- **No dropout.** If the network overfits, put a [Dropout](layer/Dropout) as a separate node.
- **A network with two Inputs trains here only as diffusion.** If the block's inputs come from two different Inputs, ordinary training does not take the network: it builds, runs once on random inputs ("Run once") and exports ([run once](train/run-once), [export](train/export)). A network with one Input, both inputs of the block taking their data from it, trains as usual (the simple example).
- **The work grows as L × L'.** For every head the block works out a table of scores "tokens × context positions".
- **Size.** 2D² + 2CD + 6D parameters. A network of more than 25 million parameters does not train on this server: you can only build it and look at it.

## How it works

Say a sequence x of shape (L, D) comes into "tokens", a sequence c of shape (L', C) into "context", there are h heads, and each head gets d = D / h numbers.

1. **The tokens' norm.** LayerNorm brings every token's numbers to a mean of 0 and a spread of 1, then multiplies by a learned γ and adds a learned β. The context is not normalized.
2. **Queries from the tokens.** A Linear of D → D makes queries q of shape (L, D) from the normalized tokens.
3. **Keys and values from the context.** Two Linears of C → D make keys k and values v of shape (L', D) from the context. Here the context is turned into the tokens' size. The keys have a shift only if "Bias on keys" is on.
4. **Heads.** q, k and v are cut into h slices of d numbers.
5. **Attention.** In every head the score of the pair "token t, context position s" is the dot product of query t and key s, divided by √d. Softmax turns a row of scores into shares adding up to 1. Token t's new slice is a mix of the context's values with those shares.
6. **Output.** The heads' slices are glued into a vector of D numbers, a last Linear of D → D mixes the heads, and the result is added to the original x.

> y = x + W_O · Concat(head_1, …, head_h) + b_O, where head_i = softmax(q_i · k_iᵀ / √d) · v_i, q comes from LayerNorm(x), and k and v from the context c.

**Shapes at every step.** tokens (L, D), context (L', C) → q (L, D), k and v (L', D) → h heads: q of (L, d), k and v of (L', d) → score tables h × (L, L') → mixes h × (L, d) → joined (L, D) → output Linear (L, D) → plus x (L, D). During training every shape gets a batch axis B in front.

**Parameters.**

- LayerNorm: 2D;
- the queries and the output projection: D² + D each;
- the keys: C · D + D (C · D without the bias);
- the values: C · D + D.

That is 2D² + 2CD + 6D in all. For D = 32 and C = 48: 2,048 + 3,072 + 192 = 5,312. The lengths L and L' do not change the parameter count.

**Starting values.** The weights and shifts of all the Linears are drawn at random, evenly, from ±1/√(number of inputs): ±1/√D for the queries and the output, ±1/√C for the keys and values, as in a plain PyTorch [Linear](layer/Linear). In the LayerNorm γ = 1 and β = 0.

**Training.** The gradient tells how the error changes if each weight moves a little. It flows both ways: through the queries and the residual to the layers before the "tokens" input, through the keys and values to the layers before the "context" input. So both branches of the network learn.

**What the editor does.**

- It gives the connections to the inputs in order: the first to "tokens", the second to "context". "Auto" works for every connection on its own ([how "auto" works](edge/auto)).
- It checks that both inputs have two axes and that D divides by the number of heads.
- When a connection is missing, it offers to feed the free input with data from the network (see "How to use it").
- It shows the shape (L, D) and the parameter count on the node.
- When exporting, it writes the line `CrossAttentionBlock(dim=32, context_dim=48, heads=4, k_bias=True, eps=1e-05)` and copies the block's code into the file as it is in the editor. The module is called with two arguments: the tokens and the context ([export](train/export)).

```python
import torch.nn as nn, torch.nn.functional as F

class CrossAttentionBlock(nn.Module):       # shortened
    def __init__(self, dim, context_dim, heads, k_bias=True, eps=1e-5):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(dim, eps=eps)
        self.q_proj, self.out_proj = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.k_proj = nn.Linear(context_dim, dim, bias=k_bias)
        self.v_proj = nn.Linear(context_dim, dim)

    def forward(self, x, context):          # x: (B, L, D), context: (B, L', C)
        split = lambda t: t.view(t.shape[0], t.shape[1], self.heads, -1).transpose(1, 2)
        q = split(self.q_proj(self.norm(x)))
        k, v = split(self.k_proj(context)), split(self.v_proj(context))
        out = F.scaled_dot_product_attention(q, k, v)
        return x + self.out_proj(out.transpose(1, 2).flatten(2))
```

## Examples

### Simple example: a picture's rows ask its columns {#example-simple}

The network has one Input, so it trains on [MNIST](data/mnist) as usual. The first connection from the Input goes into "tokens": "auto" reads the picture by rows, 28 tokens of 28 numbers. The second connection goes through a [Transpose](layer/Transpose): it gets the same rows (28, 28), swaps the axes, and the columns arrive at "context". Every row gathers information from the columns that fit it. A Linear gives 10 scores.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "cols", "type": "Transpose", "params": {}},
    {"id": "cross", "type": "CrossAttentionBlock", "params": {"heads": 4}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "cross"], ["in", "cols"], ["cols", "cross"], ["cross", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist"},
  "expect": {"params": 11154, "out": [10], "shapes": {"cols": [28, 28], "cross": [28, 28]}}
}
```

The order of the connections in the list matters: in → cross was drawn before cols → cross, so the rows are "tokens" and the columns "context". The parameters: the block 2 · 28² + 2 · 28 · 28 + 6 · 28 = 3,304, the Linear 784 · 10 + 10 = 7,850: 11,154 in all.

Delete the connection cols → cross and the build stops: the block lacks its "context" input. In Problems there will be options made of the network's data: connect the output of cols, which now leads nowhere, or feed the picture once more, by rows, through a new Linear.

### Advanced example: a Whisper-style decoder {#example-advanced}

A "sound → text" model in two parts.

1. **The sound encoder.** The audio input is 50 frames of 80 numbers (a mel spectrogram, for example). A [Linear](layer/Linear#per_token) with "Every position" turns each frame into 64 numbers, [PositionalEncoding](layer/PositionalEncoding) adds the places, then come an [Attention block](layer/AttentionBlock) and an [MLP block](layer/MLPBlock).
2. **The text decoder.** The text input is 16 token numbers. An [Embedding](layer/Embedding) and a [Position embedding](layer/PositionEmbedding) make tokens of 64 numbers from them. A [Repeat block](layer/Repeat) runs a trio twice: a causal attention block (the text reads itself left to right), a cross-attention block (the text reads the sound) and an MLP block.
3. **The head.** A [LayerNorm](layer/LayerNorm) and a Linear with "Every position" give 256 scores at every position, one per token of the vocabulary.

The Repeat block has two inputs: the cross-attention block inside needs a "context". The first connection into the Repeat comes from the decoder, the second from the encoder. The block takes the encoder's output once and hands it to every repeat.

```mlc-graph
{
  "nodes": [
    {"id": "audio", "type": "Input", "params": {"shape": [50, 80]}},
    {"id": "frames", "type": "Linear", "params": {"out_features": 64, "per_token": true}},
    {"id": "apos", "type": "PositionalEncoding", "params": {"max_len": 50}},
    {"id": "enc_attn", "type": "AttentionBlock", "params": {"heads": 4}},
    {"id": "enc_mlp", "type": "MLPBlock", "params": {"hidden": 256}},
    {"id": "text", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 256, "embedding_dim": 64}},
    {"id": "tpos", "type": "PositionEmbedding", "params": {"kind": "learned"}},
    {"id": "decoder", "type": "Repeat", "params": {"repeat": 2, "layers": [
      {"type": "AttentionBlock", "params": {"heads": 4, "causal": true}},
      {"type": "CrossAttentionBlock", "params": {"heads": 4}},
      {"type": "MLPBlock", "params": {"hidden": 256}}
    ]}},
    {"id": "norm", "type": "LayerNorm", "params": {"last_axis": true}},
    {"id": "head", "type": "Linear", "params": {"out_features": 256, "per_token": true}},
    {"id": "out", "type": "Output", "params": {"per_token": true}}
  ],
  "edges": [["audio", "frames"], ["frames", "apos"], ["apos", "enc_attn"], ["enc_attn", "enc_mlp"], ["text", "emb"], ["emb", "tpos"], ["tpos", "decoder"], ["enc_mlp", "decoder"], ["decoder", "norm"], ["norm", "head"], ["head", "out"]],
  "expect": {"params": 222848, "out": [16, 256], "shapes": {"enc_mlp": [50, 64], "tpos": [16, 64], "decoder": [16, 64], "head": [16, 256]}}
}
```

The parameters: the encoder 5,184 + 16,768 + 33,216 = 55,168, the Embedding 256 · 64 = 16,384, the position table 16 · 64 = 1,024. In every repeat of the decoder the attention block has 16,768, the cross-attention block 2 · 64² + 2 · 64 · 64 + 6 · 64 = 16,768 and the MLP block 33,216, and two repeats make 133,504. The LayerNorm 128, the head 64 · 256 + 256 = 16,640. That is 222,848 in all.

The network has two Inputs, so it does not train here: you can build it, run it once on random inputs and export it to PyTorch. Swap the connections into the Repeat, and the sound goes into "tokens" and the text into "context". The network still builds, but the output becomes (50, 64) instead of (16, 64), and the head scores the frames of the sound instead of the text tokens.
