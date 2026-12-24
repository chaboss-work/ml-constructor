---
id: layer/MoE
title: Mixture of experts (MoE) — many MLPs, a few per token
summary: A router picks a few experts out of many — small gated MLPs — for every token and adds up their answers with weights; shared experts see every token.
group: layer/llm
order: 50
keywords: MoE, mixture of experts, experts, router, top-k, shared expert, Mixtral, Qwen3-MoE, DeepSeek-V3, sparse model, смесь экспертов, маршрутизатор
---

## What it is

A mixture of experts is the second half of a language model's layer, like the [gated MLP](layer/GatedMLP), except that instead of one MLP there are many small ones. They are called experts. The router, a small layer, gives every expert a score for the token at hand. The token goes only through the few experts with the best scores, usually two. Their answers are added up with weights that also come from the router.

This way a model can have a great many parameters while only part of them works on each token. Mixtral, Qwen3-MoE and DeepSeek-V3 are built like this.

Like GatedMLP, the block normalizes its own input with an [RMSNorm](layer/RMSNorm) and adds its result to the input. You can also add shared experts: every token goes through them, with no choosing, as in DeepSeek-V3.

## Why you need it

- **More parameters for the same work per token.** The experts of one Mixtral 8x7B layer, as the library describes it, are 8 · 3 · 4,096 · 14,336 = 1,409,286,144 weights. Every token goes through 2 of the 8 experts, that is through a quarter of them.
- **The layers of today's sparse models.** The flagships Mixtral (8 experts, 2 per token), Qwen3-MoE (128 experts, 8 per token) and DeepSeek-V3 (256 experts, 8 per token and one shared) in the [library](canvas/palette) are built this way.
- **Experiments with routing.** Here you can compare a softmax router, as in Mixtral and Qwen3, with a sigmoid router, as in DeepSeek-V3, and see how the number of experts changes the model's size.

When to take something else:

- In a small network with little data a [GatedMLP](layer/GatedMLP) is simpler: there every weight learns from every token, while an expert learns only from the tokens sent to it.
- If you need a smaller model, MoE does not help: all the experts are kept in memory and count towards the parameters, even if a token goes through only two of them.

## How to use it

1. Find **Mixture of experts (MoE)** in the palette on the left, in the "Language model" family, or type "MoE" into the search box. A click puts the layer on the canvas.
2. Draw a connection to it from an attention layer: [GQAttention](layer/GQAttention) or [LatentAttention](layer/LatentAttention). A sequence (L, D) has to arrive.
3. Set the number of experts, the experts per token and the expert hidden size.
4. Press **Build**. The output stays (L, D), and the node shows the parameters of all the experts.
5. A full layer is the pair "attention + MoE". Several such pairs are easiest to build as a [Repeat](layer/Repeat) block.

In the right panel "Experts", "Experts per token", "Expert hidden size", "Shared experts" and "Activation" are under "Settings". "Router", "Balancing speed", "Renormalize the chosen weights", "Output scaling" and "Norm epsilon" are folded into "Advanced".

### Experts (experts) {#experts}

How many experts the block has. 8 by default, at least 1.

- Every expert is a gated MLP without biases, as inside a [GatedMLP](layer/GatedMLP): 3 · D · expert_hidden weights.
- The router adds D · experts weights: one column of scores per expert.
- All the experts are stored and counted in the parameters, so the block's size grows in proportion to the number of experts. The work per token does not: the experts per token set it.

In the library's flagships: 8 in Mixtral, 128 in Qwen3-30B-A3B, 256 in DeepSeek-V3. The mini versions use 8.

### Experts per token (top_k) {#top_k}

How many experts the router picks for every token. 2 by default, from 1 to the number of experts.

- It sets the work per token: that many experts process each token. It does not change the number of parameters.
- In the flagships: 2 in Mixtral, 8 in Qwen3-30B-A3B and DeepSeek-V3.
- **Careful with 1.** With one expert per token and renormalization on, the chosen expert's weight is always the same: 1 times the output scaling. Then the output does not depend on the router's scores, no gradient reaches the router, and it never learns to choose. If you want one expert, switch [renormalization](#norm_topk) off. The editor warns about it in the list of [problems](check/diagnosis) and offers the buttons "Turn renormalization off" and "Send each token to 2 experts". The warning covers an MoE inside a [Repeat](layer/Repeat) block too.

If the number is out of range, the build stops with the error "each token goes to 10 experts, but there are 8". The editor offers "Send each token to 8 experts" or "Use 10 experts".

### Expert hidden size (expert_hidden) {#expert_hidden}

The hidden size of every expert, like the [GatedMLP's hidden size](layer/GatedMLP#hidden). 64 by default, at least 1.

- One expert's weights: 3 · D · expert_hidden.
- In the flagships: 14,336 in Mixtral at D = 4,096, the same as Mistral's dense MLP; 768 in Qwen3-30B-A3B at D = 2,048; 2,048 in DeepSeek-V3 at D = 7,168, while the same model's dense layers use 18,432.
- In the mini versions: 64 in Mixtral, 32 in Qwen3-MoE and DeepSeek-V3.

### Shared experts (shared_experts) {#shared_experts}

How many shared experts: every token goes through them, with no router. 0 by default, at least 0.

- In the code it is one MLP with a hidden size of expert_hidden · shared_experts. Mathematically that is the same as that many separate experts added together.
- The shared experts' output is added as it is: with no router weight and no output scaling.
- It adds 3 · D · expert_hidden · shared_experts weights.

DeepSeek-V3 has one shared expert. Mixtral and Qwen3-MoE have none.

### Router (router) {#router}

How the router's scores become a choice of experts and their weights. Choices: `softmax` (the default) and `sigmoid`.

- **softmax** (Mixtral, Qwen3). The scores of all experts become probabilities through a softmax: they are non-negative and add up to 1. The top_k experts with the highest probability are chosen, and their probabilities become the weights.
- **sigmoid** (DeepSeek-V3). Every score goes through the sigmoid σ(z) = 1 / (1 + e^(−z)) on its own and becomes a number from 0 to 1. For the choice, a balancing bias is added to it, one number per expert. The weights are the sigmoids without the bias.

Only sigmoid has the bias, and it adds as many parameters as there are experts. It starts at zero. No gradient reaches it; after every training step the balancing rule moves it instead — see [balancing speed](#bias_speed). Any other value stops the build with the error "router must be 'softmax' or 'sigmoid'", and the editor offers both.

### Balancing speed (bias_speed) {#bias_speed}

Only for the sigmoid router: how far the balancing bias moves after every training step. 0.001 by default, as in DeepSeek-V3; at least 0.

- After a step the block counts how many tokens of the batch chose each expert. An expert that got fewer than the average has its bias raised by this much, and one that got more has it lowered. The router then picks an overloaded expert less often and an underloaded one more often.
- The bias takes part only in choosing the experts and is not part of their weights. So balancing adds nothing to the loss: there is no extra loss for an uneven split, as in DeepSeek-V3.
- The optimizer does not change the bias. L-BFGS measures the loss several times per step, but the bias moves once per step.
- The bias changes only on training steps. When the network just computes an answer, it stays as it is.
- At 0 there is no balancing: the bias stays at zero.
- With the softmax router this setting changes nothing.

It does not change the number of parameters.

### Renormalize the chosen weights (norm_topk) {#norm_topk}

Whether to divide the chosen experts' weights by their sum, so they add up to 1. On by default; all the library's flagships keep it on.

- **On:** every chosen expert's weight is divided by the sum of the chosen weights.
- **Off:** the weights stay as they are. With softmax they add up to less than 1, because the probabilities of the experts not chosen are dropped. With sigmoid each weight is between 0 and 1, and their sum can reach top_k.

With one expert per token, renormalization makes the weight constant — see [experts per token](#top_k).

### Output scaling (scaling) {#scaling}

A number the chosen experts' weights are multiplied by after renormalization. 1.0 by default, at least 0.

- DeepSeek-V3 uses 2.5: with renormalization the chosen experts' weights add up to 2.5.
- The shared experts are not scaled.
- At 0 the chosen experts add nothing, and only the shared experts' output remains.

It does not change the number of parameters.

### Activation (activation) {#activation}

The gate function in all experts, the shared ones included: `silu` (the default, SwiGLU) or `gelu` (GeGLU). See [GatedMLP](layer/GatedMLP#activation) for more. Any other value stops the build with the error "activation must be 'silu' or 'gelu'".

### Norm epsilon (eps) {#eps}

A small number for the block's input RMSNorm. 1e-6 by default, at least 0. See [RMSNorm](layer/RMSNorm#eps) for more.

## Limits

- **The input is a sequence (L, D).** An "auto" connection turns a vector into a sequence of one token and reads a picture (C, H, W) as a sequence of rows. If nothing fits, the build stops with the error "MoE “…” reads a sequence (L steps × D numbers each) …, but receives …".
- **The token size does not change:** the residual connection needs the same D at the output.
- **Load balancing only with sigmoid.** With the softmax router nothing in training makes it spread tokens evenly between experts: there is no extra loss for an uneven split. With sigmoid the balancing bias evens the load out — see [balancing speed](#bias_speed).
- **Simplifications against DeepSeek-V3.** DeepSeek-V3's group-limited routing, where experts are first picked by groups, is left out. There is no capacity limit either: an expert processes every token that chose it.
- **One expert per token with renormalization** does not train the router, and the editor warns about it (see [experts per token](#top_k)).
- **All the experts take memory,** and the server's training limit of 25 million parameters counts them all. The MoE block of one Mixtral 8x7B layer is more than 56 times that limit; such a network can be built and inspected, not trained.
- **Inspecting the real size.** When the model is built on the "meta" device (shapes only, no numbers), there is no routing: only the first expert is run to get the shape.
- **No Dropout inside.**
- **Inside a [Repeat](layer/Repeat)** an error points at the block and the layer's number in it, and the fixes change the setting of that inner layer.

## How it works

Notation: x is a token of D numbers, E the number of experts, k the experts per token, s the output scaling.

1. **Normalization:** h = RMSNorm(x).
2. **Scores:** z = h · W_r, one per expert; W_r is D × E, without bias.
3. **Choice and weights.**
   With softmax: p = softmax(z); the k experts with the highest p are chosen, with weights w_e = p_e.
   With sigmoid: σ_e = σ(z_e); the k experts with the highest σ_e + b_e are chosen, where b is the balancing bias; the weights are w_e = σ_e.
4. **Renormalization,** if on: w_e ← w_e / (the sum of the chosen w).
5. **Scaling:** w_e ← s · w_e.
6. **Mixing:** y = the sum over the chosen e of w_e · Expert_e(h), plus Shared(h) if there are shared experts.
7. **Residual connection:** output = x + y.

Every expert is the same gated MLP as in GatedMLP:

> Expert_e(h) = (act(h · G_e) ⊙ (h · U_e)) · W_e, where G_e and U_e are D × H, W_e is H × D, H = expert_hidden, and ⊙ is element-wise multiplication.

**Shapes.** (L, D) → h (L, D) → scores (L, E) → choice (L, k) → y (L, D).

**How it is computed.** The experts are visited one by one. For each expert, the tokens that chose it are gathered, the expert processes only them, and its result, times the weight, is added to those tokens' rows. Tokens that did not choose an expert are not processed by it.

**Parameters.**

> D (the input RMSNorm) + D · E (the router) + E (the bias, sigmoid only) + E · 3 · D · H (the experts) + 3 · D · H · S (the shared experts, S of them).

With the default settings at D = 64: 64 + 512 + 8 · 12,288 = 98,880. Every token is processed by 2 experts out of 8: 24,576 of the experts' 98,304 weights.

**Starting values.** The router and all the experts start like PyTorch's `nn.Linear`: at random, evenly from −1/√n to 1/√n, where n is the matrix's number of inputs. The balancing bias starts at zero. The RMSNorm weights start at 1.

**Training.** The gradient reaches the chosen experts through their output and the router through the weights w_e. The choice itself is not differentiable: the router learns only how to weigh the experts already chosen, and the choice changes when the scores change. An expert that no token in the batch chose gets no gradient at that step.

**Balancing (sigmoid only).** After every training step the bias moves: b_e ← b_e + u · sign(n̄ − n_e). Here u is the balancing speed, n_e is how many tokens of the batch chose expert e, and n̄ is the average of n_e over all the experts. No gradient is involved: it is a separate rule, as in DeepSeek-V3.

**What the editor does.**

- When building, it checks the input shape, the experts per token, the router and the activation.
- It shows the shape (L, D) and the number of parameters of all the experts.
- It shows errors in the list of [problems](check/diagnosis) with fixes.
- It warns when every token goes to one expert and that expert's weight is renormalized.
- When exporting to PyTorch, the `Expert` and `MixtureOfExperts` classes are copied into `model.py` unchanged, and the node becomes the line `MixtureOfExperts(dim=64, experts=8, top_k=2, expert_hidden=64, shared_experts=0, router='softmax', norm_topk=True, scaling=1.0, activation='silu', eps=1e-06, bias_speed=0.001)`. With the sigmoid router the script's training loop gets the line `balance_experts(model)` after every step, so the bias moves there too.

```python
import torch

E, k = 8, 2
logits = torch.randn(5, E)                              # router scores for 5 tokens
weights, chosen = logits.softmax(-1).topk(k, dim=-1)    # the 2 best experts per token
weights = weights / weights.sum(-1, keepdim=True)       # renormalization: the weights add up to 1
print(chosen.shape)                                     # torch.Size([5, 2])
```

## Examples

### Simple example: one Mixtral layer {#example-simple}

A Mixtral-style layer: [attention](layer/GQAttention) followed by a mixture of 8 experts, of which every token goes through 2. The dataset is ["Next token"](data/tokens): from 16 tokens, guess the 17th out of a vocabulary of 32. The connection `norm → head` is set to ["Sequence → one vector"](edge/seq_pool) in `last` mode: the [LM head](layer/LMHead) reads the last token.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 32, "embedding_dim": 64}},
    {"id": "attn", "type": "GQAttention", "params": {"heads": 4, "kv_heads": 2}},
    {"id": "moe", "type": "MoE", "params": {"experts": 8, "top_k": 2, "expert_hidden": 64}},
    {"id": "norm", "type": "RMSNorm", "params": {}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 32}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "emb"], ["emb", "attn"], ["attn", "moe"], ["moe", "norm"], ["norm", "head"], ["head", "out"]],
  "edge_settings": [{"source": "norm", "target": "head", "transform": "seq_pool", "params": {"mode": "last"}}],
  "train": {"dataset": "tokens"},
  "expect": {"params": 115392, "out": [32], "shapes": {"attn": [16, 64], "moe": [16, 64], "head": [32]}}
}
```

It has 115,392 parameters, 98,880 of them in `moe`. That is the mini Mixtral layer from the library. The shape before and after the block is the same, [16, 64]. Set "Experts per token" to 1 or 4: the parameter count does not change, only how many experts process each token. At 9 the build stops: there are only 8 experts.

### Advanced example: DeepSeek-V3 in miniature {#example-advanced}

DeepSeek-V3 starts with dense layers, and the layers after them use a mixture of experts. The real model has 3 dense layers out of 61; here it is 1 out of 2, as in the library's DeepSeek-V3 mini version. The attention is [latent attention](layer/LatentAttention). The MoE has a shared expert, a `sigmoid` router and an output scaling of 2.5, as in DeepSeek-V3.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [16]}},
    {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 32, "embedding_dim": 64}},
    {"id": "attn1", "type": "LatentAttention", "params": {}},
    {"id": "mlp1", "type": "GatedMLP", "params": {"hidden": 128}},
    {"id": "attn2", "type": "LatentAttention", "params": {}},
    {"id": "moe2", "type": "MoE", "params": {"experts": 8, "top_k": 2, "expert_hidden": 32, "shared_experts": 1, "router": "sigmoid", "norm_topk": true, "scaling": 2.5}},
    {"id": "norm", "type": "RMSNorm", "params": {}},
    {"id": "head", "type": "LMHead", "params": {"vocab": 32}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "emb"], ["emb", "attn1"], ["attn1", "mlp1"], ["mlp1", "attn2"], ["attn2", "moe2"], ["moe2", "norm"], ["norm", "head"], ["head", "out"]],
  "edge_settings": [{"source": "norm", "target": "head", "transform": "seq_pool", "params": {"mode": "last"}}],
  "train": {"dataset": "tokens"},
  "expect": {"params": 102312, "out": [32], "shapes": {"mlp1": [16, 64], "moe2": [16, 64], "head": [32]}}
}
```

It has 102,312 parameters, 55,880 of them in `moe2`: 8 experts of 3 · 64 · 32 = 6,144, the shared expert another 6,144, the router 512, the balancing bias 8 and the normalization 64. Every token goes through the shared expert and through 2 chosen ones. Their weights add up to 1 after renormalization and to 2.5 after scaling. Switch the router to `softmax`: the network has 8 parameters fewer, because only sigmoid has the bias.
