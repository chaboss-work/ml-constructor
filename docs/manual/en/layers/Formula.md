---
id: layer/Formula
title: Formula — a layer of your own, written as a formula
summary: A layer you write yourself: a formula f(x) of the input and your coefficients, optionally with weights of its own and a slope of its own for training.
group: layer/activation
order: 80
keywords: Formula, custom activation, custom layer, coefficients, weights, slope of its own, surrogate gradient, Swish-β, PReLU, My layers, формула, своя активация
---

## What it is

Formula is a layer whose function you write. The "f(x)" field holds a formula of x — the number at the input — and of your coefficients, such as `x * sigmoid(b * x)`. The editor applies it to every number of the input, like any [activation](layer/ReLU), and draws its plot right away in the [formula editor](window/formula).

Coefficients are fixed or learned: the network finds the learned ones itself, together with the other weights. You can add weights of your own to the formula — vectors and matrices the layer learns. Then it is no longer an activation but a fully connected layer of your own, such as `relu(W @ x + b)`. And for steps and thresholds, whose true slope is zero almost everywhere, you can give a "slope of its own": a formula that training uses in place of the derivative.

## Why you need it

- **Experiments with activations.** Swish-β with a learned steepness (the layer starts as that), LeakyReLU with a learned slope (PReLU), the soft ceiling `c * tanh(x / c)`, your own variants of GELU — an idea from a paper can be tried without a single line of code.
- **A learned shape.** A coefficient with "Learned" ticked is found by the network itself, and you give it bounds.
- **Steps, thresholds, spikes.** The slope of `step(x)` is zero almost everywhere, and ordinary training cannot get through it. A slope of its own (a surrogate gradient) solves this — that is how binary and spiking networks are trained.
- **Layers of your own with weights.** Your own Linear, a gate, a polynomial layer, your own normalization — with exactly the formulas you need.
- **Reuse.** A finished layer is kept among [My layers](window/my-layers), in the palette and in other projects, and an export to PyTorch turns it into a separate, readable class.

When to take something else:

- **the activation you need is already in the palette** ([ReLU](layer/ReLU), [GELU](layer/GELU), [SiLU](layer/SiLU)…) — take it: it is simpler and exports as a single `nn.…` line;
- **you need an ordinary fully connected layer or a convolution** — [Linear](layer/Linear) or [Conv2d](layer/Conv2d): a Formula with weights works only along the last axis and cannot convolve;
- **you need a softmax** — the built-in [Softmax](layer/Softmax): it is protected from overflow.

## How to use it

1. Find **Formula** in the palette on the left, in the "Activation" family, or type its name into the search box. A click adds the layer with the formula `x * sigmoid(b * x)` and a learned coefficient b = 1 kept between 0.1 and 5.
2. Connect it like any activation: from the layer before it to the Formula, and from it onwards.
3. Change the formula right in the "f(x)" field of the right panel, or press **"Open the formula editor"**: it has the plots of f(x) and its slope, the tables of coefficients and weights, and ready-made variants.
4. Press **Build**. A mistake in the formula stops the build and shows where in the formula it is. Warnings — a dead function, explosive growth, not a number — show up in the [graph check](check/diagnosis) with an "Open the formula editor" button.

Formula has no "Defaults" button. An "auto" connection into it changes nothing: Formula takes data of any shape (["auto"](edge/auto)).

### Where else a Formula layer comes from {#sources}

- **"A layer of your own…"** in the palette opens the formula editor from scratch.
- **"My layers"** in the palette: a click puts a saved layer in as a Formula node with its settings.
- **"Create a layer from …"** in the right panel of ReLU, LeakyReLU, GELU, SiLU, Sigmoid and Tanh opens the editor with that activation's formula.

From the editor a finished layer is either saved with "Save to My layers" (this needs a "Name") or put straight into the graph with "Put into the graph". When the editor was opened from a Formula node, that button is called "Apply to this layer".

### Name (name) {#name}

What you call this layer. Empty by default. The name is shown in the node's title on the canvas instead of "Formula" and names the class in an export: the Latin letters and digits of the name make the class name, so "Swish-β" gives `Swish_…`. Without Latin letters the class is called `Formula_…`. The name does not affect the computation.

### f(x) (formula) {#formula}

The formula itself. `x * sigmoid(b * x)` by default. It is written in ASCII characters only, at most 400 characters long and at most 40 levels deep. The formula must use x, otherwise the build stops: "the formula does not use x, so every number comes out the same".

What you can write:

- `x` — the number at the input (in a layer with weights, the whole vector of features);
- numbers: `2`, `0.5`, `1e-5` — with a decimal point, not a comma;
- the constants `pi` and `e`, and the names of your coefficients and weights;
- the operations `+ - * /` and the power `^` (or `**`); powers are taken from right to left: `2^3^2` is `2^9`, and `-x^2` is `-(x^2)`;
- the comparisons `< <= > >=`: 1 where true and 0 where not. One comparison per expression: instead of `a < x < b` write `(x > a) * (x < b)`. There is no `==`, and no `and` or `or`;
- `@` — a weight matrix times a vector (see Weights);
- functions:

| Function | What it gives |
|---|---|
| `exp`, `log`, `sqrt`, `abs` | the exponential, the natural logarithm, the square root, the absolute value |
| `sin`, `cos`, `tan`, `atan` | trigonometric functions |
| `tanh`, `sinh`, `cosh`, `asinh` | hyperbolic functions |
| `sigmoid`, `relu`, `softplus`, `erf` | σ(v), max(v, 0), ln(1 + eᵛ), the error function |
| `sign`, `step` | the sign: −1, 0 or 1; a step: 1 for v > 0, else 0 |
| `min(a, b)`, `max(a, b)`, `pow(a, b)` | the smaller, the larger, a to the power b |
| `clamp(v, lo, hi)` | v held between lo and hi |
| `where(c, a, b)` | a where c > 0, else b |
| `mean`, `sum`, `var`, `norm` | the mean, the sum, the variance and the length of a vector along the last axis — one number instead of the whole vector |

Multiplication is written out: `2 * x`, not `2x` — the editor says so. The formula is never run as code: the editor reads it with a parser of its own, and anything outside these rules is an error with its position. Under the field in the right panel you see at once what is wrong.

### Coefficients (coeffs) {#coeffs}

Numbers with names, such as `b` in the default formula. Each coefficient has a value, a "Learned" tick and bounds "From" and "To" — "no bound" is allowed too. By default there is one coefficient: b = 1, learned, from 0.1 to 5.

- A **fixed** coefficient stays as set.
- A **learned** one is a parameter of the network: training moves it together with the weights, starting from the value set. Every learned coefficient is 1 parameter.
- **Bounds.** On every pass the formula gets the value held within the bounds. If training takes a coefficient past a bound, the formula gets the bound itself.
- **A name** is a letter, then letters, digits or `_`, at most 16 characters. Not allowed: `x`, `pi`, `e`, function names, Python's keywords and the names `self`, `torch`, `nn`, `math`, `F`.
- **How many**: at most 8.

In the right panel the coefficients are shown as a line, such as "b = 1 (learned)". They are changed in the formula editor. A new name written in the formula is added to the table by the editor itself: value 1, fixed, no bounds. Unneeded ones are listed: "Not in the formula, so not used: …". The "→ weight" button turns a coefficient into a weight — an out × in matrix.

### Slope of its own (grad) {#grad}

Empty by default — training then uses the true slope f′(x). If you write a formula s(x) here, training uses it in place of f′(x). The forward pass still gives f(x), and the backward pass multiplies the incoming gradient by s(x). This is a surrogate gradient — a technique for steps, thresholds, quantization and spikes: their true slope is zero almost everywhere, and without the substitute nothing can be learned through them.

- Only a formula that works "number by number" can have a slope of its own — no weights, `@`, `mean`, `sum`, `var` or `norm`. And s(x) is written the same way.
- s(x) does not have to use x: `1` is the "straight-through" slope, the gradient passes as it is.
- Where s(x) is not a number or is infinite, 0 is used instead.
- The coefficients inside f learn by the true slope of f, not by s(x).
- Ready-made variants in the formula editor: "Fast sigmoid: 1 / (1 + |k·x|)²", "Sigmoid's slope: σ(kx)·(1 − σ(kx))·k", "A box: 1 near zero" (`(abs(x) < 0.5) * 1`) and "Straight through: 1". The variants with k add a coefficient k = 4, fixed, from 0.1 to 50: the larger k, the narrower the region around zero where the gradient passes.

The editor draws s(x) next to f′(x) and says on what share of x from −10 to 10 the true slope is zero and on what share your own.

### Weights (weights) {#weights}

Tensors the layer learns itself: a vector [n] or a matrix [n, m]. Each size is a number from 1 to 4,096, `in` (the number of the input's features) or `out` (see Output size). Every weight has a "Starts as" — random, zeros or ones — and a "Learned" tick: a weight without it stays as it started. There are no weights by default.

- `@` multiplies a matrix by a vector of its width: `W @ x` — an n × m matrix times a vector of m features gives n features; `x @ W` — a vector of m times an m × n matrix gives n as well. A weight matrix must stand on one side of `@`.
- Element by element, numbers combine when their sizes are equal or one of them is a single number or a single feature (the result of `mean`, `sum`…). A matrix combines with the rest only through `@`, and the formula's answer is a vector of features, not a matrix.
- At most 6 weights and at most 1,000,000 numbers in all the weights of one layer.
- A layer with weights works along the **last axis** of the input, like a [Linear](layer/Linear#per_token) with "Each position" on: for a vector (F) over all the features, for a sequence (L, F) over the features of each position, for a picture (C, H, W) only along the width W. Flatten a picture into a vector with the [flatten](edge/flatten) transform on the connection: "auto" does not choose it, because Formula takes any shape.
- Every number of a learned weight is a parameter.

Ready-made layers with weights in the formula editor: "Your Linear: relu(W @ x + b)", "A gate: x · σ(W @ x + b)", "Polynomial: W1 @ x + W2 @ x² + b" and "Your normalization (as LayerNorm)". Choosing one replaces the formula, the weights and the output size, and clears the coefficients and the slope of its own. In the right panel the weights are shown as a line, such as "W: out × in · b: out". They are changed in the formula editor: the "+ A weight" button adds an out × in matrix. A formula with weights has no plot — the editor shows its sizes instead: how many features come out and how many numbers the weights hold. While the layer stands nowhere in the graph, the sizes are checked on an input of 8 features.

### Output size (out) {#out}

What `out` means in the weights' shapes. 0 by default — as many as the input's features. From 0 to 4,096. The setting only matters for weights that have `out` in their shape. The layer's output size itself follows from the formula: for `relu(W @ x + b)` with W [out, in] it is out, for `W @ x` with W [16, in] it is 16 whatever out is, and a "number by number" formula always gives the input's shape.

## Limits

- **Formula size:** at most 400 characters, 40 levels deep, 8 coefficients and 6 weights. A weight's sizes are from 1 to 4,096, and a layer's weights hold at most 1,000,000 numbers. The output size is from 0 to 4,096.
- **ASCII only, and one comparison per expression.** The formula takes no Cyrillic letters, no "×" and no commas in numbers.
- **The formula must use x.**
- **A slope of its own is only for a "number by number" formula.**
- **Weights work only along the last axis.** Formula does not do convolution or attention.
- **The checks are hints, not bans.** They do not stop the build, and they look at the coefficients' starting values:
  - a "number by number" formula is checked on x from −10 to 10 at 2,001 points: "not a number" if f(x) or its slope is not a number or infinite somewhere; "a dead function" if the slope's size is below 0.000001 on at least 90% of the points; "explosive growth" if |f(x)| goes above 10,000;
  - a formula that mixes the features (weights, `@`, `mean`, `sum`, `var`, `norm`) is checked on 16 random inputs with the starting weights: values that are not numbers or are above 10,000.
- **Examples of the checks.** `step(x)` — the slope is zero on 100% of the range: a dead function. `max(x, 0)` — zero on half of it, which is fine. `exp(x)` gives about 22,026 at x = 10 — explosive growth. `x^4` gives exactly 10,000 at x = ±10 — no warning; it must be more. `log(x)` is not a number already at x = −10.
- **Training may take a coefficient where the checks did not look**, but not past its bounds. Give learned coefficients bounds.

## How it works

**Reading.** The editor reads the formula with a small parser of its own and makes a tree of it: numbers, x, names, operations, functions. Nothing is run as code — the parser simply cannot do that. The editor in the browser follows the same rules: it draws the plots and finds mistakes while you type.

**A "number by number" formula.** If the formula has no weights, `@`, `mean`, `sum`, `var` or `norm`, it is applied to every number of the input on its own, and the shape does not change: (F) → (F), (L, F) → (L, F), (C, H, W) → (C, H, W).

**A formula with weights.** It works on all the features at once, along the last axis. The output size follows from the formula: a vector of k features gives the shape (…, k), and `mean(x)` one feature.

**Coefficients in PyTorch.** Learned ones are kept as the parameters `coef`, fixed ones as unchanging buffers `fixed_<name>`. On every pass the value is held within the bounds: `b.clamp(0.1, 5.0)`. While a coefficient lies past a bound, the formula gets the bound, and no gradient reaches the coefficient.

**Weights in PyTorch.** Learned ones are kept as the parameters `w`, fixed ones as buffers `wfix_<name>`. A "random" start is the normal distribution divided by √ of the last size: for W [out, in] the starting numbers spread by 1 / √in. "Zeros" and "ones" are `torch.zeros` and `torch.ones`.

**A slope of its own.** The layer computes y = f(x̂) + (x − x̂) · s(x̂), where x̂ is the same x cut off from training. The value equals f(x), and the gradient to x is the incoming gradient times s(x). The coefficients inside f get their gradient through f in the usual way.

**The number of parameters.** The learned coefficients (1 each) plus all the numbers of the learned weights. The default formula has 1 parameter; `relu(W @ x + b)` with W [out, in] and b [out] has out · in + out, like a Linear.

**What the editor does.**

- When building, it reads the formula, the coefficients, the weights and the slope of its own, and on a mistake shows its place and the setting.
- It checks the formula on the range or on random inputs and puts the warnings into the graph check.
- In the formula editor it draws f(x), f′(x) and s(x); "x within" is ±2, ±5, ±10 or ±20, ±5 by default.
- When exporting to PyTorch, it writes a separate class for every formula. Its name is the layer's name in Latin letters, then `_` and six characters of the formula's fingerprint. The fingerprint is made from the formula, the coefficients' names, ticks and bounds, the slope of its own and the weights. The coefficients' starting values are passed in the call, such as `Swish_…(b=1.0)`.

This is the export of the default formula named "Swish-β", shortened (`…` stands for the six fingerprint characters):

```python
class Swish_…(nn.Module):
    """Your activation Swish-β: f(x) = x * sigmoid(b * x)"""

    def __init__(self, b):
        super().__init__()
        self.coef = nn.ParameterDict({"b": nn.Parameter(torch.tensor(b, dtype=torch.float32))})

    def forward(self, x):
        b = self.coef["b"].clamp(0.1, 5.0).to(x.dtype)
        _y = (x * torch.sigmoid((b * x)))
        return _y.expand_as(x)
```

A weight matrix becomes `torch.matmul(x, W.t())` in the code, and a slope of its own becomes lines with `x.detach()` following the formula above.

## Examples

### Simple example: Swish-β on the rings {#example-simple}

The "Concentric shells" dataset: points on a plane lie on three circles, and the class is the circle's number. Between two Linear layers stands a Formula with the default formula `x * sigmoid(b * x)`. At the start b = 1, which is exactly [SiLU](layer/SiLU). But b learns: the network decides itself whether to keep the function smooth (a small b) or make it almost a ReLU (a large b), within 0.1 to 5.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [2]}},
    {"id": "hidden", "type": "Linear", "params": {"out_features": 32}},
    {"id": "swish", "type": "Formula", "params": {"name": "Swish-β", "formula": "x * sigmoid(b * x)", "coeffs": [{"name": "b", "value": 1.0, "trainable": true, "min": 0.1, "max": 5.0}]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "hidden"], ["hidden", "swish"], ["swish", "fc"], ["fc", "out"]],
  "train": {"dataset": "shells"},
  "expect": {"params": 196, "out": [3], "shapes": {"hidden": [32], "swish": [32]}}
}
```

It has (2 · 32 + 32) + 1 + (32 · 3 + 3) = 96 + 1 + 99 = 196 parameters: one of them is the coefficient b. It is shared by all 32 units. If every unit needs a b of its own, make b a weight-vector [in] that starts as "ones" (the "→ weight" button in the formula editor). The layer then has 32 parameters instead of one, but a weight has no bounds the way a coefficient does.

### Advanced example: binary units with a slope of their own {#example-advanced}

A network for MNIST digits whose hidden units answer only 0 or 1 — as in spiking and binary networks. The connection from the picture makes a vector of 784 numbers out of it (the flatten transform is set explicitly). The first Formula is a Linear of your own: `W @ x + b` with a matrix W [out, in], a vector b [out] and an output size of 64. The second Formula is a step, `step(x)`: 1 if the input is above zero, else 0. Its slope of its own is the "fast sigmoid" `1 / (1 + abs(k * x))^2` with a fixed k = 4. At the end, a Linear with 10 outputs.

```mlc-graph
{
  "nodes": [
    {"id": "img", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "lin", "type": "Formula", "params": {"name": "MyLinear", "formula": "W @ x + b", "coeffs": [], "weights": [{"name": "W", "shape": ["out", "in"], "init": "normal", "trainable": true}, {"name": "b", "shape": ["out"], "init": "zeros", "trainable": true}], "out": 64}},
    {"id": "spike", "type": "Formula", "params": {"name": "Heaviside", "formula": "step(x)", "coeffs": [{"name": "k", "value": 4.0, "trainable": false, "min": 0.1, "max": 50.0}], "grad": "1 / (1 + abs(k * x))^2"}},
    {"id": "head", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["img", "lin"], ["lin", "spike"], ["spike", "head"], ["head", "out"]],
  "edge_settings": [{"source": "img", "target": "lin", "transform": "flatten", "params": {}}],
  "train": {"dataset": "mnist"},
  "expect": {"params": 50890, "out": [10], "shapes": {"lin": [64], "spike": [64], "head": [10]}}
}
```

`lin` has 784 · 64 + 64 = 50,240 parameters, `spike` none (k is fixed) and `head` 650 — 50,890 in all. Without a slope of its own, the step's slope is zero on 100% of the range, and not a drop of gradient would reach `lin`: only the head would learn, and the graph check would warn about a dead function. With the slope of its own the formula editor says: "the true slope is zero on 100% of x, your own on 0%". The closer the input is to zero, the more gradient passes through the step, and `lin` learns where to put the units' thresholds.

Try removing the "Slope of its own" and look at the warning, then choose "Straight through: 1" instead of the fast sigmoid in the formula editor and compare the loss curves. Without flatten on the `img → lin` connection, the layer would work only along the rows of the picture: W would be 64 × 28, and the output [1, 28, 64].
