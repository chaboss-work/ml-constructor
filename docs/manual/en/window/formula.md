---
id: window/formula
title: A layer of your own — the formula editor
summary: The window where a layer is written as a formula of x, with coefficients, weights and a slope of its own for training. The plot and the checks update with every keystroke.
group: window
order: 10
keywords: layer of your own, formula editor, formula, activation, coefficient, weights, slope of its own, surrogate gradient, Formula, custom layer, свой слой, редактор формул
---

## What it is

"A layer of your own" is a window where you write what a layer does in ordinary math notation. You can take a well-known activation such as ReLU or GELU and change it, or write a small layer with weights of its own that the network learns.

The window reads the formula as you type: it plots the function and its slope, shows a mistake at once and warns about dangerous spots. A finished layer goes into the graph as a [Formula](layer/Formula) node, or into [My layers](window/my-layers), so you can pick it from the palette later like a built-in one.

## Why you need it

- **To try an activation of your own** — say, Swish with a parameter the network tunes by itself, or a ReLU with another slope left of zero.
- **To train a layer whose slope is zero almost everywhere** — a step, a threshold, a spike. Training moves the weights along the gradient, a hint of which way to change each number so the error shrinks, and that gradient passes back through the layers multiplied by their slopes. Where a slope is zero the hint is cut off, and the layers before stop learning. A slope of its own puts a convenient function in place of that zero, for training only.
- **To write a layer with weights** — your own dense layer, a gate or a normalization — to see how it works inside, train it and get it in the PyTorch export.

When you don't need it: if a ready-made activation fits, take it — [ReLU](layer/ReLU), [GELU](layer/GELU), [SiLU](layer/SiLU), [Tanh](layer/Tanh). A plain dense layer is [Linear](layer/Linear). And a chain of ready-made layers is kept not here but as [a block of your own](canvas/block).

## How to use it

The window opens four ways:

1. In the palette on the left, in the "My layers" group: **"A layer of your own…"**. It opens with an example, `x * sigmoid(b * x)` with the coefficient `b`.
2. In the right panel of a built-in activation — ReLU, LeakyReLU, GELU, SiLU, Sigmoid or Tanh: **"Create a layer from …"**. It opens with that activation's formula; a LeakyReLU's slope goes into the coefficient `a`.
3. In the right panel of a Formula node: **"Open the formula editor"**. The window is called "The formula of this layer" and edits that very node. The [Problems panel](check/diagnosis) offers the same button next to a warning about a formula.
4. In My layers: the pencil **"Change"** on a layer's row.

Then give the layer a name, write the formula, set the coefficients and look at the plot. Three buttons sit at the bottom:

- **"Save to My layers"** puts the layer in the palette, in the project and in this browser. It needs a name and a formula that reads and has an x in it. For a layer opened from My layers the button says "Save the changes".
- **"Put into the graph"** adds a new Formula node to the visible part of the canvas, already selected; draw its connections yourself. No name is needed here. When the window was opened from a node, the button says "Apply to this layer": the node's formula is replaced in one step, which Ctrl+Z undoes.
- **"Cancel"** closes the window and changes nothing.

### Name {#name}

The layer's name. My layers list it by this name, the graph shows it on the node, and the PyTorch export makes the class name from it. The field suggests "e.g. Swish-β". Without a name the layer cannot go into My layers, and the window says so: "Give it a name to keep it among My layers."

### Family {#family}

The palette group you file the layer under: Activation, Normalization, Dense and so on; Activation by default. The family is kept with the layer and sets the colour of its row in My layers. It does not change what the layer computes.

### Start from {#from}

Begin with a ready-made activation, written the way math writes it, and change it. "scratch" is the default: you write the formula yourself. The other choices:

| Activation | Formula |
|---|---|
| ReLU | `max(x, 0)` |
| LeakyReLU | `max(x, a * x)`, coefficient `a` = 0.01, fixed, from 0 to 1 |
| GELU | `0.5 * x * (1 + erf(x / sqrt(2)))` |
| SiLU | `x * sigmoid(x)` |
| Sigmoid | `1 / (1 + exp(-x))` |
| Tanh | `tanh(x)` |

A choice replaces the formula and the coefficients, removes the weights and resets the output size.

### A layer with weights {#layer_preset}

Begin with a layer that learns weights of its own. The list "choose…" has four starters:

| Starter | Formula | Weights | Output size |
|---|---|---|---|
| Your Linear | `relu(W @ x + b)` | `W` `[out, in]` random, `b` `[out]` zeros | 16 |
| A gate | `x * sigmoid(W @ x + b)` | `W` `[in, in]` random, `b` `[in]` zeros | 0 — as the input |
| Polynomial | `W1 @ x + W2 @ x^2 + b` | two matrices `[out, in]` and a bias `[out]` | 16 |
| Your normalization (as LayerNorm) | `(x - mean(x)) / sqrt(var(x) + 1e-5) * g + b` | `g` `[in]` ones, `b` `[in]` zeros | 0 — as the input |

A choice replaces the formula, the weights and the output size, clears the coefficients and the slope of its own, and resets "Start from".

### Description {#description}

A few words on what the layer does. It shows on the card that appears when you hover over the layer's row in My layers. It does not change any numbers.

### f(x) = — the formula itself {#formula}

What the layer does to each number x. Allowed:

- numbers (`2`, `0.5`, `.5`, `1e-5`), `x`, your coefficients and weights, the constants `pi` and `e`;
- the operations `+ - * / ^` (a power may also be written `**`) and the weight product `@`;
- the comparisons `< <= > >=`, which give 1 when true and 0 when false;
- functions of one argument: `exp`, `log`, `sqrt`, `abs`, `sin`, `cos`, `tan`, `tanh`, `sinh`, `cosh`, `atan`, `asinh`, `sigmoid`, `relu`, `softplus`, `erf`, `sign`, `step`;
- of two: `min`, `max`, `pow`; of three: `clamp(x, low, high)` and `where(condition, a, b)`;
- in a layer with weights also `mean`, `sum`, `var` and `norm`, over the features of a vector.

A new name in the formula becomes a coefficient by itself (see below). A mistake shows as a red box with the spot highlighted and what is wrong, e.g. "write 2 * x, not 2x" or "One comparison at a time". A formula without x is refused: it would give the same output whatever came in.

Yellow warnings appear under the field when there is something to warn about: the formula gives a value that is not a number or is infinite, its slope is zero nearly everywhere (a "dead" function), or its values grow explosively. When all is well the window says "Nothing to warn about between x = -10 and 10".

### Weights: Weight, Shape, Starts as {#weights}

The table of weights shows once the layer has any. A weight is a vector or a matrix of numbers the network learns along with everything else. **"+ A weight"** adds `W` (then `W2`, `W3`…) of shape `[out, in]`, random and learned; there can be up to six weights.

For each weight:

- **Weight** — the name you use for it in the formula;
- **Shape** — each size: "in (input)", as many as the input's features; "out (output)", as many as the output's; or "a number" of your own (1 to 4,096). The "matrix" box: a matrix has two sizes (rows × columns), a vector one;
- **Starts as** — what the weight starts training from: "random", "zeros" or "ones";
- **Learned** — whether training changes it. Off: it stays as it started;
- "Remove the weight" removes it.

A matrix meets a vector only through the product `@`: `W @ x`. A coefficient has the button "→ weight", which turns that single number into an `[out, in]` matrix the layer learns.

### Output size (out) {#out_size}

How many features a layer with weights gives — the value of the size `out` in the weights' shapes; 0 means as many as the input has. The hint: "in: the input's features; out: this many (0: as many as the input)." The field only shows for a layer with weights: a formula applied number by number always gives the input's shape back.

### Sizes checked on an input of {#check_in}

Before the layer stands in a graph, the window cannot know how many features will come in, so it checks the sizes on a trial input of 8 features by default. Change the number to see the weights for another input. When the window was opened from a node this field is gone: the input is the last axis of the previous node's shape.

Instead of a plot, a layer with weights gets its sizes: each weight's shape, "Output: N features (from M at the input)" and "K numbers in the weights".

### Coefficients: Coefficient, Value, Learned, From, To {#coefficients}

A coefficient is a named number in the formula, such as `b` in `x * sigmoid(b * x)`. When a new name appears in the formula, a row for it appears by itself: value 1, fixed, no bounds. Take the name out of the formula and the row goes, but the window remembers it — put the name back and its settings come back too. Coefficients listed but used neither in the formula nor in the slope of its own are named: "Not in the formula, so not used: …".

- **Value** — a field and a slider; the plot follows the slider as you drag it.
- **Learned** — on: training moves the coefficient along with the network's weights. Off: it stays as set.
- **From** and **To** — bounds; empty means "no bound". The value is held within them whenever the layer computes. For a learned `b` in Swish-β, from 0.1 to 5 keeps training from pushing it to zero.
- **→ weight** — turns the coefficient into an `[out, in]` weight matrix.

A coefficient's name is a letter, then letters, digits or `_`, up to 16 characters — not `x`, `pi`, `e`, a function's name or a reserved word. At most eight coefficients.

### Slope of its own (optional) {#grad}

A formula s(x) that training uses instead of the true slope f'(x). f(x) itself is unchanged: the network still gives its values. Empty means the true slope. The field exists only for a formula applied number by number (no weights, `@`, `mean`, `sum`, `var` or `norm`), and s(x) must be such a formula too.

Why: the slope of `step(x)` is zero everywhere except at 0, so the layers before it get no gradient and do not learn. Give it an s(x) — the fast sigmoid, say — and training gets a sensible slope while the network still outputs clean 0s and 1s. This is known as a surrogate gradient.

Under the field the window compares the two: "Between x = -10 and 10 the true slope is zero on A% of x, your own on B%."

### Ready-made slope {#grad_preset}

The "Ready-made" list puts one of four formulas into the slope field:

- "Fast sigmoid: 1 / (1 + |k·x|)²" — `1 / (1 + abs(k * x))^2`;
- "Sigmoid's slope: σ(kx)·(1 − σ(kx))·k" — `sigmoid(k * x) * (1 - sigmoid(k * x)) * k`;
- "A box: 1 near zero" — `(abs(x) < 0.5) * 1`;
- "Straight through: 1" — `1`: the gradient passes as if the layer were not there.

For the first two the window adds the coefficient `k` if there is none yet: 4, fixed, from 0.1 to 50. The larger k, the narrower the slope's peak around zero.

### The plot: x within {#plot}

The plot of a formula applied number by number: f(x), "slope f'(x)" and, when set, "s(x): its own slope". "x within" picks the span: ±2, ±5 (the default), ±10 or ±20. The line breaks where the formula gives no number. A layer with weights has no plot — such a formula works on all the features at once — and the window shows its sizes instead.

## Limits

- **The formula:** at most 400 characters and 40 levels of nesting; up to eight coefficients and six weights; each size of a weight from 1 to 4,096, and at most 1,000,000 numbers in all the weights of one layer.
- **One comparison at a time.** `0 < x < 1` does not read: write `(x > 0) * (x < 1)` or `where(x > 0, …, …)`.
- **Multiplication is written out:** `2 * x`, not `2x`.
- **A matrix only through `@`.** A matrix cannot be added to a vector or passed to a function, and the layer must not output a matrix: multiply it by a vector, `W @ x`.
- **A slope of its own needs a formula applied number by number.** A formula with weights mixes the numbers, so there is nothing to replace number by number.
- **The checks look only at x from −10 to 10.** What the formula does beyond is not checked.
- **The online version without a server** reads the formula, checks it and builds the layer by itself, in the browser, by the same rules. Training there runs only in Google Colab ([more](train/colab)).

## How it works

**Reading.** The formula's text is never run as code. A reader of its own turns it into a tree and lets through only what is allowed: numbers, x, your names, `pi`, `e`, the operations, the comparisons and the listed functions. Anything else is an error with its position. Powers group from the right: `2^3^2` is `2^9`, and `-x^2` is `-(x^2)`.

**The plot needs no server.** The editor computes f(x) and f'(x) itself, in the browser, at the plot's 241 points. For the checks it takes 2,001 points from −10 to 10:

- "not a number" — where f or its slope is not finite;
- "dead" — when |f'| < 0.000001 on at least 90% of the points;
- "explosive growth" — when |f| goes above 10,000.

Slopes follow PyTorch's rules: `relu` has slope 0 at zero, `abs` has the sign of x, `min` and `max` split the slope evenly at a tie, `sign` and `step` have none. So the plot matches what training will see.

**The layer in a network.** On the server a Formula node computes the same tree with torch operations:

- **A formula applied number by number** works on every number of the input, and the output has the input's shape.
- **A formula with weights** changes the last axis: in is the input's last axis, out is the "Output size" field (0: equal to in). A matrix `W` of n × m in `W @ x` multiplies a last axis of length m and gives n features. `mean`, `sum`, `var` (without the n − 1 correction) and `norm` run over the last axis and give one feature. Two vectors add and multiply number by number when their lengths agree or one of them is a single number.
- **Coefficients.** A learned one is a parameter of the network; a fixed one is kept in the model but not trained. The bounds From and To apply every time the layer computes: the value is held within them.
- **Weights.** "random" is a normal distribution divided by the square root of the weight's last size; "zeros" and "ones" are what they say. A weight that is not learned is kept but not trained.
- **The parameter count** of the layer is its learned coefficients, one number each, plus all the numbers of its learned weights. "Your Linear" on an input of 8, for one: `W` 16 × 8 and `b` 16 make 16 · 8 + 16 = 144 numbers.

**A slope of its own.** The layer computes f on a copy of x detached from the computation graph and adds `(x − x_copy) · s(x)` to the result. That term is zero, so the output is exactly f(x); but on the backward pass it sends the slope s(x) back to x. Where s is not a number, the slope counts as zero. The coefficients inside f still learn by its true slope.

```python
import torch

x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], requires_grad=True)
xd = x.detach()
y = (xd > 0).to(x.dtype)                 # f(x) = step(x)
s = 1 / (1 + (4 * xd).abs()) ** 2        # s(x): the fast sigmoid, k = 4
out = y + (x - xd) * s.detach()          # the values come from f, the slope from s
out.sum().backward()
print(out.detach())   # 0, 0, 0, 1, 1
print(x.grad)         # 1/81, 1/25, 1, 1/25, 1/81
```

**Checking the network.** The [Problems panel](check/diagnosis) looks at every Formula node: not a number, a dead function and explosive growth show up there as warnings with the fix "Open the formula editor".

**The PyTorch export.** Each formula becomes a class of its own, an `nn.Module`. Its name is the Latin letters and digits of the layer's name run together, then `_` and six characters of a fingerprint of the formula: "Swish-β" becomes `Swish_…`, and a name without Latin letters gives `Formula_…`. Learned coefficients live in `self.coef`, weights in `self.w`; fixed coefficients and weights are written as buffers (`fixed_…`, `wfix_…`), bounds as `.clamp(…)`, and a slope of its own with the same trick as above. The code is written from the tree, never from your text.

## Examples

### Simple example: Swish-β with a learned β {#example-simple}

Swish is `x * sigmoid(x)`. Put a coefficient `b` inside and it can be learned: with a large `b` the function looks like ReLU, with a small one almost like a straight line. Open "A layer of your own…" — the window's example is this very formula. Name the layer "Swish-β", tick "Learned" for `b`, set its bounds from 0.1 to 5 and press "Put into the graph". In the graph below such a layer sits between two Linear layers.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [8]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 16}},
    {"id": "act", "type": "Formula", "params": {"name": "Swish-β", "formula": "x * sigmoid(b * x)", "coeffs": [{"name": "b", "value": 1, "trainable": true, "min": 0.1, "max": 5}]}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "blobs"},
  "expect": {"params": 213, "out": [4], "shapes": {"act": [16]}}
}
```

213 parameters = 144 + 1 + 68: the first Linear has 8 · 16 + 16 = 144, the second 16 · 4 + 4 = 68, and the Swish-β layer adds a single number, `b` itself. Its output has the shape of its input, 16 features. After training, open the node in the editor and see where `b` went.

### Advanced example: a spike — a step that learns {#example-advanced}

The step `step(x)` gives 1 when x is above zero and 0 otherwise — the way a neuron fires in a spiking network. But its slope is zero almost everywhere, so the first Linear before it gets no gradient. Put it in without a slope of its own and the Problems panel warns of a dead function, while only the second Linear learns.

The cure is a slope of its own. Write `step(x)` and pick "Fast sigmoid" in the "Ready-made" list. The window adds a fixed coefficient `k` = 4 and draws a green s(x) beside the flat f'(x): "the true slope is zero on 100% of x, your own on 0%". The network gives clean 0s and 1s, yet trains as if the step were slightly smoothed.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [8]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 16}},
    {"id": "spike", "type": "Formula", "params": {"name": "Spike", "formula": "step(x)", "grad": "1 / (1 + abs(k * x))^2", "coeffs": [{"name": "k", "value": 4, "trainable": false, "min": 0.1, "max": 50}]}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "spike"], ["spike", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "blobs"},
  "expect": {"params": 212, "out": [4], "shapes": {"spike": [16]}}
}
```

212 parameters = 144 + 68: `k` is fixed, so it does not count. Train the network, then clear the slope of its own in the right panel and train again. Compare the validation accuracy: without the slope of its own the gradient never reaches the first Linear, and its weights stay random.
