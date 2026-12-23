---
id: train/weight-decay
title: Weight decay
summary: Weight decay shrinks all the network's weights a little at every step. They stay small, and the network overfits less. AdamW's default is 0.01; the other optimizers' is 0.
group: train
order: 70
keywords: weight decay, затухание весов, L2, regularization, AdamW, decoupled weight decay, overfitting
---

## What it is

**Weight decay** is a small pull of all the network's weights toward zero at every training step. The number in the field is the strength of that pull, written λ. 0 means the decay is off, 0.1 is strong.

The **Weight decay** field sits in the **Schedule** group of the **Training** section, right after the [Optimizer](train/optimizer) field. It shows only when the chosen optimizer takes weight decay. [Rprop](opt/rprop) and [L-BFGS](opt/lbfgs) have no such field.

## Why you need it

A network that trains long on few rows can fit its weights to every training row and overfit. Weight decay keeps the weights from growing without need: a weight stays large only if training keeps pulling it back.

The hint under the field puts it like this: "Every step the weights shrink a little: they stay small and the network simpler, so it overfits less. 0 = off."

## How to use it

- **Pick a value with one of the six buttons:** 0, 0.0001, 0.001, 0.01, 0.05 or 0.1.
- **The optimizer's default is marked by a tooltip.** Hovering over the button that matches the default shows, for example, "0.01 — this optimizer's own". [AdamW](opt/adamw)'s default is 0.01; for the other optimizers it is 0.
- **Changing the optimizer resets the decay** to the new optimizer's default. So pick the optimizer first and the decay after it.
- **A value outside the list** shows as a seventh, already selected button after the others. The [Hybrids](window/hybrids#weight_decay) window, for example, can set such a value when it searches for the decay.
- **The Defaults button** at the bottom of the Training section brings back Adam, and with it a decay of 0.

### How much to set {#choose}

- **0**: the decay is off. This is the default for every optimizer but AdamW.
- **0.0001–0.001**: light decay.
- **0.01**: AdamW's default. AdamW's description calls 0.01–0.1 the usual values.
- **0.05–0.1**: strong decay.

The same number means different things for different optimizers. For AdamW the pull per step is lr · λ: at a learning rate of 0.001 and a decay of 0.01, a weight shrinks by 0.001 % per step. For most other optimizers λ · w is added to the gradient, and then the stepping rule decides (more in How it works).

If the outcome says "Overfitting", weight decay is one more way to help besides those the verdict names: fewer epochs, a [Dropout](layer/Dropout) layer or more samples.

## Limits

- **From 0 to 1.** The server accepts no more than 1. The buttons offer six values from the list; others come from the Hybrids window or from the project.
- **Rprop and L-BFGS take no weight decay.** They have no field and train without decay.
- **The decay acts on all the network's parameters:** on the weights and biases of every layer, on normalization parameters and on embeddings. They all go to the optimizer as one group, so the decay cannot be switched off for only some layers.
- **The decay is not part of the loss.** The loss curve shows only the network's error on the batches, while the decay acts inside the optimizer's step.
- **For AdamW, 0 really is 0.** PyTorch's AdamW has a default of 0.01 of its own, so the server passes it 0 explicitly.

## How it works

There are two kinds of weight decay, and which one works depends on the optimizer.

**Decay inside the gradient** (also called L2): SGD, SGD + momentum, SGD + Nesterov, ASGD, Adam, Adam (AMSGrad), NAdam, RAdam, Adamax, RMSprop, Adagrad and Adadelta. Before the step, λ · w is added to every weight's gradient:

> g ← g + λ · w,

and then the optimizer takes its usual step with that g.

**Decoupled decay**: [AdamW](opt/adamw) and [Adafactor](opt/adafactor). The weight first shrinks by itself, apart from the gradient:

> w ← w · (1 − lr · λ),

and then the optimizer takes its usual step along the loss's gradient.

For plain SGD the two kinds are the same: w − lr · (g + λ · w) = w · (1 − lr · λ) − lr · g. For Adam the difference is large. In Adam, λ · w is divided by √ŝ together with the gradient, where ŝ is the average squared gradient of that weight. A weight with large gradients decays weakly, a weight with weak ones strongly. AdamW shrinks every weight by the same fraction lr · λ per step, which is why Adam's description recommends AdamW for weight decay.

An export puts the decay into the optimizer's settings:

```python
# AdamW with its default decay
OPTIMIZER = torch.optim.AdamW
OPTIMIZER_KW = {'weight_decay': 0.01}

# Adam with a decay of 0.001
OPTIMIZER = torch.optim.Adam
OPTIMIZER_KW = {'weight_decay': 0.001}
```

With a decay of 0, every optimizer but AdamW has no `weight_decay` key in its settings.

## Examples

### Simple example: AdamW's default decay {#example-simple}

A fully connected network for MNIST with the AdamW optimizer. The example sets no decay, so AdamW's default of 0.01 applies.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 64}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "flat"], ["flat", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "mnist", "epochs": 10, "lr": 0.001, "batch_size": 64, "samples": 1000, "optimizer": "adamw"},
  "expect": {"params": 50890, "out": [10], "shapes": {"flat": [784], "fc1": [64]}}
}
```

It has 50,890 parameters. With the usual shares of the check and the test, 700 of the 1,000 pictures go to training: 11 steps per epoch, 110 steps over 10 epochs.

1. Open the example. The Weight decay field has 0.01 selected, and hovering over that button shows the tooltip "0.01 — this optimizer's own". Train the network.
2. Pick 0.1 and train again. Compare the two loss curves and the two outcomes.
3. Pick Adam in the Optimizer field: the decay goes back to 0. Pick L-BFGS: the Weight decay field disappears.

Why the difference in step 2 may be barely visible. Over 110 steps, the decoupled decay by itself would multiply every weight by (1 − 0.001 · 0.01)¹¹⁰ ≈ 0.999 at 0.01, and by (1 − 0.001 · 0.1)¹¹⁰ ≈ 0.989 at 0.1. That is 0.1 % and 1.1 %. AdamW's pull is proportional to the learning rate, so on a short run with a small rate it is weak. AdamW's description warns about the same: on very short runs it barely differs from Adam.

### Advanced example: Adam and AdamW with the same decay {#example-advanced}

A wider network, only 500 pictures and 40 epochs: conditions in which the network may overfit. The example uses AdamW with a decay of 0.1.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 256}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "flat"], ["flat", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "mnist", "epochs": 40, "lr": 0.001, "batch_size": 64, "samples": 500, "optimizer": "adamw", "weight_decay": 0.1},
  "expect": {"params": 203530, "out": [10], "shapes": {"flat": [784], "fc1": [256]}}
}
```

It has (784 · 256 + 256) + (256 · 10 + 10) = 200,960 + 2,570 = 203,530 parameters. With the usual shares of the check and the test, of the 500 pictures 50 go to the test part, 100 to the check and 350 to training: 6 steps per epoch, 240 steps over 40 epochs.

Train the network three times:

1. **AdamW, 0.1**, as the example opens.
2. **AdamW, 0**: the same as Adam without decay.
3. **Adam, 0.1.** Pick Adam (the decay resets to 0), then press 0.1 again.

After each run, look at:

- **the verdict and the accuracy chart:** how far the dotted line (the training rows) is above the solid one (new data);
- **the weights of layer fc1:** unfold [Inside the model](result/inside#epoch) under the outcome and open the Weights tab. Under the weights histogram it says from which value to which the weights lie. The Epoch slider shows them before training and after the epochs.

How runs 1 and 3 differ. Both have λ = 0.1, but it works differently:

- For AdamW the pull per step is lr · λ = 0.0001 of the weight. By itself, over 240 steps it would shrink the weights by about 2.4 %: (1 − 0.0001)²⁴⁰ ≈ 0.976.
- For Adam, 0.1 · w is added to the gradient and divided by √ŝ. If a weight's own gradient is weak, nearly all of its gradient is that 0.1 · w. Adam's step hardly depends on the gradient's size, so such a weight moves toward zero in steps as big as those Adam teaches the other weights with.

The export shows the difference too: run 1 gives `torch.optim.AdamW` with `{'weight_decay': 0.1}`, run 3 gives `torch.optim.Adam` with the same settings. The number is the same, the meaning is not.
