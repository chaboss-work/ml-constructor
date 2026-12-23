---
id: train/lr
title: Learning rate
summary: The learning rate sets how far the weights move at each step. Too small a step learns slowly, too big a step jumps around. A new project has 0.01.
group: train
order: 80
keywords: learning rate, скорость обучения, lr, step size, divergence, exploding gradients, NaN, cosine schedule
---

## What it is

The **learning rate** (lr for short) is the multiplier of a training step. After every [batch](train/batch) the [optimizer](train/optimizer) decides which way to move the weights, and the learning rate sets how far. For plain SGD the step is:

> w ← w − lr · g,

where w is a weight and g its gradient.

The **Learning rate** field sits in the **Schedule** group of the **Training** section, after the Optimizer and Weight decay fields. A new project has 0.01 there.

## Why you need it

Whether the network learns at all depends on the learning rate more than on anything else. The hint under the field says: "How big each step of learning is: too small learns slowly, too big jumps around."

- **Too small a step.** The loss falls slowly, and the network may not finish learning within the epochs it has.
- **Too big a step.** The weights jump over good values, and the loss jumps around or grows. At worst the numbers become infinite and training breaks down.

Every optimizer has a rate it is comfortable with: 0.001 for Adam, 0.05 for SGD, 1 for Adadelta and L-BFGS. They are all in the table of the [Optimizer](train/optimizer) topic.

## How to use it

- **The slider** moves over 20 steps: 0.00001, 0.00002, 0.00005, 0.0001, 0.0002, 0.0003, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5 and 1.
- **The number box** next to the slider takes any positive number, such as 0.0007.
- **The tip under the Optimizer field.** If the rate is more than 10 times away from the chosen optimizer's usual one, the field shows, for example, "It usually starts well at a learning rate of 0.001." and a "Set 0.001" button.
- **The live check's warning.** With a rate above 0.1 (above 10 for Adadelta and L-BFGS) or below 0.00001, [Problems](check/diagnosis) shows "An unusual learning rate". Its fix "Set the learning rate to …" sets the chosen optimizer's usual rate.
- **Search.** The [Hybrids](window/hybrids#lr) window can look for the rate by itself, along with other settings.

### How to choose {#choose}

1. Start with the optimizer's usual rate. It stands next to its name in the list of optimizers.
2. Train the network and look at the loss curve.
3. If the loss goes down gently and is still falling at the end, raise the rate 2–3 times or add [epochs](train/epochs). The "Not learned yet" verdict also names a higher learning rate among the things that may help.
4. If the curve jumps up, the outcome mentions exploding gradients, or training broke down, lower the rate tenfold.

Neighbouring steps of the slider differ by 1.5–2.5 times, so moving along them works well both ways.

## Limits

- **The rate must be above 0.** The server has no upper limit. The slider goes up to 1, and larger values can be typed into the number box — from 0.000001 to 10. The box keeps the rate within these limits: when you leave it, it sets the nearest limit.
- **The warning does not block training.** "An unusual learning rate" is advice: training with such a rate still starts.
- **A breakdown stops training.** If the loss or a gradient stops being a finite number, training stops at that step and keeps the weights of the step before. The outcome then says: "Training broke down at step N: the numbers grew too large to count (the loss or a gradient became infinite), so it stopped there and kept the weights of the step before. Lower the learning rate — try a tenth of it."
- **One rate for the whole run.** A classifier trains at the same rate from the first step to the last. The exception is networks that reconstruct or draw pictures: their rate glides down to a tenth by the end of the run (see below).
- **Changing the optimizer does not change the rate.** Watch for the "Set …" tip under the Optimizer field.

## How it works

The learning rate is part of every optimizer's step, but its meaning differs a little:

- **SGD and its variants:** the step is proportional both to the rate and to the gradient.
- **Adam and its family:** the step w ← w − lr · m̂ / (√ŝ + 10⁻⁸) hardly depends on the gradient's size. So here lr sets roughly the very size of each weight's step.
- **Rprop:** lr is each weight's starting step. After that the steps grow and shrink by themselves.
- **L-BFGS:** lr is the starting step length, which the line search then refines.
- **Adadelta:** lr multiplies the step Adadelta works out by itself, so it is usually 1.

**The schedule of generative networks.** For autoencoders, VAEs and diffusion models, the rate at step t of T changes like this:

> lr_t = lr · (0.1 + 0.9 · ½ · (1 + cos(π · t / T))).

At the start it is the rate set, halfway through the run 0.55 of it, at the last step 0.1. Big steps first, careful ones at the end.

**What the loss curve shows.** Every point is the loss of one step. With more than 220 steps, neighbouring steps are averaged, and the chart keeps 220 points. Vertically the chart stretches from the smallest value to the largest. So one huge spike squeezes everything else into an almost flat line at the bottom. The accuracy chart always runs from 0 to 1.

**Exploding gradients.** The server watches the typical size of every layer's gradient (its root mean square, averaged over the steps). If it is above 10, the outcome shows "The gradients explode: the steps are too big." and a "See the layers" button. The details are on the Weights tab of [Inside the model](result/inside).

An export turns the rate into the constant `LR`:

```python
LR = 0.001
opt = OPTIMIZER(model.parameters(), lr=LR, **OPTIMIZER_KW)
```

## Examples

### Simple example: three rates for Adam on MNIST {#example-simple}

A fully connected network for digits with Adam at its usual rate of 0.001.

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
  "train": {"dataset": "mnist", "epochs": 3, "lr": 0.001, "batch_size": 64, "samples": 2000, "optimizer": "adam"},
  "expect": {"params": 50890, "out": [10], "shapes": {"flat": [784], "fc1": [64]}}
}
```

It has 50,890 parameters. With the usual shares of the check and the test, 1,400 of the 2,000 pictures go to training: 22 steps per epoch, 66 steps over 3 epochs.

1. Train the network at 0.001.
2. Set 0.0001 and train again.
3. Set 0.01 and train once more.

All three rates are within ten times Adam's usual one, so there is neither a tip nor a warning. Compare the three outcomes: "On new data" and "Loss · new / training".

How to read the curves. Slow learning looks like a gentle slope that is still going down at the end. Too big a step looks like trembling and jumps up. Do not compare the heights of different runs' curves: each has its own scale, from its smallest value to its largest. Compare the shapes of the curves and the numbers in the outcome.

### Advanced example: too high a rate {#example-advanced}

The same network, but at a rate of 0.5, 500 times Adam's usual one.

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
  "train": {"dataset": "mnist", "epochs": 3, "lr": 0.5, "batch_size": 64, "samples": 2000, "optimizer": "adam"},
  "expect": {"params": 50890, "out": [10], "shapes": {"flat": [784], "fc1": [64]}}
}
```

**Before training.** Open the example. Under the Optimizer field appear "It usually starts well at a learning rate of 0.001." and a "Set 0.001" button. Problems shows the warning "An unusual learning rate": 0.5 is above 0.1.

**Train as it is.** The warning does not block training. Look at the outcome: one of three things may happen.

- The loss curve jumps, and single peaks squeeze the rest of the curve to the bottom.
- The outcome says "The gradients explode: the steps are too big.". Press "See the layers" and find the layer with huge gradients.
- Training broke down. Then the outcome says "Training broke down at step N…", and the number in the Steps row is below 66.

**Fix it.** Press "Set 0.001" under the Optimizer field, or the fix in Problems, and train again. Compare the loss curve and the accuracy "On new data" with the first run.

Why such a step is dangerous. At its first step Adam moves every weight with a nonzero gradient by almost exactly lr, whatever the gradient's size. At a rate of 0.5 that is 500 times more than at Adam's usual 0.001.
