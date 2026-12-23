---
id: opt/nesterov
title: SGD + Nesterov
summary: SGD with momentum that looks ahead: the fresh gradient weighs more in the step, so a descent that has picked up speed brakes earlier when it turns. Momentum 0.9.
group: opt
order: 30
keywords: Nesterov, NAG, momentum, SGD, torch.optim.SGD, nesterov=True, optimizer, CNN, Нестеров, импульс, оптимизатор
---

## What it is

This is [SGD with momentum](opt/momentum), only a little smarter. Plain momentum builds up a "velocity", a sum of past gradients where older ones weigh less and less, and moves the weight along it. A gradient is a number that says which way the loss (the network's error) grows on the current batch, a small bunch of rows.

Nesterov momentum looks ahead. It does not ask "which way to roll from here" but "which way to roll from where the velocity is already carrying me". If the slope ahead goes up, that is, the weight has overshot the bottom of the pit, Nesterov notices it a step earlier and brakes harder. The app's momentum is 0.9.

## Why you need it

- **Wherever SGD with momentum fits.** Convolutional networks, long training on pictures. Nesterov corrects overshooting earlier, so it usually goes a little faster and steadier than plain momentum.
- **Less rocking after speeding up.** Plain momentum that has picked up speed overshoots the bottom of the pit and comes back, sometimes several times. In Nesterov's step the fresh gradient weighs almost twice as much, so the turn comes sooner.
- **The same costs.** Memory and tuning are as with plain momentum: one number per weight, a learning rate around 0.01.

When to take another one:

- You would rather not tune the learning rate: [Adam](opt/adam) or [AdamW](opt/adamw).
- Transformers and language models: [AdamW](opt/adamw).
- A really small model: plain [SGD](opt/sgd) is often enough.

## How to use it

1. Open the **Training** section in the right panel. The **Optimizer** field is in the "Schedule" group, under "Epochs".
2. Press the button with the current optimizer's name and choose **SGD + Nesterov** in the "SGD and momentum" family. Next to it is its usual learning rate, 0.01.
3. Rest the pointer on the row to read its card: what it does, its strengths, when to take it, what to watch out for.
4. Set the [learning rate](train/lr), the [weight decay](train/weight-decay) and the [epochs](train/epochs), and press **Train**.

The choice is kept in the project. The "?" button by the "Optimizer" label opens the section of the optimizer chosen.

### Optimizer (optimizer) {#optimizer}

Inside it is `torch.optim.SGD` with momentum 0.9 and the Nesterov flag. It is tuned like [SGD + momentum](opt/momentum): if you already found a rate for plain momentum, you can keep it. All the optimizers are compared in [Optimizer](train/optimizer). In the [Hybrids](window/hybrids#optimizer) window this optimizer is one of the eight the evolution tries by default.

### Learning rate (lr) {#lr}

The usual rate is 0.01, the same as a new project's. Values from 0.01 to 0.1 often work. The hint "It usually starts well at a learning rate of 0.01." with a "Set 0.01" button only appears when the rate set is more than ten times away. As with plain momentum, on a steady slope the step grows to almost ten times plain SGD's, so the rate is set lower than for SGD.

### Weight decay (weight_decay) {#weight_decay}

0 by default. Convolutional networks and long training usually get a small decay, such as 0.0001. It is added to the gradient, so it goes into the velocity too and speeds up with it.

## Limits

- **The settings are fixed.** Momentum 0.9, dampening 0. PyTorch requires exactly a non-zero momentum and a zero dampening for Nesterov, and that is what the app sets. Only the rate and the weight decay can be changed.
- **No rate schedule.** For a classifier and a regression the rate is the same in every epoch. To lower it towards the end, do it by hand with [checkpoints](train/checkpoints#resume), as in the advanced example of [SGD + momentum](opt/momentum). Only networks that rebuild or draw pictures get a cosine decrease to a tenth from the app.
- **The velocity is not saved.** A checkpoint holds only the weights. When training resumes, the momentum buffer starts from zero.
- **The difference from plain momentum is small.** It is the same idea with earlier braking. It is tuned the same way: a rate and a decay that suit [SGD + momentum](opt/momentum) suit it too.
- **The learning rate is above zero; the weight decay goes from 0 to 1.** If the loss turns infinite or "not a number" (NaN), training stops at that step and the weights stay the last working ones.
- **The online version without a server.** A network trains only in [Google Colab](train/colab), with the app's own code and the same `torch.optim.SGD` with `nesterov=True`.

## How it works

The step of SGD with Nesterov momentum, for every weight:

> g ← g + λ · w (only when the weight decay is not 0)

> b ← μ · b + g (on the very first step simply b = g)

> w ← w − η · (g + μ · b)

What is what:

- **w** is one trainable parameter: a weight or a shift.
- **g** is the gradient of the loss with respect to it on the current batch.
- **b** is the velocity (momentum buffer), one per parameter, kept between steps.
- **μ** (mu) is the momentum, 0.9 in the app.
- **η** (eta) is the learning rate, the "Learning rate" field. The usual one is 0.01.
- **λ** (lambda) is the weight decay, the "Weight decay" field. 0 by default.

The dampening is 0: the fresh gradient goes into the velocity in full.

**How it differs from plain momentum.** There the weight moves by η · b. Here it moves by η · (g + μ · b). Put b in, and you get (1 + μ) · g + μ² · b_old = 1.9 · g + 0.81 · b_old. Plain momentum would give g + 0.9 · b_old. The fresh gradient weighs 1.9 instead of 1, and the old velocity 0.81 instead of 0.9.

**Braking, in numbers.** Say a weight has been rolling one way for a long time, and its velocity has reached b = 10. Suddenly the gradient is −1: the weight has overshot the bottom of the pit. Plain momentum: b = 0.9 · 10 − 1 = 8, a step of 8 · η, and the weight flies on almost as hard. Nesterov: b is 8 as well, but the step is −1 + 0.9 · 8 = 6.2, that is 6.2 · η. The brake bites harder on the very first step after the overshoot. On a steady slope, where the gradient stays the same, there is no difference: both steps approach 10 · η · g.

**Where the "look ahead" is.** Nesterov's original method takes the gradient not at the current point but where the velocity is about to carry the weights. Working out the gradient twice per step is costly, so PyTorch uses a well-known rewriting of the method: the gradient is taken at the current point, and the look ahead hides in the extra μ · b term.

**Memory.** As with plain momentum: one copy of the weights for the buffer b, which appears on the first step.

**What goes to the server.** `"optimizer": "nesterov"`, `"lr"`, and `"weight_decay"` if the decay is not 0. The server makes `torch.optim.SGD(parameters, lr=…, momentum=0.9, nesterov=True)`.

**Export to PyTorch.** In the [.py file](train/export):

```python
OPTIMIZER = torch.optim.SGD
OPTIMIZER_KW = {'momentum': 0.9, 'nesterov': True}
opt = OPTIMIZER(model.parameters(), lr=LR, **OPTIMIZER_KW)
```

The same step by hand:

```python
# buf maps a parameter to its velocity; empty at first
with torch.no_grad():
    for w in model.parameters():
        g = w.grad
        b = g.clone() if w not in buf else 0.9 * buf[w] + g
        buf[w] = b
        w -= lr * (g + 0.9 * b)   # w ← w − η · (g + μ · b)
```

## Examples

### Simple example: a perceptron on MNIST, momentum against Nesterov {#example-simple}

A perceptron with a hidden layer: 784 pixels → 128 features → [ReLU](layer/ReLU) → 10 scores. A network like this learns fast, and momentum that has picked up speed easily overshoots the bottom. Nesterov brakes earlier, so here it fits as a calmer stand-in for plain momentum at the same rate of 0.01.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "hidden", "type": "Linear", "params": {"out_features": 128}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "hidden"], ["hidden", "act"], ["act", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "samples": 10000, "epochs": 5, "batch_size": 64, "lr": 0.01, "optimizer": "nesterov"},
  "expect": {"params": 101770, "out": [10], "shapes": {"hidden": [128]}}
}
```

It has 101,770 parameters, and the momentum buffer holds as many numbers. Train the network, then choose [SGD + momentum](opt/momentum), change nothing else, and train again. On the [curves](result/curves), compare how smoothly the loss falls in the first epochs.

### Advanced example: a residual network on CIFAR-10 {#example-advanced}

The start of a ResNet on 3×32×32 color pictures. A first convolution to 32 channels, then a residual block: two 3×3 convolutions with [BatchNorm2d](layer/BatchNorm2d), and [Add](layer/Add) adds their result to the block's input. A convolution with stride 2 shrinks the picture to 16×16 and doubles the channels to 64. The connection to the Linear is set to [global pooling](edge/global_pool). Networks in the ResNet style are trained for a long time with exactly this, SGD with momentum or Nesterov and a small weight decay, and that is what is done here.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "stem", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "stem_bn", "type": "BatchNorm2d", "params": {}},
    {"id": "stem_act", "type": "ReLU", "params": {}},
    {"id": "conv1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "bn1", "type": "BatchNorm2d", "params": {}},
    {"id": "act1", "type": "ReLU", "params": {}},
    {"id": "conv2", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "bn2", "type": "BatchNorm2d", "params": {}},
    {"id": "add", "type": "Add", "params": {}},
    {"id": "act2", "type": "ReLU", "params": {}},
    {"id": "down", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 2, "padding": 1}},
    {"id": "down_bn", "type": "BatchNorm2d", "params": {}},
    {"id": "down_act", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "stem"], ["stem", "stem_bn"], ["stem_bn", "stem_act"], ["stem_act", "conv1"], ["conv1", "bn1"], ["bn1", "act1"], ["act1", "conv2"], ["conv2", "bn2"], ["bn2", "add"], ["stem_act", "add"], ["add", "act2"], ["act2", "down"], ["down", "down_bn"], ["down_bn", "down_act"], ["down_act", "fc"], ["fc", "out"]],
  "edge_settings": [{"source": "down_act", "target": "fc", "transform": "global_pool", "params": {"mode": "avg"}}],
  "train": {"dataset": "cifar10", "samples": 20000, "epochs": 30, "batch_size": 128, "lr": 0.01, "optimizer": "nesterov", "weight_decay": 0.0001},
  "expect": {"params": 38858, "out": [10], "shapes": {"add": [32, 32, 32], "down": [64, 16, 16]}}
}
```

It has 38,858 parameters. The network trains on 14,000 of the 20,000 pictures: 110 steps an epoch, 3,300 in 30 epochs. A decay of 0.0001 pulls the weights a little towards zero at every step and goes through the momentum together with the gradient. When the validation curve stops rising, lower the rate to 0.001 and resume from the checkpoint, as in the advanced example of [SGD + momentum](opt/momentum). CIFAR-10 takes a long time on a CPU; if the server has a graphics card, choose it in the [Device](train/device) field.
