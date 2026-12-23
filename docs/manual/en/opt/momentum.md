---
id: opt/momentum
title: SGD + momentum
summary: SGD with a running velocity: each weight moves not by the fresh gradient alone but along the average direction of the recent ones. Momentum 0.9.
group: opt
order: 20
keywords: momentum, SGD, heavy ball, torch.optim.SGD, optimizer, CNN, convolutional network, импульс, оптимизатор
---

## What it is

This is [SGD](opt/sgd) that remembers where it was going. Plain SGD moves a weight by the fresh gradient alone: a number that says which way the loss (the network's error) grows on the current batch, a small bunch of rows. SGD with momentum builds up a "velocity": a sum of past gradients in which every old gradient loses a tenth of its weight at every step. The weight moves along that velocity.

Think of a heavy ball on a slope. If the slope keeps going one way, the ball speeds up. If there are bumps under it, it rolls over them instead of jerking at each one. The app's momentum is 0.9 and does not change.

## Why you need it

- **Convolutional networks trained for a long time.** Image networks in the style of ResNet are classically trained this way, often for many epochs and with the learning rate lowered towards the end.
- **Noisy gradients.** A small batch's gradient is inexact. The velocity averages the last few gradients, and part of the noise cancels out.
- **Ravines.** Where the loss changes steeply across and gently along, plain SGD bounces from wall to wall. With momentum the bounces across cancel each other, and the motion along builds up.
- **Little memory.** Momentum keeps one number for every weight; Adam keeps two.

When to take another one:

- You want a quick result without tuning the rate: [Adam](opt/adam) or [AdamW](opt/adamw) depend less on the learning rate.
- You want the descent to brake earlier when it turns: [SGD + Nesterov](opt/nesterov). It is tuned the same way.
- A small model on simple data: plain [SGD](opt/sgd) is often enough.

## How to use it

1. Open the **Training** section in the right panel. The **Optimizer** field is in the "Schedule" group, under "Epochs".
2. Press the button with the current optimizer's name and choose **SGD + momentum** in the "SGD and momentum" family. Next to the name is its usual learning rate, 0.01.
3. Rest the pointer on the row to see its card: what it does, its strengths, when to take it, what to watch out for.
4. Set the [learning rate](train/lr), the [weight decay](train/weight-decay) and the number of [epochs](train/epochs), then press **Train**.

The choice is kept in the project. The "?" button by the "Optimizer" label opens the section of the optimizer chosen.

### Optimizer (optimizer) {#optimizer}

Inside it is the same `torch.optim.SGD` as plain SGD, only with momentum 0.9. A momentum of your own cannot be set: the list offers no momentum ([SGD](opt/sgd)), momentum, and Nesterov momentum ([SGD + Nesterov](opt/nesterov)). All the optimizers are compared in [Optimizer](train/optimizer). In the [Hybrids](window/hybrids#optimizer) window SGD with momentum is one of the eight optimizers the evolution tries by default.

### Learning rate (lr) {#lr}

The usual rate for this optimizer is 0.01. That is also a new project's rate, so you can train right after choosing it. The hint "It usually starts well at a learning rate of 0.01." only appears when the rate set is more than ten times away. Values from 0.01 to 0.1 often work.

Keep in mind that momentum makes the step bigger by itself. While the gradient keeps pointing the same way, the step grows to almost ten times plain SGD's at the same rate (see How it works). That is why the rate here is usually lower than plain SGD's: 0.01 against 0.05. If the loss jumps about or grows, lower the rate two or three times.

### Weight decay (weight_decay) {#weight_decay}

0 by default. Convolutional networks trained for many epochs usually get a small decay, such as 0.0001: the weights stay small, and the network overfits less, that is, it is less likely to memorize the training pictures instead of general features. In SGD the decay is added to the gradient and goes into the velocity with it.

## Limits

- **The momentum is fixed.** 0.9, with dampening 0. Only the learning rate and the weight decay can be changed.
- **No rate schedule.** While a classifier or a regression trains, the rate is the same in every epoch. To lower it towards the end, do it by hand with [checkpoints](train/checkpoints#resume): train with "Save checkpoint" on, then lower the rate, switch "Resume from checkpoint" on and train some more. Only for networks that rebuild or draw pictures (an autoencoder, a VAE, diffusion) does the app lower the rate itself, along a cosine, to a tenth by the end.
- **The velocity is not saved.** A checkpoint holds only the weights. When training resumes, the velocity starts over from the first gradient.
- **Slower to shine than Adam.** It needs a tuned rate and more epochs.
- **The learning rate is above zero; the weight decay goes from 0 to 1.** If the loss turns infinite or "not a number" (NaN), the app stops training at that step and keeps the last weights that were still numbers.
- **The online version without a server.** You can choose the optimizer, but a network trains only in [Google Colab](train/colab). The same app code runs there, with the same `torch.optim.SGD` and momentum 0.9.

## How it works

After every batch PyTorch works out every weight's gradient, and the optimizer takes a step. For SGD with momentum the step is:

> g ← g + λ · w (only when the weight decay is not 0)

> b ← μ · b + g (on the very first step simply b = g)

> w ← w − η · b

What is what:

- **w** is one trainable parameter of the network: a weight or a shift. Every parameter has a velocity b of its own.
- **g** is the gradient of the loss with respect to that parameter on the current batch.
- **b** is the velocity, or momentum buffer: the gradients built up so far. It is kept between steps.
- **μ** (mu) is the momentum, 0.9 in the app.
- **η** (eta) is the learning rate, the "Learning rate" field. This optimizer's usual one is 0.01.
- **λ** (lambda) is the weight decay, the "Weight decay" field. 0 by default.

The dampening is 0 in the app, so the fresh gradient goes into the velocity in full.

**Speeding up.** Unrolled, the velocity is the sum of all past gradients, each one further back weighing 0.9 times less: b = g_t + 0.9 · g_(t−1) + 0.81 · g_(t−2) + … Say the gradient is always 1. Then b grows like this: 1, 1.9, 2.71, 3.44, … towards 1 / (1 − 0.9) = 10. The step becomes almost ten times plain SGD's at the same rate.

**Damping the bounces.** Say the gradient flips: +1, −1, +1, −1… That happens when a weight bounces between the walls of a ravine. Then b swings: 1, −0.1, 0.91, −0.18, 0.84, … and settles at about ±0.53. Across the ravine the step is almost half plain SGD's, and along a steady slope almost ten times bigger.

**How PyTorch counts momentum.** The learning rate multiplies b after the gradients are built up. Some textbooks write it differently: v ← μ · v − η · g, w ← w + v. With a constant rate the two are the same. They only differ when the rate changes during training.

**Decay inside the velocity.** The λ · w term joins the gradient before it is built up, so momentum speeds it up too.

**Memory.** The buffer b has the weight's shape and appears on the first step. The optimizer keeps one more copy of all the network's weights.

**What goes to the server.** `"optimizer": "momentum"`, `"lr"`, and `"weight_decay"` if you chose a decay other than 0. The server makes `torch.optim.SGD(parameters, lr=…, momentum=0.9)`.

**Export to PyTorch.** In the [.py file](train/export):

```python
OPTIMIZER = torch.optim.SGD
OPTIMIZER_KW = {'momentum': 0.9}   # with weight decay: {'momentum': 0.9, 'weight_decay': 0.0001}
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
        w -= lr * b               # w ← w − η · b
```

## Examples

### Simple example: a small convolutional network on MNIST {#example-simple}

A 28×28 digit goes through one [Conv2d](layer/Conv2d) with 8 filters of 3×3, then [ReLU](layer/ReLU) and [MaxPool2d](layer/MaxPool2d), which shrinks the maps to 14×14. A [Linear](layer/Linear) gives 10 scores. A batch of 64 pictures gives a noisy gradient; momentum averages the last gradients, so the steps go more smoothly. A rate of 0.01 is this optimizer's usual one.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "conv", "type": "Conv2d", "params": {"out_channels": 8, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "pool", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv"], ["conv", "act"], ["act", "pool"], ["pool", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "samples": 10000, "epochs": 5, "batch_size": 64, "lr": 0.01, "optimizer": "momentum"},
  "expect": {"params": 15770, "out": [10], "shapes": {"conv": [8, 28, 28], "pool": [8, 14, 14]}}
}
```

It has 15,770 parameters: 80 in the convolution and 15,690 in the Linear. The velocity is 15,770 more numbers, one per parameter. The network trains on 7,000 of the 10,000 pictures, 110 steps an epoch. To compare, switch the optimizer to plain [SGD](opt/sgd), change nothing else, and look at the [curves](result/curves).

### Advanced example: a convolutional network on CIFAR-10 with the rate lowered by hand {#example-advanced}

Color pictures of 3×32×32 in ten classes: planes, cars, birds and so on. Three convolutional blocks, each with [Conv2d](layer/Conv2d), [BatchNorm2d](layer/BatchNorm2d) and [ReLU](layer/ReLU). After the first two blocks a [MaxPool2d](layer/MaxPool2d) halves the picture. The connection from the last block to the Linear is set to [global pooling](edge/global_pool): each of the 128 channels is averaged into one number. This is the very case SGD with momentum was made for: a convolutional network, long training, a small weight decay.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "conv1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "bn1", "type": "BatchNorm2d", "params": {}},
    {"id": "act1", "type": "ReLU", "params": {}},
    {"id": "pool1", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "conv2", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "bn2", "type": "BatchNorm2d", "params": {}},
    {"id": "act2", "type": "ReLU", "params": {}},
    {"id": "pool2", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "conv3", "type": "Conv2d", "params": {"out_channels": 128, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "bn3", "type": "BatchNorm2d", "params": {}},
    {"id": "act3", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv1"], ["conv1", "bn1"], ["bn1", "act1"], ["act1", "pool1"], ["pool1", "conv2"], ["conv2", "bn2"], ["bn2", "act2"], ["act2", "pool2"], ["pool2", "conv3"], ["conv3", "bn3"], ["bn3", "act3"], ["act3", "fc"], ["fc", "out"]],
  "edge_settings": [{"source": "act3", "target": "fc", "transform": "global_pool", "params": {"mode": "avg"}}],
  "train": {"dataset": "cifar10", "samples": 20000, "epochs": 30, "batch_size": 128, "lr": 0.01, "optimizer": "momentum", "weight_decay": 0.0001},
  "expect": {"params": 94986, "out": [10], "shapes": {"pool1": [32, 16, 16], "pool2": [64, 8, 8], "act3": [128, 8, 8]}}
}
```

It has 94,986 parameters. The network trains on 14,000 of the 20,000 pictures: in batches of 128 that is 110 steps an epoch and 3,300 steps in 30 epochs. To train it in two stages, the way it is done with SGD:

1. Switch "Save checkpoint" on and press Train. The app saves the weights of the best epoch.
2. Lower the rate ten times, to 0.001, switch "Resume from checkpoint" on, set 10 epochs and train again. The big steps found a good region; the small ones refine the weights inside it. The velocity starts over when training resumes.

CIFAR-10 takes a long time on a CPU. If the server has a graphics card, choose it in the [Device](train/device) field. For a first try you can lower the number of epochs.
