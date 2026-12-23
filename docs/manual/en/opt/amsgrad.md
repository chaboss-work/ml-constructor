---
id: opt/amsgrad
title: Adam (AMSGrad) — Adam whose step does not grow back
summary: Adam that remembers the largest average of squared gradients it has seen: when gradients calm down, a weight's step does not grow again. More careful than Adam late in training.
group: opt
order: 60
keywords: AMSGrad, Adam, amsgrad=True, torch.optim.Adam, convergence, optimizer, сходимость, оптимизатор
---

## What it is

AMSGrad is a variant of [Adam](opt/adam) with one change. Adam divides every weight's step by the typical size of its gradient over roughly the last 1,000 steps. A gradient is a number that says which way the loss (the network's error) grows if a weight changes a little. If a weight's gradients were big for a long time and then calmed down, Adam after a while "forgets" the big ones and starts taking big steps again.

AMSGrad remembers the largest typical size it has seen over the whole training and divides the step by that. So the divisor of every weight's step never shrinks. The step stays careful even when the gradients have calmed down. In the app's list it is called "Adam (AMSGrad)".

## Why you need it

- **Adam's loss creeps back up or swings towards the end.** That is the first reason to try AMSGrad: it is smoother and more careful late in training.
- **Adam's convergence flaw.** On some tasks Adam quickly forgets rare but important big gradients, and its step grows again where care is needed. AMSGrad was invented to fix that.
- **The same settings as Adam.** The learning rate, usually 0.001, can stay as it is.

When to take another one:

- The usual case: [Adam](opt/adam). In practice AMSGrad is often no better than Adam, and sometimes slower.
- You need weight decay done properly: [AdamW](opt/adamw). AMSGrad mixes the decay into the gradient, as Adam does.
- Memory is short: AMSGrad keeps three numbers per weight, and [SGD](opt/sgd) none.

## How to use it

1. Open the **Training** section in the right panel. The **Optimizer** field is in the "Schedule" group, under "Epochs".
2. Press the button with the current optimizer's name and choose **"Adam (AMSGrad)"** in "The Adam family". Next to it is its usual learning rate, 0.001.
3. Rest the pointer on the row to read its card: what it does, its strengths, when to take it and what to watch out for.
4. Keep the [learning rate](train/lr) you chose for Adam and press **Train**.

The choice is kept in the project. The "?" button by the "Optimizer" label opens the section of the optimizer chosen.

### Optimizer (optimizer) {#optimizer}

Inside it is the same `torch.optim.Adam`, only with `amsgrad=True` switched on. All the optimizers are compared in [Optimizer](train/optimizer). In the [Hybrids](window/hybrids#optimizer) window AMSGrad is not among the eight optimizers the evolution tries by default, but you can tick it by hand.

### Learning rate (lr) {#lr}

The usual rate is 0.001, as in Adam. A new project starts at 0.01, ten times higher; no hint appears then, because it only shows when the gap is more than ten times. If you compare it with Adam, train both at the same rate: then the difference on the curves comes from the optimizer, not from the rate.

### Weight decay (weight_decay) {#weight_decay}

0 by default. As in Adam, the decay is added to the gradient and divided by the same divisor as the step. On weights with big gradients it hardly acts. The list has no AMSGrad with decoupled decay; if the decay matters, take [AdamW](opt/adamw).

## Limits

- **PyTorch's settings are fixed.** β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸, `amsgrad=True`. Only the learning rate and the weight decay change.
- **The weight decay is not decoupled.** As in Adam, it goes through the gradient.
- **More memory.** Three numbers for every weight: two averages, as in Adam, and the largest average of squares seen. For a network of 10 million parameters that is 30 million numbers more.
- **Not always better.** It is insurance against a special case, not a speed-up. On many tasks AMSGrad learns just like Adam, or slower.
- **The remembered maximum is not saved.** A [checkpoint](train/checkpoints#resume) holds only the weights. When training resumes, the largest average starts building up again.
- **No rate schedule.** For a classifier and a regression the rate is the same in every epoch. Only networks that rebuild or draw pictures get a cosine decrease to a tenth.
- **The learning rate is above zero; the weight decay goes from 0 to 1.** If the loss turns infinite or "not a number" (NaN), training stops at that step and the weights stay the last working ones.
- **The online version without a server.** A network trains only in [Google Colab](train/colab), with the app's own code and the same `torch.optim.Adam(amsgrad=True)`.

## How it works

AMSGrad's step for every weight:

> g ← g + λ · w (only when the weight decay is not 0)

> m ← β₁ · m + (1 − β₁) · g

> v ← β₂ · v + (1 − β₂) · g²

> v_max ← max(v_max, v)

> w ← w − η · m̂ / (√(v_max / (1 − β₂^t)) + ε),   where m̂ = m / (1 − β₁^t)

What is what:

- **w** is one trainable parameter: a weight or a shift.
- **g** is the gradient of the loss with respect to it on the current batch.
- **t** is the step's number: 1, 2, 3, …
- **m** is the running average of the gradient, and **m̂** is the same corrected for starting at zero.
- **v** is the running average of the squared gradient, as in Adam.
- **v_max** is the largest value of v over the whole training. Every weight has its own, 0 at first.
- **β₁** = 0.9 and **β₂** = 0.999 set how slowly the averages change.
- **ε** = 0.00000001 keeps the division away from zero.
- **η** (eta) is the learning rate. The usual one is 0.001.
- **λ** (lambda) is the weight decay. 0 by default.

β₁, β₂ and ε are the defaults of `torch.optim.Adam`; the app does not change them. The only difference from [Adam](opt/adam) is the line with v_max: the divisor has the largest v, not the current one. PyTorch takes the maximum of v before the correction and divides by 1 − β₂^t afterwards.

**An example.** Say a weight's gradients were about 1 in size for a long time, so v ≈ 1. Then they calmed down to 0.1. A few thousand steps later Adam's v drops to about 0.01, and √v to 0.1. The step becomes η · 0.1 / 0.1 = η: the weight moves at full size again. In AMSGrad v_max stayed at 1, and the step is η · 0.1 / 1 = 0.1 · η, ten times more careful. If the calm means the weight is already at the bottom of a pit, the care helps it not jump out.

**When the difference appears.** While v only grows, v_max equals v, and AMSGrad steps exactly like Adam. The difference starts when a weight's gradients get smaller than before. That usually happens closer to the end of training.

**Memory.** Three buffers of the weights' shape: m, v and v_max, plus the step count.

**What goes to the server.** `"optimizer": "amsgrad"`, `"lr"`, and `"weight_decay"` if the decay is not 0. The server makes `torch.optim.Adam(parameters, lr=…, amsgrad=True)`.

**Export to PyTorch.** In the [.py file](train/export):

```python
OPTIMIZER = torch.optim.Adam
OPTIMIZER_KW = {'amsgrad': True}
opt = OPTIMIZER(model.parameters(), lr=LR, **OPTIMIZER_KW)
```

The same step by hand, for one parameter:

```python
b1, b2, eps = 0.9, 0.999, 1e-8
t += 1
m = b1 * m + (1 - b1) * g
v = b2 * v + (1 - b2) * g * g
v_max = torch.maximum(v_max, v)          # the only difference from Adam
m_hat = m / (1 - b1 ** t)
w -= lr * m_hat / ((v_max / (1 - b2 ** t)).sqrt() + eps)
```

## Examples

### Simple example: Adam and AMSGrad on the same perceptron {#example-simple}

A perceptron on MNIST digits: 784 pixels → 128 features → [ReLU](layer/ReLU) → 10 scores, 20 epochs. Once the network starts recognizing most of the training digits confidently, the gradients of many weights calm down. That is exactly where AMSGrad and Adam behave differently. A rate of 0.001 is the usual one for both.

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
  "train": {"dataset": "mnist", "samples": 10000, "epochs": 20, "batch_size": 64, "lr": 0.001, "optimizer": "amsgrad"},
  "expect": {"params": 101770, "out": [10], "shapes": {"hidden": [128]}}
}
```

It has 101,770 parameters, and AMSGrad keeps three buffers of that size. That is 110 steps an epoch and 2,200 in 20 epochs. Train the example, then choose [Adam](opt/adam) without changing anything else and train again. On the [curves](result/curves), compare the last epochs: where the validation loss is smoother, and whether it creeps up.

### Advanced example: a convolutional network with Dropout on CIFAR-10 {#example-advanced}

A classic convolutional network for colour pictures of 3×32×32: two [Conv2d](layer/Conv2d) convolutions with [ReLU](layer/ReLU) and [MaxPool2d](layer/MaxPool2d), then a Linear of 128 features, [Dropout](layer/Dropout) and a Linear of 10 classes. Dropout switches off a random half of the features at every step, so the weights' gradients are noisy, now big, now small. The run is long, 30 epochs. If Adam's loss starts to swing or grow towards the end of such a run, AMSGrad is exactly what the app recommends.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "conv1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "act1", "type": "ReLU", "params": {}},
    {"id": "pool1", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "conv2", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "act2", "type": "ReLU", "params": {}},
    {"id": "pool2", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 128}},
    {"id": "act3", "type": "ReLU", "params": {}},
    {"id": "drop", "type": "Dropout", "params": {"p": 0.5}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv1"], ["conv1", "act1"], ["act1", "pool1"], ["pool1", "conv2"], ["conv2", "act2"], ["act2", "pool2"], ["pool2", "fc1"], ["fc1", "act3"], ["act3", "drop"], ["drop", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "cifar10", "samples": 20000, "epochs": 30, "batch_size": 128, "lr": 0.001, "optimizer": "amsgrad"},
  "expect": {"params": 545098, "out": [10], "shapes": {"pool2": [64, 8, 8], "fc1": [128]}}
}
```

It has 545,098 parameters, and almost all of them, 524,416, belong to `fc1`: the connection into it stretches the 64 × 8 × 8 maps into a vector of 4,096 numbers. AMSGrad's three buffers add 1,635,294 numbers. The network trains on 14,000 of the 20,000 pictures: 110 steps an epoch, 3,300 in 30 epochs. The order of the experiment: train with [Adam](opt/adam) first. If the loss swings or grows in the last epochs, switch to AMSGrad at the same rate and compare the [curves](result/curves). CIFAR-10 takes long on a processor; if the server has a graphics card, choose it in the [Device](train/device) field.
