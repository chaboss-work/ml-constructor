---
id: train/optimizer
title: Optimizer
summary: The optimizer decides how to move the weights after every batch. There are 16 PyTorch optimizers here in four families; Adam is the default.
group: train
order: 60
keywords: optimizer, оптимизатор, Adam, AdamW, SGD, momentum, Nesterov, RMSprop, Adagrad, Adadelta, Adafactor, ASGD, Rprop, L-BFGS, torch.optim
---

## What it is

An **optimizer** is the rule by which the network's weights move after every [batch](train/batch). All optimizers rely on the gradient. The gradient is the direction in which the loss grows fastest, so the weights are moved the opposite way. How far to step, and how to take the earlier steps into account, each optimizer decides in its own way.

The **Optimizer** field is the second one in the **Schedule** group of the **Training** section, right after Epochs. A new project has Adam there. Every entry of the list is a `torch.optim` class with settings fixed in advance.

## Why you need it

The same network learns differently with different optimizers: faster or slower, smoothly or in jumps, better or worse on new data.

- **Adam** is nearly always a good start: it forgives an imprecise learning rate.
- **SGD with momentum** is the classic for convolutional networks that train for many epochs.
- **AdamW** is the standard for transformers and for when you need [weight decay](train/weight-decay).
- **Rprop and L-BFGS** are for small tasks that learn from all the rows at once.

## How to use it

1. Press the button with the optimizer's name. A list opens, split into families: "The Adam family", "SGD and momentum", "Adaptive steps", "All the rows at once". Next to each entry's name is its usual learning rate.
2. Hover over an entry. A card appears: what it does, its strengths, when to take it, what to watch out for, its usual learning rate and its `torch.optim` class.
3. Click the entry to choose it.

Under the field appear a short description of the chosen optimizer and a "More about it" button that unfolds the rest. The "?" next to the field opens the manual's topic on the chosen optimizer.

Changing the optimizer leaves the [learning rate](train/lr) alone, but brings the weight decay back to the new optimizer's default. If the current rate is more than 10 times away from the new one's usual rate, the field shows "It usually starts well at a learning rate of 0.001." with the right number, and a "Set 0.001" button. Clicking the button sets that rate.

### All 16 optimizers {#list}

The rate is the one the optimizer usually starts well with. The decay is its default; "none" means the optimizer takes no weight decay.

| Optimizer | Family | Rate | Decay | In short |
|---|---|---|---|---|
| [Adam](opt/adam) | Adam | 0.001 | 0 | every weight has its own step, from averages of its gradient and its square |
| [AdamW](opt/adamw) | Adam | 0.001 | 0.01 | Adam with decoupled weight decay |
| [Adam (AMSGrad)](opt/amsgrad) | Adam | 0.001 | 0 | Adam whose step for a weight can never grow back |
| [NAdam](opt/nadam) | Adam | 0.002 | 0 | Adam with Nesterov momentum |
| [RAdam](opt/radam) | Adam | 0.001 | 0 | Adam with a warm-up built in |
| [Adamax](opt/adamax) | Adam | 0.002 | 0 | Adam scaled by the largest recent gradient |
| [SGD](opt/sgd) | SGD | 0.05 | 0 | a step against the batch's gradient, times the rate |
| [SGD + momentum](opt/momentum) | SGD | 0.01 | 0 | steps follow the average direction of recent gradients |
| [SGD + Nesterov](opt/nesterov) | SGD | 0.01 | 0 | momentum that looks a step ahead |
| [ASGD](opt/asgd) | SGD | 0.01 | 0 | SGD that also keeps an average of the weights over time |
| [RMSprop](opt/rmsprop) | Adaptive steps | 0.001 | 0 | each step is divided by a running average of the squared gradient |
| [Adagrad](opt/adagrad) | Adaptive steps | 0.01 | 0 | adds up all squared gradients, so steps keep shrinking |
| [Adadelta](opt/adadelta) | Adaptive steps | 1 | 0 | Adagrad without the ever-shrinking steps |
| [Adafactor](opt/adafactor) | Adaptive steps | 0.01 | 0 | Adam-like steps with far less memory |
| [Rprop](opt/rprop) | All the rows at once | 0.01 | none | looks only at the gradient's sign |
| [L-BFGS](opt/lbfgs) | All the rows at once | 1 | none | estimates the curvature and steps almost like Newton's method |

### How to choose {#choose}

- **Not sure what to take**: [Adam](opt/adam) at 0.001.
- **A transformer, a language model, fine-tuning**: [AdamW](opt/adamw).
- **A convolutional network and long training**: [SGD + momentum](opt/momentum) or [SGD + Nesterov](opt/nesterov).
- **RNNs and LSTMs**: [RMSprop](opt/rmsprop).
- **Sparse features and embeddings of rare words**: [Adagrad](opt/adagrad) or [Adamax](opt/adamax).
- **No wish to tune the learning rate**: [Adadelta](opt/adadelta) at about 1.
- **A small task with a batch of all the rows**: [Rprop](opt/rprop) or [L-BFGS](opt/lbfgs).

These are tips from the optimizers' own descriptions, not a law. The surest way is to train the network with two or three optimizers and compare the curves and the outcomes. [Try the model](result/try#compare) compares two runs' answers on the same input, and the [Hybrids](window/hybrids#optimizer) window can search for the optimizer for you.

## Limits

- **The optimizers' settings are fixed.** "SGD + momentum" and "SGD + Nesterov" have a momentum of 0.9. L-BFGS makes up to 10 iterations per training step, keeps a history of the last 10 steps and uses a strong Wolfe line search. The rest keep PyTorch's defaults, such as Adam's coefficients 0.9 and 0.999. In the editor only the learning rate and the weight decay change. In an exported file you can change the rest too.
- **Rprop and L-BFGS are meant for all the rows at once.** They take every batch for the whole data. With a batch smaller than the number of training rows, the outcome warns: "Rprop takes every batch for the whole data: with batches of 64 out of 359 training rows its steps get noisy. A larger batch (up to all 359 rows) or another optimizer trains better".
- **Rprop and L-BFGS take no weight decay:** the Weight decay field is hidden for them.
- **L-BFGS cannot train a generative network**, an autoencoder or a diffusion model. It computes the loss several times per step and expects the same answer, while such a network draws new noise every time. The live check shows "L-BFGS cannot train a generative network" with the fix "Train with AdamW". For the same reason the description of L-BFGS advises against [Dropout](layer/Dropout), as well as against small batches.
- **ASGD keeps an average of the weights, but trains and measures the current weights**, not the average.
- **The learning rate does not change with the optimizer.** A rate of 0.01, good for Adagrad, is 100 times below the usual one for Adadelta or L-BFGS. Watch for the "Set …" tip under the field.
- **An unusual rate.** With a rate above 0.1 (above 10 for Adadelta and L-BFGS) or below 0.00001, the live check shows the warning "An unusual learning rate" with a button that sets the chosen optimizer's usual rate.
- **There is no SparseAdam.** It takes only sparse gradients, and no layer of the editor makes them.

## How it works

After the backward pass every weight w has a gradient g = ∂L/∂w, where L is the loss. Then the optimizer takes its step. Call the learning rate lr.

- **SGD:** w ← w − lr · g.
- **SGD + momentum:** the accumulated momentum v ← 0.9 · v + g, then w ← w − lr · v. Nesterov takes g + 0.9 · v instead of v: it looks where the momentum is about to carry the weights.
- **Adam:** m ← 0.9 · m + 0.1 · g and s ← 0.999 · s + 0.001 · g². Then w ← w − lr · m̂ / (√ŝ + 10⁻⁸), where m̂ and ŝ are the same averages corrected for the first steps, while they are still small. That is why every weight has its own step size.
- **RMSprop:** s ← 0.99 · s + 0.01 · g², then w ← w − lr · g / (√s + ε).
- **Rprop:** looks only at the sign of g. While the sign stays the same, a weight's step grows 1.2 times; when the sign flips, it halves. The step stays between 0.000001 and 50 and starts at the value of lr.
- **L-BFGS:** estimates the loss's curvature from the last 10 steps and picks a direction almost as Newton's method would. A line search picks the step's length. Meanwhile the loss on the same batch is computed again several times.

On the server the optimizer is made in one line: a `torch.optim` class, the network's parameters, the learning rate and the fixed settings. For L-BFGS the server provides a function that computes the loss on the same batch again. If the loss stops being a number there, the search counts it as infinite and steps back. If the weights still break, the server puts them back as they were, and training stops with the advice to lower the rate.

An export turns the choice into two constants. For "SGD + Nesterov" without weight decay:

```python
OPTIMIZER = torch.optim.SGD
OPTIMIZER_KW = {'momentum': 0.9, 'nesterov': True}

opt = OPTIMIZER(model.parameters(), lr=LR, **OPTIMIZER_KW)
```

## Examples

### Simple example: SGD against Adam on MNIST {#example-simple}

A fully connected network for digits. The example uses SGD at its usual rate of 0.05.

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
  "train": {"dataset": "mnist", "epochs": 5, "lr": 0.05, "batch_size": 64, "samples": 2000, "optimizer": "sgd"},
  "expect": {"params": 50890, "out": [10], "shapes": {"flat": [784], "fc1": [64]}}
}
```

It has 50,890 parameters. Of the 2,000 pictures, 1,400 go to training: ⌈1,400 / 64⌉ = 22 steps per epoch, 110 steps over 5 epochs.

1. Train with SGD. Note the final accuracy on new data and the shape of the loss curve.
2. Pick **Adam** in the list. The learning rate stays 0.05, while Adam's usual one is 0.001, 50 times smaller. The field shows "It usually starts well at a learning rate of 0.001." and a "Set 0.001" button. Press it.
3. Train again and compare the two loss curves and the two final accuracies. The network, the data and the starting weights are the same; only the stepping rule and the rate differ.

Try the reverse too: keep Adam but set the rate back to 0.05. That is 50 times Adam's usual rate. Watch whether the loss curve starts jumping, and whether the outcome warns about the gradients.

### Advanced example: L-BFGS on all the rows at once {#example-advanced}

A small network for [Concentric shells](data/shells) with the smooth [Tanh](layer/Tanh) function. The batch equals the number of training rows, so every training step sees all the data.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [2]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 16}},
    {"id": "act", "type": "Tanh", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "shells", "epochs": 20, "lr": 1, "batch_size": 210, "samples": 300, "optimizer": "lbfgs"},
  "expect": {"params": 99, "out": [3], "shapes": {"fc1": [16], "fc2": [3]}}
}
```

It has (2 · 16 + 16) + (16 · 3 + 3) = 99 parameters. With the usual shares of the check (0.2) and the test (0.1), of the 300 rows 30 go to the test part, 60 to the check and exactly 210 to training. A batch of 210 means one step per epoch, 20 steps over 20 epochs. The loss curve has only 20 points.

What is special here:

- The learning rate of 1 is L-BFGS's usual one. There is no warning about an unusual rate: for L-BFGS it only appears above 10.
- There is no Weight decay field: L-BFGS takes none.
- Each of the 20 steps makes up to 10 iterations inside and computes the loss on all 210 rows several times. So there are few steps, but each is heavier than Adam's.

Now lower the batch to 32 and train again. Each step sees only part of the data, and L-BFGS takes it for all of it. The outcome then warns: "L-BFGS takes every batch for the whole data: with batches of 32 out of 210 training rows its steps get noisy…".

Then pick [Rprop](opt/rprop) and set the batch back to 210. The tip "Set 0.01" appears under the optimizer field: a rate of 1 is 100 times Rprop's usual one. The live check also shows "An unusual learning rate": for Rprop the limit is 0.1. Press "Set 0.01". For Rprop the rate sets the starting step of every weight; after that the steps grow and shrink by themselves.
