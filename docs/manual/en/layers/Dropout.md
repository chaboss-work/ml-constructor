---
id: layer/Dropout
title: Dropout — switch numbers off at random while training
summary: While training, zeroes a random share p of the numbers and multiplies the rest by 1/(1 − p). It is off whenever the network is measured or used. No weights; the shape stays the same.
group: layer/reg
order: 10
keywords: dropout, regularization, overfitting, drop probability, zeroing, nn.Dropout, train, eval, inverted dropout, регуляризация, переобучение
---

## What it is

Dropout is a layer that keeps a network from cramming. At every training step it takes the numbers coming from the previous layer and replaces some of them with zeros at random. The p setting says what share to zero: with p = 0.5, every second number disappears on average. The numbers that survive are scaled up so that, on average, their sum stays the same.

The network learns as if some of its neurons had been switched off for that step. At the next step, others are switched off. When the network is checked on new data or put to use, Dropout does nothing and passes the numbers through as they are.

Dropout has no weights and does not change the shape of the data.

## Why you need it

- **Against overfitting.** Overfitting is when a network memorizes its training rows instead of the rule: it is accurate on them but noticeably worse on new data. With Dropout the network cannot rely on one neuron or one lucky pair of neurons, because any of them may vanish at the next step. It has to spread what it knows over many neurons, and knowledge spread that way works better on new data too.
- **When training ends with "Overfitting".** The editor gives this verdict when the accuracy on the training rows is more than 10 percentage points above the accuracy on the [validation rows](train/validation). Among the things worth trying, it names a Dropout layer.
- **After big layers.** Dropout most often goes after the activation that follows a big [Linear](layer/Linear): such a layer has many weights, so it finds cramming easiest. That is how the "MLP" (p = 0.1) and the "Simple CNN" (p = 0.25) in the library are built.
- **Cheap.** No weights, and the work is a single multiplication per number.

When not to use it. If the network has not even learned its training rows (the verdict "Not learned yet"), Dropout only gets in the way: it takes part of the signal away. There are other remedies for overfitting: [more rows](train/samples), [weight decay](train/weight-decay), [early stopping](train/early-stop). They combine well with Dropout.

## How to use it

1. Find **Dropout** in the palette on the left, under "Regularization", or type its name into the search box. A click puts it on the canvas.
2. Put it into the chain: connect the previous layer to the Dropout, and the Dropout to the next layer. The usual place is after an activation: Linear → ReLU → Dropout → Linear.
3. Set the drop probability p (see below).
4. Press **Build**. The shape coming out of the Dropout is the same as the shape going in, and it has 0 parameters.
5. Train the network and look at the [accuracy curves](result/curves): the dotted line is the training rows, the solid line is new data. To compare with a network without Dropout, do not delete it — switch it off: right-click → "Switch off", or Ctrl+B. The network is then built without it, and the connections stay where they are.

### Drop probability (p) {#p}

The share of numbers zeroed at every training step. The default is 0.5. Anything from 0 to 1 is allowed: the slider moves in steps of 0.01, and the field next to it takes a more precise number.

- p = 0 — Dropout does nothing.
- p from 0.1 to 0.5 — the usual values for layers after big Linear layers.
- p from 0.7 up — the check warns: "A very high dropout".
- p = 1 — everything is zeroed and the network does not learn (see "Limits").

Each number drops out on its own, with probability p. So the share zeroed at a given step is not exactly p but close to it. The bigger p is, the harder Dropout makes cramming, but the slower the network learns. Start with 0.2–0.5. If the accuracy lines still drift far apart, raise p. If the network got worse on the training rows too, lower it.

The [Hybrids](window/hybrids#dropout) window can pick p for you: it has a "Dropout: drop probability" knob for every Dropout node.

## Limits

- **Any shape.** Dropout takes a vector, a sequence, a picture or a volume and gives back the same shape. Numbers are zeroed one by one, not as whole channels or tokens.
- **p is between 0 and 1.** The slider does not go past these bounds. If you type a number outside them into the field, say 1.5, the check stops the build: "Dropout “drop”: “Drop probability” must be from 0 to 1, got 1.5". The fixes are "Set “Drop probability” to 0.5 (the default)" and "Set “Drop probability” to 1".
- **p from 0.7 to 1 — the warning "A very high dropout".** For example: "“drop” drops 90% of its numbers at every training step". The network builds and trains, but learns almost nothing. One-click fixes: "Set p to 0.5" and "Set p to 0.2". Other layers' own dropout setting is checked the same way, for example that of a [TransformerEncoderLayer](layer/TransformerEncoderLayer#dropout).
- **p = 1 — the network does not learn.** At every training step only zeros go on. The layers before the Dropout get no gradient and never change. And at check time the Dropout is off, so the following layers suddenly get numbers they have never seen.
- **Slower training.** At every step the network sees only part of the signal, so it may need more [epochs](train/epochs).
- **Hybrids only sees Dropout nodes.** The window tunes p for every Dropout node of the graph: from 0 to 0.5, and the range can be moved up to 0.9. It leaves other layers' own dropout setting alone.

## How it works

**In training.** For every number x coming in, Dropout tosses a "coin" m: with probability p it gives 0, with probability 1 − p it gives 1. The output is:

> y = m · x / (1 − p)

The coins are tossed again at every step, for every example of the batch and for every number. With p = 0.5 the surviving numbers are multiplied by 2, with p = 0.25 by 4/3 ≈ 1.33, with p = 0.1 by 1/0.9 ≈ 1.11.

**Why multiply.** The output equals the input on average: (1 − p) · x / (1 − p) = x. The next layer gets the same sums on average as it would without Dropout. So when Dropout is switched off, nothing needs rescaling. This is called inverted dropout, and it is how `nn.Dropout` works in PyTorch.

**Outside training.** y = x: the numbers pass unchanged, with no randomness. Dropout is off (eval mode):

- when accuracy is measured after every epoch, on the training rows and on the validation rows alike;
- in the final measurement and in the [final test](train/final-test);
- in [Try it](result/try), [Inside the model](result/inside) and [Run once](train/run-once);
- when generating text and drawing pictures.

So the same input always gives the same answer.

**Training.** The gradient — how the loss depends on each number — flows back only through the surviving numbers and is multiplied by the same factor 1/(1 − p). It does not pass through a zeroed number: the weights that computed it get no update from that example at that step. In effect, every step trains its own "thinned" network, and all these networks share the same weights. At check time the whole network works at once, and its answer is like the average answer of many thinned networks.

**Loss and accuracy.** The loss of the training steps is computed with Dropout on, the accuracy after an epoch with it off. So with Dropout the loss curve runs higher and noisier, and the training loss may even come out above the loss on the validation rows. That is normal.

**Randomness.** The coins come from a random number generator. Training starts it from its seed, so the masks depend on the seed just as the order of the batches does.

**Parameters.** None: 0.

**What the editor does.** The output shape equals the input shape. A connection into a Dropout transforms nothing: the layer takes any shape. If the number of classes in the data does not match the network's output, the check looks for the last Linear, walking back through Dropout, ReLU and the other layers that keep the shape, and offers to fix that one.

**Export to PyTorch.** The node becomes the line `self.n_drop = nn.Dropout(p=0.5, inplace=False)` in `__init__()` and the line `h['drop'] = self.n_drop(h['act'])` in `forward()`. The training loop of the exported file calls `model.train()`, and `model.eval()` before measuring accuracy and before saving the weights.

```python
import torch, torch.nn as nn

drop = nn.Dropout(p=0.5)
x = torch.ones(8)

drop.train()                              # training mode
print(drop(x))                            # each of the 8 numbers is 0 or 2; chance decides which
print(drop(torch.ones(100_000)).mean())   # about 1: on average nothing changed

drop.eval()                               # evaluation mode
print(drop(x))                            # tensor([1., 1., 1., 1., 1., 1., 1., 1.])
```

## Examples

### Simple example: Dropout in a digit classifier {#example-simple}

The network recognizes an MNIST digit: a Linear with 256 neurons, ReLU, Dropout with p = 0.5 and a Linear with 10 outputs, one per digit.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 256}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "drop", "type": "Dropout", "params": {"p": 0.5}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc1"], ["fc1", "act"], ["act", "drop"], ["drop", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "mnist", "epochs": 10},
  "expect": {"params": 203530, "out": [10], "shapes": {"fc1": [256], "drop": [256]}}
}
```

The Auto connection in front of `fc1` flattens the picture into 784 numbers. All 203,530 parameters of the network belong to the two Linear layers: 784 · 256 + 256 = 200,960 and 256 · 10 + 10 = 2,570. The Dropout has the shape (256), like its input, and 0 parameters.

At every training step the Dropout zeroes 128 of the 256 numbers coming from the ReLU on average, and doubles the rest. Chance decides which numbers go, separately for every picture of the batch. So `fc2` cannot rely on any single neuron of `fc1`. When accuracy is measured after an epoch, and in Try it, the Dropout is off: `fc2` gets all 256 numbers as they are.

How to see the benefit. The example opens with 10 epochs on 512 rows of MNIST. On a set this small the network crams easily. Train it and see how far the dotted accuracy line (training rows) runs ahead of the solid one (new data). Then switch the Dropout off (Ctrl+B) and train again. Dropout is there to shrink that gap, though on a small set the difference can be modest.

### Advanced example: two Dropouts in a convolutional network for CIFAR-10 {#example-advanced}

This is the network from the advanced example of [Flatten](layer/Flatten) with two Dropouts added. The first one, with p = 0.25, sits on the feature map in front of the Flatten. The second one, with p = 0.5, sits in the head of the network, between the two Linear layers.

```mlc-graph
{
  "nodes": [
    {"id": "img", "type": "Input", "params": {"shape": [3, 32, 32]}},
    {"id": "conv1", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "act1", "type": "ReLU", "params": {}},
    {"id": "pool1", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2}},
    {"id": "conv2", "type": "Conv2d", "params": {"out_channels": 64, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "act2", "type": "ReLU", "params": {}},
    {"id": "pool2", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2}},
    {"id": "drop1", "type": "Dropout", "params": {"p": 0.25}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 128}},
    {"id": "act3", "type": "ReLU", "params": {}},
    {"id": "drop2", "type": "Dropout", "params": {"p": 0.5}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["img", "conv1"], ["conv1", "act1"], ["act1", "pool1"], ["pool1", "conv2"], ["conv2", "act2"], ["act2", "pool2"], ["pool2", "drop1"], ["drop1", "flat"], ["flat", "fc1"], ["fc1", "act3"], ["act3", "drop2"], ["drop2", "fc2"], ["fc2", "out"]],
  "train": {"dataset": "cifar10"},
  "expect": {"params": 545098, "out": [10], "shapes": {"drop1": [64, 8, 8], "flat": [4096], "drop2": [128]}}
}
```

There are 545,098 parameters — exactly as many as without Dropout: neither layer adds any.

`drop1` gets the feature map (64, 8, 8), which is 4,096 numbers. At every training step it zeroes 1,024 of them on average and multiplies the rest by 4/3. Single numbers are zeroed, not whole channels: a channel gets holes but does not vanish. For this kind of Dropout it makes no difference whether it stands before the Flatten or after it: the Flatten only lays the numbers out in a row, and they are zeroed one by one either way.

`drop2` zeroes 64 of the 128 numbers after `fc1` on average and doubles the rest. Together the two Dropouts keep the biggest layer of the network from cramming: `fc1` holds 524,416 of the 545,098 weights. `drop1` thins out what `fc1` receives, and `drop2` what it passes on.

At check time both Dropouts are off: `fc1` gets the whole map of `pool2`, with no holes. That is why Try it always gives the same answer for the same picture.

Both probabilities can be tuned in the Hybrids window: it will show two "Dropout: drop probability" knobs, labelled with the node names `drop1` and `drop2`. The search tries each from 0 to 0.5 and compares the networks by their accuracy on new data.
