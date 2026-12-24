---
id: train/overview
title: How training works
summary: What happens after you press Train: the server builds the network, prepares and splits the data, nudges the weights step by step, and the editor draws the progress and the curves.
group: train
order: 10
keywords: training, train, epoch, batch, step, loss, gradient, backward pass, loss curve, verdict, обучение
---

## What it is

Training is how a network finds its weights. The weights are the numbers inside the layers, such as [Linear](layer/Linear) or [Conv2d](layer/Conv2d). At first they are random, and the network answers at random. Training shows the network examples with their right answers, again and again, and after each portion moves the weights a little so that the error gets smaller.

The **Train** button in the top bar starts this on the ML Constructor server. While it runs, the editor shows the progress, the loss curve and the accuracy. At the end you get the trained weights, the final numbers and a verdict: did the network learn the rule, or only memorize the examples?

## Why you need it

- **To check that the network learns.** The loss (a number that says how wrong the network's answers are) should fall, and the accuracy should rise.
- **To compare options.** Another architecture, another [optimizer](train/optimizer), another [learning rate](train/lr) or [batch size](train/batch): the result shows on the same curves.
- **To get the weights.** A trained network can be [tried](result/try), looked [inside](result/inside), its weights downloaded or the network [exported](train/export) to PyTorch.

You do not need to train if all you want is the shapes and the number of parameters: [Build](train/build) gives you those. To check that data gets through the network at all, [Run once](train/run-once) is enough. On the site without a server, training happens in [Google Colab](train/colab).

## How to use it

1. Build a network on the canvas from [Input](layer/Input) to [Output](layer/Output).
2. Open the **Training** section on the right. Choose a [dataset](train/dataset) and set the schedule: [epochs](train/epochs), [optimizer](train/optimizer), [learning rate](train/lr), [batch size](train/batch), [samples](train/samples).
3. If you need them, set up the checks: [check on new data](train/validation), [final test](train/final-test), [early stopping](train/early-stop).
4. Press **Train** on the right of the top bar.
5. Wait for the end: the outcome appears in the **Result** section.

Every training setting is kept with the project as you change it. The **Defaults** button at the bottom of the section brings them back to how a new project starts and leaves the data alone. Ctrl+Z undoes it.

### What you see while it trains {#live}

- The Train button turns into a gauge, "Training · 37 %", and fills with colour. The percentage is the share of steps done.
- A progress ring fills around the Output node's icon. The foot of the Output node shows the accuracy after the last epoch, or the share of steps before the first epoch ends. At the bottom right of the canvas a line reads "step 12 / 18 · epoch 2 / 3". With animations on (a button on the canvas's view bar), a wave runs through the nodes: the forward pass and the backward pass (gradients).
- The Result section shows "Training live · epoch 2 / 3", a progress bar, the loss curve by step and the accuracy curve by epoch. A network that draws pictures also shows a gallery, "After epoch N".

While training runs, Build, Run once and Train are unavailable. There is no button that interrupts a run: it goes on to the last epoch, to [early stopping](train/early-stop), or until its numbers break.

### What you see after it trains {#result}

For a classifier, a network that picks one answer out of several:

- **On new data**: the accuracy (the share of right answers, from 0 to 1) on rows the network did not train on. This is the number that matters.
- **On training rows**: the accuracy on the rows it trained on.
- **Loss · new / training** and **Rows · train / check / test**.
- **A verdict.** "Generalises": the network learned the rule. "Overfitting": it memorizes its training rows, scoring more than 10 percentage points higher on them than on new ones. "Not learned yet": both accuracies are low.
- **Warnings**, if any: the check is off, training broke down, gradients explode or fade.
- **Steps** and **Time** on the server, and the **Save weights** and **Test** buttons.

Below come the loss curve and the accuracy curve. How to read them is told in [Loss and accuracy curves](result/curves).

## Limits

- **It needs a server.** The site without a server has no Train and no Run once buttons. It has "Train in Colab" instead: the editor saves a task file and opens a notebook that trains the network in your own Google Colab. More in [The online version](start/static-site).
- **25 million parameters at most.** This server does not train or run a bigger network. The Train and Run once buttons are then unavailable, and the Result shows a "Real size" note with the parameter count. Such a network can be built and looked at. The library's flagship networks come with mini versions to train.
- **Not every network can be trained.** Four kinds train here. A classifier and a regression on a table: one input. An autoencoder: one input and an output of the same shape, with "Any shape" on at the Output. A diffusion model: a noisy picture, a diffusion step and maybe a class as its inputs, and the guessed noise as its output, with no [PredictClean](layer/PredictClean) before the Output. For any other network the Train button is unavailable. The reason is in the button's tooltip and in the Result section. A fix button sometimes comes with it there: for a network with several inputs it is "Run once instead".
- **It needs data.** With "Your data" and no rows, "Your text" and no text, or "Candles" and no table, the editor sends nothing and tells you what to add. More in [Dataset](train/dataset).
- **When the numbers break.** If the loss or a gradient becomes infinite, training stops at that step. The network keeps the weights of the step before, and the outcome advises lowering the [learning rate](train/lr) tenfold.
- **Errors during training** arrive as a card in the [Problems](check/diagnosis) panel, often with a one-click fix.
- **The server keeps the last 30 trained runs.** To keep weights for good, download them with Save weights.

## How it works

The editor sends the server the graph and every training setting in one request. The server answers with a stream of events: "start", one event per step, one per epoch, and finally "done" with the outcome. The editor draws the curves as the events arrive.

**Preparation.**

1. The server first counts the parameters without making any weights. With more than 25 million, or a network it cannot train, it answers with an error at once.
2. It builds a PyTorch model. The starting weights come from the random seed (`seed`, 0 by default). So a second run with the same settings starts from the same weights and sees the batches in the same order. If you loaded weights with [Load weights](train/load-weights), training starts from those.
3. It works out the task from the network's shape: classification, regression, reconstruction or diffusion.
4. It reads the number of classes from the width of the network's output: 10 outputs, 10 classes.
5. It makes the rows of the chosen dataset and splits them into three parts: training, [validation](train/validation) and [test](train/final-test). The test part is set aside first, then validation; both shares are of all the rows. The same seed gives the same split, and every class keeps its share in every part.

**The training loop.** Each [epoch](train/epochs) is one pass over all the training rows. Before an epoch the rows are shuffled and cut into [batches](train/batch). For every batch:

1. **Forward pass.** The network computes its answers.
2. **Loss.** The answers are compared with the right ones.
3. **Backward pass.** PyTorch computes the gradient: for every weight, which way and how strongly it raises the loss.
4. **Check.** If the loss or a gradient has become infinite, training stops before the step.
5. **Step.** The [optimizer](train/optimizer) moves every weight against its gradient. The [learning rate](train/lr) says how far.

In the simplest case, the SGD optimizer, the step is:

> w ← w − lr · ∂L/∂w, where w is a weight, L the loss and lr the learning rate.

After every epoch the server measures the loss and the accuracy on the training rows and on the validation part. It measures without gradients, in evaluation mode, at most max(batch, 512) rows at a time. Then it records a snapshot of the layers for [Inside the model](result/inside), saves a [checkpoint](train/checkpoints) if that is on, and decides whether to [stop early](train/early-stop).

**The loss depends on the task.**

| Task | When | Loss | Outcome |
|---|---|---|---|
| Classification | one output number per class; for a language model, per token | cross-entropy: −log of the right class's probability | accuracy |
| Regression | "Your data" or "Candles" with a number as the target | mean squared error (MSE) or mean absolute error (MAE) | R² and the average error in the target's units |
| Reconstruction | an output of the input's shape | MSE; cross-entropy when a Sigmoid comes right before the Output and the data lies in 0…1; plus KL for a VAE | the error on new pictures |
| Diffusion | a noisy picture and a step in | MSE between the real noise and the guessed one | the error on new pictures |

For a regression the target is first brought to mean 0 and spread 1 over the training rows, and the average error in the outcome is turned back into the target's units.

Networks that reconstruct or draw pictures have two more things. Their learning rate falls along a cosine, from the value set at the start to a tenth of it at the last step. And a diffusion model draws and is kept with averaged weights rather than its last ones.

**The end.** If early stopping fired, the network goes back to its best epoch's weights. The server works out the final numbers and the verdict and keeps the weights as a run: the run has an id, which Save weights, Test and Try the model work with. If training ran on the GPU, the card is freed.

```python
# the heart of the server's loop (simplified)
for epoch in range(EPOCHS):
    perm = torch.randperm(n)                 # a new order of the rows
    for i in range(0, n, bs):
        idx = perm[i:i + bs]                 # one batch
        opt.zero_grad()
        loss = loss_fn(model(X[idx]), y[idx])
        loss.backward()                      # the gradients
        opt.step()                           # the optimizer's step
    # measure the accuracy on the training and validation rows
```

## Examples

### Simple example: a first training on MNIST digits {#example-simple}

A small fully connected network learns handwritten digits. The 28×28 picture is flattened into 784 numbers, a hidden layer squeezes them into 64 features, and the last layer gives 10 scores, one per digit.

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
  "train": {"dataset": "mnist", "epochs": 3, "lr": 0.001, "batch_size": 64, "samples": 512, "optimizer": "adam"},
  "expect": {"params": 50890, "out": [10], "shapes": {"flat": [784], "fc1": [64]}}
}
```

The network has 784 · 64 + 64 + 64 · 10 + 10 = 50,890 parameters. Open the example and press Train. What happens:

- The first time, the server downloads MNIST (about 11 MB) and keeps it.
- The server takes 512 random MNIST pictures. 51 of them go to the test part, 102 to validation, and the network trains on 359.
- A batch of 64 gives 6 steps per epoch: five of 64 pictures and a last one of 39. Three epochs make 18 steps. The loss curve has 18 points, the accuracy curve 3 points on each line.
- The loss curve is jagged: each of its points is the loss on its own batch, and the batches differ.
- At the end you see the accuracy on the 102 validation pictures, the verdict, and the Save weights and Test buttons.

### Advanced example: an autoencoder learns to rebuild digits {#example-advanced}

The same Train button works differently when the network's output has the input's shape. Here the network squeezes a picture into 32 numbers and tries to draw it back. The connection from Sigmoid to Output folds the 784 numbers back into a 1×28×28 picture ([vector → picture](edge/to_image)). The Output has ["Any shape"](layer/Output#any_shape) on.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "enc", "type": "Linear", "params": {"out_features": 32}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "dec", "type": "Linear", "params": {"out_features": 784}},
    {"id": "sig", "type": "Sigmoid", "params": {}},
    {"id": "out", "type": "Output", "params": {"any_shape": true}}
  ],
  "edges": [["in", "flat"], ["flat", "enc"], ["enc", "act"], ["act", "dec"], ["dec", "sig"], ["sig", "out"]],
  "edge_settings": [{"source": "sig", "target": "out", "transform": "to_image", "params": {"channels": 1, "height": 28, "width": 28}}],
  "train": {"dataset": "mnist", "epochs": 5, "lr": 0.001, "batch_size": 64, "samples": 2000, "optimizer": "adam"},
  "expect": {"params": 50992, "out": [1, 28, 28], "shapes": {"enc": [32], "dec": [784]}}
}
```

It has (784 · 32 + 32) + (32 · 784 + 784) = 25,120 + 25,872 = 50,992 parameters. The server works out by itself that the task is reconstruction. What differs from a classifier:

- A note under the dataset field reads "Learns to give back its input."
- No digit labels are needed: the right answer is the picture itself. The loss is the cross-entropy of every pixel: a Sigmoid comes right before the Output, and MNIST's pixels lie between 0 and 1.
- Over the 5 epochs the learning rate glides from 0.001 down to 0.0001.
- After every epoch the editor shows a gallery: eight validation pictures and how the network rebuilt them. It shows what the network has learned so far.
- The outcome shows "Error on new pictures" and "On training pictures" instead of an accuracy. If the first is more than 15 % above the second, the verdict says the network is starting to learn the pictures by heart.

For the network to draw new digits from noise, a [VAE sampling layer](layer/Reparameterize) goes between the encoder and the decoder. The loss then gains a KL term: a penalty for codes far from standard noise.
