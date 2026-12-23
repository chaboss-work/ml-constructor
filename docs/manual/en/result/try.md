---
id: result/try
title: Try the model
summary: After training, give the network an example of your own (draw a digit, upload a picture or type a row) and see what it answers and how sure it is, with another run's answer beside it.
group: result
order: 20
keywords: try it, попробовать, prediction, предсказание, guess, угадать, drawing, рисунок, picture, картинка, row, строка, compare, сравнить, probability, вероятность, confidence, уверенность
---

## What it is

Try it is a box in the Result section, under the training results. You give the trained network one example, and it answers: which class it is and how sure it is, or what number comes out.

How you give the example depends on the network's Input:

- **A picture**: an Input of three numbers whose first is 1 or 3 channels, such as [1, 28, 28] or [3, 32, 32]. Then there is a canvas to draw on and an Upload a picture button.
- **A row of your table**: if the network learned from [your data](data/custom). You type the values as the table holds them.
- **A row of numbers**: any other Input.

## Why you need it

- **To see the network at work.** An accuracy of 0.97 is an average. Here you see what the network does with one example.
- **To find weak spots.** Which drawings the network mixes up, which values it gets wrong, where it is sure for no good reason.
- **To compare two runs.** The same example, two answers side by side: which network is surer, and which is right.

## How to use it

1. Train a network. The Try it box appears under the results ([Training curves and results](result/curves)).
2. Give an example: the subsections below say how.
3. Read the answer. The "Guess: …" line names the class and how sure the network is, in per cent. Below it are bars: each class's probability in per cent, with the three likeliest highlighted.
4. A network that predicts a number answers with a line such as "The network predicts: price ≈ …", in the target's units.
5. A note sometimes appears under the answer: what was done to your example before the network got it.

### Draw or upload a picture

The canvas is black and the brush white. Draw, and let go of the mouse button: the network answers by itself, with nothing to press. Clear starts again. Upload a picture takes a photo or a drawing from your computer.

The "What the network sees" box shows the picture as it reached the network. If the answer looks odd, look there first.

- **MNIST** (the MNIST dataset and an Input of [1, 28, 28]). The drawing is made like the MNIST digits: white on black (a light background is turned around), the digit cut out by its strokes, fitted into 20 × 20 and centred. The note reads "drawn digit made like MNIST's: white on black, 20×20, centred" ([MNIST](data/mnist)).
- **Other pictures.** The picture is shrunk or enlarged to the Input's size, and its channels are fitted: a colour one turns grey for a grey Input, a grey one is repeated in three channels for a colour Input. The note reads "picture resized to the Input's …".

### The row for Guess (row) {#row}

When the Input is not a picture, a field for a row and a Guess button stand in place of the canvas. Enter sends the row too.

**A row of numbers.** The caption reads "A row of … numbers". Separate the numbers with commas, spaces or semicolons, and the decimals with a point: `0.5, -1.2, 3`. A comma always separates numbers, so `0,5` is two numbers, 0 and 5. You need as many numbers as the Input holds: 4 for an Input of [4], 6 (2 · 3) for an Input of [2, 3].

**A row of your table.** The caption lists the input columns: "One value per input column, as in the table, separated by ";": …". Type the values as the table holds them: the words of categories, dates, numbers. An empty value is filled in the same way as in training. The field suggests the first training row in advance, which is a handy place to start. The note under the answer reads "your values, made into the network's … features the way training made them".

### Compare with (compare) {#compare}

The Compare with list holds the other runs trained on this page. Each shows its number and its accuracy on new data, such as "Run 2 · 91.5 %" (R² for a network that predicts a number).

Pick a run, and the same example goes to both networks. Their answers stand in two columns: "This run" and the one you picked. With only one run, the list says "no other run".

## Limits

- **It needs the version with a server.** In [the online version](start/static-site) the network trains in [Google Colab](train/colab), and the editor has no Try it box.
- **Only networks that pick a class or predict a number.** Networks on [text](data/text) and [tokens](data/tokens) have a "Write with your model" box instead. Networks that draw have "Draw with your model". [Candles](data/candles) have a "Show on the candle chart" button.
- **The network has no "I don't know".** The probabilities always add up to 100 %, and one class is always the likeliest, even for an example nothing like the training data.
- **The caption of a row of numbers** counts only the first number of the Input's shape. For an Input of [2, 3] it says "A row of 2 numbers", while the network expects 6. For an Input with several dimensions, multiply all the numbers of its shape.
- **An uploaded picture** is shrunk to 128 points along its longer side before it is sent. The server takes pictures of at most 512 points a side.
- **A category in a table row** must be one the training table had. An unknown value is an error that lists the known ones.
- **You can compare with the last five runs.** The page remembers the last six, the current one included, and a reload starts the list afresh. Runs on text and tokens are left out of the list.
- **The second column appears only if the second run can read the same example.** A run with a different Input simply has none.
- **The server keeps the weights of the last 30 runs.** If a run's weights are already gone, you get an error: train again, or load the saved .pt file ([Load weights](train/load-weights)).

## How it works

1. **The run is remembered.** When training ends, the page remembers its number, a copy of the graph the network trained as, and where its weights are on the server. That is why Try it answers with the trained network even while you change the graph on the canvas.
2. **The example goes to the server.** For a grey Input, the 280 × 280 drawing is shrunk four times: each 4 × 4 block becomes one point, giving 70 × 70. For a colour Input, all three channels are sent. A row goes as numbers, a table row as its values in text.
3. **The server prepares the input.** For MNIST, the MNIST look. For another picture, the Input's size and channels and a brightness from 0 to 1. For a table row, the same features as in training: the filling of gaps, the scaling and the flags come from the run, not from the table as it is now.
4. **The network answers** in evaluation mode, with Dropout off. Its outputs become probabilities:

```python
probs = softmax(scores)                  # the network's outputs → probabilities adding up to 1
answer = max(range(len(probs)), key=lambda i: probs[i])
top3 = sorted(range(len(probs)), key=lambda i: -probs[i])[:3]
```

With at most 12 classes, every bar is shown; otherwise the 10 likeliest. A network that predicts a number learned a target brought to a mean of 0 and a spread of 1. Its answer is turned back into the target's units: multiplied by the spread, plus the mean, both of the training rows.

## Examples

### Simple example: a row of numbers on blobs {#example-simple}

A single [Linear](layer/Linear) on [Gaussian blobs](data/blobs) with four numbers in a row.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [4]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc"], ["fc", "out"]],
  "train": {"dataset": "blobs", "epochs": 5, "samples": 1000},
  "expect": {"params": 15, "out": [3]}
}
```

That is 15 parameters: 4 · 3 weights and 3 biases. After training, type `0.5, -1.2, 3, 0` in the field and press Guess. Then type `100, 100, 100, 100`: no blob has a point like that. The network still names a class: see how sure it is.

### Advanced example: a drawing and two runs on MNIST {#example-advanced}

A small convolutional network for [MNIST](data/mnist): a [Conv2d](layer/Conv2d) with a 5 × 5 kernel looks for strokes, and a [MaxPool2d](layer/MaxPool2d) halves the map.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "c1", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 5, "stride": 1, "padding": 2}},
    {"id": "a1", "type": "ReLU", "params": {}},
    {"id": "p1", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2, "padding": 0}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "c1"], ["c1", "a1"], ["a1", "p1"], ["p1", "flat"], ["flat", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "epochs": 3, "lr": 0.001, "samples": 5000},
  "expect": {"params": 31786, "out": [10], "shapes": {"c1": [16, 28, 28], "p1": [16, 14, 14], "flat": [3136]}}
}
```

That is 31,786 parameters: 416 in the convolution and 3,136 · 10 + 10 = 31,370 in the Linear.

1. First train the simple network from [the MNIST page](data/mnist) (a Flatten and one Linear). That will be "Run 1".
2. Open this example and train it. That is "Run 2".
3. Draw a digit, say a 7, and pick the first run in Compare with.
4. Draw a digit badly: small, crooked, in a corner. Compare how sure the two networks are, and look at "What the network sees".

A digit the network got wrong can be taken apart further: in Inside the model → Activations, the My drawing button shows what the convolutions responded to in it ([Inside the model](result/inside)).
