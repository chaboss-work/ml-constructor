---
id: layer/GrowingNet
title: Growing network — a layer that grows from the data
summary: A growing network (GNG, SOINN or ESOINN) inside the graph: while the graph trains, its nodes grow from the vectors that reach it, and it gives out an assignment to nodes, distances, a prototype or a cluster.
group: layer/growing
order: 10
keywords: growing network, GrowingNet, GNG, growing neural gas, SOINN, ESOINN, prototypes, clusters, RBF, quantization, vector quantization, растущая сеть
---

## What it is

A growing network is a layer whose size you do not set in advance. It is made of nodes. A node is a point in the same space as the input vector: if 32 numbers come in, a node is 32 numbers too. A node serves as a prototype, that is, a model that the inputs close to it resemble. Nodes that lie near each other on the data are joined by edges, and a group of nodes joined by edges is a cluster.

While the graph trains, the layer grows: every vector that reaches it is one growth step. The algorithm's rules (GNG, SOINN or ESOINN) decide where to put a new node, where to move the old ones and which edges to draw or remove. The gradient takes no part in growth. The gradient shows how to move the weights so that the error goes down. But nodes are not weights; they are buffers: numbers kept together with the weights that the optimizer does not touch.

The layer answers with the output you choose: how much the input resembles each node, the distances to the nearest nodes, the nearest node itself in place of the input, or the number of its cluster. What growing networks are and how they differ from ordinary ones is told in [Growing networks](grow/overview).

## Why you need it

- **Prototypes for a classifier (an RBF network).** The nodes spread over the data by themselves, and the next [Linear](layer/Linear) learns from how close the input is to each node. This way even a linear layer copes with a curved boundary between classes, such as the one between the rings of the [shells](data/shells) dataset.
- **Quantizing an encoder's features.** Quantizing means replacing a value with the nearest one from a small set of models. The output "The winner's prototype" replaces the encoder's vector with the nearest node, so what goes on is one of a few "model" vectors.
- **Clusters whose number is not set in advance.** SOINN and ESOINN decide by themselves how many groups the data holds, and the output "The winner's cluster" tells which one the input fell into.
- **How familiar an input is to the network.** The output "Distances to the nearest" shows whether the input is far from the nodes. Large distances mean the input does not look like what the network grew on.

When you do not need it:

- You have labels and want the best answer from a classifier. An ordinary network of [Linear](layer/Linear) and [ReLU](layer/ReLU) trained by gradient is usually simpler and more accurate.
- You want to watch a network grow, grow one on your own data apart from the graph, or try the genetic algorithm. That is what the [Growing network window](grow/overview#window) is for.
- The network learns to reconstruct its input or to draw (diffusion). In such training the layer does not grow; see "Limits".

## How to use it

1. Find **Growing network** in the palette, in the "Growing networks" family, or type its name into the search box.
2. Draw a connection into it from an Input or from a layer that gives a feature vector, for example an encoder. The ["auto" connection](edge/auto) unrolls a picture or a sequence into a vector by itself, like [Flatten](layer/Flatten).
3. Choose the algorithm, the output and the training order. Change the growth rules if you need to.
4. Connect the output to the next layer, for example a [Linear](layer/Linear).
5. Press **Build**. The right panel shows the shapes. The layer has 0 parameters.
6. Train the graph: with the "Train" button or [in Google Colab](train/colab). After training, the layer's inspector gets a "What it grew" block: "Nodes: …, edges: …, clusters: …; rows it grew on: …", what the rules did and which limits were reached. Before training it says: "It grows while the graph trains…".

### Algorithm (algorithm) {#algorithm}

By which rules the network grows. The default is "Growing neural gas (GNG)".

- **[GNG](grow/gng)** puts a new node every λ rows where the error has piled up the most, and grows until it hits "At most nodes". It covers the shape of the data well. A good fit for prototypes and quantization.
- **[SOINN](grow/soinn)** turns an input that is far from everything the network knows into a new node, and every λ rows removes noise. It decides by itself how many nodes it needs.
- **[ESOINN](grow/esoinn)** is SOINN that also tracks the density of its nodes and cuts the edges between dense clumps ("subclasses"). It separates clusters whose edges touch.

There is no genetic algorithm here. It grows a whole population of node sets at once and scores them every generation on a sample of all the data's rows. In a graph, though, rows arrive in batches (portions of a few examples) and change while the layers in front of the growing network learn. So the [genetic algorithm](grow/ga) works only in the Growing network window. If a project file gives the layer another algorithm, the build stops: "it grows with GNG, SOINN or ESOINN inside the graph, not 'ga' (the genetic algorithm grows in the Growing network window)".

When you change the algorithm, the editor clears the growth rules: another algorithm has other rules.

### At most nodes (max_nodes) {#max_nodes}

The limit on the number of nodes. 32 by default, from 2 to 512.

- Once there are that many nodes, further insertions are skipped. After training, the inspector says the node limit was reached and how many insertions were skipped.
- It is also the size of the output for "Soft assignment", "One-hot winner", "RBF units" and "The winner's cluster": one number for every possible node. The place of a node that has not grown yet is always 0.
- More nodes mean finer prototypes, but a longer output and more weights in the next layer.

### Output (output) {#output}

What the layer passes on. The default is "Soft assignment". The winner is the node nearest to the input; the distance is the ordinary Euclidean one (the square root of the sum of squared differences).

| Output | Shape | What it is | Gradient to the layers in front |
|---|---|---|---|
| Soft assignment (`soft`) | (max_nodes) | how close the input is to each node; the shares add up to 1 | flows |
| One-hot winner (`onehot`) | (max_nodes) | 1 for the nearest node, 0 for the rest | does not flow |
| RBF units (`rbf`) | (max_nodes) | a "bell" for each node: 1 at the node itself and less with distance | flows |
| Distances to the nearest (`distances`) | (k) | the distances to the k nearest nodes, in increasing order | flows |
| The winner's prototype (`prototype`) | as the input | the nearest node in place of the input | flows straight through |
| The winner's cluster (`cluster`) | (max_nodes) | 1 at the number of the nearest node's cluster | does not flow |
| The winner's number (`winner`) | (1) | the nearest node's number, as one number | does not flow |

- "Distances to the nearest" tell how close the input is to the network, not to which node.
- If the output lets no gradient through and there are learning layers in front of this one, the diagnosis warns: "No gradient flows back through the output «…» of growing network “…”: the layers before it (…) learn nothing from the loss". It offers "Make its output a soft assignment" or "Give the winner's prototype (the gradient goes straight through)".

### Nearest nodes (k) {#k}

How many distances the output "Distances to the nearest" gives. 4 by default, from 1 to 64. Other outputs do not use this setting. If there are fewer nodes than k, the last distance repeats to fill the length.

### Width (width) {#width}

How far each node "reaches" in the outputs "Soft assignment" and "RBF units". 1 by default, from 0.01 to 100. The width is measured in mean edge lengths: with width 1, a node clearly responds to inputs up to about the distance of a neighbouring node.

- Smaller: the output gets closer to a "one winner": only the nearest node responds noticeably.
- Larger: many nodes respond at once, and the output gets smoother.
- Other outputs do not use this setting.

### Training order (schedule) {#schedule}

How growth goes together with the gradient steps. The default is "Grow and learn together".

- **Grow and learn together** (`joint`): every batch is both a growth step and a gradient step. It suits an encoder in front of the layer that learns along with it: the nodes follow its changing vectors.
- **Grow first, then learn** (`grow_first`): for the first "Growth epochs" epochs the layer only grows, with no gradient steps. Then growth stops, the growing network freezes, and the gradient steps run. It suits an input that no longer changes: the layer reads the data itself or an encoder trained before.
- **Take turns** (`alternate`): an epoch of growth, an epoch of gradient steps, and so on. The first, third and fifth epochs grow; the second, fourth and sixth learn.

In a growth-only epoch the batches still go through the whole network: the loss is computed and goes onto the curve, but the weights do not change. If the graph has several growing networks, gradient steps run only in the epochs all of them allow.

### Growth epochs (grow_epochs) {#grow_epochs}

How many first epochs the layer only grows when the order "Grow first, then learn" is chosen. 1 by default, from 1 to 1,000. The other orders do not use it.

If there are at least as many growth epochs as [training epochs](train/epochs), nothing is left for the gradient steps. The diagnosis warns: "Growing network “…” grows for its first … epochs, and training has …: no epoch is left for the gradient steps". It offers "Give growth … of the … epochs" (a third of the training epochs, but at least one) or "Grow and learn together".

### Growth rules (rules) {#rules}

The numbers that tune the algorithm's rules. In the inspector, under this field, the rules of the chosen algorithm are listed: a symbol, a name and a number. Each rule has its own "?" button that leads to the algorithm's section. A rule you have not changed keeps its starting value. The field itself brings a number outside the allowed range back into it. If such a number comes from a project file, the check stops the build, for example: "growing network “grow”: Winner's step must be from 0 to 1, not 1.5", with the fix "Set “Winner's step” to 0.2 (the default)".

| Algorithm | Rule | Starting value | Range |
|---|---|---|---|
| GNG | λ "Insert every" (`lam`) | 100 | 1–100,000 |
| GNG | ε_b "Winner's step" (`eps_b`) | 0.2 | 0–1 |
| GNG | ε_n "Neighbours' step" (`eps_n`) | 0.006 | 0–1 |
| GNG | a_max "Edge lifetime" (`max_age`) | 50 | 1–100,000 |
| GNG | α "Error cut on insertion" (`alpha`) | 0.5 | 0–1 |
| GNG | β "Error decay" (`beta`) | 0.0005 | 0–1 |
| SOINN | λ "Clean-up every" (`lam`) | 100 | 1–100,000 |
| SOINN | a_max "Edge lifetime" (`max_age`) | 50 | 1–100,000 |
| SOINN | c "Noise bar" (`c`) | 1 | 0–100 |
| ESOINN | λ "Clean-up every" (`lam`) | 100 | 1–100,000 |
| ESOINN | a_max "Edge lifetime" (`max_age`) | 50 | 1–100,000 |
| ESOINN | c₁ "Noise bar, two neighbours" (`c1`) | 0.001 | 0–100 |
| ESOINN | c₂ "Noise bar, one neighbour" (`c2`) | 1 | 0–100 |
| ESOINN | k "Density contrast" (`k`) | 1 | 0–100 |

What each rule does is described in detail in the sections [GNG](grow/gng), [SOINN](grow/soinn) and [ESOINN](grow/esoinn). Inside a graph, λ matters most: GNG inserts one node per λ rows. If few rows pass through the layer during the growth epochs, the network will not grow up to "At most nodes". Then lower λ or give it more growth epochs.

## Limits

- **The input is a vector.** The "auto" connection unrolls a picture or a sequence into a vector by itself.
- **Only GNG, SOINN and ESOINN, at most 512 nodes.**
- **Two limits of the growing code cannot be changed from the layer.** At most 1,000 edges: beyond that no new edges are drawn, and GNG stops inserting nodes. The nodes take at most 64 MB, 8 bytes per number: if the input holds more than 16,384 numbers, 512 nodes no longer fit. The other [limits of the window](grow/limits) — the number of steps, the node budget, the minimum distance, the target error, stopping without growth, the time — do not apply inside a graph: the layer grows as long as the growth epochs last.
- **It grows only while a classifier or a regression trains.** If the network learns to reconstruct its input or to draw, the layer does not grow and answers zeros. Training warns: "A growing network grows while a classifier or a regression trains; this network generates pictures, so its growing network did not grow and answers 0."
- **Before training the layer is empty.** "Run once" takes the starting weights and does not grow the network, so the layer answers zeros. It grows only on the training rows; not while it is checked on the held-out rows.
- **Node numbers change while the network grows.** When a node is removed (left with no edges, or as noise), the last node takes its place, and the clusters are numbered anew. So the places in the outputs "Soft assignment", "One-hot winner", "RBF units", "The winner's cluster" and "The winner's number" may get shuffled during growth. After growth they no longer change.
- **Growth runs on the processor, row by row,** even if the graph trains on a graphics card. Every row of the batch is turned into NumPy (a number library for Python) and goes through one growth step. With wide inputs and large batches this is noticeably slower than an ordinary layer.
- **There are no learnable parameters,** and the layer adds nothing to the training limit of 25 million parameters.

## How it works

**What the layer keeps.** Let K be "At most nodes" and D the input's length. The layer keeps buffers: the nodes' coordinates (K, D), marks for which places are taken, each node's cluster number, an edge table (K, K) and the scale u — the mean edge length. The buffers are saved together with the weights: in [checkpoints](train/checkpoints), in the weights file and on early stopping, when the best epoch's weights come back. After [loading weights](train/load-weights), growth goes on from the loaded network.

**Growth.** In a growth epoch, every row of a training batch is one step of the algorithm. Rows are taken as they are, without gradient. They are grown by the same code as in the Growing network window:

1. The first two rows become the first two nodes.
2. For every next row x, the winner and the second nearest node are found.
3. The algorithm's rules move the nodes and edges. GNG moves the winner the share ε_b of the way towards x and its neighbours the share ε_n, renews the edge "winner — second" and adds to the winner's error. SOINN and ESOINN make x a new node if it lies beyond the threshold of the winner or of the second node, and otherwise move the winner 1/(its number of wins) of the way.
4. Edges age, and the ones too old die.
5. Every λ rows comes a period: GNG inserts a node halfway between the node with the largest error and its neighbour with the largest error, SOINN removes noise, ESOINN marks the subclasses and removes noise.
6. After every batch the network is copied into the buffers: the clusters are the groups of nodes joined by edges, and u is the mean edge length. Without edges, u is the mean distance of the nodes from their centre, and with a single node it is 1.

When growth stops — after the last growth epoch in a row and at the end of training — the algorithm does its last clean-up. SOINN repeats noise removal while it still finds something, at most five times; ESOINN first marks the subclasses once more; GNG has no clean-up.

**Output.** For every grown node j, the squared distance to the input is computed. Nodes not grown yet count as infinitely far.

> d_j² = ‖x − w_j‖², and the winner is the node with the smallest d_j.

> Soft assignment: s_j = exp(−d_j² / (width · u²)) / Σ_i exp(−d_i² / (width · u²)).

> RBF units: r_j = exp(−d_j² / (2 · width² · u²)), and 0 for nodes not grown yet.

The other outputs are simpler: "Distances to the nearest" are the k smallest d_j, "The winner's prototype" is the winner's coordinates, "One-hot winner" and "The winner's cluster" are 1 at the place of the winner or of its cluster, and "The winner's number" is the winner's number as one number.

**Gradient.** Through "Soft assignment", "RBF units" and "Distances to the nearest" the gradient reaches the input through the distances d_j. The gradient does not move the nodes themselves; only the growth rules do. "The winner's prototype" lets the gradient straight through: the winner's coordinates go forward, while backwards the gradient reaches the input as if the layer were not there. No gradient goes through "One-hot winner", "The winner's cluster" and "The winner's number": picking the nearest node has no smooth derivative.

**Shapes.** Input (D) → output (K) for "Soft assignment", "One-hot winner", "RBF units" and "The winner's cluster"; (k) for "Distances to the nearest"; (D) for "The winner's prototype"; (1) for "The winner's number".

**Parameters.** 0. The buffers do not count as parameters.

**What the editor does.**

- When building, it checks the algorithm, the output, the training order and the growth rules: the rules are names of the chosen algorithm's rules with numbers. An unknown rule stops the build: "its algorithm has no growth rule 'c'".
- It works out the output's shape by the table above.
- In the diagnosis it warns about an output with no gradient and about a "Grow first, then learn" order that lacks epochs.
- In the inspector it shows the chosen algorithm's rules with their ranges and, after training, the "What it grew" block.
- When exporting to PyTorch, the layer becomes the line `GrowingModule(D, algorithm=…, max_nodes=…, output=…, k=…, width=…, schedule=…, grow_epochs=…, rules=…, seed=…)`. The model file gets the whole growing code, the layer's class and a training loop in which every epoch first asks which growing networks grow. The file needs torch and NumPy.

```python
def read(self, x):                                      # x: (B, D)
    W = self.prototypes                                 # the nodes: (K, D)
    d2 = ((x * x).sum(1, keepdim=True) - 2 * x @ W.t() + (W * W).sum(1)[None, :]).clamp_min(0.0)
    far = d2.masked_fill(~self.alive[None, :], float("inf"))   # nodes not grown yet: infinitely far
    win = far.argmin(1)                                 # the winner
    u2 = float(self.scale) ** 2                         # the mean edge length, squared
    if self.output == "soft":
        return torch.softmax(-far / (self.width * u2), dim=1)
    if self.output == "prototype":                      # forward: the node; backward: the gradient straight through
        return x + (W[win] - x).detach()
    ...
```

## Examples

### Simple example: rings and RBF units {#example-simple}

The [shells](data/shells) dataset is points on three rings of radius 1, 2 and 3; a point's class is the number of its ring. A single Linear straight on the coordinates (x, y) cannot separate these rings: the boundary between them is a circle, not a line. Here the growing network grows on the points themselves for the first 3 of 10 epochs. The order "Grow first, then learn" fits, since the input is the data itself and does not change. The GNG nodes spread over the rings. Then the network freezes, and the Linear learns for 7 epochs from the RBF units: each node responds to the points near it.

The dataset has few rows, so λ "Insert every" in the growth rules is lowered from 100 to 30: a node is inserted every 30 rows, and the network has time to grow in three growth epochs.

```mlc-graph
{
  "nodes": [
    {"id": "xy", "type": "Input", "params": {"shape": [2]}},
    {"id": "grow", "type": "GrowingNet", "params": {"algorithm": "gng", "max_nodes": 32, "output": "rbf", "schedule": "grow_first", "grow_epochs": 3, "rules": {"lam": 30}}},
    {"id": "head", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["xy", "grow"], ["grow", "head"], ["head", "out"]],
  "train": {"dataset": "shells", "epochs": 10},
  "expect": {"params": 99, "out": [3], "shapes": {"grow": [32], "head": [3]}}
}
```

It has 99 learnable parameters, all of them in the Linear: 32 · 3 + 3. In the first three epochs the weights do not change; the loss curve only reflects growth. After training, open the inspector of the `grow` layer: the "What it grew" block shows how many nodes grew and how many rows went through growth. If there are fewer than 32 nodes, the places of the nodes not grown are 0 in the output. Then lower λ further or set more growth epochs. If the node limit was reached, the inspector says so too.

### Advanced example: an encoder, prototypes and a classifier {#example-advanced}

This is the "Encoder + growing network" graph from the [architecture library](canvas/palette#architectures). Two [convolutions](layer/Conv2d) with [ReLU](layer/ReLU) and [MaxPool2d](layer/MaxPool2d) turn a picture of an [MNIST](data/mnist) digit into a 32×7×7 feature map. [Flatten](layer/Flatten) and the Linear `enc` squeeze it into 32 numbers. The growing network grows up to 64 prototypes among these vectors and passes on the nearest one. The Linear `head` names the digit from the prototype.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "conv1", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "act1", "type": "ReLU", "params": {}},
    {"id": "pool1", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2}},
    {"id": "conv2", "type": "Conv2d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 1, "padding": 1}},
    {"id": "act2", "type": "ReLU", "params": {}},
    {"id": "pool2", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "enc", "type": "Linear", "params": {"out_features": 32, "bias": true}},
    {"id": "grow", "type": "GrowingNet", "params": {"algorithm": "gng", "max_nodes": 64, "output": "prototype", "schedule": "joint"}},
    {"id": "head", "type": "Linear", "params": {"out_features": 10, "bias": true}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv1"], ["conv1", "act1"], ["act1", "pool1"], ["pool1", "conv2"], ["conv2", "act2"], ["act2", "pool2"], ["pool2", "flat"], ["flat", "enc"], ["enc", "grow"], ["grow", "head"], ["head", "out"]],
  "train": {"dataset": "mnist", "epochs": 4, "lr": 0.003, "batch_size": 64, "samples": 4000, "seed": 0},
  "expect": {"params": 55338, "out": [10], "shapes": {"pool2": [32, 7, 7], "flat": [1568], "enc": [32], "grow": [32], "head": [10]}}
}
```

It has 55,338 parameters: 160 and 4,640 in the convolutions, 50,208 in `enc` and 330 in `head`, and none in the growing network. The order "Grow and learn together" fits because the encoder learns at the same time as the network grows, and its vectors keep changing: the nodes follow them. The output "The winner's prototype" lets the gradient straight through, so the convolutions and `enc` learn from the classifier's error.

Try changing the settings and see what the diagnosis says:

- Output "One-hot winner": a warning appears that no gradient flows through this output and the convolutions learn nothing. The editor offers to bring the prototype back or to use a soft assignment.
- Order "Grow first, then learn" with "Growth epochs" 4: all 4 training epochs go to growth. The diagnosis offers "Give growth 1 of the 4 epochs".
