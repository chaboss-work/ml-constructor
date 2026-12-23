---
id: grow/overview
title: Growing networks
summary: Networks whose size is not set in advance: their nodes grow from the data itself by rules in plain sight — in the Growing network window, or as a GrowingNet layer inside a graph.
group: grow
order: 10
keywords: growing network, GNG, SOINN, ESOINN, genetic algorithm, evolution, clusters, prototypes, quantization, unsupervised learning, GrowingNet
---

## What it is

In an ordinary neural network you set the size: how many layers, and how many numbers each one gives out. Training only finds the weights; the network itself does not grow.

A growing network works differently. It is made of **nodes** and **edges**. A node is a point in the same space as the data: if a row of data is two numbers, a node is two numbers too; if a row is a picture of 784 pixels, a node is 784 numbers. A node serves as a **prototype**: a sample that stands in for the rows that look like it. Edges join nodes that lie next to each other on the data.

The network starts from a pair of nodes and grows by itself: it decides where to put a new node, which edges to draw and which nodes to drop as noise. How it decides is set by its **growth rules**. They are not hidden: each one is shown in the window, you can change it, and after a growth the window tells you what that rule did.

## Why you need it

- **To find groups in the data without knowing how many there are.** A group of nodes joined by edges is a **cluster**: a group of similar rows. SOINN and ESOINN decide by themselves how many clusters the data has.
- **To follow the shape of the data.** GNG lays its nodes along a ring, a spiral or two curved "moons", holes and bends included, and never puts them in empty space.
- **To tell noise from data.** SOINN and ESOINN remove lonely nodes that are rarely needed, so stray points do not turn into clusters.
- **To boil the data down to prototypes.** Instead of thousands of rows you keep dozens of nodes, and every row is replaced by its nearest node. This is called **quantization**.
- **To classify by the nearest prototype.** If the rows have labels (say, which digit a picture shows), every node takes the label most of its rows carry, and a new row gets the label of its nearest node.

A growing network learns **without a teacher**: it has no loss function and no gradient; its nodes simply move towards the data. So if you have labels and want the best answer you can get, an ordinary network trained by gradient descent (made of [Linear](layer/Linear) and [ReLU](layer/ReLU), say) is usually more accurate. The two ideas can be combined: the [GrowingNet](layer/GrowingNet) layer puts a growing network inside an ordinary one.

## How to use it

Growing networks live in two places in the editor.

### The Growing network window {#window}

The **Growing network** button on the right of the top bar opens a window where one network grows before your eyes:

1. Pick an algorithm or a set of ready settings.
2. Pick the data: a 2D shape, or the rows of your project.
3. Change the growth rules and the limits if you like.
4. Press **Grow**. Nodes and edges appear over the data's points, with the numbers and charts beside them.
5. Replay the growth snapshot by snapshot with the slider and the Play button.
6. Keep the network in the project, or take it away as Python.

Every field of the window is described in [The Growing network window](window/growing).

### The GrowingNet layer in a graph {#layer}

The palette's "Growing networks" family holds the [Growing network (GrowingNet)](layer/GrowingNet) layer. It grows while the graph trains. Its input is a vector: a row's features, or the output of another layer such as an encoder. Its output is what you choose: an assignment to the nodes, the distances to the nearest nodes, the winner's prototype, a cluster. Inside a graph you can use GNG, SOINN and ESOINN; the genetic algorithm works in the window only.

### Which algorithm to pick {#choose}

| Algorithm | How it grows | Good for | How many nodes it grows |
|---|---|---|---|
| [GNG](grow/gng) | every λ steps it puts a node where the most error has piled up | following the shape of the data, quantization | up to "At most nodes", or until the steps run out |
| [SOINN](grow/soinn) | a row far from everything the network knows becomes a node | finding clusters through noise | as many as the data needs; noise is removed |
| [ESOINN](grow/esoinn) | like SOINN, plus node density and subclasses | clusters whose edges touch | as SOINN |
| [Genetic algorithm](grow/ga) | picks the best sets of nodes, generation after generation | a balance between quality and the number of nodes | as many as the "Cost of a node" pays for |

Each algorithm's rules are in its own section. The limits of growth and the stop rules are shared by all of them: [Limits and stop rules](grow/limits).

## Limits

- **The window is in the full version only.** The network grows on the server, so the [site without a server](start/static-site) has no Growing network button. There you can still put a GrowingNet layer on the canvas and check it like any other layer.
- **A network from the window lives apart from the graph.** You can keep it with the project and export it as Python, but you cannot insert it into the graph as a layer. In a graph, the GrowingNet layer grows by itself while the graph trains.
- **The data is rows of numbers.** A growth needs at least 10 rows. The window takes no more than 10,000 rows: from a larger set it draws 10,000 at random and says so. A row holds at most 4,096 numbers. Free-text and picture columns of your table cannot be grown on.
- **Inside a graph** you get GNG, SOINN and ESOINN only, at most 512 nodes, and a vector as the input.
- **Distances count every number of a row at once.** A feature measured in large numbers outweighs the rest. That is why the project's rows are standardized by default, pictures excepted: see [Standardize the features](window/growing#standardize).
- **It grows on the CPU, one row at a time.** A growth in the window is capped by the "Time limit": 20 seconds by default, 120 at most.

## How it works

### The order of growth {#scheme}

GNG, SOINN and ESOINN learn **online**, one row per step:

1. The network starts with two nodes placed on two random rows of the data.
2. Each step takes a random row x. Rows are drawn with replacement: the same row can come many times.
3. It finds the **winner**, the node nearest to x, and the second nearest. The distance is the usual (Euclidean) one: the square root of the sum of squared differences over every number of the row.
4. The algorithm's rules decide whether x becomes a new node, how far the winner and its neighbours move towards x, and whether to join the winner and the second node by an edge.
5. Every edge has an **age**. When a node wins, the age of its edges goes up by 1, and the edge between the winner and the second node is reset to 0. An edge that grows too old dies. So edges only last between nodes that are together nearest to the same rows.
6. Every λ steps comes a **period**: GNG inserts a node, SOINN and ESOINN remove noise, and ESOINN also marks its subclasses.
7. The limits are checked before every node and every new edge goes in; the stop rules are checked as the growth goes.

The [genetic algorithm](grow/ga) grows not one network but a whole population of node sets, and keeps the best of each generation.

### What is measured {#measures}

- **The quantization error** is the mean distance from a row of the data to its nearest node. The smaller it is, the more closely the nodes cover the data. It is always measured on the same sample: up to 2,000 rows, fewer for long rows, so that the sample holds at most a million numbers.
- **Clusters** are groups of nodes you can walk between along the edges (connected components).
- **Node labels.** A node's label is the one most of the rows it is nearest to carry, counted on a sample of up to 5,000 rows. A node that is nearest to no labelled row stays unlabelled.
- **Accuracy** is the share of held-out rows whose nearest labelled node gives the right label. The network never sees the held-out rows while it grows.

> Quantization error = (1/M) · Σ ‖xᵢ − w(xᵢ)‖, where w(xᵢ) is the node nearest to row xᵢ and M is the number of rows in the sample.

### Repeatability {#repeat}

Every random choice — the starting nodes, the order of the rows, the mutations — comes from a generator with a given **seed**. The same data, settings and seed grow the same network, node for node. The Python export holds the very same growing code (`growing_core.py`, NumPy only), so it grows the same network outside the editor too. The one exception is the "Time limit": when the clock runs out depends on the computer's speed.

### Inside a graph {#in-graph}

The GrowingNet layer grows with the same code, but its rows come in batches while the graph trains. Every row of a batch is one step of growth, the first two rows become the first nodes, and every λ rows comes the algorithm's period. No gradient flows through the growth. The nodes and edges live in the model's buffers and are saved with the weights. More in [GrowingNet](layer/GrowingNet).

## Examples

### Simple example: a ring covered with nodes {#example-simple}

Open the Growing network window. It opens with the ready settings "GNG covers a ring": 1,500 points on a ring, the GNG algorithm, 20,000 steps, at most 60 nodes. Press **Grow**.

At first the ring has two nodes with an edge between them. Every 100 steps GNG inserts a new node where the rows are furthest from the nodes, and the nodes spread along the ring. By step 5,800 there are 60 of them, and the next insertion hits the limit. The "Limits reached" list then says "The node limit (60) was reached at step 5,900; insertions skipped: 142". From then on the nodes only settle. In the end 60 nodes lie in a chain along the ring, none sits in the hole in the middle, and the whole chain is one cluster.

Move the slider back to the start and press Play: the growth replays snapshot by snapshot, and the marker on the charts shows how the quantization error fell.

### Advanced example: a growing network between an encoder and a classifier {#example-advanced}

This is the "Encoder + growing network" graph from the [architecture library](canvas/palette#architectures). A small convolutional network turns a picture of a digit into 32 numbers. A GrowingNet layer (GNG, at most 64 nodes, output "The winner's prototype") grows prototypes among these vectors and puts the nearest prototype in place of each vector. A [Linear](layer/Linear) layer names the digit from the prototype. Everything trains together on MNIST: the gradient flows straight through the prototype back to the convolutions, while the growing network grows on the encoder's vectors, which change as training goes.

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
    {"id": "enc", "type": "Linear", "params": {"out_features": 32}},
    {"id": "grow", "type": "GrowingNet", "params": {"algorithm": "gng", "max_nodes": 64, "output": "prototype", "schedule": "joint"}},
    {"id": "head", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "conv1"], ["conv1", "act1"], ["act1", "pool1"], ["pool1", "conv2"], ["conv2", "act2"], ["act2", "pool2"], ["pool2", "flat"], ["flat", "enc"], ["enc", "grow"], ["grow", "head"], ["head", "out"]],
  "train": {"dataset": "mnist", "epochs": 4, "lr": 0.003, "batch_size": 64, "samples": 4000, "seed": 0},
  "expect": {"params": 55338, "out": [10], "shapes": {"pool2": [32, 7, 7], "enc": [32], "grow": [32]}}
}
```

It has 55,338 parameters: 160 and 4,640 in the convolutions, 1,568 · 32 + 32 = 50,208 in `enc`, 32 · 10 + 10 = 330 in `head`. The growing network has no trainable weights: its nodes and edges live in buffers. After training, the layer's inspector tells what grew — how many nodes, edges and clusters, and what the rules did. When it was checked during development, this graph named 93.3 % of the digits it had never seen correctly after 4 epochs on the CPU; with the output "Soft assignment" instead of the prototype, only 23–37 %.
