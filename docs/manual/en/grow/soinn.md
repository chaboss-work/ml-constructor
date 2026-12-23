---
id: grow/soinn
title: SOINN
summary: SOINN learns on the fly with no set number of nodes: a row far from everything it knows becomes a node, lonely and rarely winning nodes are removed as noise, and the clusters are what stays connected.
group: grow
order: 30
keywords: SOINN, self-organizing incremental neural network, Shen, Hasegawa, clusters, noise, similarity threshold, online learning
---

## What it is

SOINN (Self-Organizing Incremental Neural Network) is Furao Shen and Osamu Hasegawa's algorithm from 2006. In the constructor it has a single layer. The network learns **online**, row by row, and decides by itself how many nodes it needs.

Its main rule: if a row is far from what the network already knows, the row itself becomes a node. "Far" means further than the **similarity threshold** of the nearest node or of the second nearest. Every node has a threshold of its own: the distance to its furthest neighbour along the edges or, for a node with no neighbours, the distance to the nearest other node. If the row is close, it does not become a node; it pulls the winner towards itself instead.

Every λ steps the network cleans out **noise**: it removes nodes with no edges and nodes with a single neighbour that rarely win. Whatever stays connected by edges makes the clusters.

## Why you need it

- **To find clusters without knowing how many there are**, even when part of the data is random noise.
- **To learn from a stream of data.** SOINN does not need to see every row in advance: it either keeps a new row as a node or uses it to refine the old nodes.
- **To tell noise from data.** Rare lonely points do not become clusters.

When not to use it: if you want to cover a shape evenly with a set number of nodes (quantization), [GNG](grow/gng) is handier — SOINN's node count saws up and down, rising between clean-ups and falling at each of them. If the edges of two clusters touch, SOINN joins them by edges into one cluster; try [ESOINN](grow/esoinn), which looks at density.

## How to use it

1. Open the [Growing network window](window/growing) with its button in the top bar.
2. Under "Algorithm" pick SOINN, or the ready settings "SOINN finds the clusters through noise".
3. For SOINN the window sets the limits to 10,000 steps and at most 300 nodes: SOINN makes a node of every far-off row, so it needs room.
4. Press **Grow** and watch the number of clusters and the "Nodes and edges" chart.

The rule fields work as for the other algorithms: a symbol, a label, a field and a hint; a value out of range is brought back into range, and after a growth a line under the rule tells what it did.

### Clean-up every (λ, lam) {#lam}

Every λ steps the nodes that look like noise are removed: lonely ones (with no edges) and those with one neighbour and few wins. 100 by default, a whole number from 1 to 100,000.

- Smaller: cleaner more often, so noise goes sooner. But freshly made nodes that have not got their edges yet go with it.
- Larger: noise lives longer, and between clean-ups the nodes can become very many.
- λ is also the length of the period for the ["Node budget"](grow/limits#budget) limit.
- After a growth, under the rule: "Nodes removed as noise: N".

### Edge lifetime (a_max, max_age) {#max_age}

An edge not confirmed for this many wins of its node dies. 50 by default, a whole number from 1 to 100,000.

- Smaller: clusters part more easily — thin bridges between them break.
- Larger: stray edges through the noise hold on as well, and clusters may merge.
- Unlike in GNG, a node left with no edges is not removed at once, but at the next clean-up.
- After a growth: "Edges that grew too old and died: N".

### Noise bar (c) {#c}

A node with a single neighbour is removed as noise if it wins less often than c means: if its win count is below c × (the mean win count over all nodes). 1 by default, from 0 to 100.

- At c = 1 a one-neighbour "tail" node stays only if it wins at least as often as the average node.
- Larger: more nodes go as noise, the edges of real clusters included.
- At c = 0 one-neighbour nodes are never removed; only the lonely ones go.
- After a growth: "Nodes removed as noise: N".

## Limits

- **Ranges.** λ and a_max are whole numbers from 1 to 100,000; c goes from 0 to 100.
- **A refused node does not waste its row.** If a row should become a node but a limit says no ("At most nodes", "Memory", "Node budget", "Minimum distance"), the row teaches the winner, like a nearby row. The refusal is counted and told.
- **The node count swings.** Before a clean-up there are many nodes: every far-off row became one. After it there are fewer. The "At most nodes" limit caps the peaks of this saw.
- **A clean-up never takes the network below two nodes.**
- **Touching clusters merge.** If there is no empty gap between two clouds, edges will be found between them.
- **Labels and accuracy** appear only when the data has parts or classes.

## How it works

**The start.** Two nodes are placed on two random rows of the data. In a [GrowingNet](layer/GrowingNet#algorithm) layer inside a graph, the first two nodes are the first two rows.

**One step** with a random row x:

1. Find the winner s₁ and the second nearest node s₂, and work out their similarity thresholds T(s₁) and T(s₂).
2. If x is further than the threshold of at least one of them, x becomes a new node (if the limits allow). The new node has no edges yet. The step is over.
3. Otherwise:
   - every edge of s₁ gets 1 older;
   - the edge s₁–s₂ is made, or its age is reset to 0;
   - s₁'s win count goes up by 1;
   - the winner and its neighbours move towards x — the less, the more often the winner has already won;
   - the edges of s₁ older than a_max are removed.

> Threshold: T(i) = the largest distance from node i to its neighbours; with no neighbours, the smallest distance from i to another node.

> Move: m(s₁) ← m(s₁) + 1; w(s₁) ← w(s₁) + (1 / m(s₁)) · (x − w(s₁)); for every neighbour n: w(n) ← w(n) + (1 / (100 · m(s₁))) · (x − w(n)).

The step 1 / m(s₁) makes a node the mean of all the rows it has won: the first row it wins moves it all the way, the second half the way, the third a third. So there is no winner's step to set, as in GNG: nodes that win often settle down by themselves.

**Every λ steps, a clean-up.** The mean win count m̄ over all nodes is worked out. Nodes with no neighbours are removed, and so are nodes with exactly one neighbour whose m(i) < c · m̄.

**At the end of the growth** the clean-up is repeated while a pass still removes something, at most five times.

**What is counted for the report.** Rows that became nodes (`insert_new`), new edges and edges that died, nodes removed as noise (`noise_removed`), the mean step of the winner and of a neighbour. A node's circle is as large as its number of wins. The clusters are the connected parts of the network.

## Examples

### Simple example: four clusters through noise {#example-simple}

Pick the ready settings "SOINN finds the clusters through noise": the "Clusters" shape, 1,000 points in four clouds, 10 % of the points replaced by even noise; 10,000 steps, at most 300 nodes. Press Grow.

- Early in the growth, nodes appear both in the clouds and in the noise: every far-off point becomes a node.
- Every 100 steps a clean-up removes the loners, and the node count on the "Nodes and edges" chart saws up and down.
- By the end, four clusters are left — one per cloud. The nodes take their clouds' labels, and the nearest node names the held-out points of the clouds correctly: that is how the automatic tests check this growth, on seeds 0 to 3.
- Switch "Colour" to "Label": the nodes and the points take their clouds' colours, while the noise points keep a colour of their own — they have no label.

### Advanced example: groups in your own table {#example-advanced}

Say the project's data is [your own table](data/custom) with number columns — flower measurements, for instance: the length and width of the petal and of the sepal, plus a column with the flower's species. The question: how many groups are there in the measurements, without being told the species?

1. Open Growing network and choose "The project's data". For a table, "Standardize the features" is on by default: every column is brought to one scale, otherwise the column with the largest numbers would decide everything.
2. Under "Inputs and target" press "Choose", tick the four measurement columns as inputs, and pick "No target" for the target.
3. Algorithm SOINN, Grow. "Clusters" is how many groups the network found. Rows of four numbers are drawn in the plane they spread most in.
4. If you get many small scraps, raise the "Noise bar" c: rarely winning tails will go. If clearly different groups merged, lower the "Edge lifetime".
5. Now make the species column the target and switch on "Label the nodes". "Colour: Label" shows whether the groups found match the real species, and "Accuracy" how well the nearest node guesses the species.
6. The **Python** button downloads a file that needs only NumPy. Its `classify(rows)` function gives, for every new row, the class number of the nearest labelled node (the class names are in the same file's `CLASSES` list) or, with no target, the cluster number of the nearest node. Give it rows in the same numbers the network grew on: the input columns in the table's order. If you did not change these columns' scale in the [data window](window/data), these are simply the measurements as they are. The file does the window's standardization itself: it keeps the means and spreads of the training rows.
