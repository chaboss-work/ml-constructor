---
id: grow/gng
title: Growing neural gas (GNG)
summary: GNG starts from two nodes and every λ steps inserts a new one where the most error has piled up; the nodes move towards the data, edges age and die, and the network takes the data's shape.
group: grow
order: 20
keywords: GNG, growing neural gas, Fritzke, quantization, prototypes, error, λ, ε_b, ε_n, a_max, α, β
---

## What it is

Growing neural gas (GNG) is Bernd Fritzke's algorithm from 1995. The network starts with two nodes. Each step it takes one row of the data, finds the node nearest to it — the **winner** — and pulls the winner and its neighbours along the edges towards the row. The winner remembers how far away the row was: that is how each node piles up an **error**.

Every λ steps the network inserts a new node next to the node with the largest error. A large error means that the rows there are often far from the nodes: that place is short of nodes.

Edges come and go by themselves. An edge is drawn between the two nodes nearest to a row, and an edge that has not been confirmed for a long time dies. So the edges run along the data, and the network takes the data's shape — rings, bends and holes included. It is called a "gas" because its nodes spread over the data like the particles of a gas fill a vessel.

## Why you need it

- **To cover the shape of the data** with a small number of nodes: a ring, a spiral, a few clouds. You do not need to know the shape beforehand.
- **To boil the data down to prototypes** (quantization): thousands of rows are replaced by dozens of nodes, and the quantization error falls as the network grows.
- **For a nearest-prototype classifier**: switch on "Label the nodes", and a new row gets the label of its nearest node.
- **Inside a graph**: a [GrowingNet](layer/GrowingNet#algorithm) layer with GNG grows prototypes for a classifier or quantizes an encoder's features.

GNG does not stop by itself once the data is covered: it grows until "At most nodes" or the last step. If you want the network to find the number of groups by itself and throw away noise, take [SOINN](grow/soinn) or [ESOINN](grow/esoinn). To stop GNG by quality, set a [target error](grow/limits#target_error).

## How to use it

1. Open the [Growing network window](window/growing) with its button in the top bar.
2. Under "Algorithm" pick "Growing neural gas (GNG)", or the ready settings "GNG covers a ring" or "GNG on two moons, nodes labelled".
3. Pick the data. For GNG the window sets the limits to 20,000 steps and at most 100 nodes; you can change them under ["Limits and stop rules"](grow/limits).
4. Change the growth rules below if you like, and press **Grow**.

Under "Growth rules" every rule has a symbol (as in the formulas below), a label, a field and a hint. Hover over a field to see its allowed range. A value out of range is brought back into range by the field itself, and a whole-number rule is rounded. After a growth, a line under the rule tells what it did.

### Insert every (λ, lam) {#lam}

Every λ steps a new node goes in halfway between the node with the largest error and its neighbour with the largest error. 100 by default, a whole number from 1 to 100,000.

- A smaller λ grows the network faster, but new nodes come before the old ones have settled, and the cover is coarser.
- A larger λ grows it more slowly and more neatly.
- In T steps GNG inserts at most T / λ nodes. For the network to reach "At most nodes", T / λ has to be at least that limit minus 2 (the two starting nodes).
- After a growth, under the rule: "Nodes inserted every λ steps: N".

### Winner's step (ε_b, eps_b) {#eps_b}

The share of the way to the row the winner moves. 0.2 by default, from 0 to 1.

- At 0.2 the winner covers a fifth of its distance to the row.
- Larger: the nodes follow the data faster, but jitter — every row gives the winner a visible jolt.
- Smaller: the nodes move slowly and may not spread over the data in time.
- After a growth: "The winner's mean step: …", the mean distance the winner moved.

### Neighbours' step (ε_n, eps_n) {#eps_n}

The share of the way to the row the winner's neighbours move — the nodes joined to it by edges. 0.006 by default, from 0 to 1.

- The neighbours follow the winner, so the network holds together like a mesh.
- Larger: the network is tighter and smoother, but it smooths away small details of the shape.
- ε_n is usually much smaller than ε_b: 0.006 against 0.2 by default.
- After a growth: "A neighbour's mean step: …".

### Edge lifetime (a_max, max_age) {#max_age}

An edge not confirmed for this many wins of its node dies, and a node left with no edges goes. 50 by default, a whole number from 1 to 100,000.

- When a node wins, every one of its edges gets 1 older, and the edge between the two nodes nearest to the row is reset to 0.
- Smaller: edges live briefly, and the network breaks into pieces sooner (more clusters).
- Larger: extra edges hold on too — across the empty space between two clouds, for example.
- After a growth: "Edges that grew too old and died: N". The full list also has "Nodes left with no edges and removed: N".

### Error cut on insertion (α, alpha) {#alpha}

When a new node goes in, the errors of the two nodes it sits between are multiplied by α. The new node takes the already reduced error of the first of them. 0.5 by default, from 0 to 1.

- A smaller α damps the error there harder, so the next insertions move elsewhere sooner.
- With α = 1 the errors do not shrink, and several insertions in a row can go to the same place.
- Its effect is told together with λ's: "Nodes inserted every λ steps: N".

### Error decay (β, beta) {#beta}

Every step, every node's error shrinks by the share β. 0.0005 by default, from 0 to 1.

- Larger: old errors are forgotten sooner, and the insertions follow the recent data.
- With β = 0 the error piles up for the whole growth.
- This rule has no counter of its own, so no line of effect appears under it.

## Limits

- **Ranges.** λ and a_max are whole numbers from 1 to 100,000; ε_b, ε_n, α and β go from 0 to 1.
- **At most one insertion per period.** A node is only inserted on a step that is a multiple of λ. So the [node budget](grow/limits#budget) does not affect GNG: a period of λ steps holds one insertion anyway.
- **An insertion can fail.** It does not happen when the node with the largest error has no neighbours. The limits can refuse it: "At most nodes", "Memory", "Minimum distance" and "At most edges". A new node removes one edge and adds two, so it needs room for one more edge. Every refusal by a limit is counted and told.
- **GNG itself hardly removes nodes.** Only nodes left with no edges go. So GNG grows until "At most nodes" or until the steps run out. Removal never takes the network below two nodes.
- **In a graph**, a [GrowingNet](layer/GrowingNet#max_nodes) layer with GNG grows at most 512 nodes, and its rules are set in its ["Growth rules"](layer/GrowingNet#rules) setting.

## How it works

**The start.** Two nodes are placed on two different random rows of the data.

**One step** with a random row x:

1. Find the winner s₁ (the node nearest to x) and the second nearest node s₂.
2. s₁'s win count goes up by 1, and every edge of s₁ gets 1 older.
3. The winner's error grows by the squared distance, so big misses weigh far more than small ones.
4. The winner and its neighbours move towards x.
5. The edge s₁–s₂ is made if it was not there (unless the edge limit stops it), or its age is reset to 0.
6. The edges of s₁ older than a_max are removed. Nodes left with no edges are removed.
7. If the step's number is a multiple of λ, a new node is inserted (below).
8. Every node's error decays.

> Steps 3, 4 and 8: E(s₁) ← E(s₁) + ‖x − w(s₁)‖²; w(s₁) ← w(s₁) + ε_b · (x − w(s₁)); for every neighbour n: w(n) ← w(n) + ε_n · (x − w(n)); for every node i: E(i) ← (1 − β) · E(i).

**The insertion.** Node q is the one with the largest error. Node f is q's neighbour with the largest error. The new node r goes exactly halfway. The edge q–f is replaced by two edges, q–r and r–f. The errors of q and f shrink, and r takes q's reduced error.

> w(r) = (w(q) + w(f)) / 2; E(q) ← α · E(q); E(f) ← α · E(f); E(r) ← E(q).

**Why the shape comes out.** An edge lasts while its two nodes share rows for which they are the nearest and the second nearest. If the space between them is empty, the edge ages and dies. So edges run along the data, and an edge across a ring's hole does not last. This way of keeping edges is called competitive Hebbian learning.

**What is counted for the report.** Insertions (`insert`), new edges (`edge_new`), edges that died (`edge_died`), lonely nodes removed (`node_lonely`), and the mean step of the winner and of a neighbour. A node's circle in the picture is as large as its number of wins.

```python
# One GNG step, simplified: no limits, no counters (in full: growing_core.py, class GNG)
d2 = ((W - x) ** 2).sum(axis=1)       # squared distances from x to every node
s1, s2 = d2.argsort()[:2]             # the winner and the second
err[s1] += d2[s1]                     # the error is the squared distance
W[s1] += eps_b * (x - W[s1])          # the winner moves towards x
for n in neighbours[s1]:
    W[n] += eps_n * (x - W[n])        # its neighbours follow, less far
err *= 1 - beta                       # the errors decay
```

## Examples

### Simple example: GNG covers a ring {#example-simple}

Pick the ready settings "GNG covers a ring": 1,500 points on a ring of radius 0.9 to 1.1, the default rules, 20,000 steps, at most 60 nodes. Press Grow.

- At first, two nodes with an edge between them.
- A node is added every 100 steps. By step 5,800 there are 60: the two starting nodes and 58 inserted ones.
- At step 5,900 the next insertion hits the limit. The "At most nodes" field lights up, and under it and in the "Limits reached" list you read: "The node limit (60) was reached at step 5,900; insertions skipped: 142" — one attempt for every 100 steps to the end.
- Under λ: "Nodes inserted every λ steps: 58".
- In the end 60 nodes lie in a chain along the ring, none in the hole, and the whole chain is one cluster. The status line says "All 20,000 steps done".

Now lower the "Edge lifetime" and grow the network again with the same seed. Edges die more often: compare "Edges that grew too old and died" and the number of clusters.

### Advanced example: prototypes of MNIST digits {#example-advanced}

Open the graph below. It is the simplest MNIST classifier; the window needs it for the data: it takes exactly the rows training sees — 4,000 pictures of digits.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "samples": 4000},
  "expect": {"params": 7850, "out": [10]}
}
```

Open the Growing network window, choose the data "The project's data" and the GNG algorithm. GNG's default limits are 20,000 steps and at most 100 nodes. Press Grow.

- A row is 784 numbers, the pixels of a 28×28 picture. The network grows on the training part: with the default shares (20 % for [validation](train/validation) and 10 % for the [final test](train/final-test)) that is 70 % of the rows. The labels are scored on the validation part. Under the picture the window tells how many rows went where, and "Numbers per row: 784 — drawn in the plane they spread most in".
- Every node is 784 numbers too — a picture: the averaged digit of the rows it wins. A node's label is the digit most of those rows show.
- "Accuracy" is the share of the validation pictures the nearest node names correctly. This is a nearest-prototype classifier.

Here the choice of standardization matters. For pictures, "Standardize the features" is off by default: a pixel at the edge of the picture barely varies, and dividing by its spread blows its noise up. When it was checked during development, 100 GNG nodes on these rows named 83 % of the validation pictures correctly without standardization, and 75.4 % with it. See for yourself: switch it on, grow the network with the same seed, and compare the "Accuracy".

Then try 300 nodes. For the network to reach them with λ = 100, set "Steps" to 50,000 and the "Time limit" to 60 seconds.
