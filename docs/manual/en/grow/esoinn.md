---
id: grow/esoinn
title: ESOINN
summary: ESOINN is SOINN with density: nodes earn density where the data is thick, peaks of density split the network into subclasses, and where the density between them sinks, the edge is cut.
group: grow
order: 40
keywords: ESOINN, enhanced SOINN, density, subclasses, peaks, overlapping clusters, noise, c₁, c₂, k, density contrast
---

## What it is

ESOINN (Enhanced SOINN) is the 2007 algorithm of Shen, Ogura and Hasegawa, a successor to [SOINN](grow/soinn). It grows the same way: a row far from everything it knows becomes a node, a nearby row pulls the winner towards itself, old edges die. But every node also has a **density** — how thickly the data lies around it. A node that wins often and has its neighbours close earns density fast.

By density the network splits into **subclasses**. Think of density as the height of hills: a cloud of points has a summit in the middle and slopes towards its edges. Every node looks at its neighbours and "climbs" to the densest one, until it reaches a summit — a **peak**. A peak and all the nodes that climb to it make one subclass.

When two clouds touch at their edges, there is a saddle between their summits: a place where the density sinks. ESOINN checks how deep it is. If it is deep, the edge between the subclasses is cut, and the clouds stay separate clusters. If it is shallow, the subclasses merge into one.

## Why you need it

- **To part clusters that touch at their edges.** SOINN would join them by edges into one cluster.
- **To find clusters through noise**, as SOINN does: nodes of low density go as noise.
- **To see where the data is thick.** In ESOINN a node's circle in the picture shows its density, not its number of wins.

When it will not help: if two clouds overlap a lot, the density between them hardly sinks, and ESOINN may leave them as one cluster (see "Limits" and the advanced example). To just cover the shape of the data with nodes, [GNG](grow/gng) is handier.

## How to use it

1. Open the [Growing network window](window/growing) with its button in the top bar.
2. Under "Algorithm" pick ESOINN, or one of the ready settings: "ESOINN finds the clusters through noise" or "ESOINN on overlapping clusters, sharper density" (they set k = 5).
3. For ESOINN the window sets the limits to 10,000 steps and at most 300 nodes, as for SOINN.
4. Press **Grow**. After the growth the "What the rules did" list also has lines about the subclasses: "Subclasses now", "Subclasses joined", "Edges between subclasses cut", "Edges between subclasses refused".

The rule fields work as for the other algorithms: a symbol, a label, a field and a hint; a value out of range is brought back into range, and after a growth a line under the rule tells what it did.

### Clean-up every (λ, lam) {#lam}

Every λ steps the subclasses are marked again, the edges between them are checked, and the nodes that look like noise are removed. 100 by default, a whole number from 1 to 100,000.

- λ is also the length of a **period**: a node's density is how many points it earns per period, on average.
- Smaller: marking and cleaning more often.
- Larger: more noise nodes pile up between clean-ups — every far-off row becomes a node.
- After a growth, under the rule: "Nodes removed as noise: N".

### Edge lifetime (a_max, max_age) {#max_age}

An edge not confirmed for this many wins of its node dies. 50 by default, a whole number from 1 to 100,000.

- Smaller: clusters part more easily — thin bridges between them break.
- Larger: stray edges hold on as well, and clusters may merge.
- As in SOINN, a node left with no edges goes at the next clean-up.
- After a growth: "Edges that grew too old and died: N".

### Noise bar, two neighbours (c₁, c1) {#c1}

A node with exactly two neighbours is removed as noise when its density is below c₁ × (the mean density of all nodes). 0.001 by default, from 0 to 100.

- A node that has not yet lived a whole period since its first win is kept: a new node between two others is a bridge, too early to judge.
- At c₁ = 0.001 two-neighbour nodes go only when their density is next to nothing.
- Larger: low-density links of chains go too — weak bridges between clouds break, but thin clusters may break as well.
- After a growth: "Nodes removed as noise: N".

### Noise bar, one neighbour (c₂, c2) {#c2}

A node with one neighbour is removed as noise when its density is below c₂ × (the mean density of all nodes). 1 by default, from 0 to 100.

- At c₂ = 1 a one-neighbour "tail" node stays only if its density is at least the mean.
- Larger: the edges of real clusters go too. At c₂ = 0 one-neighbour nodes are never removed.
- Nodes with no neighbours always go at a clean-up, while nodes with three or more neighbours are never taken for noise.
- After a growth: "Nodes removed as noise: N".

### Density contrast (k) {#k}

How many density points a winner earns: 1 / (1 + k · d)², where d is the winner's mean distance to its neighbours, measured in the network's mean edge lengths. 1 by default, from 0 to 100.

- The closer the neighbours, the more points. k sharpens the difference between thick and thin places: peaks grow higher and the saddles between them deeper.
- Larger: subclasses part more readily, but thin, sparse clusters break more easily.
- At k = 0 every win earns exactly one point, and the density is simply the number of wins per period.
- After a growth: "Edges between subclasses cut: N".

## Limits

- **Ranges.** λ and a_max are whole numbers from 1 to 100,000; c₁, c₂ and k go from 0 to 100.
- **As in SOINN.** If a limit turns a new node away, its row teaches the winner. The node count saws up and down: it rises between clean-ups and falls at each. A clean-up never takes the network below two nodes.
- **New nodes have no subclass yet.** A node gets its subclass at the first marking after it has lived a period since its first win. Until then, edges to it are made without checking the density.
- **ESOINN does not reliably part clouds that overlap a lot.** On our shapes it does not always separate two overlapping clusters. The "Density contrast" k shows what it did, but does not promise a split.
- **Where it differs from the paper.** Density is counted in mean edge lengths, so it does not depend on the data's scale, and its contrast has a rule of its own, k. A new bridge node with two neighbours is not taken for noise until it has lived a period.
- **Subclasses have no colour of their own.** The "Cluster" colour shows the connected parts of the network. Subclasses that did not merge lose the edges between them; if no path along the edges joins them any more, the picture shows them as different clusters.
- **In a graph**, a [GrowingNet](layer/GrowingNet#algorithm) layer with ESOINN grows at most 512 nodes; its rules are set in its ["Growth rules"](layer/GrowingNet#rules) setting.

## How it works

**One step** with a random row x:

1. Find the winner s₁ and the second nearest node s₂. If x is further than the similarity threshold of either, x becomes a new node, as in [SOINN](grow/soinn), and the step is over.
2. Every edge of s₁ gets 1 older.
3. The edge s₁–s₂. If one of the nodes has no subclass yet, or both share a subclass, the edge is made or its age is reset to 0. If their subclasses differ, the merge rule (below) decides. If it allows, the edge is made; if not, the edge is not made, and if it was already there, it is cut.
4. The winner earns density points.
5. s₁'s win count goes up by 1, and the winner and its neighbours move towards x as in SOINN: by 1/m and 1/(100 · m) of the way, m being the win count.
6. The edges of s₁ older than a_max are removed.

> Points: p(s₁) ← p(s₁) + 1 / (1 + k · d̄ / u)², where d̄ is the mean distance from s₁ to its neighbours (with no neighbours, to s₂) and u is the network's mean edge length.

u is worked out again every period. Before the first period, u is the d̄ of the very first win, or 1 if that is 0.

> Density: h(i) = p(i) / P(i), where P(i) is how many periods have passed since the node's first points (at least 1). Smoothed density: ĥ(i) = (h(i) + Σ h(j)) / (1 + n(i)), the sum running over the neighbours j, n(i) being the number of neighbours.

**Every period** (every λ steps):

1. Every node that has points gets 1 added to its P. u becomes the mean length of all the edges.
2. Marking the subclasses. Every node with P > 0 points to the densest node (by ĥ) among itself and its neighbours with P > 0; on a tie, to the node with the smaller number. Following the pointers, a node arrives at a peak — a node that points to itself. A peak with all the nodes that arrive at it is a subclass. Nodes with P = 0 get no subclass.
3. Every subclass A gets ĥmax(A), the density of its peak, and ĥmean(A), the mean ĥ of its nodes.
4. Every edge i–j between nodes of different subclasses A and B is checked by the merge rule. If yes, A and B merge. If not, and A and B have not merged through other edges either, the edge is cut.
5. A clean-up of noise by the unsmoothed density h and its mean h̄ over all nodes. Removed: nodes with no neighbours, nodes with one neighbour and h < c₂ · h̄, nodes with two neighbours, P > 0 and h < c₁ · h̄.

> The merge rule: α(A) = 0 if ĥmax(A) ≤ 2 · ĥmean(A); α(A) = 0.5 if ĥmax(A) ≤ 3 · ĥmean(A); otherwise α(A) = 1. Subclasses A and B merge if min(ĥ(i), ĥ(j)) > α(A) · ĥmax(A) or min(ĥ(i), ĥ(j)) > α(B) · ĥmax(B).

In words: a flat subclass, whose peak is less than twice its mean, merges with its neighbour whatever the density at the junction. A subclass whose peak is 2 to 3 times its mean merges if the density at the junction is above half its peak. A subclass with a sharp peak never merges on its own account: only its neighbour's rule can merge it.

**At the end of the growth** one more period runs, and then the clean-up repeats while a pass still removes something, at most five times.

**What is counted for the report.** Rows that became nodes (`insert_new`), new edges and edges that died, nodes removed as noise (`noise_removed`), the number of subclasses after the last marking (`subclasses`), merges (`merge`), edges cut (`edge_split`), edges refused (`link_refused`), and the mean step of the winner and of a neighbour.

## Examples

### Simple example: clusters through noise {#example-simple}

Pick the ready settings "ESOINN finds the clusters through noise". The data is the same as in [SOINN](grow/soinn)'s simple example: the "Clusters" shape, 1,000 points in four clouds, 10 % of them replaced by noise; 10,000 steps, at most 300 nodes. Press Grow.

- As with SOINN, nodes appear in the noise at first, and the clean-ups remove them.
- The node circles in the middle of the clouds are larger: the density is higher there.
- The automatic tests check that four big clusters come out, each holding at least 10 % of the points, and each more than 97 % made of one cloud's points. Small clusters may be left beside them.
- Look at "Subclasses now" and "Subclasses joined" in "What the rules did": they show how many peaks were found and how many merged.

### Advanced example: two touching clouds {#example-advanced}

Pick the ready settings "ESOINN on overlapping clusters, sharper density". The "Overlapping clusters" shape is two clouds of 1,500 points in all: a dense one centred at (−0.45, 0) holding about 55 % of the points, and a looser one centred at (0.45, 0). Their edges run into each other. The density contrast is k = 5.

1. Press Grow and look at "Edges between subclasses cut" and at the number of clusters. When it was checked during development, ESOINN cut 25 edges between subclasses and still stayed one cluster.
2. Switch on "Colour: Label". The node labels part the clouds even when there is one cluster: "Accuracy" goes by the label of the nearest node, not by the clusters. In the same check it was 98 %.
3. Set k = 1 and grow the network again with the same seed. Compare how many edges were cut and how many subclasses are left.
4. Try to sharpen the split with other rules: lower the "Edge lifetime", or raise the "Noise bar, two neighbours" c₁ so that the bridge's sparse links go. Watch that the looser cloud does not fall to pieces.

There is no right answer "for every case" here: this is an experiment with the rules. Every change shows in the "What the rules did" lines, and the seed makes every growth repeatable.
