---
id: grow/ga
title: Genetic algorithm
summary: Evolution of node sets: every genome is a set of nodes; the fittest have children by crossover and mutation, and a cost per node keeps the sets from sprawling.
group: grow
order: 50
keywords: genetic algorithm, evolution, genome, population, generation, tournament, elite, crossover, mutation, fitness, diversity, cost of a node
---

## What it is

The genetic algorithm grows not one network but a whole **population**. Each of its members is a **genome**: a set of nodes — how many there are and where they stand.

Every genome gets a score, its **fitness**: how well its nodes cover the data or, with labels switched on, how often the nearest node names a row's label correctly. A small charge for every node is taken off the score. Then a new **generation** is born. The best genomes go into it unchanged — the **elite**. The other places go to children: their parents are picked by **tournament**, their nodes are mixed (**crossover**), and then changed at random (**mutation**): nodes move, are added and are removed.

So, generation after generation, the node sets get better — just as in nature the fitter ones more often leave offspring. A step of this algorithm is not a row of the data but a whole generation.

## Why you need it

- **To find both the number of nodes and their places at once.** GNG grows up to its limit, SOINN by its thresholds; here every node has to pay for its cost, and evolution looks for a balance between quality and the number of nodes.
- **To watch evolution.** The charts "Fitness: the best and the mean" and "Diversity of the population" show how the population improves and converges.
- **For a classifier of a few prototypes.** With labels the fitness is the share of right answers, and evolution looks for the nodes that name the labels best.

Every generation scores every genome afresh on a sample of rows, so one generation costs far more than one step of GNG. There is no genetic algorithm inside a graph: the [GrowingNet](layer/GrowingNet#algorithm) layer grows row by row, while this algorithm grows generation by generation.

## How to use it

1. Open the [Growing network window](window/growing) with its button in the top bar.
2. Under "Algorithm" pick "Genetic algorithm", or the ready settings "Evolution finds the clusters".
3. For this algorithm the window sets the limits to 60 steps — 60 generations — and at most 40 nodes per genome.
4. Press **Grow**. Beside the picture you see "Generation X of T" and the best genome's numbers: "Nodes", "Edges", "Clusters", "Error", plus the "Best" fitness and the population's "Diversity". The mean fitness is on the chart.

The picture shows the generation's best genome. A genome has no edges: they are drawn from the data, joining the two nodes nearest to a row. A node's circle is as large as the number of sample rows it wins.

The rule fields work as for the other algorithms: a symbol, a label, a field and a hint; a value out of range is brought back into range, and after a growth a line under the rule tells what it did.

### Population (N, population) {#population}

How many genomes live in each generation. 30 by default, a whole number from 2 to 200.

- Larger: a wider search, but every generation takes longer — every genome has to be scored.
- For this algorithm the ["Memory"](grow/limits#memory_mb) limit counts the whole population at once.
- This rule has no counter of its own.

### Tournament (t, tournament) {#tournament}

A parent is the best of t genomes picked at random (the same genome can be picked twice). 3 by default, a whole number from 1 to 50.

- Larger: stronger selection, and the diversity falls sooner.
- At t = 1 a parent is picked at pure random, and only the elite keeps the selection going.
- This rule has no counter of its own.

### Elite (e, elite) {#elite}

This many best genomes go on to the next generation unchanged, so the best fitness never falls. 2 by default, a whole number from 0 to 50.

- At e = 0 the best genome can be lost, and the "best" line on the chart can drop.
- The elite is never larger than the population.
- After a growth: "Genomes kept as the elite: N" — e times the number of generations.

### Crossover (p_c, crossover) {#crossover}

The chance a child takes nodes from two parents. 0.7 by default, from 0 to 1.

- How it is done: a random direction is drawn, and the nodes of both parents are cut by a plane across it. The child gets the first parent's nodes on one side of the cut and the second parent's on the other.
- Without crossover, the child is a copy of the first parent, which is then mutated.
- After a growth: "Children by crossover: N".

### Move nodes (p_m, move) {#move}

The chance each node of a child moves a little. 0.3 by default, from 0 to 1.

- Larger: every generation changes more nodes — a faster search, but good places are lost more often.
- After a growth: "Nodes moved by mutation: N".

### Move size (σ, sigma) {#sigma}

How far a node moves: about σ of the data's spread. 0.1 by default, from 0 to 10.

- The data's spread is a row's mean distance from the centre of the data. At σ = 0.1 a node moves about a tenth of that distance.
- Larger: a bolder search, but nodes jump out of the data more often.
- Its effect is told with the moves: "Nodes moved by mutation: N".

### Add a node (p₊, add) {#add}

The chance a child gets one more node, at a random row of the data. 0.2 by default, from 0 to 1.

- The new node has to pass the limits: "At most nodes", "Memory", "Node budget" and "Minimum distance".
- After a growth: "Nodes added by mutation: N".

### Remove a node (p₋, remove) {#remove}

The chance a child loses one of its nodes, picked at random. 0.2 by default, from 0 to 1.

- A genome with two nodes loses none.
- After a growth: "Nodes removed by mutation: N".

### Cost of a node (λₙ, node_cost) {#node_cost}

How much fitness every node takes away. 0.01 by default, from 0 to 10.

- Larger: the genomes keep fewer nodes. At 0 nodes are free, and only the limits hold their number down.
- With labels the fitness is the share of right answers, from 0 to 1. A cost of 0.01 then means a node pays for itself only if it adds more than 1 % of right answers.
- Without labels the fitness is minus the mean covering error, in units of the data's spread.
- This rule has no counter of its own: look at the best genome's "Nodes".

### Starting nodes (k₀, init_nodes) {#init_nodes}

How many nodes the genomes of the first generation have: each from 2 to k₀ at random, at random rows of the data. 8 by default, a whole number from 2 to 500.

- But never more than "At most nodes" allows.
- At k₀ = 2 a genome can still get 3 nodes: the top of the random range is never below 3.
- This rule has no counter of its own.

## Limits

- **Ranges.** The population is a whole number from 2 to 200, the tournament from 1 to 50, the elite from 0 to 50, the starting nodes from 2 to 500; the chances p_c, p_m, p₊ and p₋ go from 0 to 1; σ and the cost of a node from 0 to 10.
- **A step is a generation.** "Steps" here is the number of generations, the "Node budget" counts per generation, and "Stop without growth" is how many generations in a row the best fitness has not improved. The clock is checked after every generation. More in [the limits](grow/limits).
- **Scoring on a sample.** Genomes are scored not on every row but on a sample of max(200, 200,000 / d) rows, d being the numbers per row. 2D shapes are scored on all their points; MNIST rows of 784 numbers on 255 rows.
- **The fitness with labels is counted on the same sample** the selection runs on. The window's "Accuracy" is counted on held-out rows evolution never saw.
- **Crossover does not check the node limit.** "At most nodes" is checked for the first generation and on the "Add a node" mutation. A child put together from two parents can come out larger than the limit.
- **Edges are not part of a genome.** They are drawn from the data only for the best genome's picture. If there are more node pairs than "At most edges", the most frequent ones stay.
- **The window only.** There is no genetic algorithm inside a graph.

## How it works

**Getting ready.**

1. A sample E is drawn: up to max(200, 200,000 / d) random rows.
2. The data's spread S is worked out: the mean distance of a row of E from the centre of E.
3. The first generation is born: N genomes, each with 2 to k₀ nodes at random rows of E.

**Every generation:**

1. The genomes are sorted by fitness. The e best go into the new generation unchanged.
2. Until the new generation is full:
   - parent A is a tournament's winner;
   - with the chance p_c, a second parent B wins another tournament and the child comes from crossing A and B; otherwise the child is a copy of A;
   - the child mutates: each node moves with the chance p_m; a node is added with the chance p₊; a random node is removed with the chance p₋;
   - the child is scored.
3. If the best fitness has gone up, the generation counts as one that improved the best.
4. The snapshots keep the best genome.

> Fitness without labels: F = −(1/|E|) · Σ ‖x − w(x)‖ / S − λₙ · K, where w(x) is the genome's node nearest to row x and K is the number of nodes.

> Fitness with labels: F = (the share of rows of E whose nearest labelled node gives the right label) − λₙ · K. A node's label is the one most of the rows of E it is nearest to carry.

> Crossover: u is a random direction of length 1; c is the median of the numbers w · u over all nodes of A and B; the child = {nodes w of A with w · u < c} ∪ {nodes w of B with w · u ≥ c}. If the child has fewer than two nodes, it is a copy of A.

> Move: w ← w + ξ, where each coordinate of ξ is a normal random number with mean 0 and spread σ · S / √d. The whole move is then about σ · S.

> Diversity: a genome's fingerprint is the distances from the first 64 rows of E to the genome's nearest node. The diversity is the mean difference between the fingerprints of all pairs of genomes (the root of the mean squared difference), divided by S.

As the population converges on one solution, the fingerprints grow alike and the diversity falls.

**What is counted for the report.** The elite (`elite`), children by crossover (`crossover`), nodes moved, added and removed (`mut_move`, `mut_add`, `mut_remove`), and the generations that improved the best (`improved`): "Generations that improved the best: N".

## Examples

### Simple example: evolution finds the clusters {#example-simple}

Pick the ready settings "Evolution finds the clusters": the "Clusters" shape, 800 points in four clouds, node labels off, 60 generations, at most 40 nodes. Press Grow.

- The fitness here is minus the covering error in units of the spread, minus the cost of the nodes, so the numbers are negative: the closer to zero, the better.
- On the "Fitness: the best and the mean" chart the best line only rises or stays level — the elite holds it up. The mean runs below it.
- "Diversity of the population" falls towards the end: the population converges.
- The automatic tests check on these settings that the best fitness never falls and ends more than 0.01 higher, that the diversity ends lower than it began, "Genomes kept as the elite: 120" (2 × 60), and the status line "All 60 generations done".
- When it was checked during development, the best fitness rose from about −0.244 to about −0.206 and improved in 18 generations of 60, while the diversity fell from about 0.62 to about 0.23.

### Advanced example: a classifier and the cost of a node {#example-advanced}

1. Pick the same ready settings, then switch on "Label the nodes" and set "Steps" to 40.
2. Press Grow. The fitness is now the share of right answers on the sample minus the cost of the nodes, and "Accuracy" is the share of held-out points the nearest node names correctly. The automatic test on such settings asks for an accuracy of at least 95 %.
3. Set "Cost of a node" to 0.05 and grow the network again with the same seed. Now a node pays for itself only if it adds more than 5 % of right answers. Compare the best genome's "Nodes" and the "Accuracy" of the two growths.
4. Set "Stop without growth" to 10. If the best fitness has not improved for 10 generations in a row, the growth stops, and "Limits reached" gets the line "The best fitness did not improve for 10 generations: stopped at generation …".
5. The **Python** button exports the best genome with its node labels and a `classify(rows)` function: for every row it gives the class number of the nearest labelled node (the class names are in the same file's `CLASSES` list).
