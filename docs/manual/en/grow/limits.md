---
id: grow/limits
title: Limits and stop rules
summary: The limits of growth and the stop rules every algorithm shares: how many steps, nodes, edges and how much memory, how many nodes per period, and when to stop for quality, a standstill or time.
group: grow
order: 60
keywords: limits, stop rules, steps, generations, at most nodes, at most edges, node budget, minimum distance, target error, stop without growth, time limit, memory
---

## What it is

The growth rules decide *how* a network grows. The limits decide *how far*. There are two kinds of them.

- **Limits of growth** keep the network from getting too big: "At most nodes", "At most edges", "Node budget", "Minimum distance", "Memory". Such a limit does not stop the growth; it only turns away one node or edge too many. Every refusal is counted.
- **Stop rules** end the growth: "Steps" (the growth ran to the end), "Target error", "Stop without growth", "Time limit".

The limits are shared by all four algorithms. For the [genetic algorithm](grow/ga) a step is a generation.

## Why you need it

- **To keep the network the size you want.** The number of nodes is the number of prototypes the network splits the data into.
- **Not to wait for nothing.** A growth can stop once the error is small enough, or once the network has stopped growing.
- **To keep a growth from dragging on** or taking too much memory.
- **To see what each limit did.** After a growth, the field of every limit that was reached lights up, the step it was first reached at and how many times it acted are written under it, and the "Limits reached" list gathers them all. If none was reached, the list says "No limit was reached.". The status line names why the growth stopped.

## How to use it

The limits are under "Limits and stop rules" in the [Growing network window](window/growing). Every limit has a symbol, a label, a "?" sign, a field and a hint. A value out of range is brought back into range by the field itself, and a whole-number limit is rounded.

When you pick an algorithm, the limits take its starting values. The ready settings set their own "Steps" and "At most nodes".

| Limit | GNG | SOINN and ESOINN | Genetic algorithm |
|---|---|---|---|
| Steps | 20,000 | 10,000 | 60 generations |
| At most nodes | 100 | 300 | 40 |
| At most edges | 1,000 | 1,000 | 1,000 |
| Node budget | 0 — off | 0 — off | 0 — off |
| Minimum distance | 0 — off | 0 — off | 0 — off |
| Target error | 0 — off | 0 — off | 0 — off |
| Stop without growth | 0 — off | 0 — off | 0 — off |
| Time limit | 20 s | 20 s | 20 s |
| Memory | 64 MB | 64 MB | 64 MB |

### Steps (T, steps) {#steps}

How many rows the network sees, one per step; for the genetic algorithm, how many generations. A whole number from 1 to 500,000.

- Rows are drawn at random with replacement: the same row can come many times.
- Reaching the last step is a reason to stop too: "All T steps done", or for the genetic algorithm "All T generations done".
- Snapshots for the replay are taken every T / (the number of snapshots) steps, so with the same number of snapshots, more steps mean sparser snapshots.
- In T steps GNG inserts at most T / λ nodes.

### At most nodes (N_max, max_nodes) {#max_nodes}

No more nodes than this: an insertion beyond it is skipped, and counted. A whole number from 2 to 2,000.

- GNG runs into this limit and from then on only settles its nodes.
- In SOINN and ESOINN it caps the peaks of the "saw": a far-off row that finds no room teaches the winner.
- In the genetic algorithm it is checked for the first generation and on the "Add a node" mutation. Crossover does not check it.
- The text after a growth: "The node limit (N) was reached at step s; insertions skipped: c".
- In a graph, the [GrowingNet](layer/GrowingNet#max_nodes) layer has an "At most nodes" setting of its own, up to 512.

### At most edges (E_max, max_edges) {#max_edges}

No more edges than this: a new edge beyond it is not made, and counted. An existing edge is renewed as usual. A whole number from 1 to 20,000.

- GNG inserts a node only if there is room for one more edge: the new node removes one edge and adds two.
- In the genetic algorithm edges are only drawn from the data; if there are more node pairs than the limit, the most frequent ones stay.
- The text: "The edge limit (E) was reached at step s; edges not made: c".

### Node budget (B, budget) {#budget}

At most B new nodes per period of λ steps; for the genetic algorithm, per generation. 0: no budget. A whole number from 0 to 1,000.

- In SOINN and ESOINN the budget holds back the flow of nodes from noise between clean-ups: after B new nodes, the other far-off rows of the period teach the winner.
- The budget does not affect GNG: GNG inserts at most one node per period anyway.
- In the genetic algorithm it counts the nodes added by the "Add a node" mutation over all the children of a generation.
- The text: "The node budget (B per period) ran out at step s; insertions put off: c".

### Minimum distance (d_min, min_dist) {#min_dist}

A new node is not put closer than d_min to another node. 0: off. From 0 to 1,000,000.

- The distance is in the units of the data: for the shapes, the coordinates of the plane (the shapes lie roughly between −1 and 1); for standardized rows, the features' spreads.
- In GNG a new node halfway between q and f is not put in if any node is closer than d_min — q and f themselves, at least. So an edge shorter than 2 · d_min is no longer split.
- In SOINN and ESOINN a far-off row that is too close to some node teaches the winner instead of becoming a node. In the genetic algorithm the "Add a node" mutation fails.
- The text: "The minimum distance (d) first turned a node away at step s; nodes turned away: c".

### Target error (`e*`, target_error) {#target_error}

Stop once the quantization error is down to `e*`. 0: off. From 0 to 1,000,000.

- The quantization error is the mean distance from a row of the data to its nearest node, in the data's own units.
- It is checked only at the snapshots. The growth may run past the step where the error dropped, up to the next snapshot. The more snapshots, the closer the stop.
- The text: "The target error (`e*`) was reached at step s: the growth stopped".

### Stop without growth (P, patience) {#patience}

Stop when the network has not grown for P steps in a row; for the genetic algorithm, when the best fitness has not improved for P generations in a row. 0: off. A whole number from 0 to 500,000.

- "Grown" means that the number of nodes beat its previous record. In SOINN and ESOINN the node count saws up and down, so it is the record that counts.
- It is checked at every step (every generation for the genetic algorithm).
- The text: "No growth for P steps: the growth stopped at step s". For the genetic algorithm: "The best fitness did not improve for P generations: stopped at generation s".

### Time limit (s, seconds) {#seconds}

Stop after this many seconds. 20 by default, from 0.5 to 120.

- GNG, SOINN and ESOINN check the clock every 64 steps, the genetic algorithm after every generation.
- This is the only limit that depends on the computer's speed: the same growth may stop at different steps.
- The text it stops with, for a limit of 20 s for example: "The time limit (20 s) stopped the growth at step …".

### Memory (MB, memory_mb) {#memory_mb}

How many megabytes the nodes may take; for the genetic algorithm, all the genomes of the population together. 64 by default, from 1 to 1,024.

- A node is d numbers of 8 bytes each, d being the numbers per row.
- GNG, SOINN and ESOINN: at most MB · 131,072 / d nodes. For MNIST rows of 784 numbers, 64 MB is enough for about 10,700 nodes — more than "At most nodes" allows — and 1 MB for 167.
- The genetic algorithm: the memory is shared by the whole population. With rows of 4,096 numbers, a population of 30 and 64 MB, the "Add a node" mutation will not grow a genome past 68 nodes.
- The text: "The memory cap (MB MB) was reached at step s; insertions skipped: c".

## Limits

- **A limit of growth does not stop the growth.** It only turns a node or an edge away; the growth goes on until a stop rule.
- **The clean-up still happens after a stop.** SOINN and ESOINN do their last clean-up, and ESOINN its last marking of subclasses too, whichever limit stopped the growth.
- **"Stop" is not a limit.** The Stop button in the window breaks the growth off: the snapshots stay, but there is no result, and such a network cannot be kept.
- **The export and the time limit.** The Python export grows the network again. If this new growth is stopped by the clock too, the file records exactly as many steps as it went through. The file then reproduces its own network, which may differ slightly from the one on the screen.
- **In a graph.** The [GrowingNet](layer/GrowingNet#max_nodes) layer sets only "At most nodes". Its other limits keep their defaults: at most 1,000 edges, 64 MB of memory, no budget and no minimum distance. There are no steps, target error, stop without growth or time limit in a graph: the layer grows on every row that passes through it in a growth phase. If its input vector is longer than 16,384 numbers, 64 MB lets in fewer than 512 nodes: at most 8,388,608 / d.

## How it works

**Before every new node** the limits are checked in turn. The first one that turns the node away is counted.

1. "At most nodes": are there N_max nodes already?
2. "Memory": would the nodes take more than MB megabytes?
3. "Node budget": is this period's budget spent?
4. "Minimum distance": is the nearest node closer than d_min?

> A node is let in if n < N_max, and (n + 1) · 8 · d ≤ MB · 2²⁰, and (B = 0 or fewer than B nodes were added this period), and (d_min = 0 or the distance to the nearest node is at least d_min). For the genetic algorithm n is the genome's nodes, and in the memory check the right-hand side is also divided by the population size N.

**Before every new edge:** an edge that is already there is always renewed, while a new one is made only if there are fewer than E_max edges.

**The stop rules** of GNG, SOINN and ESOINN are checked after every step:

1. "Stop without growth" at every step;
2. otherwise the "Time limit" every 64 steps;
3. a snapshot every T / (the number of snapshots) steps, at the last step and at a stop;
4. the "Target error" at the snapshots.

After a stop the algorithm does its last clean-up and takes the last snapshot. If that falls on the same step as the previous snapshot, it replaces it. The genetic algorithm does the same by generations, and checks the clock after every generation.

For every limit that was reached, the step it was first reached at and the number of times it acted are kept. These two numbers are what the window shows.

## Examples

### Simple example: ten nodes and a stop without growth {#example-simple}

1. Pick the GNG algorithm, the data "A 2D shape", the "Square" shape, 800 points and "Shape seed" 1.
2. Under the limits set "Steps" to 50,000, "At most nodes" to 10 and "Stop without growth" to 1,000.
3. Press Grow.

What happens:

- GNG starts with two nodes and inserts one every 100 steps. By step 800 there are 10.
- At step 900 an insertion hits the limit: "The node limit (10) was reached at step 900; insertions skipped: …". From then on one more insertion is skipped every 100 steps, until the stop.
- The node record was set at step 800. After 1,000 steps without a new record the growth stops: "No growth for 1,000 steps: the growth stopped at step 1,800". The status line says the same.

The automatic test on these settings checks that the growth stops exactly at step 1,800 and that the node limit is first reached at step 900.

### Advanced example: stopping for quality {#example-advanced}

1. The same "Square" of 800 points, "Shape seed" 1, the GNG algorithm. Under the limits put "At most nodes" back to 100 and "Stop without growth" to 0, set "Steps" to 50,000 and "Target error" to 0.2.
2. Press Grow. The growth stops before 50,000 steps with an error of at most 0.2 — the automatic test checks that. The status line: "The target error (0.2) was reached at step …: the growth stopped".
3. The error is checked at the snapshots. With "Snapshots" at 60, a snapshot is taken every 833 steps (50,000 / 60, the remainder dropped). Set "Snapshots" to 200 — a snapshot every 250 steps — and the growth stops closer to the step where the error dropped to 0.2.
4. Add a "Minimum distance" of 0.5 and grow the network again with the same seed. The field then tells how many nodes the limit turned away. On this data, over 6,000 steps, such a limit keeps the network under 40 nodes (a test checks that too). See from the status line whether the target error is still reached, or the growth ran into another limit.
5. Set a "Node budget" of 1 — nothing changes for GNG: it inserts at most one node per period of λ steps anyway.
