---
id: window/growing
title: The Growing network window
summary: The window where a growing network grows before your eyes: algorithm and ready settings, the data (a shape or the project's rows), rules and limits, a snapshot replay, what the rules did, keeping and Python export.
group: window
order: 60
keywords: growing network, window, GNG, SOINN, ESOINN, genetic algorithm, ready settings, shape, the project's data, node labels, standardization, features, seed, snapshots, replay, Python export
---

## What it is

The Growing network window is where a growing network grows before your eyes. On the left are the settings: the algorithm, the data, the growth rules, the limits and the seed. On the right is the picture: the data's points with the network's nodes and edges on top. Beside the picture are the numbers and charts, and under it what each rule did and which limits were reached.

What growing networks are and how the algorithms differ is told in [Growing networks](grow/overview). This section is about the window itself: where everything is and what each field does.

## Why you need it

- **To watch the growth.** The network grows live, snapshot by snapshot, and afterwards the whole growth can be replayed with the slider.
- **To try the rules.** Change a rule, grow the network again with the same seed, and the line under the rule tells what it did this time.
- **To grow a network on your own data.** The window takes the very rows the project's graph trains on: you get clusters, prototypes and a nearest-node classifier.
- **To take the result away.** The network can be kept with the project or exported as Python that needs only NumPy.

## How to use it

The **Growing network** button is in the editor's top bar, next to Hybrids. The window opens over the editor and closes with its cross or a click outside it. Closing the window while the network grows breaks the growth off.

1. Pick an algorithm or a set of ready settings.
2. Pick the data: a 2D shape or the project's data.
3. Change the growth rules and the limits if you like.
4. Press **Grow**.
5. Watch the picture and the charts, and replay the growth.
6. Keep the network in the project, or export it as Python.

At the top left the window says "Settings are kept with the project as you change them." Next to it, the Defaults button brings every setting of the window back to how it first opens (the ready settings "GNG covers a ring"). After it, "Undo the reset" appears, and works until the next change. While the network grows, every field is locked.

### Algorithm {#algorithm}

Four buttons: "Growing neural gas (GNG)", "SOINN", "ESOINN", "Genetic algorithm". Under them, a short description of the one picked. The "?" by the heading leads to the algorithm's section: [GNG](grow/gng), [SOINN](grow/soinn), [ESOINN](grow/esoinn), [the genetic algorithm](grow/ga).

When you switch algorithms, the growth rules and the limits take the new algorithm's starting values. The data, the labels, the seed and the number of snapshots stay as they were.

### Ready settings (preset) {#preset}

A "Pick one…" list of six ready examples. Picking one sets the algorithm, the shape, the rules (the algorithm's starting values plus the example's changes) and the limits. The growth seed and the number of snapshots stay. "Label the nodes" is changed only by "Evolution finds the clusters", which switches it off. After the pick the list shows "Pick one…" again.

| Ready settings | Algorithm | Data | Rules and limits |
|---|---|---|---|
| "GNG covers a ring" | GNG | Ring, 1,500 points | 20,000 steps, at most 60 nodes |
| "GNG on two moons, nodes labelled" | GNG | Two moons, 1,500 points | 20,000 steps, at most 80 nodes |
| "SOINN finds the clusters through noise" | SOINN | Clusters: 4, 1,000 points, 10 % noise | 10,000 steps, at most 300 nodes |
| "ESOINN finds the clusters through noise" | ESOINN | Clusters: 4, 1,000 points, 10 % noise | 10,000 steps, at most 300 nodes |
| "ESOINN on overlapping clusters, sharper density" | ESOINN | Overlapping clusters, 1,500 points | k = 5; 10,000 steps, at most 300 nodes |
| "Evolution finds the clusters" | Genetic algorithm | Clusters: 4, 800 points | labels off; 60 generations, at most 40 nodes |

### Data (data) {#data}

Two buttons: **A 2D shape** — points the window draws itself — and **The project's data** — the very rows the graph's training sees. The project's data needs an [Input](layer/Input) layer in the graph; without one the window says "Build a graph with an Input first: the network takes the rows training would.", and Grow is greyed out.

For a shape, 80 % of the points go to the growth and 20 % are held out to score the node labels. For the project's data, the network grows on the training part, its labels are scored on the validation part, and the test part is not used. Under the picture the window tells how many rows went to the growth and how many were held out.

### Shape (shape) {#shape}

Seven 2D shapes. In a shape made of parts, each part is a class for the node labels.

| Shape | What it is | Parts |
|---|---|---|
| Ring | points on a ring of radius 0.9 to 1.1 | none |
| Two rings | rings of radius 0.45 and 1.0, ± 0.06 thick | inner ring and outer ring |
| Two moons | two interlocking arcs with a little scatter | upper moon and lower moon |
| Two spirals | two spirals of one and a half turns, one inside the other | spiral 1 and 2 |
| Clusters | clouds around centres on a circle of radius 0.7 | cluster 1, 2, … |
| Overlapping clusters | a dense cloud near (−0.45, 0) and a looser one near (0.45, 0); their edges run into each other | cluster 1 and 2 |
| Square | points spread evenly over the square from −1 to 1 | none |

### Points (points) {#points}

How many points the shape has. 1,500 by default, from 50 to 10,000; the field's arrows change it by 50. Of 1,500 points, 1,200 go to the growth and 300 are held out. Under the picture: "Points to grow on: 1,200, held out: 300", or with no labels, "Points to grow on: 1,200 of 1,500".

### Noise, % (noise) {#noise}

What share of the points is replaced by random noise spread evenly over the square from −1.25 to 1.25. 0 by default, from 0 to 50 %, to 0.1 %. Noise points have no label: they are drawn in a colour of their own and do not count in the "Accuracy".

### Clusters (clusters) {#clusters}

Only for the "Clusters" shape: how many clouds. 4 by default, from 1 to 12. The clouds' centres are evenly spaced on a circle of radius 0.7; a single cloud sits in the middle.

### Shape seed (shape_seed) {#shape_seed}

The number the shape's random points depend on. 0 by default, from 0 to 2,147,483,647 (2³¹ − 1). The same seed draws the same points and holds out the same ones. Ready settings set the shape seed to 0.

### Standardize the features (standardize) {#standardize}

Only for the project's data. Every feature — every number of a row — is brought to mean 0 and spread 1. Then all features weigh the same in a distance, and a feature measured in large numbers does not outweigh the rest.

- On by default for the project's data, except pictures (MNIST, CIFAR-10). For pictures the window explains: "Pictures are left as they are by default: an edge pixel barely varies, and dividing by its spread blows its noise up."
- The means and spreads come from the rows the network grows on, and the held-out rows are standardized with the same numbers. A feature that hardly varies is not divided by its spread.
- After a growth, under the picture: "Features standardized."

### Inputs and target (columns) {#columns}

Only when the project's data is [your own table](data/custom). It decides which columns to grow on and which column labels the nodes.

- **As the project wires it**: the inputs and the target as the project's [data window](window/data) sets them. Under the button the window tells what the network grows on and what labels its nodes.
- **Choose**: a list of the columns, each with an "Input" box and a "Target" switch, a separate "No target" row, and the "All as inputs" and "None" buttons.
- Free-text and picture columns are greyed out: here they do not become numbers.
- Making a column the target takes it off the inputs.
- With no input ticked, the window says "Mark at least one column as an input to grow on.", and Grow is greyed out.
- A column becomes numbers the way the data window sets it up. A column the project does not use gets its empty cells filled with the mean (numbers) or the most frequent value (categories). A category becomes several numbers, one per value.
- A category target gives classes. A number target labels the nodes by four ranges cut at the quartiles of the training rows: "≤ q1", "q1 … q2", "q2 … q3", "> q3".

### Features (features) {#features}

For the project's data when it is not your own table: the numbers of the row's features to grow on, counted from 1.

- Empty means every feature. Under the field: "All n features of a row", or "k of the n features".
- Write the numbers with commas, semicolons or spaces, and a range with a dash: `1-4, 7`, for example. The order is kept and repeats are dropped. The field rewrites what you typed in its short form.
- A typing mistake: "Not feature numbers: “…”. Write them from 1, like 1-4, 7". A number past the row's length is refused by the server: "the rows have d features; there is no feature f".
- At most 4,096 features. This is how to take the part you need out of long rows.
- In a picture the features go row of pixels by row: in MNIST, features 1–28 are the picture's top row.

### Label the nodes (labels) {#labels}

On: every node takes the label most of the rows it is nearest to carry. The nearest labelled node then answers for a new row — a classifier. On by default.

- The switch is greyed out when there is nothing to label by: the "Ring" and "Square" shapes have no parts, and your table may have no target picked.
- If the project's data has no classes, there will be no labels.
- With labels come the "Accuracy", the "Accuracy on held-out rows" chart and the "Colour" choice.

### Growth rules {#rules}

The block of the picked algorithm's rules. Every rule has a symbol, a label, a "?" sign, a field and a hint. Hover over a field to see its allowed range ("From … to …"). A value out of range is brought back into range by the field itself, and a whole-number rule is rounded. After a growth a line under the rule tells what it did. The "?" by the heading leads to the algorithm's section, and the one by a rule straight to that rule.

### Limits and stop rules {#limits}

The limits of growth and the stop rules. Their fields work like the rules' fields. After a growth, the field of every limit that was reached lights up, with the step it was first reached at and how many times it acted written under it. Every limit is described in [Limits and stop rules](grow/limits).

### The run (run) {#run}

The growth seed and the number of snapshots.

### Seed (seed) {#seed}

The number every random choice of the growth depends on: the starting nodes, the order of the rows, the mutations. 0 by default, from 0 to 2,147,483,647. The same data, settings and seed grow the same network. To compare two values of a rule, change the rule and keep the seed.

### Snapshots (snapshots) {#snapshots}

How many snapshots of the growth to keep for the replay. 60 by default, from 2 to 200. A snapshot is taken every T / (the number of snapshots) steps, and at the last step. The [target error](grow/limits#target_error) is checked at the snapshots: more snapshots, a closer stop.

### Grow and Stop {#grow}

**Grow** grows the network with the current settings, live. It is greyed out while a network grows, when the project's data has no Input, or when no input is ticked in your table.

- While the network grows, the status line says "Growing…" and the snapshots arrive as they are made. The picture follows the latest snapshot until you touch the slider.
- **Stop** takes Grow's place while the network grows and breaks the growth off. The snapshots stay, but there is no result, and such a network cannot be kept.
- After a growth, the status line names why it stopped — "All 20,000 steps done", for example — and how long it took.
- If the growth fails, the window says "Did not grow: …" and why.

### The picture, the numbers and the charts {#view}

- **The picture.** The data's points — at most 1,500, picked at random — with the edges and nodes on top. A node's circle grows with its wins (in ESOINN with its density, in the genetic algorithm with the number of rows it wins). When a row has more than two numbers, the picture is drawn in the plane the data spreads most in, and the window says "Numbers per row: d — drawn in the plane they spread most in".
- **The replay.** The slider picks a snapshot. Play shows the snapshots in turn, about 14 a second; Pause stops. A marker on the charts shows where you are.
- **A snapshot's numbers.** "Step X of T" ("Generation X of T" for the genetic algorithm), "Nodes", "Edges", "Clusters", "Error" — the quantization error; with labels, "Accuracy"; for the genetic algorithm, "Best" and "Diversity".
- **The charts.** "Nodes and edges", "Quantization error"; with labels, "Accuracy on held-out rows"; for the genetic algorithm also "Fitness: the best and the mean" and "Diversity of the population".

### Colour (colour_by) {#colour_by}

How to colour the nodes. It is there when the nodes have labels.

- **Cluster**: every cluster — a connected part of the network — in a colour of its own; there are 8 colours, and they repeat after that. The data's points are in one colour, the noise points in their own.
- **Label**: nodes and points by their classes, with the class names under the picture. Unlabelled nodes and noise points are drawn apart.

### What the rules did and the limits reached {#effects}

After a growth, two lists appear under the picture. "What the rules did" holds the algorithm's counters: how many nodes were inserted, edges made and died, nodes removed as noise, the mean steps and so on. "Limits reached" holds every limit that was reached, or "No limit was reached.".

### Keep in the project {#keep}

The **Keep in the project** button keeps the grown network with the project. After a press it reads "Kept in the project". It works only when there is a growth result.

- A project keeps one network: the next keep replaces the previous one.
- What is kept: the settings the network grew with, the network itself (nodes, edges, labels), its last snapshot, the data's picture, what the rules and limits did, and why the growth stopped.
- When you open the window again, it shows the kept network with the note "The network kept with the project. Grow it again (the same seed) to replay its growth.": a kept network has no snapshots to replay.
- If its nodes hold more than 200,000 numbers, the nodes themselves are not kept, and the window warns: "Numbers in the network: N — too many for the project file; its settings and picture are kept, the same seed grows it again".

### Python (export) {#export}

The **Python** button downloads a file `growing_<algorithm>_<shape>.py` (for the project's data, `growing_<algorithm>_project.py`). It needs only NumPy. The export takes the settings the network on screen grew with or, if none has grown yet, the current ones.

- Inside: the growing code itself (the same that runs on the server), the settings, the grown network and a `classify(rows)` function: for every row it gives the class number of the nearest labelled node (the names are in the `CLASSES` list) or, with no labels, the cluster number of the nearest node.
- `python file.py`: for a shape, grows the network again and checks it is the same as in the window (it prints `True` at the end).
- `python file.py rows.csv`: grows a network on your own rows — numbers separated by commas, one row of data per line, no header.
- The project's rows are not put in the file. Standardization, if there was one, the file does itself: it keeps the means and spreads.
- If the export fails, the window says "No export: …".

## Limits

- **The full version only.** The network grows on the server, so the [site without a server](start/static-site) has no Growing network button.
- **Rows.** At least 10 rows are needed, or "Did not grow: a growing network needs at least 10 rows to grow on; there are k". The window takes no more than 10,000 rows: from a larger set it draws 10,000 at random. A row holds at most 4,096 numbers, or "a growing network takes rows of at most 4,096 numbers; these rows have d"; part of the features can be picked with the "Features" field.
- **Columns** of free text and pictures cannot be grown on.
- **A network from the window lives apart from the graph.** It cannot be inserted into the graph; in a graph, the [GrowingNet](layer/GrowingNet) layer grows.
- **Stopping.** Stop and closing the window break the growth off with no result. The "Time limit" is at most 120 seconds.
- **A kept network** can be replayed only by growing it again.

## How it works

**What goes to the server.** Pressing Grow sends the window's settings. For a shape it looks like this:

```json
{
  "algorithm": "gng",
  "params": {"lam": 100, "eps_b": 0.2, "eps_n": 0.006, "max_age": 50, "alpha": 0.5, "beta": 0.0005},
  "limits": {"steps": 20000, "max_nodes": 80, "max_edges": 1000, "budget": 0, "min_dist": 0, "target_error": 0, "patience": 0, "seconds": 20, "memory_mb": 64},
  "source": "shape",
  "shape": {"kind": "moons", "points": 1500, "noise": 0, "clusters": 4, "seed": 0},
  "labels": true,
  "standardize": null,
  "seed": 0,
  "snapshots": 60,
  "project": null
}
```

For the project's data, `project` carries the project's graph with its training setup instead of `null` (for your own table, the table too), plus the chosen columns (`columns`) or features (`features`). `standardize: null` means "as by default".

**What the server does.**

1. It checks the settings. A mistake comes back at once, in words, such as "Winner's step must be from 0 to 1, not 2".
2. It makes the rows: draws the shape and holds out 20 % of its points — or takes the project's rows just as training does. Then, if needed, it draws 10,000 rows and standardizes the features.
3. It finds the plane the data spreads most in (from at most 5,000 rows) and sends the window the data's picture — up to 1,500 points.
4. It grows the network and sends each snapshot as soon as it is ready, and at the end the result: the network, what the rules did, which limits were reached, and why the growth stopped.

The snapshots come as a stream (`POST /grow/stream`, one JSON event per line: `start`, `snap`, `done` or `error`). If the window closes or Stop is pressed, the server stops the growth at the next snapshot. The export is a request of its own (`POST /grow/export`): the server grows the network again with the same settings and builds the file.

**Where it lives in the project.** A kept network sits in the project under the `growing` key, and the window's settings under `settings.grow`. Both are saved with the rest of the project.

## Examples

### Simple example: labelled nodes on two moons {#example-simple}

1. Open the window and pick "GNG on two moons, nodes labelled" under "Ready settings": GNG, the "Two moons" shape, 1,500 points, 20,000 steps, at most 80 nodes, "Label the nodes" on.
2. Press Grow. The nodes spread over both moons; under the picture, "Points to grow on: 1,200, held out: 300".
3. After the growth the status line says "All 20,000 steps done" and how long it took. When it was checked during development, these settings grew 80 nodes, the moons became two clusters, and the "Accuracy" was 100 %.
4. Switch "Colour" to "Label". The nodes and points take the moons' colours, and the names "upper moon" and "lower moon" appear under the picture.
5. Move the slider to the start and press Play: the growth replays snapshot by snapshot.
6. Press "Keep in the project". Close the window and open it again: the network is still there.

### Advanced example: the rows of your own project {#example-advanced}

Build the graph below: an input of 8 numbers, a [Linear](layer/Linear) layer with 4 outputs, training on the built-in ["Gaussian blobs"](data/blobs) data. The window needs the graph for its data: it takes the same 800 rows as training.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [8]}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 4}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "fc"], ["fc", "out"]],
  "train": {"dataset": "blobs", "samples": 800, "seed": 0},
  "expect": {"params": 36, "out": [4]}
}
```

1. Open Growing network and choose "The project's data". "Standardize the features" is on, and the "Features" field is empty: "All 8 features of a row".
2. Algorithm GNG. Under the limits set "Steps" to 6,000 and "At most nodes" to 40. Press Grow.
3. Under the picture the window tells how many rows the network grew on and how many were held out to score the labels, plus "Numbers per row: 8 — drawn in the plane they spread most in" and "Features standardized.".
4. The nodes are labelled with the classes "0" to "3": the data has four classes because the Output has four outputs. The automatic test on these settings asks for an "Accuracy" above 90 %.
5. Type `1-4` into "Features" and grow the network again with the same seed: now it grows on the first four features only ("4 of the 8 features"). Compare the "Accuracy".
6. Press Python. The file `growing_gng_project.py` holds none of the project's rows: to grow the network again, run `python growing_gng_project.py rows.csv` with your own rows — the same features as chosen in the window. And `classify(rows)` labels new rows right away.
