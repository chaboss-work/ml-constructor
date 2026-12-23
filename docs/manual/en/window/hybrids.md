---
id: window/hybrids
title: The Hybrids window — evolution tunes the training
summary: The Hybrids window: evolution tunes the learning rate, batch size, optimizer, weight decay and Dropout share, a random search runs beside it, and the outcome is checked honestly on the test.
group: window
order: 50
keywords: hybrids, evolution, genetic algorithm, tuning, knobs, random search, generation, copy, lineage, ancestors, final check, гибриды, эволюция, генетический алгоритм, подбор настроек, случайный перебор, родословная
---

## What it is

The Hybrids window works out how to train your network. The network itself does not change: the same layers, the same sizes, the same connections. Only the training settings change: the learning rate, the batch size, the optimizer, the weight decay and the share of every Dropout in the graph.

Evolution picks them — a genetic algorithm, the same machinery as in [the growing network](grow/ga). It trains many copies of the network with different settings and keeps the best. Then it "crosses" them — takes some settings from one copy and some from another — and changes them a little. So it goes, generation after generation. A random search of the same size always runs beside it: it shows whether the evolution helps at all.

The window opens with the Hybrids button in the top bar, next to "Growing network". It exists only in the full version, with its server.

## Why you need it

- **No tuning by hand.** The learning rate, the batch and the optimizer are usually found run after run. Here the search does it, and you watch it go.
- **An honest comparison.** The copies are compared on the validation part. The test part is never read during the search: it is kept for the final check at the end.
- **To see whether evolution works.** A random search with as many copies runs beside it. If the evolution does not beat it, the window shows that too.
- **To see where the winner came from.** The lineage shows where each setting of the best copy came from.

## How to use it

1. Build a network with an [Input](layer/Input). Without one the window says: "Put an Input into the graph first: the search trains copies of the project’s network."
2. In the training settings, pick a dataset and set "Check on new data" above 0 % ([validation](train/validation)): the copies are compared on that part. The final check also needs a "Final test" ([the final test](train/final-test)).
3. Press Hybrids. On the left are "What is tuned", "Budget" and "Honesty". The window's settings are kept with the project by themselves. "Defaults" brings them back to how the window first opens, and "Undo the reset" takes that back.
4. Press "Start the search" and watch the generations go.
5. At the end, press "Final check on the test". If the evolution really found better settings, press "Apply the best settings".

### What is tuned {#knobs}

Here are the knobs — the settings the search may change. The window finds them in the project itself: four training settings and a knob for every Dropout node of the graph. All of them are ticked by default.

Untick one, and that setting stays as in the project for every copy. At least one knob must stay ticked, or "Start the search" cannot be pressed.

Under each knob is its value in the project, e.g. "In the project: 0.01". Below are the From and To fields: the range in which new values are tried. The line "Can be set from … to …" shows the bounds the range cannot move past.

### Learning rate {#lr}

[The learning rate](train/lr) is how big a step the weights take. By default it is tried from 0.0001 to 0.1, and the range can move from 0.000001 to 10. The range is the same for every optimizer.

A random value is drawn on a log scale: 0.001 to 0.01 is as likely as 0.01 to 0.1. It is rounded to three significant digits. A mutation multiplies the rate by a random number from 0.5 to 2 and stays inside the range.

### Batch size {#batch_size}

[The batch size](train/batch) is how many rows go into one training step. Only powers of two are tried: by default 16, 32, 64, 128, 256 and 512. The range can move from 1 to 4,096.

The line "Tried: …" shows which batches the range gives. If none, the window says: "No power of two in this range: nothing to try".

A mutation takes the next power of two: twice as big or half as big. If the project's batch is not on the list (say, it is not a power of two), the mutation takes the nearest batch on the list.

### Optimizer {#optimizer}

[The optimizer](train/optimizer) is the rule by which the weights take a step. Instead of a range there are checkboxes. Eight are ticked by default: SGD, SGD + momentum, SGD + Nesterov, Adam, AdamW, NAdam, RAdam and RMSprop. Any other can be ticked, except two: "Optimizers that take every row at once (Rprop, L-BFGS) are left out: with batches their steps turn to noise."

At least one optimizer must stay ticked: the last box cannot be unticked. A mutation picks another of the ticked optimizers at random.

### Weight decay {#weight_decay}

[Weight decay](train/weight-decay) is how hard the weights are pulled toward zero. It is tried as "none" (0) or a number from 0.000001 to 0.01. The range can move from 0.00000001 to 1.

A random copy gets "none" one time in five, otherwise a number on a log scale. A mutation turns "none" into a random number. A number it switches off one time in five, otherwise it multiplies it by a random number from 0.5 to 2.

If the project sets no weight decay, the "In the project" line shows the default of the project's optimizer.

### Dropout: drop probability {#dropout}

A knob for every [Dropout](layer/Dropout#p) node of the graph. Next to the label is the node's name, so the knobs are not mixed up. The share is tried from 0 to 0.5, with two decimals; the range can move from 0 to 0.9. A mutation moves the share by a random amount from −0.1 to +0.1.

With no Dropout in the graph there are no such knobs: the search adds no nodes.

### From, To {#range}

The range in which the search tries a number knob. A number can be typed with a decimal point or a comma.

- A number past the "Can be set…" bound is set to the bound itself.
- If From is above To, the window swaps them.
- If they are equal, the window says "The lower bound must be below the upper one", and the search will not start. For the batch, equal bounds are fine if they are a power of two: then one batch is tried.

The range applies only to new values. The copy with the project's settings trains with the project's values even if they lie outside the range, and children may inherit them.

### Budget {#budget}

How many copies train, and for how long. Below the fields is the line "Copies to train: the evolution 38, the random search 38, in all 75 (the copy with the project’s settings is shared)."

The evolution's copies: "Copies in a generation" + ("Generations" − 1) × ("Copies in a generation" − "Best that go on unchanged"). For 8, 6 and 2 that is 8 + 5 × 6 = 38. If a child repeats a copy already trained, it does not train a second time, and there are fewer copies.

The window's hint: "A shorter copy makes the search faster, but the best settings for a short training may not be the best for the full one."

### Copies in a generation {#population}

8 by default, from 2 to 32. The first generation is the copy with the project's settings plus copies with random settings.

### Generations {#generations}

6 by default, from 1 to 30. With a single generation the evolution goes no further than the random copies.

### Best that go on unchanged {#elite}

2 by default, from 0 to "Copies in a generation" − 1. That many of the best copies go on to the next generation as they are and do not train again. On its card such a copy is marked "went on".

### Epochs of a copy {#epochs}

How many [epochs](train/epochs) each copy trains. Empty means as in the project; it can be set from 1 to 100. Every copy trains for as long as the others, or the comparison would not be fair.

### At most steps of a copy {#steps}

A cap on the training steps of one copy: a step is one batch. Empty means as in the project; it can be set from 1 to 10,000,000. A copy stops at that step even if its epochs are not over.

### Seed of the search {#seed}

0 by default, from 0 to 2,147,483,647. The seed drives the search's random choices: which settings come up, who becomes a parent, what a mutation changes. The new seeds of the final check come from it too.

The copies' starting weights do not depend on the seed of the search: every copy trains with the project's seed. The same project with the same window settings and the same seed of the search gives the same journal, all but the seconds.

### The evolution in detail

A block that opens below "Budget". It holds three fields.

### A parent is the best of {#tournament}

3 by default, from 1 to "Copies in a generation". A parent is chosen by a tournament: the search picks that many copies of the last generation at random, and the best of them becomes the parent. The higher the number, the stricter the selection. At 1 a parent is just a random copy.

### Two parents, % of children {#crossover}

70 % by default, from 0 to 100 %. That share of children get two parents and take each setting from one of them, at random, half and half. The other children copy every setting of one parent.

### A setting changes, % {#mutation}

30 % by default, from 0 to 100 %. With that chance each setting of a child moves by a small step; how is told under each knob above. If a child still repeats a copy the evolution has trained, one more of its settings changes.

### Honesty

This block tells what the copies are compared on:

- "The copies are compared on the validation part («Check on new data», 20% of the rows). The test part («Final test», 10%) is never read during the search: it is kept for the final check."
- A copy's score is the accuracy if the network answers with a class, or R² if it answers with a number.
- After the first copy, the rows in each part: "Rows: training …, validation …, test …."
- Warnings. For instance, with no test part: "The test part is off, so after the search there is nothing to check the winner on. Set «Final test» to 10 % or more to have the final check."

### The search under way

- **"Start the search".** The copy with the project's settings trains first. By its time the window says at once: "A copy trains in about …; the whole search takes about …." The line beside the buttons reads, e.g., "Copy 5 of 75 · generation 1 of 6 · about … left".
- **"Stop"** stops at once, in the middle of a copy. Everything trained so far stays in the journal. Closing the window in the middle of a search does the same.
- **The summary:** "The evolution’s best: #… — …", "the random search’s best: #… — …", "the project’s settings: …".
- **Charts.** "The best result on the validation part so far" — two lines, the evolution and the random search, by the number of copies trained. "By generation" — the evolution's best and its mean in each generation, and the random search's best.
- **The generation's cards.** "Generation 3 of 6": the copy's number, where it came from ("the project’s settings", "drawn at random", "child of #4 and #7"), its settings and its score. The settings a mutation changed are highlighted. Badges: "best" and "went on". Below the cards is how many copies the random search trained in this generation.
- **Statuses:** "trained"; "broke down" — the loss or a gradient became infinite, and training stopped; "did not train" — training failed with an error (its text is in the JSON and CSV journal); "stopped".

### Lineage and ancestors {#ancestors}

"Lineage of #N" shows where each setting of a copy came from: "the project’s own", "drawn at random in #…" or "changed by a mutation in #…". The evolution's best copy is shown first. Click any copy — a card, a row of the journal or an ancestor — to see its lineage.

"Ancestors" lists all the copy's ancestors by generation, from the first: its parents, their parents and so on. Each ancestor is a button. A copy of the first generation has none: "none: a copy of the first generation".

### The journal and "Replay the search"

The journal is a table with a row for every copy: #, Search ("both" for the project's copy, "evolution", "random"), Generation, How, the knobs' values, Validation, Training, Seconds, Status. The journal of the last search is kept with the project. When you open the window again, it shows it: "The journal of the project’s last search. Replay it, or start a new search." A new search replaces the old journal.

"Replay the search" plays the journal again, copy by copy, without training anything. The slider beside it jumps to any moment of the search: the cards, the charts and the lineage show that moment.

### Apply and save

- **"Apply the best settings"** puts into the project the settings of the copy whose lineage is shown. Usually that is the evolution's best copy; if you picked another, the button reads "Apply the settings of #N". The rate, the batch, the optimizer, the decay and the Dropout shares change in one edit: "Undo" in the window or Ctrl+Z in the editor takes them back.
- If the project's own settings came out best, the window says: "The project’s own settings came out best: there is nothing to apply." If the evolution found nothing better than the project but the random search did, the window names that copy and offers "Pick #N".
- **"Export .py"** saves the network with that copy's settings as a PyTorch file ([export](train/export)). The file name ends in "-hybrid-N.py".
- **"Journal JSON"** and **"Journal CSV"** save the journal as hybrids-journal.json and hybrids-journal.csv, a row for every copy.

### Final check on the test

The button works once the search is over or stopped, the evolution has at least one trained copy, and the project has a test part.

There are three contestants: the project's settings (the ones the search started from), the evolution's best copy and the random search's best copy. Each trains anew on 3 new seeds, with the project's full budget — its epochs, not "Epochs of a copy". A new seed changes the starting weights and the order of the batches; the rows and the split stay the search's. The score is taken on the test rows the search never saw. A contestant with the very settings of another does not train again: "the very settings of the project: not trained again".

The table has a row for each contestant, a column for each seed, then "Mean" and "Spread" — the best score minus the worst, over the seeds. Below are three verdicts: the evolution against the project, the random search against the project, the evolution against the random search. The window says "beats" or "loses to" only when the means differ by more than the spread between the seeds (the wider of the two). Otherwise it says they are "within the spread between the seeds … it may be the luck of a seed". A verdict needs at least two finished seeds.

The window reminds you: "The test rows are opened once, at the end. Picking settings by these numbers and checking again would turn the test into one more validation part, and its numbers would flatter."

If the data or its split changed since the search (the dataset, the rows, "Check on new data", "Final test" or the seed), the check refuses: the test rows may have been among the rows the search chose on, so a new search is needed. If the network has another number of parameters since the search, the window warns: "The network changed since the search (parameters: … then, … now): the check trains the network as it is now."

## Limits

- **The network does not change.** The search touches only the learning rate, the batch, the optimizer, the decay and the shares of the Dropouts already in the graph. Every copy has the same layers, sizes and connections. The number of rows (Samples, [samples](train/samples)) does not change either.
- **Only networks that answer with a class or a number.** "Hybrids tune a network that answers with a class or a number; a network that makes pictures (an autoencoder, diffusion) is not supported yet".
- **A validation part is needed.** Without one the window says: "the search compares the copies on rows they never trained on: set «Check on new data» above 0 % and start again". If there are so few rows that the validation part comes out empty, the search stops at the first copy.
- **No test part, no final check.**
- **Copies train one at a time, and that takes a while.** By default it is 75 trainings. The window tells how long the whole search takes after the first copy.
- **A win is not guaranteed.** The best of many copies on the validation part usually looks better than it really is. That is why the final check decides, and its result may be "within the spread".
- **A search cannot go on from where it stopped.** A stopped search can only start over.
- **The full version only.** The online version, with no server, has no Hybrids button ([the online version](start/static-site)).

## How it works

1. **The plan.** While open, the window asks the server what can be tuned in this project: the knobs, their values in the project, the ranges, the validation and test shares. Problems (no validation part, an unsuitable network) show up at once, before the start.
2. **The first generation.** The copy with the project's settings — shared by the evolution and the random search — plus ("Copies in a generation" − 1) copies with random settings.
3. **A copy** is the project's graph with the copy's settings. Copies train one at a time, with the same epochs and steps, on the same rows, with the same split and the same project seed — so with the same starting weights. They neither save the project's checkpoints nor resume from them ([checkpoints](train/checkpoints)). The score is the accuracy or R² on the validation part. The search never reads the test rows.
4. **The next generation.** The best copies go on as they are. Children fill the other places: a parent wins a tournament, a second parent comes with the chance in "Two parents, %", then come the mutations. A child that repeats one of the evolution's copies changes one more setting, up to 20 tries.
5. **The random search.** After each generation it trains as many new copies as the evolution trained in that generation. Every setting is drawn at random over its whole range. The random search has its own random numbers, apart from the evolution's.
6. **The best copy** has the highest validation score; of equal ones, the one trained earlier.
7. **The final check** trains the three contestants on new seeds and compares the means against the spread, as above.

## Examples

### Simple example: tuning the training for MNIST {#example-simple}

A network with one hidden layer and a Dropout. Training as in a new project: 3 epochs, rate 0.01, batch 64, Adam. 4,000 rows, validation 20 %, test 10 %.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "hidden", "type": "Linear", "params": {"out_features": 64}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "drop", "type": "Dropout", "params": {"p": 0.5}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "flat"], ["flat", "hidden"], ["hidden", "act"], ["act", "drop"], ["drop", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "epochs": 3, "lr": 0.01, "batch_size": 64, "samples": 4000, "optimizer": "adam", "val_fraction": 0.2, "test_fraction": 0.1},
  "expect": {"params": 50890, "out": [10], "shapes": {"flat": [784], "hidden": [64]}}
}
```

50,890 parameters: 784 · 64 + 64 = 50,240 in the first [Linear](layer/Linear) and 64 · 10 + 10 = 650 in the second.

1. Open Hybrids. "What is tuned" has five knobs: "Learning rate", "Batch size", "Optimizer", "Weight decay" and "Dropout: drop probability" with the node's name. Leave them all ticked.
2. Leave "Budget" as it is: "Copies to train: the evolution 38, the random search 38, in all 75".
3. In "Honesty", check that the copies are compared on 20 % of the rows and that the test — 10 % — is not read.
4. Press "Start the search". After the first copy the window tells how long the whole search takes. Watch the chart: does the evolution's line beat the random search's?
5. When the search is over, compare the summary: the evolution's best, the random search's best, the project's settings.
6. Press "Final check on the test". Up to 9 networks train: 3 contestants on 3 seeds. Read the verdicts below the table.
7. If the evolution "beats" the project on the test, press "Apply the best settings". If the result is "within the spread", that is an honest answer: on this data the settings found are no better than the project's, and there is no point applying them.

### Advanced example: a narrow search, short copies and the lineage {#example-advanced}

A network with two Dropouts. The project trains 5 epochs, rate 0.001, batch 64, Adam. 4,000 rows, validation 20 %, test 20 %.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
    {"id": "flat", "type": "Flatten", "params": {}},
    {"id": "h1", "type": "Linear", "params": {"out_features": 128}},
    {"id": "a1", "type": "ReLU", "params": {}},
    {"id": "d1", "type": "Dropout", "params": {"p": 0.3}},
    {"id": "h2", "type": "Linear", "params": {"out_features": 64}},
    {"id": "a2", "type": "ReLU", "params": {}},
    {"id": "d2", "type": "Dropout", "params": {"p": 0.3}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "flat"], ["flat", "h1"], ["h1", "a1"], ["a1", "d1"], ["d1", "h2"], ["h2", "a2"], ["a2", "d2"], ["d2", "fc"], ["fc", "out"]],
  "train": {"dataset": "mnist", "epochs": 5, "lr": 0.001, "batch_size": 64, "samples": 4000, "optimizer": "adam", "val_fraction": 0.2, "test_fraction": 0.2},
  "expect": {"params": 109386, "out": [10], "shapes": {"h1": [128], "h2": [64]}}
}
```

109,386 parameters: 784 · 128 + 128 = 100,480, 128 · 64 + 64 = 8,256 and 64 · 10 + 10 = 650.

1. Open Hybrids. There are six knobs: two of them are "Dropout: drop probability", each with its own node's name.
2. Untick "Batch size" and "Weight decay": every copy keeps the batch of 64 and the project's decay.
3. For "Learning rate", set From 0.0003 and To 0.01.
4. For "Optimizer", leave only Adam, AdamW, NAdam and RAdam ticked.
5. For both Dropout knobs, set To 0.6.
6. In "Budget", set "Copies in a generation" 12, "Generations" 4, "Best that go on unchanged" 3, "Epochs of a copy" 1. The line below reads "Copies to train: the evolution 39, the random search 39, in all 77" (12 + 3 × 9 = 39).
7. Open "The evolution in detail": "A parent is the best of" 4, "A setting changes, %" 40.
8. Start the search. When it is over, below the cards is the lineage of the evolution's best copy: each setting shows whether it was drawn at random or changed by a mutation, and in which copy. Click the copies under "Ancestors" to follow the lineage back to the first generation.
9. The copies trained for 1 epoch, but the final check trains for 5, as in the project. The winner of short copies may lose in full training, and only the test shows it. Press "Final check on the test".
10. Save "Journal CSV" to study the search in a spreadsheet, and "Export .py" to get the network with the settings of the copy whose lineage is shown.
