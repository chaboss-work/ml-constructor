---
id: window/data
title: The Data window — the table and its wiring to the network
summary: The Training data window: look through, search and filter a dataset's rows, edit your own table, see how it splits into parts, and choose which columns feed the network and which is the target.
group: window
order: 30
keywords: data, data window, table, columns, column type, wiring, input, target, filter, search, split, chart, CSV, JSON, данные, таблица, колонки, связи, цель, разбиение
---

## What it is

The Training data window shows the rows the network learns from. A row is one example, a column is one property of it.

The rows of a built-in dataset can only be looked at, searched and filtered. Your own table ("Your data") is opened from a file or pasted right here, edited cell by cell and wired to the network. The wiring is where you decide which columns feed the network and which column the network learns to give. That column is called the target.

The window checks the wiring itself and says what to fix before training. Many problems come with a button that fixes them in one click.

## Why you need it

- **To see your data.** What the columns hold, whether cells are empty, how many rows each class has, which rows go to training and which to validation and the test.
- **To train on your own table** with no programming: a table from a spreadsheet, CSV or JSON becomes training data straight away.
- **To catch mistakes before training.** The target slipped into the inputs, a column gives away an answer from the future, numbers of very different sizes, more classes than the network has outputs.

How to prepare a table, which column types there are and how each column becomes numbers is told in detail in [Your data](data/custom). This page is about the window itself, its buttons and fields.

## How to use it

The window opens with the Data button in the right-hand panel: the Training section, under the Dataset field ([Dataset](train/dataset)). While the graph is empty or a job is running, the button is off.

At the top of the window is a summary: the input's shape, how many features, classes (or "regression") and samples, and how they divide: how many are trained on, how many are held out and how many are kept for the final test.

What comes below depends on the dataset:

- **A built-in one** (say [Gaussian blobs](data/blobs) or [MNIST](data/mnist)): the rows are for looking only. The window fetches them from the server as you scroll. "Edit as my dataset" turns them into your own table and switches the dataset to "Your data". What the copy holds is told in [Your data](data/custom).
- **"Your data"**: your own table, to edit and wire to the network.
- **"Candles"**: the same table, without the wiring: the candle panel sits above it ([the Candles window](window/candles)).
- **"Your text"**: a box for text instead of a table ([Your text](data/text)).

### Your own table: a file, a paste, edits

- **"Open a file"**: CSV, TSV, JSON or .txt.
- **"Paste"**: paste a table as text, for example straight from a spreadsheet. Then "Replace the table" or "Add the rows": the new rows go to the end, and the columns are matched by name.
- **"+ Row"** and **"+ Column"** add an empty row or column at the end.
- **The checkboxes** on the left select rows; "Delete N rows" deletes them.
- **↶ and ↷** undo and redo edits of the table, up to 60 steps.
- **"Save as": CSV or JSON.** JSON keeps the column types too. The file is named after the project.
- **A cell** is edited with a double click: Enter keeps the edit, Esc drops it. A number may be written as 3.14 or 3,14. If the text does not fit the column's type, the cell says "Not a number" or "Not a date".
- **⇅ in a header** sorts the rows by that column: again for the other way, a third time to go back. Sorting changes only what is shown: the order of the rows in the table stays as it was.

The window finds the separator and the line of names itself. If the first line already holds data, the columns are named x1, x2… and the last one label.

### Views: Table, Wiring, Pictures, Chart, Columns {#views}

The switch above the table chooses how the data is shown:

- **"Table"**: the rows as they are. On the right of each row is its part: training, new data or final test.
- **"Wiring"**: which columns feed the network and which column is the target. Only "Your data" has it.
- **"Pictures"**: a grid of pictures with their class. Only datasets of pictures have it: [MNIST](data/mnist) and [CIFAR-10](data/cifar10).
- **"Chart"**: one column of numbers as a line. Only your own table has it, and only with a column of numbers.
- **"Columns"**: a card for every column. A card shows how many values, empty cells and cells that do not fit there are, and how many different values. Numbers also get a histogram, the smallest and largest value, the mean and the spread σ. A category gets bars: how many rows each value has (the 50 most frequent, the rest as "+N more"). When the last column is a category and the parts are known, a table "Each class in each part" follows the cards.

### Search and filters: All parts, All classes, Filter {#filters}

- **"Find in the table…"** keeps the rows holding this text in any cell, whatever its case.
- **"All parts"** is a list of the parts: show only the training rows, only "new data" (validation) or only "final test".
- **"All classes"**, for a built-in dataset: show the rows of one class. The list is there when there are no more than 50 classes.
- **"+ Filter"**, for your own table: a column, a condition and a value. The conditions: =, ≠, <, >, contains, is empty, is filled. "<" and ">" compare numbers and dates; "=" ignores the case of words. There can be several filters: a row must pass them all. The cross removes a filter.

On the right is a count, e.g. "120 of 512 rows". The chart and the row selection work on the rows shown at the moment.

### The split {#split}

The bar "The split" shows how the rows divide into three parts: training, new data (validation) and the final test. It is the very split training makes. Each part shows its number of rows and its share.

The shares come from the training fields "Check on new data" and "Final test" ([validation](train/validation), [the final test](train/final-test)). The parts come from the server, so for your own table the note "The split shows once the table fits the network" means: fix the errors in Wiring first.

Under the bar, above the rows themselves, your own table gets a line on what training takes, e.g. "Training takes 150 rows: 4 features → «species» (3 classes: setosa → 0, versicolor → 1, virginica → 2)." With errors, that place says "N problems to fix before training", with a button "Show the wiring" or "Show". "Show" scrolls the table to the row with the empty cell.

### Column: Name {#column}

A click on a column's name in the header opens the panel Column «…»:

- **"Name"** renames the column. Two columns cannot share a name: "Another column has this name". The wiring follows the new name.
- **"Move left"** and **"Move right"** move the column.
- **"Make it the class (last)"** puts the column at the end. Until you change the wiring, the target is the last column, so this button makes the column the target.
- **"Delete the column"** deletes it, and its wiring with it.

### Type {#column_type}

The type says how the cells of a column are read:

- **number**: feeds the Input as one number;
- **category**: a few values that repeat: class names, colours, districts;
- **text**: free text, which does not feed the Input;
- **time**: dates and moments, e.g. 2024-03-01, 2024-03-01 14:30 or 01.03.2024;
- **picture**: only in built-in datasets of pictures, it cannot be chosen by hand.

The window guesses each column's type itself while reading; the rules are in [Your data](data/custom). If it guessed wrong, choose the type here. Cells that do not fit the new type are not lost: "N cells do not fit the new type: kept as they are and marked."

### Wiring: Table columns {#wiring}

The Wiring view has three zones:

- **"Table columns"**: the columns not used yet. Drag a column onto the Input or the Target, or use its buttons "→ Input" and "→ Target".
- **"Input «…»"**: the columns the network gets its numbers from (in the quotes, the id of the Input node).
- **"Target"**: the one column the network learns to give.

The cross "Leave it out" sends a column back to the first zone. Dragging also changes the order of the input columns: the features are joined into the network's row in that order.

Until you change anything, the default rule holds: the target is the last column, and every "number" and "category" column before it feeds the Input.

Under the zones is a list of checks. An "error" keeps training from starting; a "warning" or a "note" does not stop it but names a common trap. Many come with a fix button: "Set the Input to 4", "Give the last layer 3 outputs", "Fill with the mean", "Take «…» off", "Scale every number (z-score)". When all is well it says: "The wiring is fine: nothing to fix." What exactly is checked is told in [Your data](data/custom).

### Input «…» {#input}

The Input zone's title shows how many features the wired columns give and how many the network's [Input](layer/Input#shape) takes, e.g. "4 features of 4". When the numbers differ they are marked, and the checks hold an error with the button "Set the Input to N".

Each input column has its own settings:

- **"As"** (a category): "one-hot", one feature for each value, or "a number", a single feature.
- **"Scale"** (a number, a time, or a category given as a number): "as is", "0…1 (min-max)" or "z-score".
- **"Empty cells"**: what empty cells become: "not allowed", "mean", "median", "most frequent", "zero" or "drop the row".
- **"log(1+x)"** (a number): see below.

The minimum, maximum, mean and spread used to scale and fill come from the training rows only. That keeps the validation honest.

### log(1+x) {#log}

Input columns of numbers have a checkbox "log(1+x)". It replaces each value x with log(1 + x) before scaling. That helps long-tailed columns, where most values are small and a few are huge (incomes, prices, views): after the log the huge values stop drowning out the rest.

The log takes no values below zero. If there are any, the checks hold an error with the button "Turn the log off".

### Target {#target}

The Target zone holds one column: what the network learns to give. Rows with an empty target do not train. Under the target it says what that makes: "2 classes: cat → 0, dog → 1" or "a number to predict — regression".

For classes, the network's last layer needs at least as many outputs as there are classes; for a number, exactly one output. If that is not so, the checks offer "Give the last layer N outputs".

### Learn {#task}

The field "Learn" under the target chooses the task:

- **"from the target"**: by the column's type: a category makes classes, a number makes regression;
- **"classes"**: learn to pick a class, even when the target is written as numbers (marks from 1 to 5, say);
- **"a number"**: learn to predict a number.

### Error {#loss}

The field "Error" shows up only when the network learns to predict a number:

- **"squared (MSE)"**: the mean square of the misses. It punishes big misses harder. The default.
- **"absolute (MAE)"**: the mean miss with no square. It is calmer about rare outliers.

### Chart: Value and Along {#chart}

The Chart view draws one column of numbers as a line:

- **"Value"**: which column to draw. By default the first column of numbers.
- **"Along"**: what goes along the horizontal axis: "row number", or a column of numbers or of time. If the table has a time column, that is the default.

Beside them is the number of points drawn. Only the rows shown are drawn: the search, the filters and the part chosen act on the chart too. Empty cells are skipped. With a great many points, each column of pixels keeps its lowest and highest point, so spikes are not lost.

## Limits

- **The size of your own table:** up to 10,000 rows, 1,000 columns and 1,000,000 cells. Extra rows are dropped while reading, and the window says so. A file with more than 1,000 columns is not read.
- **A built-in dataset is not edited.** Its rows are made, not stored. To edit them you need a copy: "Edit as my dataset". "Your text" has no such button.
- **Only "Your data" has the wiring.** For candles, the input and the target come from [the candle panel](window/candles).
- **The Input** takes only "number", "category" and "time" columns. A time column is not wired by default: drag it in by hand.
- **The split and the summary at the top come from the server.** Until the table fits the network, no split is shown.
- **The online version** ([the online version](start/static-site)). With no server there are no rows of a built-in dataset, no summary at the top and no split. Your own table, its editing, the wiring and the checks work there too.
- **↶ and ↷** undo only edits of the table, up to 60 steps.

## How it works

**Your own table lives in the browser and in the project.** Reading a file, editing, sorting, the search, the filters, the chart, the column cards and the wiring checks are all worked out right in the browser. The table and its wiring are kept with the project ([projects](canvas/projects)).

**A built-in dataset lives on the server.** The window asks the server for its rows in pages of 100, together with the search, the part and the class. The server makes them the same way it does for training.

**The parts.** The server splits the rows as training does. The final test is set aside first, then validation, and the rest is trained on. Each class goes into each part in its own share. A target of numbers is first sorted into bins of similar values, so every part gets small values and large ones alike. The split depends on the seed: with the same seed the rows split the same way.

**Before training** the server turns the table into numbers by your wiring: a category into one-hot flags or a number, a time into the days since the column's first moment, a number as it is, through the log and the scale. The fills and scales come from the training rows. The result is a row of features laid out in the Input's shape. More in [Your data](data/custom).

## Examples

### Simple example: look through a built-in dataset {#example-simple}

1. Build the network below and choose the dataset "Gaussian blobs" ([Gaussian blobs](data/blobs)). The blobs fit the network: two numbers in, three classes out.
2. Press Data. At the top is the summary: input [2], three classes, how many samples and how they divide.
3. The table has three columns: x1, x2 and label. On the right of each row is its part.
4. Choose "All parts" → "final test". Only the rows the network sees once, at the very end, are left.
5. Open the Columns view. x1 and x2 show a histogram, the smallest and largest value, the mean and σ. label shows bars: how many rows each class has. Below is the table "Each class in each part": how many rows of each class went to training, to new data and to the final test.
6. Press "Edit as my dataset". The rows become your own table, and the dataset becomes "Your data". Now they can be edited, and the Wiring and Chart views have appeared.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [2]}},
    {"id": "hidden", "type": "Linear", "params": {"out_features": 16}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "hidden"], ["hidden", "act"], ["act", "fc"], ["fc", "out"]],
  "train": {"dataset": "blobs", "epochs": 5, "samples": 512},
  "expect": {"params": 99, "out": [3], "shapes": {"hidden": [16]}}
}
```

99 parameters: 2 · 16 + 16 = 48 in the first [Linear](layer/Linear) and 16 · 3 + 3 = 51 in the second.

### Advanced example: sales by day and a column from the future {#example-advanced}

The table: a shop's sales over 12 days. The column "tomorrow" holds the next day's sales. Someone added it "to be handy", and it is a trap: on the day of a forecast, nobody knows tomorrow's sales yet.

```text
date;temperature;weekend;tomorrow;sales
01.06.2024;21;yes;152;140
02.06.2024;24;yes;96;152
03.06.2024;19;no;101;96
04.06.2024;18;no;88;101
05.06.2024;22;no;110;88
06.06.2024;25;no;123;110
07.06.2024;23;no;160;123
08.06.2024;26;yes;147;160
09.06.2024;20;yes;92;147
10.06.2024;17;no;99;92
11.06.2024;19;no;105;99
12.06.2024;22;no;;105
```

1. Choose the dataset "Your data", press Data, then "Paste", paste the table and press "Replace the table".
2. The window guesses the types: "date" is a time; "temperature", "tomorrow" and "sales" are numbers; "weekend" is a category (two values that repeat). The last column, "sales", becomes the target. It is a number, so the network will learn to predict a number.
3. Open Chart. "Along" already shows "date", and "Value" the first column of numbers. Choose "Value: sales": weekends sell more. Add the filter "weekend = yes", and the chart keeps the four weekend days.
4. Remove the filter and open Wiring. "temperature", "weekend" and "tomorrow" feed the Input; the date does not feed it by itself. The checks show:
   - an error: "tomorrow" has one empty cell — for the last day, tomorrow has not come yet;
   - a warning: "tomorrow" matches the target 1 row later in time, so it peeks into the future;
   - a warning: the numbers' scales differ many times over — "temperature" and "tomorrow" go in as they are, while the weekend flags are 0 and 1.
5. Press "Take «tomorrow» off". The error and the peek into the future are gone. The column stays in the table, but the network does not get it.
6. Press "Scale every number (z-score)". Now three features feed the Input: the temperature and the two weekend flags ("no" and "yes").
7. If the network has another Input or more than one output, press "Set the Input to 3" and "Give the last layer 1 output". A network that fits is below. Above the rows of the table you will see: "Training takes 12 rows: 3 features → «sales» (a number to predict — regression)."

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [3]}},
    {"id": "hidden", "type": "Linear", "params": {"out_features": 16}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 1}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "hidden"], ["hidden", "act"], ["act", "fc"], ["fc", "out"]],
  "train": {"dataset": "custom", "epochs": 50, "batch_size": 4},
  "expect": {"params": 81, "out": [1], "shapes": {"hidden": [16]}}
}
```

81 parameters: 3 · 16 + 16 = 64 and 16 · 1 + 1 = 17. Twelve rows keep the table easy to paste; for the network to really learn, you need hundreds.
