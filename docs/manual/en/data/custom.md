---
id: data/custom
title: Your data
summary: Your own table from CSV, TSV or JSON: you wire its columns to the network's Input and to the target, and the network learns to give the target — a class or a number.
group: data
order: 50
keywords: your data, ваши данные, table, таблица, CSV, TSV, JSON, columns, колонки, wiring, связи, target, цель, classes, классы, regression, регрессия, one-hot, scale, масштаб, missing values, пустые ячейки
---

## What it is

Your data is a dataset made from a table of your own. A row of the table is one example, a column is one property of it. You make one column the target: the network learns to give its value. The input columns are what it learns that from.

If the target is a category (names or numbers of classes), the network learns to pick the class. That is classification. If the target is a number, the network learns to predict it. That is regression.

The table is kept in the project, next to the network ([Projects](canvas/projects)). You can open it from a file or paste it, fix it right in the window, and save it back as CSV or JSON.

## Why you need it

- **To train a network on your own task.** A plant's species from the size of its leaves, a flat's price from its area and district, a match's result from its statistics — anything that fits in a table.
- **To learn how data is prepared.** The window shows how every column becomes numbers, and catches the usual mistakes by itself: target leakage, peeking into the future, numbers of very different scales, imbalanced classes.
- **To change a built-in dataset.** "Edit as my dataset" makes the rows of a built-in dataset your own table. You edit the copy; the built-in dataset stays as it is.

When not to use it: text has [Your text](data/text), price series have [Candles](data/candles), pictures have [MNIST](data/mnist) and [CIFAR-10](data/cifar10). A column of pictures or free text cannot feed the network's Input.

## How to use it

1. On the right, in the Training section, under Data, pick "Your data" in the Dataset field ([Dataset](train/dataset)).
2. Press Data. The Training data window opens with the table ([The Data window](window/data)).
3. Press "Open a file" (CSV, TSV or JSON) or Paste. "Replace the table" turns the pasted text into the table; "Add the rows" adds it at the end, matching the columns by name.
4. Check the column types. Clicking a column's header opens its panel: Name, Type, "Move left", "Move right", "Make it the class (last)", "Delete the column" ([Column](window/data#column), [Column type](window/data#column_type)).
5. Switch to the Wiring view ([Wiring](window/data#wiring)). Drag columns onto the Input and one onto the Target. Every column's "→ Input" and "→ Target" buttons do the same.
6. Set up the input columns and the target (details below).
7. Fix what is listed under the wiring. Errors must be fixed before training. Many have a button that fixes them, such as "Set the Input to 6" or "Give the last layer 3 outputs".
8. Press Train.

Above the table, the "Training takes …" line says how many rows and features the network gets and what it learns. The split bar shows which rows go to training, to validation and to the final test ([The split](window/data#split)).

### Preparing the table

How to make a table the window reads with no fixing:

- **One row is one example, one column is one property.** It is handy to put what the network should give in the last column: the last one becomes the target by default.
- **The first line names the columns.** The window recognises it by itself: it holds no numbers, and the lines below it do. If the first line holds data, the columns are named x1, x2, …, and the last one label.
- **Any of four separators:** a tab, a semicolon, a comma or a vertical bar. The window picks the one that splits each of the first 50 lines into the same number of fields. A .tsv file is split by tabs. Numbers separated by spaces are read too.
- **Decimal comma.** "3,14" reads as a number when the separator is a semicolon or a tab. With a comma separator, write "3.14".
- **Quotes.** A field in double quotes may hold the separator and line breaks, and "" inside it is one quote, as in any CSV.
- **Empty cells.** Nothing, and also NA, N/A, NaN, null, none and ? (in any case).
- **Dates.** The window reads 2024-03-01, 2024-03-01 14:30, ISO with a time zone (2024-03-01T14:30+03:00), 01.03.2024 and 01.03.2024 14:30.
- **Comments.** Lines that start with # are skipped.
- **JSON.** An array of objects (the keys become columns), an array of arrays, or the editor's own format: `{"columns": [{"name": …, "type": …}], "rows": [[…]]}`.

The window works out each column's type by itself:

| What the column holds | Type |
|---|---|
| At least 90 % of the values are numbers | number |
| The same, but it is the class column (the last one, unnamed or named label, class, target, y, category, метка, класс, цель), with whole numbers from 0 only and at most 50 different ones | category |
| At least 90 % of the values are dates | time |
| Words, at most 50 different ones and at most half of all the values (in the last column one repeat is enough) | category |
| Anything else | text |

You can change the type by hand in the column's panel: number, category, text, time. Cells that do not fit the new type stay as they are and are marked.

### Input and target

By default the target is the last column, and every number and category column before it feeds the Input. Text cannot feed it. Time can, but only when wired by hand.

What the network learns is set by the target's Learn field ([Learn](window/data#task)):

- "from the target": a category gives classes, a number gives regression;
- "classes" or "a number": the same, chosen by hand. Say a column "grade" holds the marks 1–5: the window reads them as numbers and trains a regression. To learn them as five classes, pick "classes".

**Classes.** If every value of the target is a whole number from 0, the classes are those very numbers, from 0 to the largest. The values 0, 1 and 5 make 6 classes: 2, 3 and 4 take their places too. Any other values are numbered in order: the numbers first, smallest first, then the words in the order of their letters.

**An input column** ([Input](window/data#input)) is set up right in the Input list:

- **As** (categories only). "one-hot": a feature for every value, 1 for this row's value and 0 for the others. "a number": one feature, the value's place in the list (0, 1, 2, …). One-hot is usually better: a number makes up an order the categories do not have.
- **Scale** (numbers, time, and a category fed as a number): "as is", "0…1 (min-max)" or "z-score" (subtract the mean, divide by the spread). The minimum, maximum, mean and spread come from the training rows only.
- **Empty cells:** "not allowed" (the default: training does not start while the column has empty cells), "mean", "median", "most frequent", "zero", "drop the row". The fill is worked out on the training rows too. For a category, "mean" and "median" take the most frequent value, and "zero" leaves all its flags at 0.
- **log(1+x)** (numbers only): take log(1 + x) first. It helps long-tailed columns, where a few values are far bigger than the rest: incomes, prices, views. The log takes no values below zero ([log(1+x)](window/data#log)).

**The target** ([Target](window/data#target)). Rows without a target do not train. For a regression the target must be a number, and an Error field appears ([Error](window/data#loss)): "squared (MSE)" punishes big misses harder, "absolute (MAE)" is calmer about rare outliers.

### A network to fit the table

- **The Input** takes exactly as many numbers as the inputs give features: a number or a time gives one, a one-hot category one per value, a category fed as a number one. The row of features is laid out in the [Input](layer/Input#shape)'s shape, so both [6] and [2, 3] fit. A flat input is the usual choice. The Input's header shows the count, such as "6 features of 6".
- **The output.** For classes, the last layer needs at least as many outputs as there are classes. For a number, exactly one output.

### The wiring checks

The list under the wiring updates after every edit. Errors keep training from starting:

- no target, or no column feeding the Input;
- a column that is both an input and the target;
- free text on the Input;
- empty cells with "Empty cells: not allowed";
- the log on a column with negative numbers;
- features that do not match the Input, more classes than outputs, a regression without exactly one output.

Warnings do not stop training, but they name the usual traps:

- **one value in the whole column**, which tells the network nothing;
- **a column wired twice**, or one that **repeats another** cell by cell;
- **target leakage:** an input too much like the target. For a number, a correlation of 0.98 or more. For classes, every value of the input always gives the same class. The network copies such a column instead of learning the rule, and new data will not hand it that hint;
- **peeking into the future:** in a table with a time column, an input matches the target 1–3 rows later;
- **different scales:** the features' typical sizes differ 10 times or more, and the numbers are fed as they are. "Scale every number (z-score)" turns the z-score on for every number and time;
- **imbalanced classes:** the largest class is 5 times the smallest or more.

Notes: a class with fewer than 5 rows (the validation and test parts may get none of it), and how many rows do not train.

### Edit as my dataset

With a built-in dataset chosen, the Data window shows its rows to look at only. "Edit as my dataset" copies them into your own table and switches the Dataset to "Your data":

- every feature becomes a number column (x1, x2, …; for pictures a pixel's brightness from 0 to 1, p1, p2, …; for tokens their ids, t1, t2, …);
- the class becomes a category column, label (for tokens, next);
- the wiring is the dataset's: every feature to the Input as it is, the class as the target.

If the project has a table of its own already, the editor asks before replacing it. "Your text" has no such button.

## Limits

- **Size.** Up to 10,000 rows, 1,000 columns and 1,000,000 cells. With 200 columns, 5,000 rows fit. Extra rows are left out on reading, and the window says so.
- **A copy of a built-in dataset** meets the same limits. CIFAR-10 (3,072 numbers in a row) cannot be copied. MNIST has 785 columns, so a copy holds at most 1,273 rows.
- **Column names** are all different, 1 to 120 characters long.
- **Only number, category and time** can feed the Input.
- **Samples** ([Samples](train/samples)) does not apply to a table: every row with a target trains.
- **Few rows, little validation.** With fewer than 20 held-out rows, the training results warn that each row moves the accuracy a lot, and there is no verdict ([Validation](train/validation)).
- **Try it** takes one value per input column, separated by ";" ([A row of values](result/try#row)).
- **The online version without a server.** The table, its editing, the wiring and its checks all work in the browser. The split bar is worked out by the server, so it does not show there. "Edit as my dataset" needs the server too. Training happens in [Google Colab](train/colab): the task file carries the table and the wiring along ([The online version](start/static-site)).

## How it works

Before training, the server turns the table into numbers:

1. **Rows.** It keeps the rows with a target (for a regression, a number in the target) and without empty cells in the columns set to "drop the row".
2. **The target** becomes class numbers or plain numbers.
3. **Parts.** The rows are split exactly as training will split them: training, validation and test ([Validation](train/validation), [Final test](train/final-test)). Each class is shared out among the parts in its own proportion. Numbers are first sorted into bins of similar values (up to 5 bins), so that every part gets low, middle and high ones.
4. **Features.** Every input column becomes one feature or several. Everything taken from the data (the mean, the median, the minimum, the maximum, the spread, the most frequent value) is worked out on the training rows only. That keeps validation honest: the network does not see it even through a scale.
5. **The row of features** is joined in the order of the Input's columns and laid out in the Input's shape.
6. **Regression.** While the network learns, the target has the training rows' mean subtracted and is divided by their spread. The network's answers are turned back into the target's units.
7. **Memory.** Everything learned about the table (the category lists, the fills, the scales) is kept with the run. That is how Try it encodes a new row exactly the same way.

A time becomes the number of days since the earliest moment in its column. A number's z-score looks like this:

```python
mean = x[train].mean()        # the training rows only
std = x[train].std() or 1.0
x = (x - mean) / std          # applied to every row
```

## Examples

### Simple example: fruit by weight, length and colour {#example-simple}

A table of 18 rows. Copy it and paste it into the Data window: Paste → "Replace the table".

```text
weight,length,colour,fruit
182,8,red,apple
165,7,green,apple
201,9,red,apple
158,7,red,apple
190,8,green,apple
,8,red,apple
120,19,yellow,banana
135,21,yellow,banana
118,18,green,banana
142,22,yellow,banana
127,20,yellow,banana
131,19,green,banana
231,8,orange,orange
208,8,orange,orange
245,9,orange,orange
196,7,orange,orange
222,8,orange,orange
214,9,orange,orange
```

The window reads "weight" and "length" as numbers, "colour" and "fruit" as categories. "fruit" becomes the target, with three classes: apple, banana, orange. The Input gets "weight", "length" and four one-hot flags of "colour": 6 features. Hence the network: 6 inputs, three outputs.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [6]}},
    {"id": "hidden", "type": "Linear", "params": {"out_features": 16}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "hidden"], ["hidden", "act"], ["act", "fc"], ["fc", "out"]],
  "train": {"dataset": "custom", "epochs": 100, "lr": 0.01, "batch_size": 8},
  "expect": {"params": 163, "out": [3], "shapes": {"hidden": [16]}}
}
```

That is 163 parameters: 6 · 16 + 16 = 112 in the first [Linear](layer/Linear) and 16 · 3 + 3 = 51 in the second.

1. Open the example, press Data and paste the table.
2. Go to the Wiring view. It lists an error: "weight" has one empty cell. Set "weight" to "Empty cells: median", or press "Fill with the mean".
3. It also warns about the scales: a weight is hundreds of grams, a flag is 0 or 1. Press "Scale every number (z-score)".
4. Press Train. Of the 18 rows, 4 go to validation and 2 to the test, so the results warn that few rows are held out. This example shows the preparation, not the accuracy: a real task needs hundreds of rows.
5. In Try it, type "170; 8; red" and press Guess ([Try it](result/try#row)).

### Advanced example: a flat's price, a regression {#example-advanced}

The start of a table: empty cells in "floor", the date of the sale and the price in thousands. For the network to learn anything, it needs hundreds of such rows.

```text
area,rooms,district,floor,sold,price
42.5,1,Centre,5,2024-03-01,9100
61.0,2,North,,2024-03-14,10400
38.2,1,South,2,2024-04-02,6300
75.8,3,Centre,9,2024-04-19,17800
55.1,2,South,,2024-05-07,8200
```

"price" is a number, so "Learn: from the target" picks a regression. Set up the Wiring like this:

- "area", "rooms" and "floor": "Scale: z-score". "floor" also gets "Empty cells: median".
- "district": "As: one-hot". Three districts make three features. With few rows the window may take "district" for text: change the column's type to category.
- "sold" is a time, and a time is not fed to the Input by itself. Drag the column onto the Input by hand and pick "z-score". The date becomes a number of days since the first sale.
- For the "price" target, pick "Error: absolute (MAE)".

That makes 7 features: area, rooms, three district flags, floor, date. One output: the price.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [7]}},
    {"id": "h1", "type": "Linear", "params": {"out_features": 32}},
    {"id": "a1", "type": "ReLU", "params": {}},
    {"id": "h2", "type": "Linear", "params": {"out_features": 32}},
    {"id": "a2", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 1}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "h1"], ["h1", "a1"], ["a1", "h2"], ["h2", "a2"], ["a2", "fc"], ["fc", "out"]],
  "train": {"dataset": "custom", "epochs": 60, "lr": 0.003, "batch_size": 32},
  "expect": {"params": 1345, "out": [1], "shapes": {"h1": [32], "h2": [32]}}
}
```

That is 1,345 parameters: 7 · 32 + 32 = 256, 32 · 32 + 32 = 1,056 and 32 · 1 + 1 = 33.

Instead of accuracy, the results show R² and the average error in the price's units ([Curves and results](result/curves)). R² = 1 means the network gets the price exactly. R² = 0 means it does no better than always naming the average price. In Try it, type "42.5; 1; Centre; 5; 2024-03-01", and the network answers "The network predicts: price ≈ …".
