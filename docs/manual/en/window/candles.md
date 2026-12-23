---
id: window/candles
title: The Candles window — the price series panel
summary: The Candles panel of the Data window: candle columns, the window and its label, features, gaps in time, parts in time order, the chart, the held-out check. A learning example, not a trading system or financial advice.
group: window
order: 40
keywords: candles, candle panel, window, label, features, horizon, threshold, gap in time, candle chart, held-out period, свечи, панель свечей, окно, метка, признаки, пропуск во времени
---

## What it is

The Candles panel is the top of the Data window when the dataset is "Candles". It reads your table as a price series. Each row is a candle: the price over a stretch of time (a minute, an hour, a day) — the open, high, low and close, and the volume traded.

The panel decides how candles become examples for the network. An example is a window of the last few candles, and its label is what the price did a few candles after the window. Below the panel lies the table itself, as in [the Data window](window/data), only without the wiring: the panel sets the input and the target.

The panel's first line is the same caveat the interface shows:

> A learning and research example: how a network reads a price series — and how easy it is to fool yourself. Not a trading system and not financial advice: nothing here places orders or touches a wallet.

## Why you need it

- **To build a time series with no code.** The panel makes the windows, the labels, the candle features and the parts in time order itself, from a few fields.
- **To see exactly what the network sees.** The chart shows the window under the pointer, the candle its label looks at, and where training, validation and the test lie.
- **To check yourself honestly.** After training, the panel runs the network over the held-out period and sets it against a plain baseline. That shows whether the network found a rule or just got lucky.

What candles are, how to prepare the file and which formulas the features use is told in detail in [Candles](data/candles).

## How to use it

1. On the right, in the Training section, pick "Candles" in the Dataset field ([Dataset](train/dataset)) and press Data.
2. Open a CSV of candles with the table's buttons below: "Open a file" or "Paste". With no table yet, the panel says: "Open a CSV of candles below — time, open, high, low, close, volume — as an exchange or a trading terminal exports it."
3. Check "Columns", set up "Windows and the label" and the features, and fit the network to the window.
4. Look at the facts, the parts and the chart. Then train the network and press "Predict the held-out period".

### Columns {#columns}

The "Columns" block is seven lists: Time, Time of day, Open, High, Low, Close, Volume. The first item of each list is what the panel found by name itself: "found: close" or "not found". If the panel got it wrong or found nothing, choose the column in the list.

- **Time and Close are required.** Without them the panel says, for example: "the table has no close column: name it «close» or choose it in Data → Candles".
- **Volume** is needed when the volume feature is ticked.
- **Time of day** is for files that keep the date and the time in two columns, as Finam and MetaTrader do. The panel joins them into one moment itself.
- **Empty cells.** An empty open, high or low counts as the close, an empty volume as zero. Rows with no time, or with a close of zero or less, are not taken.

Which column names the panel knows and which time formats it reads is told in [Candles](data/candles).

### Candles in a window {#lookback}

How many of the last candles the network sees before it answers. The list holds 8, 16, 24, 32, 48, 64 and 128; the default is 32. If the project holds another value (from 2 to 512), it shows up in the list too.

A longer window shows the network more of the past, but it puts more numbers on the Input and leaves fewer usable windows from the same table.

### Period {#period}

How many candles the features "vs SMA", "vs EMA", "RSI" and "volatility" are counted over. The list holds 5, 7, 10, 14, 20, 30 and 50; the default is 14 (from 2 to 200 in a project). With none of those features ticked, the period changes nothing.

Until the series has enough candles for the period, the first candles lack these features. A window holding such a candle is not usable, so the very first candles of the series give no windows.

### Candles ahead {#horizon}

How many candles after the window's end the label looks. The list holds 1, 2, 3, 5, 10 and 20; the default is 1 (up to 500 in a project).

The last candles of the series have no label: their future has not come yet. Also, as many windows as there are candles ahead are dropped before validation and before the test. Otherwise the labels of the last training windows would reach into the held-out period. The panel counts them as "N left out between the parts".

### Learn {#target}

What the network learns to say about the candle that many candles ahead:

- **"the direction"**: classes — "down" and "up", or with a threshold "down", "flat" and "up". With no threshold, "up" means a rise only; if the price did not change, the label is "down".
- **"the return, %"**: one number — how far the price moved, in per cent (through the log: 100 · (ln of the close h candles later − ln of the close now)). That is regression.

The choice sets the network's outputs. For the direction, the last layer needs at least as many outputs as there are classes: 2 or 3. For the return, exactly one. If there are too few outputs, or more than one for the return, the panel says, for example, "The last layer gives 1 output, and this needs 2", with the button "Give it 2".

### Flat within {#threshold}

This field is there only when "Learn" is "the direction". It decides how many classes there are:

- **"none: up or down"** (the default): two classes;
- **±0.05 %, ±0.1 %, ±0.2 %, ±0.5 %, ±1 % or ±2 %**: three classes. A move no larger than the threshold either way is "flat", a rise above it is "up", a fall below it is "down".

This way small moves are not split into "up" and "down". But "flat" may become the most frequent class: then see what share "always flat" gets.

### Error {#loss}

This field is there only when "Learn" is "the return, %":

- **"squared (MSE)"** (the default) punishes big misses harder;
- **"absolute (MAE)"** is calmer about rare sharp jumps of the price.

### Features of a candle {#features}

Toggle buttons: which numbers are taken from each candle of the window. By default return, range, volume and RSI are on.

- **return**: how far the price moved since the last candle;
- **log price**: the price level itself (the log of the close);
- **volume**: the log of 1 + the volume;
- **range**: how wide the candle is: (high − low) / close;
- **body**: how far the price went inside the candle: (close − open) / open;
- **vs SMA**, **vs EMA**: whether the price is above or below its simple or exponential mean over the period;
- **RSI**: the rises against the falls over the period;
- **volatility**: the spread of the returns over the period.

Every feature uses only that candle and the candles before it, never later ones. The formulas are in [Candles](data/candles); a button's tooltip also shows a short formula or a note.

At least one feature must stay: the last one cannot be turned off. A newly ticked feature goes last in the window. The order matters: it is the order of the numbers in the window, and a trained network's weights depend on it.

### Leave out the windows across a gap in time {#skip_gaps}

A checkbox, on by default. A gap in time is where more than 3.5 usual steps pass between neighbouring candles; the usual step is the median step between neighbours. For example, a weekend between daily candles (3 days) is not a gap.

- **On:** a window is not taken if a gap lies inside it or between its end and the candle of its label. That way the network does not read a glued series where the evening runs straight into the next morning. The warnings say how many windows were left out so.
- **Off:** those windows stay, and the panel warns: "Gaps in time: N, the longest M candles long; windows across them are kept."

On an exchange with trading sessions, every night and every weekend is a gap. If the window is longer than a session, hardly any usable windows may be left with the box on. Then, instead of the facts, the window shows a message advising you to untick this box or to take longer candles.

### The window and the network

Below the settings is a line like "A window: 32 × 4 = 128 numbers (candles × features)". Beside it:

- "the Input fits", if the [Input](layer/Input#shape) takes that many numbers;
- otherwise "the Input takes N" and two buttons: "Input 128" (a flat input for [Linear](layer/Linear)) and "Input [32, 4]" (a sequence: candles × features, e.g. for [LSTM](layer/LSTM) or [GRU](layer/GRU)).

An Input of [4, 32] fits as well: the features become channels and the candles run along time, the way [Conv1d](layer/Conv1d) likes it. The server swaps the window's axes itself, as long as the numbers of candles and features differ.

### Facts, parts and warnings

Once the server has read the candles, these appear below the settings:

- **facts:** "2,000 candles", "one every 1 h", "no gaps in time" or "3 gaps in time (the longest: 48 candles)", how many windows are taken, "N left out between the parts";
- **parts:** training, new data and the test — with their first and last dates and the number of windows of each class (for the return, just the number of windows);
- **warnings:** the table was not in time order; rows with no time or price were left out; repeated moments were left out; there are gaps in time; more windows could train than were taken; the held-out prices left the training range (with the log price feature); the classes lean one way — e.g. "Always saying «up» is right in 58% of the training windows: that is the score to beat, not 50%."

### Chart {#chart}

A candle chart with the parts in time order:

- **"In view"**: how many candles are shown at once: 60, 120, 240 or 480; 120 by default.
- **"Along the series"**: a slider to move along the series. At first the newest candles are shown: that is where the held-out period lies.
- **"Labels"**: a checkbox, for the direction only, on by default. Each window's label is marked on its last candle: "up" as a strip at the top, "down" at the bottom, "flat" in the middle.

Each candle is a box from the open to the close and a thin line from the low to the high, coloured "rose" or "fell". The background shows the parts: training, new data, test and "left out" — the windows between the parts.

Move the mouse over the chart: the window ending under the pointer lights up, and so does the candle its label looks at. A line above the chart reads, e.g., "Window up to 03/05/2024 02:00 PM → up after 1 candle". Times are shown in UTC, as the file wrote them.

### Predict the held-out period

The button at the bottom of the panel. It works once the network has been trained on these candles; otherwise a hint beside it says: "Train the network on these candles, then predict the held-out period." The button "Show on the candle chart" in the training results starts the same check.

The panel takes the network trained last and runs it over the windows of the test part (without a test, the validation part), window by window, next to what really happened:

- **the direction:** "A% right over the test period; always «up» would be right B% of the time." The baseline is the most frequent class in training. If the network is no better than the baseline, the panel says so. If it is better, but by less than two "luck" margins, the result is "Within chance: …". Below is the table "happened → said": what the network mixes up with what.
- **the return:** "R² … over the test period (always the training mean return: …); the sign is right …% of the time, off by …% on average."

Under the candles the chart marks "right" and "wrong". For the return, "right" means the sign was guessed: a rise or a fall. The panel warns if the weights were trained on other candles or other settings, and if the held-out period has fewer than 20 windows.

## Limits

- **It is a learning example.** Nothing here places orders or touches a wallet.
- **Up to 10,000 candles:** that is the limit of a table. Extra rows of the file are dropped while reading.
- **Training needs at least 20 windows.** Otherwise a message advises opening more candles or shortening the window, the period or the horizon.
- **The Samples field** in the training settings ([Samples](train/samples)) takes the newest windows. If more windows could train, the panel says how many were taken.
- **There is no "Try it" for candles** ([Try the model](result/try)): a window of scaled candles cannot be typed in by hand. The held-out period is looked at in this panel.
- **The facts, parts, warnings and chart come from the server.** The online version, with no server, has none of them ([the online version](start/static-site)).
- **Times are in UTC**, as the file wrote them.

## How it works

1. **Candles.** The server finds the columns by name (or takes the ones chosen), reads the moments, drops rows with no time or price and repeated moments, and sorts the candles by time.
2. **Gaps.** The usual step is the median step between neighbouring candles. A step longer than 3.5 usual ones is a gap in time.
3. **Features and labels** are worked out for every candle: the features from it and the candles before it, the label from the candle that many candles ahead.
4. **Windows.** A window ends at candle e and holds candles e − L + 1 to e, where L is "Candles in a window". It is usable if every candle in it has its features, it has a label, and — with the box on — no gap lies before the label's candle.
5. **The newest windows.** Of the usable ones, the newest are taken, no more than Samples.
6. **Parts in time order.** The test is the newest windows, validation ("new data") comes before it, and training is the oldest. Their shares come from the fields "Check on new data" and "Final test" ([validation](train/validation), [the final test](train/final-test)). Before each held-out part, as many windows as there are candles ahead are dropped.
7. **Scaling.** Each feature is turned into a z-score: its mean is subtracted and it is divided by its spread. The mean and spread come from all the candles of the training windows; the held-out windows take no part.
8. **The table.** A row of the table below shows the part of the window that ends on that candle. Candles where no window ends have no part.
9. **The period check.** For the direction, the baseline is "always the most frequent training class". The result is "within chance" if the network beats the baseline by less than 2 · √(p(1 − p) / n), where p is the baseline's share right and n the number of windows. For the return, the network is "better" only if its R² is above the baseline's and above zero; the baseline is "always the training mean return".

The PyTorch export ([export](train/export)) takes the same part of the code and builds the same windows.

## Examples

### Simple example: the direction one candle ahead {#example-simple}

The default settings: 32 candles in a window, four features, "the direction" one candle ahead with no threshold. A window is 32 × 4 = 128 numbers, and there are two classes.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [128]}},
    {"id": "hidden", "type": "Linear", "params": {"out_features": 32}},
    {"id": "act", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 2}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "hidden"], ["hidden", "act"], ["act", "fc"], ["fc", "out"]],
  "train": {"dataset": "candles", "epochs": 20, "lr": 0.001, "samples": 10000},
  "expect": {"params": 4194, "out": [2], "shapes": {"hidden": [32]}}
}
```

4,194 parameters: 128 · 32 + 32 = 4,128 in the first [Linear](layer/Linear) and 32 · 2 + 2 = 66 in the second. Samples at 10,000 take every usable window: a table holds no more candles than that.

1. Open a CSV of candles. In "Columns", Time and Close should say "found: …".
2. The line "A window: 32 × 4 = 128 numbers" should say "the Input fits". If not, press "Input 128".
3. Look at the facts: how many candles, what step, any gaps, how many windows. The parts show the dates of training, new data and the test.
4. Move the mouse over the chart: you see a window of 32 candles and, to its right, the candle its label looks at.
5. Train the network and press "Predict the held-out period". Compare the share right with the baseline "always …". If the result is "within chance" or "no better", that is an honest answer, not a fault: over this period the network found no rule.

### Advanced example: hourly candles of an exchange with sessions, and the return {#example-advanced}

A file in Finam's format: the date and the time in two columns, prices with a decimal comma.

```text
<DATE>;<TIME>;<OPEN>;<HIGH>;<LOW>;<CLOSE>;<VOL>
20240105;100000;271,50;272,90;270,80;272,10;15200
20240105;110000;272,10;273,40;271,90;273,00;11800
20240105;120000;273,00;273,10;271,60;271,90;9400
```

1. Open the file. The exchange does not trade round the clock, so every night and every weekend is a gap in time. A window of 32 hourly candles is longer than a trading day, and with the box "Leave out the windows across a gap in time" on, no usable windows are left. Instead of the facts and the chart, the window shows a message: the gaps in time (nights, weekends or breaks) leave no windows; untick the box or take longer candles. Until the server has made the windows, the "Columns" lists say "not found".
2. Pick one of the two. Untick the box: the windows run across the nights, as if the evening and the next morning stood side by side, and the panel warns "windows across them are kept". Or take daily candles: the weekends between them are not gaps.
3. Once there are windows, "Columns" shows Time "found: <DATE>" and Time of day "found: <TIME>". The other columns are found by themselves too.
4. Set "Learn: the return, %", "Error: absolute (MAE)", "Candles ahead: 3". Add "volatility" to the features: it goes fifth.
5. A window is now 32 × 5 = 160 numbers. Press "Input [32, 5]": the network below reads the window candle by candle. If the last layer has more than one output, press "Give it 1".
6. Before validation and the test, 3 windows each are dropped: the facts show "6 left out between the parts".
7. Train the network and press "Predict the held-out period". The result is the network's R² against the R² of "always the training mean return", the share of signs guessed, and the average miss in per cent.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [32, 5]}},
    {"id": "lstm", "type": "LSTM", "params": {"hidden_size": 32}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 1}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "lstm"], ["lstm", "fc"], ["fc", "out"]],
  "train": {"dataset": "candles", "epochs": 30, "lr": 0.001, "samples": 10000},
  "expect": {"params": 5025, "out": [1], "shapes": {"lstm": [32]}}
}
```

5,025 parameters: 4 · 32 · (5 + 32 + 2) = 4,992 in the [LSTM](layer/LSTM) and 32 + 1 = 33 in the Linear. The LSTM reads the 32 candles in order and hands on its state after the last one — 32 numbers — and the Linear turns them into one number: the return.
