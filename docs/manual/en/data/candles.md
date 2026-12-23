---
id: data/candles
title: Candles
summary: Price candles from your table: the network looks at a window of the last candles and learns to guess the price's direction or return — a learning example, not a trading system and not financial advice.
group: data
order: 60
keywords: candles, свечи, price series, ценовой ряд, time series, временной ряд, OHLCV, CSV, exchange, биржа, direction, направление, return, доходность, window, окно, RSI, SMA, EMA
---

## What it is

Candles reads your table as a price series. A candle is the price over a stretch of time (a minute, an hour, a day): its open, high, low and close, and the volume traded. The network gets a window of the last few candles and learns to tell what the price does a few candles later: whether it goes up or down (the direction), or by how much it changes (the return, in percent).

> This is a learning example, not a trading system and not financial advice. Nothing here places orders or touches a wallet. What it teaches is something else: how a network reads a series, and how easy it is to fool yourself.

The table is the same one [Your data](data/custom) uses: you open it from a CSV in the Data window, and the project keeps it.

## Why you need it

- **To see how a network reads a time series.** A window of the past, the features of every candle, a label from the future — the chart shows it all.
- **To learn honest testing.** The parts are split in time order, not shuffled. The windows where two parts meet are left out. The result is compared with a plain baseline: "always the most frequent answer" or "always the average return".
- **To see how easy it is to fool yourself.** On prices, a network often does no better than the baseline. That is a normal, honest result, not a mistake in the settings.

## How to use it

1. On the right, in the Training section, under Data, pick "Candles" in the Dataset field ([Dataset](train/dataset)).
2. Press Data. The Training data window opens: the candle panel on top, the table below it ([The Candles window](window/candles)).
3. Open a CSV of candles with "Open a file" (or Paste).
4. Under Columns, check that the time and the close were found ([Columns](window/candles#columns)). If a name was not recognised, pick the column in the list yourself.
5. Under "Windows and the label", set ["Candles in a window"](window/candles#lookback), ["Period"](window/candles#period), ["Candles ahead"](window/candles#horizon) and what to ["Learn"](window/candles#target). A direction has ["Flat within"](window/candles#threshold), a return has ["Error"](window/candles#loss). Below them come ["Features of a candle"](window/candles#features) and the ["Leave out the windows across a gap in time"](window/candles#skip_gaps) box.
6. Fit the network. The line "A window: 32 × 4 = 128 numbers (candles × features)" says whether the Input fits, and the "Input 128" and "Input [32, 4]" buttons fix it. If there are too few outputs, "Give it 2" fixes the last layer.
7. Look at the facts and the chart ([Chart](window/candles#chart)): how many candles and windows, the gaps in time, the parts with their dates, the warnings.
8. Press Train. The training results get a "Show on the candle chart" button: it opens the Data window and predicts the held-out period right away. The panel's "Predict the held-out period" button does the same.

### Preparing the table

- **A time and a close are needed.** The open, high and low are worth having: without them they equal the close, and the range and body features become zeros. A volume is needed when the volume feature is ticked (it is by default).
- **The window recognises the column names by itself**, whatever their case, underscores, hyphens or Finam's angle brackets (`<CLOSE>`):
  - time: time, date, datetime, date time, timestamp, open time, opentime, ts, t, begin, start, время, дата, дата время, дата и время;
  - open: open, o, open price, открытие, откр;
  - high: high, h, high price, max, максимум, макс;
  - low: low, l, low price, min, минимум, мин;
  - close: close, c, close price, last, price, закрытие, закр, цена;
  - volume: volume, vol, v, volume base, объём, объем.
- **A date and a time in two columns** join into one moment: a date, day or дата column and a time or время column. That is how Finam and MetaTrader export them.
- **The time** can be a date (2024-03-01 10:00, 01.03.2024 10:00), a number of seconds, milliseconds or microseconds since 1970 (as exchanges export it), 20240105 (Finam), or 2024.01.05 and 2024/01/05 (MetaTrader). A time of day can be 10:00, 10:00:05 or digits: 100000 (hhmmss), and hhmm when the column's numbers never pass 2359.
- **Prices** may use a decimal comma and spaces between the digit groups.
- **The order of the rows does not matter.** The candles are sorted by time, and the panel says the table was not in order.
- **What is left out.** Rows with no time or no positive close. Of the rows with the same moment, the first one stays. An empty open, high or low is taken as the close, an empty volume as zero. The panel says how many rows went.

A format that reads with no fixing:

```text
time,open,high,low,close,volume
2024-03-01 10:00,101.2,101.9,100.8,101.5,1520
2024-03-01 11:00,101.5,102.4,101.3,102.1,1830
2024-03-01 12:00,102.1,102.2,101.0,101.4,1410
```

### The window and the label

- **"Candles in a window"**: how many of the last candles the network sees before it answers. 32 by default. The list offers 8, 16, 24, 32, 48, 64 and 128; anything from 2 to 512 is allowed.
- **"Features of a candle"**: which numbers each candle gives: return, log price, volume, range, body, vs SMA, vs EMA, RSI, volatility. By default: return, range, volume and RSI.
- **"Period"**: how many candles SMA, EMA, RSI and volatility are counted over. 14 by default, 2 to 200 allowed.
- **"Candles ahead"**: how many candles after the window the label looks. 1 by default, 1 to 500 allowed.
- **"Learn"**: "the direction" (classes) or "the return, %" (one number, a regression).
- **"Flat within"** (for a direction). "none: up or down" makes two classes. A threshold of ±p % makes three: down, flat, up.
- **"Error"** (for a return): "squared (MSE)" or "absolute (MAE)".

### A network to fit the window

- **The Input.** A window is "candles in a window" × "number of features" numbers, and the Input must take exactly that many. A flat input [128] fits, so does a sequence [32, 4] (candles × features), and so does the [4, 32] layout for a [Conv1d](layer/Conv1d): every feature is a channel, and the candles run along time. For such an Input the server swaps the window's axes itself.
- **The outputs.** For a direction, the last layer needs at least as many outputs as there are classes: 2 without a threshold, 3 with one. For a return, exactly one output.

### Predict the held-out period

The panel's button works once the network has trained on candles. It runs the network trained last over the test period, or over the validation period when there is no test, window by window. The answers land on the chart, marked right and wrong.

Next to them stands the baseline to beat:

- **a direction:** "always the training part's most frequent class". The note gives the share the network got right and the baseline's. If the network does no better than the baseline, the panel says so. If it does better by less than 2 · √(p(1 − p) / n), where p is the baseline's share right and n the number of windows, the panel says it is within chance: over that many windows, a share wanders that much by itself. The "happened → said" table shows what the network takes for what;
- **a return:** the network's R² against the R² of "always the training mean return", the share of signs it got right, and the average error in percent.

The panel warns when the weights trained on other candles or other settings (some of these windows may have been among their training windows), and when the held-out period has fewer than 20 windows.

## Limits

- **A table holds up to 10,000 rows**, so up to 10,000 candles.
- **At least 20 windows are needed.** Otherwise training asks for more candles, or a shorter window, period or horizon. On an exchange with sessions, every night and weekend is a gap, and no window may fit between two of them. The message then suggests unticking the gap box or taking longer candles.
- **The Samples field** ([Samples](train/samples)) takes the newest windows. When more windows could train, the panel says how many were taken.
- **Exactly zero is "down".** Without a threshold, only a rise counts as "up", and a candle whose price did not change goes to "down".
- **The log price feature** learns price levels. If the held-out period's prices leave the training period's range, the panel warns that returns carry over better.
- **Imbalanced classes.** If one class is 5 percentage points or more above an even share of the training windows, the panel says what share "always this class" gets right. That is the score to beat, not the even share (50 % for two classes).
- **There is no Try it** for candles: the held-out period is looked at in the panel. [Inside the model](result/inside) has only the Weights tab.
- **The online version without a server.** The table, the panel's settings and the check of the Input and outputs work in the browser. The columns found, the facts, the parts, the warnings and the chart are worked out by the server, so they do not show there, and the Columns lists say "not found" even when a name fits. Training happens in [Google Colab](train/colab): the task file carries the table and the candle settings along ([The online version](start/static-site)).

## How it works

1. **Candles.** The server finds the columns, reads the time, leaves out bad and repeated rows and sorts the candles by time.
2. **Gaps.** The usual step is the median step between candles. A step longer than 3.5 usual steps is a gap in time. A weekend between daily candles (3 days) is not a gap.
3. **Features** of each candle come from it and the candles before it only:

| Feature | Formula |
|---|---|
| return | ln(close / previous close) |
| log price | ln(close) |
| volume | ln(1 + volume) |
| range | (high − low) / close |
| body | (close − open) / open |
| vs SMA, vs EMA | close / mean − 1 (simple or exponential, over the Period) |
| RSI | Wilder's RSI / 100 − 0.5, from −0.5 to 0.5 |
| volatility | the spread of the returns over the Period |

4. **The label** is the return h candles later, in percent:

```python
r = 100 * (np.log(close[t + h]) - np.log(close[t]))
# a return: label = r
# a direction without a threshold: 1 ("up") if r > 0, else 0 ("down")
# with a threshold p: 2 ("up") if r > p; 0 ("down") if r < -p; else 1 ("flat")
```

5. **Windows.** A window ends at candle e and holds the candles from e − L + 1 to e. It can train if all its candles have their features known (the first candles of the series have none yet), its label is known (the last h candles have none yet), and, with the box ticked, there is no gap inside the window or before its label.
6. **Parts in time order.** The oldest windows train, then come "new data" (validation, [Validation](train/validation)), and the newest are the test ([Final test](train/final-test)). Before each held-out part, h windows are left out: their labels look into the next part. The panel counts them as "left out between the parts".
7. **Scale.** Every feature is brought to a z-score over the candles of the training windows. The held-out windows take no part in it.
8. **Training.** A direction is ordinary classification. For a return, the target is brought to the training windows' mean and spread while training, and the answers are turned back into percent.

## Examples

### Simple example: the direction one candle ahead {#example-simple}

The default settings: 32 candles in a window, four features (return, range, volume, RSI), the label is the direction one candle ahead, with no threshold. A window is 32 × 4 = 128 numbers, and there are two classes. Hence the network:

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [128]}},
    {"id": "h1", "type": "Linear", "params": {"out_features": 64}},
    {"id": "a1", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 2}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "h1"], ["h1", "a1"], ["a1", "fc"], ["fc", "out"]],
  "train": {"dataset": "candles", "epochs": 20, "lr": 0.001, "samples": 10000},
  "expect": {"params": 8386, "out": [2], "shapes": {"h1": [64]}}
}
```

That is 8,386 parameters: 128 · 64 + 64 = 8,256 in the first layer and 64 · 2 + 2 = 130 in the second. Samples at 10,000 takes every window: no more candles fit in a table.

1. Open the example, press Data and open a CSV of candles.
2. Check the Columns and the line "A window: 32 × 4 = 128 numbers": it should say "the Input fits".
3. Press Train, then "Predict the held-out period".
4. Compare the share the network gets right with the "always the most frequent class" baseline. Most often the difference turns out to be within chance. That is what this example teaches.

### Advanced example: three classes and a convolution along time {#example-advanced}

Set in the panel: "Candles in a window" 64, "Candles ahead" 5, "Flat within" ±0.2 %. Add "vs EMA" and "volatility" to the four features. A window is 64 × 6 = 384 numbers, and there are three classes: down, flat, up.

The Input here is [6, 64]: six features are the channels, 64 candles are the time. The [Conv1d](layer/Conv1d) slides its filter over five neighbouring candles across all the features at once, and the second convolution, with stride 2, halves the series.

```mlc-graph
{
  "nodes": [
    {"id": "in", "type": "Input", "params": {"shape": [6, 64]}},
    {"id": "c1", "type": "Conv1d", "params": {"out_channels": 16, "kernel_size": 5, "stride": 1, "padding": 2}},
    {"id": "r1", "type": "ReLU", "params": {}},
    {"id": "c2", "type": "Conv1d", "params": {"out_channels": 32, "kernel_size": 5, "stride": 2, "padding": 2}},
    {"id": "r2", "type": "ReLU", "params": {}},
    {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}}
  ],
  "edges": [["in", "c1"], ["c1", "r1"], ["r1", "c2"], ["c2", "r2"], ["r2", "fc"], ["fc", "out"]],
  "train": {"dataset": "candles", "epochs": 30, "lr": 0.001, "samples": 10000},
  "expect": {"params": 6163, "out": [3], "shapes": {"c1": [16, 64], "c2": [32, 32]}}
}
```

That is 6,163 parameters: 496 and 2,592 in the convolutions, 3,075 in the [Linear](layer/Linear), which reads 32 × 32 = 1,024 numbers.

The panel's buttons offer "Input 384" and "Input [64, 6]". Neither suits a convolution: with [64, 6], the Conv1d takes the 64 candles for channels and the 6 features for time. Nothing fails, but the axes lose their meaning. That is why the example's Input is [6, 64] already.

With a horizon of 5, five windows are left out before validation and five before the test. The ±0.2 % threshold makes "flat" a frequent class: see what share "always flat" gets, and whether the network beats it.
