"""Stage 30 — price candles as a time series for a network.

A table of candles (time, open, high, low, close, volume) becomes windows: the features of
the last ``L`` candles, labelled by what the price does ``H`` candles later — up, down or
flat (by a threshold), or the return itself. Everything is causal: a candle's features use
that candle and the ones before it, never after; the split keeps time order and leaves
``H`` windows out before each held-out part, so no training label reaches into the
validation or the test period; the features are scaled by the training windows alone.

The numeric part (below the marker) is self-contained — numpy and torch only — so the
PyTorch export copies it and builds the very same windows. The table reading above it
uses the app's cell parsing.

A learning and research example: not a trading system, not financial advice.
"""

from __future__ import annotations

import math
import re

from .cells import is_missing, time_value

#: the columns a candle table has, in the order they are looked for (``clock``: a time of day
#: in a column of its own, next to a date — Finam's <DATE> <TIME>, MetaTrader's Date Time)
ROLES = ("time", "open", "high", "low", "close", "volume")
_NAMES = {
    "time": ("time", "date", "datetime", "date time", "timestamp", "open time", "opentime", "ts", "t", "begin", "start",
             "время", "дата", "дата время", "дата и время"),
    "open": ("open", "o", "open price", "открытие", "откр"),
    "high": ("high", "h", "high price", "max", "максимум", "макс"),
    "low": ("low", "l", "low price", "min", "минимум", "мин"),
    "close": ("close", "c", "close price", "last", "price", "закрытие", "закр", "цена"),
    "volume": ("volume", "vol", "v", "volume base", "объём", "объем"),
}
_DAY = {"date", "day", "дата"}
_CLOCK = {"time", "время"}
#: a step between candles this many times the usual one is a gap in time (a weekend between
#: daily candles, at three days, is not)
GAP_STEPS = 3.5
_YMD = re.compile(r"^(\d{4})[./](\d{1,2})[./](\d{1,2})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?$")
_HMS = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2})(?:[.,](\d{1,3}))?)?$")


def _norm(name) -> str:
    return re.sub(r"[\s_\-<>\"']+", " ", str(name).strip().lower()).strip()


def find_columns(names) -> dict:
    """Which column holds the time, open, high, low, close and volume — found by name (case,
    underscores and Finam's <ANGLES> aside); None where none fits."""
    keys = [_norm(n) for n in names]
    out: dict = {}
    for role in ROLES:
        cands = {_norm(c) for c in _NAMES[role]}
        out[role] = next((j for j, k in enumerate(keys) if k in cands and j not in out.values()), None)
    day = next((j for j, k in enumerate(keys) if k in _DAY), None)
    clock = next((j for j, k in enumerate(keys) if k in _CLOCK), None)
    out["clock"] = None
    if day is not None and clock is not None:  # the date in one column, the time of day in the next
        out["time"], out["clock"] = day, clock
    return out


def _ms(v):
    """A moment as epoch milliseconds: a date or a time written out, or a number of seconds /
    milliseconds / microseconds since 1970 (as exchanges export them)."""
    if isinstance(v, bool) or is_missing(v):
        return None
    if isinstance(v, str) and re.fullmatch(r"\d{9,17}(?:\.\d+)?", v.strip()):
        v = float(v.strip())  # an epoch number kept as text
    if isinstance(v, (int, float)):
        x = float(v)
        if not math.isfinite(x):
            return None
        if x > 1e14:
            return x / 1000.0
        if x > 1e11:
            return x
        if x > 1e8:
            return x * 1000.0
        return None
    return time_value(v)


def _day_ms(v):
    """A date (or a moment) as epoch ms: as :func:`_ms` reads it, or 20240105 (Finam),
    2024.01.05 / 2024/01/05 (MetaTrader), with a time of day or without."""
    if isinstance(v, bool) or is_missing(v):
        return None
    if isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v).is_integer() and 1e7 <= float(v) < 1e8:
        text = str(int(v))
    else:
        text = str(v).strip()
    if re.fullmatch(r"\d{8}", text):
        return time_value(f"{text[:4]}-{text[4:6]}-{text[6:]}") if 1900 <= int(text[:4]) <= 2100 else None
    m = _YMD.match(text)
    if m:
        y, mo, d, h, mi, sec = m.groups()
        return time_value(f"{y}-{mo}-{d}" + (f" {h}:{mi}:{sec or '00'}" if h else ""))
    return _ms(v)


def _clock_ms(v, short=False):
    """A time of day as ms after midnight: 10:00, 10:00:05, or digits — hhmmss (Finam's 100000),
    hhmm with ``short`` (a column whose numbers never pass 2359)."""
    if isinstance(v, bool) or is_missing(v):
        return None
    text = str(int(v)) if isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v).is_integer() else str(v).strip()
    if re.fullmatch(r"\d{1,6}", text):
        n = int(text)
        h, mi, sec, ms = (n // 100, n % 100, 0, 0) if short else (n // 10000, n // 100 % 100, n % 100, 0)
    else:
        m = _HMS.match(text)
        if not m:
            return None
        h, mi, sec, ms = int(m[1]), int(m[2]), int(m[3] or 0), int((m[4] or "").ljust(3, "0"))
    if h > 23 or mi > 59 or sec > 59:
        return None
    return float(((h * 60 + mi) * 60 + sec) * 1000 + ms)


def _moment(r, tj, kj, short):
    """A row's moment: its time column — or its date and its time of day, in two columns."""
    t = _day_ms(r[tj]) if tj is not None and tj < len(r) else None
    if kj is None or kj >= len(r) or t is None:
        return t
    clock = _clock_ms(r[kj], short)
    if clock is not None:
        return t + clock
    whole = _day_ms(r[kj])  # the "time" column may hold the whole moment itself
    return whole if whole is not None else t


def _num(v):
    if isinstance(v, bool) or is_missing(v):
        return None
    if isinstance(v, (int, float)):
        x = float(v)
    else:
        try:
            x = float(str(v).strip().replace(" ", "").replace(" ", "").replace(",", "."))
        except ValueError:
            return None
    return x if math.isfinite(x) else None


def candle_series(rows, cols) -> dict:
    """The candles in time order: ``t`` (ms), ``o``, ``h``, ``l``, ``c``, ``v`` and ``order`` —
    each candle's row in the table. A row without a time or a positive close is left out
    (``bad``); a repeated moment keeps its first row (``dupes``); a missing open / high / low
    is the close, a missing volume 0; ``unsorted`` says the table was not in time order."""
    import numpy as np

    tj, cj, kj = cols.get("time"), cols.get("close"), cols.get("clock")
    numbers = [float(r[kj]) for r in rows if kj is not None and kj < len(r) and isinstance(r[kj], (int, float))
               and not isinstance(r[kj], bool) and math.isfinite(float(r[kj]))]
    short = bool(numbers) and max(numbers) <= 2359  # 1000 is ten o'clock (hhmm), not ten minutes past midnight
    keep = []
    bad = 0
    for i, r in enumerate(rows):
        t = _moment(r, tj, kj, short)
        c = _num(r[cj]) if cj is not None and cj < len(r) else None
        if t is None or c is None or c <= 0:
            bad += 1
            continue

        def val(role, default):
            j = cols.get(role)
            x = _num(r[j]) if j is not None and j < len(r) else None
            return default if x is None else x

        keep.append((t, i, val("open", c), val("high", c), val("low", c), c, val("volume", 0.0)))
    unsorted = any(keep[k][0] < keep[k - 1][0] for k in range(1, len(keep)))
    keep.sort(key=lambda x: (x[0], x[1]))
    out, dupes, last = [], 0, None
    for row in keep:
        if row[0] == last:
            dupes += 1
            continue
        out.append(row)
        last = row[0]
    cols_ = list(zip(*out)) if out else [[] for _ in range(7)]
    f = lambda k: np.asarray(cols_[k], dtype=np.float64)  # noqa: E731
    return {"t": f(0), "order": [int(i) for i in cols_[1]], "o": f(2), "h": f(3), "l": f(4), "c": f(5), "v": f(6),
            "bad": bad, "dupes": dupes, "unsorted": unsorted}


# ----------------------------------------------------------------------- (copied by the export from here)
def time_gaps(t, steps=3.5):
    """The usual step between candles (the median) and the gaps: positions ``i`` where the
    time since candle ``i - 1`` is more than ``steps`` usual steps, with the candles missing."""
    import numpy as np

    if len(t) < 3:
        return 0.0, []
    d = np.diff(np.asarray(t, dtype=np.float64))
    pos = d[d > 0]
    step = float(np.median(pos)) if pos.size else 0.0
    if step <= 0:
        return 0.0, []
    return step, [(int(i) + 1, int(round(float(d[i]) / step)) - 1) for i in np.nonzero(d > steps * step)[0]]


def _sma(x, n):
    import numpy as np

    out = np.full(len(x), np.nan)
    if len(x) >= n:
        s = np.cumsum(np.insert(x, 0, 0.0))
        out[n - 1:] = (s[n:] - s[:-n]) / n
    return out


def _ema(x, n):
    import numpy as np

    out = np.full(len(x), np.nan)
    if len(x) >= n:
        a = 2.0 / (n + 1)
        out[n - 1] = float(np.mean(x[:n]))
        for i in range(n, len(x)):
            out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def _rsi(c, n):
    """Wilder's relative strength index, 0 … 100 (NaN until n changes are known)."""
    import numpy as np

    out = np.full(len(c), np.nan)
    if len(c) <= n:
        return out
    d = np.diff(c)
    up, down = np.maximum(d, 0.0), np.maximum(-d, 0.0)
    au, ad = float(np.mean(up[:n])), float(np.mean(down[:n]))
    for i in range(n, len(c)):
        if i > n:
            au = (au * (n - 1) + up[i - 1]) / n
            ad = (ad * (n - 1) + down[i - 1]) / n
        out[i] = 100.0 if ad == 0 else 100.0 - 100.0 / (1.0 + au / ad)
    return out


def _rolling_std(x, n):
    import numpy as np

    out = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        w = x[i - n + 1:i + 1]
        if not np.isnan(w).any():
            out[i] = float(np.std(w))
    return out


def candle_features(o, h, l, c, v, features, n):
    """Every candle's features, from it and the candles before it only (NaN until there are
    enough): ret — the log return since the last candle; logp — the log price; vol —
    log(1 + volume); range — (high − low) / close; body — (close − open) / open; sma, ema —
    the close against its n-candle simple / exponential mean; rsi — the n-candle RSI, −0.5 …
    0.5; volat — the spread of the last n returns."""
    import numpy as np

    lc = np.log(c)
    ret = np.full(len(c), np.nan)
    ret[1:] = lc[1:] - lc[:-1]
    make = {
        "ret": lambda: ret,
        "logp": lambda: lc,
        "vol": lambda: np.log1p(np.maximum(v, 0.0)),
        "range": lambda: (h - l) / c,
        "body": lambda: (c - o) / o,
        "sma": lambda: c / _sma(c, n) - 1.0,
        "ema": lambda: c / _ema(c, n) - 1.0,
        "rsi": lambda: _rsi(c, n) / 100.0 - 0.5,
        "volat": lambda: _rolling_std(ret, n),
    }
    return np.stack([make[f]() for f in features], axis=1)


def candle_target(c, horizon, kind="direction", threshold=0.0):
    """What the price does ``horizon`` candles later: the log return in % (``kind="return"``),
    or its direction — 0 down, 1 flat, 2 up with a ``threshold`` (%), 0 down / 1 up without
    one. NaN where the future is not known yet."""
    import numpy as np

    y = np.full(len(c), np.nan)
    if len(c) > horizon:
        r = 100.0 * (np.log(c[horizon:]) - np.log(c[:-horizon]))
        if kind == "return":
            y[: len(c) - horizon] = r
        elif threshold > 0:
            y[: len(c) - horizon] = np.where(r > threshold, 2.0, np.where(r < -threshold, 0.0, 1.0))
        else:
            y[: len(c) - horizon] = (r > 0).astype(np.float64)
    return y


def candle_windows(feats, y, lookback, horizon=1, gaps=(), skip_gaps=True):
    """The windows that can train: each ends at a candle ``e`` and holds the features of
    candles ``e - lookback + 1 … e``, every one known, with a known label — and, with
    ``skip_gaps``, no gap in time inside the window or before its label. Returns the end
    positions."""
    import numpy as np

    n = len(y)
    ok = ~np.isnan(feats).any(axis=1)
    run = np.zeros(n, dtype=np.int64)  # known features in a row, ending here
    for i in range(n):
        run[i] = (run[i - 1] + 1 if i else 1) if ok[i] else 0
    good = (run >= lookback) & ~np.isnan(y)
    if skip_gaps and gaps:
        mark = np.zeros(n + 1, dtype=np.int64)
        for p, _missing in gaps:
            mark[p] = 1
        seen = np.cumsum(mark)  # gaps at positions <= i
        ends = np.arange(n)
        lo = np.clip(ends - lookback + 1, 0, n)
        hi = np.clip(ends + horizon, 0, n)
        good &= (seen[hi] - seen[lo]) == 0  # none in (lo, hi]
    return np.nonzero(good)[0]


def window_rows(feats, ends, lookback):
    """The windows' features: (windows, lookback, features)."""
    import numpy as np

    if len(ends) == 0:
        return np.zeros((0, lookback, feats.shape[1]))
    idx = np.asarray(ends)[:, None] + np.arange(-lookback + 1, 1)[None, :]
    return feats[idx]


def split_in_time(n, val_fraction, test_fraction, purge):
    """Training, validation and test windows in time order: the test part last, validation
    before it, and ``purge`` windows left out before each held-out part — their labels would
    reach into it."""
    import torch

    n_test = min(n, round(n * test_fraction)) if test_fraction > 0 else 0
    n_val = min(n, round(n * val_fraction)) if val_fraction > 0 else 0
    idx = torch.arange(n)
    end_val = max(0, n - n_test - (purge if n_test else 0))
    start_val = max(0, end_val - n_val)
    end_train = max(0, start_val - (purge if n_val else 0))
    return idx[:end_train], idx[start_val:end_val], idx[n - n_test:] if n_test else idx[:0]


def scale_windows(X, train):
    """Every feature on the z-score of the training windows (all their candles): the held-out
    windows are not looked at."""
    import numpy as np

    if len(train) == 0:
        return X
    t = X[np.asarray(train)].reshape(-1, X.shape[-1])
    mu, sd = np.nanmean(t, axis=0), np.nanstd(t, axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return (X - mu) / sd
