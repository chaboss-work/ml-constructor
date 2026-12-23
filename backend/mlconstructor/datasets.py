"""The dataset registry (Stage 8).

Where the training data comes from. v1 shipped a single inline synthetic task; it
now lives here as one entry of a small **registry**, so the same generator feeds
both the trainer and the ``/data/preview`` modal — the preview is exactly the data
training sees — and new datasets (and later the real ones: MNIST/CIFAR/upload)
plug in by adding one :class:`DatasetDef`.

Every dataset is **self-contained and synthetic**: no download, no GPU, provably
learnable, and works for any input shape (a flat vector, an image ``(C,H,W)`` or a
sequence ``(L, F)``), with the class count taken from the network the user built.
A ``Shape`` here is per-sample, without the batch dimension.
"""

from __future__ import annotations

import gzip
import math
import os
import pickle
import shutil
import struct
import tarfile
import threading
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from .i18n import N_, plural, tr
from .mapping import wire
from .schema import CandleSettings, DatasetInfo, TrainSpec
from .series import (GAP_STEPS, candle_features, candle_series, candle_target, candle_windows, find_columns,
                     scale_windows, split_in_time, time_gaps, window_rows)
from .shapes import GraphError, Shape, numel
from .text import text_ids, text_tokens, text_windows

_MAX_CUSTOM_ROWS = 10000  # bound the payload / memory for pasted-or-uploaded data

# Local cache for auto-downloaded real datasets (gitignored: backend/data/).
_CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
# Only these official hosts may be downloaded from (Stage 10).
_OFFICIAL_HOSTS = {"ossci-datasets.s3.amazonaws.com", "www.cs.toronto.edu"}

#: A generator: (per-sample shape, #classes, train spec, device) -> (X, y).
DatasetFn = Callable[[Shape, int, TrainSpec, "torch.device"], tuple["torch.Tensor", "torch.Tensor"]]


@dataclass(frozen=True)
class DatasetDef:
    id: str
    name: str
    description: str
    make: DatasetFn
    #: Real datasets (MNIST/CIFAR) have a FIXED input shape and class count the
    #: graph must match; adaptive synthetic datasets leave these None.
    fixed_shape: tuple[int, ...] | None = None
    fixed_classes: int | None = None
    kind: str = "synthetic"


def _blobs(in_shape: Shape, num_classes: int, spec: TrainSpec, device) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Separable Gaussian clusters: one random prototype per class + noise.

    This is the exact v1 synthetic task (kept byte-for-byte: same RNG draw order),
    so every existing result is unchanged. Signal std 1.0 vs noise std 0.5 keeps
    the classes well separated, so any sane network learns it quickly.
    """
    g = torch.Generator().manual_seed(spec.seed)
    n = spec.samples
    prototypes = torch.randn(num_classes, *in_shape, generator=g)
    y = torch.randint(0, num_classes, (n,), generator=g)
    noise = torch.randn(n, *in_shape, generator=g)
    X = prototypes[y] + 0.5 * noise
    return X.to(device), y.to(device)


def _shells(in_shape: Shape, num_classes: int, spec: TrainSpec, device) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Concentric shells: the class is the sample's *distance from the origin*.

    Each sample points in a random direction and sits on the shell of radius
    ``class + 1`` (plus a little noise). The decision boundary is the vector norm —
    **not** linearly separable — so a bare Linear can't solve it but an MLP/CNN can.
    A nice contrast to ``blobs`` for showing a model learn a curved boundary.
    """
    g = torch.Generator().manual_seed(spec.seed)
    n = spec.samples
    y = torch.randint(0, num_classes, (n,), generator=g)
    direction = torch.randn(n, *in_shape, generator=g)
    norm = direction.flatten(1).norm(dim=1).view(n, *([1] * len(in_shape))) + 1e-8
    unit = direction / norm
    radius = (y.float() + 1.0).view(n, *([1] * len(in_shape)))
    X = unit * radius + 0.15 * torch.randn(n, *in_shape, generator=g)
    return X.to(device), y.to(device)


def _tokens(in_shape: Shape, num_classes: int, spec: TrainSpec, device) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Next token (Stage 17): the language-model task in miniature.

    Each row is a sequence of token ids that repeats a short random pattern (2 to 4
    tokens long); the label is the token that comes next. A language model solves it
    the way real ones continue text: by finding where the current token appeared
    before and copying what followed it. The vocabulary is the network's own output
    size, so the head scores every possible next token.
    """
    length = _check_tokens(in_shape)
    g = torch.Generator().manual_seed(spec.seed)
    n = spec.samples
    period = torch.randint(2, min(4, length - 1) + 1, (n,), generator=g)
    pattern = torch.randint(0, num_classes, (n, 4), generator=g)
    position = torch.arange(length + 1)
    seq = pattern.gather(1, position[None, :] % period[:, None])
    return seq[:, :length].float().to(device), seq[:, length].to(device)


def _check_tokens(in_shape: Shape) -> int:
    if len(in_shape) != 1:
        raise GraphError(
            tr("the 'next token' dataset needs an Input of token ids, shape [L]; your graph's input is {in_shape} — put an Embedding after a 1-D Input", in_shape=list(in_shape)),
            code="dataset_needs_tokens", facts={"dataset": "tokens"},
        )
    length = int(in_shape[0])
    if length < 3:
        raise GraphError(tr("the 'next token' dataset needs sequences of at least 3 tokens (Input [L] with L >= 3)"),
                         code="tokens_too_short", facts={"length": length})
    return length


def _check_text(in_shape: Shape, spec: TrainSpec) -> int:
    text = spec.text or ""
    if len(in_shape) != 1:
        raise GraphError(
            tr("'Your text' needs an Input of token ids, shape [L]; your graph's input is {in_shape}. Take a language model from the library (e.g. Your GPT, or a flagship's mini version)", in_shape=list(in_shape)),
            code="dataset_needs_tokens", facts={"dataset": "text"},
        )
    length = int(in_shape[0])
    if not text.strip():
        raise GraphError(tr("'Your text' has no text yet: open Data, paste or upload a text (or use the example), Apply"),
                         code="text_missing")
    need = 8 * (length + 1)
    if len(text) < need:
        raise GraphError(
            tr("the text is too short: {text2:,} characters, and windows of {length} need at least {need:,}. Paste more text, or make the Input shorter", text2=len(text), length=length, need=need),
            code="text_too_short", facts={"chars": len(text), "length": length},
        )
    return length


class _Recent(dict):
    """Stage 29 — what tokenizing a text took (a learned BPE, the text's token ids), kept
    for the next request on the same text: the newest few, safe across threads."""

    def __init__(self, keep: int = 8):
        super().__init__()
        self.keep = keep
        self.lock = threading.Lock()

    def __setitem__(self, key, value):
        with self.lock:
            super().pop(key, None)
            super().__setitem__(key, value)
            while len(self) > self.keep:
                super().__delitem__(next(iter(self)))

    def get(self, key, default=None):
        with self.lock:
            return super().get(key, default)


TOKENS = _Recent()


def tokens_of(spec: TrainSpec, num_classes: int):
    """Stage 29 — "Your text"'s vocabulary and merges, as the network takes them."""
    return text_tokens(spec.text or "", num_classes, spec.tokenizer, spec.bpe_vocab, TOKENS)


def token_ids(spec: TrainSpec, num_classes: int):
    """Stage 29 — (vocab, merges, ids): "Your text" as the network's tokens."""
    return text_ids(spec.text or "", num_classes, spec.tokenizer, spec.bpe_vocab, TOKENS)


def _text(in_shape: Shape, num_classes: int, spec: TrainSpec, device):
    """Your text (Stage 18): a language model learns to continue it.

    Rows are windows of ``L`` characters (token ids), labelled with the character
    that follows; the vocabulary is the text's own characters (as many as the
    network's output scores). Rows carry the text block they come from, so the
    train / validation / test split keeps every block whole — no held-out row has a
    near-copy among the training rows.
    """
    text = spec.text or ""
    length = _check_text(in_shape, spec)
    if spec.tokenizer == "bpe":  # Stage 29: a window of L tokens holds several characters each
        tokens = int(token_ids(spec, num_classes)[2].numel())
        need = 8 * (length + 1)
        if tokens < need:
            raise GraphError(
                tr("the text is too short for windows of {length} tokens: it makes {tokens:,} tokens (BPE), and they need at least {need:,}. Paste more text, make the Input shorter, or read the text by characters", length=length, tokens=tokens, need=need),
                code="text_too_short", facts={"tokens": tokens, "length": length},
            )
    X, y, groups = text_windows(text, length, num_classes, int(spec.samples), int(spec.seed),
                                spec.tokenizer, spec.bpe_vocab, TOKENS)
    return X.to(device), y.to(device), groups


# --------------------------------------------------------------------------- #
# Stage 30 — your table as price candles
# --------------------------------------------------------------------------- #
#: at least this many windows to train on
MIN_CANDLE_WINDOWS = 20
#: what each candle column is called in a message
CANDLE_ROLES = {"time": N_("time"), "clock": N_("time of day"), "open": N_("open"), "high": N_("high"),
                "low": N_("low"), "close": N_("close"), "volume": N_("volume")}
#: a class this many points above an even share makes "always the same answer" worth telling
_LEAN = 5.0


def candle_settings(spec: TrainSpec) -> CandleSettings:
    return spec.candles or CandleSettings()


def candle_classes(s: CandleSettings) -> list[str] | None:
    """The classes a direction makes (in the request's language): down / flat / up with a
    threshold, down / up without one; None for a return."""
    if s.target == "return":
        return None
    return [tr("down"), tr("flat"), tr("up")] if s.threshold > 0 else [tr("down"), tr("up")]


def candle_task(spec: TrainSpec) -> str | None:
    """The task the candles ask for: classes for a direction, a number for a return."""
    if canonical_dataset_id(spec.dataset) != "candles":
        return None
    return "regression" if candle_settings(spec).target == "return" else "classification"


def candle_data(spec: TrainSpec) -> dict:
    """Your table read as candles, as training takes them: the columns found, the candles in
    time order, the gaps, every candle's features and label, the windows that can train (the
    newest ``samples`` of them taken), their split in time and their scaled features."""
    s = candle_settings(spec)
    table = spec.table
    if table is None or not table.rows:
        raise GraphError(tr("'Candles' read your table: open a CSV of candles (time, open, high, low, close, volume) in Data"),
                         code="candles_missing")
    names = [c.name for c in table.columns]
    roles = find_columns(names)
    for role in ("time", "clock", "open", "high", "low", "close", "volume"):
        chosen = getattr(s, role)
        if chosen:
            if chosen not in names:
                raise GraphError(tr("the {role} column {column!r} is not in the table any more: choose it again", role=tr(CANDLE_ROLES[role]), column=chosen),
                                 code="candles_columns")
            roles[role] = names.index(chosen)
    if s.time and not s.clock and roles["clock"] == roles["time"]:
        roles["clock"] = None  # the time chosen by hand is the found time of day itself
    for role in ("time", "close"):
        if roles[role] is None:
            raise GraphError(tr("the table has no {role} column: name it «{example}» or choose it in Data → Candles", role=tr(CANDLE_ROLES[role]), example=role),
                             code="candles_columns")
    if "vol" in s.features and roles["volume"] is None:
        raise GraphError(tr("the table has no volume column: untick the volume feature, or choose the column in Data → Candles"),
                         code="candles_columns")
    ser = candle_series(table.rows, roles)
    step, gaps = time_gaps(ser["t"], GAP_STEPS)
    feats = candle_features(ser["o"], ser["h"], ser["l"], ser["c"], ser["v"], list(s.features), s.period)
    y_all = candle_target(ser["c"], s.horizon, s.target, s.threshold)
    ends = candle_windows(feats, y_all, s.lookback, s.horizon, gaps, s.skip_gaps)
    every = candle_windows(feats, y_all, s.lookback, s.horizon, gaps, False) if (s.skip_gaps and gaps) else ends
    if len(ends) < MIN_CANDLE_WINDOWS and s.skip_gaps and len(every) >= MIN_CANDLE_WINDOWS:
        # an exchange with sessions: every night and weekend is a gap, and no window lies between two of them
        raise GraphError(
            tr("{gaps} in time (nights, weekends or breaks) leave {windows} of {lookback} candles, against {every} with them kept: untick «Leave out the windows across a gap in time» in Data → Candles, or take longer candles", gaps=plural(len(gaps), "gap"), windows=plural(len(ends), "window"), lookback=s.lookback, every=str(len(every))),
            code="candles_too_short", facts={"candles": len(ser["c"]), "windows": len(ends), "with_gaps": len(every)},
        )
    if len(ends) < MIN_CANDLE_WINDOWS:
        raise GraphError(
            tr("{candles} make {windows} of {lookback} candles, and training needs at least {need}: open more candles, or shorten the window, the period or the horizon", candles=plural(len(ser["c"]), "candle"), windows=plural(len(ends), "window"), lookback=s.lookback, need=MIN_CANDLE_WINDOWS),
            code="candles_too_short", facts={"candles": len(ser["c"]), "windows": len(ends)},
        )
    used = ends[-int(spec.samples):]
    train, val, test = split_in_time(len(used), spec.val_fraction, spec.test_fraction, s.horizon)
    X = scale_windows(window_rows(feats, used, s.lookback), train.numpy())
    return {"settings": s, "roles": roles, "names": names, "series": ser, "step": step, "gaps": gaps,
            "y_all": y_all, "ends": ends, "used": used, "split": (train, val, test), "X": X, "y": y_all[used],
            "classes": candle_classes(s), "gap_windows": int(len(every) - len(ends))}


def _check_candles(in_shape: Shape, num_classes: int, spec: TrainSpec) -> dict:
    """The candles against the network: the Input holds a window (lookback × features, in
    either order), the outputs a score per class — or one number for a return."""
    d = candle_data(spec)
    s = d["settings"]
    width = s.lookback * len(s.features)
    if numel(in_shape) != width:
        raise GraphError(
            tr("a window holds {lookback} candles × {k} features = {width} numbers, but the Input takes {feat}: set the Input to {width} (or to [{lookback}, {k}] for a sequence)", lookback=s.lookback, k=len(s.features), width=width, feat=numel(in_shape)),
            code="custom_row_length",
            facts={"row": None, "features": numel(in_shape), "row_features": width, "window": [s.lookback, len(s.features)]},
        )
    if d["classes"] is not None and len(d["classes"]) > num_classes:
        raise GraphError(
            tr("the direction has {n} classes, but the network gives {outputs} scores: give its last layer {n} outputs", n=len(d["classes"]), outputs=num_classes),
            code="custom_label_range", facts={"row": None, "classes": num_classes, "needed": len(d["classes"])},
        )
    if d["classes"] is None and num_classes != 1:
        raise GraphError(
            tr("a return is a number to predict, so the network must give one number per window, but its last layer gives {outputs}: give it 1 output", outputs=num_classes),
            code="regression_output", facts={"outputs": num_classes},
        )
    return d


def _candles(in_shape: Shape, num_classes: int, spec: TrainSpec, device) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Stage 30 — your table as price candles: windows of the last ``lookback`` candles'
    features, labelled by the direction (or the return) ``horizon`` candles later."""
    d = _check_candles(in_shape, num_classes, spec)
    s = d["settings"]
    X = torch.tensor(d["X"], dtype=torch.float32)  # (windows, lookback, features)
    k = len(s.features)
    if len(in_shape) == 2 and tuple(in_shape) == (k, s.lookback) and k != s.lookback:
        X = X.transpose(1, 2)  # channels first: a Conv1d reads [features, lookback]
    X = X.reshape(X.shape[0], *in_shape)
    y = torch.tensor(d["y"], dtype=torch.float32 if d["classes"] is None else torch.long)
    return X.to(device), y.to(device)


def split_for(spec: TrainSpec, y, groups):
    """The split training uses for this dataset (every caller takes it from here): row by row
    (Stages 15–16), whole blocks of a text (Stage 18) — or, for candles (Stage 30), in time
    order with ``horizon`` windows left out before each held-out part."""
    if canonical_dataset_id(spec.dataset) == "candles":
        return split_in_time(int(y.shape[0]), spec.val_fraction, spec.test_fraction, candle_settings(spec).horizon)
    return split_rows(y, groups, spec.val_fraction, spec.test_fraction, spec.seed)


def candle_info(spec: TrainSpec) -> dict:
    """Stage 30 — what the Data window shows about your candles (see ``schema.CandleInfo``):
    the candles, gaps, labels, windows and their parts, and what is worth knowing."""
    import numpy as np

    d = candle_data(spec)
    s, ser, (train, val, test) = d["settings"], d["series"], d["split"]
    n = len(ser["c"])
    used = d["used"]
    parts = [-1] * n
    for part, idx in ((0, train), (1, val), (2, test)):
        for k in idx.tolist():
            parts[int(used[k])] = part
    for k in range(len(used)):
        if parts[int(used[k])] == -1:
            parts[int(used[k])] = 3  # left out between the parts: its label reaches into the next one
    classes = d["classes"]
    counts = []
    for idx in (train, val, test):
        yy = d["y"][idx.numpy()] if len(idx) else np.zeros(0)
        counts.append([int((yy == c).sum()) for c in range(len(classes))] if classes else [int(len(yy))])
    times = []
    for idx in (train, val, test):
        times.append([float(ser["t"][int(used[int(idx[0])])]), float(ser["t"][int(used[int(idx[-1])])])] if len(idx) else None)
    warnings = []
    if ser["unsorted"]:
        warnings.append(tr("The table was not in time order: the candles are taken sorted by time."))
    if ser["bad"]:
        warnings.append(tr("Left out: {rows} with no time or no positive price.", rows=plural(ser["bad"], "row")))
    if ser["dupes"]:
        warnings.append(tr("Left out: {rows} repeating an earlier row's moment (the first one is kept).", rows=plural(ser["dupes"], "row")))
    if d["gaps"]:
        longest = max(m for _p, m in d["gaps"])
        warnings.append(tr("Gaps in time: {n}, the longest {candles} long; {windows} across them left out.", n=len(d["gaps"]), candles=plural(longest, "candle"), windows=plural(d["gap_windows"], "window"))
                        if s.skip_gaps else
                        tr("Gaps in time: {n}, the longest {candles} long; windows across them are kept.", n=len(d["gaps"]), candles=plural(longest, "candle")))
    if len(used) < len(d["ends"]):
        warnings.append(tr("{windows} could train; the newest {m} are taken (Samples in the training settings).", windows=plural(len(d["ends"]), "window"), m=str(len(used))))  # no 1,954: in Russian it reads as a fraction
    if "logp" in s.features:
        held = test if len(test) else val
        if len(held) and len(train):
            c = ser["c"]
            tr_c = c[[int(used[int(i)]) for i in train]]
            ho_c = c[[int(used[int(i)]) for i in held]]
            if ho_c.min() < tr_c.min() or ho_c.max() > tr_c.max():
                warnings.append(tr("Prices drift: the held-out period's prices ({a}–{b}) leave the training period's ({c}–{d}), and the log price feature learns levels that do not come back — returns carry over better.", a=_g(ho_c.min()), b=_g(ho_c.max()), c=_g(tr_c.min()), d=_g(tr_c.max())))
    if classes and len(train):
        tc = counts[0]
        big = int(np.argmax(tc))
        share = 100.0 * tc[big] / max(1, sum(tc))
        if share >= 100.0 / len(classes) + _LEAN:  # the classes lean one way: the score to beat is not the even share
            warnings.append(tr("Always saying «{cls}» is right in {p}% of the training windows: that is the score to beat, not {even}%.", cls=classes[big], p=round(share), even=round(100 / len(classes))))
    targets = [None if np.isnan(v) else (float(v) if classes is None else int(v)) for v in d["y_all"]]
    if classes is None:
        targets = [None if v is None else round(v, 4) for v in targets]
    return {
        "columns": {role: (d["names"][j] if j is not None else None) for role, j in d["roles"].items()},
        "candles": n, "bad": ser["bad"], "dupes": ser["dupes"], "unsorted": ser["unsorted"],
        "step_ms": float(d["step"]), "gaps": len(d["gaps"]), "longest_gap": max((m for _p, m in d["gaps"]), default=0),
        "gap_list": [[int(p), int(m)] for p, m in d["gaps"][:20]],
        "order": ser["order"], "targets": targets, "window_parts": parts,
        "windows": int(len(d["ends"])), "used": int(len(used)), "gap_windows": d["gap_windows"],
        "purged": int(len(used) - len(train) - len(val) - len(test)), "features": list(s.features),
        "classes": classes, "class_counts": counts, "part_times": times, "warnings": warnings,
        **{k: [float(v) for v in ser[k]] for k in ("t", "o", "h", "l", "c")},  # the chart draws them
    }


def _g(x: float) -> str:
    return f"{float(x):.6g}"


def _custom(in_shape: Shape, num_classes: int, spec: TrainSpec, device) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Train on the user's OWN rows (Stage 9 — paste or upload your data).

    Each row in ``spec.custom_rows`` is ``[f1, …, fk, label]``: its features then
    an integer class label. Rows are validated against the graph's input shape and
    the network's class count, so a mismatch is a clear message, not a torch crash.
    Stage 28: with a table (``spec.table``), its wired columns make the rows instead.
    """
    if spec.table is not None:
        w = wire(spec, in_shape, num_classes)
        return w.X.to(device), w.y.to(device)
    rows = _check_custom(in_shape, num_classes, spec)
    xs = [[float(v) for v in row[:-1]] for row in rows]
    ys = [int(row[-1]) for row in rows]
    X = torch.tensor(xs, dtype=torch.float32).reshape(len(rows), *in_shape)
    y = torch.tensor(ys, dtype=torch.long)
    return X.to(device), y.to(device)


def _whole(v) -> int | None:
    try:
        f = float(v)
        return int(f) if math.isfinite(f) and int(f) == f else None
    except (TypeError, ValueError, OverflowError):
        return None


def _check_custom(in_shape: Shape, num_classes: int, spec: TrainSpec) -> list:
    """Stage 21 — every row checked against the Input's shape and the class count
    (training and the live diagnosis both run this). Stage 28: a table is checked as it is
    wired (its columns, the Input's shape, the classes or the one number to predict)."""
    if spec.table is not None:
        wire(spec, in_shape, num_classes)
        return []
    rows = spec.custom_rows or []
    if not rows:
        raise GraphError(
            tr("the 'custom' dataset needs rows — paste or upload training examples (each row = the features, then a whole-number class label)"),
            code="custom_missing",
        )
    if len(rows) > _MAX_CUSTOM_ROWS:
        raise GraphError(tr("too many custom rows ({rows}); the limit is {MAX_CUSTOM_ROWS}", rows=len(rows), MAX_CUSTOM_ROWS=_MAX_CUSTOM_ROWS), code="custom_too_many")
    feat = numel(in_shape)
    for i, row in enumerate(rows):
        if len(row) != feat + 1:
            lengths = {len(r) for r in rows}
            raise GraphError(
                tr("custom row {v}: expected {feat} feature(s) + 1 label = {v2} values, got {row}", v=i + 1, feat=feat, v2=feat + 1, row=len(row)),
                code="custom_row_length",
                # every row agrees with the others: the Input is what is off
                facts={"row": i + 1, "features": feat, "row_features": lengths.pop() - 1 if len(lengths) == 1 else None},
            )
        if any(not math.isfinite(float(v)) for v in row):
            raise GraphError(tr("custom row {v}: contains a non-finite value (NaN/inf)", v=i + 1), code="custom_value",
                             facts={"row": i + 1})
        if int(row[-1]) != row[-1]:
            raise GraphError(tr("custom row {v}: label {row} must be a whole number", v=i + 1, row=row[-1]), code="custom_label",
                             facts={"row": i + 1})
        label = int(row[-1])
        if not (0 <= label < num_classes):
            labels = [_whole(r[-1]) for r in rows if len(r) == feat + 1]
            top = max([v for v in labels if v is not None] or [label])
            raise GraphError(
                tr("custom row {v}: label {label} out of range [0, {num_classes}) — the network's output layer has {num_classes} classes", v=i + 1, label=label, num_classes=num_classes),
                code="custom_label_range", facts={"row": i + 1, "classes": num_classes, "needed": top + 1},
            )
    return rows


def check_dataset(name: str, in_shape: Shape, num_classes: int, spec: TrainSpec) -> None:
    """Stage 21 — would training on ``name`` refuse this network? The same checks the
    datasets run before making their rows (raises their :class:`GraphError`), with
    nothing generated or downloaded: the editor runs it on every edit."""
    d = get_dataset(name)
    if d.id == "tokens":
        _check_tokens(in_shape)
    elif d.id == "text":
        _check_text(in_shape, spec)
    elif d.id == "custom":
        _check_custom(in_shape, num_classes, spec)
    elif d.id == "candles":
        _check_candles(in_shape, num_classes, spec)
    elif d.id == "mnist":
        _check_fixed("MNIST", (1, 28, 28), in_shape, num_classes)
    elif d.id == "cifar10":
        _check_fixed("CIFAR-10", (3, 32, 32), in_shape, num_classes)


# --------------------------------------------------------------------------- #
# Real datasets (Stage 10): auto-downloaded from their official sources, parsed
# with the standard library + numpy (no torchvision), cached under backend/data/.
# --------------------------------------------------------------------------- #
def _download(url: str, dest: str) -> str:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host not in _OFFICIAL_HOSTS:
        raise ValueError(tr("refusing to download a dataset from a non-official host: {host!r}", host=host))
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if not os.path.exists(dest):
        req = urllib.request.Request(url, headers={"User-Agent": "ml-constructor"})
        with urllib.request.urlopen(req) as resp, open(dest, "wb") as out:  # noqa: S310 (host allow-listed)
            shutil.copyfileobj(resp, out)
    return dest


_MNIST_BASE = "https://ossci-datasets.s3.amazonaws.com/mnist/"
_MNIST_IMAGES = "train-images-idx3-ubyte.gz"
_MNIST_LABELS = "train-labels-idx1-ubyte.gz"


def _load_mnist() -> tuple[np.ndarray, np.ndarray]:
    d = os.path.join(_CACHE, "mnist")
    imgs_gz = _download(_MNIST_BASE + _MNIST_IMAGES, os.path.join(d, _MNIST_IMAGES))
    lbls_gz = _download(_MNIST_BASE + _MNIST_LABELS, os.path.join(d, _MNIST_LABELS))
    with gzip.open(imgs_gz, "rb") as f:
        _magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows, cols)
    with gzip.open(lbls_gz, "rb") as f:
        struct.unpack(">II", f.read(8))
        lbls = np.frombuffer(f.read(), dtype=np.uint8)
    return imgs, lbls


_CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"


def _load_cifar10() -> tuple[np.ndarray, np.ndarray]:
    d = os.path.join(_CACHE, "cifar10")
    tgz = _download(_CIFAR_URL, os.path.join(d, "cifar-10-python.tar.gz"))
    batch_dir = os.path.join(d, "cifar-10-batches-py")
    if not os.path.isdir(batch_dir):
        with tarfile.open(tgz, "r:gz") as t:
            t.extractall(d, filter="data")  # py3.12 safe extraction (blocks path traversal)
    data, labels = [], []
    for i in range(1, 6):
        with open(os.path.join(batch_dir, f"data_batch_{i}"), "rb") as f:
            batch = pickle.load(f, encoding="bytes")  # official CIFAR-10 pickle
        data.append(batch[b"data"])
        labels.extend(batch[b"labels"])
    X = np.concatenate(data).reshape(-1, 3, 32, 32)  # (50000, 3, 32, 32) uint8
    y = np.array(labels, dtype=np.uint8)
    return X, y


def _subsample(imgs: np.ndarray, lbls: np.ndarray, spec: TrainSpec, device):
    """A reproducible random subset of `spec.samples` images, scaled to [0, 1]."""
    n = min(int(spec.samples), imgs.shape[0])
    g = torch.Generator().manual_seed(int(spec.seed))
    sel = torch.randperm(imgs.shape[0], generator=g)[:n].numpy()
    X = torch.from_numpy(imgs[sel].astype(np.float32) / 255.0)
    y = torch.from_numpy(lbls[sel].astype(np.int64))
    return X.to(device), y.to(device)


def _check_fixed(name: str, want: tuple[int, ...], in_shape: Shape, num_classes: int):
    if tuple(int(x) for x in in_shape) != want:
        raise GraphError(tr("{name} needs an Input of shape {want}; your graph's input is {in_shape}", name=name, want=list(want), in_shape=list(in_shape)),
                         code="dataset_shape", facts={"want": list(want), "dataset": name})
    if num_classes < 10:
        raise GraphError(
            tr("{name} has 10 classes; your network outputs {num_classes} — make the last layer output at least 10", name=name, num_classes=num_classes),
            code="dataset_classes", facts={"classes": 10, "got": num_classes},
        )


def _mnist(in_shape: Shape, num_classes: int, spec: TrainSpec, device):
    _check_fixed("MNIST", (1, 28, 28), in_shape, num_classes)
    imgs, lbls = _load_mnist()
    X, y = _subsample(imgs, lbls, spec, device)  # imgs (n,28,28) -> add channel
    return X.unsqueeze(1), y


def _cifar10(in_shape: Shape, num_classes: int, spec: TrainSpec, device):
    _check_fixed("CIFAR-10", (3, 32, 32), in_shape, num_classes)
    imgs, lbls = _load_cifar10()  # (50000,3,32,32)
    return _subsample(imgs, lbls, spec, device)


_DATASETS: list[DatasetDef] = [
    DatasetDef(
        "blobs",
        "Gaussian blobs",
        "Separable Gaussian clusters — one prototype per class plus noise. "
        "Linearly separable, so any network learns it fast.",
        _blobs,
    ),
    DatasetDef(
        "shells",
        "Concentric shells",
        "The class is the distance from the origin (radius = class). A curved, "
        "non-linear boundary — needs a hidden layer, not just a Linear.",
        _shells,
    ),
    DatasetDef(
        "tokens",
        "Next token",
        "The language-model task in miniature: sequences of token ids that repeat a short pattern; "
        "the label is the token that comes next. Needs Input [L] and an Embedding.",
        _tokens,
    ),
    DatasetDef(
        "text",
        "Your text",
        "Teach a language model your own text: it learns to continue it, one character at a time, "
        "then writes from your prompt. Needs Input [L], an Embedding and an LM head.",
        _text,
        kind="custom",
    ),
    DatasetDef(
        "custom",
        "Your data",
        "Your own table: open a CSV, TSV or JSON file or paste one, look at it and fix it — and wire "
        "its columns to the network (Data → Wiring). By default every number and category column but "
        "the last feeds the Input and the last one is the target: classes, or a number to predict.",
        _custom,
        kind="custom",
    ),
    DatasetDef(
        "candles",
        "Candles",
        "Price candles from your table (time, open, high, low, close, volume — e.g. a CSV exported "
        "from an exchange or a trading terminal): windows of the last candles' features, and what the "
        "price does a few candles later — its direction or its return. Split in time order. A learning "
        "example, not a trading system and not financial advice.",
        _candles,
        kind="custom",
    ),
    DatasetDef(
        "mnist",
        "MNIST (digits)",
        "Handwritten digits, 28x28 grayscale, 10 classes. Needs Input [1, 28, 28]. "
        "Auto-downloaded (~11 MB) on first use.",
        _mnist,
        fixed_shape=(1, 28, 28),
        fixed_classes=10,
        kind="real",
    ),
    DatasetDef(
        "cifar10",
        "CIFAR-10",
        "Color images, 32x32 RGB, 10 classes. Needs Input [3, 32, 32]. "
        "Auto-downloaded (~170 MB) on first use; heavy on CPU.",
        _cifar10,
        fixed_shape=(3, 32, 32),
        fixed_classes=10,
        kind="real",
    ),
]

_BY_ID: dict[str, DatasetDef] = {d.id: d for d in _DATASETS}

#: Back-compat: the v1 train spec defaults to ``dataset="synthetic"``; keep it (and
#: an empty value) meaning the original blobs task.
_ALIASES = {"synthetic": "blobs", "": "blobs"}


def canonical_dataset_id(name: str) -> str:
    """The catalogue id for a dataset name (resolves the legacy aliases)."""
    return _ALIASES.get(name, name)


def get_dataset(name: str) -> DatasetDef:
    key = canonical_dataset_id(name)
    try:
        return _BY_ID[key]
    except KeyError:
        known = ", ".join(sorted(_BY_ID))
        raise GraphError(
            tr("unknown dataset {name!r}; known: {known} (alias 'synthetic' = blobs)", name=name, known=known),
            code="unknown_dataset",
        ) from None


def make_dataset(
    name: str, in_shape: Shape, num_classes: int, spec: TrainSpec, device
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Generate ``(X, y)`` for the named dataset — the single entry point the
    trainer and the preview both call, so they can never drift apart."""
    return make_rows(name, in_shape, num_classes, spec, device)[:2]


def make_rows(name: str, in_shape: Shape, num_classes: int, spec: TrainSpec, device):
    """``(X, y, groups)``: the rows, and — for a dataset whose rows overlap, like the
    windows of a text (Stage 18) — the group each row belongs to (else None)."""
    out = get_dataset(name).make(in_shape, num_classes, spec, device)
    return (out[0], out[1], out[2] if len(out) > 2 else None)


#: Stage 29 — how many of the text's first tokens the Data window shows, coloured
PREVIEW_TOKENS = 400


def text_stats(spec: TrainSpec, num_classes: int) -> dict:
    """Stage 18 — what the "Your text" dataset makes of the text: its length, its
    different characters and how many tokens the network takes. Stage 29: the tokenizer,
    the text's length in tokens, the BPE's full size and the first tokens as cut."""
    text = spec.text or ""
    out = {"text_chars": len(text), "distinct_chars": len(set(text)), "vocab_size": 0, "tokenizer": spec.tokenizer}
    if not text:
        return out
    vocab, _merges, ids = token_ids(spec, num_classes)
    out.update(vocab_size=len(vocab), text_tokens=int(ids.numel()),
               token_pieces=[vocab[int(i)] for i in ids[:PREVIEW_TOKENS].tolist()])
    if spec.tokenizer == "bpe":
        out["bpe_size"] = len(text_tokens(text, spec.bpe_vocab, "bpe", spec.bpe_vocab, TOKENS)[0])
    return out


def batch_spans(n: int, bs: int) -> list[tuple[int, int]]:
    """An epoch's batches as (start, end) over ``n`` shuffled rows, ``bs`` rows each. A lone row left at the end joins
    the batch before it (Stage 38): BatchNorm cannot learn from a batch of one row, and one row is a noisy step.
    Batches of 1 stay as they are: one row a step is what they ask for."""
    if n <= 0:
        return []
    ends = list(range(bs, n, bs)) + [n]
    if bs > 1 and len(ends) > 1 and ends[-1] - ends[-2] == 1:
        del ends[-2]
    return list(zip([0, *ends[:-1]], ends))


def split_parts(
    y: torch.Tensor, val_fraction: float, test_fraction: float, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split row indices into training, validation and test parts (Stages 15–16).

    The network trains on the first part only. The validation part is measured after
    every epoch (how it does on rows it never trained on); the test part is kept for
    one final check and touches neither training nor the choice of weights. Both
    shares are of ALL rows. The test part is set aside first, then validation from
    the rest, so with ``test_fraction = 0`` the split is exactly Stage 15's.

    Deterministic for a seed, stratified (each class keeps its share in every part,
    by largest remainders) and safe on tiny sets: every class keeps at least one row
    to train on, so a part stays empty when nothing can be held out that way.
    Returns three sorted CPU index tensors. Self-contained on purpose: the PyTorch
    export embeds this very function, so an exported file splits exactly like the app.
    """
    n = int(y.shape[0])
    labels = y.detach().to("cpu").long().reshape(-1)
    every = torch.arange(n)

    def share(fraction: float) -> int:
        return min(max(1, round(n * float(fraction))), n - 1) if n >= 2 and fraction and fraction > 0 else 0

    def hold_out(idx: torch.Tensor, want: int, g: torch.Generator) -> torch.Tensor:
        m = int(idx.numel())
        if m < 2 or want <= 0:
            return idx[:0]
        want = min(want, m - 1)
        lab = labels[idx]
        order = torch.randperm(m, generator=g)  # a random order of the rows ...
        order = order[torch.argsort(lab[order], stable=True)]  # ... grouped by class
        counts = torch.unique_consecutive(lab[order], return_counts=True)[1].tolist()
        # Each class's share of `want`, at most count - 1 so it keeps a row for training.
        take = [min(c * want // m, c - 1) for c in counts]
        left = want - sum(take)
        tie = torch.randperm(len(counts), generator=g).tolist()
        ranked = sorted(range(len(counts)), key=lambda i: (-((counts[i] * want) % m), tie[i]))
        while left > 0:
            progressed = False
            for i in ranked:
                if left > 0 and take[i] < counts[i] - 1:
                    take[i] += 1
                    left -= 1
                    progressed = True
            if not progressed:  # every class is down to its last training row
                break
        picked = torch.zeros(m, dtype=torch.bool)
        start = 0
        for c, k in zip(counts, take):
            picked[order[start : start + k]] = True
            start += c
        return idx[picked]

    # Own random streams (the data generator uses `seed`): the test part first, then validation.
    test = hold_out(every, share(test_fraction), torch.Generator().manual_seed(int(seed) + 202))
    rest = torch.ones(n, dtype=torch.bool)
    rest[test] = False
    val = hold_out(every[rest], share(val_fraction), torch.Generator().manual_seed(int(seed) + 101))
    train = rest.clone()
    train[val] = False
    return every[train], val, test


def split_rows(y, groups, val_fraction, test_fraction, seed):
    """Split rows into train / validation / test (Stage 18): row by row as
    :func:`split_parts` does, or — when the rows come in groups (overlapping windows
    of one block of a text) — whole groups at a time, so no part holds a neighbour of
    another part's rows. Self-contained like split_parts (the export embeds it)."""
    if groups is None:
        if y.is_floating_point():
            # Stage 28 — a number to predict: split by its quantiles (up to 5 bins of equal
            # counts), so every part holds low, middle and high values alike
            v = y.detach().to("cpu").double().reshape(-1)
            bins = min(5, int(v.numel()) // 10)
            edges = torch.quantile(v, torch.linspace(0, 1, bins + 1, dtype=torch.float64)[1:-1]) if bins > 1 else v[:0]
            y = torch.bucketize(v, edges)
        return split_parts(y, val_fraction, test_fraction, seed)
    groups = groups.detach().to("cpu").long().reshape(-1)
    ids, member = torch.unique(groups, return_inverse=True)
    g_train, g_val, g_test = split_parts(torch.zeros(len(ids), dtype=torch.long), val_fraction, test_fraction, seed)
    part = torch.zeros(len(ids), dtype=torch.long)
    part[g_val], part[g_test] = 1, 2
    rows = torch.arange(len(groups))
    return rows[part[member] == 0], rows[part[member] == 1], rows[part[member] == 2]


def split_indices(y: torch.Tensor, val_fraction: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Training and validation parts only (Stage 15) — :func:`split_parts` without a test part."""
    train, val, _ = split_parts(y, val_fraction, 0.0, seed)
    return train, val


def list_datasets() -> list[DatasetInfo]:
    """The dataset catalogue for the editor's picker (``GET /datasets``)."""
    return [
        DatasetInfo(
            id=d.id,
            name=tr(d.name),  # Stage 24
            description=tr(d.description),
            kind=d.kind,
            input_shape=(list(d.fixed_shape) if d.fixed_shape else None),
        )
        for d in _DATASETS
    ]
