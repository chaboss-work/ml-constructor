"""Your table wired to the network (Stage 28).

Which columns of your table feed the network's Input, in which order and how each becomes
numbers, and which column is the **target** — what the network learns to give. The task follows
from the target: a category gives classes (classification), a number a value to predict
(regression). Without a wiring of your own, Stage 9's rule holds: the last column is the
target, the number and category columns before it are the inputs.

Every column becomes one or more of the network's input features:

* a number — as it is, or after ``log(1 + x)``, then scaled to 0…1 (min-max) or to mean 0 and
  spread 1 (z-score);
* a category — one 0/1 feature per value (one-hot; the values in the editor's order: numbers
  first, then words), or the value's number (label);
* a point in time — the days since the column's first moment.

Empty cells (and cells that do not fit the column) are an error unless the column says what
they become: the training rows' mean, median or most frequent value, zero — or the row is left
out. Rows without a target are left out too. Everything that is *learned from the data* — the
fill values, the scales — comes from the **training rows only**, so the held-out rows stay
unseen, exactly as the network does not see them. What was learned is kept with the run
(:class:`Fit`), so trying the model on a row of the table's values turns it into numbers the very
same way.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np
import torch

from .cells import cell_text, is_missing, is_number, time_value
from .i18n import tr
from .schema import ColumnMapping, DataTable, MappedColumn, TrainSpec
from .shapes import GraphError, Shape, numel

DAY_MS = 86_400_000.0


# --------------------------------------------------------------------------- #
# The wiring
# --------------------------------------------------------------------------- #
def default_mapping(table: DataTable | None) -> ColumnMapping:
    """Stage 9's rule, typed: the last column is the target; the number and category columns
    before it feed the Input (text cannot; a point in time can, once wired by hand)."""
    if table is None or len(table.columns) < 2:
        return ColumnMapping()
    *rest, last = table.columns
    return ColumnMapping(inputs=[MappedColumn(column=c.name) for c in rest if c.type in ("number", "category")],
                         target=last.name)


def mapping_of(spec: TrainSpec) -> ColumnMapping:
    return spec.mapping if spec.mapping is not None else default_mapping(spec.table)


def target_task(table: DataTable | None, mapping: ColumnMapping) -> str | None:
    """What the network learns: "classification" for a target of categories, "regression"
    for a number column (unless the wiring says otherwise); None without a target."""
    if table is None or mapping.target is None:
        return None
    if mapping.task != "auto":
        return mapping.task
    col = next((c for c in table.columns if c.name == mapping.target), None)
    if col is None:
        return None
    return "regression" if col.type == "number" else "classification"


def wired_task(spec: TrainSpec) -> str | None:
    """The task your table asks for, if training is on your table."""
    if spec.dataset != "custom" or spec.table is None:
        return None
    return target_task(spec.table, mapping_of(spec))


# --------------------------------------------------------------------------- #
# Classes and categories, in the editor's order
# --------------------------------------------------------------------------- #
def _order_key(text: str) -> tuple:
    try:
        x = float(text)
        if math.isfinite(x) and text.strip() == text and text:
            return (0, x, "")
    except ValueError:
        pass
    return (1, 0.0, text)


def ordered_values(values: Sequence[Any]) -> list[str]:
    """The different values of a column, as text, in order: numbers first (smallest first),
    then words (by their characters) — the editor orders them the same way."""
    return sorted({cell_text(v) for v in values if not is_missing(v)}, key=_order_key)


def class_names(values: Sequence[Any]) -> tuple[list[str], dict[str, int]]:
    """The classes of a target and each one's number: whole numbers from 0 are the classes
    as they are (Stage 9: 0, 1, 2…); any other values are named, numbered in order
    (setosa → 0, versicolor → 1 …). Returns the names and a map text → number."""
    texts = [cell_text(v) for v in values if not is_missing(v)]
    nums = [v for v in values if not is_missing(v) and is_number(v)]
    if texts and len(nums) == len(texts) and all(float(v).is_integer() and float(v) >= 0 for v in nums):
        top = int(max(float(v) for v in nums))
        names = [str(i) for i in range(top + 1)]
        return names, {n: i for i, n in enumerate(names)}
    names = ordered_values(values)
    return names, {n: i for i, n in enumerate(names)}


# --------------------------------------------------------------------------- #
# What was learned from the training rows — kept with the run
# --------------------------------------------------------------------------- #
@dataclass
class ColumnFit:
    """How one column becomes features: its kind, its categories, its fill value and scale."""

    column: str
    kind: str  # number | category | time
    encode: str  # value (a number) | onehot | label
    fill: str
    log: bool
    scale: str
    categories: list[str] = field(default_factory=list)
    fill_value: float | None = None
    shift: float = 0.0  # min-max: the low end; z-score: the mean
    span: float = 1.0  # min-max: high − low; z-score: the spread
    origin: float = 0.0  # time: the column's first moment (ms)
    names: list[str] = field(default_factory=list)


@dataclass
class Fit:
    """Your table as the network reads it: its input features, the target and its task, the
    classes, and how each column became numbers (from the training rows)."""

    task: str
    target: str
    features: list[str]
    columns: list[ColumnFit]
    classes: list[str] | None = None
    #: regression: the training rows' target mean and spread (training learns the target in
    #: these units; predictions are turned back)
    target_mean: float = 0.0
    target_std: float = 1.0
    rows: int = 0
    dropped: int = 0

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @staticmethod
    def from_json(text: str) -> "Fit":
        raw = json.loads(text)
        raw["columns"] = [ColumnFit(**c) for c in raw.get("columns", [])]
        return Fit(**raw)


@dataclass
class Wired:
    X: torch.Tensor
    y: torch.Tensor
    fit: Fit
    #: the table rows that train (in order): the rest have no target or were left out
    kept: list[int]


def _err(message: str, code: str, **facts) -> GraphError:
    return GraphError(message, code=code, facts=facts)


def _number(v: Any, kind: str, origin: float = 0.0) -> float:
    """A cell as a number for its kind (NaN: empty, or not fitting the column)."""
    if kind == "time":
        t = time_value(v)
        return (t - origin) / DAY_MS if t is not None else math.nan
    return float(v) if is_number(v) else math.nan


def _fill_value(kind_values: np.ndarray, how: str) -> float:
    vals = kind_values[~np.isnan(kind_values)]
    if not vals.size or how == "zero":
        return 0.0
    if how == "mean":
        return float(vals.mean())
    if how == "median":
        return float(np.median(vals))
    # mode: the most frequent value (the smallest on a tie)
    uniq, counts = np.unique(vals, return_counts=True)
    return float(uniq[int(np.argmax(counts))])


def _scaled(x: np.ndarray, how: str, train: np.ndarray, cf: ColumnFit) -> np.ndarray:
    if how == "minmax" and train.size:
        lo, hi = float(train.min()), float(train.max())
        cf.shift, cf.span = lo, (hi - lo) or 1.0
    elif how == "zscore" and train.size:
        cf.shift, cf.span = float(train.mean()), float(train.std()) or 1.0
    else:
        return x
    return (x - cf.shift) / cf.span


def _check_structure(table: DataTable, mapping: ColumnMapping) -> dict[str, int]:
    """The wiring's mistakes that stop training, with their codes."""
    names = {c.name: j for j, c in enumerate(table.columns)}
    if mapping.target is None:
        raise _err(tr("choose the target: the column the network learns to give (Data → Wiring)"), "mapping_no_target")
    if mapping.target not in names:
        raise _err(tr("the target column {column!r} is not in the table any more: choose the target again", column=mapping.target),
                   "mapping_unknown_column", column=mapping.target)
    if not mapping.inputs:
        raise _err(tr("no column feeds the network's Input: wire at least one column to it (Data → Wiring)"), "mapping_no_inputs")
    for m in mapping.inputs:
        if m.column not in names:
            raise _err(tr("the column {column!r} feeds the Input but is not in the table any more: wire it again", column=m.column),
                       "mapping_unknown_column", column=m.column)
        if m.column == mapping.target:
            raise _err(tr("the target {column!r} also feeds the Input: the network would be given the answer — take it off the inputs", column=m.column),
                       "mapping_target_input", column=m.column)
        if table.columns[names[m.column]].type in ("text", "image"):
            raise _err(tr("the column {column!r} holds free text, which does not become numbers: take it off the inputs (or make it a category, if it holds a few values)", column=m.column),
                       "mapping_not_numeric", column=m.column)
    return names


def wire(spec: TrainSpec, in_shape: Shape | None = None, outputs: int | None = None) -> Wired:
    """Your table as the network's rows: the inputs as numbers (fitted on the training rows),
    the target as classes or values. ``in_shape`` / ``outputs`` (the network's Input shape and
    its Output's width) are checked when given — the same mistakes the live check names."""
    from .datasets import split_rows  # the split lives with the datasets (it imports this module)

    table = spec.table
    if table is None or not table.rows:
        raise _err(tr("the 'custom' dataset needs rows — paste or upload training examples (each row = the features, then a whole-number class label)"),
                   "custom_missing")
    mapping = mapping_of(spec)
    names = _check_structure(table, mapping)
    task = target_task(table, mapping) or "classification"
    tj = names[mapping.target]
    rows = table.rows
    drop_cols = [names[m.column] for m in mapping.inputs if m.fill == "drop"]
    kinds = {m.column: table.columns[names[m.column]].type for m in mapping.inputs}

    def target_ok(v: Any) -> bool:
        return not is_missing(v) and (task == "classification" or is_number(v))

    def present(j: int, v: Any) -> bool:
        kind = table.columns[j].type
        if is_missing(v):
            return False
        if kind == "category":
            return True
        return not math.isnan(_number(v, kind))

    kept = [i for i, r in enumerate(rows) if target_ok(r[tj]) and all(present(j, r[j]) for j in drop_cols)]
    if not kept:
        raise _err(tr("no row has both a target and every value training needs: fill in the target column (or choose another fill for the empty cells)"),
                   "custom_missing")

    # the target
    tv = [rows[i][tj] for i in kept]
    classes = None
    if task == "classification":
        classes, index = class_names(tv)
        y = torch.tensor([index[cell_text(v)] for v in tv], dtype=torch.long)
        if outputs is not None and len(classes) > outputs:
            raise _err(tr("your target has {n} classes, but the network gives {outputs} scores: give its last layer {n} outputs (one per class)", n=len(classes), outputs=outputs),
                       "custom_label_range", row=None, classes=outputs, needed=len(classes))
    else:  # float32 from the start: the trainer splits on these very values (the same quantile bins)
        y = torch.tensor([float(v) for v in tv], dtype=torch.float32)
        if outputs is not None and outputs != 1:
            raise _err(tr("the target {column!r} is a number to predict, so the network must give one number per row, but its last layer gives {outputs}: give it 1 output", column=mapping.target, outputs=outputs),
                       "regression_output", outputs=outputs)

    # the split training makes — whatever is learned from the data comes from its training rows
    tr_idx, _va, _te = split_rows(y, None, spec.val_fraction, spec.test_fraction, spec.seed)
    train = tr_idx.numpy()

    blocks: list[np.ndarray] = []
    fits: list[ColumnFit] = []
    for m in mapping.inputs:
        j = names[m.column]
        kind = kinds[m.column]
        vals = [rows[i][j] for i in kept]
        if kind == "category":
            cats = ordered_values([r[j] for r in rows])
            onehot = m.encode != "label"
            cf = ColumnFit(column=m.column, kind=kind, encode="onehot" if onehot else "label", fill=m.fill, log=False,
                           scale="none" if onehot else m.scale, categories=cats)
            pos = {c: k for k, c in enumerate(cats)}
            idx = np.array([pos[cell_text(v)] if not is_missing(v) else -1 for v in vals], dtype=np.int64)
            missing = idx < 0
            if missing.any():
                if m.fill == "none":
                    raise _err(tr("the column {column!r} has {count} empty cells among the rows that train: choose what they become (its most frequent value, zero) or drop those rows", column=m.column, count=int(missing.sum())),
                               "mapping_missing", column=m.column, count=int(missing.sum()))
                if m.fill != "zero":
                    seen = idx[train][idx[train] >= 0]
                    mode = int(np.bincount(seen).argmax()) if seen.size else 0
                    cf.fill_value = float(mode)
                    idx = np.where(missing, mode, idx)
            if onehot:
                block = np.zeros((len(vals), len(cats)), dtype=np.float64)
                rows_on = np.nonzero(idx >= 0)[0]
                block[rows_on, idx[rows_on]] = 1.0
                cf.names = [f"{m.column}={c}" for c in cats]
            else:
                x = np.where(idx >= 0, idx, 0).astype(np.float64)
                block = _scaled(x, cf.scale, x[train], cf)[:, None]
                cf.names = [m.column]
        else:
            origin = 0.0
            if kind == "time":
                moments = [time_value(r[j]) for r in rows]
                moments = [t for t in moments if t is not None]
                origin = min(moments) if moments else 0.0
            cf = ColumnFit(column=m.column, kind=kind, encode="value", fill=m.fill, log=bool(m.log and kind == "number"),
                           scale=m.scale, origin=origin)
            x = np.array([_number(v, kind, origin) for v in vals], dtype=np.float64)
            if cf.log:
                seen = x[~np.isnan(x)]
                if (seen < 0).any():
                    raise _err(tr("the column {column!r} has values below zero, and log(1 + x) takes none: turn its log off", column=m.column),
                               "mapping_log_negative", column=m.column)
                x = np.log1p(x)
            missing = np.isnan(x)
            if missing.any():
                if m.fill == "none":
                    raise _err(tr("the column {column!r} has {count} empty (or misfit) cells among the rows that train: choose what they become (the mean, the median, zero) or drop those rows", column=m.column, count=int(missing.sum())),
                               "mapping_missing", column=m.column, count=int(missing.sum()))
                cf.fill_value = _fill_value(x[train], m.fill)
                x = np.where(missing, cf.fill_value, x)
            block = _scaled(x, m.scale, x[train], cf)[:, None]
            cf.names = [m.column]
        blocks.append(block)
        fits.append(cf)

    X = np.concatenate(blocks, axis=1) if blocks else np.zeros((len(kept), 0))
    width = int(X.shape[1])
    if in_shape is not None and width != numel(in_shape):
        raise _err(tr("your inputs give {width} feature(s) per row (after encoding), but the Input takes {feat}: set the Input to {width}, or change the inputs", width=width, feat=numel(in_shape)),
                   "custom_row_length", row=None, features=numel(in_shape), row_features=width)
    fit = Fit(task=task, target=mapping.target, features=[n for cf in fits for n in cf.names], columns=fits,
              classes=classes, rows=len(kept), dropped=len(rows) - len(kept))
    if task == "regression" and train.size:
        yt = y.double().numpy()[train]
        fit.target_mean, fit.target_std = float(yt.mean()), float(yt.std()) or 1.0
    Xt = torch.tensor(X, dtype=torch.float32)
    if in_shape is not None:
        Xt = Xt.reshape(len(kept), *in_shape)
    return Wired(Xt, y, fit, kept)


def fit_of(spec: TrainSpec, in_shape: Shape | None = None, outputs: int | None = None) -> Fit | None:
    """What training on your table learns about it (None for another dataset, or a table that
    cannot be trained on yet)."""
    if spec.dataset != "custom" or spec.table is None:
        return None
    try:
        return wire(spec, in_shape, outputs).fit
    except GraphError:
        return None


def row_features(fit: Fit, row: Sequence[Any]) -> np.ndarray:
    """One row of your table's values (one per input column, in the wiring's order) as the
    network's input features — made the way training made them."""
    if len(row) != len(fit.columns):
        raise _err(tr("give one value per input column ({n}: {names}), as in the table", n=len(fit.columns), names=", ".join(c.column for c in fit.columns)),
                   "predict_input")
    out: list[float] = []
    for cf, v in zip(fit.columns, row):
        if cf.kind == "category":
            text = cell_text(v).strip() if not is_missing(v) else ""
            if text and text not in cf.categories:
                raise _err(tr("{column!r} has no value {value!r} in the table it learned from; it knows: {known}", column=cf.column, value=text, known=", ".join(cf.categories[:12])),
                           "predict_input")
            k = cf.categories.index(text) if text else (int(cf.fill_value) if cf.fill_value is not None else None)
            if k is None:
                if cf.fill in ("none", "drop"):
                    raise _err(tr("give {column!r} a value", column=cf.column), "predict_input")
            if cf.encode == "onehot":
                vec = [0.0] * len(cf.categories)
                if k is not None:
                    vec[k] = 1.0
                out += vec
            else:
                out.append((float(k or 0) - cf.shift) / cf.span if cf.scale != "none" else float(k or 0))
            continue
        x = _number(v if not isinstance(v, str) or cf.kind == "time" else _parse(v), cf.kind, cf.origin)
        if math.isnan(x):
            if cf.fill_value is None:
                raise _err(tr("give {column!r} a number", column=cf.column), "predict_input")
            x = cf.fill_value
        elif cf.log:
            if x < 0:
                raise _err(tr("{column!r} cannot be below zero (it is read as log(1 + x))", column=cf.column), "predict_input")
            x = math.log1p(x)
        if cf.scale != "none":
            x = (x - cf.shift) / cf.span
        out.append(x)
    return np.array(out, dtype=np.float32)


def _parse(text: str) -> Any:
    """A number typed as text (3.5 or 3,5), else the text."""
    t = text.strip().replace(",", ".") if text.count(",") == 1 and "." not in text else text.strip()
    try:
        return float(t)
    except ValueError:
        return text
