"""Datasets as tables (Stage 27).

Every dataset — the built-in ones and your own — is one kind of thing: a table of typed
columns and rows. A column holds numbers, categories (a few values, like classes), text,
pictures or points in time. This module describes a column (:func:`column_stats`: how
many values fit its type, are missing or are something else, the different values,
minimum / maximum / mean / standard deviation, a histogram, the class balance) and shows
a dataset as a table, page by page (:func:`dataset_table`): the rows training sees, the
same split into training / validation / test, every column's statistics over all rows.

Your own table (``DataTable``, saved with the project) lives in the editor, which reads,
edits and describes it itself — with the same rules: both sides are tested on the same
cases (``frontend/src/app/core/table-cases.json``, written by the backend's tests), so a
column's numbers are the same wherever they are counted. :func:`table_from_rows` turns the
rows of older projects (``train.custom_rows``) into a table.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch

from .datasets import DatasetDef, canonical_dataset_id, get_dataset, make_rows, split_rows
from .generative import image_items
from .i18n import tr
from .predict import class_labels
from .schema import (
    CategoryCount,
    ColumnStats,
    GalleryImage,
    GraphSpec,
    Hist,
    TableColumnInfo,
    TableRowOut,
    TableView,
)
from .text import text_vocab
from .trainer import data_shapes

HIST_BINS = 20
#: a category's values listed (the class balance) — the most frequent ones
TOP_MAX = 50
#: a network input of at most this many numbers gets a column per number
WIDE = 64
#: numbers of a wide input shown in its one text cell
SHORT_VALUES = 12
#: the datasets kept ready for paging (their rows are made once, then read page by page)
_CACHE_ENTRIES = 3
_CACHE_BYTES = 512 * 2**20

# --------------------------------------------------------------------------- #
# Cells
# --------------------------------------------------------------------------- #
_ISO = re.compile(
    r"^(\d{4})-(\d{1,2})-(\d{1,2})(?:[T ](\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d{1,9}))?)?)?\s*(Z|[+-]\d{2}(?::?\d{2})?)?$",
    re.IGNORECASE,
)
_DMY = re.compile(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?$")
_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _leap(y: int) -> bool:
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)


def _days_from_civil(y: int, m: int, d: int) -> int:
    """Days from 1970-01-01 to a date of the proleptic Gregorian calendar."""
    y -= 1 if m <= 2 else 0
    era = (y if y >= 0 else y - 399) // 400
    yoe = y - era * 400
    doy = (153 * (m + (-3 if m > 2 else 9)) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def time_value(v: Any) -> float | None:
    """A point in time written as text — ``2024-03-01``, ``2024-03-01 14:30``,
    ``2024-03-01T14:30:05.250Z``, ``2024-03-01T14:30+03:00`` or ``01.03.2024 14:30`` — as
    milliseconds since 1970 (UTC; without a time zone, the time as written). None for
    anything else, an impossible date (31 February) included."""
    if not isinstance(v, str):
        return None
    s = v.strip()
    m = _ISO.match(s)
    if m:
        y, mo, d, h, mi, sec, frac, zone = m.groups()
    else:
        m = _DMY.match(s)
        if not m:
            return None
        d, mo, y, h, mi, sec = m.groups()
        frac = zone = None
    y, mo, d = int(y), int(mo), int(d)
    h, mi, sec = int(h or 0), int(mi or 0), int(sec or 0)
    if y < 1000 or not 1 <= mo <= 12:
        return None
    if not 1 <= d <= (29 if mo == 2 and _leap(y) else _DAYS[mo - 1]) or h > 23 or mi > 59 or sec > 59:
        return None
    ms = int((frac or "")[:3].ljust(3, "0"))
    off = 0
    if zone and zone.upper() != "Z":
        digits = zone[1:].replace(":", "")
        oh, om = int(digits[:2]), int(digits[2:4] or 0)
        if oh > 23 or om > 59:
            return None
        off = (-1 if zone[0] == "-" else 1) * (oh * 60 + om)
    return float(((_days_from_civil(y, mo, d) * 24 + h) * 60 + mi - off) * 60_000 + sec * 1000 + ms)


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and math.isfinite(v)


def is_missing(v: Any) -> bool:
    """An empty cell: nothing, an empty text, or a number that is not one (NaN)."""
    if v is None:
        return True
    if isinstance(v, str):
        return not v.strip()
    return isinstance(v, (float, np.floating)) and math.isnan(v)


def fits(kind: str, v: Any) -> bool:
    """Whether a value (not a missing one) fits a column of this type."""
    if kind == "number":
        return _is_number(v)
    if kind == "category":
        return _is_number(v) or isinstance(v, str)
    if kind == "text":
        return isinstance(v, str)
    if kind == "time":
        return time_value(v) is not None
    return True  # a picture


# --------------------------------------------------------------------------- #
# Column statistics — the editor counts its tables the same way (table-cases.json)
# --------------------------------------------------------------------------- #
def _hist(xs: np.ndarray, lo: float, hi: float, bins: int = HIST_BINS) -> Hist:
    if hi == lo:
        return Hist(lo=lo, hi=hi, counts=[int(xs.size)])
    k = np.floor((xs - lo) / (hi - lo) * bins)
    k = np.clip(k, 0, bins - 1).astype(np.int64)
    return Hist(lo=lo, hi=hi, counts=np.bincount(k, minlength=bins).tolist())


def _describe(st: ColumnStats, xs: np.ndarray) -> None:
    """Minimum, maximum, mean, standard deviation (of the values themselves, not of a
    sample: divided by n) and a histogram of 20 equal bins. The sums run in row order,
    as the editor's do, so both get the very same numbers."""
    if not xs.size:
        return
    lo, hi = float(xs.min()), float(xs.max())
    with np.errstate(over="ignore", invalid="ignore"):  # numbers too big to add up: no mean
        mean = float(np.cumsum(xs)[-1]) / xs.size
        d = xs - mean
        std = math.sqrt(float(np.cumsum(d * d)[-1]) / xs.size)
    if not all(math.isfinite(v) for v in (lo, hi, mean, std)):
        return
    st.min, st.max, st.mean, st.std = lo, hi, mean, std
    st.hist = _hist(xs, lo, hi)


def _category_key(item: tuple[Any, int]) -> tuple:
    value, count = item
    if isinstance(value, str):
        return (-count, 1, 0.0, value)
    return (-count, 0, float(value), "")


def column_stats(kind: str, values: Sequence[Any] | np.ndarray) -> ColumnStats:
    """What a column of this type holds (see :class:`ColumnStats`)."""
    if kind == "number" and isinstance(values, np.ndarray):  # a dataset's numbers: no text in there
        xs = values.astype(np.float64).ravel()
        ok = np.isfinite(xs)
        st = ColumnStats(count=int(ok.sum()), missing=int(np.isnan(xs).sum()))
        st.invalid = int(xs.size) - st.count - st.missing
        good = xs[ok]
        st.unique = int(np.unique(good).size)
        _describe(st, good)
        return st
    good: list[Any] = []
    missing = invalid = 0
    for v in values:
        if is_missing(v):
            missing += 1
        elif fits(kind, v):
            good.append(v)
        else:
            invalid += 1
    st = ColumnStats(count=len(good), missing=missing, invalid=invalid)
    if kind == "number":
        xs = np.array([float(v) for v in good], dtype=np.float64)
        st.unique = int(np.unique(xs).size)
        _describe(st, xs)
    elif kind == "category":
        tally: dict[Any, int] = {}
        for v in good:
            key = v if isinstance(v, str) else float(v)
            tally[key] = tally.get(key, 0) + 1
        order = sorted(tally.items(), key=_category_key)
        st.unique = len(order)
        st.top = [CategoryCount(value=_plain(k), count=c) for k, c in order[:TOP_MAX]]
        st.others = max(0, len(order) - TOP_MAX)
    elif kind == "text":
        st.unique = len(set(good))
        _describe(st, np.array([len(s) for s in good], dtype=np.float64))
    elif kind == "time":
        ms = np.array([time_value(v) for v in good], dtype=np.float64)
        st.unique = int(np.unique(ms).size)
        _describe(st, ms)
    return st


def _plain(v: Any) -> int | float | str:
    """A number as an int when it is whole (the class 3, not 3.0)."""
    if isinstance(v, str):
        return v
    f = float(v)
    return int(f) if f.is_integer() and abs(f) < 2**53 else f


def image_stats(x: torch.Tensor) -> ColumnStats:
    """A column of pictures: their size (channels × height × width) and their mean
    brightness, one number per picture (0 = black, 1 = white)."""
    means = x.detach().flatten(1).double().mean(1).cpu().numpy() if x.shape[0] else np.zeros(0)
    st = ColumnStats(count=int(x.shape[0]), shape=[int(s) for s in x.shape[1:]])
    _describe(st, means)
    return st


# --------------------------------------------------------------------------- #
# Older projects: rows of numbers -> a table
# --------------------------------------------------------------------------- #
def table_from_rows(rows: list) -> dict:
    """Stage 9's rows — the features, then a whole-number class label — as a table:
    columns ``x1 … xk`` (numbers) and ``label`` (a category). A row shorter than the
    longest one gets empty cells."""
    rows = [r for r in rows if isinstance(r, list)]
    width = max((len(r) for r in rows), default=0)
    if not width:
        return {"columns": [], "rows": []}
    columns = [{"name": f"x{j + 1}", "type": "number"} for j in range(width - 1)]
    columns.append({"name": "label", "type": "category"})
    return {"columns": columns,
            "rows": [[_plain(v) if _is_number(v) else v for v in r] + [None] * (width - len(r)) for r in rows]}


# --------------------------------------------------------------------------- #
# A dataset as a table, page by page
# --------------------------------------------------------------------------- #
@dataclass
class _Built:
    """A dataset's rows, made once and kept for paging through them."""

    ds: DatasetDef
    X: torch.Tensor
    y: np.ndarray | None
    parts: np.ndarray
    columns: list[tuple[str, str]]
    label_col: int | None
    #: the text column's cells (a text's windows, the token ids), for showing and finding
    texts: list[str] | None
    #: the characters of "Your text": its classes
    vocab: list[str] | None
    nbytes: int
    stats: list[ColumnStats | None] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


_CACHE: OrderedDict[str, _Built] = OrderedDict()
_CACHE_LOCK = threading.Lock()


def _key(spec: GraphSpec, in_shape: tuple[int, ...], num_classes: int) -> str:
    t = spec.train
    ds = canonical_dataset_id(t.dataset)
    digest = None
    if ds == "text":
        digest = hashlib.sha1((t.text or "").encode("utf-8")).hexdigest()
    elif ds == "custom":
        digest = hashlib.sha1(json.dumps(t.custom_rows).encode()).hexdigest()
    return json.dumps({"ds": ds, "shape": list(in_shape), "classes": num_classes, "samples": t.samples,
                       "seed": t.seed, "val": t.val_fraction, "test": t.test_fraction, "data": digest}, sort_keys=True)


def _short(row: list[float]) -> str:
    head = " ".join(f"{v:.3g}" for v in row[:SHORT_VALUES])
    return head + (f" … (+{len(row) - SHORT_VALUES})" if len(row) > SHORT_VALUES else "")


def _build(spec: GraphSpec, in_shape: tuple[int, ...], num_classes: int) -> _Built:
    t = spec.train
    ds = get_dataset(t.dataset)
    X, y, groups = make_rows(t.dataset, in_shape, num_classes, t, torch.device("cpu"))
    tr_idx, va_idx, te_idx = split_rows(y, groups, t.val_fraction, t.test_fraction, t.seed)
    parts = np.zeros(int(X.shape[0]), dtype=np.int8)
    parts[va_idx.numpy()] = 1
    parts[te_idx.numpy()] = 2
    columns: list[tuple[str, str]] = []
    texts = vocab = None
    if ds.id == "text":
        vocab = list(text_vocab(t.text or "", num_classes))
        texts = ["".join(vocab[int(v)] if 0 <= int(v) < len(vocab) else "?" for v in row) for row in X.long().tolist()]
        columns.append(("window", "text"))
    elif ds.id == "tokens":
        texts = [" ".join(str(int(v)) for v in row) for row in X.long().tolist()]
        columns.append(("tokens", "text"))
    elif X.dim() == 4 and int(X.shape[1]) in (1, 3):
        columns.append(("image", "image"))
    elif X[0].numel() <= WIDE:
        columns += [(f"x{j + 1}", "number") for j in range(int(X[0].numel()))]
    else:
        columns.append(("values", "text"))  # its cells are made page by page
    # the class of a row: its label — for a language model's windows the character after the window
    yy = None
    if y is not None and y.dim() in (1, 2):
        yy = (y if y.dim() == 1 else y[:, -1]).detach().cpu().numpy().astype(np.int64)
    label_col = None
    if yy is not None:
        label_col = len(columns)
        columns.append(("next" if ds.id in ("text", "tokens") else "label", "category"))
    nbytes = int(X.element_size() * X.numel()) + sum(len(s) for s in texts or [])
    return _Built(ds, X, yy, parts, columns, label_col, texts, vocab, nbytes)


def _built(spec: GraphSpec, in_shape: tuple[int, ...], num_classes: int) -> _Built:
    key = _key(spec, in_shape, num_classes)
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
            return hit
    built = _build(spec, in_shape, num_classes)  # outside the lock: another dataset may page meanwhile
    with _CACHE_LOCK:
        _CACHE[key] = built
        _CACHE.move_to_end(key)
        while len(_CACHE) > 1 and (len(_CACHE) > _CACHE_ENTRIES or sum(b.nbytes for b in _CACHE.values()) > _CACHE_BYTES):
            _CACHE.popitem(last=False)
    return built


def clear_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()


def _classes(b: _Built, num_classes: int) -> list[str] | None:
    if b.label_col is None:
        return None
    if b.vocab is not None:
        return list(b.vocab)
    return class_labels(b.ds.id, num_classes)


def _column_stats(b: _Built) -> list[ColumnStats | None]:
    """Every column's statistics over all the rows (made once per dataset)."""
    with b.lock:
        if b.stats is not None:
            return b.stats
        flat = b.X.detach().flatten(1).cpu().numpy() if b.columns[0][1] == "number" else None
        out: list[ColumnStats | None] = []
        for j, (name, kind) in enumerate(b.columns):
            if kind == "number":
                out.append(column_stats("number", flat[:, j]))
            elif kind == "image":
                out.append(image_stats(b.X))
            elif kind == "text":
                out.append(column_stats("text", b.texts) if b.texts is not None else None)
            else:  # the classes, counted by their numbers (their names come per request, in its language)
                out.append(column_stats("category", b.y.tolist()))
        b.stats = out
        return out


def _cells(b: _Built, rows: np.ndarray, classes: list[str] | None) -> list[list[Any]]:
    """The cells of these rows: numbers to 6 significant digits, a picture as one."""
    if not rows.size:
        return []
    X = b.X[torch.from_numpy(rows.astype(np.int64))]
    pictures = [GalleryImage(**p) for p in image_items(X, [])] if b.columns[0][1] == "image" else None
    flat = X.flatten(1).tolist() if b.columns[0][1] in ("number",) or b.columns[0][0] == "values" else None
    out = []
    for k, i in enumerate(rows.tolist()):
        cells: list[Any] = []
        for j, (name, kind) in enumerate(b.columns):
            if kind == "image":
                cells.append(pictures[k])
            elif kind == "number":
                cells.append(_plain(float(f"{flat[k][j]:.6g}")))
            elif j == b.label_col:
                c = int(b.y[i])
                cells.append(classes[c] if classes and 0 <= c < len(classes) else str(c))
            elif b.texts is not None:
                cells.append(b.texts[i])
            else:
                cells.append(_short(flat[k]))
        out.append(cells)
    return out


def dataset_table(spec: GraphSpec, offset: int = 0, limit: int = 60, part: int | None = None,
                  label: int | None = None, search: str = "", stats: bool = True) -> TableView:
    """A dataset as a table (see :class:`TableView`): the rows training sees for this
    network — the same rows, the same split — a page at a time."""
    in_shape, num_classes = data_shapes(spec)
    b = _built(spec, tuple(int(s) for s in in_shape), num_classes)
    classes = _classes(b, num_classes)
    n = int(b.X.shape[0])
    mask = np.ones(n, dtype=bool)
    if part is not None:
        mask &= b.parts == part
    if label is not None and b.y is not None:
        mask &= b.y == label
    needle = search.strip().casefold()
    if needle:
        found = np.zeros(n, dtype=bool)
        if b.texts is not None:
            found |= np.fromiter((needle in s.casefold() for s in b.texts), dtype=bool, count=n)
        if b.y is not None and classes:
            hit = np.array([needle in c.casefold() for c in classes], dtype=bool)
            ok = (b.y >= 0) & (b.y < len(classes))
            found[ok] |= hit[b.y[ok]]
        mask &= found
    idx = np.nonzero(mask)[0]
    page = idx[offset:offset + limit]
    col_stats = _column_stats(b) if stats else [None] * len(b.columns)
    columns = []
    for j, (name, kind) in enumerate(b.columns):
        st = col_stats[j]
        if st is not None and j == b.label_col and classes:
            st = st.model_copy(update={"top": [CategoryCount(value=classes[int(t.value)] if 0 <= int(t.value) < len(classes) else str(t.value), count=t.count) for t in st.top]})
        columns.append(TableColumnInfo(name=name, type=kind, stats=st, classes=classes if j == b.label_col else None))
    part_classes = None
    if b.y is not None and classes and len(classes) <= TOP_MAX:
        part_classes = [np.bincount(b.y[(b.parts == p) & (b.y >= 0)], minlength=len(classes))[:len(classes)].tolist()
                        for p in range(3)]
    return TableView(
        dataset=b.ds.id,
        dataset_name=tr(b.ds.name),
        description=tr(b.ds.description),
        columns=columns,
        label_column=b.label_col,
        total=n,
        matched=int(idx.size),
        offset=offset,
        rows=[TableRowOut(index=int(i), part=int(b.parts[i]), cells=c) for i, c in zip(page.tolist(), _cells(b, page, classes))],
        parts=[int((b.parts == p).sum()) for p in range(3)],
        part_classes=part_classes,
    )
