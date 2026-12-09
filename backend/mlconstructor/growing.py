"""Stage 33 — growing networks in the app: GNG, SOINN, ESOINN and a genetic algorithm.

The catalogue (every growth rule and every limit with what it does, presets per algorithm), the data
(a 2D shape, or the very rows the project trains on), a growth run streamed snapshot by snapshot,
what every rule and limit did, in words, and the standalone Python export.

The growing itself is ``growing_core`` (plain NumPy): the export copies it whole, so the exported
script grows the same network from the same data and seed.
"""

from __future__ import annotations

import contextvars
import inspect
import math
import queue
import re
import threading
from dataclasses import dataclass, field

import numpy as np

from . import growing_core as core
from .i18n import N_, current_lang, tr

#: rows a network grows on at most (a larger dataset is sampled, and told)
MAX_ROWS = 10000
#: features a row may have at most
MAX_FEATURES = 4096
#: numbers a grown network may keep in the project file (nodes x features)
MAX_SAVED_NUMBERS = 200_000
#: the points drawn under the network
MAX_POINTS = 1500

ALGORITHMS = {
    "gng": {
        "name": N_("Growing neural gas (GNG)"),
        "summary": N_("Starts from two nodes and adds one every λ steps where the error is largest; the winner and "
                      "its neighbours move towards each input, edges age and die. It covers the shape of the data, "
                      "rings and holes included."),
        "rules": ["insert", "edge_new", "edge_died", "node_lonely", "moved_b", "moved_n"],
    },
    "soinn": {
        "name": "SOINN",
        "summary": N_("Learns online with no set number of nodes: an input far from what the network knows becomes "
                      "a node, lonely and rarely winning nodes go as noise. The clusters are what stays connected."),
        "rules": ["insert_new", "edge_new", "edge_died", "noise_removed", "moved_b", "moved_n"],
    },
    "esoinn": {
        "name": "ESOINN",
        "summary": N_("SOINN with density: nodes earn density where the data is thick, peaks of density make "
                      "subclasses, and two subclasses stay apart where the density between them sinks."),
        "rules": ["insert_new", "edge_new", "edge_died", "noise_removed", "subclasses", "merge", "edge_split",
                  "link_refused", "moved_b", "moved_n"],
    },
    "ga": {
        "name": N_("Genetic algorithm"),
        "summary": N_("A population of genomes, each a set of nodes; the fitter ones (their nodes cover the data, or "
                      "their labels are right, minus a cost per node) have children by crossover and mutation. "
                      "Fitness and diversity are tracked generation by generation."),
        "rules": ["elite", "crossover", "mut_move", "mut_add", "mut_remove", "improved"],
    },
}


def _p(key, symbol, label, help, lo, hi, integer=False, rule=None):
    return {"key": key, "symbol": symbol, "label": label, "help": help, "lo": lo, "hi": hi, "integer": integer,
            "rule": rule}


_EDGE_LIFE = N_("Edge lifetime")
PARAMS = {
    "gng": [
        _p("lam", "λ", N_("Insert every"), N_("Every λ steps a node goes in halfway between the node with the largest "
                                              "error and its worst neighbour. Smaller: the network grows faster, and "
                                              "coarser."), 1, 100000, True, "insert"),
        _p("eps_b", "ε_b", N_("Winner's step"), N_("The share of the way to each input the winner moves. Larger: it "
                                                   "follows the data faster, but jitters."), 0.0, 1.0, False, "moved_b"),
        _p("eps_n", "ε_n", N_("Neighbours' step"), N_("The share of the way the winner's neighbours move. Larger: the "
                                                      "network holds together tighter and smooths out details."),
           0.0, 1.0, False, "moved_n"),
        _p("max_age", "a_max", _EDGE_LIFE, N_("An edge not renewed for this many wins of its node dies, and a node "
                                              "left with no edges goes. Smaller: the network breaks into pieces "
                                              "sooner."), 1, 100000, True, "edge_died"),
        _p("alpha", "α", N_("Error cut on insertion"), N_("When a node goes in, the errors of the two nodes it sits "
                                                          "between are multiplied by α. Smaller: the next insertions "
                                                          "go elsewhere sooner."), 0.0, 1.0, False, "insert"),
        _p("beta", "β", N_("Error decay"), N_("Every step every node's error shrinks by this share. Larger: old errors "
                                              "are forgotten sooner and insertions follow the recent data."),
           0.0, 1.0, False, None),
    ],
    "soinn": [
        _p("lam", "λ", N_("Clean-up every"), N_("Every λ steps the nodes that look like noise go: lonely ones, and ones "
                                                "with a single neighbour that rarely win."), 1, 100000, True,
           "noise_removed"),
        _p("max_age", "a_max", _EDGE_LIFE, N_("An edge not renewed for this many wins of its node dies. Smaller: "
                                              "clusters part more readily."), 1, 100000, True, "edge_died"),
        _p("c", "c", N_("Noise bar"), N_("A node with one neighbour goes as noise when it wins less than c times the "
                                         "mean. Larger: more nodes go as noise."), 0.0, 100.0, False, "noise_removed"),
    ],
    "esoinn": [
        _p("lam", "λ", N_("Clean-up every"), N_("Every λ steps the subclasses are marked again and the nodes that look "
                                                "like noise go."), 1, 100000, True, "noise_removed"),
        _p("max_age", "a_max", _EDGE_LIFE, N_("An edge not renewed for this many wins of its node dies. Smaller: "
                                              "clusters part more readily."), 1, 100000, True, "edge_died"),
        _p("c1", "c₁", N_("Noise bar, two neighbours"), N_("A node with two neighbours goes when its density is under "
                                                           "c₁ times the mean (a node newer than a period is kept)."),
           0.0, 100.0, False, "noise_removed"),
        _p("c2", "c₂", N_("Noise bar, one neighbour"), N_("A node with one neighbour goes when its density is under c₂ "
                                                          "times the mean."), 0.0, 100.0, False, "noise_removed"),
        _p("k", "k", N_("Density contrast"), N_("A winner earns 1 / (1 + k·d)² of density, d its mean distance to its "
                                                "neighbours in mean edge lengths. Larger: peaks of density stand out "
                                                "and subclasses part more readily, but thin clusters break more "
                                                "easily."), 0.0, 100.0, False, "edge_split"),
    ],
    "ga": [
        _p("population", "N", N_("Population"), N_("How many genomes (sets of nodes) live in each generation."),
           2, 200, True, None),
        _p("tournament", "t", N_("Tournament"), N_("A parent is the best of this many genomes picked at random. "
                                                   "Larger: stronger selection, less diversity."), 1, 50, True, None),
        _p("elite", "e", N_("Elite"), N_("This many best genomes go on to the next generation unchanged, so the best "
                                         "fitness never falls."), 0, 50, True, "elite"),
        _p("crossover", "p_c", N_("Crossover"), N_("The chance a child takes nodes from two parents: those on one side "
                                                   "of a random cut from one, the rest from the other."),
           0.0, 1.0, False, "crossover"),
        _p("move", "p_m", N_("Move nodes"), N_("The chance each node of a child moves a little."), 0.0, 1.0, False,
           "mut_move"),
        _p("sigma", "σ", N_("Move size"), N_("How far a node moves: about σ of the data's spread."), 0.0, 10.0, False,
           "mut_move"),
        _p("add", "p₊", N_("Add a node"), N_("The chance a child gets one more node, at a random row of the data."),
           0.0, 1.0, False, "mut_add"),
        _p("remove", "p₋", N_("Remove a node"), N_("The chance a child loses one of its nodes."), 0.0, 1.0, False,
           "mut_remove"),
        _p("node_cost", "λₙ", N_("Cost of a node"), N_("Fitness loses this much per node: the larger, the fewer nodes "
                                                       "the genomes keep."), 0.0, 10.0, False, None),
        _p("init_nodes", "k₀", N_("Starting nodes"), N_("Each genome of the first generation has from 2 to this many "
                                                        "nodes."), 2, 500, True, None),
    ],
}

LIMITS = [
    _p("steps", "T", N_("Steps"), N_("How many inputs the network learns from, one per step (the genetic algorithm: "
                                     "generations)."), 1, 500000, True),
    _p("max_nodes", "N_max", N_("At most nodes"), N_("No more nodes than this: an insertion beyond it is skipped, and "
                                                     "counted."), 2, 2000, True),
    _p("max_edges", "E_max", N_("At most edges"), N_("No more edges than this: a new edge beyond it is not made, and "
                                                     "counted."), 1, 20000, True),
    _p("budget", "B", N_("Node budget"), N_("At most this many new nodes per period of λ steps (the genetic algorithm: "
                                            "per generation); 0: no budget."), 0, 1000, True),
    _p("min_dist", "d_min", N_("Minimum distance"), N_("A new node closer than this to another one is not added (in the "
                                                       "units of the data); 0: off."), 0.0, 1e6, False),
    _p("target_error", "e*", N_("Target error"), N_("Stop once the quantization error is this low; 0: off."),
       0.0, 1e6, False),
    _p("patience", "P", N_("Stop without growth"), N_("Stop when the network has not grown for this many steps (the "
                                                      "genetic algorithm: when the best fitness has not improved for "
                                                      "this many generations); 0: off."), 0, 500000, True),
    _p("seconds", "s", N_("Time limit"), N_("Stop after this many seconds."), 0.5, 120.0, False),
    _p("memory_mb", "MB", N_("Memory"), N_("The nodes may take at most this many megabytes (the genetic algorithm: all "
                                           "its genomes together)."), 1.0, 1024.0, False),
]

#: the limits each algorithm starts with (the rest as in growing_core.LIMITS)
START_LIMITS = {"gng": {"steps": 20000, "max_nodes": 100}, "soinn": {"steps": 10000, "max_nodes": 300},
                "esoinn": {"steps": 10000, "max_nodes": 300}, "ga": {"steps": 60, "max_nodes": 40}}

RULES = {
    "insert": N_("Nodes inserted every λ steps: {n}"),
    "insert_new": N_("Inputs beyond the thresholds that became nodes: {n}"),
    "edge_new": N_("Edges made: {n}"),
    "edge_died": N_("Edges that grew too old and died: {n}"),
    "node_lonely": N_("Nodes left with no edges and removed: {n}"),
    "noise_removed": N_("Nodes removed as noise: {n}"),
    "moved_b": N_("The winner's mean step: {n}"),
    "moved_n": N_("A neighbour's mean step: {n}"),
    "subclasses": N_("Subclasses now: {n}"),
    "merge": N_("Subclasses joined: {n}"),
    "edge_split": N_("Edges between subclasses cut: {n}"),
    "link_refused": N_("Edges between subclasses refused: {n}"),
    "elite": N_("Genomes kept as the elite: {n}"),
    "crossover": N_("Children by crossover: {n}"),
    "mut_move": N_("Nodes moved by mutation: {n}"),
    "mut_add": N_("Nodes added by mutation: {n}"),
    "mut_remove": N_("Nodes removed by mutation: {n}"),
    "improved": N_("Generations that improved the best: {n}"),
}

LIMIT_TEXT = {
    "max_nodes": N_("The node limit ({limit}) was reached {at}; insertions skipped: {count}"),
    "max_edges": N_("The edge limit ({limit}) was reached {at}; edges not made: {count}"),
    "budget": N_("The node budget ({limit} per period) ran out {at}; insertions put off: {count}"),
    "min_dist": N_("The minimum distance ({limit}) first turned a node away {at}; nodes turned away: {count}"),
    "memory": N_("The memory cap ({limit} MB) was reached {at}; insertions skipped: {count}"),
    "seconds": N_("The time limit ({limit} s) stopped the growth {at}"),
    "target_error": N_("The target error ({limit}) was reached {at}: the growth stopped"),
    "patience": N_("No growth for {limit} steps: the growth stopped {at}"),
}
#: the limit a code stands for (``memory`` is ``memory_mb``)
LIMIT_KEY = {"memory": "memory_mb"}

SHAPES = {"ring": N_("Ring"), "rings": N_("Two rings"), "moons": N_("Two moons"), "spiral": N_("Two spirals"),
          "blobs": N_("Clusters"), "overlap": N_("Overlapping clusters"), "square": N_("Square")}
#: shapes whose points are all one part: nothing to label nodes by
UNLABELLED = ("ring", "square")

PRESETS = [
    {"id": "gng-ring", "name": N_("GNG covers a ring"), "algorithm": "gng",
     "shape": {"kind": "ring", "points": 1500, "noise": 0.0}, "params": {}, "limits": {"steps": 20000, "max_nodes": 60}},
    {"id": "gng-moons", "name": N_("GNG on two moons, nodes labelled"), "algorithm": "gng",
     "shape": {"kind": "moons", "points": 1500, "noise": 0.0}, "params": {}, "limits": {"steps": 20000, "max_nodes": 80}},
    {"id": "soinn-noise", "name": N_("SOINN finds the clusters through noise"), "algorithm": "soinn",
     "shape": {"kind": "blobs", "points": 1000, "noise": 0.1, "clusters": 4}, "params": {},
     "limits": {"steps": 10000, "max_nodes": 300}},
    {"id": "esoinn-noise", "name": N_("ESOINN finds the clusters through noise"), "algorithm": "esoinn",
     "shape": {"kind": "blobs", "points": 1000, "noise": 0.1, "clusters": 4}, "params": {},
     "limits": {"steps": 10000, "max_nodes": 300}},
    {"id": "esoinn-overlap", "name": N_("ESOINN on overlapping clusters, sharper density"), "algorithm": "esoinn",
     "shape": {"kind": "overlap", "points": 1500, "noise": 0.0}, "params": {"k": 5.0},
     "limits": {"steps": 10000, "max_nodes": 300}},
    {"id": "ga-clusters", "name": N_("Evolution finds the clusters"), "algorithm": "ga",
     "shape": {"kind": "blobs", "points": 800, "noise": 0.0, "clusters": 4}, "params": {}, "labels": False,
     "limits": {"steps": 60, "max_nodes": 40}},
]


def _num(x) -> str:
    """A number for a text in the request's language (1 234,5 in Russian)."""
    if isinstance(x, (bool, np.bool_)):
        x = int(x)
    if isinstance(x, (int, np.integer)) or (isinstance(x, float) and x.is_integer() and abs(x) >= 1):
        text = f"{int(x):,}"
    elif abs(x) >= 100:
        text = f"{round(x):,}"
    elif x and abs(x) < 0.001:
        text = np.format_float_positional(x, precision=3, unique=False, fractional=False, trim="-")
    else:
        text = f"{x:.3g}"
    if current_lang() == "ru":
        text = text.replace(",", " ").replace(".", ",")
    return text


def catalog() -> dict:
    """Every algorithm with its growth rules, the limits, the shapes and the presets, in the request's language."""
    algos = []
    for aid, a in ALGORITHMS.items():
        params = [{**d, "label": tr(d["label"]), "help": tr(d["help"]), "value": core.DEFAULTS[aid][d["key"]]}
                  for d in PARAMS[aid]]
        algos.append({"id": aid, "name": tr(a["name"]), "summary": tr(a["summary"]), "params": params,
                      "limits": {**core.LIMITS, **START_LIMITS[aid]}, "rules": a["rules"]})
    limits = [{**d, "label": tr(d["label"]), "help": tr(d["help"]), "value": core.LIMITS[d["key"]]} for d in LIMITS]
    shapes = [{"id": k, "name": tr(v), "labelled": k not in UNLABELLED} for k, v in SHAPES.items()]
    presets = [{**p, "name": tr(p["name"])} for p in PRESETS]
    return {"algorithms": algos, "limits": limits, "shapes": shapes, "presets": presets,
            "max_rows": MAX_ROWS, "max_features": MAX_FEATURES}


# --------------------------------------------------------------------------- #
# The data and the settings
# --------------------------------------------------------------------------- #
@dataclass
class Prepared:
    algorithm: str
    params: dict
    limits: dict
    seed: int
    snapshots: int
    X: np.ndarray
    y: np.ndarray | None
    Xt: np.ndarray | None
    yt: np.ndarray | None
    classes: list | None
    source: str
    shape: dict | None
    standardize: dict | None
    total_rows: int
    meta: dict = field(default_factory=dict)


def _checked(defs: list, given: dict, unknown) -> dict:
    by_key = {d["key"]: d for d in defs}
    out = {}
    for key, value in (given or {}).items():
        d = by_key.get(key)
        if d is None:
            raise ValueError(unknown(key))
        v = float(value)
        if not math.isfinite(v) or not d["lo"] <= v <= d["hi"]:
            raise ValueError(tr("{name} must be from {lo} to {hi}, not {value}", name=tr(d["label"]), lo=_num(d["lo"]),
                                hi=_num(d["hi"]), value=_num(v) if math.isfinite(v) else str(v)))
        out[key] = int(round(v)) if d["integer"] else v
    return out


def _shape_classes(kind: str, clusters: int) -> list | None:
    if kind in UNLABELLED:
        return None
    if kind == "rings":
        return [tr("inner ring"), tr("outer ring")]
    if kind == "moons":
        return [tr("upper moon"), tr("lower moon")]
    if kind == "spiral":
        return [tr("spiral {n}", n=k + 1) for k in range(2)]
    count = 2 if kind == "overlap" else int(clusters)
    return [tr("cluster {n}", n=k + 1) for k in range(count)]


def _ranges(y: np.ndarray, train_idx: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """08.12 — a number that labels the nodes: four ranges of it, cut at the training rows' quartiles."""
    base = y[train_idx] if train_idx.size else y
    cuts = np.unique(np.quantile(base, [0.25, 0.5, 0.75])) if base.size else np.zeros(0)
    lab = np.searchsorted(cuts, y, side="left").astype(np.int64)  # v <= cut 1 -> 0; cut 1 < v <= cut 2 -> 1 …
    if not cuts.size:
        return np.zeros(len(y), dtype=np.int64), [tr("every value")]
    names = [f"≤ {_num(cuts[0])}"] + [f"{_num(a)} … {_num(b)}" for a, b in zip(cuts[:-1], cuts[1:])] + [f"> {_num(cuts[-1])}"]
    return lab, names


#: the stand-in target of a table grown without labels: one class for every row, so no row is left out
_NO_TARGET = "\u2063no target"


def _table_rows(spec, columns):
    """08.12 — your table as the growing window wires it: the columns chosen are what the network grows on (each
    becomes numbers as the project wires it — or, a column the project leaves out, with its empty cells filled by
    the mean or the most frequent value), the target labels its nodes (a category: its classes; a number: four
    ranges of it). The same training / validation split as training."""
    import torch

    from .datasets import split_rows
    from .mapping import mapping_of, wire
    from .schema import ColumnMapping, DataTable, MappedColumn, TableColumn
    from .shapes import GraphError

    t = spec.train
    table = t.table
    kinds = {c.name: c.type for c in table.columns}
    for name in [*columns.inputs, *([columns.target] if columns.target else [])]:
        if name not in kinds:
            raise ValueError(tr("the column {column!r} is not in your table", column=name))
    if columns.target in columns.inputs:
        raise ValueError(tr("the column {column!r} cannot both grow the network and label its nodes", column=columns.target))
    for name in columns.inputs:
        if kinds[name] in ("text", "image"):
            raise ValueError(tr("the column {column!r} holds free text, which does not become numbers: a growing network "
                                "cannot grow on it", column=name))
    own = {m.column: m for m in mapping_of(t).inputs}
    inputs = [own.get(c) or MappedColumn(column=c, fill="mode" if kinds[c] == "category" else "mean") for c in columns.inputs]
    target = columns.target
    if target is None:
        target = _NO_TARGET
        table = DataTable(columns=[*table.columns, TableColumn(name=target, type="category")], rows=[[*r, "0"] for r in table.rows])
    train = t.model_copy(update={"table": table, "mapping": ColumnMapping(inputs=inputs, target=target, task="auto")})
    try:
        w = wire(train)
    except GraphError as exc:
        raise ValueError(str(exc)) from None
    X = w.X.reshape(len(w.kept), -1).to(torch.float64).cpu().numpy()
    if X.shape[1] > MAX_FEATURES:
        raise ValueError(tr("a growing network takes rows of at most {n} numbers; these rows have {d}",
                            n=_num(MAX_FEATURES), d=_num(X.shape[1])))
    tr_idx, va_idx, _ = split_rows(w.y, None, t.val_fraction, t.test_fraction, t.seed)
    tr_idx = np.asarray(tr_idx, dtype=np.int64)
    va_idx = np.asarray(va_idx, dtype=np.int64)
    lab = classes = None
    if columns.target is not None:
        if w.fit.task == "classification":
            lab, classes = w.y.cpu().numpy().astype(np.int64), list(w.fit.classes or [])
        else:
            lab, classes = _ranges(w.y.double().cpu().numpy(), tr_idx)
    return (X[tr_idx], None if lab is None else lab[tr_idx], X[va_idx], None if lab is None else lab[va_idx],
            classes, int(X.shape[0]), False)


def _project_rows(spec, columns=None, features=None):
    """The rows the project trains on: the training part to grow on, the validation part to score labels on — and
    whether they are pictures (MNIST, CIFAR-10). 08.12: your table's columns as the window chose them, or only the
    features asked (another dataset)."""
    import torch

    from .datasets import get_dataset, make_rows, split_for
    from .mapping import fit_of
    from .predict import class_labels
    from .trainer import data_shapes

    if columns is not None:
        if spec.train.dataset != "custom" or spec.train.table is None:
            raise ValueError(tr("choosing columns needs your own table as the project's data"))
        return _table_rows(spec, columns)
    in_shape, num_classes = data_shapes(spec)
    X, y, groups = make_rows(spec.train.dataset, in_shape, num_classes, spec.train, torch.device("cpu"))
    tr_idx, va_idx, _ = split_for(spec.train, y, groups)
    X = X.reshape(int(X.shape[0]), -1).to(torch.float64).cpu().numpy()
    if features is not None:
        wanted = list(dict.fromkeys(int(f) for f in features))
        bad = [f for f in wanted if not 0 <= f < X.shape[1]]
        if bad:
            raise ValueError(tr("the rows have {d} features; there is no feature {f}", d=_num(X.shape[1]), f=_num(bad[0] + 1)))
        X = X[:, wanted]
    if X.shape[1] > MAX_FEATURES:
        raise ValueError(tr("a growing network takes rows of at most {n} numbers; these rows have {d}",
                            n=_num(MAX_FEATURES), d=_num(X.shape[1])))
    labelled = (not y.is_floating_point()) and y.dim() == 1
    lab = y.cpu().numpy().astype(np.int64) if labelled else None
    tr_idx = np.asarray(tr_idx, dtype=np.int64)
    va_idx = np.asarray(va_idx, dtype=np.int64)
    classes = None
    if labelled:
        fit = fit_of(spec.train)
        classes = class_labels(spec.train.dataset, int(num_classes), fit.classes if fit is not None else None)
    images = get_dataset(spec.train.dataset).kind == "real"
    return (X[tr_idx], None if lab is None else lab[tr_idx], X[va_idx], None if lab is None else lab[va_idx],
            classes, int(X.shape[0]), images)


def prepare(req) -> Prepared:
    """Check the settings and make the data: every mistake is told here, before anything grows."""
    algorithm = req.algorithm
    name = tr(ALGORITHMS[algorithm]["name"])
    params = _checked(PARAMS[algorithm], req.params,
                      lambda key: tr("{algorithm} has no growth rule {key!r}", algorithm=name, key=key))
    given = req.limits.model_dump(exclude_none=True) if hasattr(req.limits, "model_dump") else dict(req.limits or {})
    limits = {**core.LIMITS, **START_LIMITS[algorithm],
              **_checked(LIMITS, given, lambda key: tr("there is no limit {key!r}", key=key))}
    shape = None
    images = False
    if req.source == "shape":
        s = req.shape
        shape = {"kind": s.kind, "points": int(s.points), "noise": float(s.noise), "clusters": int(s.clusters),
                 "seed": int(s.seed)}
        X, y = core.make_shape(**shape)
        X, y, Xt, yt = core.split(X, y, s.seed)
        classes = _shape_classes(s.kind, s.clusters)
        total = int(s.points)
        if classes is None:
            y = yt = None
    else:
        if req.project is None:
            raise ValueError(tr("growing on the project's data needs the project's graph"))
        X, y, Xt, yt, classes, total, images = _project_rows(req.project, req.columns, req.features)
    if len(X) < 10:
        raise ValueError(tr("a growing network needs at least {n} rows to grow on; there are {k}", n=10, k=len(X)))
    if len(X) > MAX_ROWS:
        keep = np.random.default_rng(int(req.seed) + 3).permutation(len(X))[:MAX_ROWS]
        X = X[keep]
        y = None if y is None else y[keep]
    if not req.labels or classes is None:
        y = yt = None
        classes = None
    standardize = None
    # standardized by default: the project's rows, but not pictures (an edge pixel's spread is next to nothing, and
    # dividing by it blows its noise up)
    if req.standardize if req.standardize is not None else (req.source == "project" and not images):
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std < 1e-8] = 1.0
        X = (X - mean) / std
        if Xt is not None and len(Xt):
            Xt = (Xt - mean) / std
        standardize = {"mean": mean.tolist(), "std": std.tolist()}
    return Prepared(algorithm, params, limits, int(req.seed), int(req.snapshots), X, y,
                    Xt if y is not None else None, yt if y is not None else None, classes, req.source, shape,
                    standardize, total)


def _meta(prep: Prepared, proj) -> dict:
    """What the window draws under the network: the data's points in the plane, their parts, the sizes."""
    mu, P = proj
    pick = np.random.default_rng(prep.seed + 5).permutation(len(prep.X))[:MAX_POINTS]
    pts = (prep.X[pick] - mu) @ P
    return {
        "algorithm": prep.algorithm,
        "name": tr(ALGORITHMS[prep.algorithm]["name"]),
        "rows": int(len(prep.X)),
        "total_rows": prep.total_rows,
        "held_out": 0 if prep.Xt is None else int(len(prep.Xt)),
        "dim": int(prep.X.shape[1]),
        "projected": prep.X.shape[1] > 2,
        "standardized": prep.standardize is not None,
        "classes": prep.classes,
        "points": np.round(pts, 4).tolist(),
        "point_labels": None if prep.y is None else prep.y[pick].tolist(),
        "params": {**core.DEFAULTS[prep.algorithm], **prep.params},
        "limits": prep.limits,
        "seed": prep.seed,
    }


# --------------------------------------------------------------------------- #
# Growing, and what each rule and limit did
# --------------------------------------------------------------------------- #
def _rule_texts(algorithm: str, rules: dict) -> list:
    out = []
    for code in ALGORITHMS[algorithm]["rules"]:
        if code in ("moved_b", "moved_n"):
            count = rules.get(code + "_n", 0)
            value = rules.get(code, 0.0) / count if count else 0.0
        else:
            value = rules.get(code, 0)
        params = [d["key"] for d in PARAMS[algorithm] if d["rule"] == code]
        out.append({"code": code, "value": value, "text": tr(RULES[code], n=_num(value)), "params": params})
    return out


def _at(algorithm: str, step: int) -> str:
    return tr("at generation {n}", n=_num(step)) if algorithm == "ga" else tr("at step {n}", n=_num(step))


def _limit_texts(algorithm: str, hits: dict, limits: dict) -> list:
    out = []
    for code in LIMIT_TEXT:
        h = hits.get(code)
        if not h:
            continue
        limit = limits[LIMIT_KEY.get(code, code)]
        text = LIMIT_TEXT[code]
        if algorithm == "ga" and code == "patience":
            text = N_("The best fitness did not improve for {limit} generations: stopped {at}")
        out.append({"code": code, "first": h["first"], "count": h["count"], "limit": limit,
                    "text": tr(text, limit=_num(limit), at=_at(algorithm, h["first"]), count=_num(h["count"]))})
    return out


def _stopped_text(algorithm: str, stopped: str, steps: int, limit_texts: list) -> str:
    if stopped == "steps":
        return tr("All {n} generations done", n=_num(steps)) if algorithm == "ga" else tr("All {n} steps done",
                                                                                           n=_num(steps))
    for item in limit_texts:
        if item["code"] == stopped:
            return item["text"]
    return stopped


def _result(prep: Prepared, raw: dict, history: bool) -> dict:
    W = np.asarray(raw["nodes"], dtype=np.float64)
    limit_texts = _limit_texts(prep.algorithm, raw["limits"], prep.limits)
    numbers = int(W.size)
    keep = numbers <= MAX_SAVED_NUMBERS
    network = {
        "nodes": np.round(W, 6).tolist() if keep else None,
        "edges": raw["edges"],
        "node_labels": raw["node_labels"],
        "components": raw["components"],
        "size": np.round(np.asarray(raw["size"], dtype=np.float64), 4).tolist(),
        "dim": int(W.shape[1]) if W.ndim == 2 and len(W) else int(prep.X.shape[1]),
        "classes": prep.classes,
        "standardize": prep.standardize,
    }
    out = {
        "algorithm": prep.algorithm,
        "steps": raw["steps"],
        "seconds": raw["seconds"],
        "stopped": raw["stopped"],
        "stopped_text": _stopped_text(prep.algorithm, raw["stopped"], raw["steps"], limit_texts),
        "rules": _rule_texts(prep.algorithm, raw["rules"]),
        "limits": limit_texts,
        "curve": raw["curve"],
        "generations": raw["generations"],
        "summary": {"nodes": int(len(W)), "edges": len(raw["edges"]), "clusters": raw["clusters"],
                    "qe": raw["qe"], "accuracy": raw["accuracy"]},
        "network": network,
        "too_big": not keep,
        "numbers": numbers,
    }
    if history:
        out["history"] = raw["history"]
    return out


def run(prep: Prepared, on_snapshot=None, on_meta=None, history: bool = True) -> dict:
    """Grow the network; ``on_meta`` gets the data's picture first, ``on_snapshot`` each snapshot as it grows."""
    proj = core.pca2(prep.X[np.random.default_rng(prep.seed + 4).permutation(len(prep.X))[:5000]])
    meta = _meta(prep, proj)
    prep.meta = meta
    if on_meta is not None:
        on_meta(meta)
    raw = core.grow(prep.X, prep.algorithm, prep.params, prep.limits, prep.seed, prep.snapshots, y=prep.y,
                    test=None if prep.Xt is None else (prep.Xt, prep.yt), proj=proj, on_snapshot=on_snapshot)
    out = _result(prep, raw, history)
    out["meta"] = meta
    return out


class _Stopped(Exception):
    pass


def stream(prep: Prepared):
    """The growth as events: ``start`` (the data's picture), a ``snap`` per snapshot, then ``done`` with the
    result (its snapshots were the ``snap`` events). Grows in a thread of its own, in the request's language;
    a reader that goes away stops it at the next snapshot."""
    events: queue.Queue = queue.Queue()
    stop = threading.Event()

    def on_snapshot(snap):
        if stop.is_set():
            raise _Stopped()
        events.put({"type": "snap", "snap": snap})

    def work():
        try:
            res = run(prep, on_snapshot=on_snapshot, on_meta=lambda m: events.put({"type": "start", "meta": m}),
                      history=False)
            events.put({"type": "done", "result": res})
        except _Stopped:
            pass
        except Exception as exc:  # noqa: BLE001 - handed to the reader, who tells it
            events.put(exc)
        finally:
            events.put(None)

    ctx = contextvars.copy_context()
    threading.Thread(target=ctx.run, args=(work,), daemon=True).start()
    try:
        while True:
            ev = events.get()
            if ev is None:
                return
            if isinstance(ev, Exception):
                raise ev
            yield ev
    finally:
        stop.set()


# --------------------------------------------------------------------------- #
# The standalone Python export
# --------------------------------------------------------------------------- #
def _py(v) -> str:
    """A value as Python source (lists of floats written in full)."""
    return repr(v)


def export_python(prep: Prepared) -> dict:
    """A script that needs only NumPy: the growing code itself, the settings, the network as grown in the app,
    ``classify(rows)``, and — for a shape — growing it again and checking it is the same network."""
    test = None if prep.Xt is None else (prep.Xt, prep.yt)
    limits = dict(prep.limits)
    raw = core.grow(prep.X, prep.algorithm, prep.params, limits, prep.seed, prep.snapshots, y=prep.y, test=test)
    if raw["stopped"] == "seconds":  # stopped by the clock: the same network is the same number of steps
        limits["steps"], limits["seconds"] = raw["steps"], 1e9
        raw = core.grow(prep.X, prep.algorithm, prep.params, limits, prep.seed, prep.snapshots, y=prep.y, test=test)
    W = np.asarray(raw["nodes"])
    source = inspect.getsource(core).replace("from __future__ import annotations\n", "", 1).rstrip() + "\n"
    name = ALGORITHMS[prep.algorithm]["name"]  # English, like the PyTorch export
    if prep.shape:
        data = (f"{SHAPES[prep.shape['kind']]} ({prep.shape['points']} points, noise {prep.shape['noise']}, "
                f"shape seed {prep.shape['seed']})")
    else:
        data = f"the project's data: {len(prep.X)} rows of {prep.X.shape[1]} numbers"
    lines = [
        "#!/usr/bin/env python3",
        f'"""A growing network exported from ML Constructor: {name}.',
        "",
        f"Grown on {data}, growth seed {prep.seed}. Needs only NumPy.",
        "",
        "    python this_file.py            grows the network again" + (" and checks it is the same" if prep.shape else ""),
        "    python this_file.py rows.csv   grows it on your own rows (numbers, one row per line)",
        "",
        "Below: the growing code itself (growing_core), then the network as it was grown in the app.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        source,
        "",
        "# --------------------------------------------------------------------------- #",
        "# The network as grown in the app",
        "# --------------------------------------------------------------------------- #",
        f"ALGORITHM = {prep.algorithm!r}",
        f"PARAMS = {_py({**core.DEFAULTS[prep.algorithm], **prep.params})}",
        f"LIMITS = {_py(limits)}",
        f"SEED = {prep.seed}",
        f"SNAPSHOTS = {prep.snapshots}  # the stop rules are checked at the snapshots",
        f"SHAPE = {_py(prep.shape)}",
        f"LABELLED = {prep.y is not None}",
        f"STANDARDIZE = {_py(prep.standardize)}",
        f"CLASSES = {_py(prep.classes)}",
        f"NODES = {_py(np.round(W, 10).tolist())}",
        f"EDGES = {_py(raw['edges'])}",
        f"NODE_LABELS = {_py(raw['node_labels'])}",
        "",
        "",
        "def scaled(rows):",
        '    """Rows as the network sees them (standardized like the rows it grew on, if they were)."""',
        "    X = np.asarray(rows, dtype=np.float64)",
        "    if STANDARDIZE:",
        "        X = (X - np.asarray(STANDARDIZE['mean'])) / np.asarray(STANDARDIZE['std'])",
        "    return X",
        "",
        "",
        "def classify(rows):",
        '    """For each row: the label of the nearest labelled node, or (no labels) the cluster of the nearest node."""',
        "    X, W = scaled(rows), np.asarray(NODES)",
        "    if NODE_LABELS is not None:",
        "        return predict(W, NODE_LABELS, X)",
        "    return components(len(W), EDGES)[nearest(W, X)[0]]",
        "",
        "",
        'if __name__ == "__main__":',
        "    import sys",
        "",
        "    if len(sys.argv) > 1:",
        "        X = scaled(np.loadtxt(sys.argv[1], delimiter=',', ndmin=2))",
        "        r = grow(X, ALGORITHM, PARAMS, LIMITS, SEED, SNAPSHOTS)",
        "        print(f\"grown on {len(X)} rows - nodes: {len(r['nodes'])}, edges: {len(r['edges'])}, clusters: {r['clusters']}\")",
        "    elif SHAPE:",
        "        X, y = make_shape(**SHAPE)",
        "        X, y, Xt, yt = split(X, y, SHAPE['seed'])",
        "        X = scaled(X)",
        "        r = grow(X, ALGORITHM, PARAMS, LIMITS, SEED, SNAPSHOTS, y=y if LABELLED else None,",
        "                 test=(scaled(Xt), yt) if LABELLED else None)",
        "        same = len(r['nodes']) == len(NODES) and np.allclose(r['nodes'], NODES, atol=1e-6) and r['edges'] == EDGES",
        "        print(f\"grown again - nodes: {len(r['nodes'])}, edges: {len(r['edges'])}, clusters: {r['clusters']}; \"",
        "              f\"the same network as in the app: {same}\")",
        "    else:",
        "        print(f\"nodes: {len(NODES)}, edges: {len(EDGES)}. Your project's rows are not in this file: \"",
        "              f\"pass them as a CSV to grow the network again; classify(rows) gives each row's label or cluster.\")",
        "",
    ]
    slug = re.sub(r"[^a-z0-9]+", "_", (prep.shape["kind"] if prep.shape else "project")).strip("_")
    return {"ok": True, "language": "python", "filename": f"growing_{prep.algorithm}_{slug}.py", "code": "\n".join(lines)}
