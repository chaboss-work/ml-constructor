"""The public data contract between the UI and the backend.

Everything crossing the HTTP boundary is defined here as pydantic models:

* :class:`GraphSpec` — the node graph the user builds in the editor.
* :class:`LayerInfo` / :class:`ParamDef` — the layer catalogue the UI draws its
  palette from (``GET /layers``).
* :class:`BuildResult` / :class:`TrainResult` — the responses.

Keeping this file framework-free (no torch) makes the contract easy to read and
reuse from tests and, later, from a TypeScript type generator.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_serializer, model_validator

from .i18n import tr


# --------------------------------------------------------------------------- #
# Graph specification (request to /build and /train)
# --------------------------------------------------------------------------- #
class NodeSpec(BaseModel):
    """One node in the graph: a layer instance with its parameters."""

    id: str
    type: str
    params: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Your data as a table (Stage 27) — a training spec carries it since Stage 28
# --------------------------------------------------------------------------- #
#: what a column holds: numbers, categories (a few values, like classes), text,
#: pictures, or points in time
ColumnType = Literal["number", "category", "text", "image", "time"]
COLUMN_TYPES: tuple[str, ...] = ("number", "category", "text", "image", "time")
MAX_TABLE_ROWS = 10_000  # as many as training takes from your data
MAX_TABLE_COLUMNS = 1_000
MAX_TABLE_CELLS = 1_000_000
TABLE_PAGE_MAX = 200


class TableColumn(BaseModel):
    """Stage 27 — a column of a table: its name and what its values are."""

    name: str = Field(min_length=1, max_length=120)
    type: ColumnType = "number"


class DataTable(BaseModel):
    """Stage 27 — your data as a table, saved with the project: typed columns and rows of
    cells (a number, a text, or nothing). Training on "Your data" takes every column but
    the last as the features and the last one as the class."""

    columns: list[TableColumn] = Field(default_factory=list)
    rows: list[list[int | float | str | None]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _fits(self) -> "DataTable":
        n = len(self.columns)
        if n > MAX_TABLE_COLUMNS:
            raise ValueError(tr("a table has at most {max} columns, this one {n}", max=MAX_TABLE_COLUMNS, n=n))
        if len(self.rows) > MAX_TABLE_ROWS:
            raise ValueError(tr("a table has at most {max} rows, this one {n}", max=MAX_TABLE_ROWS, n=len(self.rows)))
        if n * len(self.rows) > MAX_TABLE_CELLS:
            raise ValueError(tr("a table has at most {max} cells, this one {n}", max=MAX_TABLE_CELLS, n=n * len(self.rows)))
        names: set[str] = set()
        for c in self.columns:
            if c.name in names:
                raise ValueError(tr("two columns are called {name!r}", name=c.name))
            names.add(c.name)
        for i, row in enumerate(self.rows):
            if len(row) != n:
                raise ValueError(tr("row {row} has {k} cells, but the table has {n} columns", row=i + 1, k=len(row), n=n))
        return self

# --------------------------------------------------------------------------- #
# Your table wired to the network (Stage 28)
# --------------------------------------------------------------------------- #
class MappedColumn(BaseModel):
    """Stage 28 — a column feeding the network's Input, and how it becomes numbers.

    ``scale``: numbers as they are, to 0…1 (``minmax``) or to mean 0 and spread 1
    (``zscore``) — fitted on the training rows only. ``encode`` (a category): one 0/1
    feature per value (``onehot``, what ``auto`` does) or the value's number (``label``).
    ``fill``: what an empty (or misfit) cell becomes — none allowed (``none``), the training
    rows' mean / median / most frequent value, zero, or the row is left out (``drop``).
    ``log``: log(1 + x) first, for long-tailed numbers (never below zero)."""

    column: str = Field(min_length=1, max_length=120)
    scale: Literal["none", "minmax", "zscore"] = "none"
    encode: Literal["auto", "onehot", "label"] = "auto"
    fill: Literal["none", "mean", "median", "mode", "zero", "drop"] = "none"
    log: bool = False


class ColumnMapping(BaseModel):
    """Stage 28 — which columns of your table feed the network's Input (in this order)
    and which one it learns to give: the ``target``. The task follows from the target —
    a category gives classes (classification), a number a value to predict (regression,
    learned with squared or absolute error: ``loss``) — unless ``task`` says otherwise."""

    inputs: list[MappedColumn] = Field(default_factory=list, max_length=MAX_TABLE_COLUMNS)
    target: str | None = Field(default=None, max_length=120)
    task: Literal["auto", "classification", "regression"] = "auto"
    loss: Literal["mse", "mae"] = "mse"


CandleFeature = Literal["ret", "logp", "vol", "range", "body", "sma", "ema", "rsi", "volat"]


class CandleSettings(BaseModel):
    """Stage 30 — your table read as price candles: which columns hold the candles (None:
    found by name), the features of every candle, how many candles a window looks back,
    and what the network learns to tell about the candle ``horizon`` steps ahead — its
    direction (down / flat / up by ``threshold`` %, or down / up without one) or its return."""

    time: str | None = None
    #: the time of day, when the table keeps it apart from the date (Finam's <DATE> <TIME>)
    clock: str | None = None
    open: str | None = None
    high: str | None = None
    low: str | None = None
    close: str | None = None
    volume: str | None = None
    lookback: int = Field(default=32, ge=2, le=512)
    features: list[CandleFeature] = Field(default_factory=lambda: ["ret", "range", "vol", "rsi"], min_length=1)
    #: the length of SMA / EMA / RSI / volatility, in candles
    period: int = Field(default=14, ge=2, le=200)
    horizon: int = Field(default=1, ge=1, le=500)
    target: Literal["direction", "return"] = "direction"
    threshold: float = Field(default=0.0, ge=0.0, le=50.0)
    #: a window that spans a gap in time (or whose label does) is left out
    skip_gaps: bool = True
    #: the error a return is learned by
    loss: Literal["mse", "mae"] = "mse"


class TrainSpec(BaseModel):
    """How to train the assembled model. v1 uses a tiny synthetic task."""

    dataset: str = "synthetic"
    #: Stage 20 — what to learn: "auto" (from the graph's shape), "classification"
    #: (scores per class / the next token), "reconstruction" (give back the input: an
    #: autoencoder or a VAE) or "diffusion" (see the noise in a noisy picture).
    task: Literal["auto", "classification", "reconstruction", "diffusion", "regression"] = "auto"
    epochs: int = Field(default=1, ge=1, le=100)
    steps: int | None = Field(default=None, description="hard cap on optimizer steps")
    lr: float = Field(default=1e-2, gt=0)
    batch_size: int = Field(default=64, ge=1, le=4096)
    samples: int = Field(default=1024, ge=16, le=100_000)
    num_classes: int = Field(default=10, ge=2, le=1000)
    #: Stage 31 (addition) — every optimizer of :mod:`mlconstructor.optimizers` (SGD with momentum or
    #: Nesterov, AdamW, AMSGrad, NAdam, RAdam, Adamax, RMSprop, Adagrad, Adadelta, Adafactor, ASGD,
    #: Rprop, L-BFGS) and its weight decay (None: the optimizer's own default — 0.01 for AdamW, else 0)
    optimizer: Literal["sgd", "momentum", "nesterov", "adam", "adamw", "amsgrad", "nadam", "radam", "adamax",
                       "rmsprop", "adagrad", "adadelta", "adafactor", "asgd", "rprop", "lbfgs"] = "adam"
    weight_decay: float | None = Field(default=None, ge=0.0, le=1.0)
    seed: int = 0
    #: Stage 9 — rows for the "custom" dataset: each row is ``[f1, …, fk, label]``
    #: (the class label is the last value). Used only when ``dataset == "custom"``.
    custom_rows: list[list[float]] | None = None
    #: Stage 11 — save the best-accuracy weights to a checkpoint during training,
    #: and/or resume from this architecture's last checkpoint before training.
    checkpoint: bool = False
    resume: bool = False
    #: Stage 12 — where to train: "cpu" (default — never touches the shared GPU),
    #: "cuda" (the GPU; a clear error if none is available) or "auto" (GPU if any).
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    #: Stage 15 — the share of rows held out for validation: the network never
    #: trains on them, so their accuracy shows how it does on new data. 0 = off
    #: (train and measure on every row, the pre-Stage-15 behaviour).
    val_fraction: float = Field(default=0.2, ge=0.0, le=0.5)
    #: Stage 16 — the share of rows kept for a final test: used neither for training
    #: nor for judging epochs, measured only by ``POST /test``. 0 = no test part.
    test_fraction: float = Field(default=0.1, ge=0.0, le=0.5)
    #: Stage 16 — start from the weights of an earlier run (a finished training or
    #: an uploaded weights file, see ``run_id``) instead of fresh ones.
    init_run: str | None = None
    #: Stage 18 — the text for the "text" dataset ("Your text"): a language model
    #: learns to continue it, one character at a time.
    text: str | None = Field(default=None, max_length=1_000_000)
    #: Stage 29 — how "Your text" becomes tokens: one per character, or BPE — words and
    #: pieces of words learned from the text itself.
    tokenizer: Literal["char", "bpe"] = "char"
    #: Stage 29 — how many tokens the BPE learns; the network takes as many of them as it
    #: scores ("Fit vocabulary" in Data gives it all).
    bpe_vocab: int = Field(default=512, ge=64, le=16384)
    #: Stage 20 — diffusion: steps in the noise schedule, steps the sampler takes to
    #: draw a picture, and how strongly a class steers it (classifier-free guidance;
    #: 1 = no extra push). Reconstruction: how its error is measured ("auto": cross-
    #: entropy for pictures in 0…1 made by a Sigmoid, squared error otherwise).
    diffusion_steps: int = Field(default=1000, ge=10, le=4000)
    sample_steps: int = Field(default=50, ge=1, le=1000)
    guidance: float = Field(default=1.0, ge=0.0, le=20.0)
    recon_loss: Literal["auto", "mse", "bce"] = "auto"
    #: Stage 26 — early stopping: stop when the loss on the held-out rows has not improved
    #: for this many epochs in a row, and keep the weights of its best epoch (0 = off).
    early_stop: int = Field(default=0, ge=0, le=50)
    #: Stage 28 — your data as a table, and which of its columns feed the Input and which is
    #: the target (None: the last column is the target, the number and category columns before
    #: it the inputs). With a table, "Your data" trains on it (``custom_rows`` is the older way).
    table: DataTable | None = None
    mapping: ColumnMapping | None = None
    #: Stage 30 — the "candles" dataset reads ``table`` as price candles, this way (None: the
    #: defaults, columns found by name)
    candles: CandleSettings | None = None

    @model_validator(mode="after")
    def _leave_rows_to_train(self) -> "TrainSpec":
        held = self.val_fraction + self.test_fraction
        if held > 0.7 + 1e-9:
            raise ValueError(
                tr("validation ({val_fraction:.0%}) + test ({test_fraction:.0%}) would hold out {held:.0%} of the rows; leave at least 30 % for training", val_fraction=self.val_fraction, test_fraction=self.test_fraction, held=held)
            )
        return self


class EdgeSetting(BaseModel):
    """Stage 14 — how one connection reshapes what flows through it.

    ``transform`` is ``"auto"`` (pick the simplest transform that makes the shapes
    fit — nothing at all when they already do), ``"none"`` (pass through as is) or
    a concrete transform from :mod:`mlconstructor.connections` with its ``params``.
    Edges without a setting use ``"auto"``."""

    source: str
    target: str
    transform: str = "auto"
    params: dict[str, Any] = Field(default_factory=dict)


class GraphSpec(BaseModel):
    """A full graph: nodes + directed edges ``[source_id, target_id]`` + train cfg."""

    nodes: list[NodeSpec]
    edges: list[list[str]] = Field(default_factory=list)
    train: TrainSpec = Field(default_factory=TrainSpec)
    #: Stage 14 — per-connection transforms; edges not listed here use "auto".
    edge_settings: list[EdgeSetting] = Field(default_factory=list)

    @field_validator("edges")
    @classmethod
    def _check_edges(cls, edges: list[list[str]]) -> list[list[str]]:
        for e in edges:
            if len(e) != 2:
                raise ValueError(tr("edge must be [source_id, target_id], got {e!r}", e=e))
        return edges


# --------------------------------------------------------------------------- #
# Layer catalogue (response of /layers)
# --------------------------------------------------------------------------- #
class ParamDef(BaseModel):
    """One editable parameter of a layer, so the UI can render the right control."""

    name: str
    #: Stage 31 — "formula": f(x) as text; "coeffs": its coefficients (a list of FormulaCoeff); Stage 32 — "weights":
    #: its weights (a list of FormulaWeight); Stage 34 — "growrules": a growing network's growth rules (names -> numbers)
    type: Literal["int", "float", "bool", "str", "intlist", "formula", "coeffs", "weights", "growrules"]
    default: Any = None
    label: str | None = None
    min: float | None = None
    max: float | None = None
    help: str | None = None
    #: Stage 14 — a fixed set of allowed values (the editor shows a selector).
    choices: list[str] | None = None
    #: Stage 34 — what each of the choices is called (in the request's language; None: the values themselves)
    choice_labels: list[str] | None = None


class FormulaCoeff(BaseModel):
    """Stage 31 — a coefficient of your formula: its value (a learned one starts there), learned with
    the network or fixed, and the range it is kept in (None: no bound)."""

    name: str = Field(min_length=1, max_length=16)
    value: float = 0.0
    trainable: bool = False
    min: float | None = None
    max: float | None = None


class FormulaWeight(BaseModel):
    """Stage 32 — a weight of your formula: a vector ``[n]`` or a matrix ``[n, m]`` — each size a number, ``"in"``
    (the input's features) or ``"out"`` (the layer's output size) —, how it starts, learned or fixed."""

    name: str = Field(min_length=1, max_length=16)
    shape: list[int | Literal["in", "out"]] = Field(min_length=1, max_length=2)
    init: Literal["normal", "zeros", "ones"] = "normal"
    trainable: bool = True


class FormulaSpec(BaseModel):
    """Stage 31 — f(x) and its coefficients."""

    formula: str = Field(max_length=400)
    coeffs: list[FormulaCoeff] = Field(default_factory=list, max_length=8)


class LayerInfo(BaseModel):
    type: str
    category: str
    label: str
    doc: str = ""
    params: list[ParamDef] = Field(default_factory=list)
    #: Stage 23 — the names of a several-input layer's inputs, in connection order (empty: it
    #: takes one input; a merge takes any number). The editor highlights where a wire can go.
    inputs: list[str] = Field(default_factory=list)
    #: Stage 31 — an activation as a formula: what "create a layer from…" starts with (None: none)
    formula: FormulaSpec | None = None
    #: Stage 31 (addition) — the hint on hover: what the layer is good at, and when to take it
    pros: str = ""
    use: str = ""


class OptimizerInfo(BaseModel):
    """Stage 31 (addition) — an optimizer for the editor's list (``GET /optimizers``): the torch class,
    a learning rate it usually starts well with, its default weight decay, and what it does, its
    strengths, the tasks it suits and what to watch out for, in the request's language."""

    id: str
    name: str
    torch: str
    #: "sgd", "adam", "adaptive" or "full" (methods that learn from all the rows at once)
    family: str
    lr: float
    decay: float = 0.0
    takes_decay: bool = True
    summary: str = ""
    pros: str = ""
    best_for: str = ""
    watch: str = ""


class FormulaCheckRequest(BaseModel):
    """Stage 31 — read a formula and look at it over x from ``lo`` to ``hi``."""

    formula: str = Field(max_length=2000)
    coeffs: list[dict] = Field(default_factory=list)
    lo: float = Field(default=-10.0, ge=-1e4, le=1e4)
    hi: float = Field(default=10.0, ge=-1e4, le=1e4)
    points: int = Field(default=401, ge=3, le=4001)
    #: Stage 32 — a slope of its own (empty: the true one), the weights, and for a layer with weights the input's
    #: features and the output size (0: the input's)
    grad: str = Field(default="", max_length=2000)
    weights: list[dict] = Field(default_factory=list)
    in_dim: int = Field(default=8, ge=1, le=4096)
    out: int = Field(default=0, ge=0, le=4096)


class FormulaProblem(BaseModel):
    code: str
    message: str
    #: where in the formula it goes wrong (from 0), None: not at one place
    pos: int | None = None
    #: Stage 32 — which part: "formula", "grad" (the slope of its own), "coeffs" or "weights" (None: a check)
    field: str | None = None


class GrowShape(BaseModel):
    """Stage 33 — a 2D shape to grow a network on (``growing_core.make_shape``)."""

    kind: Literal["ring", "rings", "moons", "spiral", "blobs", "overlap", "square"] = "ring"
    points: int = Field(default=1500, ge=50, le=10000)
    #: the share of the points replaced by uniform noise
    noise: float = Field(default=0.0, ge=0.0, le=0.5)
    clusters: int = Field(default=4, ge=1, le=12)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)


class GrowLimits(BaseModel):
    """Stage 33 — the limits of expansion and the stop rules of a growth run; a missing one is the algorithm's
    own. Checked (with what each means) by ``growing.prepare``."""

    steps: float | None = None
    max_nodes: float | None = None
    max_edges: float | None = None
    budget: float | None = None
    min_dist: float | None = None
    target_error: float | None = None
    patience: float | None = None
    seconds: float | None = None
    memory_mb: float | None = None


class GrowColumns(BaseModel):
    """08.12 — your table's columns a growing network grows on (by name, in order) and the one that labels its
    nodes: a category by its classes, a number by four ranges of it; None — the nodes are not labelled."""

    inputs: list[str] = Field(min_length=1, max_length=MAX_TABLE_COLUMNS)
    target: str | None = Field(default=None, max_length=120)


class GrowRequest(BaseModel):
    """Stage 33 — grow a network: the algorithm, its growth rules (``params``; missing ones keep their
    starting values), the limits, and the data — a 2D shape, or the rows the project trains on (``project``:
    its graph, the training part to grow on, the validation part to score the nodes' labels on)."""

    algorithm: Literal["gng", "soinn", "esoinn", "ga"] = "gng"
    params: dict[str, float] = Field(default_factory=dict)
    limits: GrowLimits = Field(default_factory=GrowLimits)
    source: Literal["shape", "project"] = "shape"
    shape: GrowShape = Field(default_factory=GrowShape)
    project: GraphSpec | None = None
    #: 08.12 — the project's own table: its columns to grow on and the one that labels the nodes (None: as the
    #: project wires them)
    columns: GrowColumns | None = None
    #: 08.12 — another dataset: the features to grow on, by number from 0 (None: all of them)
    features: list[int] | None = Field(default=None, min_length=1, max_length=4096)
    #: label the nodes by majority (a classifier) when the data has labels
    labels: bool = True
    #: standardize the features (None: yes for the project's rows, no for a shape)
    standardize: bool | None = None
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    #: how many snapshots of the growth to keep for the replay
    snapshots: int = Field(default=60, ge=2, le=200)


class EvolveKnob(BaseModel):
    """Stage 35 — one setting the search may change (a knob): on or off, and its range — ``lo`` and
    ``hi`` for a number, ``options`` for the optimizer (None: the default range)."""

    key: str = Field(min_length=1, max_length=200)
    on: bool = True
    lo: float | None = None
    hi: float | None = None
    options: list[str] | None = Field(default=None, min_length=1, max_length=32)


class EvolveRequest(BaseModel):
    """Stage 35 — Hybrids: evolution tunes the training settings of the project's network (the network
    itself stays as it is). The knobs the window names (the rest are on, with their default ranges), the
    settings of the search, the budget of a copy (None: the project's epochs and cap on steps) and the
    seed of the search (the copies train with the project's seed)."""

    project: GraphSpec
    knobs: list[EvolveKnob] = Field(default_factory=list, max_length=256)
    population: int = Field(default=8, ge=2, le=32)
    generations: int = Field(default=6, ge=1, le=30)
    elite: int = Field(default=2, ge=0, le=31)
    tournament: int = Field(default=3, ge=1, le=32)
    crossover: float = Field(default=0.7, ge=0.0, le=1.0)
    mutation: float = Field(default=0.3, ge=0.0, le=1.0)
    epochs: int | None = Field(default=None, ge=1, le=100)
    steps: int | None = Field(default=None, ge=1, le=10_000_000)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)


class EvolveFinalRequest(BaseModel):
    """Stage 35 — the final check of Hybrids, once, at the end: the project's network trained anew with
    the project's own settings, the evolution's best and the random search's best (their settings as the
    journal keeps them: knob → value; a knob left out keeps the project's value), each on ``seeds`` new
    seeds drawn from the search's ``seed``, with the project's full budget, and measured on the test rows
    the search never read. ``baseline``: the project's settings the search started from (its journal's
    copy of the project) — after «Apply» the project's own are the winner's; None: the project's own."""

    project: GraphSpec
    baseline: dict[str, int | float | str] | None = Field(default=None, max_length=256)
    evolution: dict[str, int | float | str] | None = Field(default=None, max_length=256)
    random: dict[str, int | float | str] | None = Field(default=None, max_length=256)
    seeds: int = Field(default=3, ge=1, le=10)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    #: the key of the rows and their split the search ran on (its journal's ``data``): another split is refused
    data: str | None = Field(default=None, max_length=64)


class FormulaCheckResult(BaseModel):
    """The formula read (or why not), the coefficients it uses and leaves unused, f and f' (autograd)
    over the grid — None where not a number — and what is worth knowing."""

    ok: bool
    error: FormulaProblem | None = None
    used: list[str] = Field(default_factory=list)
    unused: list[str] = Field(default_factory=list)
    x: list[float] = Field(default_factory=list)
    y: list[float | None] = Field(default_factory=list)
    dy: list[float | None] = Field(default_factory=list)
    warnings: list[FormulaProblem] = Field(default_factory=list)
    #: Stage 32 — under a slope of its own, dy is it and auto_dy the true slope; a layer with weights draws nothing
    #: (elementwise False) and says the size of its output
    auto_dy: list[float | None] | None = None
    elementwise: bool = True
    out_dim: int | None = None


class CustomLayer(BaseModel):
    """Stage 31 — a layer of yours ("My layers"): a formula with its coefficients, under a name, with a
    description and a family, and the activation it started from (None: from scratch)."""

    key: str = Field(min_length=1, max_length=40)
    name: str = Field(min_length=1, max_length=60)
    description: str = Field(default="", max_length=300)
    family: str = Field(default="activation", max_length=24)
    parent: str | None = Field(default=None, max_length=40)
    formula: str = Field(default="", max_length=400)
    coeffs: list[FormulaCoeff] = Field(default_factory=list, max_length=8)
    #: Stage 32 — a slope of its own (empty: the true one), weights and the output size; or a block — a chain of
    #: layers saved from the graph (kind "block": ``layers`` is ``[{"type", "params"}, ...]``, put in as one block)
    grad: str = Field(default="", max_length=400)
    weights: list[FormulaWeight] = Field(default_factory=list, max_length=6)
    out: int = Field(default=0, ge=0, le=4096)
    kind: Literal["formula", "block"] = "formula"
    layers: list[dict] = Field(default_factory=list, max_length=64)


# --------------------------------------------------------------------------- #
# Responses of /build and /train
# --------------------------------------------------------------------------- #
class LayerSummary(BaseModel):
    id: str
    type: str
    in_shape: list[int] | None
    out_shape: list[int] | None
    num_params: int


class EdgeSummary(BaseModel):
    """Stage 14 — what one connection does in the built model."""

    source: str
    target: str
    #: the transform in use ("none" = passed through unchanged)
    transform: str
    #: True when "auto" picked it (the user did not choose one)
    auto: bool
    #: short text for the badge on the wire, e.g. "flatten" or "→ 2×8×8" ("" = nothing to show)
    label: str
    params: dict[str, Any] = Field(default_factory=dict)
    in_shape: list[int]
    out_shape: list[int]
    num_params: int = 0
    #: Stage 19 — the input of a several-input layer this connection feeds (e.g. "timestep")
    port: str | None = None


class InputSummary(BaseModel):
    """Stage 19 — one Input node of the model (a model can take several)."""

    id: str
    name: str = ""
    shape: list[int]


class BuildResult(BaseModel):
    ok: bool
    order: list[str]
    layers: list[LayerSummary]
    total_params: int
    #: Stage 14 — every connection with its transform (shapes on both ends).
    edges: list[EdgeSummary] = Field(default_factory=list)
    #: Stage 17 — small enough to train (and load weights into) on this server; a
    #: real-scale flagship is built on the meta device to inspect, not to train.
    trainable: bool = True
    max_train_params: int | None = None
    #: Stage 19 — every Input node (image, text, timestep…), in the order the model takes them
    inputs: list[InputSummary] = Field(default_factory=list)
    #: Stage 19 — small enough to build here and run once on random inputs
    runnable: bool = True
    #: Stage 19 — why this network cannot be trained here yet (several inputs, a picture as output…)
    train_note: str | None = None
    #: Stage 20 — what training will teach it: "classification", "reconstruction" or "diffusion" (None: nothing)
    task: str | None = None


class FixInfo(BaseModel):
    """Stage 21 — a one-click fix: what the button says, and the graph edits it makes
    (see :mod:`mlconstructor.fixes` for every edit)."""

    label: str
    ops: list[dict[str, Any]] = Field(default_factory=list)


class Problem(BaseModel):
    """Stage 21 — one error or warning, explained: what happened (``title`` and the
    exact ``message``), ``why``, what to do (``todo``), the glossary words they use,
    where it is, and ready fixes — each checked to remove the problem before it is
    offered."""

    code: str
    severity: Literal["error", "warning"] = "error"
    category: str
    title: str
    message: str
    why: str
    todo: str
    #: the glossary words ``why`` and ``todo`` mark ``[[like this]]`` -> what they mean
    terms: dict[str, str] = Field(default_factory=dict)
    node_id: str | None = None
    edge: list[str] | None = None
    #: a layer inside a Repeat block (``node_id`` is the block)
    inner: int | None = None
    param: str | None = None
    fixes: list[FixInfo] = Field(default_factory=list)


class Diagnosis(BaseModel):
    """Stage 21 — everything the editor shows while you edit: every problem at once
    (not just the first), warnings for graphs that build but are probably wrong, the
    build when there is one, and the shapes worked out so far even when there is not."""

    ok: bool
    problems: list[Problem] = Field(default_factory=list)
    warnings: list[Problem] = Field(default_factory=list)
    build: BuildResult | None = None
    #: why this network cannot be trained here (several inputs, a picture as output…), with its fixes
    train_issue: Problem | None = None
    #: every node's output shape the graph could work out (upstream of a problem too)
    shapes: dict[str, list[int]] = Field(default_factory=dict)
    #: 27.12 — what each connection does, as far as the graph could be worked out, when there is no build to tell it:
    #: a sequence "auto" folded into a picture stays in sight while the problem further down is looked for
    edges: list[EdgeSummary] = Field(default_factory=list)


class CatalogEntryInfo(BaseModel):
    code: str
    category: str
    severity: str
    title: str
    why: str
    todo: str
    terms: list[str] = Field(default_factory=list)
    #: fixes that always apply (most are made for the very case)
    fixes: list[FixInfo] = Field(default_factory=list)


class ErrorCatalog(BaseModel):
    """Stage 21 — ``GET /errors``: every error and warning code with its words, and the glossary."""

    entries: list[CatalogEntryInfo]
    glossary: dict[str, str]
    categories: dict[str, str]


class ConnectionOption(BaseModel):
    """One choice for a connection's transform, as the editor's selector shows it."""

    transform: str
    label: str
    description: str
    learnable: bool = False
    params: list[ParamDef] = Field(default_factory=list)
    #: suggested parameter sets, best first (the first one is the default)
    presets: list[dict[str, Any]] = Field(default_factory=list)
    #: whether the target accepts the result (with the default preset)
    fits: bool = False
    out_shape: list[int] | None = None
    #: why it does not fit (or a short remark when it does)
    note: str | None = None


class ConnectionOptionsRequest(BaseModel):
    spec: GraphSpec
    source: str
    target: str


class ConnectionOptions(BaseModel):
    """Everything the connection inspector needs for one edge."""

    source: str
    target: str
    #: the shape arriving from the source (None if it cannot be computed yet)
    in_shape: list[int] | None = None
    #: the edge's current setting ("auto" or a concrete transform)
    current: str = "auto"
    current_params: dict[str, Any] = Field(default_factory=dict)
    #: what "auto" resolves to right now (None if it finds nothing)
    auto_transform: str | None = None
    auto_params: dict[str, Any] = Field(default_factory=dict)
    auto_out_shape: list[int] | None = None
    #: why the connection does not work at the moment (None when it does)
    problem: str | None = None
    options: list[ConnectionOption] = Field(default_factory=list)


class GalleryImage(BaseModel):
    """Stage 20 — one picture for the gallery: its pixels as base64 bytes (channels
    last, 0–255), drawn by the editor on a canvas."""

    label: str = ""
    w: int
    h: int
    c: int
    data: str


class Hist(BaseModel):
    """Stage 26 — a histogram: how many values fall in each of equal bins from ``lo`` to
    ``hi``. For gradients the values are their sizes in orders of magnitude (log10 |g|) and
    ``zeros`` counts the gradients that are exactly 0."""

    lo: float
    hi: float
    counts: list[int]
    zeros: int = 0


class LayerTrace(BaseModel):
    """Stage 26 — one layer's weights and gradients over training: a snapshot before the
    first step (epoch 0, no gradients yet) and after every epoch (every few epochs in a long
    run). ``grad_rms`` is a gradient value's typical size (root mean square) averaged over
    the steps since the snapshot before; ``broken`` marks a stretch where a gradient stopped
    being a number."""

    id: str
    type: str
    params: int
    epochs: list[int] = Field(default_factory=list)
    weights: list[Hist] = Field(default_factory=list)
    grads: list[Hist | None] = Field(default_factory=list)
    grad_rms: list[float | None] = Field(default_factory=list)
    weight_rms: list[float] = Field(default_factory=list)
    broken: list[bool] = Field(default_factory=list)


class GradWarning(BaseModel):
    """Stage 26 — gradients that vanish on the way back to the input, or explode: the
    layers concerned, the epoch it was seen at, the size that tells it and what to do."""

    kind: Literal["vanishing", "exploding"]
    ids: list[str]
    epoch: int
    value: float | None = None
    text: str


class TrainResult(BaseModel):
    ok: bool
    loss_curve: list[float]
    #: Accuracy on the training rows after each completed epoch (Stage 8 — the
    #: accuracy curve next to the per-step loss curve; since Stage 15 the training
    #: part only, every row when validation is off). Empty if training stopped
    #: before an epoch.
    acc_curve: list[float] = Field(default_factory=list)
    #: Loss and accuracy on the training rows at the end (Stage 26: the loss is None when it
    #: is not a number — a run that broke down).
    final_loss: float | None
    final_accuracy: float
    steps: int
    device: str
    total_params: int
    #: Stage 22 — how long training took on the server, in seconds (the reading of the
    #: stream included: a page that read too slowly would show here).
    seconds: float | None = None
    #: Stage 11 — the saved checkpoint's key (None if none saved), the best accuracy
    #: seen during training (since Stage 15: on the validation rows when there are
    #: some — the checkpoint keeps those weights — else on the training rows), and
    #: whether training resumed from a checkpoint.
    checkpoint: str | None = None
    best_accuracy: float | None = None
    resumed: bool = False
    #: Stage 15 — the held-out validation part: rows the network never trains on.
    #: Its accuracy is the honest "does it work on new data" number; the fields are
    #: empty / None when validation is off or the set is too small to hold rows out.
    val_acc_curve: list[float] = Field(default_factory=list)
    val_loss_curve: list[float] = Field(default_factory=list)
    final_val_accuracy: float | None = None
    final_val_loss: float | None = None
    train_samples: int | None = None
    val_samples: int = 0
    #: A plain-words verdict on train vs validation accuracy: "generalises",
    #: "overfits", "underfits" or "unknown" (no validation part), and why.
    fit: str | None = None
    fit_note: str | None = None
    #: Things worth knowing about this run (validation off, too few rows, …).
    warnings: list[str] = Field(default_factory=list)
    #: Stage 16 — rows kept for the final test (not trained on, not measured here:
    #: ``POST /test`` measures them), and the id the trained weights are kept under
    #: on the server (download: ``GET /runs/{run_id}/weights``; None if not kept).
    test_samples: int = 0
    run_id: str | None = None
    #: Stage 20 — what was learned ("classification", "reconstruction" or "diffusion");
    #: for the last two the accuracy fields stay empty and the loss tells the story:
    #: ``loss_name`` says what it measures; a VAE's loss is reconstruction + KL.
    task: str = "classification"
    loss_name: str | None = None
    final_recon: float | None = None
    final_kl: float | None = None
    #: pictures drawn / reconstructed by the trained network
    gallery: list[GalleryImage] = Field(default_factory=list)
    #: diffusion with a class: how many classes it can draw, and whether it can also
    #: draw without one (it learned "no class" too); a VAE can draw from noise
    draw_classes: int = 0
    draw_free: bool = False
    #: Stage 26 — early stopping: the patience it ran with (0 = off), the epoch whose
    #: weights were kept (the lowest loss on the held-out rows) and the epoch it stopped
    #: after (None: it ran every epoch)
    early_stop: int = 0
    best_epoch: int | None = None
    stopped_epoch: int | None = None
    #: the step training broke down at (the loss or a gradient stopped being a number): it
    #: stopped there and kept the weights of the step before
    diverged_step: int | None = None
    #: Stage 26 — inside the model: every layer's weights and gradients over training, how
    #: many layers hold weights (the record keeps the first 40) and what the gradients say
    layers: list[LayerTrace] = Field(default_factory=list)
    #: Stage 34 — every growing network of the graph after training: how far it grew, what its rules did and the limits
    #: it reached (``{id, algorithm, nodes, edges, clusters, rows, rules, limits}``)
    growing: list[dict[str, Any]] = Field(default_factory=list)
    layers_total: int = 0
    grad_warnings: list[GradWarning] = Field(default_factory=list)
    #: Stage 28 — what the accuracy fields and curves hold: "accuracy" (classes), or "r2" for
    #: a number to predict — how much of the target's spread the network explains (1 = all of
    #: it, 0 = no better than always giving the mean); then ``final_mae`` / ``final_val_mae``
    #: say how far off it is on average, in the target's own units.
    metric: Literal["accuracy", "r2"] = "accuracy"
    final_mae: float | None = None
    final_val_mae: float | None = None
    #: your table: the target column, and each class's name (in the order of its number)
    target: str | None = None
    classes: list[str] | None = None


# --------------------------------------------------------------------------- #
# Final test & trained weights (POST /test, /weights/upload) — Stage 16
# --------------------------------------------------------------------------- #
class TestRequest(BaseModel):
    """Measure the weights of a run on the test rows of this graph's data."""

    spec: GraphSpec
    run_id: str


class TestResult(BaseModel):
    """The final test: the run's weights on the rows kept out of training and out
    of the epoch-by-epoch validation — the number to trust once tuning is done."""

    ok: bool = True
    run_id: str
    accuracy: float
    loss: float
    samples: int
    #: The same weights on the validation and training rows, for comparison.
    val_accuracy: float | None = None
    train_accuracy: float | None = None
    val_samples: int = 0
    train_samples: int = 0
    #: True: the weights were trained on this very split; False: on other data or
    #: another split (some test rows may have been trained on); None: unknown
    #: (uploaded weights that carry no record of their training data).
    same_split: bool | None = None
    note: str | None = None
    #: Stage 24 — the test agrees with validation (the note says so in words, in the request's language)
    confirmed: bool = False
    warnings: list[str] = Field(default_factory=list)
    #: Stage 20 — a generative network is tested by its error (loss), not accuracy
    task: str = "classification"
    val_loss: float | None = None
    train_loss: float | None = None
    #: Stage 28 — a number to predict: the accuracy fields hold R², the errors are here (in
    #: the target's units)
    metric: Literal["accuracy", "r2"] = "accuracy"
    mae: float | None = None
    val_mae: float | None = None
    train_mae: float | None = None


class GenerateRequest(BaseModel):
    """Stage 18 — continue a prompt with a run's weights, trained on "Your text"."""

    spec: GraphSpec
    run_id: str
    prompt: str = Field(default="", max_length=4000)
    length: int = Field(default=200, ge=1, le=2000)
    temperature: float = Field(default=0.8, ge=0.0, le=5.0)
    seed: int = 0
    #: Stage 29 — draw only among the k most likely tokens (0 = all) …
    top_k: int = Field(default=0, ge=0, le=100_000)
    #: … and the fewest most likely whose chances add up to p (1 = all)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)


class TextExtractRequest(BaseModel):
    """Stage 29 — a document (PDF or DOCX, base64) to read as text for "Your text"."""

    name: str = Field(default="", max_length=300)
    data: str


class CandleInfo(BaseModel):
    """Stage 30 — what the "candles" dataset makes of your table: the columns it found, the
    candles in time order (each one's table row), the gaps, the windows and how they split
    — in time order, with the windows left out between the parts — the classes, and what is
    worth knowing before training."""

    #: role (time, clock, open, high, low, close, volume) -> the column found (None: none)
    columns: dict[str, str | None]
    candles: int
    #: the table rows that are no candle (no time, no positive close), repeated moments
    bad: int = 0
    dupes: int = 0
    unsorted: bool = False
    #: the usual step between candles (ms) and the gaps in time: their count, the candles
    #: missing in the longest, the first few (position, candles missing)
    step_ms: float = 0.0
    gaps: int = 0
    longest_gap: int = 0
    gap_list: list[list[int]] = Field(default_factory=list)
    #: each candle's table row, in time order (the Data window draws the candles from them)
    order: list[int] = Field(default_factory=list)
    #: each candle's label (a class, a return in %), None where the future is not known
    targets: list[float | None] = Field(default_factory=list)
    #: each candle's part as a window's end: 0 training, 1 validation, 2 test, 3 left out
    #: between parts, -1 no window ends here
    window_parts: list[int] = Field(default_factory=list)
    #: windows that could train, the ones taken (the newest), those spanning a gap
    windows: int = 0
    used: int = 0
    gap_windows: int = 0
    purged: int = 0
    features: list[str] = Field(default_factory=list)
    #: the classes' names (a direction), None for a return
    classes: list[str] | None = None
    #: windows per class in each part (training, validation, test)
    class_counts: list[list[int]] = Field(default_factory=list)
    #: each part's first and last moment (ms), or None
    part_times: list[list[float] | None] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    #: the candles themselves, in time order, for the chart: the moment (ms), open, high, low, close
    t: list[float] = Field(default_factory=list)
    o: list[float] = Field(default_factory=list)
    h: list[float] = Field(default_factory=list)
    l: list[float] = Field(default_factory=list)  # noqa: E741 - the candle's low, as exchanges call it
    c: list[float] = Field(default_factory=list)


class CandlePredictRequest(BaseModel):
    """Stage 30 — a run's predictions over the test period (the validation one without a test part)."""

    spec: GraphSpec
    run_id: str


class CandlePredictions(BaseModel):
    """What the network says about the held-out period, window by window, next to what
    happened — and the plain baseline to beat."""

    ok: bool = True
    run_id: str
    #: "test" or "validation"
    part: str
    #: the windows' last candles (positions in time order) and what happened after each
    ends: list[int]
    actual: list[float]
    predicted: list[float]
    #: a direction: how sure the network was of its answer
    confidence: list[float] | None = None
    classes: list[str] | None = None
    #: a direction: the share right, and the share "always the training part's most frequent
    #: class" gets right; a return: R², the average error (%), the share with the right sign
    accuracy: float | None = None
    baseline: float | None = None
    baseline_class: str | None = None
    r2: float | None = None
    mae: float | None = None
    sign_right: float | None = None
    note: str | None = None
    warnings: list[str] = Field(default_factory=list)
    #: against the baseline: "beats" it, within "chance" of it (a gap under two standard errors of a share over
    #: these windows), or no better ("worse"); a return beats always-the-mean with an R² above 0
    verdict: Literal["beats", "chance", "worse"] | None = None


class TextExtractResult(BaseModel):
    """The text a document holds, as "Your text" takes it."""

    ok: bool = True
    #: "pdf" or "docx"
    format: str
    text: str
    #: the text's length in characters (before any cut)
    chars: int
    #: a PDF's pages
    pages: int | None = None
    #: the text was longer than "Your text" takes: its first 1,000,000 characters
    truncated: bool = False


class DrawRequest(BaseModel):
    """Stage 20 — draw pictures with a run's weights: a diffusion model removes noise
    step by step (optionally for one class); a VAE decodes random codes."""

    spec: GraphSpec
    run_id: str
    count: int = Field(default=10, ge=1, le=64)
    #: the class to draw (diffusion with a class); None = one of each / any
    label: int | None = None
    steps: int = Field(default=50, ge=1, le=1000)
    guidance: float = Field(default=1.0, ge=0.0, le=20.0)
    seed: int = 0


class DrawResult(BaseModel):
    ok: bool = True
    run_id: str
    task: str
    images: list[GalleryImage]
    ms: float
    note: str | None = None


class RunInputInfo(BaseModel):
    """Stage 19 — one input of a forward pass on random data."""

    id: str
    name: str = ""
    shape: list[int]
    #: what was fed: "tokens" (random token ids), "timestep" (random diffusion steps) or "noise" (random numbers)
    kind: str


class RunResult(BaseModel):
    """Stage 19 — one forward pass of the network on random inputs, with the weights it
    starts from: it really runs, and this is what comes out."""

    ok: bool = True
    inputs: list[RunInputInfo]
    output_shape: list[int]
    #: the output's numbers at a glance (the first example)
    mean: float
    std: float
    min: float
    max: float
    sample: list[float] = Field(default_factory=list)
    finite: bool = True
    ms: float
    total_params: int


class PredictRequest(BaseModel):
    """Stage 25 — try a trained run on one input: a row of numbers / a picture's values in
    the Input's shape (``input``), or a picture to bring to that shape first (``image``:
    brightness 0…255 as rows, H × W — or C × H × W for colour; a drawn digit is made the way
    the MNIST digits were)."""

    spec: GraphSpec
    run_id: str
    input: list[Any] | None = None
    image: list[Any] | None = None
    #: white strokes on black is how MNIST looks; "auto" turns a dark-on-light picture around
    invert: Literal["auto", "yes", "no"] = "auto"
    #: Stage 28 — your table: one value per input column, as in the table (a word for a
    #: category); they become numbers the way training made them
    row: list[int | float | str | None] | None = None


class PredictClass(BaseModel):
    index: int
    label: str
    prob: float


class PredictResult(BaseModel):
    """Stage 25 — what the network makes of the input: every class's probability (the
    softmax of its scores), the three most likely, its guess and how sure it is."""

    ok: bool = True
    run_id: str
    probs: list[float]
    #: each class's name: CIFAR-10's (in the request's language), else its number
    labels: list[str]
    top: list[PredictClass]
    prediction: int
    confidence: float
    #: the input as the network saw it (a picture after it was made MNIST-like or resized)
    input_used: list[Any] | None = None
    note: str | None = None
    #: Stage 28 — a number to predict: the network's value, in the target's units (the class
    #: fields stay empty)
    task: str = "classification"
    value: float | None = None
    target: str | None = None


class InspectRequest(BaseModel):
    """Stage 26 — what a trained run gets right and wrong on the held-out rows. ``pair``
    ([right class, the network's answer]) asks for the mistakes of one cell of the
    confusion matrix; ``limit`` caps the mistakes returned (the most confident first)."""

    spec: GraphSpec
    run_id: str
    pair: list[int] | None = None
    limit: int = Field(default=48, ge=1, le=200)


class ClassStat(BaseModel):
    """One class on the measured rows: how many there are, how many the network got right
    (its accuracy), how often its answer of this class is right (precision), and the class
    it is most often taken for."""

    index: int
    label: str
    count: int
    correct: int
    accuracy: float | None = None
    precision: float | None = None
    confused_with: int | None = None
    confused_count: int = 0


class Mistake(BaseModel):
    """A row the network got wrong: its place among the measured rows (Activations takes
    it), the right class, the answer, how sure the network was of the answer and of the
    right class, and the picture when the rows are pictures."""

    index: int
    true: int
    answer: int
    prob: float
    true_prob: float
    image: GalleryImage | None = None


class InspectResult(BaseModel):
    """Stage 26 — the confusion matrix (rows: the right class; columns: the network's
    answer), every class's numbers and the most confident mistakes, measured on the
    held-out rows (``part``: "validation"; "training" when the run keeps none — then the
    numbers flatter the network)."""

    ok: bool = True
    run_id: str
    part: Literal["validation", "training"]
    samples: int
    accuracy: float
    labels: list[str]
    confusion: list[list[int]]
    classes: list[ClassStat]
    mistakes: list[Mistake]
    mistakes_total: int
    pair: list[int] | None = None
    same_split: bool | None = None
    note: str | None = None
    warnings: list[str] = Field(default_factory=list)


class ActivationsRequest(BaseModel):
    """Stage 26 — what every convolution sees in one example: a held-out row (``index``,
    as /inspect counts them) or an input of your own (``input`` / ``image``, made as Try it
    makes it); ``channels`` caps the maps shown per layer (the most active ones)."""

    spec: GraphSpec
    run_id: str
    index: int | None = None
    input: list[Any] | None = None
    image: list[Any] | None = None
    invert: Literal["auto", "yes", "no"] = "auto"
    channels: int = Field(default=16, ge=1, le=64)


class FeatureMaps(BaseModel):
    """One convolution's output for the example: its shape (channels × height × width) and
    the maps of its most active channels (each scaled to its own range), in channel order."""

    id: str
    type: str
    shape: list[int]
    channels: list[int]
    maps: list[GalleryImage]
    total: int


class FilterSet(BaseModel):
    """The first convolution's filters (out × in × k × k), each as a small picture: grey is
    0, lighter is positive, darker negative (a filter reading colour is in colour)."""

    id: str
    shape: list[int]
    images: list[GalleryImage]
    total: int


class ActivationsResult(BaseModel):
    """Stage 26 — the example (as the network reads it), the network's answer, and what its
    convolutions see; ``note`` explains an empty list (a network without convolutions)."""

    ok: bool = True
    run_id: str
    index: int | None = None
    true: int | None = None
    label: str | None = None
    prediction: int
    answer: str
    confidence: float
    input: GalleryImage | None = None
    layers: list[FeatureMaps] = Field(default_factory=list)
    filters: FilterSet | None = None
    note: str | None = None
    samples: int = 0


class GenerateResult(BaseModel):
    """The continuation of a prompt, written one character at a time."""

    ok: bool = True
    run_id: str
    prompt: str
    text: str
    #: prompt characters the vocabulary does not know (read as "unknown")
    unknown: int = 0
    vocab_size: int
    context: int


class WeightsUpload(BaseModel):
    """A weights file (``.pt``, base64) to load into this graph."""

    spec: GraphSpec
    data: str
    name: str | None = None


class WeightsInfo(BaseModel):
    """Weights loaded and kept on the server as a run, ready to test or train from."""

    ok: bool = True
    run_id: str
    tensors: int
    params: int
    #: "names" — every tensor matched by name; "order" — by position, every shape
    #: lining up (e.g. weights saved by the exported script, whose layer names differ).
    matched: str
    #: Whether the file says which data and split it was trained on, and if that is
    #: this graph's current one.
    data_known: bool = False
    same_split: bool | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    note: str | None = None


# --------------------------------------------------------------------------- #
# Smart adapters (response of /suggest) — Stage 5
# --------------------------------------------------------------------------- #
class AdapterProposal(BaseModel):
    """A proposed adapter node to insert on a ``source -> target`` edge so the
    target can consume the source's shape (e.g. a Flatten before a Linear)."""

    source_id: str
    target_id: str
    adapter_type: str
    params: dict[str, Any] = Field(default_factory=dict)
    reason: str
    in_shape: list[int]
    out_shape: list[int]


class SuggestResult(BaseModel):
    ok: bool
    proposals: list[AdapterProposal] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Architecture library (response of /architectures) — Stage 7
# --------------------------------------------------------------------------- #
class ArchitectureInfo(BaseModel):
    """A ready public architecture the editor can drop onto the canvas as a full,
    editable graph. The graph itself comes from ``GET /architectures/{id}`` (a
    plain :class:`GraphSpec`); this is the lightweight catalogue entry."""

    id: str
    name: str
    description: str
    category: str = "general"
    tags: list[str] = Field(default_factory=list)
    input_shape: list[int] = Field(default_factory=list)
    node_count: int
    #: Stage 17 — the flagships: "mini" (trains here) or "real" (the published model,
    #: sized on the meta device: inspect only). A mini entry points to its real size.
    scale: str | None = None
    real_id: str | None = None
    real_name: str | None = None
    #: the real model's parameter count (Hugging Face; the model card for DeepSeek-V3)
    real_params: int | None = None
    hf_url: str | None = None


# --------------------------------------------------------------------------- #
# Datasets & data preview (response of /datasets and /data/preview) — Stage 8
# --------------------------------------------------------------------------- #
class DatasetInfo(BaseModel):
    """A dataset the trainer can run on. v1 ships self-contained synthetic tasks
    (no download, no GPU); real datasets (MNIST/CIFAR/upload) plug in here next."""

    id: str
    name: str
    description: str
    kind: str = "synthetic"
    #: Fixed input shape a real dataset requires (MNIST [1,28,28]); None = adaptive.
    input_shape: list[int] | None = None


class DataSampleRow(BaseModel):
    """One example from the training set: its class label and its (flattened,
    rounded, possibly truncated) feature values, for the editor's data modal."""

    label: int
    values: list[float]
    truncated: bool = False
    total: int
    #: Stage 15 — which part the row belongs to: "train", "validation" (held out)
    #: or, since Stage 16, "test" (kept for the final test).
    split: str = "train"
    #: Stage 18 — for "Your text": the window as text, and the character that follows.
    text: str | None = None
    label_text: str | None = None
    #: Stage 28 — a number to predict: the row's target (``label`` stays 0)
    value: float | None = None


class DataPreview(BaseModel):
    """What the training set actually looks like for the graph the user built —
    its format plus a few real sample rows (Stage 8's data modal)."""

    dataset: str
    dataset_name: str
    description: str
    input_shape: list[int]
    dtype: str
    num_classes: int
    num_samples: int
    feature_count: int
    rows: list[DataSampleRow] = Field(default_factory=list)
    #: Stage 15 — how the rows split: trained on vs held out for validation
    #: (and, since Stage 16, kept for the final test).
    train_samples: int | None = None
    val_samples: int = 0
    test_samples: int = 0
    #: Stage 18 — for "Your text": its length, its different characters, and how many
    #: tokens the network scores (rarer characters share an "unknown" one beyond that).
    text_chars: int | None = None
    distinct_chars: int | None = None
    vocab_size: int | None = None
    #: Stage 29 — the tokenizer, the text's length in tokens, how many tokens the BPE
    #: learned (all of them, whatever the network scores) and the text's first tokens
    #: as they are cut (the Data window colours them)
    tokenizer: str | None = None
    text_tokens: int | None = None
    bpe_size: int | None = None
    token_pieces: list[str] | None = None
    #: Stage 30 — your table as price candles
    candles: CandleInfo | None = None
    #: Stage 27 — for your data: every row's part, in order (0 training, 1 validation,
    #: 2 test) — the editor's table shows it next to each row.
    parts: list[int] | None = None
    #: Stage 28 — your table, as wired: the task, the network's input features by name, the
    #: target, the classes' names, which table rows train (the rest have no target or were
    #: left out by "drop": their part is -1)
    task: str | None = None
    features: list[str] | None = None
    target: str | None = None
    classes: list[str] | None = None
    dropped: int = 0


# --------------------------------------------------------------------------- #
# Datasets as tables (Stage 27)
# --------------------------------------------------------------------------- #
class CategoryCount(BaseModel):
    """One value of a column and how many rows have it."""

    value: int | float | str
    count: int


class ColumnStats(BaseModel):
    """Stage 27 — what one column holds. ``count`` values fit the column's type,
    ``missing`` cells are empty and ``invalid`` ones hold something else (a word in a
    number column); ``unique`` counts the different values. ``min`` … ``hist`` describe
    the numbers — for text the lengths in characters, for time the moments (milliseconds
    since 1970, UTC), for pictures their mean brightness (0…1). ``top`` lists a category's
    most frequent values (the class balance), ``others`` how many more there are;
    ``shape`` is a picture's channels × height × width. The editor counts your own
    tables the same way (both sides are tested on the same cases)."""

    count: int = 0
    missing: int = 0
    invalid: int = 0
    unique: int = 0
    min: float | None = None
    max: float | None = None
    mean: float | None = None
    std: float | None = None
    hist: Hist | None = None
    top: list[CategoryCount] = Field(default_factory=list)
    others: int = 0
    shape: list[int] | None = None


class TableColumnInfo(BaseModel):
    """A column of a dataset's table, with what it holds over all its rows."""

    name: str
    type: ColumnType
    stats: ColumnStats | None = None
    #: the column of classes: what each class is called, in the order of its number
    classes: list[str] | None = None


class TableRowOut(BaseModel):
    """One row of a dataset's table: its number in the dataset, its part (0 training,
    1 validation, 2 test) and its cells — a picture comes as one."""

    index: int
    part: int
    cells: list[int | float | str | GalleryImage | None]


class DataCopyRequest(BaseModel):
    """08.12 — a built-in dataset copied into a table of your own, to change as you like (the built-in one stays as
    it is): the rows training sees, as many as ``rows`` (None: as many as a table takes)."""

    spec: GraphSpec
    rows: int | None = Field(default=None, ge=1, le=MAX_TABLE_ROWS)


class DataCopyResult(BaseModel):
    """The copy: the table, its wiring (every feature feeds the Input, the label is the target), what it is called,
    and how many of the dataset's rows it holds (``note``: why not all of them)."""

    ok: bool = True
    dataset: str
    name: str
    table: DataTable
    mapping: ColumnMapping
    total: int
    copied: int
    note: str | None = None


class TableRequest(BaseModel):
    """Stage 27 — a page of a dataset's table: ``offset`` / ``limit`` rows among the ones
    that pass the filters — one part, one class (``label``: its number), a text found in
    them (``search``). ``stats`` asks for every column's statistics too."""

    spec: GraphSpec
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=60, ge=0, le=TABLE_PAGE_MAX)
    part: int | None = Field(default=None, ge=0, le=2)
    label: int | None = Field(default=None, ge=0)
    search: str = Field(default="", max_length=200)
    stats: bool = True


class TableView(BaseModel):
    """Stage 27 — any dataset as a table: its typed columns (with their statistics over
    every row), one page of the rows that pass the filters (``matched`` of ``total``), how
    many rows each part holds and, per part, how many of each class."""

    ok: bool = True
    dataset: str
    dataset_name: str
    description: str
    columns: list[TableColumnInfo]
    #: the column of classes, if the dataset has one
    label_column: int | None = None
    total: int
    matched: int
    offset: int
    rows: list[TableRowOut] = Field(default_factory=list)
    #: rows in training, validation and test
    parts: list[int] = Field(default_factory=lambda: [0, 0, 0])
    #: per part (training, validation, test): rows of each class
    part_classes: list[list[int]] | None = None


# --------------------------------------------------------------------------- #
# Export (response of /export/pytorch) — Stage 8
# --------------------------------------------------------------------------- #
class ExportResult(BaseModel):
    """Standalone, runnable PyTorch source for the graph the user built — the
    architecture as a real ``nn.Module`` (optionally with a tiny training loop),
    depending on nothing but torch."""

    ok: bool
    language: str = "python"
    filename: str
    code: str


# --------------------------------------------------------------------------- #
# Projects: save / open / autosave (Stage 13)
# --------------------------------------------------------------------------- #
PROJECT_FORMAT = "mlconstructor.project"
#: 1 — Stage 13; 2 — Stage 14 adds per-connection settings (``graph.edge_settings``);
#: 3 — Stage 27 keeps your data as a table (``data``) instead of ``train.custom_rows``.
PROJECT_FORMAT_VERSION = 3


class NodePosition(BaseModel):
    x: float
    y: float


class ProjectNode(NodeSpec):
    """A graph node plus where it sits on the canvas (``None`` = lay it out)."""

    position: NodePosition | None = None
    #: Stage 23 — switched off in the editor (bypassed): the editor leaves it out of what it
    #: builds and passes its input straight on. Kept in the file so it stays off.
    disabled: bool = False

    @model_serializer(mode="wrap")
    def _mark_only_when_off(self, handler):  # type: ignore[no-untyped-def]
        """Write the mark only on a switched-off layer: a file saved with every layer on
        reads back exactly as it was written (older files have no mark at all)."""
        data = handler(self)
        if not self.disabled:
            data.pop("disabled", None)
        return data


class ProjectGraph(BaseModel):
    nodes: list[ProjectNode] = Field(default_factory=list)
    edges: list[list[str]] = Field(default_factory=list)
    edge_settings: list[EdgeSetting] = Field(default_factory=list)

    @field_validator("edges")
    @classmethod
    def _check_edges(cls, edges: list[list[str]]) -> list[list[str]]:
        for e in edges:
            if len(e) != 2:
                raise ValueError(tr("edge must be [source_id, target_id], got {e!r}", e=e))
        return edges


class ProjectView(BaseModel):
    pan_x: float = 48.0
    pan_y: float = 36.0
    zoom: float = 1.0


class ProjectEditorState(BaseModel):
    """Editor-only state that does not change the model — kept so a reopened project
    looks exactly as it was left."""

    custom_text: str = ""
    view: ProjectView = Field(default_factory=ProjectView)
    #: 08.12 — the settings of the editor's windows, kept as they change (the growing network's window, text
    #: generation); the editor reads them, the backend only keeps them
    settings: dict[str, Any] = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def _settings_only_when_set(self, handler):  # type: ignore[no-untyped-def]
        """Write the settings only when there are some: a project without them reads back exactly as it was
        written (as the editor writes it, and as every older file is)."""
        data = handler(self)
        if not self.settings:
            data.pop("settings", None)
        return data


class ProjectFile(BaseModel):
    """A saved project (``.mlc.json``): the graph with node positions, the training
    setup and metadata. It carries a format version, so older files keep opening."""

    format: Literal["mlconstructor.project"] = PROJECT_FORMAT
    version: int = PROJECT_FORMAT_VERSION
    name: str = Field(default="Untitled", max_length=120)
    description: str = Field(default="", max_length=2000)
    created_at: str | None = None
    updated_at: str | None = None
    graph: ProjectGraph = Field(default_factory=ProjectGraph)
    train: TrainSpec = Field(default_factory=TrainSpec)
    editor: ProjectEditorState = Field(default_factory=ProjectEditorState)
    #: Stage 27 — your data ("Your data"), as a table: training takes its rows from it.
    data: DataTable | None = None
    #: Stage 31 — your own layers ("My layers") kept with the project
    layers: list[CustomLayer] = Field(default_factory=list, max_length=200)
    #: Stage 33 — the growing network kept with the project: its settings, the network grown and its summary
    growing: dict[str, Any] | None = None
    #: Stage 35 — the journal of the project's last search in «Hybrids» (the editor reads it, the backend keeps it)
    hybrids: dict[str, Any] | None = None


class ProjectWarning(BaseModel):
    """Something worth telling the user when a project opens (it still opens).
    ``code`` is stable, so the UI can translate it later (Stage 16)."""

    code: str
    message: str
    node_id: str | None = None


class ProjectLoadResult(BaseModel):
    ok: bool
    project: ProjectFile
    migrated_from: int | None = None
    warnings: list[ProjectWarning] = Field(default_factory=list)


class ProjectSummary(BaseModel):
    slug: str
    name: str
    updated_at: str | None = None
    node_count: int = 0


class ProjectSaveResult(BaseModel):
    ok: bool
    slug: str
    updated_at: str
