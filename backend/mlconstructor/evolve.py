"""Stage 35 — Hybrids: evolution tunes how the project's network is trained.

A genetic algorithm — the machinery of Stage 33's ``growing_core.Genetic``: the best copies go on
unchanged, parents are picked by tournaments, a child takes every setting from one of its two
parents, then each setting may change a little — searches the *training settings* of the project's
network: the learning rate, the batch size, the optimizer, the weight decay and the share every
Dropout node of the graph drops. The network itself — its layers, their widths, the connections —
is never changed: every copy is the project's graph.

Honesty, as the design note says (``docs/stage-35-hybrids.md``, section 4):

* every copy trains the same budget (the epochs, and the cap on steps if there is one) from the same
  starting weights, on the same rows and the same split — the project's seed — one copy at a time;
* a copy is judged on the validation rows only. The search trains through
  :func:`~mlconstructor.trainer.train_iter`, which does not even keep the test rows;
* a random search of the same size always runs beside the evolution, generation by generation, and
  the copy with the project's own settings belongs to both, so their curves start at one point;
* the test rows are opened once, at the end, by the final check.

The search repeats: the same seed of the search gives the same journal (Stage 16's rule — one seed,
one set of numbers), all but the seconds each copy took.
"""

from __future__ import annotations

import contextvars
import math
import queue
import random
import threading
import time
from dataclasses import dataclass, field

from .builder import build_model
from .i18n import N_, tr
from .optimizers import BY_ID, IDS as _OPTIMIZER_IDS
from .schema import EvolveFinalRequest, EvolveKnob, EvolveRequest, GraphSpec
from .shapes import GraphError, ShapeError
from .trainer import _infer_num_classes, check_trainable, score_parts, start_from_run, train_iter
from .weights import data_key

#: The search by default (the window can change it): 8 copies a generation, 6 generations, the 2 best
#: go on unchanged, a parent is the best of 3 picked at random, a child has two parents 7 times in 10
#: (Stage 33's numbers), and every setting of a child changes with probability 0.3.
POPULATION, GENERATIONS, ELITE, TOURNAMENT, CROSSOVER, MUTATION = 8, 6, 2, 3, 0.7, 0.3

#: The knobs' ranges by default, and how far the window may move them.
LR, LR_LIMITS = (1e-4, 1e-1), (1e-6, 10.0)
BATCH, BATCH_LIMITS = (16, 512), (1, 4096)
DECAY, DECAY_LIMITS = (1e-6, 1e-2), (1e-8, 1.0)
DROPOUT, DROPOUT_LIMITS = (0.0, 0.5), (0.0, 0.9)
#: How far the window may move a knob's range, by its kind.
_LIMITS = {"log": LR_LIMITS, "pow2": BATCH_LIMITS, "decay": DECAY_LIMITS, "share": DROPOUT_LIMITS}
#: The optimizers tried by default. Those that take every row at once (Rprop, L-BFGS) are never tried:
#: with batches their steps turn to noise.
OPTIMIZERS = ("sgd", "momentum", "nesterov", "adam", "adamw", "nadam", "radam", "rmsprop")
SEARCHABLE = tuple(o for o in _OPTIMIZER_IDS if BY_ID[o].family != "full")
#: The chance a random weight decay is none at all, and that a mutation switches it off.
_NO_DECAY = 0.2
#: A child that repeats a copy already trained changes again, at most this many times.
_RETRIES = 20
#: The live view hears how the copy in training goes at most this often (seconds).
_TICK = 0.25

_LABELS = {
    "lr": N_("Learning rate"),
    "batch_size": N_("Batch size"),
    "optimizer": N_("Optimizer"),
    "weight_decay": N_("Weight decay"),
    "dropout": N_("Dropout: drop probability"),
}


def _sig(x: float) -> float:
    """A value as the window shows it: three significant digits."""
    return float(f"{x:.3g}")


def _clip(x: float, lo: float, hi: float) -> float:
    return min(max(x, lo), hi)


def _log_uniform(rng: random.Random, lo: float, hi: float) -> float:
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def _powers(lo: float, hi: float) -> tuple[int, ...]:
    """The powers of two from ``lo`` to ``hi``."""
    out, p = [], 1
    while p <= hi:
        if p >= lo:
            out.append(p)
        p *= 2
    return tuple(out)


def _num(x: float) -> str:
    """A bound in plain digits (0.000001, not 1e-06)."""
    return f"{x:.10f}".rstrip("0").rstrip(".") or "0"


# --------------------------------------------------------------------------- #
# The knobs
# --------------------------------------------------------------------------- #
@dataclass
class Knob:
    """One setting the search may change: its key, kind, the project's value and the range.

    Kinds: ``log`` — a number tried on a log scale (the learning rate); ``pow2`` — a power of two
    (the batch size); ``choice`` — one of a list (the optimizer); ``decay`` — none or a number on a
    log scale (the weight decay); ``share`` — a share from 0 (a Dropout node's)."""

    key: str
    kind: str
    label: str
    start: float | int | str
    lo: float = 0.0
    hi: float = 0.0
    options: tuple = ()
    node: str | None = None

    def sample(self, rng: random.Random):
        """A value drawn at random from the whole range (the first generation, the random search)."""
        if self.kind == "log":
            return _sig(_log_uniform(rng, self.lo, self.hi))
        if self.kind in ("pow2", "choice"):
            return rng.choice(self.options)
        if self.kind == "decay":
            return 0.0 if rng.random() < _NO_DECAY else _sig(_log_uniform(rng, self.lo, self.hi))
        return round(rng.uniform(self.lo, self.hi), 2)

    def mutate(self, rng: random.Random, v):
        """A small change of ``v``: a number times 0.5 … 2 (on a log scale), the next power of two,
        another option, a share ± 0.1 — always inside the range."""
        if self.kind == "log":
            return _sig(_clip(v * 2.0 ** rng.uniform(-1.0, 1.0), self.lo, self.hi))
        if self.kind == "pow2":
            vals = self.options
            if v not in vals:  # the project's own batch, off the list: the nearest value on it
                return min(vals, key=lambda x: (abs(math.log2(x) - math.log2(max(1, v))), x))
            if len(vals) == 1:
                return v
            i = vals.index(v)
            j = i + (1 if rng.random() < 0.5 else -1)
            return vals[j] if 0 <= j < len(vals) else vals[2 * i - j]
        if self.kind == "choice":
            others = [o for o in self.options if o != v]
            return rng.choice(others) if others else v
        if self.kind == "decay":
            if v <= 0:
                return _sig(_log_uniform(rng, self.lo, self.hi))
            if rng.random() < _NO_DECAY:
                return 0.0
            return _sig(_clip(v * 2.0 ** rng.uniform(-1.0, 1.0), self.lo, self.hi))
        return round(_clip(v + rng.uniform(-0.1, 0.1), self.lo, self.hi), 2)

    def distance(self, a, b) -> float:
        """How far apart two values are: 0 the same … 1 the ends of the range (or another option)."""
        if a == b:
            return 0.0
        if self.kind == "choice":
            return 1.0
        if self.kind == "pow2":
            span = math.log2(self.options[-1]) - math.log2(self.options[0])
            return min(1.0, abs(math.log2(a) - math.log2(b)) / span) if span > 0 else 1.0
        if self.kind in ("log", "decay"):
            if a <= 0 or b <= 0:
                return 1.0
            span = math.log(self.hi) - math.log(self.lo)
            return min(1.0, abs(math.log(a) - math.log(b)) / span) if span > 0 else 1.0
        span = self.hi - self.lo
        return min(1.0, abs(a - b) / span) if span > 0 else 1.0

    def info(self, on: bool) -> dict:
        """The knob as the window shows it: ``lo`` … ``hi`` is the range the search tries, ``min`` … ``max``
        how far the window may move it (None for the optimizer)."""
        a, b = _LIMITS.get(self.kind, (None, None))
        return {"key": self.key, "kind": self.kind, "label": self.label, "start": self.start, "lo": self.lo,
                "hi": self.hi, "min": a, "max": b, "options": list(self.options), "node": self.node, "on": on}


def knobs_of(spec: GraphSpec) -> list[Knob]:
    """Every knob of this project, with the default ranges: the four settings of training and the
    share of every Dropout node of the graph."""
    t = spec.train
    decay = t.weight_decay if t.weight_decay is not None else BY_ID.get(t.optimizer, BY_ID["adam"]).decay
    out = [
        Knob("lr", "log", tr(_LABELS["lr"]), float(t.lr), *LR),
        Knob("batch_size", "pow2", tr(_LABELS["batch_size"]), int(t.batch_size), *BATCH, options=_powers(*BATCH)),
        Knob("optimizer", "choice", tr(_LABELS["optimizer"]), t.optimizer, options=OPTIMIZERS),
        Knob("weight_decay", "decay", tr(_LABELS["weight_decay"]), float(decay), *DECAY),
    ]
    for n in spec.nodes:
        if n.type == "Dropout":
            out.append(Knob(f"dropout:{n.id}", "share", tr(_LABELS["dropout"]), float(n.params.get("p", 0.5)),
                            *DROPOUT, node=n.id))
    return out


def _set_range(k: Knob, c: EvolveKnob) -> None:
    """The range the window chose for a knob, checked."""
    if k.kind == "choice":
        if c.options is None:
            return
        if len(set(c.options)) != len(c.options):
            raise ValueError(tr("{name}: an option is given twice", name=k.label))
        for o in c.options:
            if o not in BY_ID:
                raise ValueError(tr("{name}: there is no optimizer {value!r}", name=k.label, value=o))
            if o not in SEARCHABLE:
                raise ValueError(tr("{name}: {value} takes every row at once, so the search leaves it out",
                                    name=k.label, value=tr(BY_ID[o].name)))
        k.options = tuple(c.options)
        return
    lo = k.lo if c.lo is None else float(c.lo)
    hi = k.hi if c.hi is None else float(c.hi)
    a, b = _LIMITS[k.kind]
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo < a or hi > b:
        raise ValueError(tr("{name}: the range must stay within {lo} … {hi}", name=k.label, lo=_num(a), hi=_num(b)))
    if lo > hi or (lo == hi and k.kind != "pow2"):
        raise ValueError(tr("{name}: the lower bound ({lo}) must be below the upper one ({hi})",
                            name=k.label, lo=_num(lo), hi=_num(hi)))
    if k.kind == "pow2":
        vals = _powers(lo, hi)
        if not vals:
            raise ValueError(tr("{name}: from {lo} to {hi} there is no power of two to try",
                                name=k.label, lo=_num(lo), hi=_num(hi)))
        k.options = vals
    k.lo, k.hi = lo, hi


def choose(knobs: list[Knob], chosen: list[EvolveKnob]) -> tuple[list[Knob], list[Knob]]:
    """The knobs the search changes (those left on, with the ranges set in the window) and those it
    leaves at the project's values. Knobs the window does not name are on, with the default ranges."""
    by = {k.key: k for k in knobs}
    off: set[str] = set()
    seen: set[str] = set()
    for c in chosen:
        if c.key not in by:
            raise ValueError(tr("this project has no knob {key!r} to tune", key=c.key))
        if c.key in seen:
            raise ValueError(tr("the knob {key!r} is given twice", key=c.key))
        seen.add(c.key)
        _set_range(by[c.key], c)
        if not c.on:
            off.add(c.key)
    on = [k for k in knobs if k.key not in off]
    if not on:
        raise ValueError(tr("tick at least one knob for the search to change"))
    return on, [k for k in knobs if k.key in off]


def apply_genome(spec: GraphSpec, genome: dict, *, epochs: int | None = None, steps: int | None = None) -> GraphSpec:
    """The project with a copy's settings (and the search's budget). Its own checkpoint is never
    touched: the copies neither save one nor resume from it."""
    upd: dict = {"checkpoint": False, "resume": False}
    if "lr" in genome:
        upd["lr"] = float(genome["lr"])
    if "batch_size" in genome:
        upd["batch_size"] = int(genome["batch_size"])
    if "optimizer" in genome:
        upd["optimizer"] = str(genome["optimizer"])
    if "weight_decay" in genome:
        upd["weight_decay"] = float(genome["weight_decay"])
    if epochs is not None:
        upd["epochs"] = int(epochs)
    if steps is not None:
        upd["steps"] = int(steps)
    drops = {k.split(":", 1)[1]: float(v) for k, v in genome.items() if k.startswith("dropout:")}
    nodes = [n.model_copy(update={"params": {**n.params, "p": drops[n.id]}}) if n.id in drops else n
             for n in spec.nodes]
    return spec.model_copy(update={"train": spec.train.model_copy(update=upd), "nodes": nodes})


# --------------------------------------------------------------------------- #
# Preparing a search
# --------------------------------------------------------------------------- #
@dataclass
class Prepared:
    """A search checked and ready: the project, the knobs it changes and leaves, the settings of
    the search and the budget of a copy."""

    spec: GraphSpec
    knobs: list[Knob]
    fixed: list[Knob]
    population: int
    generations: int
    elite: int
    tournament: int
    crossover: float
    mutation: float
    epochs: int
    steps: int | None
    seed: int
    task: str
    total_params: int
    #: what the rows and their split depend on (Stage 16's key): the final check refuses another split
    data: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def metric(self) -> str:
        return "r2" if self.task == "regression" else "accuracy"

    @property
    def start(self) -> dict:
        """The project's own settings: the copy every search starts from."""
        return {k.key: k.start for k in self.knobs}

    def planned(self) -> dict:
        """How many copies are trained (if no child repeats a copy): the evolution's, the random
        search's (as many; the project's copy is shared) and in all."""
        ev = self.population + (self.generations - 1) * (self.population - self.elite)
        return {"evolution": ev, "random": ev, "total": 2 * ev - 1}

    def budget(self) -> dict:
        return {"population": self.population, "generations": self.generations, "elite": self.elite,
                "tournament": self.tournament, "crossover": self.crossover, "mutation": self.mutation,
                "epochs": self.epochs, "steps": self.steps}


def prepare(req: EvolveRequest) -> Prepared:
    """Check a search before a copy trains: the project can be trained here, keeps a validation part
    to compare the copies on, answers with a class or a number; the knobs and the settings make sense."""
    spec = req.project
    check_trainable(spec)
    t = spec.train
    if not t.val_fraction:
        raise ValueError(tr("the search compares the copies on rows they never trained on: set «Check on new data» "
                            "above 0 % and start again"))
    if req.elite >= req.population:
        raise ValueError(tr("the elite ({elite}) must be smaller than the population ({population}): some of each "
                            "generation have to be new", elite=req.elite, population=req.population))
    model, build = build_model(spec, seed=t.seed)
    if not build.layers or build.layers[0].out_shape is None:
        raise ShapeError(tr("graph has no Input node to take a shape from"), code="no_input")
    plan = getattr(model, "task_plan", None)
    task = plan.task if plan is not None else "classification"
    if task in ("reconstruction", "diffusion"):
        raise ValueError(tr("Hybrids tune a network that answers with a class or a number; a network that makes "
                            "pictures (an autoencoder, diffusion) is not supported yet"))
    start_from_run(model, t)  # weights to start from that are gone fail here, before any copy trains
    on, off = choose(knobs_of(spec), req.knobs)
    warnings = []
    if not t.test_fraction:
        warnings.append(tr("The test part is off, so after the search there is nothing to check the winner on. "
                           "Set «Final test» to 10 % or more to have the final check."))
    return Prepared(spec=spec, knobs=on, fixed=off, population=req.population, generations=req.generations,
                    elite=req.elite, tournament=req.tournament, crossover=req.crossover, mutation=req.mutation,
                    epochs=req.epochs or t.epochs, steps=req.steps if req.steps is not None else t.steps,
                    seed=req.seed, task=task, total_params=int(sum(p.numel() for p in model.parameters())),
                    data=_data_of(spec, model, build), warnings=warnings)


def _data_of(spec: GraphSpec, model, build) -> str:
    """Stage 16's key of the rows and their split for this project (equal keys: the very same rows)."""
    in_shape = tuple(int(d) for d in build.layers[0].out_shape)
    return data_key(spec.train, in_shape, _infer_num_classes(model, in_shape))


def plan(req: EvolveRequest) -> dict:
    """``POST /evolve/plan`` — what a search would do, before it starts: every knob of the project (on or
    off, its range), the settings of the search, how many copies it trains, the split it compares on."""
    p = prepare(req)
    t = p.spec.train
    return {"knobs": [k.info(True) for k in p.knobs] + [k.info(False) for k in p.fixed],
            "budget": p.budget(), "planned": p.planned(), "seed": p.seed, "task": p.task, "metric": p.metric,
            "total_params": p.total_params, "fractions": {"validation": t.val_fraction, "test": t.test_fraction},
            "optimizers": list(SEARCHABLE), "data": p.data, "warnings": p.warnings}


# --------------------------------------------------------------------------- #
# The search
# --------------------------------------------------------------------------- #
class _Stopped(Exception):
    """The reader went away: the search stops in the middle of the copy in training."""


def _finite(x) -> float | None:
    return float(x) if x is not None and math.isfinite(float(x)) else None


def _score(c: dict) -> float:
    return c["score"] if c["score"] is not None else -math.inf


def _rank(c: dict) -> tuple:
    """Best first; of two equal, the one trained earlier."""
    return (-_score(c), c["id"])


class Search:
    """One search: the evolution and the random search beside it, generation by generation.

    ``emit`` hears the events (``start``, ``training``, ``tick``, ``copy``, ``estimate``, ``generation``);
    ``stopped`` is asked at every step of a copy's training."""

    def __init__(self, prep: Prepared, emit=None, stopped=None):
        self.p = prep
        self.emit = emit or (lambda ev: None)
        self.stopped = stopped or (lambda: False)
        self.ga = random.Random(f"evolution:{prep.seed}")
        self.rs = random.Random(f"random:{prep.seed}")
        self.copies: list[dict] = []
        self.by_id: dict[int, dict] = {}
        self.seen: dict[str, dict] = {"evolution": {}, "random": {}}
        self.generations: list[dict] = []
        self.split: dict | None = None
        self.next_id = 1

    # ---- genomes ----------------------------------------------------------
    def _key(self, genome: dict) -> tuple:
        return tuple(genome[k.key] for k in self.p.knobs)

    def _sample(self, rng: random.Random) -> dict:
        return {k.key: k.sample(rng) for k in self.p.knobs}

    def _tournament(self, pop: list[dict]) -> dict:
        best = None
        for _ in range(max(1, self.p.tournament)):
            c = pop[self.ga.randrange(len(pop))]
            if best is None or _score(c) > _score(best):
                best = c
        return best

    def _child(self, pop: list[dict]) -> tuple[dict, dict, list[int], set[str]]:
        """A child: two parents by tournaments (7 times in 10), each setting from one of them, then
        each setting changes with the mutation's probability."""
        a = self._tournament(pop)
        if self.ga.random() < self.p.crossover:
            b = self._tournament(pop)
            genome, origin = {}, {}
            for k in self.p.knobs:
                src = a if self.ga.random() < 0.5 else b
                genome[k.key], origin[k.key] = src["genome"][k.key], src["origin"][k.key]
            parents = [a["id"]] if a is b else [a["id"], b["id"]]
        else:
            genome, origin, parents = dict(a["genome"]), dict(a["origin"]), [a["id"]]
        changed: set[str] = set()
        for k in self.p.knobs:
            if self.ga.random() < self.p.mutation:
                v = k.mutate(self.ga, genome[k.key])
                if v != genome[k.key]:
                    genome[k.key] = v
                    changed.add(k.key)
        return genome, origin, parents, changed

    # ---- copies -----------------------------------------------------------
    def _copy(self, genome: dict, search: str, generation: int, op: str, parents: list[int] | None = None,
              origin: dict | None = None, changed: set[str] | None = None) -> dict:
        """A copy of the network with these settings, trained — or, when this search trained the same
        settings already, that copy (the same seed gives the same numbers)."""
        known = self.seen[search].get(self._key(genome)) if search != "both" else None
        if known is not None:
            return known
        cid = self.next_id
        self.next_id += 1
        own = set(genome) if origin is None else set(changed or ())
        rec = {"id": cid, "search": search, "generation": generation, "op": op, "parents": list(parents or []),
               "genome": genome, "origin": {k: cid if k in own else origin[k] for k in genome},
               "changed": sorted(changed or ()), "score": None, "train_score": None, "val_loss": None,
               "steps": 0, "seconds": None, "status": "trained", "note": None}
        self._train(rec)
        self.copies.append(rec)
        self.by_id[cid] = rec
        for s in (("evolution", "random") if search == "both" else (search,)):
            self.seen[s][self._key(genome)] = rec
        self.emit({"type": "copy", "copy": rec, "trained": len(self.copies), "planned": self.p.planned()["total"]})
        return rec

    def _train(self, rec: dict) -> None:
        p = self.p
        self.emit({"type": "training", "copy": rec["id"], "search": rec["search"], "generation": rec["generation"],
                   "op": rec["op"], "parents": rec["parents"], "genome": rec["genome"], "origin": rec["origin"],
                   "changed": rec["changed"]})
        spec = apply_genome(p.spec, rec["genome"], epochs=p.epochs, steps=p.steps)
        t0 = last = time.perf_counter()
        total = result = None
        try:
            model, build = build_model(spec, seed=spec.train.seed)
            in_shape = tuple(int(d) for d in build.layers[0].out_shape)
            tspec = start_from_run(model, spec.train)
            for ev in train_iter(model, in_shape, tspec):
                if self.stopped():
                    raise _Stopped()
                kind = ev["type"]
                if kind == "start":
                    total = ev.get("total_steps")
                    if self.split is None:
                        self.split = {"train": ev["train_samples"], "validation": ev["val_samples"],
                                      "test": ev["test_samples"]}
                elif kind == "step":
                    now = time.perf_counter()
                    if now - last >= _TICK:
                        last = now
                        self.emit({"type": "tick", "copy": rec["id"], "step": ev["step"], "total": total})
                elif kind == "done":
                    result = ev["result"]
        except _Stopped:
            raise
        except (ValueError, KeyError, RuntimeError) as exc:
            if rec["op"] == "project":  # the project itself does not train: there is nothing to compare with
                raise
            rec.update(status="failed", note=str(exc))
        else:
            rec.update(score=_finite(result.final_val_accuracy), train_score=_finite(result.final_accuracy),
                       val_loss=_finite(result.final_val_loss), steps=int(result.steps),
                       status="broke_down" if result.diverged_step is not None else "trained")
        rec["seconds"] = round(time.perf_counter() - t0, 3)

    def _fresh(self, genome: dict, changed: set[str]) -> None:
        """A child that repeats a copy the evolution trained already changes one more setting (a few tries)."""
        for _ in range(_RETRIES):
            if self._key(genome) not in self.seen["evolution"]:
                return
            k = self.ga.choice(self.p.knobs)
            v = k.mutate(self.ga, genome[k.key])
            if v != genome[k.key]:
                genome[k.key] = v
                changed.add(k.key)

    def _random(self, g: int, n: int) -> int:
        """The random search's copies of a generation: as many as the evolution trained, every setting
        drawn at random over its whole range. Returns how many it trained."""
        before = len(self.copies)
        for _ in range(n):
            genome = self._sample(self.rs)
            for _ in range(_RETRIES):
                if self._key(genome) not in self.seen["random"]:
                    break
                genome = self._sample(self.rs)
            self._copy(genome, "random", g, "random")
        return len(self.copies) - before

    # ---- the search ---------------------------------------------------------
    def run(self) -> dict:
        p = self.p
        t0 = time.perf_counter()
        planned = p.planned()
        self.emit({"type": "start", "knobs": [k.info(True) for k in p.knobs] + [k.info(False) for k in p.fixed],
                   "budget": p.budget(), "planned": planned, "seed": p.seed, "task": p.task, "metric": p.metric,
                   "total_params": p.total_params, "data": p.data, "warnings": p.warnings})
        project = self._copy(dict(p.start), "both", 0, "project")
        if project["score"] is None:
            raise ValueError(tr("the validation part came out empty (too few rows to hold any aside), so the copies "
                                "cannot be compared: add rows or raise «Check on new data»"))
        self.emit({"type": "estimate", "seconds_per_copy": project["seconds"], "copies": planned["total"],
                   "seconds": round(project["seconds"] * planned["total"], 1), "split": self.split})
        pop, trained = [project], 0
        for _ in range(p.population - 1):  # the first generation: the project's settings and settings drawn at random
            n = len(self.copies)
            pop.append(self._copy(self._sample(self.ga), "evolution", 0, "random"))
            trained += len(self.copies) - n
        self._generation(0, pop, trained, self._random(0, trained))
        for g in range(1, p.generations):
            nxt, trained = sorted(pop, key=_rank)[:p.elite], 0  # the best go on unchanged
            while len(nxt) < p.population:
                genome, origin, parents, changed = self._child(pop)
                self._fresh(genome, changed)
                n = len(self.copies)
                nxt.append(self._copy(genome, "evolution", g, "child", parents, origin, changed))
                trained += len(self.copies) - n
            pop = nxt
            self._generation(g, pop, trained, self._random(g, trained))
        return self._result(time.perf_counter() - t0)

    def _best(self, search: str) -> dict:
        own = [c for c in self.copies if c["search"] in (search, "both")]
        return min(own, key=_rank)

    def _diversity(self, pop: list[dict]) -> float:
        """How different the settings of a generation are: the mean distance between two copies,
        0 (all the same) … 1."""
        if len(pop) < 2 or not self.p.knobs:
            return 0.0
        total, pairs = 0.0, 0
        for i in range(len(pop)):
            for j in range(i + 1, len(pop)):
                a, b = pop[i]["genome"], pop[j]["genome"]
                total += sum(k.distance(a[k.key], b[k.key]) for k in self.p.knobs) / len(self.p.knobs)
                pairs += 1
        return round(total / pairs, 4)

    def _generation(self, g: int, pop: list[dict], trained: int, random_trained: int) -> None:
        scores = [c["score"] for c in pop if c["score"] is not None]
        best, ever, rnd = min(pop, key=_rank), self._best("evolution"), self._best("random")
        info = {"generation": g, "population": [c["id"] for c in pop], "best": best["id"], "best_score": best["score"],
                "mean_score": (sum(scores) / len(scores)) if scores else None, "diversity": self._diversity(pop),
                "best_ever": ever["id"], "best_ever_score": ever["score"], "random_best": rnd["id"],
                "random_best_score": rnd["score"], "trained": trained, "random_trained": random_trained}
        self.generations.append(info)
        self.emit({"type": "generation", **info})

    def _curve(self, search: str) -> list[float | None]:
        """The best score so far after each copy this search trained (the project's copy first)."""
        out, best = [], None
        for c in self.copies:
            if c["search"] in (search, "both"):
                if c["score"] is not None and (best is None or c["score"] > best):
                    best = c["score"]
                out.append(best)
        return out

    def _lineage(self, cid: int) -> dict:
        """Where each setting of a copy came from (the project, a draw of the first generation or a
        mutation, and in which copy), and all its ancestors."""
        rec = self.by_id[cid]
        how = {"project": "project", "random": "drawn", "child": "mutated"}
        knobs = [{"key": k, "value": v, "from": rec["origin"][k], "how": how[self.by_id[rec["origin"][k]]["op"]]}
                 for k, v in rec["genome"].items()]
        seen, todo = set(), list(rec["parents"])
        while todo:
            a = todo.pop()
            if a not in seen:
                seen.add(a)
                todo.extend(self.by_id[a]["parents"])
        return {"copy": cid, "knobs": knobs, "ancestors": sorted(seen)}

    def _result(self, seconds: float) -> dict:
        p = self.p
        winner, rnd = self._best("evolution"), self._best("random")
        return {"task": p.task, "metric": p.metric, "seed": p.seed,
                "knobs": [k.info(True) for k in p.knobs] + [k.info(False) for k in p.fixed],
                "budget": p.budget(), "planned": p.planned(), "split": self.split, "total_params": p.total_params,
                "copies": self.copies, "generations": self.generations,
                "curves": {"evolution": self._curve("evolution"), "random": self._curve("random")},
                "project": self.copies[0]["id"], "winner": winner["id"], "random_best": rnd["id"],
                "lineage": self._lineage(winner["id"]), "seconds": round(seconds, 3), "data": p.data,
                "warnings": p.warnings}


def run(prep: Prepared, on_event=None) -> dict:
    """The whole search; ``on_event`` hears its events as they happen."""
    return Search(prep, emit=on_event).run()


def stream(prep: Prepared):
    """The search as events, then ``done`` with the result. Runs in a thread of its own, in the request's
    language; a reader that goes away stops it at the next step of the copy in training."""
    events: queue.Queue = queue.Queue()
    stop = threading.Event()

    def work():
        try:
            res = Search(prep, emit=events.put, stopped=stop.is_set).run()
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
# The final check
# --------------------------------------------------------------------------- #
#: The final check by default: three new seeds.
FINAL_SEEDS = 3

_WHO = {"project": N_("the project's settings"), "evolution": N_("the evolution's best"),
        "random": N_("the random search's best")}


def final_seeds(seed: int, n: int, taken: int) -> list[int]:
    """``n`` new seeds for the final check, drawn from the search's seed: none is ``taken`` (the seed the
    search's copies trained with), none repeats. The same search seed gives the same seeds."""
    rng = random.Random(f"final:{seed}")
    out: list[int] = []
    while len(out) < n:
        s = rng.randrange(1, 2**31 - 1)
        if s != taken and s not in out:
            out.append(s)
    return out


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _trainable(k: Knob, v) -> bool:
    """A value the project itself may have for this knob: whatever training takes."""
    if k.kind == "choice":
        return isinstance(v, str) and v in BY_ID
    if not _is_number(v):
        return False
    if k.kind == "log":
        return v > 0
    if k.kind == "pow2":
        return float(v).is_integer() and 1 <= v <= BATCH_LIMITS[1]
    if k.kind == "decay":
        return 0 <= v <= 1
    return 0 <= v < 1


def _searchable(k: Knob, v) -> bool:
    """A value the search may have tried for this knob: within how far the window may move its range."""
    if k.kind == "choice":
        return isinstance(v, str) and v in SEARCHABLE
    if not _is_number(v):
        return False
    if k.kind == "log":
        return LR_LIMITS[0] <= v <= LR_LIMITS[1]
    if k.kind == "pow2":
        return float(v).is_integer() and BATCH_LIMITS[0] <= v <= BATCH_LIMITS[1] and int(v) & (int(v) - 1) == 0
    if k.kind == "decay":
        return v == 0 or DECAY_LIMITS[0] <= v <= DECAY_LIMITS[1]
    return DROPOUT_LIMITS[0] <= v <= DROPOUT_LIMITS[1]


def check_genome(knobs: list[Knob], genome: dict, name: str, base: dict | None = None) -> dict:
    """A contestant's settings (knob -> value, as the journal keeps them), checked against the project's
    knobs: every key one of them; the project's settings (``base`` None) any value training takes, a copy's
    a value the search may have tried — or the project's own (``base``: the settings the search started
    from)."""
    by = {k.key: k for k in knobs}
    who = tr(_WHO[name])
    out: dict = {}
    for key, v in genome.items():
        k = by.get(key)
        if k is None:
            raise ValueError(tr("{who}: this project has no knob {key!r} to tune", who=who, key=key))
        own = _trainable(k, v) and (base is None or v == base[key] or v == k.start)
        if not (own or (base is not None and _searchable(k, v))):
            raise ValueError(tr("{who}: {name} cannot be {value!r}", who=who, name=k.label, value=v))
        out[key] = v if k.kind == "choice" else (int(v) if k.kind == "pow2" else float(v))
    return out


@dataclass
class FinalPrepared:
    """A final check, checked and ready: the project, the contestants (the project's settings first; one
    with the very settings of another before it trains nothing — its numbers are that one's), the seeds."""

    spec: GraphSpec
    contenders: list[dict]
    seeds: list[int]
    seed: int
    task: str
    warnings: list[str] = field(default_factory=list)

    @property
    def metric(self) -> str:
        return "r2" if self.task == "regression" else "accuracy"

    def planned(self) -> int:
        """How many networks train."""
        return sum(1 for c in self.contenders if c["same_as"] is None) * len(self.seeds)


def final_prepare(req: EvolveFinalRequest) -> FinalPrepared:
    """Check a final check before a network trains: the project trains here and keeps a test part, its rows
    and split are the search's, the contestants' settings are ones the search could have tried."""
    spec = req.project
    check_trainable(spec)
    t = spec.train
    if not t.test_fraction:
        raise GraphError(tr("there is no test part to check on: set «Final test» to 10 % or more and search again "
                            "(the search's copies must not have trained on the test rows)"), code="no_test_part")
    model, build = build_model(spec, seed=t.seed)
    if not build.layers or build.layers[0].out_shape is None:
        raise ShapeError(tr("graph has no Input node to take a shape from"), code="no_input")
    plan_ = getattr(model, "task_plan", None)
    task = plan_.task if plan_ is not None else "classification"
    if task in ("reconstruction", "diffusion"):
        raise ValueError(tr("Hybrids tune a network that answers with a class or a number; a network that makes "
                            "pictures (an autoencoder, diffusion) is not supported yet"))
    start_from_run(model, t)
    if req.data and req.data != _data_of(spec, model, build):
        raise ValueError(tr("the data or its split changed since the search (the dataset, the rows, «Check on new "
                            "data», «Final test» or the seed), so the test rows may have been among the rows the "
                            "search chose on: search again, then check"))
    knobs = knobs_of(spec)
    own = check_genome(knobs, req.baseline or {}, "project")  # the settings the search started from
    base = {k.key: own.get(k.key, k.start) for k in knobs}
    contenders = [{"name": "project", "genome": own, "settings": base, "same_as": None}]
    for name, genome in (("evolution", req.evolution), ("random", req.random)):
        if genome is None:
            continue
        g = {**own, **check_genome(knobs, genome, name, base)}  # a knob a copy leaves out: as the search had it
        settings = {k.key: g.get(k.key, k.start) for k in knobs}
        same = next((c["name"] for c in contenders if c["settings"] == settings), None)
        contenders.append({"name": name, "genome": g, "settings": settings, "same_as": same})
    return FinalPrepared(spec=spec, contenders=contenders, seeds=final_seeds(req.seed, req.seeds, int(t.seed)),
                         seed=req.seed, task=task)


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def final_verdict(a: dict, b: dict) -> dict:
    """Is contestant ``a`` better than ``b`` on the test rows? Compared on the seeds both finished: better
    (or worse) only when the means differ by more than the spread between the seeds (the wider of the two)
    — a smaller gap could be a lucky seed. Two seeds at least; the same settings are «the same»."""
    ta = {r["seed"]: r["test"] for r in a["results"] if r["test"] is not None}
    tb = {r["seed"]: r["test"] for r in b["results"] if r["test"] is not None}
    common = [s for s in ta if s in tb]
    out = {"a": a["name"], "b": b["name"], "seeds": len(common), "gap": None, "margin": None}
    if a["same_as"] == b["name"] or b["same_as"] == a["name"] or (a["same_as"] and a["same_as"] == b["same_as"]):
        return {**out, "verdict": "same"}
    if len(common) < 2:
        return {**out, "verdict": "few_seeds"}
    xa, xb = [ta[s] for s in common], [tb[s] for s in common]
    gap = _mean(xa) - _mean(xb)
    margin = max(max(xa) - min(xa), max(xb) - min(xb))
    verdict = "better" if gap > margin else "worse" if gap < -margin else "within"
    return {**out, "gap": gap, "margin": margin, "verdict": verdict}


class Final:
    """The final check: seed by seed, every contestant (the project's settings first) trains anew with the
    project's full budget — its epochs and cap on steps — and is measured on the test rows, so a check
    stopped halfway still compares the contestants on the same seeds. A new seed changes the starting
    weights and the order of the batches; the rows and the split stay the search's."""

    def __init__(self, prep: FinalPrepared, emit=None, stopped=None):
        self.p = prep
        self.emit = emit or (lambda ev: None)
        self.stopped = stopped or (lambda: False)
        self.results: list[dict] = []
        self.rows: dict | None = None

    @staticmethod
    def _public(c: dict) -> dict:
        return {"name": c["name"], "genome": c["genome"], "same_as": c["same_as"]}

    def run(self) -> dict:
        p = self.p
        t0 = time.perf_counter()
        self.emit({"type": "start", "contenders": [self._public(c) for c in p.contenders], "seeds": p.seeds,
                   "planned": p.planned(), "seed": p.seed, "task": p.task, "metric": p.metric,
                   "epochs": p.spec.train.epochs, "steps": p.spec.train.steps})
        for s in p.seeds:
            done: dict[str, dict] = {}
            for c in p.contenders:
                if c["same_as"] is not None:  # the very settings of one before: its numbers, nothing trains
                    rec = {**done[c["same_as"]], "contender": c["name"], "same_as": c["same_as"], "seconds": 0.0}
                else:
                    rec = self._train(c, s)
                done[c["name"]] = rec
                self.results.append(rec)
                self.emit({"type": "result", **rec})
        return self._summary(time.perf_counter() - t0)

    def _train(self, c: dict, seed: int) -> dict:
        self.emit({"type": "training", "contender": c["name"], "seed": seed})
        spec = apply_genome(self.p.spec, c["genome"])  # the project's own epochs and cap on steps
        rec = {"contender": c["name"], "seed": seed, "test": None, "validation": None, "train": None, "steps": 0,
               "seconds": None, "status": "trained", "note": None, "same_as": None}
        t0 = last = time.perf_counter()
        total = result = None
        try:
            model, build = build_model(spec, seed=seed)  # the seed: the starting weights ...
            in_shape = tuple(int(d) for d in build.layers[0].out_shape)
            tspec = start_from_run(model, spec.train)
            for ev in train_iter(model, in_shape, tspec, shuffle_seed=seed):  # ... and the order of the batches
                if self.stopped():
                    raise _Stopped()
                kind = ev["type"]
                if kind == "start":
                    total = ev.get("total_steps")
                elif kind == "step":
                    now = time.perf_counter()
                    if now - last >= _TICK:
                        last = now
                        self.emit({"type": "tick", "contender": c["name"], "seed": seed, "step": ev["step"],
                                   "total": total})
                elif kind == "done":
                    result = ev["result"]
            parts = score_parts(model, in_shape, tspec)
        except _Stopped:
            raise
        except (ValueError, KeyError, RuntimeError) as exc:
            if c["name"] == "project":  # the project itself does not train: there is nothing to compare with
                raise
            rec.update(status="failed", note=str(exc))
        else:
            if self.rows is None:
                self.rows = parts["rows"]
                if not self.rows["test"]:
                    raise GraphError(tr("too few rows to keep a test part aside: add rows (every class needs a row to "
                                        "train on first)"), code="few_rows")
            rec.update(test=parts["test"], validation=parts["validation"], train=parts["train"],
                       steps=int(result.steps), status="broke_down" if result.diverged_step is not None else "trained")
        rec["seconds"] = round(time.perf_counter() - t0, 3)
        return rec

    def _summary(self, seconds: float) -> dict:
        p = self.p
        out = []
        for c in p.contenders:
            mine = [r for r in self.results if r["contender"] == c["name"]]
            tests = [r["test"] for r in mine if r["test"] is not None]
            out.append({**self._public(c), "results": mine, "mean": _mean(tests),
                        "spread": (max(tests) - min(tests)) if tests else None,
                        "validation": _mean([r["validation"] for r in mine if r["validation"] is not None]),
                        "train": _mean([r["train"] for r in mine if r["train"] is not None])})
        by = {c["name"]: c for c in out}
        verdicts = [final_verdict(by[a], by[b]) for a, b in (("evolution", "project"), ("random", "project"),
                                                             ("evolution", "random")) if a in by and b in by]
        return {"task": p.task, "metric": p.metric, "seed": p.seed, "seeds": p.seeds, "rows": self.rows,
                "epochs": p.spec.train.epochs, "steps": p.spec.train.steps, "contenders": out,
                "verdicts": verdicts, "seconds": round(seconds, 3), "warnings": p.warnings}


def final_run(prep: FinalPrepared, on_event=None) -> dict:
    """The whole final check; ``on_event`` hears its events as they happen."""
    return Final(prep, emit=on_event).run()


def final_stream(prep: FinalPrepared):
    """The final check as events, then ``done`` with the summary — in a thread of its own, like
    :func:`stream`; a reader that goes away stops it at the next step of the network in training."""
    events: queue.Queue = queue.Queue()
    stop = threading.Event()

    def work():
        try:
            res = Final(prep, emit=events.put, stopped=stop.is_set).run()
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
