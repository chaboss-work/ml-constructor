"""Stage 34 — a growing network as a node of the graph.

Its input is a vector: raw features or another layer's output (an encoder's embedding). Its output is chosen: a
one-hot or a soft assignment to the nodes, RBF units, the distances to the nearest nodes, the winner's prototype (the
input quantized), the winner's cluster, or the winner's number. It grows while the graph trains, in the phases its
training order says — first (then frozen while the gradient steps run), alternating with the gradient steps, or
together with them; what each phase sees: growth takes the input as it is (no gradient flows through growth), the
gradient steps take the network as it stands. What it has grown lives in buffers, so it is saved, loaded and exported
with the weights.
"""

from __future__ import annotations

import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import growing_core as core
from ..i18n import N_
from ..registry import register
from ..schema import ParamDef
from ..shapes import GraphError, Shape
from .base import LayerNode

ALGORITHMS = ("gng", "soinn", "esoinn")
OUTPUTS = ("soft", "onehot", "rbf", "distances", "prototype", "cluster", "winner")
SCHEDULES = ("joint", "grow_first", "alternate")
#: the outputs a gradient flows back through, to the layers before the growing network
GRADIENT_OUTPUTS = ("soft", "rbf", "distances", "prototype")
OUTPUT_LABELS = dict(zip(OUTPUTS, (N_("Soft assignment"), N_("One-hot winner"), N_("RBF units"), N_("Distances to the nearest"),
                                    N_("The winner's prototype"), N_("The winner's cluster"), N_("The winner's number"))))
SCHEDULE_LABELS = dict(zip(SCHEDULES, (N_("Grow and learn together"), N_("Grow first, then learn"), N_("Take turns"))))
#: the layer families whose layers learn (a guess for the warnings when no build is at hand)
LEARNING_FAMILIES = ("dense", "conv", "sequence", "attention", "norm", "llm", "diffusion", "vision", "3d")
MAX_NODES = 512


class GrowingModule(nn.Module):
    """A growing network's nodes and edges (buffers) and how it answers for a batch of vectors."""

    def __init__(self, dim: int, algorithm: str = "gng", max_nodes: int = 32, output: str = "soft", k: int = 4,
                 width: float = 1.0, schedule: str = "joint", grow_epochs: int = 1, rules: dict | None = None,
                 seed: int = 0):
        super().__init__()
        self.dim, self.algorithm, self.max_nodes, self.output = int(dim), algorithm, int(max_nodes), output
        self.k, self.width, self.schedule, self.grow_epochs = int(k), float(width), schedule, int(grow_epochs)
        self.rules, self.seed = dict(rules or {}), int(seed)
        K = self.max_nodes
        self.register_buffer("prototypes", torch.zeros(K, self.dim))
        self.register_buffer("alive", torch.zeros(K, dtype=torch.bool))
        self.register_buffer("cluster", torch.zeros(K, dtype=torch.long))
        self.register_buffer("adjacency", torch.zeros(K, K, dtype=torch.uint8))
        self.register_buffer("scale", torch.ones(1))
        self.grow_now = False  # set for each epoch by growth_phase()
        self._stream = None  # the growing core: made on the first rows, or from the buffers of a run

    def extra_repr(self) -> str:
        return f"{self.dim} -> {self.output}, {self.algorithm}, at most {self.max_nodes} nodes, {self.schedule}"

    def phase(self, epoch: int, epochs: int) -> tuple[bool, bool]:
        """Whether it grows this epoch, and whether the gradient steps run."""
        if self.schedule == "grow_first":
            grow = epoch < self.grow_epochs
            return grow, not grow
        if self.schedule == "alternate":
            grow = epoch % 2 == 0
            return grow, not grow
        return True, True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.grow_now:
            self.grow(x)
        return self.read(x)

    @torch.no_grad()
    def grow(self, x: torch.Tensor) -> None:
        """One growth step per row of the batch (the rows as they are: no gradient flows through growth)."""
        rows = x.detach().reshape(len(x), -1).double().cpu().numpy()
        if self._stream is None:
            self._stream = core.Stream(self.dim, self.algorithm, self.rules, {"max_nodes": self.max_nodes}, self.seed)
            n = int(self.alive.sum())
            if n:  # go on from the network a run's weights hold
                adj = self.adjacency[:n, :n].cpu().numpy()
                self._stream.load(self.prototypes[:n].cpu().numpy(), [(int(i), int(j)) for i, j in zip(*np.nonzero(adj)) if i < j])
        self._stream.feed(rows)
        self.sync()

    def finish_growth(self) -> None:
        """The end of a growth phase: the algorithm's last clean-up, kept in the buffers."""
        if self._stream is not None:
            self._stream.finish()
            self.sync()

    @torch.no_grad()
    def sync(self) -> None:
        """The core's network into the buffers (what forward reads, and the weights keep)."""
        W = self._stream.nodes()
        n = min(len(W), self.max_nodes)
        dev = self.prototypes.device
        self.prototypes.zero_()
        self.alive.zero_()
        self.cluster.zero_()
        self.adjacency.zero_()
        if not n:
            return
        self.prototypes[:n] = torch.as_tensor(W[:n], dtype=self.prototypes.dtype, device=dev)
        self.alive[:n] = True
        edges = [e for e in self._stream.edges() if e[0] < n and e[1] < n]
        self.cluster[:n] = torch.as_tensor(core.components(n, edges), dtype=torch.long, device=dev)
        if edges:
            idx = torch.as_tensor(edges, dtype=torch.long, device=dev)
            self.adjacency[idx[:, 0], idx[:, 1]] = 1
            self.adjacency[idx[:, 1], idx[:, 0]] = 1
            lengths = np.linalg.norm(W[[i for i, _ in edges]] - W[[j for _, j in edges]], axis=1)
            unit = float(lengths.mean())
        else:
            unit = float(np.linalg.norm(W[:n] - W[:n].mean(axis=0), axis=1).mean()) if n > 1 else 1.0
        self.scale.fill_(unit if unit > 1e-12 else 1.0)

    def summary(self) -> dict:
        """How far it grew (and what its rules did, when it grew in this session)."""
        n = int(self.alive.sum())
        out = {"nodes": n, "edges": int(self.adjacency[:n, :n].sum()) // 2,
               "clusters": int(self.cluster[:n].max()) + 1 if n else 0, "rows": 0, "rules": {}, "limits": {}}
        if self._stream is not None:
            s = self._stream.summary()
            out.update(rows=s["rows"], rules=s["rules"], limits=s["limits"])
        return out

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._stream = None  # the buffers changed: growth goes on from them

    def read(self, x: torch.Tensor) -> torch.Tensor:
        """The chosen output for each row (a node not grown yet answers 0)."""
        flat = x.reshape(len(x), -1)
        W = self.prototypes.to(flat.dtype)
        K = self.max_nodes
        if not bool(self.alive.any()):
            size = {"distances": self.k, "prototype": self.dim, "winner": 1}.get(self.output, K)
            return flat.new_zeros(len(flat), size)
        d2 = ((flat * flat).sum(1, keepdim=True) - 2 * flat @ W.t() + (W * W).sum(1)[None, :]).clamp_min(0.0)
        far = d2.masked_fill(~self.alive[None, :], float("inf"))
        win = far.argmin(1)
        unit2 = float(self.scale) ** 2
        if self.output == "soft":
            return torch.softmax(-far / (self.width * unit2), dim=1)
        if self.output == "rbf":
            return torch.exp(-d2 / (2.0 * self.width ** 2 * unit2)) * self.alive[None, :].to(flat.dtype)
        if self.output == "distances":
            n = int(self.alive.sum())
            near = torch.topk(far, min(self.k, n), dim=1, largest=False).values.sqrt()
            if near.shape[1] < self.k:  # fewer nodes than asked: the farthest one repeats
                near = torch.cat([near, near[:, -1:].expand(-1, self.k - near.shape[1])], dim=1)
            return near
        if self.output == "prototype":  # the input quantized: the winner's prototype, the gradient straight through
            return flat + (W[win] - flat).detach()
        if self.output == "cluster":
            return F.one_hot(self.cluster[win], K).to(flat.dtype)
        if self.output == "winner":
            return win.to(flat.dtype)[:, None]
        return F.one_hot(win, K).to(flat.dtype)


def growing_modules(model: nn.Module) -> list:
    return [m for m in model.modules() if isinstance(m, GrowingModule)]


def growth_phase(model: nn.Module, epoch: int, epochs: int) -> bool:
    """Set which growing networks grow this epoch (a growth phase that ends has its clean-up); True when the gradient
    steps run (every growing network lets them)."""
    gradient = True
    for m in growing_modules(model):
        grow, grad = m.phase(epoch, epochs)
        if m.grow_now and not grow:
            m.finish_growth()
        m.grow_now = grow
        gradient = gradient and grad
    return gradient


def end_growth(model: nn.Module) -> None:
    """Training is over: every growing network that was growing has its clean-up and stops."""
    for m in growing_modules(model):
        if m.grow_now:
            m.finish_growth()
        m.grow_now = False


@register("GrowingNet")
class GrowingNode(LayerNode):
    """A growing network inside the graph: its nodes grow from the vectors that reach it while the graph trains, and
    it answers with the output you choose — an assignment to its nodes, RBF units, distances, a quantized vector or a
    cluster."""

    category = "growing"
    label = "Growing network"

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [
            ParamDef(name="algorithm", type="str", default="gng", choices=list(ALGORITHMS), label=N_("Algorithm"),
                     choice_labels=[N_("Growing neural gas (GNG)"), "SOINN", "ESOINN"],
                     help=N_("How it grows; its growth rules are below. The genetic algorithm grows outside the graph only.")),
            ParamDef(name="max_nodes", type="int", default=32, min=2, max=MAX_NODES, label=N_("At most nodes"),
                     help=N_("The output's size for an assignment, RBF units or a cluster: one number per possible node.")),
            ParamDef(name="output", type="str", default="soft", choices=list(OUTPUTS), label=N_("Output"),
                     choice_labels=[OUTPUT_LABELS[o] for o in OUTPUTS],
                     help=N_("Soft assignment, RBF units, distances and the prototype let the gradient reach the layers "
                             "before; a one-hot winner, a cluster and a number do not. Distances say how near an input is to "
                             "the network, not to which node.")),
            ParamDef(name="k", type="int", default=4, min=1, max=64, label=N_("Nearest nodes"),
                     help=N_("How many distances the output gives (for the distances to the nearest).")),
            ParamDef(name="width", type="float", default=1.0, min=0.01, max=100.0, label=N_("Width"),
                     help=N_("How far a node's reach goes for a soft assignment and RBF units, in mean edge lengths.")),
            ParamDef(name="schedule", type="str", default="joint", choices=list(SCHEDULES), label=N_("Training order"),
                     choice_labels=[SCHEDULE_LABELS[s] for s in SCHEDULES],
                     help=N_("Together: every batch is a growth step and a gradient step. Grow first: its first epochs only "
                             "grow it, then it is frozen and the gradient steps run — for when the layers before it no longer "
                             "change (it reads the input, or an encoder trained before). Take turns: an epoch of growth, an "
                             "epoch of gradient steps.")),
            ParamDef(name="grow_epochs", type="int", default=1, min=1, max=1000, label=N_("Growth epochs"),
                     help=N_("For «grow first»: how many epochs only grow it.")),
            ParamDef(name="rules", type="growrules", default={}, label=N_("Growth rules"),
                     help=N_("The algorithm's growth rules; a rule left out keeps its starting value.")),
        ]

    def _settings(self) -> dict:
        algorithm = str(self.p("algorithm", "gng"))
        output = str(self.p("output", "soft"))
        schedule = str(self.p("schedule", "joint"))
        if algorithm not in ALGORITHMS:
            raise self._wrong("algorithm", algorithm, "algorithm")
        if output not in OUTPUTS:
            raise self._wrong("output", output, "output")
        if schedule not in SCHEDULES:
            raise self._wrong("schedule", schedule, "schedule")
        rules = self.p("rules", {}) or {}
        if not isinstance(rules, dict) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in rules.values()):
            raise self._wrong("rules", rules, "rules")
        bad = [k for k in rules if k not in core.DEFAULTS[algorithm]]
        if bad:
            raise self._wrong("rule", bad[0], "rules")
        self._rules_in_range(algorithm, rules)
        return {"algorithm": algorithm, "max_nodes": max(2, min(MAX_NODES, int(self.p("max_nodes", 32)))), "output": output,
                "k": max(1, min(64, int(self.p("k", 4)))), "width": max(0.01, float(self.p("width", 1.0))),
                "schedule": schedule, "grow_epochs": max(1, int(self.p("grow_epochs", 1))),
                "rules": {k: float(v) for k, v in rules.items()}}

    def _rules_in_range(self, algorithm: str, rules: dict) -> None:
        """Stage 38 — a growth rule outside the range its field keeps (the Growing network window's ranges), named,
        with a fix that gives the rule its starting value back."""
        from .. import fixes as fx
        from ..growing import PARAMS
        from ..i18n import tr
        from .base import _whole

        for d in PARAMS[algorithm]:
            if d["key"] not in rules:
                continue
            v = float(rules[d["key"]])
            if d["lo"] <= v <= d["hi"]:
                continue
            label, start = tr(d["label"]), _whole(core.DEFAULTS[algorithm][d["key"]])
            rule = tr("{name} must be from {lo} to {hi}, not {value}", name=label, lo=_whole(d["lo"]), hi=_whole(d["hi"]),
                      value=_whole(v))
            rest = {k: x for k, x in rules.items() if k != d["key"]}
            raise GraphError(tr("growing network “{id}”: {rule}", id=self.id, rule=rule), code="param_range", node_id=self.id,
                             param="rules", fixes=[fx.set_param(self.id, "rules", rest, tr("Set “{label}” to {value} (the default)",
                                                                                           label=label, value=start))])

    def _wrong(self, what: str, value, param: str) -> GraphError:
        return GraphError(_msg(what, self.id, value), code="param_choice", node_id=self.id, param=param)

    def out_shape(self, in_shape: Shape | None) -> Shape:
        shape = self._require_shape(in_shape, ndim=1, what=N_("(a vector: put Flatten before it)"))
        s = self._settings()
        return {"distances": (s["k"],), "prototype": (int(shape[0]),), "winner": (1,)}.get(s["output"], (s["max_nodes"],))

    def build(self, in_shape: Shape | None) -> nn.Module:
        shape = self._require_shape(in_shape, ndim=1, what=N_("(a vector: put Flatten before it)"))
        seed = zlib.crc32(self.id.encode("utf-8")) % (2 ** 31)  # the same node grows the same way
        return GrowingModule(int(shape[0]), seed=seed, **self._settings())


def _msg(what: str, node: str, value) -> str:
    from ..i18n import tr

    texts = {
        "algorithm": N_("growing network “{id}”: it grows with GNG, SOINN or ESOINN inside the graph, not {value!r} "
                        "(the genetic algorithm grows in the Growing network window)"),
        "output": N_("growing network “{id}”: there is no output {value!r}"),
        "schedule": N_("growing network “{id}”: there is no training order {value!r}"),
        "rules": N_("growing network “{id}”: its growth rules are a list of names and numbers, not {value!r}"),
        "rule": N_("growing network “{id}”: its algorithm has no growth rule {value!r}"),
    }
    return tr(texts[what], id=node, value=value)
