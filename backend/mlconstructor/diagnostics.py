"""Diagnostics (Stage 21): every problem of a graph, explained, with one-click fixes.

:func:`diagnose` is what the editor calls after each edit. It reports **every**
problem at once (the builder's tolerant plan, then the build itself, then whether the
chosen data would refuse the network), **warnings** for graphs that build but are
probably wrong (a dropout of 0.9, a tiny hidden layer, a branch that leads nowhere,
layers after the Output…), and for each a title in plain words, why, what to do and
ready **fixes** from :mod:`mlconstructor.fixes`.

A fix is only offered once it has been tried on a copy of the graph and removed the
problem; the ones that leave the graph with no problem at all come first. Fixes that
only the editor can carry out (open Data, the library…) cannot be tried here and come
last.

:func:`describe_error` gives the same explanation for an error raised by Build,
Train, Test, Export… (the 422 responses carry it).
"""

from __future__ import annotations

import json
import re
from collections import deque
from itertools import permutations, product
from math import isqrt, prod

from . import fixes as fx
from .builder import _UnknownNode, build_model, connection_options, edge_settings_map, edge_summary, plan_graph
from .error_codes import CATALOG, CATEGORIES, GLOSSARY, entry, terms_in
from .i18n import N_, plural, tr
from .connections import AUTO, MAX_AUTO_PARAMS, TRANSFORMS, make_transform, projection_params, resolve_single
from .datasets import canonical_dataset_id, check_dataset, get_dataset
from .generative import resolve_task
from .optimizers import by_id as optimizer_by_id, needs_closure
from .registry import get_layer_cls
from .schema import CatalogEntryInfo, Diagnosis, ErrorCatalog, FixInfo, GraphSpec, Problem
from .shapes import GraphError, fmt

#: at most this many fixes per problem (the best first)
MAX_FIXES = 4
#: problems found only when the modules are made (the plan cannot see them)
_BUILD_CODES = {"tie_no_embedding", "tie_size"}
# Stage 31 — your activation's formula (imported here: the layers import the registry, not this module)
from .formula import (FormulaError, check_messages, checks as formula_checks, is_elementwise, parse as parse_formula,  # noqa: E402
                      parse_grad, probe as formula_probe, read_coeffs, read_weights)
from .layers.formula import DEFAULT_COEFFS as FORMULA_COEFFS, DEFAULT_FORMULA as FORMULA_DEFAULT  # noqa: E402
from .layers.growing import GRADIENT_OUTPUTS, LEARNING_FAMILIES, OUTPUT_LABELS  # noqa: E402  (Stage 34)
#: problems that concern the whole graph, not one node (a fix may move where they show)
_GLOBAL_CODES = {"no_input", "several_outputs", "cycle", "duplicate_id"}
#: what training on the chosen data would say
_DATA_CODES = {
    "dataset_shape", "dataset_classes", "dataset_needs_tokens", "tokens_too_short", "text_missing", "text_too_short",
    "custom_missing", "custom_too_many", "custom_row_length", "custom_value", "custom_label", "custom_label_range",
    "unknown_dataset", "every_position", "class_rows",
    # Stage 28 — your table, wired
    "mapping_no_target", "mapping_unknown_column", "mapping_no_inputs", "mapping_target_input", "mapping_not_numeric",
    "mapping_missing", "mapping_log_negative", "regression_output",
    # Stage 30 — your table as candles
    "candles_missing", "candles_columns", "candles_too_short",
}
#: shape-preserving layers a class count passes through unchanged (walking back from the Output)
_PASS_THROUGH = {"ReLU", "LeakyReLU", "GELU", "SiLU", "Sigmoid", "Tanh", "Softmax", "Dropout", "LayerNorm", "RMSNorm",
                 "BatchNorm1d"}


# --------------------------------------------------------------------------- #
# The graph, as a fixer sees it
# --------------------------------------------------------------------------- #
class _Ctx:
    def __init__(self, spec: GraphSpec, plan=None):
        self.spec = spec
        self.plan = plan
        self.by_id = {n.id: n for n in spec.nodes}

    def type(self, nid: str) -> str:
        n = self.by_id.get(nid)
        return n.type if n is not None else ""

    def params(self, nid: str) -> dict:
        n = self.by_id.get(nid)
        return dict(n.params) if n is not None else {}

    def cls(self, nid: str):
        try:
            return get_layer_cls(self.type(nid))
        except KeyError:
            return None

    def is_source(self, nid: str) -> bool:
        cls = self.cls(nid)
        return cls is not None and not cls.needs_input

    def preds(self, nid: str) -> list[str]:
        return [s for s, d in self.spec.edges if d == nid]

    def succs(self, nid: str) -> list[str]:
        return [d for s, d in self.spec.edges if s == nid]

    def _walk(self, start: str, step) -> set[str]:
        seen: set[str] = set()
        queue = deque(step(start))
        while queue:
            n = queue.popleft()
            if n not in seen:
                seen.add(n)
                queue.extend(step(n))
        return seen

    def descendants(self, nid: str) -> set[str]:
        return self._walk(nid, self.succs)

    def ancestors(self, nid: str) -> set[str]:
        return self._walk(nid, self.preds)

    def new_id(self, type_name: str, taken: set[str] | None = None) -> str:
        return fx.fresh_id({n.id for n in self.spec.nodes} | set(taken or ()), type_name)

    def shape(self, nid: str):
        if self.plan is None:
            return None
        return self.plan.out_shapes.get(nid)

    def output_node(self) -> str | None:
        outs = [n.id for n in self.spec.nodes if n.type == "Output"]
        return outs[0] if len(outs) == 1 else None

    def inputs(self) -> list[str]:
        return [n.id for n in self.spec.nodes if self.is_source(n.id)]

    def defaults(self, nid: str) -> dict:
        cls = self.cls(nid)
        return {p.name: p.default for p in cls.param_defs()} if cls is not None else {}

    def width_layer(self) -> tuple[str, str] | None:
        """The layer that sets how many scores the network gives: walking back from the
        Output through shape-keeping layers to a Linear (``out_features``) or an LM head
        (``vocab``)."""
        node = self.output_node()
        seen: set[str] = set()
        while node is not None and node not in seen:
            seen.add(node)
            t = self.type(node)
            if t == "Linear":
                return node, "out_features"
            if t == "LMHead":
                return node, "vocab"
            ps = self.preds(node)
            if len(ps) != 1 or (t not in _PASS_THROUGH and t != "Output"):
                return None
            node = ps[0]
        return None

    def width_fixes(self, k: int, why: str) -> list[dict]:
        found = self.width_layer()
        if found is None:
            return []
        nid, param = found
        return [fx.set_param(nid, param, int(k), tr("Give “{nid}” {k} outputs ({why})", nid=nid, k=k, why=why))]


def _plural(n: int, word: str) -> str:
    return plural(n, word)  # Stage 24: 2 ноды, 5 нод


def _key(exc: GraphError) -> tuple:
    if exc.code in _GLOBAL_CODES:
        return (exc.code,)
    return (exc.code, exc.node_id, tuple(exc.edge) if exc.edge else None, exc.inner)


# --------------------------------------------------------------------------- #
# Fixers: the fixes a problem's code calls for, made for the very graph
# --------------------------------------------------------------------------- #
def _input_shape_guess(c: _Ctx, root: str | None) -> list[int]:
    d = canonical_dataset_id(c.spec.train.dataset)
    if d == "mnist":
        return [1, 28, 28]
    if d == "cifar10":
        return [3, 32, 32]
    if d in ("tokens", "text"):
        return [16]
    cls = c.cls(root) if root else None
    category = getattr(cls, "category", "") if cls is not None else ""
    if c.type(root or "") == "Embedding":
        return [16]
    if category in ("conv", "pool") or c.type(root or "") in ("BatchNorm2d", "PatchEmbed"):
        return [1, 28, 28]
    if category in ("sequence", "attention", "llm"):
        return [16, 32]
    return [784]


def _fix_no_input(exc, c: _Ctx) -> list[dict]:
    roots = [n.id for n in c.spec.nodes if not c.is_source(n.id) and not c.preds(n.id) and n.type != "Output"]
    root = roots[0] if roots else None
    shape = _input_shape_guess(c, root)
    nid = c.new_id("Input")
    ops = [fx.op_add_node(nid, "Input", {"shape": shape}, near=root)]
    if root:
        ops.append(fx.op_add_edge(nid, root))
    return [fx.fix(tr("Add an Input ({shape})", shape=fmt(shape)) + (tr(" before “{root}”", root=root) if root else ""), *ops)]


def _branch_of(c: _Ctx, end: str, ends: list[str]) -> list[str]:
    """The nodes whose data reaches ``end`` and no other end (removing them loses nothing else)."""
    mine = c.ancestors(end) | {end}
    others: set[str] = set()
    for e in ends:
        if e != end:
            others |= c.ancestors(e) | {e}
    return [n.id for n in c.spec.nodes if n.id in mine and n.id not in others]


def _fix_several_outputs(exc, c: _Ctx) -> list[dict]:
    ends = list(exc.facts.get("ends") or [])
    if len(ends) < 2:
        return []
    outputs = [e for e in ends if c.type(e) == "Output"]
    keep = outputs[0] if outputs else None
    cid = c.new_id("Concat")
    ops = [fx.op_add_node(cid, "Concat", {"dim": 0}, near=ends[0])]
    for e in ends:
        if c.type(e) == "Output":
            for p in c.preds(e):
                ops += [fx.op_remove_edge(p, e), fx.op_add_edge(p, cid)]
        else:
            ops.append(fx.op_add_edge(e, cid))
    ops += [fx.op_remove_node(e) for e in outputs[1:]]
    if keep:
        ops.append(fx.op_add_edge(cid, keep))
    else:
        oid = c.new_id("Output", {cid})
        ops += [fx.op_add_node(oid, "Output", {}, near=cid), fx.op_add_edge(cid, oid)]
    join = fx.fix(tr("Join the ends with a Concat into one Output"), *ops)
    removals = []
    for e in reversed(ends):
        branch = _branch_of(c, e, ends)
        if branch:
            removals.append(fx.fix(tr("Remove the branch ending at “{e}” ({plural})", e=e, plural=_plural(len(branch), 'node')),
                                   *[fx.op_remove_node(b) for b in branch]))
    # two Outputs: one of them is most likely a leftover; loose ends without an Output: join them
    return removals[:2] + [join] if len(outputs) >= 2 else [join] + removals[:2]


def _fix_no_connection(exc, c: _Ctx) -> list[dict]:
    x = exc.node_id
    if not x or x not in c.by_id:
        return []
    below = c.descendants(x) | {x}
    ends = [n.id for n in c.spec.nodes if n.id not in below and not c.succs(n.id) and n.type != "Output"
            and not c.is_source(n.id)]
    inputs = [i for i in c.inputs() if i not in below]
    candidates = list(reversed(ends)) + [i for i in inputs if i not in ends]
    out = [fx.fix(tr("Connect “{a}” → “{x}”", a=a, x=x), fx.op_add_edge(a, x)) for a in candidates[:3]]
    if not c.succs(x) and c.type(x) != "Output":  # a lone layer, connected to nothing: most likely left over
        out.insert(0, fx.fix(tr("Delete “{x}”", x=x), fx.op_remove_node(x)))
    return out


def _fix_too_many_inputs(exc, c: _Ctx) -> list[dict]:
    x = exc.node_id
    ps = c.preds(x)
    if len(ps) < 2:
        return []
    out = []
    for merge, how in (("Add", tr("sum them")), ("Concat", tr("put them side by side"))):  # types stay types
        mid = c.new_id(merge)
        ops = [fx.op_add_node(mid, merge, {}, near=x)]
        for p in ps:
            ops += [fx.op_remove_edge(p, x), fx.op_add_edge(p, mid)]
        ops.append(fx.op_add_edge(mid, x))
        out.append(fx.fix(tr("Join them with {merge} ({how}), then into “{x}”", merge=merge, how=how, x=x), *ops))
    out.append(fx.fix(tr("Keep only “{ps}” → “{x}”", ps=ps[0], x=x), *[fx.op_remove_edge(p, x) for p in ps[1:]]))
    return out


def _fix_merge_needs_two(exc, c: _Ctx) -> list[dict]:
    m = exc.node_id
    ps = c.preds(m)
    if not m or m not in c.by_id:
        return []
    if not ps:
        return [fx.fix(tr("Delete “{m}”", m=m), fx.op_remove_node(m))]
    p = ps[0]
    below = c.descendants(m) | {m}
    out = []
    back = [q for q in c.preds(p) if q not in below]
    if back:  # one step back: the classic skip connection around "p"
        out.append(fx.fix(tr("Connect “{back}” into “{m}” too (a skip connection around “{p}”)", back=back[0], m=m, p=p),
                          fx.op_add_edge(back[0], m)))
    out.append(fx.fix(tr("Remove “{m}” and connect “{p}” straight on", m=m, p=p), fx.op_remove_node(m, bridge=True)))
    return out


def _port_tries(c: _Ctx, x: str, index: int) -> list[tuple]:
    """Shapes to try on the ``index``-th input of ``x``: the layer's own examples (they follow its settings), then
    the usual ones — each once."""
    node = c.plan.nodes[x]
    first = c.plan.out_shapes.get(c.preds(x)[0]) if c.preds(x) else None
    tries = [tuple(s) for s in node.port_examples(index)]
    tries += [(1,)] + [tuple(c.plan.out_shapes[i]) for i in c.inputs() if i in c.plan.out_shapes]
    if first is not None:
        tries.append(tuple(first))
    tries += [(77, 768), (16, 64), (1, 64), (64,)]
    out: list[tuple] = []
    for t in tries:
        t = tuple(int(d) for d in t)
        if t not in out:
            out.append(t)
    return out


def _port_shape(c: _Ctx, x: str, index: int) -> list[int] | None:
    """A shape the ``index``-th input of ``x`` takes: tried on the layer itself."""
    if c.plan is None or x not in c.plan.nodes:
        return None
    node = c.plan.nodes[x]
    for shape in _port_tries(c, x, index):
        try:
            node.check_port(index, tuple(shape))
            return [int(d) for d in shape]
        except (GraphError, IndexError, ValueError, TypeError):
            continue
    return None


#: 36.3 — the inputs training fills itself (the diffusion step, random noise): a new Input is how they get data
_MADE_PORTS = ("timestep", "noise")
#: 36.3 — converters on a connection into a free input, simplest first: as it is, a sequence as the mean of its
#: tokens, a vector as one token, a picture read row by row or each channel pooled to one value, anything flattened
_FEEDS: tuple[tuple[str, dict], ...] = (
    ("none", {}), ("seq_pool", {"mode": "mean"}), ("to_sequence", {"length": 1}),
    ("image_to_sequence", {"mode": "rows"}), ("global_pool", {"mode": "avg"}), ("flatten", {}),
)


def _takes(node, i: int, shape) -> bool:
    """Whether the ``i``-th input of ``node`` takes ``shape`` as it is."""
    try:
        node.check_port(i, tuple(shape))
        return True
    except (GraphError, ValueError, TypeError, IndexError):
        return False


def _placements(c: _Ctx, x: str, ports: list[str], ps: list[str]) -> list[tuple[list[int], list[tuple]]]:
    """Where the connections a several-input layer has can go, best first: the inputs they take and the shapes they
    arrive with (their connections' transforms). The inputs their shapes fit as they are first (a lone condition
    stays the condition), then the order they have."""
    from .builder import PortTarget

    node = c.plan.nodes[x]
    settings = {(s.source, s.target): (s.transform, dict(s.params or {})) for s in c.spec.edge_settings}

    def arrives(i: int, p: str):  # what p's output becomes at input i (its connection's transform), or None
        kind, params = settings.get((p, x), (AUTO, {}))
        try:
            return tuple(resolve_single(kind, params, tuple(c.plan.out_shapes[p]), PortTarget(node, i), (p, x)).out_shape)
        except (GraphError, ValueError, TypeError, IndexError):
            return None

    placements = []
    for slots in permutations(range(len(ports)), len(ps)):
        shapes = [arrives(i, p) for i, p in zip(slots, ps)]
        if any(s is None for s in shapes):
            continue
        fit = sum(_takes(node, i, c.plan.out_shapes[p]) for i, p in zip(slots, ps))
        placements.append((-fit, list(slots) != sorted(slots), list(slots), shapes))
    placements.sort(key=lambda t: (t[0], t[1], t[2]))
    return [(slots, shapes) for _, _, slots, shapes in placements]


def _reordered(x: str, ports: list[str], ps: list[str], slots: list[int], source: list[str]) -> tuple[list[dict], str]:
    """When the connections a layer has move to other inputs: the edit that puts them there, and the words for it."""
    if source == ps + [s for s in source if s not in ps]:
        return [], ""
    return [fx.op_reorder_inputs(x, source)], "".join(
        tr(" (“{src}” stays on “{port}”)", src=p, port=ports[i]) for i, p in sorted(zip(slots, ps)) if i != ps.index(p))


def _ports_fitted(c: _Ctx, x: str, ports: list[str], ps: list[str], new_inputs: bool = True) -> list[dict]:
    """The missing inputs of a several-input layer, connected so that the layer builds (08.12 fix-up): the
    connections it has keep the inputs their shapes fit as they are (a lone condition stays the condition), a loose
    Input or a new one takes each free input, and the new Input's shape is one the whole layer takes with its
    settings (a FLUX block wants more tokens than its text ones). The connections are put in the inputs' order.
    Without ``new_inputs`` (36.3) only the inputs training fills itself get a new Input; the others, a loose one."""
    if c.plan is None or x not in c.plan.nodes or len(ports) > 4 or any(p not in c.plan.out_shapes for p in ps):
        return []
    node = c.plan.nodes[x]
    n = len(ports)
    below = c.descendants(x) | {x}
    loose = [i for i in c.inputs() if not c.succs(i) and i not in below and i in c.plan.out_shapes]
    for slots, shapes in _placements(c, x, ports, ps):
        free = [i for i in range(n) if i not in slots]
        options = []
        for i in free:
            opts: list[tuple[str | None, tuple]] = [(src, tuple(c.plan.out_shapes[src])) for src in loose
                                                    if _takes(node, i, c.plan.out_shapes[src])]
            if new_inputs or ports[i] in _MADE_PORTS:
                opts += [(None, sh) for sh in _port_tries(c, x, i) if _takes(node, i, sh)]
            options.append(opts[:6])
        for combo in product(*options):
            used = [src for src, _ in combo if src]
            if len(used) != len(set(used)):
                continue
            full: list = [None] * n
            for i, sh in zip(slots, shapes):
                full[i] = sh
            for i, (_, sh) in zip(free, combo):
                full[i] = sh
            try:
                node.out_shape_ports(full)
            except (GraphError, ValueError, TypeError, IndexError, ZeroDivisionError):
                continue
            ops: list[dict] = []
            names: list[str] = []
            taken: set[str] = set()
            source = [""] * n
            for i, p in zip(slots, ps):
                source[i] = p
            for i, (src, sh) in zip(free, combo):
                if src is None:
                    src = c.new_id("Input", taken)
                    taken.add(src)
                    ops.append(fx.op_add_node(src, "Input", {"shape": [int(d) for d in sh], "name": ports[i]}, near=x))
                    names.append(tr("a new Input for “{port}” ({shape})", port=ports[i], shape=fmt(list(sh))))
                else:
                    names.append(tr("“{src}” as “{port}”", src=src, port=ports[i]))
                ops.append(fx.op_add_edge(src, x))
                source[i] = src
            more, words = _reordered(x, ports, ps, slots, source)
            return [fx.fix(tr("Connect ") + ", ".join(names) + words, *ops, *more)]
    return []


def _near(c: _Ctx, x: str) -> list[str]:
    """The nodes joined to ``x``, nearest first: by how many connections (either way) lead from it to them."""
    seen, order, queue = {x}, [], deque([x])
    while queue:
        n = queue.popleft()
        for m in c.preds(n) + c.succs(n):
            if m not in seen:
                seen.add(m)
                order.append(m)
                queue.append(m)
    return order


def _feed(node, i: int, shape) -> tuple[int, str, dict, tuple] | None:
    """The simplest converter that makes ``shape`` fit the ``i``-th input of ``node``: its place in ``_FEEDS``, the
    transform and its parameters, and the shape it gives — or None."""
    for k, (kind, params) in enumerate(_FEEDS):
        try:
            t = make_transform(kind, params)
            if not t.accepts(tuple(shape)):
                continue
            out = tuple(int(d) for d in t.out_shape(tuple(shape)))
        except (GraphError, ValueError, TypeError, IndexError, ZeroDivisionError):
            continue
        if _takes(node, i, out):
            return k, kind, dict(params), out
    return None


def _fed(c: _Ctx, x: str, ports: list[str], ps: list[str]) -> list[dict]:
    """36.3 (the author, 21.12: a converter between the layers, not Inputs with no data in them) — the free inputs of
    a several-input layer fed with data the network already has. Each fix fills every free input: with the output of
    a layer nearby, through a converter on the connection (two such fixes, from layers giving different shapes), or
    with the data its first input gets, through a converter and a new Linear (one connection cannot go twice between
    two layers). The inputs training fills itself (a timestep, noise) get a new Input, as before."""
    if c.plan is None or x not in c.plan.nodes or len(ports) > 4 or not ps or len(ps) >= len(ports):
        return []
    node = c.plan.nodes[x]
    n = len(ports)
    if all(p in c.plan.out_shapes for p in ps):
        placed = _placements(c, x, ports, ps)
        if not placed:
            return []
        slots, shapes = placed[0]
    else:  # a connection broken upstream (its shape unknown): the connections keep their order
        slots, shapes = list(range(len(ps))), [None] * len(ps)
    free = [i for i in range(n) if i not in slots]
    data = [i for i in free if ports[i] not in _MADE_PORTS]
    if not data:
        return []  # only inputs training fills itself are free: a new Input each (the fix-up's)
    made: dict[int, list[int]] = {}
    for i in free:
        if i not in data:
            sh = next((s for s in _port_tries(c, x, i) if _takes(node, i, s)), None)
            if sh is None:
                return []
            made[i] = [int(d) for d in sh]
    base: list = [None] * n
    source = [""] * n
    for i, p, sh in zip(slots, ps, shapes):
        base[i], source[i] = sh, p
    for i, sh in made.items():
        base[i] = tuple(sh)

    def builds(fills: dict[int, tuple]) -> bool:
        full = [fills.get(i, base[i]) for i in range(n)]
        if any(s is None for s in full):
            return True  # each input takes what it gets; the whole layer is tried once the one before it works
        try:
            node.out_shape_ports(full)
            return True
        except (GraphError, ValueError, TypeError, IndexError, ZeroDivisionError):
            return False

    def fix(fills: dict[int, tuple[str, list[dict], str]]) -> dict:
        """One fix: each data input's source, the edits that bring it and their words; the made ones, a new Input."""
        ops: list[dict] = []
        names: list[str] = []
        src = list(source)
        taken: set[str] = set()
        for i in free:
            if i in made:
                nid = c.new_id("Input", taken)
                taken.add(nid)
                ops += [fx.op_add_node(nid, "Input", {"shape": made[i], "name": ports[i]}, near=x), fx.op_add_edge(nid, x)]
                names.append(tr("a new Input for “{port}” ({shape})", port=ports[i], shape=fmt(made[i])))
                src[i] = nid
            else:
                src[i], more, words = fills[i]
                ops += more
                names.append(words)
        more, words = _reordered(x, ports, ps, slots, src)
        return fx.fix(tr("Connect ") + ", ".join(names) + words, *ops, *more)

    out: list[dict] = []
    # 1) a layer nearby (not after this one, not connected to it yet): its output through a converter on the connection
    below = c.descendants(x) | {x}
    near = [s for s in _near(c, x) if s not in below and s not in ps and s in c.plan.out_shapes
            and c.type(s) != "Output" and (c.succs(s) or not c.is_source(s))]
    # (its output in use, converter's place, nearness, source) for the first input: a branch whose output goes
    # nowhere comes first — its data waits for a use (the author's graph, 21.12: an MLP beside the attention)
    ranked: list[tuple[bool, int, int, str]] = []
    for k, s in enumerate(near):
        f = _feed(node, data[0], c.plan.out_shapes[s])
        if f is not None:
            ranked.append((bool(c.succs(s)), f[0], k, s))
    ranked.sort(key=lambda t: t[:3])
    shown: list[tuple] = []  # the shapes of the sources already offered (a ReLU after a Linear brings the same)
    for *_, s0 in ranked:
        if len(shown) >= 2:
            break
        if tuple(c.plan.out_shapes[s0]) in shown:
            continue
        fills: dict[int, tuple] = {}
        words: dict[int, tuple[str, list[dict], str]] = {}
        used: set[str] = set()
        for i in data:
            pick = None
            for s in ([s0] if i == data[0] else [t[3] for t in ranked] + [t for t in near if t not in {r[3] for r in ranked}]):
                if s in used:
                    continue
                f = _feed(node, i, c.plan.out_shapes[s])
                if f is not None:
                    pick = (s, f)
                    break
            if pick is None:
                break
            s, (_, kind, params, sh) = pick
            used.add(s)
            fills[i] = sh
            edits = [fx.op_add_edge(s, x)] + ([fx.op_set_transform(s, x, kind, params)] if kind != "none" else [])
            said = (tr("“{src}” as “{port}”", src=s, port=ports[i]) if kind == "none" else
                    tr("“{src}” as “{port}” through “{label}” ({shape})", src=s, port=ports[i],
                       label=tr(TRANSFORMS[kind].label), shape=fmt(list(sh))))
            words[i] = (s, edits, said)
        if len(words) != len(data) or not builds(fills):
            continue
        shown.append(tuple(c.plan.out_shapes[s0]))
        out.append(fix(words))
    # 2) the data its first input gets, through a converter and a new Linear (a learned projection) — for the inputs
    # after the first (the layer's own data is not made of a condition)
    m = source[0] if 0 in slots else ""
    fills, words = {}, {}
    taken: set[str] = set()
    for i in data if m in c.plan.out_shapes and data[0] > 0 else []:
        f = _feed(node, i, c.plan.out_shapes[m])
        if f is None or len(f[3]) > 2:
            break  # no picture through a Linear: its last axis is the picture's width
        _, kind, params, sh = f
        conv = c.new_id("Linear", taken)
        taken.add(conv)
        lin = {"out_features": int(sh[-1])} | ({"per_token": True} if len(sh) > 1 else {})
        edits = ([fx.op_add_node(conv, "Linear", lin, near=x), fx.op_add_edge(m, conv)]
                 + ([fx.op_set_transform(m, conv, kind, params)] if kind != "none" else []) + [fx.op_add_edge(conv, x)])
        said = (tr("“{src}” as “{port}” too, through a new Linear ({shape})", src=m, port=ports[i], shape=fmt(list(sh)))
                if kind == "none" else
                tr("“{src}” as “{port}” too, through “{label}” and a new Linear ({shape})", src=m, port=ports[i],
                   label=tr(TRANSFORMS[kind].label), shape=fmt(list(sh))))
        fills[i] = sh
        words[i] = (conv, edits, said)
    if words and len(words) == len(data) and builds(fills):
        out.append(fix(words))
    return out


def _fix_ports(exc, c: _Ctx) -> list[dict]:
    x = exc.node_id
    if not x or x not in c.by_id:
        return []
    ports = list(exc.facts.get("ports") or [])
    ps = c.preds(x)
    if not ports:
        return []
    if len(ps) > len(ports):
        extra = ps[len(ports):]
        return [fx.fix((tr("Remove the extra connections from ") if len(extra) > 1 else tr("Remove the extra connection from ")) + ", ".join(f"“{e}”" for e in extra), *[fx.op_remove_edge(e, x) for e in extra])]
    # 36.3: the network's own data first (an Input of yours that fits, then other layers' outputs and the first
    # input's data through converters); new Inputs only for what training fills, or when nothing else fits
    fed = _fed(c, x, ports, ps)
    if fed:
        return _ports_fitted(c, x, ports, ps, new_inputs=False) + fed
    fitted = _ports_fitted(c, x, ports, ps)
    if fitted:
        return fitted
    below = c.descendants(x) | {x}
    loose = [i for i in c.inputs() if not c.succs(i) and i not in below]
    ops: list[dict] = []
    names: list[str] = []
    taken: set[str] = set()
    for k, port in enumerate(ports[len(ps):]):
        if loose:
            src = loose.pop(0)
            ops.append(fx.op_add_edge(src, x))
            names.append(tr("“{src}” as “{port}”", src=src, port=port))
            continue
        shape = _port_shape(c, x, len(ps) + k)
        if shape is None:
            return []
        nid = c.new_id("Input", taken)
        taken.add(nid)
        ops += [fx.op_add_node(nid, "Input", {"shape": shape, "name": port}, near=x), fx.op_add_edge(nid, x)]
        names.append(tr("a new Input for “{port}” ({shape})", port=port, shape=fmt(shape)))
    return [fx.fix(tr("Connect ") + ", ".join(names), *ops)] if ops else []


def _preset_text(params: dict) -> str:
    if not params:
        return ""
    if "shape" in params:
        return fmt(params["shape"])
    if "channels" in params:
        return f"{params['channels']}×{params['height']}×{params['width']}"
    return ", ".join(f"{k} {v}" for k, v in params.items())


def _set_transform_fix(s: str, t: str, kind: str, label: str, params: dict) -> dict:
    extra = _preset_text(params)
    return fx.fix(tr("Set the connection {s} → {t} to “{label}”", s=s, t=t, label=label) + (f" ({extra})" if extra else ""),
                  fx.op_set_transform(s, t, kind, params))


def _edge_options(c: _Ctx, s: str, t: str, limit: int = 3) -> list[dict]:
    """The connection inspector's transforms that make ``s -> t`` fit."""
    try:
        opts = connection_options(c.spec, s, t)
    except Exception:  # noqa: BLE001 - a fixer never breaks the diagnosis
        return []
    out = []
    for o in opts.options:
        if not o.fits or o.transform == opts.current:
            continue
        params = dict(o.presets[0]) if o.presets else {}
        if o.transform == "project" and opts.in_shape and params.get("shape") and projection_params(
                tuple(opts.in_shape), tuple(params["shape"])) > MAX_AUTO_PARAMS:
            continue  # a learnable projection the size of a model is no fix
        out.append(_set_transform_fix(s, t, o.transform, o.label, params))
    return out[:limit]


#: 27.12 — the transforms that lay the same numbers out another way: no weights, nothing dropped
_REFOLDS = ("to_image", "image_to_sequence", "to_sequence")


def _refold_above(c: _Ctx, x: str, links: int = 3) -> list[dict]:
    """27.12 (the author: a converter between the layers, and several ways out) — the size that does not fit ``x`` was
    often set further up, by a connection that folded the numbers: a 32×96 sequence read as a 1×32×96 picture gives
    2×6 patches, and no patch size makes them a square. Going up through single-input layers, the nearest such
    connection, with the first other way to fold the same numbers after which ``x`` works."""
    cur = x
    for above in range(links + 1):
        ps = c.preds(cur)
        if c.plan is None or cur not in c.plan.nodes or len(ps) != 1 or c.plan.nodes[cur].input_ports():
            return []
        r = c.plan.edges.get((ps[0], cur))
        if above and r is not None and r.transform.kind in _REFOLDS:  # (its own connection: _edge_options)
            now = r.transform.resolved_params(r.in_shape)
            for params in type(r.transform).presets(r.in_shape):
                if params == now:
                    continue
                f = _set_transform_fix(ps[0], cur, r.transform.kind, tr(r.transform.label), dict(params))
                try:
                    if plan_graph(fx.apply_fix(c.spec, f), tolerant=True).out_shapes.get(x) is not None:
                        return [f]
                except (GraphError, ValueError, TypeError):
                    continue
        cur = ps[0]
    return []


def _patch_source(c: _Ctx, x: str) -> tuple[str, int, int, bool] | None:
    """27.12 — the Patch embedding whose tokens reach ``x`` one for one: its id, its rows and columns of patches, and
    whether it puts a class token in front. None when a layer on the way changes how many there are."""
    cur, count = x, None
    while c.plan is not None and cur in c.plan.nodes and not c.plan.nodes[cur].is_merge and c.preds(cur):
        cur = c.preds(cur)[0]  # a several-input layer's tokens come first
        shape = c.shape(cur)
        if shape is None or len(shape) != 2 or count not in (None, shape[0]):
            return None
        count = shape[0]
        if c.type(cur) == "PatchEmbed":
            node, picture = c.plan.nodes[cur], c.plan.node_in[cur]
            patch = int(node.p("patch_size", 16))
            return cur, picture[1] // patch, picture[2] // patch, bool(node.p("cls_token", False))
    return None


def _rectangle(n: int) -> tuple[int, int] | None:
    """27.12 — the most square rectangle ``n`` patches make: 12 -> 3×4. None when they only make a strip."""
    rows = next((r for r in range(isqrt(n), 1, -1) if n % r == 0), 1)
    return (rows, n // rows) if rows > 1 else None


def _fix_patches(c: _Ctx, x: str) -> tuple[list[dict], list[dict]]:
    """27.12 — an Unpatchify that cannot put its tokens together: the fixes to offer first, and those to offer last."""
    if c.plan is None or c.type(x) != "Unpatchify" or len(c.preds(x)) != 1:
        return [], []
    before = c.preds(x)[0]
    got = c.shape(before)
    if got is None or len(got) not in (2, 3):
        return [], []
    node = c.plan.nodes[x]
    patch = int(node.p("patch_size", 2))
    want = patch * patch * int(node.p("channels", 4))
    try:
        given = int(node.p("rows", 0) or 0)
    except (TypeError, ValueError):  # not a number: told once the tokens fit
        given = 0
    if len(got) == 3:  # a whole picture: cut it into patches first
        if got[1] % patch or got[2] % patch:
            return [], []
        cut = c.new_id("PatchEmbed")
        rows = got[1] // patch if got[1] != got[2] else 0
        return [fx.fix(tr("Insert a PatchEmbed between “{s}” and “{x}”: it cuts the picture into {p}×{p} patches", s=before, x=x, p=patch),
                       fx.op_insert_node(before, x, cut, "PatchEmbed", {"patch_size": patch, "dim": want, "position": "none"}),
                       *([fx.op_set_param(x, "rows", rows)] if rows != given else []))], []
    source = _patch_source(c, x)
    if got[1] != want:  # the tokens hold another number of numbers: the layer before it can make them so
        also, tail = [], ""
        whole = got[0] % given == 0 if given else isqrt(got[0]) ** 2 == got[0]
        lie = _rectangle(got[0]) if source is None else None if source[3] else (source[1], source[2])
        if not whole and lie is not None:  # and there are not as many as it takes: both at once
            also = [fx.op_set_param(x, "rows", lie[0])]
            tail = tr(", and put the patches together as {rows}×{columns}", rows=lie[0], columns=lie[1])
        first, last = [], []
        width = {"PatchEmbed": "dim", "Linear": "out_features"}.get(c.type(before))
        if width is not None:
            first.append(fx.fix(tr("Make the tokens of “{p}” {d} numbers long", p=before, d=want) + tail,
                                fx.op_set_param(before, width, want), *also))
        if got[1] % (patch * patch) == 0:
            value = got[1] // (patch * patch)
            last.append(fx.fix(tr("Set “{label}” to {value}", label=tr("Image channels"), value=value) + tail,
                               fx.op_set_param(x, "channels", value), *also))
        return first, last
    others = fx.divisor_fixes(node, "rows", got[0], given, ("patch", N_(" a row"))) if given else []
    if source is None:
        lie = None if given else _rectangle(got[0])
        return others + ([fx.fix(tr("Put the patches together as {rows}×{columns}", rows=lie[0], columns=lie[1]),
                                 fx.op_set_param(x, "rows", lie[0]))] if lie else []), []
    cut, rows, columns, class_token = source
    ops = [fx.op_set_param(cut, "cls_token", False)] if class_token else []
    if rows != columns:
        ops.append(fx.op_set_param(x, "rows", rows))
        label = (tr("Leave out the class token of “{p}” and put the patches together as {rows}×{columns}, the way it cut them",
                    p=cut, rows=rows, columns=columns) if class_token
                 else tr("Put the patches together as {rows}×{columns}, the way “{p}” cut them", p=cut, rows=rows, columns=columns))
    else:
        ops += [fx.op_set_param(x, "rows", 0)] if given else []
        label = (tr("Leave out the class token of “{p}”", p=cut) if class_token
                 else tr("Set “{label}” to {value}", label=tr("Rows of patches"), value=0))
    return ([fx.fix(label, *ops)] if ops else []) + others, []


#: Stage 39 — what a layer's output usually is, in the words of the inputs it goes to
_SENDS = {
    "AddNoise": ("noisy", "latent"),
    "VAEEncoder": ("clean", "latent"),
    "UNet2D": ("predicted", "noise"),
    "TimestepEmbedding": ("condition",),
    "TriplaneTokens": ("triplane",),
    "TriplaneTransformer": ("triplane",),
    "TriplaneUpsample": ("triplane",),
}


def _words(text: str) -> set[str]:
    return {w for w in re.split(r"[^0-9a-zа-яё]+", text.lower()) if w}


def _looks_like(c: _Ctx, src: str, port: str) -> bool:
    """Stage 39 — does what ``src`` sends look like the input ``port``: its id (an Input: or its name) says so —
    a word of the port, the start of one, or one with an ending — or its layer's output usually goes there
    (Add noise: the noisy latent; a U-Net: the predicted noise; a Timestep embedding: the condition…)."""
    want = _words(port)
    node = c.by_id.get(src)
    said = _words(src) | (_words(str(node.params.get("name") or "")) if node is not None and node.type == "Input" else set())
    for w in said:
        for p in want:
            if w == p or (len(w) >= 4 and p.startswith(w)) or (len(p) >= 4 and w.startswith(p)):
                return True
    return node is not None and bool(want & set(_SENDS.get(node.type, ())))


def _port_orders(c: _Ctx, x: str) -> list[tuple[int, int, tuple]]:
    """Stage 39 — every order of a several-input layer's connections that fits (each connection keeps its own
    transform), best first: the most inputs that look like their port, then the most connections left where they are."""
    if c.plan is None or x not in c.plan.nodes:
        return []
    node = c.plan.nodes[x]
    ports = node.input_ports()
    ps = c.preds(x)
    if not ports or len(ps) != len(ports) or len(ps) > 4 or any(p not in c.plan.out_shapes for p in ps):
        return []
    from .builder import PortTarget

    settings = edge_settings_map(c.spec)
    out = []
    for order in permutations(ps):
        try:
            shapes = [resolve_single(*settings.get((p, x), (AUTO, {})), c.plan.out_shapes[p], PortTarget(node, i), (p, x)).out_shape
                      for i, p in enumerate(order)]
            node.out_shape_ports(shapes)
        except (GraphError, ValueError, TypeError, IndexError):
            continue
        out.append((sum(_looks_like(c, p, port) for p, port in zip(order, ports)), sum(a == b for a, b in zip(order, ps)), order))
    return sorted(out, key=lambda t: (-t[0], -t[1]))


def _reorder_fix(c: _Ctx, x: str, order) -> dict:
    ports = c.plan.nodes[x].input_ports()
    return fx.fix(tr("Reconnect its inputs in this order: ") + _order_text(order, ports), fx.op_reorder_inputs(x, list(order)))


def _order_text(order, ports) -> str:
    return " → ".join(tr("{p} as “{port}”", p=p, port=port) for p, port in zip(order, ports))


def _fix_port_order(c: _Ctx, x: str) -> list[dict]:
    """A several-input layer whose inputs fit in another order: reconnect them so — the order whose inputs look most
    like their ports (Stage 39); when two orders look alike, both, to choose from."""
    orders = [t for t in _port_orders(c, x) if list(t[2]) != c.preds(x)]
    picks = orders[:1] + [t for t in orders[1:2] if t[0] == orders[0][0]]
    return [_reorder_fix(c, x, order) for _m, _k, order in picks]


def _fix_shape(exc, c: _Ctx) -> list[dict]:
    """wrong_rank / wrong_shape / pinned_transform / no_auto_transform / transform_param."""
    out: list[dict] = []
    x = exc.node_id
    if x and exc.inner is None:
        out += _fix_port_order(c, x)
    single = (x is not None and exc.inner is None and c.plan is not None and x in c.plan.nodes
              and len(c.preds(x)) == 1 and not c.plan.nodes[x].input_ports())
    if exc.edge:
        first, last = _fix_patches(c, x) if single and exc.code == "no_auto_transform" else ([], [])
        out += first + _edge_options(c, exc.edge[0], exc.edge[1]) + last
    elif single:
        own = _edge_options(c, c.preds(x)[0], x)
        first, last = _fix_patches(c, x) if exc.code == "wrong_shape" else ([], [])
        above = _refold_above(c, x) if exc.code == "wrong_shape" else []
        learned = [f for f in own if any(o.get("transform") == "project" for o in f["ops"])]  # adds weights: after the rest
        out += first + [f for f in own if f not in learned] + above + learned + last
    if exc.inner is not None and exc.code == "wrong_rank":
        i = exc.inner
        out.append(fx.fix(tr("Insert a Flatten inside the block, before layer {v}", v=i + 1), fx.op_add_inner(x, "Flatten", {}, i)))
    return out


def _fix_merge_shapes(exc, c: _Ctx) -> list[dict]:
    m = exc.node_id
    ps = c.preds(m)
    shapes = {p: c.shape(p) for p in ps}
    out: list[dict] = []
    if c.type(m) == "Add" and len(ps) >= 2 and all(shapes.values()):
        ref = shapes[ps[0]]
        for p in ps[1:]:
            if tuple(shapes[p]) == tuple(ref):
                continue
            if prod(shapes[p]) == prod(ref):
                out.append(fx.fix(tr("Reshape “{p}” to {ref} on its way into “{m}”", p=p, ref=fmt(ref), m=m),
                                  fx.op_set_transform(p, m, "reshape", {"shape": list(ref)})))
            elif projection_params(tuple(shapes[p]), tuple(ref)) <= MAX_AUTO_PARAMS:
                out.append(fx.fix(tr("Project “{p}” to {ref} on its way into “{m}” (learns a Linear)", p=p, ref=fmt(ref), m=m),
                                  fx.op_set_transform(p, m, "project", {"shape": list(ref)})))
        # sums need equal shapes; side by side, anything goes
        cid = c.new_id("Concat")
        ops = [fx.op_add_node(cid, "Concat", {}, near=m)] + [fx.op_add_edge(p, cid) for p in ps]
        ops += [fx.op_add_edge(cid, s) for s in c.succs(m)] + [fx.op_remove_node(m)]
        out.append(fx.fix(tr("Use a Concat instead of “{m}” (put the branches side by side)", m=m), *ops))
    for p in ps:
        out += [f for f in _edge_options(c, p, m, limit=2) if not _too_big_projection(f, shapes.get(p))][:1]
    return out


def _too_big_projection(f: dict, shape) -> bool:
    """A learnable projection the size of a model is no fix."""
    for o in f["ops"]:
        if o.get("op") == "set_transform" and o.get("transform") == "project" and shape:
            target = tuple((o.get("params") or {}).get("shape") or ())
            if target and projection_params(tuple(shape), target) > MAX_AUTO_PARAMS:
                return True
    return False


def _fix_too_small(exc, c: _Ctx) -> list[dict]:
    x = exc.node_id
    if not x or exc.inner is not None or len(c.preds(x)) != 1 or not c.succs(x):
        return []
    return [fx.fix(tr("Delete “{x}” (connect straight through)", x=x), fx.op_remove_node(x, bridge=True))]


def _fix_output_not_classes(exc, c: _Ctx) -> list[dict]:
    out_id = c.output_node()
    ps = c.preds(out_id) if out_id else []
    if not ps:
        return []
    k = get_dataset(c.spec.train.dataset).fixed_classes or 10
    fid = c.new_id("Flatten")
    lid = c.new_id("Linear", {fid})
    return [fx.fix(tr("End with a Flatten and a Linear of {k} outputs", k=k),
                   fx.op_insert_node(ps[0], out_id, fid, "Flatten"),
                   fx.op_insert_node(fid, out_id, lid, "Linear", {"out_features": k}))]


def _fix_reset(exc, c: _Ctx) -> list[dict]:
    """The last resort for a setting gone wrong: the layer's default settings."""
    x = exc.node_id
    if not x or exc.inner is not None or x not in c.by_id:
        return []
    current = c.params(x)
    # Stage 32: a name is yours, not a setting (a block's, an input's): resetting the settings keeps it
    ops = [fx.op_set_param(x, k, v) for k, v in c.defaults(x).items() if k != "name" and current.get(k) != v]
    return [fx.fix(tr("Reset “{x}” to its default settings", x=x), *ops)] if ops else []


def _fix_block_empty(exc, c: _Ctx) -> list[dict]:
    b = exc.node_id
    ps = c.preds(b)
    shape = c.shape(ps[0]) if ps else None
    rank = len(shape) if shape else 1
    if rank == 3:
        layers = [("Conv2d", {"out_channels": int(shape[0]), "kernel_size": 3, "padding": 1}), ("ReLU", {})]
    elif rank == 2:
        layers = [("LayerNorm", {}), ("GELU", {})]
    else:
        layers = [("Linear", {"out_features": int(shape[0]) if shape else 64}), ("ReLU", {})]
    out = [fx.fix(tr("Put {v} inside the block", v=' + '.join(t for t, _ in layers)),
                  *[fx.op_add_inner(b, t, p) for t, p in layers])]
    if len(ps) == 1:
        out.append(fx.fix(tr("Delete the block “{b}” (connect straight through)", b=b), fx.op_remove_node(b, bridge=True)))
    return out


def _single_input(c: _Ctx) -> str | None:
    ins = c.inputs()
    return ins[0] if len(ins) == 1 else None


def _fix_dataset_shape(exc, c: _Ctx) -> list[dict]:
    want, inp = exc.facts.get("want"), _single_input(c)
    out = []
    if want and inp:
        out.append(fx.set_param(inp, "shape", list(want),
                                tr("Set the Input to {want}, as {v} needs", want=fmt(want), v=exc.facts.get('dataset', 'the data'))))
    out.append(fx.set_train("dataset", "blobs", tr("Use Gaussian blobs instead (they fit any shape)")))
    return out


def _fix_dataset_classes(exc, c: _Ctx) -> list[dict]:
    k = int(exc.facts.get("classes") or 10)
    return c.width_fixes(k, tr("one per class"))


def _fix_needs_tokens(exc, c: _Ctx) -> list[dict]:
    return [fx.ui("open_library", tr("Take a language model from the library")),
            fx.set_train("dataset", "blobs", tr("Use Gaussian blobs instead (they fit this network)"))]


def _fix_tokens_short(exc, c: _Ctx) -> list[dict]:
    inp = _single_input(c)
    return [fx.set_param(inp, "shape", [16], tr("Make the Input 16 tokens long"))] if inp else []


def _fix_text_short(exc, c: _Ctx) -> list[dict]:
    inp = _single_input(c)
    chars = int(exc.facts.get("chars") or 0)
    length = max(3, chars // 8 - 1)
    if inp and length < int(exc.facts.get("length") or 0):
        return [fx.set_param(inp, "shape", [length], tr("Make the Input {length} characters long", length=length))]
    return []


def _fix_row_length(exc, c: _Ctx) -> list[dict]:
    rf, inp = exc.facts.get("row_features"), _single_input(c)
    if not (rf and inp):
        return []
    window = exc.facts.get("window")  # Stage 30: a window of candles, [lookback, features]
    if window:
        lookback, k = (int(v) for v in window)
        return [fx.set_param(inp, "shape", [int(rf)], tr("Set the Input to {rf}: {lookback} candles × {k} features in one row", rf=rf, lookback=lookback, k=k)),
                fx.set_param(inp, "shape", [lookback, k], tr("Set the Input to [{lookback}, {k}]: a sequence of candles", lookback=lookback, k=k))]
    return [fx.set_param(inp, "shape", [int(rf)], tr("Set the Input to {rf} features, as your rows have", rf=rf))]


def _fix_label_range(exc, c: _Ctx) -> list[dict]:
    need = int(exc.facts.get("needed") or 0)
    return c.width_fixes(need, tr("one per class in your rows")) if need else []


def _fix_regression_output(exc, c: _Ctx) -> list[dict]:
    """Stage 28 — a number to predict: the last layer gives one value."""
    found = c.width_layer()
    if found is None:
        return []
    nid, param = found
    return [fx.set_param(nid, param, 1, tr("Give “{nid}” one output: one number per row", nid=nid))]


def _fix_unknown_dataset(exc, c: _Ctx) -> list[dict]:
    return [fx.set_train("dataset", "blobs", tr("Use Gaussian blobs"))]


def _fix_every_position(exc, c: _Ctx) -> list[dict]:
    out_id = c.output_node()
    out = [fx.set_param(out_id, "per_token", False, tr("Switch the Output's “Every position” off"))] if out_id else []
    return out + [fx.set_train("dataset", "text", tr("Train on Your text instead"))]


def _fix_class_rows(exc, c: _Ctx) -> list[dict]:
    k = int(exc.facts.get("classes") or 0)
    inp = exc.facts.get("input")
    emb = next((d for s, d in c.spec.edges if s == inp and c.type(d) == "Embedding"), None)
    if not emb or not k:
        return []
    return [fx.set_param(emb, "num_embeddings", k + 1, tr("Give “{emb}” {v} rows (one per class, plus “no class”)", emb=emb, v=k + 1))]


def _fix_task(exc, c: _Ctx) -> list[dict]:
    out_id = c.output_node()
    if not out_id:
        return []
    if exc.code == "task_needs_any_shape":
        return [fx.set_param(out_id, "any_shape", True, tr("Switch the Output's “Any shape” on"))]
    return [fx.set_param(out_id, "any_shape", False, tr("Switch the Output's “Any shape” off (classify)"))]


def _fix_few_rows(exc, c: _Ctx) -> list[dict]:
    n = min(100_000, max(int(c.spec.train.samples) * 2, 1024))
    return [fx.set_train("samples", n, tr("Use {n:,} rows", n=n))]


def _fix_weights_mismatch(exc, c: _Ctx) -> list[dict]:
    ops = []
    for name, in_file, here in exc.facts.get("sizes") or []:
        node, _, what = str(name).rpartition(".")
        t = c.type(node)
        if what != "weight" or len(in_file) != len(here):
            continue
        if t == "Linear" and len(in_file) == 2 and in_file[1] == here[1]:
            ops.append(fx.op_set_param(node, "out_features", int(in_file[0])))
        elif t == "Conv2d" and len(in_file) == 4 and in_file[1:] == here[1:]:
            ops.append(fx.op_set_param(node, "out_channels", int(in_file[0])))
    return [fx.fix(tr("Set the layers back to the sizes in the file"), *ops)] if ops else []


def _fix_predict_clean(exc, c: _Ctx) -> list[dict]:
    """Stage 39 — a PredictClean before the Output of a network that learns by diffusion: take it out and put
    its predicted noise in its place (the input that looks most like it, should two be swapped), with the
    transform that connection had."""
    x = exc.node_id
    ps = c.preds(x) if x and x in c.by_id else []
    if len(ps) != 3 or len(set(ps)) != 3:
        return []
    orders = _port_orders(c, x)
    noisy, noise, step = orders[0][2] if orders else ps
    settings = edge_settings_map(c.spec)
    carry = [fx.op_set_transform(noise, d, *settings[(noise, x)]) for d in c.succs(x)
             if (noise, x) in settings and settings[(noise, x)][0] != AUTO and (x, d) not in settings]
    return [fx.fix(tr("Remove “{id}” and connect “{src}” in its place", id=x, src=noise),
                   fx.op_remove_edge(noisy, x), fx.op_remove_edge(step, x), fx.op_remove_node(x, bridge=True), *carry)]


_FIXERS = {
    "no_input": _fix_no_input,
    "several_outputs": _fix_several_outputs,
    "no_connection": _fix_no_connection,
    "too_many_inputs": _fix_too_many_inputs,
    "merge_needs_two": _fix_merge_needs_two,
    "ports_count": _fix_ports,
    "block_needs_input": _fix_ports,
    "wrong_rank": _fix_shape,
    "wrong_shape": _fix_shape,
    "pinned_transform": _fix_shape,
    "no_auto_transform": _fix_shape,
    "transform_param": _fix_shape,
    "merge_shapes": _fix_merge_shapes,
    "too_small": _fix_too_small,
    "output_not_classes": _fix_output_not_classes,
    "not_divisible": _fix_reset,
    "param_range": _fix_reset,
    "param_choice": _fix_reset,
    "param_list": _fix_reset,
    "settings_conflict": _fix_reset,
    "block_empty": _fix_block_empty,
    "dataset_shape": _fix_dataset_shape,
    "dataset_classes": _fix_dataset_classes,
    "dataset_needs_tokens": _fix_needs_tokens,
    "tokens_too_short": _fix_tokens_short,
    "text_too_short": _fix_text_short,
    "custom_row_length": _fix_row_length,
    "custom_label_range": _fix_label_range,
    "regression_output": _fix_regression_output,
    "unknown_dataset": _fix_unknown_dataset,
    "every_position": _fix_every_position,
    "class_rows": _fix_class_rows,
    "task_output_shape": _fix_task,
    "task_needs_any_shape": _fix_task,
    "task_any_shape_on": _fix_task,
    "task_predict_clean": _fix_predict_clean,
    "few_rows": _fix_few_rows,
    "weights_mismatch": _fix_weights_mismatch,
}


# --------------------------------------------------------------------------- #
# Checking a fix on a copy of the graph
# --------------------------------------------------------------------------- #
def _keys(spec: GraphSpec, deep: bool, data: bool) -> set[tuple]:
    """Every problem of ``spec``, as keys: the plan's, then (``deep``) the build's,
    then (``data``) what training on its data would say."""
    try:
        plan = plan_graph(spec, tolerant=True)
    except GraphError as exc:
        return {_key(exc)}
    keys = {_key(e) for e in plan.errors}
    if keys or not (deep or data):
        return keys
    try:
        _model, build = build_model(spec, meta=True)
    except GraphError as exc:
        return {_key(exc)}
    if data:
        keys |= {_key(e) for e in _data_errors(spec, build, _model.task_plan)}
    return keys


def _checked(problem: GraphError, fixes: list[dict], spec: GraphSpec | None, warning: bool = False) -> list[dict]:
    """The fixes that remove ``problem`` from a copy of the graph — those leaving no
    problem at all first; the editor-only ones (they cannot be tried here) last."""
    unique: list[dict] = []
    seen: set[str] = set()
    for f in fixes:
        sig = json.dumps(f.get("ops"), sort_keys=True, default=str)
        if f.get("ops") and sig not in seen:
            seen.add(sig)
            unique.append(f)
    if spec is None:
        return unique[:MAX_FIXES]
    deep = problem.code in _BUILD_CODES
    data = problem.code in _DATA_CODES
    key = _key(problem)
    ranked: list[tuple[int, int, dict]] = []
    for i, f in enumerate(unique):
        if any(o.get("op") == "ui" for o in f["ops"]):
            ranked.append((3, i, f))
            continue
        try:
            after = fx.apply_fix(spec, f)
        except (GraphError, ValueError, KeyError, IndexError, TypeError):
            continue  # it does not even apply to this graph
        try:
            if warning:
                left = _keys(after, deep=False, data=False)
                if left or key in {_key(w) for w in _lint(after)}:
                    continue
                ranked.append((0, i, f))
                continue
            left = _keys(after, deep=deep, data=data)
        except Exception:  # noqa: BLE001 - a fix that breaks the check is no fix
            continue
        if key in left:
            continue
        # 08.12: a fix after which this very layer still has a problem looks like no fix at all — it goes last,
        # and only shows (saying so) when nothing better does
        here = problem.node_id is not None and any(len(k) > 1 and k[1] == problem.node_id for k in left)
        ranked.append((0 if not left else 2 if here else 1, i, f))
    if any(r[0] < 2 for r in ranked):
        ranked = [r for r in ranked if r[0] != 2]
    else:
        ranked = [(r[0], r[1], {**r[2], "label": r[2]["label"] + tr(" — then this layer still has one problem to fix")})
                  if r[0] == 2 else r for r in ranked]
    ranked.sort(key=lambda r: (r[0], r[1]))
    return [f for _, _, f in ranked][:MAX_FIXES]


# --------------------------------------------------------------------------- #
# Problems in the editor's words
# --------------------------------------------------------------------------- #
def _terms(*texts: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for t in texts:
        for w in terms_in(t):
            if w in GLOSSARY:
                out[w] = tr(GLOSSARY[w])
    return out


def _problem(exc: Exception, spec: GraphSpec | None = None, plan=None, severity: str | None = None,
             check: bool = True) -> Problem:
    code = getattr(exc, "code", None) if isinstance(exc, GraphError) or hasattr(exc, "code") else None
    e = entry(code)
    fixes: list[dict] = list(getattr(exc, "fixes", None) or [])
    if isinstance(exc, GraphError) and spec is not None:
        c = _Ctx(spec, plan)
        fixer = _FIXERS.get(code or "")
        if fixer is not None:
            try:
                fixes += fixer(exc, c)
            except Exception:  # noqa: BLE001 - a fixer never breaks the diagnosis
                pass
        if not fixes and code in ("not_divisible", "param_range", "param_choice", "param_list", "settings_conflict"):
            fixes += _fix_reset(exc, c)
    fixes += [dict(f) for f in e.fixes]
    sev = severity or e.severity
    if check and isinstance(exc, GraphError):
        fixes = _checked(exc, fixes, spec, warning=sev == "warning")
    else:
        fixes = fixes[:MAX_FIXES]
    hint = getattr(exc, "hint", None)
    todo = hint or e.todo
    return Problem(
        code=e.code,
        severity=sev,
        category=e.category,
        title=tr(e.title),  # Stage 24: the catalogue's words in the request's language
        message=str(exc) if not isinstance(exc, KeyError) else str(exc.args[0] if exc.args else exc),
        why=tr(e.why),
        todo=tr(todo),
        terms=_terms(tr(e.why), tr(todo)),
        node_id=getattr(exc, "node_id", None),
        edge=list(exc.edge) if getattr(exc, "edge", None) else None,
        inner=getattr(exc, "inner", None),
        param=getattr(exc, "param", None),
        fixes=[FixInfo(label=tr(f["label"]), ops=f["ops"]) for f in fixes],
    )


def describe_error(exc: Exception, spec: GraphSpec | None = None) -> dict:
    """The ``error`` of a 422 response: the problem in plain words with its fixes
    (checked on ``spec`` when given), plus the Stage 14 keys (``message``,
    ``node_id``, ``edge``, ``hint``) as before."""
    plan = None
    if spec is not None:
        try:
            plan = plan_graph(spec, tolerant=True)
        except GraphError:
            plan = None
    out = _problem(exc, spec, plan).model_dump()
    out["hint"] = getattr(exc, "hint", None)
    return out


# --------------------------------------------------------------------------- #
# Would the data refuse this network?
# --------------------------------------------------------------------------- #
def _data_errors(spec: GraphSpec, build, task_plan) -> list[GraphError]:
    """What training on the chosen data would refuse — found without making a row."""
    t = spec.train
    try:
        d = get_dataset(t.dataset)
    except GraphError as exc:
        return [exc]
    task = task_plan.task if task_plan is not None else None
    if task is None or not build.trainable:
        return []
    errs: list[GraphError] = []
    if task in ("classification", "regression"):  # Stage 28: a number per row is checked the same way
        if len(build.inputs) != 1:
            return []
        inp = build.inputs[0]
        out_node = next((n for n in spec.nodes if n.type == "Output"), None)
        out_shape = next((s.out_shape for s in build.layers if out_node is not None and s.id == out_node.id), None)
        if not out_shape:
            return []
        per_token = bool(out_node.params.get("per_token", False)) if out_node is not None else False
        classes = int(out_shape[-1])
        try:
            check_dataset(t.dataset, tuple(inp.shape), classes, t)
        except GraphError as exc:
            if exc.code in ("dataset_shape", "tokens_too_short", "text_too_short", "custom_row_length"):
                exc.node_id = exc.node_id or inp.id
            elif exc.code in ("dataset_classes", "custom_label_range", "regression_output"):
                found = _Ctx(spec).width_layer()
                exc.node_id = exc.node_id or (found[0] if found else out_node.id if out_node else None)
            elif exc.code == "dataset_needs_tokens":
                exc.node_id = exc.node_id or inp.id
            errs.append(exc)
        if per_token and d.id != "text" and not errs:
            errs.append(GraphError(
                tr("the network scores every position, but this dataset gives one label per row: switch the Output's \"Every position\" off, or train on Your text"), code="every_position",
                node_id=out_node.id if out_node is not None else None))
        return errs
    # generative: the pictures come from the dataset, with its own classes
    shape = task_plan.in_shapes.get(task_plan.image_input) if task_plan.image_input else None
    if shape is None:
        return []
    try:
        check_dataset(t.dataset, tuple(shape), int(t.num_classes), t)
    except GraphError as exc:
        if exc.code in ("dataset_shape", "custom_row_length"):
            exc.node_id = exc.node_id or task_plan.image_input
        errs.append(exc)
    if task == "diffusion" and task_plan.class_input and d.fixed_classes and task_plan.class_rows < d.fixed_classes:
        k = d.fixed_classes
        emb = next((dd for s, dd in spec.edges if s == task_plan.class_input
                    and next((n.type for n in spec.nodes if n.id == dd), "") == "Embedding"), None)
        errs.append(GraphError(
            tr("the class embedding has {class_rows} rows, but the data has {k} classes: give it at least {k} (one more, {v}, lets it also draw without a class, which makes the pictures sharper)", class_rows=task_plan.class_rows, k=k, v=k + 1),
            code="class_rows", node_id=emb, facts={"classes": k, "input": task_plan.class_input}))
    return errs


# --------------------------------------------------------------------------- #
# Warnings: graphs that build, but are probably not what was meant
# --------------------------------------------------------------------------- #
def _lint(spec: GraphSpec, plan=None, build=None, task: str | None = None) -> list[GraphError]:
    c = _Ctx(spec, plan)
    out: list[GraphError] = []

    def warn(code, message, node=None, fixes=(), param=None, edge=None):
        out.append(GraphError(message, code=code, node_id=node, edge=edge, param=param, fixes=list(fixes)))

    # a very high dropout
    for n in spec.nodes:
        for param in ("p", "dropout"):
            if param == "p" and n.type != "Dropout":
                continue
            v = n.params.get(param)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.7 <= float(v) < 1.0 + 1e-9:
                warn("dropout_high", tr("“{id}” drops {v:.0%} of its numbers at every training step", id=n.id, v=float(v)), n.id,
                     [fx.set_param(n.id, param, 0.5 if param == "p" else 0.1),
                      fx.set_param(n.id, param, 0.2 if param == "p" else 0.0)], param)

    # Stage 31 — your activation: where it breaks, a dead one, explosive growth (Stage 32: under its slope of its own;
    # a layer with weights on random inputs)
    for n in spec.nodes:
        if n.type != "Formula":
            continue
        try:
            coeffs = read_coeffs(n.params.get("coeffs", FORMULA_COEFFS))
            weights = read_weights(n.params.get("weights", []), coeffs)
            tree, _used = parse_formula(n.params.get("formula", FORMULA_DEFAULT), coeffs, weights)
            grad = parse_grad(n.params.get("grad", ""), coeffs, tree)
            if is_elementwise(tree):
                found = formula_checks(tree, coeffs, grad)
            else:
                preds = c.preds(n.id)
                shape = c.shape(preds[0]) if len(preds) == 1 else None
                if not shape:
                    continue
                size = n.params.get("out", 0)
                in_dim = int(shape[-1])
                out_dim = int(size) if isinstance(size, int) and not isinstance(size, bool) and size > 0 else in_dim
                found = formula_probe(tree, coeffs, weights, in_dim, out_dim)
        except (FormulaError, KeyError, IndexError, ValueError, RuntimeError):
            continue  # told as an error by the build
        for code, message in check_messages(found):
            warn(code, f"“{n.id}”: " + message, n.id, [fx.ui("edit_formula", tr("Open the formula editor"))], "formula")

    # Stage 34 — a growing network: an output no gradient flows back through, and «grow first» longer than training
    learns_by_build = {s.id: (getattr(s, "num_params", 0) or 0) > 0 for s in (build.layers if build is not None else [])}

    def learns(nid: str) -> bool:
        if nid in learns_by_build:
            return learns_by_build[nid]
        cls = c.cls(nid)
        return cls is not None and getattr(cls, "category", "") in LEARNING_FAMILIES

    for n in spec.nodes:
        if n.type != "GrowingNet":
            continue
        output = str(n.params.get("output", "soft"))
        if output in OUTPUT_LABELS and output not in GRADIENT_OUTPUTS:
            before = sorted(a for a in c._walk(n.id, c.preds) if learns(a))
            if before:
                warn("growing_no_gradient",
                     tr("No gradient flows back through the output «{output}» of growing network “{id}”: the layers before it "
                        "({layers}) learn nothing from the loss", output=tr(OUTPUT_LABELS[output]), id=n.id,
                        layers=", ".join(f"“{b}”" for b in before[:3]) + ("…" if len(before) > 3 else "")),
                     n.id, [fx.set_param(n.id, "output", "soft", tr("Make its output a soft assignment")),
                            fx.set_param(n.id, "output", "prototype", tr("Give the winner's prototype (the gradient goes straight through)"))],
                     "output")
        grow = n.params.get("grow_epochs", 1)
        if str(n.params.get("schedule", "joint")) == "grow_first" and isinstance(grow, int) and not isinstance(grow, bool):
            epochs = int(spec.train.epochs)
            if grow >= epochs:
                warn("growing_order",
                     tr("Growing network “{id}” grows for its first {grow} epochs, and training has {epochs}: no epoch is left "
                        "for the gradient steps", id=n.id, grow=grow, epochs=epochs),
                     n.id, [fx.set_param(n.id, "grow_epochs", max(1, epochs // 3), tr("Give growth {n} of the {epochs} epochs", n=max(1, epochs // 3), epochs=epochs)),
                            fx.set_param(n.id, "schedule", "joint", tr("Grow and learn together"))],
                     "grow_epochs")

    out_id = c.output_node()
    classes = None
    if build is not None and out_id and task == "classification":
        shape = next((s.out_shape for s in build.layers if s.id == out_id), None)
        classes = int(shape[-1]) if shape else None

    # a narrow hidden Linear, smaller than the answer it must give
    if classes:
        last = c.width_layer()
        for n in spec.nodes:
            if n.type != "Linear" or (last and n.id == last[0]):
                continue
            width = n.params.get("out_features")
            if isinstance(width, int) and width < min(classes, 8) and any(
                    c.type(d) in ("Linear", "LMHead") for d in c.descendants(n.id)):
                warn("tiny_hidden", tr("“{id}” squeezes everything into {numbers}, fewer than the {classes} classes the network must tell apart", id=n.id, numbers=plural(width, "number"), classes=classes), n.id,
                     [fx.set_param(n.id, "out_features", 64), fx.set_param(n.id, "out_features", max(16, classes * 2))],
                     "out_features")

    # layers after the Output
    outs = [n.id for n in spec.nodes if n.type == "Output"]
    for o in outs:
        after = c.descendants(o)
        if not after:
            continue
        ps = c.preds(o)
        fixes = []
        if len(ps) == 1:
            ends = [d for d in after if not c.succs(d)]
            if len(ends) == 1:
                ops = []
                for f in c.succs(o):
                    ops += [fx.op_remove_edge(o, f), fx.op_add_edge(ps[0], f)]
                ops += [fx.op_remove_edge(ps[0], o), fx.op_add_edge(ends[0], o)]
                fixes.append(fx.fix(tr("Move the Output to the end (after “{ends}”)", ends=ends[0]), *ops))
        fixes.append(fx.fix(tr("Remove the {plural} after the Output", plural=_plural(len(after), 'node')),
                            *[fx.op_remove_node(d) for d in after]))
        warn("after_output", tr("the Output “{o}” is followed by {plural}: ", o=o, plural=_plural(len(after), 'more node')) + ", ".join(f"“{d}”" for d in sorted(after)), o, fixes)

    # branches that never reach the end (while the graph has errors, a cut-off branch is their consequence)
    if plan is not None and plan.output_id and not plan.errors:
        feeds = c.ancestors(plan.output_id) | {plan.output_id}
        loose = [n.id for n in spec.nodes if n.id not in feeds and not (outs and n.id in c.descendants(outs[0]))]
        if loose and len(loose) < len(spec.nodes):
            warn("unused_branch", tr("{plural} never reach the Output: ", plural=_plural(len(loose), 'node')) + ", ".join(f"“{n}”" for n in loose), loose[0],
                 [fx.fix((tr("Remove the unused node (") if len(loose) == 1 else tr("Remove the unused branch (")) + ", ".join(loose) + ")", *[fx.op_remove_node(n) for n in loose])])

    # Softmax right before the Output of a classifier
    if out_id and task == "classification":
        for p in c.preds(out_id):
            if c.type(p) == "Softmax" and len(c.preds(p)) == 1:
                warn("softmax_before_loss", tr("“{p}” turns the class scores into probabilities, and training does it again inside its loss", p=p), p, [fx.fix(tr("Remove “{p}”", p=p), fx.op_remove_node(p, bridge=True))])

    # two Linear layers in a row
    for s, d in spec.edges:
        if c.type(s) == "Linear" and c.type(d) == "Linear" and c.succs(s) == [d] and c.preds(d) == [s]:
            rid = c.new_id("ReLU")
            warn("linear_linear", tr("“{s}” feeds “{d}” directly: two Linear layers in a row act as one", s=s, d=d), d,
                 [fx.fix(tr("Insert a ReLU between “{s}” and “{d}”", s=s, d=d), fx.op_insert_node(s, d, rid, "ReLU"))], edge=(s, d))

    # no Output node
    if not outs and plan is not None and plan.output_id and not plan.errors:
        oid = c.new_id("Output")
        shape = c.shape(plan.output_id)
        params = {} if shape is not None and len(shape) == 1 else {"any_shape": True}
        warn("no_output_node", tr("the network ends at “{output_id}”, with no Output node", output_id=plan.output_id), plan.output_id,
             [fx.fix(tr("Add an Output after “{output_id}”", output_id=plan.output_id), fx.op_add_node(oid, "Output", params, near=plan.output_id),
                     fx.op_add_edge(plan.output_id, oid))])

    # Stage 39 — a mixture of experts that sends each token to one expert and renormalizes its weight
    for nid, index, experts in _one_expert_moes(spec):
        where = f"“{nid}”" if index is None else tr("the MoE in layer {n} of “{id}”", n=index + 1, id=nid)
        fixes = [(fx.set_param(nid, "norm_topk", False, tr("Turn renormalization off")) if index is None else
                  fx.set_inner_param(nid, index, "norm_topk", False, tr("Turn renormalization off")))]
        if experts >= 2:
            label = tr("Send each token to {experts}", experts=plural(2, "expert"))
            fixes.append(fx.set_param(nid, "top_k", 2, label) if index is None else fx.set_inner_param(nid, index, "top_k", 2, label))
        warn("moe_one_expert", tr("{where} sends each token to one expert and renormalizes its weight: the weight is then always the same, so the router learns nothing about which expert to choose", where=where),
             nid, fixes, "norm_topk" if index is None else None)
        out[-1].inner = index  # inside a Repeat block: that layer (Stage 21)

    # Stage 39 — a several-input layer whose inputs fit, but by their names and layers belong in another order
    if plan is not None and not plan.errors:
        for x in plan.order:
            orders = _port_orders(c, x) if plan.nodes.get(x) is not None and plan.nodes[x].input_ports() else []
            here = next((t for t in orders if list(t[2]) == c.preds(x)), None)
            if here is not None and orders[0][0] > here[0]:
                warn("ports_order", tr("the inputs of “{id}” seem to be in the wrong order: by their names and layers, {order}", id=x,
                                       order=_order_text(orders[0][2], plan.nodes[x].input_ports())), x, [_reorder_fix(c, x, orders[0][2])])

    # training settings
    t = spec.train
    opt = optimizer_by_id(t.optimizer)  # Stage 31 (addition): Adadelta and L-BFGS start at 1
    if t.lr > (0.1 if opt.lr < 0.1 else 10 * opt.lr) or t.lr < 1e-5:
        good = opt.lr
        warn("lr_extreme", tr("the learning rate is {lr:g}", lr=t.lr), None,
             [fx.set_train("lr", good, tr("Set the learning rate to {good:g}", good=good))])
    train_rows = _train_rows(int(t.samples), float(t.val_fraction), float(t.test_fraction))
    full = opt.family == "full"  # Rprop, L-BFGS: every step on the whole data
    if task is not None and not full and t.batch_size > train_rows > 0:
        good = max(1, min(64, train_rows))
        warn("batch_too_big", tr("the batch of {batch_size} is bigger than the {train_rows:,} training rows", batch_size=t.batch_size, train_rows=train_rows), None,
             [fx.set_train("batch_size", good, tr("Use batches of {good}", good=good))])
    # Stage 38: a batch bigger than the rows is just what they want (training takes all the rows); a smaller one is not
    if task is not None and full and 0 < t.batch_size < train_rows:
        fixes = [fx.set_train("batch_size", train_rows, tr("Use one batch of all {n:,} rows", n=train_rows))] if train_rows <= BATCH_MAX else []
        warn("full_batch_small", tr("{name} takes every step on the whole data, but the batch is {batch_size} of the {train_rows:,} training rows",
                                    name=tr(opt.name), batch_size=t.batch_size, train_rows=train_rows), None, fixes + [_to_adam()])
    if task is not None and needs_closure(t):
        dropping = _dropping(spec)
        if dropping:
            nodes = ", ".join(f"“{nid}”" for nid, _p in dropping)
            warn("lbfgs_dropout", tr("L-BFGS measures the loss several times per step, but the dropout in {nodes} switches off different numbers every time", nodes=nodes),
                 dropping[0][0], [fx.fix(tr("Turn the dropout off in {nodes}", nodes=nodes), *[fx.op_set_param(nid, p, 0.0) for nid, p in dropping]),
                                  _to_adam()])
    return out


#: the largest batch the backend takes (schema.TrainSpec)
BATCH_MAX = 4096


def _train_rows(n: int, val_fraction: float, test_fraction: float) -> int:
    """How many of ``n`` rows training keeps to learn on — as :func:`datasets.split_parts` counts its parts (the test part
    first, then validation from the rest; a class down to its last row may keep a few more)."""
    def share(fraction: float) -> int:
        return min(max(1, round(n * fraction)), n - 1) if n >= 2 and fraction > 0 else 0

    def held(m: int, want: int) -> int:
        return 0 if m < 2 or want <= 0 else min(want, m - 1)

    test = held(n, share(test_fraction))
    val = held(n - test, share(val_fraction))
    return n - test - val


def _to_adam() -> dict:
    """Stage 38: switch to Adam, with its own learning rate."""
    adam = optimizer_by_id("adam")
    return fx.fix(tr("Switch to Adam (learning rate {lr:g})", lr=adam.lr), fx.op_set_train("optimizer", "adam"), fx.op_set_train("lr", adam.lr))


def _one_expert_moes(spec: GraphSpec) -> list[tuple[str, int | None, int]]:
    """Stage 39 — the mixtures of experts, on the canvas or inside a Repeat block, that send each token to one expert
    and renormalize its weight: (the node, the layer's place in the block or None, how many experts)."""
    out = []
    for n in spec.nodes:
        if n.type == "MoE":
            layers = [(None, n.params)]
        elif n.type == "Repeat":
            layers = [(i, (l or {}).get("params") or {}) for i, l in enumerate(n.params.get("layers") or [])
                      if (l or {}).get("type") == "MoE"]
        else:
            continue
        for i, p in layers:
            k, e = p.get("top_k", 2), p.get("experts", 8)
            if isinstance(k, (int, float)) and not isinstance(k, bool) and k == 1 and p.get("norm_topk", True) is not False:
                out.append((n.id, i, int(e) if isinstance(e, (int, float)) and not isinstance(e, bool) else 8))
    return out


def _dropping(spec: GraphSpec) -> list[tuple[str, str]]:
    """The layers that drop numbers at random while training: a Dropout, or a layer whose own dropout is above 0."""
    out = []
    for n in spec.nodes:
        param = "p" if n.type == "Dropout" else "dropout"
        try:
            defs = {p.name: p.default for p in get_layer_cls(n.type).param_defs()}
        except KeyError:
            continue
        if param not in defs:
            continue
        v = n.params.get(param, defs[param])
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            out.append((n.id, param))
    return out


# --------------------------------------------------------------------------- #
# The editor's live check
# --------------------------------------------------------------------------- #
def diagnose(spec: GraphSpec) -> Diagnosis:
    """Every problem and warning of ``spec``, explained, with checked fixes — plus the
    build (shapes, parameter counts) when it builds, as ``POST /build`` gives it."""
    from .trainer import MAX_TRAIN_PARAMS, full_loss_error

    try:
        plan = plan_graph(spec, tolerant=True)
    except GraphError as exc:  # the wiring itself: two nodes alike, a dangling connection, a loop
        return Diagnosis(ok=False, problems=[_problem(exc, spec, None)])
    problems = [_problem(exc, spec, plan) for exc in plan.errors]
    shapes = {nid: [int(d) for d in sh] for nid, sh in plan.out_shapes.items() if sh is not None}
    build = None
    task_plan = None
    train_issue = None
    if not plan.errors:
        try:
            model, build = build_model(spec, meta=True, plan=plan)
            task_plan = model.task_plan
            build.task = task_plan.task
            build.runnable = build.total_params <= MAX_TRAIN_PARAMS
            build.train_note = task_plan.reason if build.runnable else None
            build.trainable = build.runnable and build.train_note is None
            build.max_train_params = MAX_TRAIN_PARAMS
        except GraphError as exc:
            problems.append(_problem(exc, spec, plan))
            build = None
    if build is not None:
        problems += [_problem(e, spec, plan) for e in _data_errors(spec, build, task_plan)]
        if build.train_note and task_plan is not None and task_plan.code:
            train_issue = _problem(GraphError(build.train_note, code=task_plan.code, node_id=task_plan.node), spec, plan)
        elif (build.trainable and task_plan is not None and task_plan.task in ("reconstruction", "diffusion")
              and needs_closure(spec.train)):  # Stage 31 (addition): L-BFGS cannot train a generative network
            train_issue = _problem(full_loss_error(), spec, plan)
    warnings = []
    if not any(p.code in _GLOBAL_CODES for p in problems):
        task = task_plan.task if task_plan is not None else None
        warnings = [_problem(w, spec, plan, severity="warning") for w in _lint(spec, plan, build, task)]
    edges = [] if build is not None else [s for s in (edge_summary(plan, a, b) for a, b in spec.edges) if s is not None]
    return Diagnosis(ok=not problems, problems=problems, warnings=warnings, build=build, train_issue=train_issue,
                     shapes=shapes, edges=edges)


def lint(spec: GraphSpec) -> list[Problem]:
    """The warnings alone (tests and tools)."""
    return diagnose(spec).warnings


def error_catalog() -> ErrorCatalog:
    """``GET /errors``: every code with its words and its always-applicable fixes."""
    entries = [
        CatalogEntryInfo(code=e.code, category=e.category, severity=e.severity, title=tr(e.title), why=tr(e.why),
                         todo=tr(e.todo), terms=terms_in(tr(e.why) + " " + tr(e.todo)),
                         fixes=[FixInfo(label=tr(f["label"]), ops=f["ops"]) for f in e.fixes])
        for e in CATALOG.values()
    ]
    return ErrorCatalog(entries=entries, glossary={k: tr(v) for k, v in GLOSSARY.items()},
                        categories={k: tr(v) for k, v in CATEGORIES.items()})


__all__ = ["diagnose", "describe_error", "error_catalog", "lint", "_UnknownNode"]
