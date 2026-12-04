"""Stage 31 — your own activation: f(x) written as a formula; Stage 32 — its own slope and weights.

A formula is read by a small parser of its own into a tree: numbers, ``x``, your coefficients,
the constants ``pi`` and ``e``, the operators ``+ - * / ^`` (``**`` too), the comparisons
``< <= > >=`` (1 where true, 0 where not), parentheses and an allow-list of functions. The tree
is checked — every name known, every function allowed and given its number of arguments, the
size bounded — and evaluated with torch operations, or written out as torch code for the export.
The text itself is never run: there is no eval and no exec, and anything outside the grammar —
an attribute, a string, a bracket, a name nobody declared — is an error at its place.

Stage 32 adds two things:

* **A slope of its own** (a surrogate gradient): a second formula s(x) that training uses in place
  of f'(x) — for a step, a threshold, a quantizer, a spike, whose true slope is zero almost
  everywhere. The forward pass still gives f(x); the backward pass multiplies the incoming
  gradient by s(x). The coefficients keep learning by the true slope of f.
* **Weights**: tensors the layer learns — a vector ``[n]`` or a matrix ``[n, m]``, each size a
  number, ``in`` (the input's features) or ``out`` (the layer's output size) — used with ``@``
  (a matrix times a vector of features: ``W @ x``) and the reductions ``mean sum var norm`` over the
  features. Such a formula mixes the features, so its shapes are checked: numbers combine element
  by element only when their sizes agree, and a matrix multiplies a vector of its width.

The editor reads the same grammar (``core/formula.ts``) to draw f(x), f'(x) and your slope as you
type, and to check the shapes; the cases the tests write (``formula-cases.json``) keep the two
readers in step.
"""

from __future__ import annotations

import keyword
import math
import re
from dataclasses import dataclass

from .i18n import N_, plural, tr
from .shapes import GraphError

#: the longest formula, the deepest nesting, the most coefficients and weights
MAX_FORMULA = 400
MAX_DEPTH = 40
MAX_COEFFS = 8
MAX_WEIGHTS = 6
#: a weight's sizes (each) and its numbers (all of them)
MAX_WEIGHT_SIZE = 4096
MAX_WEIGHT_NUMBERS = 1_000_000
#: where the checks (and the editor's plot) look at f: x from -10 to 10
CHECK_LO, CHECK_HI, CHECK_POINTS = -10.0, 10.0, 2001
#: |f'| below this counts as no gradient; this share of the range without one is a dead function
DEAD_GRAD, DEAD_SHARE = 1e-6, 0.9
#: |f| above this within the range is explosive growth
EXPLODES = 1e4

CONSTS = {"pi": math.pi, "e": math.e}
#: the allowed functions and how many arguments each takes
FUNCTIONS: dict[str, int] = {
    "exp": 1, "log": 1, "sqrt": 1, "abs": 1, "sin": 1, "cos": 1, "tan": 1, "tanh": 1, "sinh": 1, "cosh": 1,
    "atan": 1, "asinh": 1, "sigmoid": 1, "relu": 1, "softplus": 1, "erf": 1, "sign": 1, "step": 1,
    "mean": 1, "sum": 1, "var": 1, "norm": 1,
    "min": 2, "max": 2, "pow": 2,
    "clamp": 3, "where": 3,
}
#: Stage 32 — the functions over a vector of features (the last axis), each giving one number per example
REDUCTIONS = ("mean", "sum", "var", "norm")
#: Stage 32 — how a weight starts
INITS = ("normal", "zeros", "ones")
#: names a coefficient or a weight may not have: the input, the constants, the functions, Python's keywords and
#: the names the exported code uses
RESERVED = ({"x", "self", "torch", "nn", "math", "F"} | set(CONSTS) | set(FUNCTIONS)
            | set(keyword.kwlist) | set(getattr(keyword, "softkwlist", [])))
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,15}")
#: ASCII only, as the editor reads it (no Unicode digits or spaces): spaces, numbers, names, operators
_SPACE = " \t\r\n"
_TOKEN = re.compile(r"[ \t\r\n]*(?:(?P<num>(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)|(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
                    r"|(?P<op>\*\*|<=|>=|[-+*/^(),<>@]))")


class FormulaError(GraphError):
    """A formula that cannot be read or used, with the place (``pos``, from 0) where it goes wrong."""

    def __init__(self, message: str, code: str, pos: int | None = None, **kw):
        facts = dict(kw.pop("facts", {}) or {})
        if pos is not None:
            facts["pos"] = pos
        super().__init__(message, code=code, facts=facts, **kw)
        self.pos = pos


@dataclass(frozen=True)
class Coeff:
    """A coefficient of the formula: its value — fixed, or a starting point when it is learned —
    and the range it is kept in (None: no bound)."""

    name: str
    value: float
    trainable: bool = False
    min: float | None = None
    max: float | None = None

    def effective(self) -> float:
        v = self.value
        if self.min is not None:
            v = max(v, self.min)
        if self.max is not None:
            v = min(v, self.max)
        return v


@dataclass(frozen=True)
class Weight:
    """Stage 32 — a tensor the layer learns (or keeps fixed): a vector ``(n,)`` or a matrix ``(n, m)``,
    each size a number, ``"in"`` (the input's features) or ``"out"`` (the layer's output size), and how
    it starts: random (scaled by 1/√ of its last size), zeros or ones."""

    name: str
    shape: tuple
    init: str = "normal"
    trainable: bool = True

    def dims(self, in_dim: int, out_dim: int) -> tuple[int, ...]:
        return tuple(in_dim if d == "in" else out_dim if d == "out" else int(d) for d in self.shape)


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
def _tokens(text: str) -> list[tuple[str, str, int]]:
    out: list[tuple[str, str, int]] = []
    i = 0
    while i < len(text):
        if text[i:].strip(_SPACE) == "":
            break
        m = _TOKEN.match(text, i)
        if not m:
            j = i + len(text[i:]) - len(text[i:].lstrip(_SPACE))
            raise FormulaError(tr("«{c}» cannot be in a formula (at {pos})", c=text[j], pos=j + 1), "formula_syntax", j)
        kind = m.lastgroup or ""
        start = m.start(kind)
        out.append((kind, m.group(kind), start))
        i = m.end()
    return out


class _Parser:
    def __init__(self, text: str, coeffs: set[str], weights: set[str] = frozenset()):
        self.text = text
        self.toks = _tokens(text)
        self.i = 0
        self.coeffs = coeffs
        self.weights = weights
        self.depth = 0
        self.used: list[str] = []

    def peek(self) -> tuple[str, str, int] | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def at(self) -> int:
        t = self.peek()
        return t[2] if t else len(self.text.rstrip(_SPACE))

    def take(self, value: str | None = None):
        t = self.peek()
        if t is None or (value is not None and t[1] != value):
            what = tr("the end") if t is None else f"«{t[1]}»"
            want = f"«{value}»" if value else tr("a number, x, a coefficient or a function")
            raise FormulaError(tr("expected {want}, found {what} (at {pos})", want=want, what=what, pos=self.at() + 1),
                               "formula_syntax", self.at())
        self.i += 1
        return t

    def deeper(self):
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise FormulaError(tr("the formula nests deeper than {n} levels", n=MAX_DEPTH), "formula_size", self.at())

    def parse(self):
        if not self.toks:
            raise FormulaError(tr("the formula is empty: write f(x), e.g. x * sigmoid(x)"), "formula_syntax", 0)
        node = self.expr()
        if self.peek() is not None:
            t = self.peek()
            hint = tr(": write 2 * x, not 2x") if t[0] == "name" and self.i and self.toks[self.i - 1][0] == "num" else ""
            raise FormulaError(tr("«{t}» does not continue the formula (at {pos}){hint}", t=t[1], pos=t[2] + 1, hint=hint),
                               "formula_syntax", t[2])
        return node

    def expr(self):
        self.deeper()
        a = self.sum()
        t = self.peek()
        if t and t[1] in ("<", "<=", ">", ">="):
            self.i += 1
            b = self.sum()
            nt = self.peek()
            if nt and nt[1] in ("<", "<=", ">", ">="):
                raise FormulaError(tr("one comparison at a time (at {pos}): write where(x > a, …) or (x > a) * (x < b)", pos=nt[2] + 1),
                                   "formula_syntax", nt[2])
            a = ("cmp", t[1], a, b)
        self.depth -= 1
        return a

    def sum(self):
        a = self.product()
        while (t := self.peek()) and t[1] in ("+", "-"):
            self.i += 1
            a = ("op", t[1], a, self.product())
        return a

    def product(self):
        a = self.unary()
        while (t := self.peek()) and t[1] in ("*", "/", "@"):
            self.i += 1
            a = ("op", t[1], a, self.unary())
        return a

    def unary(self):
        t = self.peek()
        if t and t[1] in ("-", "+"):
            self.i += 1
            self.deeper()
            a = self.unary()
            self.depth -= 1
            return ("neg", a) if t[1] == "-" else a
        return self.power()

    def power(self):
        a = self.atom()
        t = self.peek()
        if t and t[1] in ("^", "**"):
            self.i += 1
            self.deeper()
            b = self.unary()  # right to left: 2^3^2 = 2^9; -x^2 = -(x^2); 2^-x
            self.depth -= 1
            return ("op", "^", a, b)
        return a

    def atom(self):
        t = self.take()
        kind, value, pos = t
        if kind == "num":
            v = float(value)
            if not math.isfinite(v):
                raise FormulaError(tr("the number {v} is too large (at {pos})", v=value, pos=pos + 1), "formula_syntax", pos)
            return ("num", v)
        if value == "(":
            node = self.expr()
            self.take(")")
            return node
        if kind != "name":
            raise FormulaError(tr("expected a number, x, a coefficient or a function, found «{t}» (at {pos})", t=value, pos=pos + 1),
                               "formula_syntax", pos)
        nxt = self.peek()
        if nxt and nxt[1] == "(":
            if value not in FUNCTIONS:
                raise FormulaError(
                    tr("«{f}» is not an allowed function (at {pos}); allowed: {allowed}", f=value, pos=pos + 1, allowed=", ".join(FUNCTIONS)),
                    "formula_function", pos)
            self.i += 1
            args = []
            if self.peek() and self.peek()[1] != ")":
                args.append(self.expr())
                while self.peek() and self.peek()[1] == ",":
                    self.i += 1
                    args.append(self.expr())
            self.take(")")
            if len(args) != FUNCTIONS[value]:
                raise FormulaError(tr("{f} takes {n} (at {pos}), not {got}", f=value, n=_args(FUNCTIONS[value]), pos=pos + 1, got=len(args)),
                                   "formula_arity", pos)
            return ("call", value, tuple(args))
        if value == "x":
            return ("x",)
        if value in CONSTS:
            return ("const", value)
        if value in FUNCTIONS:
            raise FormulaError(tr("{f} is a function (at {pos}): write {f}(…)", f=value, pos=pos + 1), "formula_function", pos)
        if value in self.coeffs or value in self.weights:
            if value not in self.used:
                self.used.append(value)
            return ("coef", value) if value in self.coeffs else ("w", value)
        raise FormulaError(tr("unknown name «{n}» (at {pos}): use x, a coefficient you add, pi or e", n=value, pos=pos + 1),
                           "formula_name", pos, facts={"name": value})


def _args(n: int) -> str:
    return {1: tr("one argument"), 2: tr("two arguments"), 3: tr("three arguments")}[n]


_WHAT = {"value": N_("value"), "min": N_("lower bound"), "max": N_("upper bound")}


def read_coeffs(raw) -> list[Coeff]:
    """The coefficients as a formula node keeps them (a list of dicts), checked."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise FormulaError(tr("the coefficients must be a list"), "formula_coeff")
    if len(raw) > MAX_COEFFS:
        raise FormulaError(tr("at most {n} coefficients", n=MAX_COEFFS), "formula_size")
    out: list[Coeff] = []
    seen: set[str] = set()
    for c in raw:
        if not isinstance(c, dict):
            raise FormulaError(tr("a coefficient is a name with a value"), "formula_coeff")
        name = str(c.get("name", ""))
        if not NAME.fullmatch(name) or name in RESERVED:
            raise FormulaError(tr("«{n}» cannot name a coefficient: a letter, then letters, digits or _, up to 16, and not x, pi, e, a function or a reserved word", n=name),
                               "formula_coeff", facts={"name": name})
        if name in seen:
            raise FormulaError(tr("the coefficient «{n}» is there twice", n=name), "formula_coeff", facts={"name": name})
        seen.add(name)

        def num(key, default=None):
            v = c.get(key, default)
            if v is None:
                return None
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise FormulaError(tr("the {what} of «{n}» must be a number", what=tr(_WHAT[key]), n=name), "formula_coeff", facts={"name": name})
            return float(v)

        value, lo, hi = num("value", 0.0), num("min"), num("max")
        if lo is not None and hi is not None and lo > hi:
            raise FormulaError(tr("the range of «{n}» runs from {lo} down to {hi}: swap them", n=name, lo=lo, hi=hi), "formula_coeff",
                               facts={"name": name})
        out.append(Coeff(name, value, bool(c.get("trainable", False)), lo, hi))
    return out


def read_weights(raw, coeffs: list[Coeff] | None = None) -> list[Weight]:
    """Stage 32 — the weights as a formula node keeps them (a list of dicts), checked: a name of its own, a
    vector or a matrix whose sizes are numbers, in or out, and a start."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise FormulaError(tr("the weights must be a list"), "formula_weight")
    if len(raw) > MAX_WEIGHTS:
        raise FormulaError(tr("at most {n} weights", n=MAX_WEIGHTS), "formula_size")
    taken = {c.name for c in coeffs or []}
    out: list[Weight] = []
    for w in raw:
        if not isinstance(w, dict):
            raise FormulaError(tr("a weight is a name with a shape"), "formula_weight")
        name = str(w.get("name", ""))
        if not NAME.fullmatch(name) or name in RESERVED:
            raise FormulaError(tr("«{n}» cannot name a weight: a letter, then letters, digits or _, up to 16, and not x, pi, e, a function or a reserved word", n=name),
                               "formula_weight", facts={"name": name})
        if name in taken:
            raise FormulaError(tr("«{n}» is already a coefficient or a weight: give the weight a name of its own", n=name),
                               "formula_weight", facts={"name": name})
        taken.add(name)
        shape = w.get("shape")
        if not isinstance(shape, (list, tuple)) or len(shape) not in (1, 2):
            raise FormulaError(tr("the weight «{n}» is a vector [n] or a matrix [n, m]", n=name), "formula_weight", facts={"name": name})
        dims = []
        for d in shape:
            if d in ("in", "out"):
                dims.append(d)
            elif isinstance(d, int) and not isinstance(d, bool) and 1 <= d <= MAX_WEIGHT_SIZE:
                dims.append(int(d))
            else:
                raise FormulaError(tr("a size of the weight «{n}» is a whole number from 1 to {m}, in (the input's features) or out (the layer's output)",
                                      n=name, m=MAX_WEIGHT_SIZE), "formula_weight", facts={"name": name})
        init = str(w.get("init", "normal"))
        if init not in INITS:
            raise FormulaError(tr("the weight «{n}» starts random (normal), at zeros or at ones", n=name), "formula_weight",
                               facts={"name": name})
        out.append(Weight(name, tuple(dims), init, bool(w.get("trainable", True))))
    return out


def parse(text, coeffs: list[Coeff] | None = None, weights: list[Weight] | None = None) -> tuple[tuple, list[str]]:
    """The formula's tree and the names it uses — coefficients and weights — in order of first use."""
    if not isinstance(text, str):
        raise FormulaError(tr("the formula must be text"), "formula_syntax", 0)
    if len(text) > MAX_FORMULA:
        raise FormulaError(tr("the formula is longer than {n} characters", n=MAX_FORMULA), "formula_size", MAX_FORMULA)
    p = _Parser(text, {c.name for c in coeffs or []}, {w.name for w in weights or []})
    return p.parse(), p.used


def uses_x(node) -> bool:
    if node[0] == "x":
        return True
    if node[0] in ("num", "const", "coef", "w"):
        return False
    if node[0] == "neg":
        return uses_x(node[1])
    if node[0] in ("op", "cmp"):
        return uses_x(node[2]) or uses_x(node[3])
    return any(uses_x(a) for a in node[2])


def is_elementwise(node) -> bool:
    """Stage 32 — the formula works on every number alone: no weight, no ``@``, no mean/sum/var/norm. Only such a
    formula has an f(x) to draw — and a slope that a slope of its own can replace."""
    kind = node[0]
    if kind == "w":
        return False
    if kind in ("num", "const", "coef", "x"):
        return True
    if kind == "neg":
        return is_elementwise(node[1])
    if kind in ("op", "cmp"):
        return node[1] != "@" and is_elementwise(node[2]) and is_elementwise(node[3])
    return node[1] not in REDUCTIONS and all(is_elementwise(a) for a in node[2])


def parse_grad(text, coeffs: list[Coeff], tree) -> tuple | None:
    """Stage 32 — a slope of its own: s(x) of x and the same coefficients, element by element (None: none — the
    true slope). Only an element-wise f has one slope per number to replace."""
    if text is None or (isinstance(text, str) and not text.strip()):
        return None
    if not is_elementwise(tree):
        raise FormulaError(tr("a slope of its own replaces f'(x) number by number; this formula mixes the numbers (weights, @, mean, sum, var, norm), so it has none to replace"),
                           "formula_grad_weights")
    grad, _used = parse(text, coeffs)
    if not is_elementwise(grad):
        raise FormulaError(tr("a slope of its own is a formula of x and the coefficients, number by number: no weights, @, mean, sum, var or norm"),
                           "formula_grad_weights")
    return grad


# --------------------------------------------------------------------------- #
# Shapes (Stage 32)
# --------------------------------------------------------------------------- #
def _desc(k: tuple) -> str:
    if k[0] == "s":
        return tr("a single number")
    if k[0] == "v":
        return plural(int(k[1]), "feature")
    return tr("a {n} × {m} matrix", n=k[1], m=k[2])


def shape_of(node, in_dim: int, out_dim: int, weights: list[Weight]) -> tuple:
    """What a formula gives for one example: ``("s",)`` a single number, ``("v", n)`` n features (the last axis) or
    ``("m", n, m)`` a matrix (a weight). Numbers combine element by element when their sizes agree — or one of them is
    a single number, or one feature (a mean, a sum) —, a matrix multiplies a vector of its width (``W @ x``: n × m by m
    gives n; ``x @ W``: m by m × n gives n), and the reductions give one feature."""
    by_name = {w.name: w for w in weights}

    def both(a, b):
        if a[0] == "m" or b[0] == "m":
            raise FormulaError(tr("a matrix only multiplies a vector, with @ — {a} and {b} cannot combine number by number", a=_desc(a), b=_desc(b)),
                               "formula_shape")
        if a[0] == "s":
            return b
        if b[0] == "s" or a[1] == b[1] or b[1] == 1:
            return a
        if a[1] == 1:
            return b
        raise FormulaError(tr("the sizes do not fit: {a} and {b} combine number by number only when they agree", a=_desc(a), b=_desc(b)),
                           "formula_shape")

    def go(n):
        kind = n[0]
        if kind in ("num", "const", "coef"):
            return ("s",)
        if kind == "x":
            return ("v", in_dim)
        if kind == "w":
            d = by_name[n[1]].dims(in_dim, out_dim)
            return ("v", d[0]) if len(d) == 1 else ("m", d[0], d[1])
        if kind == "neg":
            return go(n[1])
        if kind == "op" and n[1] == "@":
            a, b = go(n[2]), go(n[3])
            if a[0] == "m" and b[0] == "v" and a[2] == b[1] and n[2][0] == "w":
                return ("v", a[1])
            if a[0] == "v" and b[0] == "m" and a[1] == b[1] and n[3][0] == "w":
                return ("v", b[2])
            raise FormulaError(tr("@ multiplies a weight matrix and a vector of its width (W @ x); {a} @ {b} do not fit", a=_desc(a), b=_desc(b)),
                               "formula_shape")
        if kind in ("op", "cmp"):
            return both(go(n[2]), go(n[3]))
        args = [go(a) for a in n[2]]
        if n[1] in REDUCTIONS:
            if args[0][0] != "v":
                raise FormulaError(tr("{f}(…) runs over the features of a vector, not over {a}", f=n[1], a=_desc(args[0])), "formula_shape")
            return ("v", 1)
        out = args[0]
        for a in args[1:]:
            out = both(out, a)
        if out[0] == "m":
            raise FormulaError(tr("a matrix only multiplies a vector, with @ — {f}(…) cannot take {a}", f=n[1], a=_desc(out)), "formula_shape")
        return out

    out = go(node)
    if out[0] == "m":
        raise FormulaError(tr("the formula gives {a}: a layer gives features — multiply the matrix by a vector, W @ x", a=_desc(out)), "formula_shape")
    return out


def weight_numbers(weights: list[Weight], in_dim: int, out_dim: int) -> int:
    return sum(math.prod(w.dims(in_dim, out_dim)) for w in weights)


# --------------------------------------------------------------------------- #
# torch
# --------------------------------------------------------------------------- #
def _ev(node, x, env: dict):
    """The tree on ``x`` by torch operations — each tree node maps to one; nothing is run as code."""
    import torch
    import torch.nn.functional as F

    def t(v):
        return torch.as_tensor(v, dtype=x.dtype, device=x.device)

    def ev(n):
        kind = n[0]
        if kind == "num":
            return t(n[1])
        if kind == "x":
            return x
        if kind == "const":
            return t(CONSTS[n[1]])
        if kind in ("coef", "w"):
            return env[n[1]]
        if kind == "neg":
            return -ev(n[1])
        if kind == "op":
            a, b = ev(n[2]), ev(n[3])
            if n[1] == "@":  # Stage 32: W @ x is a (n, m) weight on (..., m) features; x @ W the other way round
                return torch.matmul(b, a.transpose(0, 1)) if n[2][0] == "w" and a.dim() == 2 else torch.matmul(a, b)
            return {"+": torch.add, "-": torch.sub, "*": torch.mul, "/": torch.div, "^": torch.pow}[n[1]](a, b)
        if kind == "cmp":
            a, b = ev(n[2]), ev(n[3])
            return {"<": torch.lt, "<=": torch.le, ">": torch.gt, ">=": torch.ge}[n[1]](a, b).to(x.dtype)
        f, args = n[1], [ev(a) for a in n[2]]
        if f == "sigmoid":
            return torch.sigmoid(args[0])
        if f == "relu":
            return torch.relu(args[0])
        if f == "softplus":
            return F.softplus(args[0])
        if f == "step":
            return (args[0] > 0).to(x.dtype)
        if f == "min":
            return torch.minimum(*args)
        if f == "max":
            return torch.maximum(*args)
        if f == "pow":
            return torch.pow(*args)
        if f == "clamp":
            return torch.maximum(torch.minimum(args[0], args[2]), args[1])
        if f == "where":
            return torch.where(args[0] > 0, args[1], args[2])
        if f == "mean":
            return args[0].mean(-1, keepdim=True)
        if f == "sum":
            return args[0].sum(-1, keepdim=True)
        if f == "var":
            return args[0].var(-1, unbiased=False, keepdim=True)
        if f == "norm":
            return torch.linalg.vector_norm(args[0], dim=-1, keepdim=True)
        return getattr(torch, f)(args[0])  # exp log sqrt abs sin cos tan tanh sinh cosh atan asinh erf sign

    return ev(node)


def _fit(y, x):
    return y if y.shape == x.shape else y.expand_as(x).clone()


def evaluate(node, x, env: dict, grad=None, elementwise: bool | None = None):
    """f at ``x`` (a tensor) with the coefficients and weights ``env`` (name -> tensor), by torch operations.
    An element-wise f gives the shape of x; one with weights its own (the last axis changes). Stage 32: with a
    slope of its own ``grad``, the value is f(x) and the gradient that flows back to x is s(x) — not a number
    there counts as no slope."""
    import torch

    if grad is not None:
        xd = x.detach()
        y = _fit(_ev(node, xd, env), x)
        s = torch.nan_to_num(_fit(_ev(grad, xd, env), x), nan=0.0, posinf=0.0, neginf=0.0)
        return y + (x - xd) * s.detach()
    y = _ev(node, x, env)
    flat = is_elementwise(node) if elementwise is None else elementwise
    return _fit(y, x) if flat else y


def source(node, xname: str = "x", matrices=frozenset()) -> str:
    """The formula as torch code (for the export): written from the tree, never from your text. ``xname`` names the
    input (``_xd`` under a slope of its own: a name no coefficient can take); ``matrices`` are the weights that are
    matrices (W @ x is x @ W.t())."""
    def num(v: float) -> str:
        return f"_t({float(v)!r})"

    def go(n) -> str:
        kind = n[0]
        if kind == "num":
            return num(n[1])
        if kind == "x":
            return xname
        if kind == "const":
            return num(CONSTS[n[1]])
        if kind in ("coef", "w"):
            return n[1]
        if kind == "neg":
            return f"(-{go(n[1])})"
        if kind == "op":
            a, b = go(n[2]), go(n[3])
            if n[1] == "@":
                if n[2][0] == "w" and n[2][1] in matrices:
                    return f"torch.matmul({b}, {a}.t())"
                return f"torch.matmul({a}, {b})"
            return f"torch.pow({a}, {b})" if n[1] == "^" else f"({a} {n[1]} {b})"
        if kind == "cmp":
            return f"({go(n[2])} {n[1]} {go(n[3])}).to(x.dtype)"
        f, args = n[1], [go(a) for a in n[2]]
        if f == "softplus":
            return f"torch.nn.functional.softplus({args[0]})"
        if f == "step":
            return f"({args[0]} > 0).to(x.dtype)"
        if f == "min":
            return f"torch.minimum({args[0]}, {args[1]})"
        if f == "max":
            return f"torch.maximum({args[0]}, {args[1]})"
        if f == "clamp":
            return f"torch.maximum(torch.minimum({args[0]}, {args[2]}), {args[1]})"
        if f == "where":
            return f"torch.where({args[0]} > 0, {args[1]}, {args[2]})"
        if f == "mean":
            return f"{args[0]}.mean(-1, keepdim=True)"
        if f == "sum":
            return f"{args[0]}.sum(-1, keepdim=True)"
        if f == "var":
            return f"{args[0]}.var(-1, unbiased=False, keepdim=True)"
        if f == "norm":
            return f"torch.linalg.vector_norm({args[0]}, dim=-1, keepdim=True)"
        return f"torch.{f}({args[0]})"

    return go(node)


def _curve(node, coeffs: list[Coeff], lo: float, hi: float, points: int, grad=None):
    """xs, f, the slope training uses (s(x) under a slope of its own) and the true slope f' (autograd)."""
    import torch

    x = torch.linspace(float(lo), float(hi), int(points), dtype=torch.float64, requires_grad=True)
    env = {c.name: torch.tensor(c.effective(), dtype=torch.float64) for c in coeffs}
    y = evaluate(node, x, env)
    if y.requires_grad:
        (auto,) = torch.autograd.grad(y.sum(), x, allow_unused=True)
        auto = torch.zeros_like(x) if auto is None else auto
    else:
        auto = torch.zeros_like(x)
    used = auto.detach() if grad is None else _fit(_ev(grad, x.detach(), env), x).detach()
    return x.detach(), y.detach(), used, auto.detach()


def curve(node, coeffs: list[Coeff], lo: float = CHECK_LO, hi: float = CHECK_HI, points: int = CHECK_POINTS, grad=None):
    """f and its slope over a grid, in double precision, with the coefficients' values (kept in their ranges): (xs, ys,
    dys) as tensors — dys by autograd, or s(x) under a slope of its own."""
    xs, ys, dys, _auto = _curve(node, coeffs, lo, hi, points, grad)
    return xs, ys, dys


def checks(node, coeffs: list[Coeff], grad=None) -> list[tuple[str, dict]]:
    """What is worth knowing about f over x from -10 to 10: not a number or infinite somewhere, a
    gradient that vanishes over most of the range (a dead function), explosive growth. Under a slope of its own
    the slope looked at is s(x) — the one training uses."""
    import torch

    xs, ys, dys = curve(node, coeffs, grad=grad)
    out: list[tuple[str, dict]] = []
    bad = ~(torch.isfinite(ys) & torch.isfinite(dys))
    if bool(bad.any()):
        i = int(torch.nonzero(bad)[0])
        out.append(("formula_nan", {"at": round(float(xs[i]), 4)}))
    ok = ~bad
    if bool(ok.any()):
        dead = float((dys[ok].abs() < DEAD_GRAD).double().mean())
        if dead >= DEAD_SHARE:
            out.append(("formula_dead", {"share": round(100 * dead)}))
        mag = ys.abs().masked_fill(bad, 0.0)
        i = int(torch.argmax(mag))
        if float(mag[i]) > EXPLODES:
            out.append(("formula_explodes", {"at": round(float(xs[i]), 4), "value": float(ys[i])}))
    return out


def init_weight(w: Weight, dims: tuple[int, ...]):
    """A weight's starting tensor: random (normal, scaled by 1/√ of its last size), zeros or ones."""
    import torch

    if w.init == "zeros":
        return torch.zeros(dims)
    if w.init == "ones":
        return torch.ones(dims)
    return torch.randn(dims) / math.sqrt(dims[-1])


def probe(node, coeffs: list[Coeff], weights: list[Weight], in_dim: int, out_dim: int) -> list[tuple[str, dict]]:
    """Stage 32 — what is worth knowing about a layer that mixes its features: on random inputs (and its weights as
    they start), an output that is not a number or that grows explosively."""
    import torch

    gen = torch.Generator().manual_seed(32)
    x = torch.randn(16, in_dim, generator=gen, dtype=torch.float64)
    env = {c.name: torch.tensor(c.effective(), dtype=torch.float64) for c in coeffs}
    state = torch.random.get_rng_state()
    try:
        torch.manual_seed(32)
        for w in weights:
            env[w.name] = init_weight(w, w.dims(in_dim, out_dim)).to(torch.float64)
    finally:
        torch.random.set_rng_state(state)
    with torch.no_grad():
        y = evaluate(node, x, env, elementwise=False)
    out: list[tuple[str, dict]] = []
    if not bool(torch.isfinite(y).all()):
        out.append(("formula_nan", {"probe": True}))
    else:
        big = float(y.abs().max()) if y.numel() else 0.0
        if big > EXPLODES:
            out.append(("formula_explodes", {"probe": True, "value": big}))
    return out


def check_messages(found: list[tuple[str, dict]]) -> list[tuple[str, str]]:
    """The checks in words: (code, message)."""
    out = []
    for code, f in found:
        if f.get("probe"):  # Stage 32: a layer that mixes its features, on random inputs
            if code == "formula_nan":
                out.append((code, tr("On random inputs the layer gives numbers that are not numbers or infinite: a log or a square root of a negative number, or a division by zero. Training would break there.")))
            else:
                out.append((code, tr("On random inputs the layer reaches {value:.3g}: numbers this big make training unstable (explosive growth).", value=f["value"])))
        elif code == "formula_nan":
            out.append((code, tr("f(x) or its slope is not a number or infinite at x = {at}: a log or a square root of a negative number, or a division by zero. Training would break there.", at=f["at"])))
        elif code == "formula_dead":
            out.append((code, tr("The slope is zero on {share}% of x from -10 to 10: there the network gets no gradient and stops learning (a dead function).", share=f["share"])))
        else:
            out.append((code, tr("f(x) reaches {value:.3g} at x = {at}: numbers this big make training unstable (explosive growth).", value=f["value"], at=f["at"])))
    return out


# --------------------------------------------------------------------------- #
# The built-in activations as formulas: "create a layer from…"
# --------------------------------------------------------------------------- #
PARENTS: dict[str, tuple[str, list[dict]]] = {
    "ReLU": ("max(x, 0)", []),
    "LeakyReLU": ("max(x, a * x)", [{"name": "a", "value": 0.01, "trainable": False, "min": 0.0, "max": 1.0}]),
    "GELU": ("0.5 * x * (1 + erf(x / sqrt(2)))", []),
    "SiLU": ("x * sigmoid(x)", []),
    "Sigmoid": ("1 / (1 + exp(-x))", []),
    "Tanh": ("tanh(x)", []),
}


def check_formula(req) -> "FormulaCheckResult":
    """``POST /formula/check``: the formula read, or where and why not; f, the slope training uses and the true one
    over the grid, and the checks — or, for a layer with weights, the size of its output and the checks on random
    inputs."""
    from .schema import FormulaCheckResult, FormulaProblem

    field = "coeffs"
    try:
        coeffs = read_coeffs(req.coeffs)
        field = "weights"
        weights = read_weights(req.weights, coeffs)
        field = "formula"
        tree, used = parse(req.formula, coeffs, weights)
        field = "grad"
        grad = parse_grad(req.grad, coeffs, tree)
        field = "formula"
        elementwise = is_elementwise(tree)
        out_dim = None
        if not elementwise:
            in_dim = int(req.in_dim)
            k = shape_of(tree, in_dim, int(req.out) or in_dim, weights)
            out_dim = int(k[1]) if k[0] == "v" else 1
    except FormulaError as exc:
        return FormulaCheckResult(ok=False, error=FormulaProblem(code=exc.code or "formula_syntax", message=str(exc), pos=exc.pos, field=field))
    if grad is not None:  # the names its slope of its own uses are used too
        used = used + [n for n in parse(req.grad, coeffs)[1] if n not in used]
    unused = [c.name for c in coeffs if c.name not in used] + [w.name for w in weights if w.name not in used]

    def clean(t):
        return [float(v) if math.isfinite(float(v)) else None for v in t.tolist()]

    if not elementwise:
        found = probe(tree, coeffs, weights, int(req.in_dim), int(req.out) or int(req.in_dim))
        words = check_messages(found)
        if not uses_x(tree):
            words.insert(0, ("formula_no_x", tr("The formula does not use x: every number comes out the same.")))
        return FormulaCheckResult(ok=True, used=used, unused=unused, x=[], y=[], dy=[], elementwise=False, out_dim=out_dim,
                                  warnings=[FormulaProblem(code=c, message=m) for c, m in words])
    lo, hi = sorted((float(req.lo), float(req.hi)))
    if hi - lo < 1e-9:
        hi = lo + 1.0
    xs, ys, dys, auto = _curve(tree, coeffs, lo, hi, req.points, grad)
    found = checks(tree, coeffs, grad)
    if not uses_x(tree):
        found.insert(0, ("formula_no_x", {}))
    words = check_messages([f for f in found if f[0] != "formula_no_x"])
    if found and found[0][0] == "formula_no_x":
        words.insert(0, ("formula_no_x", tr("The formula does not use x: every number comes out the same.")))
    return FormulaCheckResult(ok=True, used=used, unused=unused, x=[float(v) for v in xs.tolist()],
                              y=clean(ys), dy=clean(dys), auto_dy=clean(auto) if grad is not None else None,
                              warnings=[FormulaProblem(code=c, message=m) for c, m in words])
