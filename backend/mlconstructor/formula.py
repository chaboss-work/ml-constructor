"""Stage 31 — your own activation: f(x) written as a formula.

A formula is read by a small parser of its own into a tree: numbers, ``x``, your coefficients,
the constants ``pi`` and ``e``, the operators ``+ - * / ^`` (``**`` too), the comparisons
``< <= > >=`` (1 where true, 0 where not), parentheses and an allow-list of functions. The tree
is checked — every name known, every function allowed and given its number of arguments, the
size bounded — and evaluated with torch operations, or written out as torch code for the export.
The text itself is never run: there is no eval and no exec, and anything outside the grammar —
an attribute, a string, a bracket, a name nobody declared — is an error at its place.

The editor reads the same grammar (``core/formula.ts``) to draw f(x) and f'(x) as you type; the
cases the tests write (``formula-cases.json``) keep the two readers in step.
"""

from __future__ import annotations

import keyword
import math
import re
from dataclasses import dataclass

from .i18n import N_, tr
from .shapes import GraphError

#: the longest formula, the deepest nesting, the most coefficients
MAX_FORMULA = 400
MAX_DEPTH = 40
MAX_COEFFS = 8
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
    "min": 2, "max": 2, "pow": 2,
    "clamp": 3, "where": 3,
}
#: names a coefficient may not have: the input, the constants, the functions, Python's keywords and the
#: names the exported code uses
RESERVED = ({"x", "self", "torch", "nn", "math", "F"} | set(CONSTS) | set(FUNCTIONS)
            | set(keyword.kwlist) | set(getattr(keyword, "softkwlist", [])))
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,15}")
#: ASCII only, as the editor reads it (no Unicode digits or spaces): spaces, numbers, names, operators
_SPACE = " \t\r\n"
_TOKEN = re.compile(r"[ \t\r\n]*(?:(?P<num>(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)|(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
                    r"|(?P<op>\*\*|<=|>=|[-+*/^(),<>]))")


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
    def __init__(self, text: str, coeffs: set[str]):
        self.text = text
        self.toks = _tokens(text)
        self.i = 0
        self.coeffs = coeffs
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
        while (t := self.peek()) and t[1] in ("*", "/"):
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
        if value in self.coeffs:
            if value not in self.used:
                self.used.append(value)
            return ("coef", value)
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


def parse(text, coeffs: list[Coeff] | None = None) -> tuple[tuple, list[str]]:
    """The formula's tree and the coefficients it uses (in order of first use)."""
    if not isinstance(text, str):
        raise FormulaError(tr("the formula must be text"), "formula_syntax", 0)
    if len(text) > MAX_FORMULA:
        raise FormulaError(tr("the formula is longer than {n} characters", n=MAX_FORMULA), "formula_size", MAX_FORMULA)
    p = _Parser(text, {c.name for c in coeffs or []})
    return p.parse(), p.used


def uses_x(node) -> bool:
    if node[0] == "x":
        return True
    if node[0] in ("num", "const", "coef"):
        return False
    if node[0] == "neg":
        return uses_x(node[1])
    if node[0] in ("op", "cmp"):
        return uses_x(node[2]) or uses_x(node[3])
    return any(uses_x(a) for a in node[2])


# --------------------------------------------------------------------------- #
# torch
# --------------------------------------------------------------------------- #
def evaluate(node, x, env: dict):
    """f at ``x`` (a tensor) with the coefficients ``env`` (name -> tensor), by torch operations —
    each tree node maps to one; nothing is run as code."""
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
        if kind == "coef":
            return env[n[1]]
        if kind == "neg":
            return -ev(n[1])
        if kind == "op":
            a, b = ev(n[2]), ev(n[3])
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
        return getattr(torch, f)(args[0])  # exp log sqrt abs sin cos tan tanh sinh cosh atan asinh erf sign

    y = ev(node)
    return y if y.shape == x.shape else y.expand_as(x).clone()


def source(node) -> str:
    """The formula as torch code (for the export): written from the tree, never from your text."""
    def num(v: float) -> str:
        return f"_t({float(v)!r})"

    def go(n) -> str:
        kind = n[0]
        if kind == "num":
            return num(n[1])
        if kind == "x":
            return "x"
        if kind == "const":
            return num(CONSTS[n[1]])
        if kind == "coef":
            return n[1]
        if kind == "neg":
            return f"(-{go(n[1])})"
        if kind == "op":
            a, b = go(n[2]), go(n[3])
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
        return f"torch.{f}({args[0]})"

    return go(node)


def curve(node, coeffs: list[Coeff], lo: float = CHECK_LO, hi: float = CHECK_HI, points: int = CHECK_POINTS):
    """f and f' (by autograd) over a grid, in double precision, with the coefficients' values (kept in
    their ranges): (xs, ys, dys) as tensors."""
    import torch

    x = torch.linspace(float(lo), float(hi), int(points), dtype=torch.float64, requires_grad=True)
    env = {c.name: torch.tensor(c.effective(), dtype=torch.float64) for c in coeffs}
    y = evaluate(node, x, env)
    if y.requires_grad:
        (dy,) = torch.autograd.grad(y.sum(), x, allow_unused=True)
        dy = torch.zeros_like(x) if dy is None else dy
    else:
        dy = torch.zeros_like(x)
    return x.detach(), y.detach(), dy.detach()


def checks(node, coeffs: list[Coeff]) -> list[tuple[str, dict]]:
    """What is worth knowing about f over x from -10 to 10: not a number or infinite somewhere, a
    gradient that vanishes over most of the range (a dead function), explosive growth."""
    import torch

    xs, ys, dys = curve(node, coeffs)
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


def check_messages(found: list[tuple[str, dict]]) -> list[tuple[str, str]]:
    """The checks in words: (code, message)."""
    out = []
    for code, f in found:
        if code == "formula_nan":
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
    """``POST /formula/check``: the formula read, or where and why not; f and f' over the grid; the checks."""
    from .schema import FormulaCheckResult, FormulaProblem

    try:
        coeffs = read_coeffs(req.coeffs)
        tree, used = parse(req.formula, coeffs)
    except FormulaError as exc:
        return FormulaCheckResult(ok=False, error=FormulaProblem(code=exc.code or "formula_syntax", message=str(exc), pos=exc.pos))
    lo, hi = sorted((float(req.lo), float(req.hi)))
    if hi - lo < 1e-9:
        hi = lo + 1.0
    xs, ys, dys = curve(tree, coeffs, lo, hi, req.points)
    found = checks(tree, coeffs)
    if not uses_x(tree):
        found.insert(0, ("formula_no_x", {}))
    words = check_messages([f for f in found if f[0] != "formula_no_x"])
    if found and found[0][0] == "formula_no_x":
        words.insert(0, ("formula_no_x", tr("The formula does not use x: every number comes out the same.")))

    def clean(t):
        return [float(v) if math.isfinite(float(v)) else None for v in t.tolist()]

    return FormulaCheckResult(ok=True, used=used, unused=[c.name for c in coeffs if c.name not in used], x=[float(v) for v in xs.tolist()],
                              y=clean(ys), dy=clean(dys), warnings=[FormulaProblem(code=c, message=m) for c, m in words])
