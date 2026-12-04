"""Stage 31 — your own activation: a layer whose function is a formula of ``x`` and coefficients;
Stage 32 — with a slope of its own, and with weights.

The formula is read by :mod:`mlconstructor.formula` (an allow-list grammar, never run as code).
Element by element (no weights, no ``@``, no mean/sum/var/norm) it is applied to every number of
the input, so the shape does not change, and a slope of its own (a surrogate gradient) may stand in
for its true slope when training. With weights it works on the features — the last axis — like a
Linear layer of your own making: its output size follows from the shapes (a weight's size may be
``in``, the input's features, or ``out``, the layer's output size).

A coefficient is fixed (a buffer) or learned (a parameter, trained with the rest of the network); a
range keeps its value inside it on the way into the formula. A weight is a learned (or fixed) tensor.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..formula import (MAX_WEIGHT_NUMBERS, Coeff, FormulaError, Weight, evaluate, init_weight, is_elementwise, parse, parse_grad,
                       read_coeffs, read_weights, shape_of, source, uses_x, weight_numbers)
from ..i18n import tr
from ..registry import register
from ..schema import ParamDef
from ..shapes import Shape
from .base import LayerNode

#: what a new formula layer starts as: swish with a learned sharpness
DEFAULT_FORMULA = "x * sigmoid(b * x)"
DEFAULT_COEFFS = [{"name": "b", "value": 1.0, "trainable": True, "min": 0.1, "max": 5.0}]


class FormulaModule(nn.Module):
    """A formula as a module: learned coefficients in ``coef``, fixed ones as ``fixed_<name>`` buffers, learned
    weights in ``w``, fixed ones as ``wfix_<name>`` buffers (the same names the exported class uses)."""

    def __init__(self, tree, coeffs: list[Coeff], formula: str, title: str = "", grad=None, grad_text: str = "",
                 weights: list[Weight] | None = None, in_dim: int | None = None, out_dim: int | None = None):
        super().__init__()
        self.tree = tree
        self.coeffs = list(coeffs)
        self.formula = formula
        self.title = title
        self.grad = grad
        self.grad_text = grad_text
        self.weights = list(weights or [])
        self.elementwise = is_elementwise(tree)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.coef = nn.ParameterDict(
            {c.name: nn.Parameter(torch.tensor(c.value, dtype=torch.float32)) for c in coeffs if c.trainable})
        for c in coeffs:
            if not c.trainable:
                self.register_buffer(f"fixed_{c.name}", torch.tensor(c.value, dtype=torch.float32))
        self.dims = {w.name: w.dims(in_dim or 1, out_dim or in_dim or 1) for w in self.weights}
        self.w = nn.ParameterDict({w.name: nn.Parameter(init_weight(w, self.dims[w.name])) for w in self.weights if w.trainable})
        for w in self.weights:
            if not w.trainable:
                self.register_buffer(f"wfix_{w.name}", init_weight(w, self.dims[w.name]))

    def values(self, like: torch.Tensor) -> dict:
        env = {}
        for c in self.coeffs:
            v = self.coef[c.name] if c.trainable else getattr(self, f"fixed_{c.name}")
            if c.min is not None or c.max is not None:
                v = v.clamp(c.min, c.max)
            env[c.name] = v.to(like.dtype)
        for w in self.weights:
            env[w.name] = (self.w[w.name] if w.trainable else getattr(self, f"wfix_{w.name}")).to(like.dtype)
        return env

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return evaluate(self.tree, x, self.values(x), self.grad, self.elementwise)

    def extra_repr(self) -> str:
        return f"f(x) = {self.formula}" + (f"; f'(x) := {self.grad_text}" if self.grad is not None else "")

    def export_class(self, cls_name: str) -> str:
        """This formula as a standalone ``nn.Module`` class (the export writes one per formula)."""
        args = ", ".join(c.name for c in self.coeffs)  # the starting values come with each use
        lines = [f"class {cls_name}(nn.Module):"]
        title = " ".join(self.title.split()).replace("#", "")
        what = "Your activation" if self.elementwise else "Your layer"
        slope = f"; its slope in training: {_safe(self.grad_text, 120)}" if self.grad is not None else ""
        lines.append(f'    """{what}{(" " + _safe(title)) if title else ""}: f(x) = {self.formula}{slope}"""')
        lines.append("")
        lines.append(f"    def __init__(self{', ' + args if args else ''}):")
        lines.append("        super().__init__()")
        learned = [c for c in self.coeffs if c.trainable]
        inside = ", ".join(f'"{c.name}": nn.Parameter(torch.tensor({c.name}, dtype=torch.float32))' for c in learned)
        lines.append(f"        self.coef = nn.ParameterDict({{{inside}}})  # learned with the network")
        for c in self.coeffs:
            if not c.trainable:
                lines.append(f'        self.register_buffer("fixed_{c.name}", torch.tensor({c.name}, dtype=torch.float32))  # fixed')
        if self.weights:
            starts = {w.name: _start(w, self.dims[w.name]) for w in self.weights}
            inside = ", ".join(f'"{w.name}": nn.Parameter({starts[w.name]})' for w in self.weights if w.trainable)
            lines.append(f"        self.w = nn.ParameterDict({{{inside}}})  # the weights it learns")
            for w in self.weights:
                if not w.trainable:
                    lines.append(f'        self.register_buffer("wfix_{w.name}", {starts[w.name]})  # a fixed weight')
        lines.append("")
        lines.append("    def forward(self, x):")
        lines.append("        _t = lambda v: torch.as_tensor(v, dtype=x.dtype, device=x.device)  # noqa: E731")
        for c in self.coeffs:
            ref = f'self.coef["{c.name}"]' if c.trainable else f"self.fixed_{c.name}"
            if c.min is not None or c.max is not None:
                ref += f".clamp({c.min!r}, {c.max!r})"
            lines.append(f"        {c.name} = {ref}.to(x.dtype)")
        for w in self.weights:
            ref = f'self.w["{w.name}"]' if w.trainable else f"self.wfix_{w.name}"
            lines.append(f"        {w.name} = {ref}.to(x.dtype)")
        matrices = frozenset(w.name for w in self.weights if len(self.dims[w.name]) == 2)
        if self.grad is not None:
            lines.append("        _xd = x.detach()  # f is computed as usual; training's slope is s(x), your own")
            lines.append(f"        _y = ({source(self.tree, '_xd', matrices)}).expand_as(x)")
            lines.append(f"        _s = torch.nan_to_num(({source(self.grad, '_xd', matrices)}).expand_as(x), nan=0.0, posinf=0.0, neginf=0.0)")
            lines.append("        return _y + (x - _xd) * _s.detach()")
        elif self.elementwise:
            lines.append(f"        _y = {source(self.tree, 'x', matrices)}")
            lines.append("        return _y.expand_as(x)  # the shape of x, with no branch (an ONNX trace follows it)")
        else:
            lines.append(f"        return {source(self.tree, 'x', matrices)}")
        return "\n".join(lines)


def _start(w: Weight, dims: tuple[int, ...]) -> str:
    """A weight's starting tensor as code, as the app makes it."""
    size = ", ".join(str(d) for d in dims)
    if w.init == "zeros":
        return f"torch.zeros({size})"
    if w.init == "ones":
        return f"torch.ones({size})"
    return f"torch.randn({size}) / {math.sqrt(dims[-1])!r}"


def _safe(text: str, n: int = 60) -> str:
    """A name for a docstring: quotes and backslashes out, on one line."""
    return "".join(ch for ch in " ".join(text.split()) if ch.isprintable() and ch not in '"\\')[:n]


@register("Formula")
class FormulaNode(LayerNode):
    """Your own activation: f(x) written as a formula of x and coefficients, fixed or learned, applied to every number."""

    category = "activation"
    label = "Formula"

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [
            ParamDef(name="name", type="str", default="", label="Name", help="What you call this activation"),
            ParamDef(name="formula", type="formula", default=DEFAULT_FORMULA, label="f(x)",
                     help="A formula of x and your coefficients: + - * / ^, comparisons, exp, log, sqrt, abs, sin, cos, tanh, sigmoid, relu, softplus, erf, min, max, clamp, where…"),
            ParamDef(name="coeffs", type="coeffs", default=DEFAULT_COEFFS, label="Coefficients",
                     help="Each a value, fixed or learned with the network, kept within its range"),
            # Stage 32 — a slope of its own, and weights
            ParamDef(name="grad", type="formula", default="", label="Slope of its own",
                     help="Empty: the true slope f'(x). A formula s(x) of x and the coefficients — training uses it instead of f'(x) (a surrogate gradient for a step or a spike)"),
            ParamDef(name="weights", type="weights", default=[], label="Weights",
                     help="Tensors the layer learns — a vector [n] or a matrix [n, m]; a size is a number, in (the input's features) or out (the output size). Use them with @: W @ x"),
            ParamDef(name="out", type="int", default=0, min=0, max=4096, label="Output size",
                     help="What out means in the weights' shapes (0: the input's features)"),
        ]

    def compiled(self):
        """The formula's tree, its coefficients, its slope of its own and its weights — or the mistake, told at this node."""
        param = "coeffs"
        try:
            coeffs = read_coeffs(self.p("coeffs", DEFAULT_COEFFS))
            param = "weights"
            weights = read_weights(self.p("weights", []), coeffs)
            param = "formula"
            tree, _used = parse(self.p("formula", DEFAULT_FORMULA), coeffs, weights)
            param = "grad"
            grad = parse_grad(self.p("grad", ""), coeffs, tree)
        except FormulaError as exc:
            exc.node_id = self.id
            exc.param = param
            raise
        if not uses_x(tree):
            raise FormulaError(tr("“{id}”: the formula does not use x, so every number comes out the same", id=self.id),
                               "formula_no_x", node_id=self.id, param="formula")
        return tree, coeffs, grad, weights

    def _dims(self, in_shape: Shape) -> tuple[int, int]:
        in_dim = int(in_shape[-1])
        out = self.p("out", 0)
        out_dim = int(out) if isinstance(out, int) and not isinstance(out, bool) and out > 0 else in_dim
        return in_dim, out_dim

    def out_shape(self, in_shape: Shape | None) -> Shape:
        tree, _coeffs, _grad, weights = self.compiled()
        shape = self._require_shape(in_shape)
        in_dim, out_dim = self._dims(shape) if shape else (1, 1)
        try:
            numbers = weight_numbers(weights, in_dim, out_dim)
            if numbers > MAX_WEIGHT_NUMBERS:
                raise FormulaError(tr("the weights hold {n:,} numbers; at most {m:,} in one formula layer", n=numbers, m=MAX_WEIGHT_NUMBERS),
                                   "formula_size")
            if is_elementwise(tree):
                return shape
            k = shape_of(tree, in_dim, out_dim, weights)
        except FormulaError as exc:
            exc.node_id = self.id
            exc.param = "formula" if exc.code == "formula_shape" else "weights"
            raise
        return tuple(shape[:-1]) + (int(k[1]) if k[0] == "v" else 1,)

    def build(self, in_shape: Shape | None) -> nn.Module:
        tree, coeffs, grad, weights = self.compiled()
        self.out_shape(in_shape)  # the shapes and the weights' size checked
        shape = self._require_shape(in_shape)
        in_dim, out_dim = self._dims(shape) if shape else (1, 1)
        return FormulaModule(tree, coeffs, str(self.p("formula", DEFAULT_FORMULA)), str(self.p("name", "") or ""), grad,
                             str(self.p("grad", "") or ""), weights, in_dim, out_dim)
