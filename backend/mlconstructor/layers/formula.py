"""Stage 31 — your own activation: a layer whose function is a formula of ``x`` and coefficients.

The formula is read by :mod:`mlconstructor.formula` (an allow-list grammar, never run as code)
and applied to every number of the input, so the shape does not change. A coefficient is fixed
(a buffer) or learned (a parameter, trained with the rest of the network); a range keeps its
value inside it on the way into the formula.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..formula import Coeff, FormulaError, evaluate, parse, read_coeffs, source, uses_x
from ..i18n import tr
from ..registry import register
from ..schema import ParamDef
from ..shapes import Shape
from .base import LayerNode

#: what a new formula layer starts as: swish with a learned sharpness
DEFAULT_FORMULA = "x * sigmoid(b * x)"
DEFAULT_COEFFS = [{"name": "b", "value": 1.0, "trainable": True, "min": 0.1, "max": 5.0}]


class FormulaModule(nn.Module):
    """f(x) of a formula, element by element: learned coefficients in ``coef``, fixed ones as
    ``fixed_<name>`` buffers (the same names the exported class uses)."""

    def __init__(self, tree, coeffs: list[Coeff], formula: str, title: str = ""):
        super().__init__()
        self.tree = tree
        self.coeffs = list(coeffs)
        self.formula = formula
        self.title = title
        self.coef = nn.ParameterDict(
            {c.name: nn.Parameter(torch.tensor(c.value, dtype=torch.float32)) for c in coeffs if c.trainable})
        for c in coeffs:
            if not c.trainable:
                self.register_buffer(f"fixed_{c.name}", torch.tensor(c.value, dtype=torch.float32))

    def values(self, like: torch.Tensor) -> dict:
        env = {}
        for c in self.coeffs:
            v = self.coef[c.name] if c.trainable else getattr(self, f"fixed_{c.name}")
            if c.min is not None or c.max is not None:
                v = v.clamp(c.min, c.max)
            env[c.name] = v.to(like.dtype)
        return env

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return evaluate(self.tree, x, self.values(x))

    def extra_repr(self) -> str:
        return f"f(x) = {self.formula}"

    def export_class(self, cls_name: str) -> str:
        """This formula as a standalone ``nn.Module`` class (the export writes one per formula)."""
        args = ", ".join(c.name for c in self.coeffs)  # the starting values come with each use
        lines = [f"class {cls_name}(nn.Module):"]
        title = " ".join(self.title.split()).replace("#", "")
        lines.append(f'    """Your activation{(" " + _safe(title)) if title else ""}: f(x) = {self.formula}"""')
        lines.append("")
        lines.append(f"    def __init__(self{', ' + args if args else ''}):")
        lines.append("        super().__init__()")
        learned = [c for c in self.coeffs if c.trainable]
        inside = ", ".join(f'"{c.name}": nn.Parameter(torch.tensor({c.name}, dtype=torch.float32))' for c in learned)
        lines.append(f"        self.coef = nn.ParameterDict({{{inside}}})  # learned with the network")
        for c in self.coeffs:
            if not c.trainable:
                lines.append(f'        self.register_buffer("fixed_{c.name}", torch.tensor({c.name}, dtype=torch.float32))  # fixed')
        lines.append("")
        lines.append("    def forward(self, x):")
        lines.append("        _t = lambda v: torch.as_tensor(v, dtype=x.dtype, device=x.device)  # noqa: E731")
        for c in self.coeffs:
            ref = f'self.coef["{c.name}"]' if c.trainable else f"self.fixed_{c.name}"
            if c.min is not None or c.max is not None:
                ref += f".clamp({c.min!r}, {c.max!r})"
            lines.append(f"        {c.name} = {ref}.to(x.dtype)")
        lines.append(f"        y = {source(self.tree)}")
        lines.append("        return y.expand_as(x)  # the shape of x, with no branch (an ONNX trace follows it)")
        return "\n".join(lines)


def _safe(text: str) -> str:
    """A name for a docstring: quotes and backslashes out, on one line."""
    return "".join(ch for ch in text if ch.isprintable() and ch not in '"\\')[:60]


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
        ]

    def compiled(self):
        """The formula's tree and its coefficients, or the mistake — told at this node."""
        try:
            coeffs = read_coeffs(self.p("coeffs", DEFAULT_COEFFS))
            tree, _used = parse(self.p("formula", DEFAULT_FORMULA), coeffs)
        except FormulaError as exc:
            exc.node_id = self.id
            exc.param = "coeffs" if exc.code == "formula_coeff" else "formula"
            raise
        if not uses_x(tree):
            raise FormulaError(tr("“{id}”: the formula does not use x, so every number comes out the same", id=self.id),
                               "formula_no_x", node_id=self.id, param="formula")
        return tree, coeffs

    def out_shape(self, in_shape: Shape | None) -> Shape:
        self.compiled()
        return self._require_shape(in_shape)

    def build(self, in_shape: Shape | None) -> nn.Module:
        tree, coeffs = self.compiled()
        return FormulaModule(tree, coeffs, str(self.p("formula", DEFAULT_FORMULA)), str(self.p("name", "") or ""))
