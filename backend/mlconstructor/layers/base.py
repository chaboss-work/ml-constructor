"""Abstract base for a graph node = one layer instance.

Subclasses do two things:

* :meth:`out_shape` — infer the output shape (no batch dim) from the input
  shape. Runs *before* building, so the builder can validate every connection
  and auto-fill dimensions (e.g. a Linear's ``in_features``) from the incoming
  shape. This is the first concrete step toward the project's "smart adapters".
* :meth:`build` — construct the actual ``torch.nn`` module (or ``None`` for a
  pass-through source/sink that owns no parameters).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Optional

import torch.nn as nn

from .. import fixes as fx
from ..i18n import tr
from ..schema import ParamDef
from ..shapes import RANK_WORDS, Shape, ShapeError, describe_shape


def _whole(v):
    """A number as a person writes it: 1.0 is 1 (a JSON number may arrive either way)."""
    return int(v) if isinstance(v, float) and v.is_integer() else v


class LayerNode(ABC):
    type_name: ClassVar[str] = ""          # set by @register
    category: ClassVar[str] = "misc"
    label: ClassVar[str] = ""
    #: Input/source nodes (e.g. ``Input``) set this False — they produce a shape
    #: without consuming one.
    needs_input: ClassVar[bool] = True
    #: Merge nodes (Add/Concat) consume SEVERAL inputs. The builder then calls
    #: their ``out_shape_merge(in_shapes)`` / ``merge_fn()`` instead of the
    #: single-input ``out_shape`` / ``build``.
    is_merge: ClassVar[bool] = False
    #: Stage 19 — a layer with several named inputs (a U-Net takes a noisy latent, a
    #: timestep and a text). They arrive in the order their connections were made:
    #: the first connection feeds the first port, and so on. Empty = one input.
    ports: ClassVar[tuple[str, ...]] = ()

    def __init__(self, node_id: str, params: dict | None = None):
        self.id = node_id
        self.params = dict(params or {})

    # -- parameters -------------------------------------------------------- #
    def p(self, name: str, default=None):
        return self.params.get(name, default)

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        """Editable parameters for the UI palette. Override per layer."""
        return []

    def param_label(self, name: str) -> str:
        """What the setting ``name`` is called in its field, in the screen's language."""
        return next((tr(p.label) for p in self.param_defs() if p.name == name and p.label), name)

    def check_settings(self) -> None:
        """Stage 38 — a number setting outside the range its field shows (a stride of 0, a Dropout's p of 1.5) stops
        here, named, with a fix — not deep inside PyTorch (a server error, or PyTorch's own English). A setting that is
        not a number at all is left to the layer, which reads it."""
        for p in self.param_defs():
            if p.type not in ("int", "float") or (p.min is None and p.max is None) or p.name not in self.params:
                continue
            v = self.params[p.name]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            low = p.min is not None and v < p.min
            if not low and not (p.max is not None and v > p.max):
                continue
            label = tr(p.label) if p.label else p.name
            lo, hi, got = _whole(p.min), _whole(p.max), _whole(v)
            if p.min is not None and p.max is not None:
                rule = tr("must be from {lo} to {hi}", lo=lo, hi=hi)
            elif p.min is not None:
                rule = tr("must be at least {lo}", lo=lo)
            else:
                rule = tr("must be at most {hi}", hi=hi)
            bound = lo if low else hi
            fixes = []
            if isinstance(p.default, (int, float)) and not isinstance(p.default, bool):
                fixes.append(fx.set_param(self.id, p.name, p.default,
                                          tr("Set “{label}” to {value} (the default)", label=label, value=_whole(p.default))))
            if not fixes or _whole(p.default) != bound:
                fixes.append(fx.set_param(self.id, p.name, int(bound) if p.type == "int" else float(bound),
                                          tr("Set “{label}” to {value}", label=label, value=bound)))
            raise ShapeError(tr("{type_name} “{id}”: “{label}” {rule}, got {v}", type_name=self.type_name, id=self.id, label=label,
                                rule=rule, v=got),
                             node_id=self.id, code="param_range", param=p.name, settings=True, fixes=fixes)

    # -- shape helpers ----------------------------------------------------- #
    def _require_shape(self, in_shape: Shape | None, ndim: int | None = None, what: str = "") -> Shape:
        """Validate the incoming shape, raising :class:`ShapeError` with node
        context on mismatch (clear message instead of a deep torch crash)."""
        if in_shape is None:
            raise ShapeError(tr("{type_name} “{id}” expects an input but has none", type_name=self.type_name, id=self.id), node_id=self.id,
                             code="no_connection")
        if ndim is not None and len(in_shape) != ndim:
            extra = f" {tr(what)}" if what else ""
            raise ShapeError(
                tr("{type_name} “{id}” reads {v}{extra}, but receives {in_shape}", type_name=self.type_name, id=self.id, v=tr(RANK_WORDS[ndim]) if ndim in RANK_WORDS else tr("data with {n} axes", n=ndim), extra=extra, in_shape=describe_shape(in_shape)),
                node_id=self.id,
                code="wrong_rank",
                facts={"want_rank": ndim, "got": list(in_shape)},
            )
        return in_shape

    # -- several inputs (Stage 19) ------------------------------------------ #
    def input_ports(self) -> tuple[str, ...]:
        """The names of this layer's inputs when it takes several; empty when it takes one."""
        return type(self).ports

    def check_port(self, index: int, shape: Shape) -> Shape:
        """Check what arrives at one input; raise :class:`ShapeError` when it cannot be used."""
        return tuple(shape)

    def port_examples(self, index: int) -> list[Shape]:
        """Shapes the ``index``-th input takes with this layer's settings — what a fix gives a new Input
        for it (tried before the usual ones). Empty: the usual ones do."""
        return []

    def near_shapes(self, shape: Shape) -> list[Shape]:
        """27.12 — shapes near ``shape`` that this single-input layer takes with its settings, best first: what a
        learnable projection on its connection may aim at when nothing simpler fits. Empty: none known."""
        return []

    def out_shape_ports(self, shapes: list[Shape]) -> Shape:  # pragma: no cover - overridden
        raise NotImplementedError

    def build_ports(self, shapes: list[Shape]) -> Optional[nn.Module]:  # pragma: no cover - overridden
        raise NotImplementedError

    # -- to implement ------------------------------------------------------ #
    @abstractmethod
    def out_shape(self, in_shape: Shape | None) -> Shape:
        ...

    @abstractmethod
    def build(self, in_shape: Shape | None) -> Optional[nn.Module]:
        ...

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"{type(self).__name__}(id={self.id!r}, params={self.params!r})"
