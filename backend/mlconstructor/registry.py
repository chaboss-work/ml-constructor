"""The layer registry.

Every layer class registers itself with :func:`register` so the rest of the
system can look it up by its graph ``type`` string and the UI can enumerate the
whole palette via :func:`catalog`. This decoupling is what lets "one class per
layer" scale: adding a layer is dropping a new file in ``layers/`` — no central
list to edit.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Callable

from .i18n import tr, tr_opt
from .schema import LayerInfo

if TYPE_CHECKING:  # avoid an import cycle at runtime (base imports this module)
    from .layers.base import LayerNode

LAYER_REGISTRY: dict[str, "type[LayerNode]"] = {}


def register(type_name: str) -> Callable[[type], type]:
    """Class decorator: register a :class:`LayerNode` under ``type_name``."""

    def deco(cls: type) -> type:
        cls.type_name = type_name
        if type_name in LAYER_REGISTRY:
            raise RuntimeError(f"duplicate layer type registered: {type_name!r}")
        LAYER_REGISTRY[type_name] = cls
        return cls

    return deco


def get_layer_cls(type_name: str) -> "type[LayerNode]":
    try:
        return LAYER_REGISTRY[type_name]
    except KeyError:
        known = ", ".join(sorted(LAYER_REGISTRY)) or "(none loaded)"
        raise KeyError(tr("unknown layer type {type_name!r}; known: {known}", type_name=type_name, known=known)) from None


def summary(doc: str | None) -> str:
    """A layer's one-line description: the first sentence of its docstring, whole (the docstring may
    wrap it over several lines)."""
    para = " ".join(ln.strip() for ln in (doc or "").strip().split("\n\n")[0].split("\n"))
    m = re.search(r"(?<!\be\.g)(?<!\bi\.e)\.(?=\s|$)", para)
    return para[: m.end()] if m else para


def catalog() -> list[LayerInfo]:
    """The full palette the UI draws from (``GET /layers``)."""
    from .formula import PARENTS  # Stage 31: an activation as a formula (no import cycle at load)
    from .guide import LAYER_GUIDE  # Stage 31 (addition): the hint on hover

    infos: list[LayerInfo] = []
    for name, cls in sorted(LAYER_REGISTRY.items()):
        infos.append(
            LayerInfo(
                type=name,
                category=cls.category,
                label=tr(cls.label) if cls.label else name,  # a descriptive label is translated, a type name stays
                doc=tr(summary(cls.__doc__)),  # Stage 24: the first sentence, whole, in the request's language
                params=[p.model_copy(update={"label": tr_opt(p.label), "help": tr_opt(p.help),
                                             "choice_labels": [tr(c) for c in p.choice_labels] if p.choice_labels else None})
                        for p in cls.param_defs()],
                inputs=list(cls.ports),  # Stage 23: a several-input layer's inputs
                formula=({"formula": PARENTS[name][0], "coeffs": PARENTS[name][1]} if name in PARENTS else None),
                pros=tr(LAYER_GUIDE[name][0]) if name in LAYER_GUIDE else "",
                use=tr(LAYER_GUIDE[name][1]) if name in LAYER_GUIDE else "",
            )
        )
    return infos
