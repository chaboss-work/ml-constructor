"""Pooling layers — down-sample a (C,H,W) feature map over its spatial dims."""

from __future__ import annotations

import torch.nn as nn

from .. import fixes as fx
from ..i18n import tr
from ..registry import register
from ..schema import ParamDef
from ..shapes import Shape, ShapeError
from .conv import window_fixes
from .base import LayerNode


class _Pool2d(LayerNode):
    category = "pool"

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [
            ParamDef(name="kernel_size", type="int", default=2, min=1, label="Kernel"),
            ParamDef(name="stride", type="int", default=2, min=1, label="Stride"),
            ParamDef(name="padding", type="int", default=0, min=0, label="Padding"),
        ]

    def _geom(self):
        return int(self.p("kernel_size", 2)), int(self.p("stride", 2)), int(self.p("padding", 0))

    def out_shape(self, in_shape: Shape | None) -> Shape:
        c, h, w = self._require_shape(in_shape, ndim=3, what="(C,H,W)")
        k, s, p = self._geom()
        if p > k // 2:  # Stage 38: PyTorch refuses it only when the network runs
            raise ShapeError(
                tr("{type_name} “{id}”: padding {p} is more than half of the {k}×{k} window — it can be at most {half}", type_name=self.type_name, id=self.id, p=p, k=k, half=k // 2),
                node_id=self.id, code="param_range", param="padding", settings=True,
                fixes=[fx.set_param(self.id, "padding", k // 2, tr("Set padding to {v}", v=k // 2))],
            )
        ho = (h + 2 * p - k) // s + 1
        wo = (w + 2 * p - k) // s + 1
        if ho <= 0 or wo <= 0:
            raise ShapeError(
                tr("{type_name} “{id}”: a {k}×{k} window does not fit in the {h}×{w} picture arriving — nothing would be left", type_name=self.type_name, id=self.id, k=k, h=h, w=w), code="too_small", param="kernel_size",
                fixes=window_fixes(self.id, h, w, k, s, p),
            )
        return (c, ho, wo)


@register("MaxPool2d")
class MaxPool2dNode(_Pool2d):
    """2-D max pooling."""

    label = "MaxPool2d"

    def build(self, in_shape: Shape | None) -> nn.Module:
        self._require_shape(in_shape, ndim=3, what="(C,H,W)")
        k, s, p = self._geom()
        return nn.MaxPool2d(kernel_size=k, stride=s, padding=p)


@register("AvgPool2d")
class AvgPool2dNode(_Pool2d):
    """2-D average pooling."""

    label = "AvgPool2d"

    def build(self, in_shape: Shape | None) -> nn.Module:
        self._require_shape(in_shape, ndim=3, what="(C,H,W)")
        k, s, p = self._geom()
        return nn.AvgPool2d(kernel_size=k, stride=s, padding=p)


@register("AdaptiveAvgPool2d")
class AdaptiveAvgPool2dNode(LayerNode):
    """2-D adaptive average pooling to a fixed (H,W) output size."""

    category = "pool"
    label = "AdaptiveAvgPool2d"

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [ParamDef(name="output_size", type="intlist", default=[1, 1], label="Output size (H,W)")]

    def _size(self):
        sz = self.p("output_size", [1, 1])
        if isinstance(sz, int):
            size = (int(sz), int(sz))
        elif isinstance(sz, (list, tuple, str)) and len(sz) == 0:  # Stage 38: an empty size was a server error
            size = (0, 0)
        else:
            size = (int(sz[0]), int(sz[-1]))
        if min(size) < 1:
            raise ShapeError(
                tr("{type_name} “{id}”: the output size must be at least 1×1, got {v}", type_name=self.type_name, id=self.id, v=sz),
                node_id=self.id, code="param_range", param="output_size", settings=True,
                fixes=[fx.set_param(self.id, "output_size", [1, 1], tr("Set the output size to 1×1"))],
            )
        return size

    def out_shape(self, in_shape: Shape | None) -> Shape:
        c, _h, _w = self._require_shape(in_shape, ndim=3, what="(C,H,W)")
        oh, ow = self._size()
        return (c, oh, ow)

    def build(self, in_shape: Shape | None) -> nn.Module:
        self._require_shape(in_shape, ndim=3, what="(C,H,W)")
        return nn.AdaptiveAvgPool2d(self._size())
