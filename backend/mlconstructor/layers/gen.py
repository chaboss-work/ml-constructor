"""Layers of today's image, 3D, speech and vision models (Stage 19).

Graph nodes for the blocks in :mod:`mlconstructor.gen_modules`: patch embeddings
and position tables (ViT, CLIP, DiT), pre-norm attention / cross-attention / MLP
blocks (ViT, CLIP, Whisper), the diffusion parts — timestep embedding, adaptive
norm, DiT and FLUX blocks, Stable Diffusion's U-Net and VAE, adding noise and
predicting the clean latent —, the triplane parts of a 3-D generator (TripoSR),
CLIP's similarity, and small generic layers: Conv1d, Conv3d, Upsample, SiLU,
Transpose, Slice tokens.

Several of them take more than one input — a U-Net reads a noisy latent, a
timestep and a text. Their inputs (``ports``) arrive in the order the connections
were made: the first connection feeds the first port, and so on.
"""

from __future__ import annotations

import math

import torch.nn as nn

from ..i18n import N_, tr
from .. import fixes as fx
from .. import gen_modules as G
from ..registry import register
from ..schema import ParamDef
from ..shapes import Shape, ShapeError
from .base import LayerNode
from .llm import _where


def _fmt(shape) -> str:
    return "×".join(str(int(d)) for d in shape) if shape else "()"


_EPS5 = ParamDef(name="eps", type="float", default=1e-5, min=0.0, label="Norm epsilon")
_EPS6 = ParamDef(name="eps", type="float", default=1e-6, min=0.0, label="Norm epsilon")


class _Gen(LayerNode):
    """Helpers shared by the Stage 19 layers."""

    def _fail(self, msg: str, hint: str | None = None, *, code: str = "settings_conflict", param: str | None = None,
              fixes: list | None = None):
        """The layer's own settings clash: no connection transform can help."""
        raise ShapeError(tr("{label} ({where}): {msg}", label=tr(self.label), where=_where(self.id), msg=msg), node_id=self.id, hint=hint, settings=True,
                         code=code, param=param, fixes=fixes)

    def _bad(self, msg: str, hint: str | None = None, *, code: str = "wrong_shape", param: str | None = None,
             fixes: list | None = None):
        """What arrives does not fit (a connection transform might make it fit)."""
        raise ShapeError(tr("{label} ({where}): {msg}", label=tr(self.label), where=_where(self.id), msg=msg), node_id=self.id, hint=hint, code=code,
                         param=param, fixes=fixes)

    def _int(self, name: str, default: int, low: int = 1) -> int:
        v = int(self.p(name, default))
        if v < low:
            self._fail(tr("{name} must be at least {low}, got {v}", name=name, low=low, v=v), code="param_range", param=name,
                       fixes=[fx.set_param(self.id, name, low)])
        return v

    def _choice(self, name: str, default: str, choices: tuple[str, ...]) -> str:
        v = str(self.p(name, default))
        if v not in choices:
            self._fail(tr("{name} must be one of {choices}, got {v!r}", name=name, choices=', '.join(choices), v=v), code="param_choice", param=name,
                       fixes=[fx.set_param(self.id, name, c) for c in choices[:3]])
        return v

    def _ints(self, name: str, default: list[int]) -> list[int]:
        raw = self.p(name, default)
        try:
            vals = [int(v) for v in raw]
        except (TypeError, ValueError):
            self._fail(tr("{name} must be a list of whole numbers, got {raw!r}", name=name, raw=raw), code="param_list", param=name,
                       fixes=[fx.set_param(self.id, name, list(default), tr("Set {name} back to {v}", name=name, v=', '.join(map(str, default))))])
        if not vals:
            self._fail(tr("{name} must not be empty", name=name), code="param_list", param=name,
                       fixes=[fx.set_param(self.id, name, list(default), tr("Set {name} back to {v}", name=name, v=', '.join(map(str, default))))])
        return vals


class _Ported(_Gen):
    """A layer with several named inputs (``ports``), arriving in connection order."""

    def _needs_ports(self):
        ports = self.input_ports()
        raise ShapeError(
            tr("{label} ({id}) takes {ports} inputs: {ports2}", label=tr(self.label), id=_where(self.id), ports=len(ports), ports2=', '.join(ports)),
            node_id=self.id,
            code="ports_count",
            hint=tr("Connect them in this order: {ports}.", ports=' → '.join(ports)),
        )

    def out_shape(self, in_shape: Shape | None) -> Shape:
        self._needs_ports()

    def build(self, in_shape: Shape | None):
        self._needs_ports()

    def _rank(self, index: int, shape: Shape, ndim: int, what: str) -> Shape:
        if len(shape) != ndim:
            self._bad(tr("its input “{port}” must be {what}, got {shape}", port=self.input_ports()[index], what=what, shape=_fmt(shape)), code="wrong_rank")
        return tuple(int(d) for d in shape)

    def _one_number(self, index: int, shape: Shape) -> Shape:
        if math.prod(int(d) for d in shape) != 1:
            self._bad(tr("its input “{v}” is one number per example (Input [1]), got {shape}", v=self.input_ports()[index], shape=_fmt(shape)),
                      code="wrong_rank")
        return tuple(int(d) for d in shape)


# --------------------------------------------------------------------------- #
# Vision: patches, positions, CLIP's similarity
# --------------------------------------------------------------------------- #
@register("PatchEmbed")
class PatchEmbedNode(_Gen):
    """Cuts an image into patches, one token per patch, with an optional class
    token and position table — how ViT, CLIP, DiT and DINO read a picture.
    (C, H, W) -> (N, dim)."""

    category = "vision"
    label = "Patch embedding"

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [
            ParamDef(name="patch_size", type="int", default=16, min=1, label="Patch size"),
            ParamDef(name="dim", type="int", default=768, min=1, label="Token size"),
            ParamDef(name="cls_token", type="bool", default=False, label="Class token in front (ViT, CLIP)"),
            ParamDef(name="position", type="str", default="learned", label="Position table",
                     help="learned (ViT, CLIP); sincos = DiT's fixed sine-cosine table; none",
                     choices=["learned", "sincos", "none"]),
            ParamDef(name="pos_grid", type="int", default=0, min=0, label="Table made for a grid of",
                     help="0 = the image's grid. DINO's table is for 14×14 patches; a bigger image gets it resized."),
            ParamDef(name="bias", type="bool", default=True, label="Bias", help="CLIP's patch convolution has none"),
        ]

    def _geom(self, in_shape: Shape | None):
        c, h, w = self._require_shape(in_shape, ndim=3, what=N_("(C, H, W): an image"))
        p = self._int("patch_size", 16)
        if h % p or w % p:
            self._bad(tr("the image {h}×{w} does not split into {p}×{p} patches", h=h, w=w, p=p),
                      hint=tr("Pick a patch size that divides the image's height and width."), code="not_divisible",
                      param="patch_size",
                      fixes=fx.divisor_fixes(self, "patch_size", h, p, ("patch", N_(" a side")), also=w))
        gh, gw = h // p, w // p
        pos = self._choice("position", "learned", ("learned", "sincos", "none"))
        if pos != "none" and gh != gw:
            self._bad(tr("a position table needs a square grid of patches, got {gh}×{gw}", gh=gh, gw=gw), param="position",
                      fixes=[fx.set_param(self.id, "position", "none", tr("Use no position table (position: none)"))])
        return int(c), p, gh, gw, pos, int(self.p("pos_grid", 0) or 0)

    def out_shape(self, in_shape: Shape | None) -> Shape:
        _c, _p, gh, gw, _pos, _g = self._geom(in_shape)
        return (gh * gw + (1 if bool(self.p("cls_token", False)) else 0), self._int("dim", 768))

    def build(self, in_shape: Shape | None) -> nn.Module:
        c, p, gh, _gw, pos, pos_grid = self._geom(in_shape)
        return G.PatchEmbed(c, self._int("dim", 768), p, gh, bool(self.p("cls_token", False)), pos,
                            bool(self.p("bias", True)), pos_grid)


@register("Unpatchify")
class UnpatchifyNode(_Gen):
    """Patch tokens back into an image — the inverse of a patch embedding (DiT's
    last step). (N, patch·patch·C) -> (C, H, W); the N patches form a square, or a
    rectangle of ``rows`` rows (27.12: a picture that is not square, back as it was)."""

    category = "vision"
    label = "Unpatchify"

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [
            ParamDef(name="patch_size", type="int", default=2, min=1, label="Patch size"),
            ParamDef(name="channels", type="int", default=4, min=1, label="Image channels"),
            ParamDef(name="rows", type="int", default=0, min=0, label="Rows of patches",
                     help="0 = as many rows as columns: a square picture"),
        ]

    def _grid(self, n: int) -> tuple[int, int]:
        """How the N patches lie: rows and columns."""
        rows = self._int("rows", 0, low=0)
        if rows:
            if n % rows:
                self._bad(tr("{n} patches do not split into {rows} equal rows", n=n, rows=rows),
                          hint=tr("Pick a number of rows that divides the number of patches, or 0 for a square."), param="rows")
            return rows, n // rows
        g = math.isqrt(n)
        if g * g != n:
            self._bad(tr("{n} patches do not form a square: that takes {a} or {b}", n=n, a=g * g, b=(g + 1) ** 2), param="rows",
                      hint=tr("Set “Rows of patches” to put them together as a rectangle, or make the picture square before it is cut into patches."))
        return g, g

    def near_shapes(self, shape: Shape) -> list[Shape]:
        size, rows = self._int("patch_size", 2) ** 2 * self._int("channels", 4), self._int("rows", 0, low=0)
        numbers = math.prod(int(d) for d in shape)
        n = int(shape[0]) if len(shape) == 2 else math.ceil(numbers / size)
        side = math.isqrt(n) + (math.isqrt(n) ** 2 < n)
        near = [(math.ceil(n / rows) * rows if rows else side * side, size)]  # never fewer tokens than arrive
        same = numbers // size if numbers % size == 0 else 0  # and as many tokens as the same numbers make
        if same and same != near[0][0] and (same % rows == 0 if rows else math.isqrt(same) ** 2 == same):
            near.append((same, size))
        return near

    def out_shape(self, in_shape: Shape | None) -> Shape:
        n, f = self._require_shape(in_shape, ndim=2, what=N_("(N, patch·patch·C): patch tokens"))
        p, c = self._int("patch_size", 2), self._int("channels", 4)
        if f != p * p * c:
            self._bad(tr("each token must hold {p}×{p}×{c} = {v} numbers (patch × patch × channels), got {f}", p=p, c=c, v=p * p * c, f=f),
                      hint=tr("Set the channels so that patch × patch × channels equals the token size."))
        gh, gw = self._grid(int(n))
        return (c, gh * p, gw * p)

    def build(self, in_shape: Shape | None) -> nn.Module:
        self.out_shape(in_shape)
        return G.Unpatchify(self._int("patch_size", 2), self._int("channels", 4), self._int("rows", 0, low=0))


@register("PositionEmbedding")
class PositionEmbeddingNode(_Gen):
    """Adds a position table to a (L, D) sequence: learned (CLIP's text encoder,
    Whisper's decoder) or fixed sinusoids (Whisper's encoder). Shape-preserving."""

    category = "sequence"
    label = "Position embedding"

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [
            ParamDef(name="length", type="int", default=0, min=0, label="Table length",
                     help="0 = the sequence's length; a longer table also serves shorter sequences"),
            ParamDef(name="kind", type="str", default="learned", label="Kind",
                     help="learned, or fixed sinusoids (Whisper's encoder)", choices=["learned", "sinusoidal"]),
        ]

    def _dims(self, in_shape: Shape | None):
        length, dim = self._require_shape(in_shape, ndim=2, what=tr("(L, D): a sequence of token vectors"))
        n = int(self.p("length", 0) or 0)
        if n and n < length:
            self._fail(tr("the table has {n} positions, but the sequence is {length} long", n=n, length=length),
                       hint=tr("Make the table at least as long as the sequence (0 = the same length)."), param="length",
                       fixes=[fx.set_param(self.id, "length", 0, tr("Set the table length to 0 (the sequence's length)")),
                              fx.set_param(self.id, "length", int(length), tr("Set the table length to {length}", length=length))])
        return int(length), int(dim), n or int(length), self._choice("kind", "learned", ("learned", "sinusoidal"))

    def out_shape(self, in_shape: Shape | None) -> Shape:
        length, dim, _n, _k = self._dims(in_shape)
        return (length, dim)

    def build(self, in_shape: Shape | None) -> nn.Module:
        _length, dim, n, kind = self._dims(in_shape)
        return G.PositionEmbedding(n, dim, kind)


@register("Similarity")
class SimilarityNode(_Ported):
    """CLIP's score for an image and a text: the cosine of their embeddings times a
    learned temperature. Two vectors of the same size -> one number."""

    category = "vision"
    label = "Similarity (CLIP)"
    ports = ("image", "text")

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [ParamDef(name="logit_scale", type="float", default=2.6592, label="Temperature (log)",
                         help="The score is the cosine times e^this; CLIP starts at log(1 / 0.07) = 2.6592")]

    def check_port(self, index: int, shape: Shape) -> Shape:
        return self._rank(index, shape, 1, tr("a vector (an embedding)"))

    def out_shape_ports(self, shapes: list[Shape]) -> Shape:
        a, b = (self.check_port(i, s) for i, s in enumerate(shapes))
        if a != b:
            self._bad(tr("the image and the text embeddings must have the same size, got {a} and {b}", a=a[0], b=b[0]),
                      hint=tr("Give both projections the same output size."))
        return (1,)

    def build_ports(self, shapes: list[Shape]) -> nn.Module:
        self.out_shape_ports(shapes)
        return G.Similarity(float(self.p("logit_scale", 2.6592)))


# --------------------------------------------------------------------------- #
# Transformer blocks with a pre-norm and a residual (ViT, CLIP, Whisper)
# --------------------------------------------------------------------------- #
def _heads(node: _Gen, dim: int) -> int:
    heads = node._int("heads", 8)
    if dim % heads:
        node._fail(tr("token size {dim} does not split into {heads} heads", dim=dim, heads=heads),
                   hint=tr("Pick a head count that divides the token size."), code="not_divisible", param="heads",
                   fixes=fx.divisor_fixes(node, "heads", dim, heads, ("number", N_(" per head"))))
    return heads


@register("AttentionBlock")
class AttentionBlockNode(_Gen):
    """Pre-norm multi-head self-attention with a residual — the attention of ViT,
    CLIP and Whisper: x + attention(LayerNorm(x)). Shape-preserving over (L, D)."""

    category = "attention"
    label = "Attention block"

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [
            ParamDef(name="heads", type="int", default=8, min=1, label="Heads"),
            ParamDef(name="causal", type="bool", default=False, label="Causal (only earlier tokens)",
                     help="On for text that is read left to right (CLIP's text encoder, Whisper's decoder)"),
            ParamDef(name="k_bias", type="bool", default=True, label="Bias on keys", help="Off in Whisper"),
            _EPS5,
        ]

    def out_shape(self, in_shape: Shape | None) -> Shape:
        length, dim = self._require_shape(in_shape, ndim=2, what=tr("(L, D): a sequence of token vectors"))
        _heads(self, int(dim))
        return (int(length), int(dim))

    def build(self, in_shape: Shape | None) -> nn.Module:
        _length, dim = self.out_shape(in_shape)
        return G.AttentionBlock(dim, _heads(self, dim), bool(self.p("causal", False)), bool(self.p("k_bias", True)),
                                float(self.p("eps", 1e-5)))


@register("CrossAttentionBlock")
class CrossAttentionBlockNode(_Ported):
    """Pre-norm cross-attention with a residual: the tokens ask, another sequence
    (the context) answers — how Whisper's decoder reads the audio.
    Inputs: tokens (L, D), then the context (L', D')."""

    category = "attention"
    label = "Cross-attention block"
    ports = ("tokens", "context")

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [
            ParamDef(name="heads", type="int", default=8, min=1, label="Heads"),
            ParamDef(name="k_bias", type="bool", default=True, label="Bias on keys", help="Off in Whisper"),
            _EPS5,
        ]

    def check_port(self, index: int, shape: Shape) -> Shape:
        return self._rank(index, shape, 2, tr("a sequence (L, D)"))

    def out_shape_ports(self, shapes: list[Shape]) -> Shape:
        x, _ctx = (self.check_port(i, s) for i, s in enumerate(shapes))
        _heads(self, x[1])
        return x

    def build_ports(self, shapes: list[Shape]) -> nn.Module:
        x = self.out_shape_ports(shapes)
        return G.CrossAttentionBlock(x[1], int(shapes[1][1]), _heads(self, x[1]), bool(self.p("k_bias", True)),
                                     float(self.p("eps", 1e-5)))


_GELU_KINDS = ["gelu", "gelu_tanh", "quick_gelu", "silu"]


@register("MLPBlock")
class MLPBlockNode(_Gen):
    """Pre-norm feed-forward with a residual: x + fc2(act(fc1(LayerNorm(x)))) — GELU
    in ViT and Whisper, quick GELU in CLIP. Works on the last axis."""

    category = "attention"
    label = "MLP block"

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [
            ParamDef(name="hidden", type="int", default=2048, min=1, label="Hidden size"),
            ParamDef(name="activation", type="str", default="gelu", label="Activation",
                     help="gelu (ViT, Whisper), quick_gelu (CLIP), gelu_tanh (DiT), silu", choices=_GELU_KINDS),
            _EPS5,
        ]

    def out_shape(self, in_shape: Shape | None) -> Shape:
        sh = self._require_shape(in_shape)
        self._choice("activation", "gelu", tuple(_GELU_KINDS))
        return sh

    def build(self, in_shape: Shape | None) -> nn.Module:
        sh = self.out_shape(in_shape)
        return G.MLPBlock(int(sh[-1]), self._int("hidden", 2048), str(self.p("activation", "gelu")),
                          float(self.p("eps", 1e-5)))


# --------------------------------------------------------------------------- #
# Diffusion: timesteps, conditions, DiT / FLUX blocks, the U-Net and the VAE
# --------------------------------------------------------------------------- #
@register("TimestepEmbedding")
class TimestepEmbeddingNode(_Gen):
    """A diffusion timestep as a vector: sinusoidal features, then Linear - SiLU -
    Linear (DiT, FLUX). One number (Input [1]) -> (dim,)."""

    category = "diffusion"
    label = "Timestep embedding"

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [
            ParamDef(name="dim", type="int", default=256, min=1, label="Vector size"),
            ParamDef(name="freq_dim", type="int", default=256, min=2, label="Sinusoid features"),
            ParamDef(name="time_factor", type="float", default=1.0, label="Time factor",
                     help="FLUX: 1000 (its timesteps run from 0 to 1)"),
        ]

    def out_shape(self, in_shape: Shape | None) -> Shape:
        sh = self._require_shape(in_shape)
        if math.prod(int(d) for d in sh) != 1:
            self._bad(tr("it takes one number per example — the timestep, Input [1] — got {sh}", sh=_fmt(sh)))
        return (self._int("dim", 256),)

    def build(self, in_shape: Shape | None) -> nn.Module:
        (dim,) = self.out_shape(in_shape)
        return G.TimestepEmbedding(dim, self._int("freq_dim", 256, low=2), float(self.p("time_factor", 1.0)))


@register("AdaLayerNorm")
class AdaLayerNormNode(_Ported):
    """Adaptive layer norm: normalize the tokens, then shift and scale them by
    amounts computed from a condition vector — DiT's and FLUX's final norm.
    Inputs: tokens, then the condition (D,)."""

    category = "diffusion"
    label = "Adaptive LayerNorm"
    ports = ("tokens", "condition")

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [_EPS6]

    def check_port(self, index: int, shape: Shape) -> Shape:
        if index == 1:
            return self._rank(1, shape, 1, tr("a vector (the condition)"))
        if not shape:
            self._bad(tr("its input “tokens” is empty"))
        if len(shape) > 2:  # Stage 39: a picture C×H×W would not line up with the shift and the scale
            self._bad(tr("its input “{port}” must be {what}, got {shape}", port=self.input_ports()[0],
                         what=tr("a vector (D) or a sequence of tokens (L, D)"), shape=_fmt(shape)), code="wrong_rank")
        return tuple(int(d) for d in shape)

    def out_shape_ports(self, shapes: list[Shape]) -> Shape:
        return self.check_port(0, shapes[0])

    def build_ports(self, shapes: list[Shape]) -> nn.Module:
        x, c = self.check_port(0, shapes[0]), self.check_port(1, shapes[1])
        return G.AdaLayerNorm(x[-1], c[0], float(self.p("eps", 1e-6)))


class _CondBlock(_Ported):
    """A transformer block over (L, D) tokens steered by a condition vector."""

    category = "diffusion"
    ports = ("tokens", "condition")

    def check_port(self, index: int, shape: Shape) -> Shape:
        if index == 1:
            return self._rank(1, shape, 1, tr("a vector (the condition: timestep, class, text)"))
        return self._rank(0, shape, 2, tr("a sequence of tokens (L, D)"))


@register("DiTBlock")
class DiTBlockNode(_CondBlock):
    """A DiT block: self-attention and an MLP, each steered by the condition (the
    timestep and the class) through adaLN-Zero. Inputs: tokens, then the condition."""

    label = "DiT block"

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [
            ParamDef(name="heads", type="int", default=16, min=1, label="Heads"),
            ParamDef(name="mlp_ratio", type="float", default=4.0, min=0.1, label="MLP width (× token size)"),
            _EPS6,
        ]

    def out_shape_ports(self, shapes: list[Shape]) -> Shape:
        x, _c = (self.check_port(i, s) for i, s in enumerate(shapes))
        _heads(self, x[1])
        return x

    def build_ports(self, shapes: list[Shape]) -> nn.Module:
        x = self.out_shape_ports(shapes)
        return G.DiTBlock(x[1], int(shapes[1][0]), _heads(self, x[1]), float(self.p("mlp_ratio", 4.0)),
                          float(self.p("eps", 1e-6)))


class _FluxNode(_CondBlock):
    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [
            ParamDef(name="heads", type="int", default=24, min=1, label="Heads"),
            ParamDef(name="head_dim", type="int", default=128, min=2, label="Head size"),
            ParamDef(name="txt_len", type="int", default=512, min=0, label="Text tokens in front",
                     help="The sequence is [text; image]: how many of its first tokens are the text"),
            ParamDef(name="mlp_ratio", type="float", default=4.0, min=0.1, label="MLP width (× token size)"),
            ParamDef(name="axes", type="intlist", default=[16, 56, 56], label="Rotary axes",
                     help="How the head size splits between the position axes (time, row, column); adds up to the head size"),
            ParamDef(name="theta", type="float", default=10000.0, min=1.0, label="RoPE base"),
        ]

    def _geom(self, shapes: list[Shape]) -> dict:
        x, c = (self.check_port(i, s) for i, s in enumerate(shapes))
        heads, head_dim = self._int("heads", 24), self._int("head_dim", 128, low=2)
        txt_len, axes = self._int("txt_len", 512, low=0), self._ints("axes", [16, 56, 56])
        if sum(axes) != head_dim or any(a % 2 or a < 2 for a in axes):
            self._fail(tr("the rotary axes {axes} must be even and add up to the head size {head_dim}", axes=axes, head_dim=head_dim),
                       hint=tr("E.g. 16, 56, 56 for heads of 128."))
        if txt_len >= x[0]:
            self._bad(tr("the sequence has {x} tokens, not more than its {txt_len} text tokens", x=x[0], txt_len=txt_len),
                      hint=tr("Join the text and the image tokens first (Concat), and set the number of text tokens."))
        return dict(dim=x[1], cond_dim=c[0], heads=heads, head_dim=head_dim, txt_len=txt_len,
                    mlp_ratio=float(self.p("mlp_ratio", 4.0)), axes_dims=axes, theta=float(self.p("theta", 10000.0)))

    def out_shape_ports(self, shapes: list[Shape]) -> Shape:
        self._geom(shapes)
        return tuple(int(d) for d in shapes[0])

    def port_examples(self, index: int) -> list[Shape]:
        if index == 0:  # more tokens than the text ones in front: the text, then a 4×4 image
            return [(self._int("txt_len", 512, low=0) + 16, 64)]
        return []


@register("DoubleStreamBlock")
class DoubleStreamBlockNode(_FluxNode):
    """FLUX's double-stream block: text and image tokens keep their own weights but
    attend jointly over one sequence [text; image]. Inputs: the joint tokens, then
    the condition (timestep + pooled text)."""

    label = "Double-stream block (FLUX)"

    def build_ports(self, shapes: list[Shape]) -> nn.Module:
        return G.DoubleStreamBlock(**self._geom(shapes))


@register("SingleStreamBlock")
class SingleStreamBlockNode(_FluxNode):
    """FLUX's single-stream block: one set of weights for the whole [text; image]
    sequence, attention and MLP side by side. Inputs: tokens, then the condition."""

    label = "Single-stream block (FLUX)"

    def build_ports(self, shapes: list[Shape]) -> nn.Module:
        return G.SingleStreamBlock(**self._geom(shapes))


def _levels(node: _Gen, name: str, default: list[int], groups: int) -> list[int]:
    chans = node._ints(name, default)
    for ch in chans:
        if ch < 1 or ch % groups:
            node._fail(tr("every level's channels must divide by the {groups} norm groups, got {chans}", groups=groups, chans=chans),
                       hint=tr("Use multiples of the group count (e.g. 32: 128, 256, 512)."), code="not_divisible",
                       param="groups",
                       fixes=fx.divisor_fixes(node, "groups", min(c for c in chans if c >= 1) if any(
                           c >= 1 for c in chans) else 1, groups, ("channel", N_(" a group at the narrowest level"))))
    return chans


@register("UNet2D")
class UNet2DNode(_Ported):
    """Stable Diffusion's denoiser: from a noisy latent, its timestep and a context
    it predicts the noise. Levels of ResNet blocks go down and back up with skip
    connections across; transformers read the context by cross-attention.
    Inputs: the latent (C, H, W), the timestep, the context (L, D) — the text from a
    text encoder, or a class embedding (a digit to draw)."""

    category = "diffusion"
    label = "U-Net (Stable Diffusion)"
    ports = ("latent", "timestep", "context")

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [
            ParamDef(name="out_channels", type="int", default=4, min=1, label="Out channels"),
            ParamDef(name="block_channels", type="intlist", default=[320, 640, 1280, 1280], label="Channels per level"),
            ParamDef(name="layers_per_block", type="int", default=2, min=1, label="ResNet blocks per level"),
            ParamDef(name="attention_levels", type="intlist", default=[1, 1, 1, 0], label="Cross-attention per level",
                     help="1 = the level reads the text (transformer blocks), 0 = convolutions only"),
            ParamDef(name="heads", type="int", default=8, min=1, label="Heads"),
            ParamDef(name="groups", type="int", default=32, min=1, label="Norm groups"),
        ]

    def check_port(self, index: int, shape: Shape) -> Shape:
        if index == 0:
            return self._rank(0, shape, 3, tr("a latent image (C, H, W)"))
        if index == 1:
            return self._one_number(1, shape)
        if len(shape) == 1:  # one vector: a class, added to the timestep's embedding too
            return tuple(int(d) for d in shape)
        return self._rank(2, shape, 2, tr("a context (L, D) — the text from a text encoder — or one vector (a class)"))

    def _geom(self, shapes: list[Shape]) -> dict:
        lat, _t, txt = (self.check_port(i, s) for i, s in enumerate(shapes))
        groups = self._int("groups", 32)
        chans = _levels(self, "block_channels", [320, 640, 1280, 1280], groups)
        attn = self._ints("attention_levels", [1, 1, 1, 0])
        if len(attn) != len(chans):
            even = (attn + [attn[-1] if attn else 0] * len(chans))[:len(chans)]
            self._fail(tr("{levels} levels but {flags} cross-attention flags", levels=len(chans), flags=len(attn)),
                       hint=tr("Give one 0/1 flag per level."), param="attention_levels",
                       fixes=[fx.set_param(self.id, "attention_levels", even,
                                           tr("Use one flag per level: {v}", v=', '.join(map(str, even))))])
        heads = self._int("heads", 8)
        for ch in chans:
            if ch % heads:
                common = chans[0]
                for other in chans[1:]:
                    from math import gcd
                    common = gcd(common, other)
                self._fail(tr("channels {ch} do not split into {heads} heads", ch=ch, heads=heads), hint=tr("Use a head count that divides every level."),
                           code="not_divisible", param="heads",
                           fixes=fx.divisor_fixes(self, "heads", common, heads, ("channel", N_(" a head at the narrowest level"))))
        factor = 2 ** (len(chans) - 1)
        if lat[1] % factor or lat[2] % factor:
            self._bad(tr("the latent {lat}×{lat2} must divide by {factor} (it is halved {v} times)", lat=lat[1], lat2=lat[2], factor=factor, v=len(chans) - 1),
                      hint=tr("Use a latent size that is a multiple of that, or fewer levels."))
        geom = dict(in_channels=lat[0], out_channels=self._int("out_channels", 4), block_channels=chans,
                    layers_per_block=self._int("layers_per_block", 2), attention_levels=[1 if a else 0 for a in attn],
                    heads=heads, context_dim=txt[-1], groups=groups)
        if len(txt) == 1:
            geom["class_dim"] = txt[0]
        return geom

    def out_shape_ports(self, shapes: list[Shape]) -> Shape:
        g = self._geom(shapes)
        return (g["out_channels"], int(shapes[0][1]), int(shapes[0][2]))

    def build_ports(self, shapes: list[Shape]) -> nn.Module:
        return G.UNet2DCondition(**self._geom(shapes))


class _VAENode(_Gen):
    category = "diffusion"

    @classmethod
    def _common(cls) -> list[ParamDef]:
        return [
            ParamDef(name="block_channels", type="intlist", default=[128, 256, 512, 512], label="Channels per level"),
            ParamDef(name="layers_per_block", type="int", default=2, min=1, label="ResNet blocks per level"),
            ParamDef(name="groups", type="int", default=32, min=1, label="Norm groups"),
            # Stage 38: above 0 — the decoder divides the latent by it
            ParamDef(name="scaling", type="float", default=0.18215, min=0.001, label="Latent scale",
                     help="Stable Diffusion multiplies the latent by 0.18215 (and divides before decoding)"),
        ]

    def _chans(self) -> list[int]:
        return _levels(self, "block_channels", [128, 256, 512, 512], self._int("groups", 32))


@register("VAEEncoder")
class VAEEncoderNode(_VAENode):
    """Stable Diffusion's VAE encoder: a picture -> its latent, 8 times smaller per
    side (with 4 levels) and 4 channels. (C, H, W) -> (latent, H/8, W/8)."""

    label = "VAE encoder"

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [ParamDef(name="latent_channels", type="int", default=4, min=1, label="Latent channels"), *cls._common()]

    def near_shapes(self, shape: Shape) -> list[Shape]:
        if len(shape) not in (2, 3):
            return []
        f = 2 ** (len(self._chans()) - 1)  # a 28×28 picture stretched to 32×32: it can be halved three times
        c, h, w = (1, *shape) if len(shape) == 2 else shape
        return [(int(c), math.ceil(h / f) * f, math.ceil(w / f) * f)]

    def out_shape(self, in_shape: Shape | None) -> Shape:
        _c, h, w = self._require_shape(in_shape, ndim=3, what=N_("(C, H, W): an image"))
        factor = 2 ** (len(self._chans()) - 1)
        if h % factor or w % factor:
            self._bad(tr("the image {h}×{w} must divide by {factor} (it is halved {v} times)", h=h, w=w, factor=factor, v=len(self._chans()) - 1))
        return (self._int("latent_channels", 4), h // factor, w // factor)

    def build(self, in_shape: Shape | None) -> nn.Module:
        self.out_shape(in_shape)
        return G.VAEEncoder(int(in_shape[0]), self._int("latent_channels", 4), self._chans(),
                            self._int("layers_per_block", 2), self._int("groups", 32), 1e-6,
                            float(self.p("scaling", 0.18215)))


@register("VAEDecoder")
class VAEDecoderNode(_VAENode):
    """Stable Diffusion's VAE decoder: a latent -> the picture, 8 times larger per
    side (with 4 levels). (latent, h, w) -> (C, 8h, 8w)."""

    label = "VAE decoder"

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [ParamDef(name="out_channels", type="int", default=3, min=1, label="Picture channels"), *cls._common()]

    def out_shape(self, in_shape: Shape | None) -> Shape:
        _c, h, w = self._require_shape(in_shape, ndim=3, what=N_("(C, h, w): a latent"))
        factor = 2 ** (len(self._chans()) - 1)
        return (self._int("out_channels", 3), h * factor, w * factor)

    def build(self, in_shape: Shape | None) -> nn.Module:
        self.out_shape(in_shape)
        return G.VAEDecoder(self._int("out_channels", 3), int(in_shape[0]), self._chans(),
                            self._int("layers_per_block", 2), self._int("groups", 32), 1e-6,
                            float(self.p("scaling", 0.18215)))


class _NoiseNode(_Ported):
    category = "diffusion"

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [
            ParamDef(name="steps", type="int", default=1000, min=1, label="Steps in the schedule"),
            # Stage 38: a step's noise share stays under 1, as diffusers keeps it (0.999)
            ParamDef(name="beta_start", type="float", default=0.00085, min=0.0, max=0.999, label="Noise at the first step"),
            ParamDef(name="beta_end", type="float", default=0.012, min=0.0, max=0.999, label="Noise at the last step"),
            ParamDef(name="schedule", type="str", default="scaled_linear", label="Schedule",
                     help="scaled_linear (Stable Diffusion) or linear (DDPM)", choices=["scaled_linear", "linear"]),
        ]

    def check_port(self, index: int, shape: Shape) -> Shape:
        if index == 2:
            return self._one_number(2, shape)
        if not shape:
            self._bad(tr("its input “{port}” is empty", port=self.input_ports()[index]))
        return tuple(int(d) for d in shape)

    def out_shape_ports(self, shapes: list[Shape]) -> Shape:
        a, b, _t = (self.check_port(i, s) for i, s in enumerate(shapes))
        if a != b:
            self._bad(tr("the noise ({b}) must have the latent's shape ({a})", b=_fmt(b), a=_fmt(a)))
        return a

    def build_ports(self, shapes: list[Shape]) -> nn.Module:
        self.out_shape_ports(shapes)
        cls = G.PredictClean if self.type_name == "PredictClean" else G.AddNoise
        return cls(self._int("steps", 1000), float(self.p("beta_start", 0.00085)), float(self.p("beta_end", 0.012)),
                   self._choice("schedule", "scaled_linear", ("scaled_linear", "linear")))


@register("AddNoise")
class AddNoiseNode(_NoiseNode):
    """Mixes a clean latent with noise for a timestep, as a diffusion model is
    trained (no parameters). Inputs: the clean latent, the noise, the timestep."""

    label = "Add noise"
    ports = ("clean latent", "noise", "timestep")


@register("PredictClean")
class PredictCleanNode(_NoiseNode):
    """The guess of the clean latent from a noisy one and the predicted noise — one
    denoising step at once (no parameters). Inputs: the noisy latent, the
    predicted noise, the timestep."""

    label = tr("Predict the clean latent")
    ports = ("noisy latent", "predicted noise", "timestep")


@register("Reparameterize")
class ReparameterizeNode(_Gen):
    """A VAE's sampling step: half of its input is a mean, half a log-variance. It
    passes on a sample while training, the mean otherwise, and random codes when
    drawing new pictures; its KL term, added to the loss, keeps the codes near
    N(0, I) — where new pictures come from. (2k, …) -> (k, …)."""

    category = "diffusion"
    label = "VAE sampling"

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [ParamDef(name="kl_weight", type="float", default=1.0, min=0.0, label="KL weight (beta)",
                         help="How strongly the codes are kept near N(0, I): 1 = a standard VAE, 0 = a plain "
                              "autoencoder, more = smoother but blurrier pictures")]

    def near_shapes(self, shape: Shape) -> list[Shape]:
        return [(int(shape[0]) + int(shape[0]) % 2, *[int(d) for d in shape[1:]])] if shape else []

    def out_shape(self, in_shape: Shape | None) -> Shape:
        sh = self._require_shape(in_shape)
        if int(sh[0]) % 2:
            self._bad(tr("its first axis ({sh}) must be even: half a mean, half a log-variance", sh=sh[0]),
                      hint=tr("Give the layer before it twice the code size (e.g. a Linear of 32 for a code of 16)."))
        return (int(sh[0]) // 2, *[int(d) for d in sh[1:]])

    def build(self, in_shape: Shape | None) -> nn.Module:
        self.out_shape(in_shape)
        return G.Reparameterize(float(self.p("kl_weight", 1.0)))


# --------------------------------------------------------------------------- #
# 3-D: TripoSR's triplane
# --------------------------------------------------------------------------- #
@register("TriplaneTokens")
class TriplaneTokensNode(_Gen):
    """TripoSR's learned triplane: three planes (xy, xz, yz) of size×size cells, one
    token per cell -> (3·size·size, channels). Its input only gives the batch
    size; the image is read later, by cross-attention."""

    category = "3d"
    label = "Triplane tokens"

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [
            ParamDef(name="size", type="int", default=32, min=1, label="Cells per side"),
            ParamDef(name="channels", type="int", default=1024, min=1, label="Token size"),
        ]

    def out_shape(self, in_shape: Shape | None) -> Shape:
        self._require_shape(in_shape)
        size = self._int("size", 32)
        return (3 * size * size, self._int("channels", 1024))

    def build(self, in_shape: Shape | None) -> nn.Module:
        self.out_shape(in_shape)
        return G.TriplaneTokens(3, self._int("size", 32), self._int("channels", 1024))


@register("TriplaneTransformer")
class TriplaneTransformerNode(_Ported):
    """TripoSR's backbone: the triplane tokens attend to each other and, by
    cross-attention, to the image. Inputs: the triplane tokens, then the image tokens."""

    category = "3d"
    label = "Triplane transformer"
    ports = ("triplane", "image")

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [
            ParamDef(name="layers", type="int", default=16, min=1, label="Layers"),
            ParamDef(name="heads", type="int", default=16, min=1, label="Heads"),
            ParamDef(name="head_dim", type="int", default=64, min=1, label="Head size"),
            ParamDef(name="groups", type="int", default=32, min=1, label="Norm groups"),
        ]

    def check_port(self, index: int, shape: Shape) -> Shape:
        return self._rank(index, shape, 2, tr("a sequence of tokens (L, D)"))

    def _geom(self, shapes: list[Shape]) -> dict:
        x, ctx = (self.check_port(i, s) for i, s in enumerate(shapes))
        groups = self._int("groups", 32)
        if x[1] % groups:
            self._fail(tr("token size {x} does not divide by the {groups} norm groups", x=x[1], groups=groups), code="not_divisible",
                       param="groups", fixes=fx.divisor_fixes(self, "groups", x[1], groups, ("number", N_(" a group"))))
        return dict(dim=x[1], context_dim=ctx[1], layers=self._int("layers", 16), heads=self._int("heads", 16),
                    head_dim=self._int("head_dim", 64), groups=groups)

    def out_shape_ports(self, shapes: list[Shape]) -> Shape:
        self._geom(shapes)
        return tuple(int(d) for d in shapes[0])

    def build_ports(self, shapes: list[Shape]) -> nn.Module:
        return G.TriplaneTransformer(**self._geom(shapes))


@register("TriplaneUpsample")
class TriplaneUpsampleNode(_Gen):
    """Triplane tokens back into three feature planes, twice as fine (TripoSR's
    post-processor). (3·s·s, C) -> (3, out, 2s, 2s)."""

    category = "3d"
    label = "Triplane upsample"

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [ParamDef(name="out_channels", type="int", default=40, min=1, label="Features per plane")]

    def out_shape(self, in_shape: Shape | None) -> Shape:
        n, _c = self._require_shape(in_shape, ndim=2, what=N_("(3·s·s, C): triplane tokens"))
        s = int(round(math.sqrt(n // 3))) if n % 3 == 0 else 0
        if not s or 3 * s * s != n:
            self._bad(tr("{n} tokens are not three square planes", n=n))
        return (3, self._int("out_channels", 40), 2 * s, 2 * s)

    def build(self, in_shape: Shape | None) -> nn.Module:
        self.out_shape(in_shape)
        return G.TriplaneUpsample(int(in_shape[1]), self._int("out_channels", 40), 3)


@register("TriplaneSample")
class TriplaneSampleNode(_Ported):
    """Reads the triplane at 3-D points: each point is projected onto the three
    planes and the features there are joined -> (N, 3·C), what a small MLP turns
    into density and colour. Inputs: the planes (3, C, H, W), then the points (N, 3)."""

    category = "3d"
    label = "Triplane sample"
    ports = ("triplane", "points")

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [ParamDef(name="radius", type="float", default=0.87, min=0.0, label="Scene radius",
                         help="Points from -radius to +radius span the planes")]

    def check_port(self, index: int, shape: Shape) -> Shape:
        if index == 0:
            sh = self._rank(0, shape, 4, tr("three feature planes (3, C, H, W)"))
            if sh[0] != 3:
                self._bad(tr("its input “triplane” must hold 3 planes, got {n}", n=sh[0]))
            return sh
        sh = self._rank(1, shape, 2, tr("points (N, 3)"))
        if sh[1] != 3:
            self._bad(tr("each point needs 3 coordinates (x, y, z), got {sh}", sh=sh[1]))
        return sh

    def out_shape_ports(self, shapes: list[Shape]) -> Shape:
        planes, pts = (self.check_port(i, s) for i, s in enumerate(shapes))
        return (pts[0], 3 * planes[1])

    def build_ports(self, shapes: list[Shape]) -> nn.Module:
        self.out_shape_ports(shapes)
        return G.TriplaneSample(float(self.p("radius", 0.87)))


# --------------------------------------------------------------------------- #
# Small generic layers
# --------------------------------------------------------------------------- #
@register("Transpose")
class TransposeNode(_Gen):
    """Swaps the two axes of each example: (A, B) -> (B, A) — audio features
    (channels, time) become a sequence (time, channels)."""

    category = "shape"
    label = "Transpose"

    def out_shape(self, in_shape: Shape | None) -> Shape:
        a, b = self._require_shape(in_shape, ndim=2, what="(A, B)")
        return (int(b), int(a))

    def build(self, in_shape: Shape | None) -> nn.Module:
        self.out_shape(in_shape)
        return G.Transpose()


@register("SliceTokens")
class SliceTokensNode(_Gen):
    """Keeps part of a sequence: tokens start … start + length (length 0 = to the
    end) — FLUX keeps the image tokens after its joint blocks."""

    category = "sequence"
    label = "Slice tokens"

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [
            ParamDef(name="start", type="int", default=0, min=0, label="From token"),
            ParamDef(name="length", type="int", default=0, min=0, label="How many", help="0 = to the end"),
        ]

    def out_shape(self, in_shape: Shape | None) -> Shape:
        sh = self._require_shape(in_shape)
        start, length = self._int("start", 0, low=0), self._int("length", 0, low=0)
        n = int(sh[0])
        end = start + length if length else n
        if start >= n or end > n:
            self._bad(tr("tokens {start}…{v} do not fit in a sequence of {n}", start=start, v=end - 1, n=n),
                      hint=tr("Pick a start and a length inside the sequence."), code="param_range", param="start",
                      fixes=[fx.fix(tr("Take tokens {min}…{v}", min=min(start, n - 1), v=n - 1),
                                    fx.op_set_param(self.id, "start", min(start, n - 1)),
                                    fx.op_set_param(self.id, "length", 0))])
        return (end - start, *[int(d) for d in sh[1:]])

    def build(self, in_shape: Shape | None) -> nn.Module:
        self.out_shape(in_shape)
        return G.SliceTokens(self._int("start", 0, low=0), self._int("length", 0, low=0))


def _conv_len(n: int, k: int, s: int, p: int) -> int:
    return (n + 2 * p - k) // s + 1


class _ConvND(_Gen):
    category = "conv"
    ndim = 1

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [
            ParamDef(name="out_channels", type="int", default=64, min=1, label="Out channels"),
            ParamDef(name="kernel_size", type="int", default=3, min=1, label="Kernel size"),
            ParamDef(name="stride", type="int", default=1, min=1, label="Stride"),
            ParamDef(name="padding", type="int", default=1, min=0, label="Padding"),
        ]

    def _what(self) -> str:
        return N_("(C, L): channels × time") if self.ndim == 1 else N_("(C, D, H, W): channels × depth × height × width")

    def out_shape(self, in_shape: Shape | None) -> Shape:
        sh = self._require_shape(in_shape, ndim=self.ndim + 1, what=self._what())
        k, s, p = self._int("kernel_size", 3), self._int("stride", 1), self._int("padding", 1, low=0)
        sizes = [_conv_len(int(n), k, s, p) for n in sh[1:]]
        if min(sizes) < 1:
            self._bad(tr("a {k}-wide kernel does not fit in {fmt}", k=k, fmt=_fmt(sh[1:])), hint=tr("Use a smaller kernel or more padding."),
                      code="too_small", param="kernel_size",
                      fixes=[fx.set_param(self.id, "padding", k // 2, tr("Add padding {v}", v=k // 2))] +
                            ([fx.set_param(self.id, "kernel_size", min(int(n) for n in sh[1:]) + 2 * p,
                                           tr("Use a {v}-wide kernel", v=min(int(n) for n in sh[1:]) + 2 * p))]
                             if min(int(n) for n in sh[1:]) + 2 * p >= 1 else []))
        return (self._int("out_channels", 64), *sizes)

    def build(self, in_shape: Shape | None) -> nn.Module:
        self.out_shape(in_shape)
        cls = nn.Conv1d if self.ndim == 1 else nn.Conv3d
        return cls(int(in_shape[0]), self._int("out_channels", 64), self._int("kernel_size", 3),
                   stride=self._int("stride", 1), padding=self._int("padding", 1, low=0))


@register("Conv1d")
class Conv1dNode(_ConvND):
    """1-D convolution over time: (C, L) -> (out, L') — Whisper's front end reads the
    audio spectrogram with two of them."""

    label = "Conv1d"
    ndim = 1


@register("Conv3d")
class Conv3dNode(_ConvND):
    """3-D convolution over volumes or video: (C, D, H, W) -> (out, D', H', W')."""

    label = "Conv3d"
    ndim = 3


@register("Upsample")
class UpsampleNode(_Gen):
    """Makes a feature map larger: (C, H, W) -> (C, H·s, W·s), copying each pixel
    (nearest) or blending neighbours (bilinear) — how decoders grow a picture."""

    category = "conv"
    label = "Upsample"

    @classmethod
    def param_defs(cls) -> list[ParamDef]:
        return [
            ParamDef(name="scale", type="int", default=2, min=1, label="Scale"),
            ParamDef(name="mode", type="str", default="nearest", label="Mode", choices=["nearest", "bilinear"]),
        ]

    def out_shape(self, in_shape: Shape | None) -> Shape:
        c, h, w = self._require_shape(in_shape, ndim=3, what=N_("(C, H, W): a feature map"))
        s = self._int("scale", 2)
        self._choice("mode", "nearest", ("nearest", "bilinear"))
        return (int(c), int(h) * s, int(w) * s)

    def build(self, in_shape: Shape | None) -> nn.Module:
        self.out_shape(in_shape)
        return nn.Upsample(scale_factor=float(self._int("scale", 2)), mode=str(self.p("mode", "nearest")))


@register("SiLU")
class SiLUNode(_Gen):
    """SiLU (swish): x · sigmoid(x) — the activation of diffusion models and of
    TripoSR's NeRF MLP. Shape-preserving."""

    category = "activation"
    label = "SiLU"

    def out_shape(self, in_shape: Shape | None) -> Shape:
        return self._require_shape(in_shape)

    def build(self, in_shape: Shape | None) -> nn.Module:
        return nn.SiLU()
