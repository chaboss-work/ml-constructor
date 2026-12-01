"""Stage 26 — every layer's weights and gradients while a network trains.

:class:`LayerWatch` follows the layers that hold weights (one entry per node of the graph,
and per connection that holds weights of its own). After every backward pass it adds up
how big each layer's gradients are; before training (epoch 0) and after every epoch it
takes a snapshot:

* a histogram of the layer's weights (equal bins from the smallest to the largest);
* a histogram of its gradients' sizes, in orders of magnitude (log10 of |g|, from 1e-12
  to 1e2, half an order per bin) — the gradients of the last step of the epoch;
* the gradients' typical size over the epoch (the root mean square of one gradient
  value, averaged over the steps) and the weights' typical size.

From the record it tells, in plain words, when the gradients fade on their way back to
the input (the early layers barely learn) or explode (the steps overshoot until the
numbers break). It only reads weights and gradients: the training itself goes exactly
as it would without it.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .i18n import current_lang, tr
from .schema import GradWarning, Hist, LayerTrace

#: bins of a weights histogram
WEIGHT_BINS = 24
#: a gradients histogram: log10 |g| from GRAD_LO to GRAD_HI, half an order of magnitude per bin
GRAD_LO, GRAD_HI = -12.0, 2.0
GRAD_BINS = 28
#: the layers followed (in the graph's order) and the snapshots kept (one every few epochs
#: when there are many)
MAX_LAYERS = 40
MAX_SNAPSHOTS = 31
#: a layer whose gradients are this many times smaller than the loudest layer's (and that
#: lies before it, nearer the input) has vanishing gradients
VANISH_RATIO = 1e-3
#: a typical gradient value this big: every step throws the weights far
EXPLODE_RMS = 10.0


class _Layer:
    __slots__ = ("id", "type", "params", "numel", "trace", "rms_sum", "steps", "broken")

    def __init__(self, lid: str, ltype: str, params: list[nn.Parameter]):
        self.id = lid
        self.type = ltype
        self.params = params
        self.numel = int(sum(p.numel() for p in params))
        self.trace = LayerTrace(id=lid, type=ltype, params=self.numel)
        self.rms_sum = 0.0
        self.steps = 0
        self.broken = False


def _big(x: float) -> str:
    """A size in plain words, in the request's language: 782 · 3.7 million / 3,7 млн."""
    ru = current_lang() == "ru"
    words = (("trillion", "трлн"), ("billion", "млрд"), ("million", "млн"), ("thousand", "тыс."))
    for size, (en, ru_word) in zip((1e12, 1e9, 1e6, 1e3), words):
        if x >= size:
            v = f"{x / size:.1f}".removesuffix(".0")
            return f"{v.replace('.', ',')} {ru_word}" if ru else f"{v} {en}"
    v = f"{x:.0f}" if x >= 10 else f"{x:.2g}"
    return v.replace(".", ",") if ru else v


def _hist(values: torch.Tensor, lo: float, hi: float, bins: int) -> list[int]:
    return [int(c) for c in torch.histc(values, bins=bins, min=lo, max=hi).round().long().tolist()]


def weights_hist(w: torch.Tensor) -> Hist:
    """A histogram of weight values, from the smallest to the largest (finite ones)."""
    w = w[torch.isfinite(w)]
    if not w.numel():
        return Hist(lo=0.0, hi=0.0, counts=[0] * WEIGHT_BINS)
    lo, hi = float(w.min()), float(w.max())
    if hi - lo < 1e-12:  # every weight the same (a fresh bias of zeros, a scale of ones): one narrow bin
        pad = max(abs(lo) * 1e-3, 1e-6)
        lo, hi = lo - pad, hi + pad
    return Hist(lo=lo, hi=hi, counts=_hist(w, lo, hi, WEIGHT_BINS))


def grads_hist(g: torch.Tensor) -> Hist:
    """A histogram of gradient sizes in orders of magnitude (log10 |g|); exact zeros apart."""
    a = g.abs()
    zeros = int((a == 0).sum())
    nz = a[a > 0]  # NaN is not > 0: left out
    logs = torch.log10(nz).clamp(GRAD_LO, GRAD_HI - 1e-6)  # an infinite gradient lands in the top bin
    return Hist(lo=GRAD_LO, hi=GRAD_HI, counts=_hist(logs, GRAD_LO, GRAD_HI, GRAD_BINS), zeros=zeros)


def _flat(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([t.detach().reshape(-1).float().cpu() for t in tensors]) if tensors else torch.zeros(0)


class LayerWatch:
    """Follows a model's layers while it trains. Call :meth:`snapshot` (0) before the first
    step, :meth:`after_backward` after every backward pass (it says whether every gradient
    is a number — when not, do not take the step) and :meth:`snapshot` after every epoch;
    :meth:`finish` closes the record, :attr:`traces` and :meth:`warnings` give it."""

    def __init__(self, model: nn.Module, epochs: int):
        order = list(getattr(model, "order", []) or [])
        types = dict(getattr(model, "node_types", {}) or {})
        key = getattr(model, "_key", None)
        node_of = {key(nid): nid for nid in order} if callable(key) else {}
        edges = {k: (s, d) for (s, d), k in (getattr(model, "_edge_keys", {}) or {}).items()}
        rank = {nid: i for i, nid in enumerate(order)}
        groups: dict[str, list[nn.Parameter]] = {}
        where: dict[str, float] = {}
        kinds: dict[str, str] = {}
        for name, p in model.named_parameters():  # a shared parameter (a tied head) comes once
            if not p.requires_grad:
                continue
            parts = name.split(".")
            if len(parts) > 2 and parts[0] == "_mods" and parts[1] in node_of:
                lid = node_of[parts[1]]
                where[lid] = rank.get(lid, len(rank))
                kinds[lid] = types.get(lid, type(p).__name__)
            elif len(parts) > 2 and parts[0] == "_edge_mods" and parts[1] in edges:
                s, d = edges[parts[1]]
                lid = f"{s} → {d}"
                where[lid] = rank.get(d, len(rank)) - 0.5  # a connection's weights work just before its target
                kinds[lid] = "connection"
            else:
                lid = parts[0]
                where.setdefault(lid, len(rank) + 1)
                kinds.setdefault(lid, "")
            groups.setdefault(lid, []).append(p)
        ids = sorted(groups, key=lambda lid: (where[lid], lid))
        #: how many layers hold weights (the record keeps the first MAX_LAYERS)
        self.total = len(ids)
        self.layers = [_Layer(lid, kinds[lid], groups[lid]) for lid in ids[:MAX_LAYERS]]
        self._params = [p for layer in self.layers for p in layer.params]
        self._owner = torch.tensor([i for i, layer in enumerate(self.layers) for _ in layer.params], dtype=torch.long)
        self.every = max(1, math.ceil(int(epochs) / (MAX_SNAPSHOTS - 1)))
        self._pending = 0  # steps since the last snapshot
        self._last_epoch = 0

    # ------------------------------------------------------------------ while training
    def after_backward(self) -> bool:
        """Add this step's gradients to every layer's count. False when a gradient is not a
        number (infinite or NaN): the step must not be taken."""
        if not self._params:
            return True
        sums = []
        for p in self._params:
            g = p.grad
            sums.append(g.detach().float().pow(2).sum() if g is not None else torch.zeros((), device=p.device))
        per_param = torch.stack([s.to(sums[0].device) for s in sums]).double().cpu()
        per_layer = torch.zeros(len(self.layers), dtype=torch.float64).index_add_(0, self._owner, per_param)
        ok = True
        for layer, sq in zip(self.layers, per_layer.tolist()):
            if not math.isfinite(sq):
                layer.broken = True
                ok = False
                continue
            layer.rms_sum += math.sqrt(sq / max(layer.numel, 1))
            layer.steps += 1
        self._pending += 1
        return ok

    def mark_broken(self) -> None:
        """The loss itself stopped being a number: every layer's gradients would be broken."""
        for layer in self.layers:
            layer.broken = True
        self._pending += 1

    def snapshot(self, epoch: int, force: bool = False) -> None:
        """Record every layer now (epoch 0: before training, no gradients yet). Between the
        kept snapshots the gradients' sizes keep adding up."""
        epoch = int(epoch)
        if epoch and not force and epoch % self.every:
            return
        if epoch and not self._pending and not force:
            return
        for layer in self.layers:
            t = layer.trace
            w = _flat(list(layer.params))
            t.epochs.append(epoch)
            t.weights.append(weights_hist(w))
            finite = w[torch.isfinite(w)]
            t.weight_rms.append(float(finite.pow(2).mean().sqrt()) if finite.numel() else 0.0)
            if epoch == 0:
                t.grads.append(None)
                t.grad_rms.append(None)
                t.broken.append(False)
                continue
            grads = [p.grad for p in layer.params if p.grad is not None]
            t.grads.append(grads_hist(_flat(grads)) if grads else None)
            t.grad_rms.append(layer.rms_sum / layer.steps if layer.steps else None)
            t.broken.append(layer.broken)
            layer.rms_sum, layer.steps, layer.broken = 0.0, 0, False
        self._pending = 0
        self._last_epoch = epoch

    def finish(self, epoch: int) -> None:
        """The last snapshot: the epoch the run ended in, when it is not recorded yet."""
        if self._pending:
            self.snapshot(max(int(epoch), self._last_epoch + 1), force=True)

    @property
    def traces(self) -> list[LayerTrace]:
        return [layer.trace for layer in self.layers]

    # ------------------------------------------------------------------ after training
    def warnings(self) -> list[GradWarning]:
        """Vanishing and exploding gradients, in plain words (one warning of each kind at most)."""
        out: list[GradWarning] = []
        layers = self.layers
        # exploding: gradients that stopped being numbers, or became huge — the first epoch it happened
        hit: list[tuple[int, str, float | None]] = []
        for layer in layers:
            t = layer.trace
            for e, rms, broken in zip(t.epochs, t.grad_rms, t.broken):
                if broken or (rms is not None and rms > EXPLODE_RMS):
                    hit.append((e, layer.id, None if broken else rms))
                    break
        if hit:
            first = min(e for e, _, _ in hit)
            ids = [lid for _, lid, _ in hit]
            names = ", ".join(ids[:3]) + (" …" if len(ids) > 3 else "")
            sizes = [v for _, _, v in hit if v is not None]
            if len(sizes) < len(hit):
                text = tr("The gradients of {names} grew too large to count (infinite or not a number) by epoch {epoch}: training broke down. Lower the learning rate (try a tenth), or add normalization (BatchNorm, LayerNorm).", names=names, epoch=first)
            else:
                text = tr("The gradients of {names} are huge by epoch {epoch} (a typical one is {v}): every step throws the weights far and the loss jumps. Lower the learning rate, or add normalization (BatchNorm, LayerNorm).", names=names, epoch=first, v=_big(max(sizes)))
            out.append(GradWarning(kind="exploding", ids=ids, epoch=first, value=max(sizes) if sizes else None, text=text))
        # vanishing: at the last snapshot with gradients, layers nearer the input than the loudest
        # one whose gradients are VANISH_RATIO times smaller (or none at all)
        last = None
        if layers:
            for k in range(len(layers[0].trace.epochs) - 1, -1, -1):
                if any(layer.trace.grad_rms[k] is not None and not layer.trace.broken[k] for layer in layers):
                    last = k
                    break
        if last is not None and not hit:
            sized = [(i, layer, layer.trace.grad_rms[last]) for i, layer in enumerate(layers)
                     if layer.trace.grad_rms[last] is not None]
            if sized:
                top_i, top, top_rms = max(sized, key=lambda s: s[2])
                faint = [(i, layer, r) for i, layer, r in sized if i < top_i and (r == 0 or r < top_rms * VANISH_RATIO)]
                if faint and top_rms > 0:
                    _, low, low_rms = min(faint, key=lambda s: s[2])
                    epoch = layers[0].trace.epochs[last]
                    if low_rms == 0:
                        text = tr("{layer} gets no gradient at all by epoch {epoch}: its weights no longer change. Something switches its signal off on the way back — for example every unit after it is below zero before a ReLU. LeakyReLU instead of ReLU, normalization or skip connections keep it learning.", layer=low.id, epoch=epoch)
                    else:
                        text = tr("The gradients fade on the way back to the input: at {layer} they are {ratio} times smaller than at {top} (epoch {epoch}), so its weights barely change. ReLU instead of Sigmoid or Tanh, normalization (BatchNorm) or skip connections (Add) keep them alive.", layer=low.id, ratio=_big(top_rms / low_rms), top=top.id, epoch=epoch)
                    out.append(GradWarning(kind="vanishing", ids=[layer.id for _, layer, _ in faint], epoch=epoch,
                                           value=(low_rms / top_rms), text=text))
        return out


__all__ = ["EXPLODE_RMS", "LayerWatch", "VANISH_RATIO", "grads_hist", "weights_hist"]
