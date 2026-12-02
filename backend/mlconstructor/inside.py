"""Stage 26 — inside a trained classifier: what it gets right and wrong, and what it sees.

:func:`inspect_run` measures a run's weights on this graph's held-out rows (the
validation part, made again from the same seed: rows the network never trained on — the
training rows when the run keeps none): the confusion matrix (rows: the right class;
columns: the network's answer), every class's accuracy and precision and the class it is
most often taken for, and the mistakes the network was surest of, with their pictures.

:func:`run_activations` runs one example — a held-out row, or an input of your own made as
Try it makes it — and keeps what every convolution sees: the maps of its most active
channels, each scaled to its own range; and the filters of the first convolution.

(Every layer's weights and gradients over training come with the training result itself:
see :mod:`.watch`.)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from .builder import build_model
from .datasets import make_rows, split_rows
from .generative import image_items
from .i18n import N_, tr
from .mapping import fit_of
from .predict import TOKEN_DATASETS, _prepare, class_labels
from .schema import (
    ActivationsResult,
    ClassStat,
    FeatureMaps,
    FilterSet,
    GalleryImage,
    GraphSpec,
    InspectResult,
    Mistake,
)
from .shapes import GraphError
from .trainer import _fit_labels, _infer_num_classes, _input_shape, check_trainable
from .weights import data_key, fit_state_dict, load_run

#: rows measured per forward pass (a held-out part may hold thousands of pictures)
BATCH = 512
#: convolutions shown at most, and filters of the first one
MAX_CONVS = 16
MAX_FILTERS = 64
CONV_TYPES = (nn.Conv2d, nn.ConvTranspose2d)


def _classifier(spec: GraphSpec):
    """The model of a classifier — anything else is refused before its weights are looked for."""
    check_trainable(spec, N_("run"))
    model, build = build_model(spec)
    if model.task_plan.task != "classification" or spec.train.dataset in TOKEN_DATASETS:
        raise GraphError(
            tr("Inside the model compares a classifier's answers with the right classes; this network gives back pictures or writes text (its weights and gradients are in the training result)"),
            code="inside_needs_classifier",
        )
    return model, build


def _load(model: nn.Module, run_id: str) -> dict:
    payload = load_run(run_id)
    mapped, _how = fit_state_dict(model, payload["state_dict"])
    model.load_state_dict(mapped)
    model.eval()
    return payload


def _measured_rows(spec: GraphSpec, model: nn.Module, in_shape: tuple[int, ...]):
    """The rows to measure on — the validation part training kept out (made again from the
    same seed), else the training rows — with their labels, which part it is and the number
    of classes."""
    t = spec.train
    num_classes = _infer_num_classes(model, in_shape)
    X, y, groups = make_rows(t.dataset, in_shape, num_classes, t, torch.device("cpu"))
    tr_rows, va, _te = split_rows(y, groups, t.val_fraction, t.test_fraction, t.seed)
    idx, part = (va, "validation") if va.numel() else (tr_rows, "training")
    return X[idx], y[idx], part, num_classes


def _scores(model: nn.Module, X: torch.Tensor) -> torch.Tensor:
    outs = []
    with torch.no_grad():
        for i in range(0, int(X.shape[0]), BATCH):
            outs.append(model(X[i:i + BATCH]))
    return torch.cat(outs)


def _is_picture(x: torch.Tensor) -> bool:
    """(n, C, H, W) with one or three channels: rows that can be shown as pictures."""
    return x.dim() == 4 and int(x.shape[1]) in (1, 3)


def inspect_run(spec: GraphSpec, run_id: str, pair: list[int] | None = None, limit: int = 48) -> InspectResult:
    """The confusion matrix, every class's numbers and the most confident mistakes of a
    run's weights on the held-out rows (``pair``: the mistakes of one cell only)."""
    model, build = _classifier(spec)
    payload = _load(model, run_id)
    in_shape = tuple(int(d) for d in _input_shape(build))
    X, y, part, num_classes = _measured_rows(spec, model, in_shape)
    if not int(X.shape[0]):
        raise GraphError(tr("there are no rows to measure: add rows"), code="few_rows")
    logits, target = _fit_labels(_scores(model, X), y)
    probs = torch.softmax(logits.double(), dim=-1)
    answer = probs.argmax(dim=-1)
    n = int(probs.shape[1])
    target = target.long().clamp(0, n - 1)
    confusion = torch.zeros(n, n, dtype=torch.long)
    confusion.index_put_((target, answer), torch.ones_like(target), accumulate=True)
    fit = fit_of(spec.train)  # Stage 28: your table's classes by name
    labels = class_labels(spec.train.dataset, n, fit.classes if fit is not None else None)
    classes: list[ClassStat] = []
    for c in range(n):
        row = confusion[c]
        count, correct, said = int(row.sum()), int(row[c]), int(confusion[:, c].sum())
        off = row.clone()
        off[c] = 0
        worst = int(off.argmax()) if int(off.max()) > 0 else None  # the lowest class of a tie
        classes.append(ClassStat(
            index=c, label=labels[c], count=count, correct=correct,
            accuracy=(correct / count) if count else None, precision=(correct / said) if said else None,
            confused_with=worst, confused_count=int(off[worst]) if worst is not None else 0,
        ))
    wrong = (answer != target).nonzero().flatten()
    if pair is not None and len(pair) == 2:
        a, b = int(pair[0]), int(pair[1])
        wrong = wrong[(target[wrong] == a) & (answer[wrong] == b)]
    sure = probs[wrong, answer[wrong]]
    order = wrong[torch.argsort(-sure, stable=True)]  # the surest mistakes first (ties: in row order)
    take = order[: int(limit)].tolist()
    pics = image_items(X[take], [""] * len(take)) if (take and _is_picture(X)) else []
    mistakes = [
        Mistake(index=i, true=int(target[i]), answer=int(answer[i]), prob=float(probs[i, answer[i]]),
                true_prob=float(probs[i, target[i]]), image=GalleryImage(**pics[j]) if pics else None)
        for j, i in enumerate(take)
    ]
    same = None if payload["data"] is None else payload["data"] == data_key(spec.train, in_shape, num_classes)
    warnings: list[str] = []
    if same is False:
        warnings.append(tr("These weights were trained on other data or another split, so some of these rows may have been among their training rows: the numbers may look better than they are. Train again with the current settings."))
    note = (tr("This run keeps no held-out rows (validation is off), so these numbers come from the training rows: they flatter the network.")
            if part == "training" else None)
    return InspectResult(
        run_id=run_id, part=part, samples=int(target.numel()),
        accuracy=float((answer == target).double().mean()), labels=labels,
        confusion=confusion.tolist(), classes=classes, mistakes=mistakes, mistakes_total=int(wrong.numel()),
        pair=[int(p) for p in pair] if pair is not None and len(pair) == 2 else None,
        same_split=same, note=note, warnings=warnings,
    )


def _convolutions(model: nn.Module) -> list[tuple[str, str, nn.Module]]:
    """Every convolution of the network in the graph's order: a Conv2d layer, or one inside
    a layer (a patch embedding, a repeated block) — named by its layer and its place in it."""
    found: list[tuple[str, str, nn.Module]] = []
    types = dict(getattr(model, "node_types", {}) or {})
    mods = getattr(model, "_mods", None)
    key = getattr(model, "_key", None)
    if mods is None or not callable(key):
        return found
    seen: set[int] = set()
    for nid in getattr(model, "order", []):
        k = key(nid)
        if k not in mods:
            continue
        for name, sub in mods[k].named_modules():
            if isinstance(sub, CONV_TYPES) and id(sub) not in seen and len(found) < MAX_CONVS:
                seen.add(id(sub))
                found.append((nid if not name else f"{nid}.{name}", types.get(nid, "Conv2d") if not name else type(sub).__name__, sub))
    return found


def _maps(out: torch.Tensor, channels: int) -> tuple[list[int], list[dict]]:
    """A convolution's output for one example (C, H, W): its most active channels (by the
    mean size of their values), in channel order, each map scaled to its own range."""
    strength = out.abs().mean(dim=(1, 2))
    top = torch.argsort(-strength, stable=True)[: min(int(channels), int(out.shape[0]))].sort().values
    maps = out[top]
    lo = maps.amin(dim=(1, 2), keepdim=True)
    hi = maps.amax(dim=(1, 2), keepdim=True)
    norm = (maps - lo) / (hi - lo).clamp_min(1e-12)
    chans = [int(c) for c in top]
    return chans, image_items(norm[:, None], [f"#{c}" for c in chans])


def _filters(lid: str, conv: nn.Module) -> FilterSet:
    """The first convolution's filters as pictures: grey is 0, lighter positive, darker
    negative, each filter scaled by its largest weight; one reading colour is in colour."""
    w = conv.weight.detach().float().cpu()
    if isinstance(conv, nn.ConvTranspose2d):
        w = w.transpose(0, 1)  # stored (in, out, k, k): as (out, in, k, k)
    out_c, in_c = int(w.shape[0]), int(w.shape[1])
    f = w[:MAX_FILTERS] if in_c in (1, 3) else w[:MAX_FILTERS, :1]
    scale = f.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12)
    items = image_items((f / scale + 1) / 2, [f"#{i}" for i in range(int(f.shape[0]))])
    return FilterSet(id=lid, shape=[int(d) for d in w.shape], images=[GalleryImage(**it) for it in items], total=out_c)


def run_activations(spec: GraphSpec, run_id: str, index: int | None = None, input: Any = None, image: Any = None,
                    invert: str = "auto", channels: int = 16) -> ActivationsResult:
    """What every convolution sees in one example (a held-out row, or an input of your own)."""
    model, build = _classifier(spec)
    _load(model, run_id)
    in_shape = tuple(int(d) for d in _input_shape(build))
    true = None
    samples = 0
    if index is not None:
        X, y, _part, _n = _measured_rows(spec, model, in_shape)
        samples = int(X.shape[0])
        if not 0 <= int(index) < samples:
            raise GraphError(tr("there are {n} held-out rows (0 to {last}); row {index} is not one of them", n=samples, last=samples - 1, index=index),
                             code="predict_input")
        x = X[int(index)][None]
        yi = y[int(index)]
        true = int(yi[-1] if yi.dim() else yi)
    else:
        arr, _note = _prepare(spec, in_shape, input, image, invert)
        x = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))[None]
    convs = _convolutions(model)
    caught: dict[str, torch.Tensor] = {}
    hooks = []
    for lid, _t, conv in convs:
        def keep(_m, _inp, out, lid=lid):
            caught.setdefault(lid, out.detach())  # a convolution used twice: its first use
        hooks.append(conv.register_forward_hook(keep))
    try:
        with torch.no_grad():
            scores = model(x)
    finally:
        for h in hooks:
            h.remove()
    if scores.dim() != 2:
        raise GraphError(tr("this network does not classify: it gives back pictures or writes text"),
                         code="inside_needs_classifier")
    probs = torch.softmax(scores[0].double(), dim=-1)
    pred = int(probs.argmax())
    fit = fit_of(spec.train)
    labels = class_labels(spec.train.dataset, int(probs.numel()), fit.classes if fit is not None else None)
    layers: list[FeatureMaps] = []
    for lid, ltype, _conv in convs:
        out = caught.get(lid)
        if out is None or out.dim() != 4:
            continue
        chans, items = _maps(out[0].float(), channels)
        layers.append(FeatureMaps(id=lid, type=ltype, shape=[int(d) for d in out.shape[1:]], channels=chans,
                                  maps=[GalleryImage(**it) for it in items], total=int(out.shape[1])))
    seen_input = image_items(x, [""]) if _is_picture(x) else []
    note = None if layers else tr("This network has no convolution layers, so there are no maps to show: activation maps belong to the Conv2d layers of a network that reads pictures.")
    return ActivationsResult(
        run_id=run_id, index=None if index is None else int(index), true=true,
        label=labels[true] if true is not None and true < len(labels) else None,
        prediction=pred, answer=labels[pred], confidence=float(probs[pred]),
        input=GalleryImage(**seen_input[0]) if seen_input else None,
        layers=layers, filters=_filters(convs[0][0], convs[0][2]) if convs else None, note=note, samples=samples,
    )


__all__ = ["inspect_run", "run_activations"]
