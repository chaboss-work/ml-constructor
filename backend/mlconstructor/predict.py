"""Stage 25 — try the model: what a trained run makes of one input.

``predict`` builds the graph, loads the run's weights and returns every class's
probability (the softmax of the scores), the top 3 and the confidence. The input is
either one example in the Input's shape (a row of numbers, a picture's values) or a
picture to bring to that shape first — a digit drawn on the page or a photo:

* for MNIST (an Input of 1×28×28 trained on MNIST) the picture is made the way the
  MNIST digits were: white strokes on black, the digit scaled to fit 20×20 (keeping its
  proportions) and centred by its centre of mass in 28×28 — a drawing that does not look
  like the training digits is the most common reason a good model guesses wrong;
* for any other picture Input (CIFAR-10's 3×32×32…) it is resized to the Input's size.

Values are scaled to 0…1 as the datasets are. The page shows the picture the network
actually saw (``input_used``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .builder import build_model
from .i18n import N_, tr
from .mapping import Fit, fit_of, row_features
from .schema import GraphSpec, PredictClass, PredictResult
from .shapes import GraphError
from .trainer import _input_shape, check_trainable
from .weights import fit_state_dict, load_run

#: CIFAR-10's classes, in its label order
CIFAR10_CLASSES = (N_("airplane"), N_("automobile"), N_("bird"), N_("cat"), N_("deer"), N_("dog"), N_("frog"),
                   N_("horse"), N_("ship"), N_("truck"))
#: datasets whose networks read token ids: Write is how to try them
TOKEN_DATASETS = ("text", "tokens")
MAX_IMAGE_SIDE = 512
TOP = 3


def _unit(a: np.ndarray) -> np.ndarray:
    """Values 0…255 (or already 0…1) as 0…1."""
    a = np.asarray(a, dtype=np.float32)
    if a.size and float(np.nanmax(a)) > 1.0:
        a = a / 255.0
    return np.clip(np.nan_to_num(a), 0.0, 1.0)


def _resize(a: np.ndarray, h: int, w: int) -> np.ndarray:
    """A (C, H, W) picture at another size: averaged when shrinking, smooth when growing."""
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None]
    if a.shape[1] >= h and a.shape[2] >= w:
        out = F.interpolate(t, size=(h, w), mode="area")
    else:
        out = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)
    return out[0].numpy()


def _border_mean(a: np.ndarray) -> float:
    k = max(1, min(a.shape) // 14)
    edge = np.concatenate([a[:k].ravel(), a[-k:].ravel(), a[:, :k].ravel(), a[:, -k:].ravel()])
    return float(edge.mean()) if edge.size else 0.0


def mnist_like(gray: Any, invert: str = "auto") -> np.ndarray:
    """A drawing or a photo of a digit, made the way the MNIST digits were (28×28, 0…1):
    white on black ("auto" turns dark strokes on a light background around), the digit
    cut out, scaled to fit 20×20 keeping its proportions, and placed so that its centre of
    mass is at the centre."""
    a = _unit(gray)
    if a.ndim == 3:  # a colour photo: its brightness
        a = a.mean(axis=0) if a.shape[0] in (1, 3) else a.mean(axis=-1)
    if a.ndim != 2 or not a.size:
        raise GraphError(tr("a picture is rows of brightness values (height × width)"), code="predict_input")
    if invert == "yes" or (invert == "auto" and _border_mean(a) > 0.5):
        a = 1.0 - a
    ink = a > 0.1
    if not ink.any():
        return np.zeros((28, 28), dtype=np.float32)
    rows = np.where(ink.any(axis=1))[0]
    cols = np.where(ink.any(axis=0))[0]
    a = a[rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1]
    h, w = a.shape
    s = 20.0 / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    small = np.clip(_resize(a[None], nh, nw)[0], 0.0, 1.0)
    mass = float(small.sum())
    ys, xs = np.mgrid[0:nh, 0:nw]
    cy = float((ys * small).sum() / mass) if mass > 0 else (nh - 1) / 2
    cx = float((xs * small).sum() / mass) if mass > 0 else (nw - 1) / 2
    top = min(max(int(round(13.5 - cy)), 0), 28 - nh)
    left = min(max(int(round(13.5 - cx)), 0), 28 - nw)
    out = np.zeros((28, 28), dtype=np.float32)
    out[top: top + nh, left: left + nw] = small
    return out


def fit_picture(values: Any, in_shape: tuple[int, ...], invert: str = "no") -> np.ndarray:
    """A picture (H × W brightness, or C × H × W colour) at the Input's size and channels."""
    a = _unit(values)
    if a.ndim == 2:
        a = a[None]
    if a.ndim != 3 or not a.size:
        raise GraphError(tr("a picture is rows of brightness values (height × width)"), code="predict_input")
    if invert == "yes":
        a = 1.0 - a
    c, h, w = (int(d) for d in in_shape)
    if a.shape[0] != c:
        a = np.repeat(a.mean(axis=0, keepdims=True), c, axis=0) if c in (1, 3) else a[:1].repeat(c, axis=0)
    return np.clip(_resize(a, h, w), 0.0, 1.0)


def class_labels(dataset: str, n: int, names: list[str] | None = None) -> list[str]:
    """What each class is called: CIFAR-10's names (in the request's language), your table's
    (Stage 28: the target's values, ``names``), else its number."""
    if dataset == "cifar10":
        names = [tr(c) for c in CIFAR10_CLASSES]
    if names:
        return [names[i] if i < len(names) else str(i) for i in range(n)]
    return [str(i) for i in range(n)]


def run_fit(payload: dict, spec: GraphSpec) -> Fit | None:
    """Stage 28 — how a run made your table into numbers: kept with the run (the table may
    have been edited since), else as the current table would be made."""
    kept = (payload.get("metrics") or {}).get("mapping")
    if isinstance(kept, str):
        try:
            return Fit.from_json(kept)
        except (ValueError, TypeError, KeyError):
            pass
    return fit_of(spec.train)


def _prepare(spec: GraphSpec, in_shape: tuple[int, ...], input: Any, image: Any, invert: str) -> tuple[np.ndarray, str | None]:
    if image is not None:
        if len(in_shape) != 3:
            raise GraphError(tr("this network reads {n} numbers, not a picture: enter a row instead", n=math.prod(in_shape)),
                             code="predict_input")
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim < 2 or max(arr.shape) > MAX_IMAGE_SIDE:
            raise GraphError(tr("a picture is rows of brightness values (height × width), at most {n} on a side",
                                n=MAX_IMAGE_SIDE), code="predict_input")
        if spec.train.dataset == "mnist" and tuple(in_shape) == (1, 28, 28):
            return mnist_like(arr, invert)[None], tr("drawn digit made like MNIST's: white on black, 20×20, centred")
        return fit_picture(arr, in_shape, invert), tr("picture resized to the Input's {shape}", shape="×".join(map(str, in_shape)))
    if input is None:
        raise GraphError(tr("give the network one example: a row of numbers, or a picture"), code="predict_input")
    try:
        arr = np.asarray(input, dtype=np.float32)
    except (TypeError, ValueError):
        raise GraphError(tr("the input must be numbers"), code="predict_input") from None
    need = math.prod(in_shape)
    if arr.size != need or not np.isfinite(arr).all():
        raise GraphError(tr("the network reads {need} numbers (Input {shape}), but {got} came", need=need,
                            shape="×".join(map(str, in_shape)), got=int(arr.size)), code="predict_input")
    return arr.reshape(in_shape), None


def predict(spec: GraphSpec, run_id: str, input: Any = None, image: Any = None, invert: str = "auto",
            row: Any = None) -> PredictResult:
    """Every class's probability for one input, by a run's weights — or, for a network that
    predicts a number (Stage 28), its value. ``row``: one value per input column of your table,
    made into numbers the way training made them."""
    check_trainable(spec, N_("run"))
    if spec.train.dataset == "candles":  # Stage 30: its inputs are scaled windows, not values to type in
        raise GraphError(tr("this network reads windows of your candles: see what it says over the held-out period in Data → Candles"),
                         code="predict_input")
    model, build = build_model(spec)
    task = model.task_plan.task
    if task not in ("classification", "regression") or spec.train.dataset in TOKEN_DATASETS:
        raise GraphError(tr("this network does not classify: it gives back pictures or writes text"),
                         code="predict_needs_classifier")  # said before the weights are looked for
    payload = load_run(run_id)
    in_shape = tuple(int(d) for d in _input_shape(build))
    mapped, _how = fit_state_dict(model, payload["state_dict"])
    model.load_state_dict(mapped)
    model.eval()
    fit = run_fit(payload, spec)
    if row is not None:  # Stage 28 — a row of your table's values
        if fit is None:
            raise GraphError(tr("this run did not learn from your table: give the network a row of numbers in the Input's shape"),
                             code="predict_input")
        feats = row_features(fit, row)
        if feats.size != math.prod(in_shape):
            raise GraphError(tr("the network reads {need} numbers (Input {shape}), but {got} came", need=math.prod(in_shape),
                                shape="×".join(map(str, in_shape)), got=int(feats.size)), code="predict_input")
        x, note = feats.reshape(in_shape), tr("your values, made into the network's {n} features the way training made them", n=int(feats.size))
    else:
        x, note = _prepare(spec, in_shape, input, image, invert)
    with torch.no_grad():
        scores = model(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None])
    if task == "regression":  # Stage 28 — the network's number, in the target's units
        raw = float(scores.reshape(-1)[0])
        value = raw * fit.target_std + fit.target_mean if fit is not None else raw
        return PredictResult(run_id=run_id, probs=[], labels=[], top=[], prediction=0, confidence=0.0,
                             input_used=np.asarray(x).round(4).tolist(), note=note, task="regression", value=value,
                             target=fit.target if fit is not None else None)
    if scores.dim() != 2:
        raise GraphError(tr("this network does not classify: it gives back pictures or writes text"),
                         code="predict_needs_classifier")
    probs = torch.softmax(scores[0].double(), dim=-1).tolist()
    labels = class_labels(spec.train.dataset, len(probs), fit.classes if fit is not None else None)
    order = sorted(range(len(probs)), key=lambda i: (-probs[i], i))
    top = [PredictClass(index=i, label=labels[i], prob=probs[i]) for i in order[:TOP]]
    return PredictResult(run_id=run_id, probs=probs, labels=labels, top=top, prediction=order[0],
                         confidence=probs[order[0]], input_used=x.round(4).tolist(), note=note)


__all__ = ["CIFAR10_CLASSES", "class_labels", "fit_picture", "mnist_like", "predict", "run_fit"]
