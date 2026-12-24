"""The training loop and the data preview.

Tiny and self-contained: it trains the assembled model on a **synthetic**
classification task so the whole pipeline (graph → model → training → result)
can be proven with no dataset download and no GPU. The data now comes from the
:mod:`~mlconstructor.datasets` registry (Stage 8) — the default ``blobs`` task is
the original separable Gaussian clusters, kept byte-for-byte — so the trainer and
the ``/data/preview`` modal always agree on what the network sees.

The number of classes is read from the model's own output width (a dry probe
forward), so it always matches the network the user built. Alongside the per-step
loss curve the loop reports a per-epoch **accuracy curve** (Stage 8).

Since Stage 15 a share of the rows (``val_fraction``, 20 % by default) is **held
out**: the network trains on the rest only, and the held-out rows measure how it
does on data it never saw — on separable synthetic sets the training accuracy
alone is always ~100 %, which says nothing. ``val_fraction = 0`` is the original
loop, byte for byte.

Since Stage 16 a further share (``test_fraction``, 10 % by default) is kept for a
**final test**: it is neither trained on nor measured during training — only
:func:`test_run` measures it, on the weights a run kept (:func:`save_trained`) or
on uploaded ones (:func:`adopt_weights`). With both shares at 0 the loop is the
original one.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from .i18n import N_, current_lang, plural, tr
from .builder import build_model
from .datasets import (TOKENS, batch_spans, candle_classes, candle_data, candle_info, candle_settings, canonical_dataset_id,
                       get_dataset,
                       make_rows, split_for, text_stats, tokens_of)
from .mapping import Fit, fit_of, mapping_of, wire
from .generative import (
    EMA,
    UNCOND_PROB,
    ddim_sample,
    ema_decay,
    guide,
    image_items,
    input_roles,
    kl_total,
    lr_factor,
    noise_schedule,
    noisy_batch,
    recon_loss,
    resolve_task,
    set_prior,
)
from .gpu import CUDA_HIDDEN, cuda_available, hidden_message
from .schema import (
    CandlePredictions,
    DataPreview,
    DataSampleRow,
    DrawResult,
    GalleryImage,
    GenerateResult,
    GraphSpec,
    RunInputInfo,
    RunResult,
    TestResult,
    TrainResult,
    TrainSpec,
    WeightsInfo,
)
from .shapes import GraphError, Shape, ShapeError, numel
from .text import UNKNOWN, generate_text, text_tokens
from .weights import arch_key, data_key, fit_state_dict, load_run, read_weights, save_run, weights_bytes
from .watch import LayerWatch
from .optimizers import by_id, make_optimizer, needs_closure, take_step
from .llm_modules import balance_experts
from .layers.growing import end_growth, growing_modules, growth_phase

_PREVIEW_MAX_VALUES = 12  # feature values shown per sample row before truncating
# Checkpoints live under the gitignored data cache (Stage 11).
_CKPT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "checkpoints")
#: Stage 15 — below this many held-out rows each one moves validation accuracy a lot.
_SMALL_VAL = 20
#: Training minus validation accuracy above this reads as overfitting; validation at
#: or above _GOOD_VAL (with a small gap) reads as "generalises".
_OVERFIT_GAP = 0.10
_GOOD_VAL = 0.90
#: Stage 16 — test accuracy this far below validation reads as "tuned to the validation rows".
_TEST_GAP = 0.05
#: Stage 17 — the largest network trained (or loaded) here: real-scale flagships are
#: built on the meta device to inspect; their mini versions train.
MAX_TRAIN_PARAMS = 25_000_000


def _human(n: int) -> str:
    """1.5 billion / 1,5 млрд (Stage 24: in the request's language)."""
    ru = current_lang() == "ru"
    words = (("trillion", "трлн"), ("billion", "млрд"), ("million", "млн"), ("thousand", "тыс."))
    for size, (en, ru_word) in zip((10**12, 10**9, 10**6, 10**3), words):
        if n >= size:
            v = f"{n / size:.1f}".removesuffix(".0")
            return f"{v.replace('.', ',')} {ru_word}" if ru else f"{v} {en}"
    return str(n)


def count_params(spec: GraphSpec) -> int:
    """The network's parameter count, sized on the meta device (no memory taken)."""
    return build_model(spec, meta=True)[1].total_params


def train_block_reason(spec: GraphSpec, build) -> str | None:
    """Stage 19 — why this network cannot be trained (or tested) here yet, in plain
    words; None when it can. Training here teaches one score per class (or the next
    token) from one input: a network with several inputs, or one whose output is a
    picture, a latent or points, builds, runs once and exports instead."""
    return resolve_task(spec, build).reason


def check_trainable(spec: GraphSpec, what: str = N_("train")) -> int:
    """Refuse a network too big for this server before a single weight is made —
    and (Stage 19) one that cannot be trained here, to train or test it."""
    build = build_model(spec, meta=True)[1]
    n = build.total_params
    if n > MAX_TRAIN_PARAMS:
        raise GraphError(
            tr("this network has {n:,} parameters ({n2}), far too big to {what} on this server (the limit is {MAX_TRAIN_PARAMS}). It is here to inspect: every layer and shape of the real model. The flagships in the library come with a mini version that trains here; or shrink the layers", n=n, n2=_human(n), what=tr(what), MAX_TRAIN_PARAMS=_human(MAX_TRAIN_PARAMS)),
            code="too_big", facts={"params": n, "limit": MAX_TRAIN_PARAMS},
        )
    if what in ("train", "test"):
        plan = resolve_task(spec, build)
        if plan.reason:
            raise GraphError(plan.reason, code=plan.code or "task_inputs", node_id=plan.node)
        if what == "train" and plan.task in ("reconstruction", "diffusion") and needs_closure(spec.train):
            raise full_loss_error()
    return n


def full_loss_error() -> GraphError:
    """Stage 31 (addition) — L-BFGS evaluates the loss several times per step and needs the same loss
    every time; a generative network draws new noise (or a new sample) at every evaluation."""
    return GraphError(
        tr("L-BFGS evaluates the loss several times per step and needs the same loss every time, but a generative network draws new noise at every evaluation: choose another optimizer, e.g. AdamW"),
        code="optimizer_full_loss",
    )


def _plural(n: int, word: str, many: str | None = None) -> str:
    return plural(n, word)  # Stage 24: the noun's form in the request's language


def _split_warnings(spec: TrainSpec, n_rows: int, n_val: int, n_test: int, y: torch.Tensor) -> list[str]:
    """What to know about the train / validation / test split of this run (Stages 15–16)."""
    out: list[str] = []
    if not spec.val_fraction:
        out.append(
            tr("Validation is off (0 %): accuracy is measured on the rows the network trained on, so it shows how well it memorised them, not how it does on new data.")
        )
    elif n_val == 0:
        classes = int(torch.unique(y).numel())
        out.append(
            tr("Too few rows to hold any out for validation ({plural}, {plural2}; every class needs a row to train on), so accuracy is measured on the training rows themselves. Add more rows to see how it does on new data.", plural=_plural(n_rows, 'row'), plural2=_plural(classes, 'class', 'classes'))
        )
    elif n_val < _SMALL_VAL:
        out.append(
            tr("Only {plural} held out for validation, so each one moves validation accuracy by {v:.0f} %: too coarse to tell whether it generalises. Add rows for a reliable verdict.", plural=_plural(n_val, 'row'), v=100 / n_val)
        )
    if spec.test_fraction and n_test == 0:
        out.append(
            tr("Too few rows to keep a test part aside as well, so Test has nothing to measure. Add rows, or set Final test to Off.")
        )
    return out


def _text_warnings(spec: TrainSpec, num_classes: int) -> list[str]:
    """Stage 18 — "Your text" with more characters than the network scores. Stage 29 — a
    BPE vocabulary larger than the network scores: it keeps the first tokens only."""
    if canonical_dataset_id(spec.dataset) != "text" or not spec.text:
        return []
    if spec.tokenizer == "bpe":
        full = len(text_tokens(spec.text, spec.bpe_vocab, "bpe", spec.bpe_vocab, TOKENS)[0])
        if full <= num_classes:
            return []
        return [tr("Your BPE vocabulary has {full} tokens, but the network scores {num_classes}: it keeps the first {num_classes} (fewer whole words). Press \"Fit vocabulary\" in Data to give the network all {full}.", full=full, num_classes=num_classes)]
    distinct = len(set(spec.text))
    if distinct <= num_classes:
        return []
    return [
        tr("Your text uses {distinct} different characters, but the network scores {num_classes}: the {v} rarest read as one \"unknown\" character. Press \"Fit vocabulary\" in Data to give every character a token of its own.", distinct=distinct, num_classes=num_classes, v=distinct - num_classes + 1)
    ]


def _fit_verdict(train_acc: float, val_acc: float | None, n_val: int) -> tuple[str, str | None]:
    """Training vs validation accuracy in plain words (Stage 15)."""
    if val_acc is None or n_val < _SMALL_VAL:  # nothing (or too little) held out — the warnings say why
        return "unknown", None
    t, v = round(100 * train_acc), round(100 * val_acc)
    if train_acc - val_acc > _OVERFIT_GAP:
        return "overfits", (
            tr("Overfitting: {t}% on the rows it trained on, but {v}% on rows it never saw. It memorises its training rows instead of learning the rule: try fewer epochs, a Dropout layer or more samples.", t=t, v=v)
        )
    if val_acc >= _GOOD_VAL:
        return "generalises", (
            tr("Generalises: {v}% on rows it never saw, close to the {t}% on its training rows. It learned the rule, not just the rows.", v=v, t=t)
        )
    return "underfits", (
        tr("Not learned yet: {t}% on its training rows, {v}% on new ones. More epochs, a higher learning rate or a bigger network may help, unless the data itself mixes the classes (identical inputs with different labels), which no network can fully separate.", t=t, v=v)
    )


#: Stage 28 — a number to predict: train R² above validation R² by more than this is overfitting
_OVERFIT_R2 = 0.15
_GOOD_R2 = 0.8


def _dec(x: float, digits: int = 2) -> str:
    """A fraction as people write it in the request's language (0.93 / 0,93)."""
    text = f"{x:.{digits}f}"
    if text.startswith("-") and not text.strip("-0."):
        text = text[1:]  # −0.0003 reads 0.00, not -0.00
    return text.replace(".", ",") if current_lang() == "ru" else text


def _sig(x: float, n: int = 4) -> str:
    """A value in the target's own units with ``n`` significant digits, as people write it in the request's
    language: 468.4, 12346, 0.01235 (468,4 in Russian) — never a long tail of decimals."""
    if not math.isfinite(x) or x == 0:
        return _dec(x, 0) if math.isfinite(x) else str(x)
    big = abs(x) >= 1
    digits = max(0, n - len(str(int(abs(x))))) if big else n - 1 - math.floor(math.log10(abs(x)))
    text = f"{x:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")  # 7, not 7.000 (which reads as seven thousand in Russian)
    return text.replace(".", ",") if current_lang() == "ru" else text


def _loss_name(t: TrainSpec) -> str:
    """The error a number is learned by: as your table is wired (Stage 28) — or, for candles
    (Stage 30), as their settings say."""
    return candle_settings(t).loss if canonical_dataset_id(t.dataset) == "candles" else mapping_of(t).loss


def _fit_values(out: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Stage 28 — a number per row: the network's one output against the target."""
    return out.reshape(out.shape[0], -1)[:, 0], y


def _r2(pred: torch.Tensor, target: torch.Tensor) -> float:
    """How much of the target's spread the predictions explain: 1 = every value right, 0 = no
    better than always giving the mean (below 0: worse than that)."""
    p, t = pred.double(), target.double()
    ss_tot = float(((t - t.mean()) ** 2).sum())
    return 1.0 - float(((p - t) ** 2).sum()) / ss_tot if ss_tot > 0 else 0.0


def _fit_verdict_r2(train_r2: float, val_r2: float | None, n_val: int) -> tuple[str, str | None]:
    """Stage 28 — training vs validation R² in plain words."""
    if val_r2 is None or n_val < _SMALL_VAL:
        return "unknown", None
    t, v = _dec(train_r2), _dec(val_r2)
    if train_r2 - val_r2 > _OVERFIT_R2:
        return "overfits", tr("Overfitting: R² {t} on the rows it trained on, but {v} on rows it never saw. It memorises its training rows instead of learning the rule: try fewer epochs, a Dropout layer or more rows.", t=t, v=v)
    if val_r2 >= _GOOD_R2:
        return "generalises", tr("Generalises: R² {v} on rows it never saw, close to {t} on its training rows. It learned the rule, not just the rows.", v=v, t=t)
    return "underfits", tr("Not learned yet: R² {t} on its training rows, {v} on new ones (1 is every value right, 0 no better than always giving the mean). More epochs, a higher learning rate, scaled inputs or a bigger network may help — unless the inputs say little about the target.", t=t, v=v)


def _infer_num_classes(model: nn.Module, in_shape: Shape) -> int:
    was_training = model.training
    model.eval()
    dev = next((p.device for p in model.parameters()), torch.device("cpu"))
    with torch.no_grad():
        probe = model(torch.zeros(2, *in_shape, device=dev))  # batch=2 keeps BatchNorm happy
    if was_training:
        model.train()
    if probe.dim() not in (2, 3):
        raise ShapeError(
            tr("network output must be 2-D (batch, classes) for the v1 classification task; got {shape} — add a Flatten + Linear so the last layer outputs class logits", shape=tuple(probe.shape)),
            code="output_not_classes", facts={"got": list(probe.shape[1:])},
        )
    return int(probe.shape[-1])  # Stage 18: (batch, L, vocab) scores every position


def _fit_labels(out: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Stage 18 — match the scores to the labels: a language model scoring every
    position learns from every next token; one scoring only the last position (or a
    classifier) from the last label."""
    if out.dim() == 3:
        if y.dim() != 2:
            raise GraphError(
                tr("the network scores every position, but this dataset gives one label per row: switch the Output's \"Every position\" off, or train on Your text"),
                code="every_position",
            )
        return out.reshape(-1, out.shape[-1]), y.reshape(-1)
    return out, (y[:, -1] if y.dim() == 2 else y)


#: Measuring a network (no gradients) reads its rows at most this many at a time — or its
#: training batch, if larger, which already fits (with gradients). Reading a whole set in one
#: pass made the memory grow with the data: a GPT graph on Your text with 100 000 windows took
#: gigabytes between epochs. A set that fits in one slice is still measured in one pass, as before.
EVAL_MIN_ROWS = 512


def _eval_rows(t: TrainSpec) -> int:
    """How many rows a network reads at once when it is only measured."""
    return max(int(t.batch_size or 1), EVAL_MIN_ROWS)


def _outputs(model: nn.Module, X: torch.Tensor, rows: int) -> torch.Tensor:
    """The network's outputs for every row of X, `rows` rows at a time (call it under
    no_grad, in eval mode: then every row is read on its own, so slicing changes nothing)."""
    n = int(X.shape[0])
    if n <= rows:
        return model(X)
    return torch.cat([model(X[i:i + rows]) for i in range(0, n, rows)])


def _measure_labels(model: nn.Module, X: torch.Tensor, y: torch.Tensor, loss_fn: nn.Module, rows: int) -> tuple[float, float]:
    """Loss and share of right classes over every row of X (a class per row, or per position
    for a language model), `rows` rows at a time (call it under no_grad, in eval mode): each
    slice's mean loss weighted by its labels, the right answers counted — the scores of every
    position of every row are never all kept at once."""
    n = int(X.shape[0])
    if n <= rows:
        logits, target = _fit_labels(model(X), y)
        return float(loss_fn(logits, target)), float((logits.argmax(-1) == target).float().mean())
    loss_sum, right, count = 0.0, 0, 0
    for i in range(0, n, rows):
        logits, target = _fit_labels(model(X[i:i + rows]), y[i:i + rows])
        k = int(target.numel())
        loss_sum += float(loss_fn(logits, target)) * k
        right += int((logits.argmax(-1) == target).sum())
        count += k
    return loss_sum / max(count, 1), right / max(count, 1)


def _input_shape(build) -> Shape:
    """The graph's per-sample input shape. The sole source (Input) has in-degree
    0, so the topological order lists it first."""
    inputs = list(getattr(build, "inputs", None) or [])
    if len(inputs) > 1:  # Stage 19
        names = ", ".join(i.name or i.id for i in inputs)
        raise GraphError(
            tr("this network takes {inputs} inputs ({names}); the data, training and the test work with one input so far. Run once feeds it random inputs", inputs=len(inputs), names=names),
            code="task_inputs",
        )
    first = build.layers[0]
    if not build.layers or first.out_shape is None:
        raise ShapeError(tr("graph has no Input node to take a shape from"), code="no_input")
    return tuple(int(d) for d in first.out_shape)


def _checkpoint_key(model: nn.Module) -> str:
    """A stable key per architecture — a hash of parameter names and shapes — so a
    checkpoint only ever reloads into the same network."""
    return arch_key(model.state_dict())


def _checkpoint_path(model: nn.Module) -> str:
    return os.path.join(_CKPT_DIR, _checkpoint_key(model) + ".pt")


def _device(want: str = "cpu") -> "torch.device":
    """Where to train (Stage 12). ``"cpu"`` (the default) never touches the GPU — the
    card is shared on this host, so GPU use is an explicit opt-in. ``"cuda"`` asks
    for the GPU and fails clearly if there is none; ``"auto"`` takes the GPU when
    available, else the CPU. A backend started with every GPU hidden never uses one
    (:mod:`~mlconstructor.gpu`)."""
    if want == "cuda":
        if CUDA_HIDDEN:
            raise GraphError(hidden_message(), code="no_gpu")
        if not cuda_available():
            raise GraphError(
                tr("GPU (CUDA) training was requested, but no CUDA device is available on this backend"),
                code="no_gpu",
            )
        return torch.device("cuda")
    if want == "auto":
        return torch.device("cuda" if cuda_available() else "cpu")
    return torch.device("cpu")


#: Stage 26 — early stopping: a held-out loss lower than the best by less than this is no improvement
_MIN_DELTA = 1e-4


def _num(v: float | None) -> float | None:
    """Stage 26 — a value that is not a number (a run that broke down) as None: JSON has no NaN."""
    return v if v is None or math.isfinite(v) else None


def growth_summary(model: nn.Module, grown: list | None = None) -> list[dict]:
    """Stage 34 — every growing network of the model: its node id, how far it grew, what its rules did and the limits
    it reached (the rules of ``grown``, the summary made before the best epoch's weights came back, are kept)."""
    by_name = {m: name for name, m in model.named_modules()}
    keys = {f"_mods.{model._key(nid)}": nid for nid in getattr(model, "order", [])} if hasattr(model, "_key") else {}
    rules = {g["module"]: g for g in (grown or [])}
    out = []
    for m in growing_modules(model):
        name = by_name.get(m, "")
        s = m.summary()
        if name in rules and not s["rules"]:
            s.update(rows=rules[name]["rows"], rules=rules[name]["rules"], limits=rules[name]["limits"])
        # the node it belongs to (a growing network inside a Repeat block: the block)
        node = next((nid for k, nid in keys.items() if name == k or name.startswith(k + ".")), name)
        out.append({"id": node, "module": name, "algorithm": m.algorithm, "output": m.output, "schedule": m.schedule,
                    "max_nodes": m.max_nodes, **s})
    return out


def train_iter(model: nn.Module, in_shape: Shape, spec: TrainSpec, shuffle_seed: int | None = None) -> Iterator[dict]:
    """Train, yielding progress as it happens (Stage 11 live streaming).

    Events: ``{"type":"start", …}`` once; ``{"type":"step", step, loss}`` per
    optimizer step; ``{"type":"epoch", epoch, acc, loss, val_acc, val_loss}`` per
    finished epoch (``acc`` on the training rows, ``val_*`` on the held-out rows or
    None); and finally ``{"type":"done", "result": TrainResult}``. :func:`train_model`
    just drains this, so the streaming and plain ``/train`` paths share one loop
    (hence one trajectory — with ``checkpoint``/``resume`` off and ``val_fraction = 0``
    it is the original loop, byte for byte).

    ``shuffle_seed`` (Stage 35, the final check of Hybrids): another seed for the order of the batches and
    the masks of Dropout, while the rows and the split still follow ``spec.seed`` — so a network trained on
    a new seed still never sees the test rows the search kept out. None: ``spec.seed``, as before. A
    network that makes pictures ignores it."""
    plan = getattr(model, "task_plan", None)
    if plan is not None and plan.task in ("reconstruction", "diffusion"):  # Stage 20
        yield from _generative_iter(model, plan, spec)
        return
    t0 = time.perf_counter()  # Stage 22: the result says how long training took on the server
    regression = plan is not None and plan.task == "regression"  # Stage 28: a number per row
    torch.manual_seed(spec.seed if shuffle_seed is None else int(shuffle_seed))
    device = _device(spec.device)
    model = model.to(device)

    in_shape = tuple(int(d) for d in in_shape)
    num_classes = _infer_num_classes(model, in_shape)
    X, y, groups = make_rows(spec.dataset, in_shape, num_classes, spec, device)

    # Stages 15–16 — hold rows out for validation and for the final test; train on the rest only
    # (Stage 18: rows that overlap, like the windows of a text, are split block by block).
    tr_idx, va_idx, te_idx = split_for(spec, y, groups)
    n_rows, n_val, n_test = int(X.shape[0]), int(va_idx.numel()), int(te_idx.numel())
    y_mean, y_std = 0.0, 1.0
    if regression:  # Stage 28 — learn the target in the training rows' units; errors are told in its own
        yt = y[tr_idx.to(y.device)].double()
        y_mean, y_std = float(yt.mean()), float(yt.std(unbiased=False)) or 1.0
        y = ((y.double() - y_mean) / y_std).float()
    warnings = _split_warnings(spec, n_rows, n_val, n_test, y) + _text_warnings(spec, num_classes)
    Xv = yv = None
    if n_val or n_test:
        if n_val:
            Xv, yv = X[va_idx.to(X.device)], y[va_idx.to(y.device)]
        X, y = X[tr_idx.to(X.device)], y[tr_idx.to(y.device)]  # the test rows are not even kept here
    # else: nothing held out — train (and measure) on every row, exactly as before Stage 15
    # Stage 26 — early stopping watches the loss on the held-out rows: without them it cannot
    patience = int(spec.early_stop or 0)
    if patience and Xv is None:
        warnings.append(tr("Early stopping watches the loss on the held-out rows, and this run keeps none (validation is off, or there are too few rows), so it ran every epoch."))
        patience = 0

    resumed = False
    if spec.resume and os.path.exists(_checkpoint_path(model)):
        try:
            model.load_state_dict(torch.load(_checkpoint_path(model), map_location=device))
            resumed = True
        except Exception:  # architecture changed since the checkpoint — start fresh
            resumed = False

    n = X.shape[0]
    bs = min(spec.batch_size, n)
    opt = make_optimizer(model.parameters(), spec)  # Stage 31 (addition): any of the optimizers
    if by_id(spec.optimizer).family == "full" and bs < n:
        warnings.append(tr("{name} takes every batch for the whole data: with batches of {bs} out of {n} training rows its steps get noisy. A larger batch (up to all {n} rows) or another optimizer trains better", name=tr(by_id(spec.optimizer).name), bs=bs, n=int(n)))
    loss_fn: nn.Module = nn.CrossEntropyLoss()
    fit_rows = _fit_labels
    if regression:  # Stage 28 — squared error (MSE) or absolute error (MAE), as the wiring says
        loss_fn = nn.L1Loss() if _loss_name(spec) == "mae" else nn.MSELoss()
        fit_rows = _fit_values
    total_params = int(sum(p.numel() for p in model.parameters()))
    # Stage 22: how many steps the run takes (the editor's progress ring on the canvas)
    spans = batch_spans(n, bs)  # Stage 38: a lone last row joins the batch before it
    total_steps = spec.epochs * len(spans)
    if spec.steps:
        total_steps = min(total_steps, int(spec.steps))

    yield {
        "type": "start", "device": str(device), "resumed": resumed,
        "num_classes": num_classes, "samples": n_rows, "total_params": total_params,
        "train_samples": int(n), "val_samples": n_val, "test_samples": n_test,
        "total_steps": total_steps, "epochs": spec.epochs,
    }

    eval_rows = _eval_rows(spec)

    def _evaluate(Xs: torch.Tensor, ys: torch.Tensor) -> tuple[float, float]:
        """Loss and accuracy on a set in eval mode (no RNG, no grads), so measuring
        between epochs leaves the training trajectory exactly as it was — `eval_rows`
        rows at a time, so the memory does not grow with the set."""
        was_training = model.training
        model.eval()
        with torch.no_grad():
            if regression:  # Stage 28: R² for a number to predict (a number per row: all kept, small)
                out, target = fit_rows(_outputs(model, Xs, eval_rows), ys)
                loss_v, acc_v = float(loss_fn(out, target)), _r2(out, target)
            else:  # the share of right classes
                loss_v, acc_v = _measure_labels(model, Xs, ys, loss_fn, eval_rows)
        if was_training:
            model.train()
        return loss_v, acc_v

    def _mae(Xs: torch.Tensor, ys: torch.Tensor) -> float | None:
        """Stage 28 — how far off the predictions are on average, in the target's own units."""
        if not regression:
            return None
        was_training = model.training
        model.eval()
        with torch.no_grad():
            out, target = fit_rows(_outputs(model, Xs, eval_rows), ys)
            v = float((out - target).abs().mean()) * y_std
        if was_training:
            model.train()
        return _num(v)

    def _save() -> str:
        os.makedirs(_CKPT_DIR, exist_ok=True)
        torch.save(model.state_dict(), _checkpoint_path(model))
        return _checkpoint_key(model)

    loss_curve: list[float] = []
    acc_curve: list[float] = []
    val_acc_curve: list[float] = []
    val_loss_curve: list[float] = []
    step = 0
    stop = False
    best_acc = -1.0
    growers = growing_modules(model)  # Stage 34: growing networks grow in the phases their training order says
    ckpt_key: str | None = None
    # Stage 26: every layer's weights and gradients as it trains, and early stopping's best epoch
    watch = LayerWatch(model, spec.epochs)
    watch.snapshot(0)
    best_val, best_epoch, best_state, bad = math.inf, None, None, 0
    stopped_epoch = diverged = None
    epochs_done = 0
    model.train()
    for epoch in range(spec.epochs):
        gradient = growth_phase(model, epoch, spec.epochs) if growers else True
        perm = torch.randperm(n)
        for a, b in spans:
            idx = perm[a:b]
            if not gradient:  # Stage 34 — a growth phase: the growing networks grow on the batch, no gradient step
                with torch.no_grad():
                    lv = float(loss_fn(*fit_rows(model(X[idx]), y[idx])))
                loss_curve.append(lv)
                step += 1
                yield {"type": "step", "step": step, "loss": lv}
                if spec.steps and step >= spec.steps:
                    stop = True
                    break
                continue
            opt.zero_grad()
            loss = loss_fn(*fit_rows(model(X[idx]), y[idx]))
            lv = float(loss.detach())
            # Stage 26: a loss or a gradient that is no longer a number would wreck the weights —
            # stop before the step, keeping the weights that still work
            if not math.isfinite(lv):
                watch.mark_broken()
                diverged, stop = step + 1, True
                break
            loss.backward()
            if not watch.after_backward():
                diverged, stop = step + 1, True
                break
            # L-BFGS evaluates the same batch again; its weights are put back if its step breaks them
            if not take_step(opt, model, loss, lambda: loss_fn(*fit_rows(model(X[idx]), y[idx]))):
                watch.mark_broken()
                diverged, stop = step + 1, True
                break
            loss_curve.append(lv)
            step += 1
            yield {"type": "step", "step": step, "loss": lv}
            if spec.steps and step >= spec.steps:
                stop = True
                break
        if not stop:  # a full epoch finished — record its accuracy (and maybe checkpoint)
            epochs_done = epoch + 1
            acc = _evaluate(X, y)[1]
            acc_curve.append(acc)
            val_loss = val_acc = None
            if Xv is not None:
                val_loss, val_acc = _evaluate(Xv, yv)
                val_acc_curve.append(val_acc)
                val_loss_curve.append(val_loss)
            yield {
                "type": "epoch", "epoch": epoch + 1, "acc": acc,
                "loss": loss_curve[-1] if loss_curve else None,
                "val_acc": val_acc, "val_loss": val_loss,
            }
            watch.snapshot(epoch + 1)
            score = acc if val_acc is None else val_acc  # keep the weights that do best on new data
            if spec.checkpoint and score > best_acc:
                best_acc = score
                ckpt_key = _save()
            if patience:  # Stage 26 — early stopping on the held-out loss
                if val_loss < best_val - _MIN_DELTA:
                    best_val, best_epoch, bad = val_loss, epoch + 1, 0
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= patience and epoch + 1 < spec.epochs:
                        stopped_epoch, stop = epoch + 1, True
        if stop:
            break
    if growers:
        end_growth(model)  # the last clean-up of every growing network still growing
    watch.finish(epochs_done + 1 if (stop and stopped_epoch is None) else epochs_done)
    if stopped_epoch is not None or diverged is not None:
        yield {"type": "stopped", "reason": "early" if stopped_epoch is not None else "diverged",
               "epoch": stopped_epoch, "best_epoch": best_epoch, "step": diverged}
    growing_summary = growth_summary(model) if growers else []
    if best_state is not None and best_epoch != epochs_done:  # keep the best epoch's weights
        model.load_state_dict(best_state)
        growing_summary = growth_summary(model, growing_summary)

    model.eval()
    final_loss, accuracy = _evaluate(X, y)
    final_mae = _mae(X, y)
    final_val_loss = final_val_accuracy = final_val_mae = None
    if Xv is not None:
        final_val_loss, final_val_accuracy = _evaluate(Xv, yv)
        final_val_mae = _mae(Xv, yv)
    if not acc_curve:  # step cap stopped us before any epoch completed
        acc_curve.append(accuracy)
        if final_val_accuracy is not None:
            val_acc_curve.append(final_val_accuracy)
            val_loss_curve.append(final_val_loss)
    if spec.checkpoint and ckpt_key is None:  # stopped before any epoch finished — save final
        ckpt_key = _save()
    if device.type == "cuda":  # hand the shared card back: weights, data and cached blocks
        model.to("cpu")
        del X, y, Xv, yv
        torch.cuda.empty_cache()

    if diverged is not None:
        warnings.append(tr("Training broke down at step {step}: the numbers grew too large to count (the loss or a gradient became infinite), so it stopped there and kept the weights of the step before. Lower the learning rate — try a tenth of it.", step=diverged))
    final_score = accuracy if final_val_accuracy is None else final_val_accuracy
    fit, fit_note = (_fit_verdict_r2 if regression else _fit_verdict)(accuracy, final_val_accuracy, n_val)
    wired = fit_of(spec, in_shape, num_classes)  # Stage 28: your table — its target and classes by name
    result = TrainResult(
        ok=True,
        loss_curve=loss_curve,
        acc_curve=acc_curve,
        final_loss=_num(final_loss),
        final_accuracy=accuracy,
        steps=step,
        device=str(device),
        total_params=total_params,
        checkpoint=ckpt_key,
        best_accuracy=(best_acc if best_acc >= 0 else final_score),
        resumed=resumed,
        val_acc_curve=val_acc_curve,
        val_loss_curve=val_loss_curve,
        final_val_accuracy=final_val_accuracy,
        final_val_loss=final_val_loss,
        train_samples=int(n),
        val_samples=n_val,
        fit=fit,
        fit_note=fit_note,
        warnings=warnings,
        test_samples=n_test,
        seconds=round(time.perf_counter() - t0, 3),
        early_stop=patience,
        best_epoch=best_epoch if patience else None,
        stopped_epoch=stopped_epoch,
        diverged_step=diverged,
        layers=watch.traces,
        layers_total=watch.total,
        grad_warnings=watch.warnings(),
        task="regression" if regression else "classification",
        metric="r2" if regression else "accuracy",
        final_mae=final_mae,
        final_val_mae=final_val_mae,
        target=wired.target if wired else None,
        classes=wired.classes if wired else None,
        growing=growing_summary,
    )
    yield {"type": "done", "result": result}


def score_parts(model: nn.Module, in_shape: Shape, spec: TrainSpec) -> dict:
    """Stage 35 — a network trained here, measured on the parts of its own split without saving a run (the
    final check of Hybrids trains several: saving each would push the user's own runs out). ``test`` — the
    share of right classes (R² for a network that answers with a number) on the test rows, with validation
    and training beside it; None for a part without rows. The rows and the split follow ``spec.seed``, as
    in :func:`train_iter`."""
    model = model.to(torch.device("cpu"))
    model.eval()
    plan = getattr(model, "task_plan", None)
    regression = plan is not None and plan.task == "regression"
    in_shape = tuple(int(d) for d in in_shape)
    num_classes = _infer_num_classes(model, in_shape)
    X, y, groups = make_rows(spec.dataset, in_shape, num_classes, spec, torch.device("cpu"))
    tr_rows, va, te = split_for(spec, y, groups)
    rows = _eval_rows(spec)
    if regression:  # the target in the training rows' units, as the network learned it
        yt = y[tr_rows].double()
        y_mean, y_std = float(yt.mean()), float(yt.std(unbiased=False)) or 1.0

        def measure(idx: torch.Tensor) -> float:
            out, target = _fit_values(_outputs(model, X[idx], rows), ((y[idx].double() - y_mean) / y_std).float())
            return _r2(out, target)
    else:
        loss_fn = nn.CrossEntropyLoss()

        def measure(idx: torch.Tensor) -> float:
            return _measure_labels(model, X[idx], y[idx], loss_fn, rows)[1]

    with torch.no_grad():
        parts = {name: (_num(float(measure(idx))) if idx.numel() else None)
                 for name, idx in (("test", te), ("validation", va), ("train", tr_rows))}
    return {**parts, "metric": "r2" if regression else "accuracy",
            "rows": {"train": int(tr_rows.numel()), "validation": int(va.numel()), "test": int(te.numel())}}


def train_model(model: nn.Module, in_shape: Shape, spec: TrainSpec) -> TrainResult:
    """Train and return the final result (drains :func:`train_iter`)."""
    result: TrainResult | None = None
    for event in train_iter(model, in_shape, spec):
        if event["type"] == "done":
            result = event["result"]
    assert result is not None, "train_iter did not yield a result"
    return result


def data_shapes(spec: GraphSpec) -> tuple[Shape, int]:
    """The shape of one row and the number of classes of the data this network trains on
    — from the graph's shapes alone, no weights made (Stage 17)."""
    model, build = build_model(spec, meta=True)
    plan = model.task_plan
    if plan.task in ("reconstruction", "diffusion"):  # Stage 20: the pictures it learns from
        return plan.in_shapes[plan.image_input], int(spec.train.num_classes)
    in_shape = _input_shape(build)
    # the class count is the Output's last dimension — no forward pass on meta tensors needed
    out = next((s for s in reversed(build.layers) if s.type == "Output" and s.out_shape), None)
    return in_shape, (int(out.out_shape[-1]) if out else _infer_num_classes(build_model(spec)[0], in_shape))


def data_preview(spec: GraphSpec, rows: int = 6) -> DataPreview:
    """A few real rows of the training set for the graph the user built, plus its
    format (Stage 8's data modal). Uses the *same* generator and seed as training,
    so these are exactly the first rows the model will be trained on."""
    in_shape, num_classes = data_shapes(spec)
    device = torch.device("cpu")

    ds = get_dataset(spec.train.dataset)
    k = max(1, min(int(rows), 50))
    # Draw from the SAME generator, seed and sample count as training (the same
    # spec), so these are exactly the first rows of the training data — the noise
    # is drawn after the labels, so a smaller draw would NOT line up.
    try:
        X, y, groups = make_rows(spec.train.dataset, in_shape, num_classes, spec.train, device)
    except GraphError as exc:
        if ds.id != "candles" or exc.code not in _CANDLE_FIT_CODES:
            raise
        return _unfitted_candles(spec, ds, in_shape, num_classes)  # Stage 30: the candles before the network fits them
    k = min(k, X.shape[0])
    # Stages 15–16 — the same split as training: mark the validation and test rows.
    tr_idx, va_idx, te_idx = split_for(spec.train, y, groups)
    is_text = ds.id == "text"
    vocab = tokens_of(spec.train, num_classes)[0] if is_text else None  # Stage 29: characters or BPE pieces
    held = torch.zeros(int(X.shape[0]), dtype=torch.bool)
    held[va_idx] = True
    tested = torch.zeros(int(X.shape[0]), dtype=torch.bool)
    tested[te_idx] = True

    flat = X[:k].reshape(k, -1)
    regression = y.is_floating_point() and y.dim() == 1  # Stage 28: a number to predict
    out_rows: list[DataSampleRow] = []
    for i in range(k):
        vals = flat[i].tolist()
        out_rows.append(
            DataSampleRow(
                label=0 if regression else (int(y[i]) if y.dim() == 1 else int(y[i, -1])),
                value=float(y[i]) if regression else None,
                values=[round(float(v), 3) for v in vals[:_PREVIEW_MAX_VALUES]],
                truncated=len(vals) > _PREVIEW_MAX_VALUES,
                total=len(vals),
                split="test" if bool(tested[i]) else ("validation" if bool(held[i]) else "train"),
                text="".join(vocab[int(v)] for v in X[i].tolist()) if vocab else None,
                label_text=vocab[int(y[i] if y.dim() == 1 else y[i, -1])] if vocab else None,
            )
        )

    return DataPreview(
        dataset=ds.id,
        dataset_name=tr(ds.name),  # Stage 27: in the request's language, as the dataset picker says it
        description=tr(ds.description),
        input_shape=list(in_shape),
        dtype=str(X.dtype).replace("torch.", ""),
        num_classes=num_classes,
        num_samples=int(X.shape[0]),  # actual rows (synthetic = samples; custom = your row count)
        feature_count=numel(in_shape),
        rows=out_rows,
        train_samples=int(tr_idx.numel()),
        val_samples=int(va_idx.numel()),
        test_samples=int(te_idx.numel()),
        **(text_stats(spec.train, num_classes) if is_text else {}),
        # Stage 27 — your data: every row's part, for the editor's table
        parts=_table_parts(spec, held.long() + 2 * tested.long()) if ds.id == "custom" else None,
        **_wiring(spec, in_shape, num_classes),
        **(_candle_preview(spec.train) if ds.id == "candles" else {}),
    )


def _candle_preview(t: TrainSpec, info: dict | None = None) -> dict:
    """Stage 30 — the candles as the Data window draws them, with the task and the classes."""
    s = candle_settings(t)
    return {"candles": info if info is not None else candle_info(t), "task": "regression" if s.target == "return" else "classification",
            "classes": candle_classes(s), "features": list(s.features)}


def _verdict(acc: float, base: float, n: int) -> tuple[str, float]:
    """Stage 30 — a share right against the baseline's over ``n`` windows: "worse" (no better), "chance" (a gap
    under two standard errors — a share of n windows moves by sqrt(p(1 − p) / n) by luck alone), else "beats";
    with that standard error."""
    luck = math.sqrt(max(base * (1.0 - base), 1e-9) / max(1, n))
    return ("worse" if acc <= base else ("chance" if acc - base < 2 * luck else "beats")), luck


#: what keeps the network from reading a window of candles (its Input, its outputs) — not the candles themselves
_CANDLE_FIT_CODES = ("custom_row_length", "custom_label_range", "regression_output")


def _unfitted_candles(spec: GraphSpec, ds, in_shape: Shape, num_classes: int) -> DataPreview:
    """Stage 30 — the candles while the network does not fit a window yet: the Data window draws
    them and offers the fixes (the live check names the mismatch too); there are no rows to show."""
    info = candle_info(spec.train)
    per_part = [sum(c) for c in info["class_counts"]]
    return DataPreview(
        dataset=ds.id, dataset_name=tr(ds.name), description=tr(ds.description), input_shape=list(in_shape),
        dtype="float32", num_classes=num_classes, num_samples=info["used"], feature_count=numel(in_shape), rows=[],
        train_samples=per_part[0], val_samples=per_part[1], test_samples=per_part[2],
        **_candle_preview(spec.train, info),
    )


def candle_predict(spec: GraphSpec, run_id: str) -> CandlePredictions:
    """Stage 30 — what a run trained on candles says about the held-out period (the test part,
    else validation), window by window next to what happened — and the plain baseline it has
    to beat: always the training part's most frequent direction, or always its mean return."""
    payload = load_run(run_id)  # a stale id is "not found", whatever the graph
    t = spec.train
    if canonical_dataset_id(t.dataset) != "candles":
        raise GraphError(tr("the period's predictions are for a network trained on candles: choose «Candles» as the dataset, train, then look"),
                         code="candles_missing")
    check_trainable(spec, N_("run"))
    model, build = build_model(spec)
    in_shape = _input_shape(build)
    mapped, _how = fit_state_dict(model, payload["state_dict"])
    model.load_state_dict(mapped)
    model.eval()
    num_classes = _infer_num_classes(model, in_shape)
    X, y, groups = make_rows(t.dataset, in_shape, num_classes, t, torch.device("cpu"))
    tr_rows, va, te = split_for(t, y, groups)
    part, idx = ("test", te) if te.numel() else ("validation", va)
    if not idx.numel():
        raise GraphError(tr("there is no held-out period to predict: set «Check on new data» or «Final test» above 0 % and train again"),
                         code="no_test_part")
    used = candle_data(t)["used"]
    ends = [int(used[int(i)]) for i in idx.tolist()]
    period = tr("over the test period") if part == "test" else tr("over the validation period")
    same = None if payload["data"] is None else payload["data"] == data_key(t, in_shape, num_classes)
    warnings: list[str] = []
    if same is False:
        warnings.append(tr("These weights were trained on other candles or other settings, so some of these windows may have been among their training windows: train again with the current settings, then look."))
    if int(idx.numel()) < _SMALL_VAL:
        warnings.append(tr("Only {plural} in the held-out period: too few for a reliable reading. Open more candles.", plural=_plural(int(idx.numel()), 'window')))
    with torch.no_grad():
        out = _outputs(model, X[idx], _eval_rows(t))
    if model.task_plan.task == "regression":
        yt = y[tr_rows].double()
        y_mean, y_std = float(yt.mean()), float(yt.std(unbiased=False)) or 1.0
        pred = _fit_values(out, y[idx])[0].double() * y_std + y_mean  # back in % of the price
        act = y[idx].double()
        r2, base = _r2(pred, act), _r2(torch.full_like(act, y_mean), act)
        sign = float(((pred > 0) == (act > 0)).double().mean())
        mae = float((pred - act).abs().mean())
        note = tr("R² {r2} {period} (always the training mean return: {base}); the sign is right {sign}% of the time, off by {mae}% on average.",
                  r2=_dec(r2), period=period, base=_dec(base), sign=round(100 * sign), mae=_sig(mae))
        if r2 <= max(base, 0.0):
            note += " " + tr("No better than always giving the training mean return: in this period the network found nothing that holds.")
        return CandlePredictions(run_id=run_id, part=part, ends=ends, actual=[round(float(v), 5) for v in act],
                                 predicted=[round(float(v), 5) for v in pred], r2=r2, mae=mae, sign_right=sign, baseline=base,
                                 note=note, warnings=warnings, verdict="beats" if r2 > max(base, 0.0) else "worse")
    classes = candle_classes(candle_settings(t)) or []
    logits, act = _fit_labels(out, y[idx])
    probs = torch.softmax(logits[:, : max(1, len(classes))].float(), dim=-1)
    conf, pred = probs.max(-1)
    acc = float((pred == act).float().mean())
    counts = torch.bincount(y[tr_rows].long(), minlength=len(classes)) if tr_rows.numel() else torch.zeros(len(classes))
    common = int(counts.argmax()) if len(classes) else 0
    base = float((act == common).float().mean())
    name = classes[common] if classes else ""
    note = tr("{acc}% right {period}; always «{cls}» would be right {base}% of the time.", acc=round(100 * acc), period=period, cls=name, base=round(100 * base))
    verdict, luck = _verdict(acc, base, int(act.numel()))
    if verdict == "worse":
        note += " " + tr("No better than always giving the same answer: in this period the network found nothing that holds.")
    elif verdict == "chance":
        note += " " + tr("Within chance: with {n} windows a share moves by about ±{pts} points by luck alone, so this period does not show the network found a rule.", n=int(act.numel()), pts=round(200 * luck))
    return CandlePredictions(run_id=run_id, part=part, ends=ends, actual=[float(v) for v in act], predicted=[float(v) for v in pred],
                             confidence=[round(float(v), 4) for v in conf], classes=classes, accuracy=acc, baseline=base,
                             baseline_class=name or None, note=note, warnings=warnings, verdict=verdict)


def _wiring(spec: GraphSpec, in_shape: Shape, num_classes: int) -> dict:
    """Stage 28 — your table as wired: the task, the input features, the target, the classes."""
    fit = fit_of(spec.train, in_shape, num_classes)
    if fit is None:
        return {}
    return {"task": fit.task, "features": fit.features, "target": fit.target, "classes": fit.classes, "dropped": fit.dropped}


def _table_parts(spec: GraphSpec, parts: torch.Tensor) -> list[int]:
    """Every row's part — for a table, per table row: rows that do not train (no target, or left
    out by "drop") are -1."""
    if spec.train.table is None:
        return parts.tolist()
    in_shape, num_classes = data_shapes(spec)
    kept = wire(spec.train, in_shape, num_classes).kept
    out = [-1] * len(spec.train.table.rows)
    for k, i in enumerate(kept):
        out[i] = int(parts[k])
    return out


# --------------------------------------------------------------------------- #
# Stage 16 — keep the trained weights, start from saved ones, the final test
# --------------------------------------------------------------------------- #
def save_trained(model: nn.Module, in_shape: Shape, spec: TrainSpec, result: TrainResult) -> TrainResult:
    """Keep the trained weights on the server as a run and put its id into the
    result (download, Test, or the next run's start). A storage failure never
    fails the training — the result says what could not be kept."""
    try:
        model = model.to("cpu")
        plan = getattr(model, "task_plan", None)
        if plan is not None and plan.task in ("reconstruction", "diffusion"):  # Stage 20: the pictures' rows
            in_shape = plan.in_shapes[plan.image_input]
            num_classes = int(spec.num_classes)
        else:
            num_classes = _infer_num_classes(model, tuple(int(d) for d in in_shape))
        metrics = {
            "dataset": canonical_dataset_id(spec.dataset),
            "final_accuracy": result.final_accuracy,
            "final_val_accuracy": result.final_val_accuracy,
            "final_loss": result.final_loss,
            "steps": result.steps,
            "task": result.task,
        }
        fit = fit_of(spec, in_shape, num_classes)
        if fit is not None:  # Stage 28 — how your table became numbers, learned from the training rows
            metrics["mapping"] = fit.to_json()
        raw = weights_bytes(model, data=data_key(spec, in_shape, num_classes), metrics=metrics)
        result.run_id = save_run(raw)
    except OSError as exc:
        result.warnings.append(
            tr("The trained weights could not be kept on the server ({v}), so Save weights and Test are unavailable for this run.", v=exc.strerror or exc)
        )
    return result


def start_from_run(model: nn.Module, spec: TrainSpec) -> TrainSpec:
    """Load the weights of ``spec.init_run`` into the model (they must fit the
    graph) and turn ``resume`` off, so a checkpoint cannot overwrite them."""
    if not spec.init_run:
        return spec
    payload = load_run(spec.init_run)
    mapped, _how = fit_state_dict(model, payload["state_dict"])
    model.load_state_dict(mapped)
    return spec.model_copy(update={"resume": False})


def _test_reading(test_acc: float, val_acc: float | None, n_test: int, same: bool | None) -> tuple[list[str], str | None]:
    """The final test in plain words: is it a fair check, and how does it compare."""
    warnings: list[str] = []
    if same is False:
        warnings.append(
            tr("These weights were trained on other data or another split, so some of the test rows may have been among their training rows: this test is not a fair check. Train again with the current settings, then test.")
        )
    elif same is None:
        warnings.append(
            tr("These weights carry no record of the data they were trained on, so there is no telling whether the test rows were among it.")
        )
    if n_test < _SMALL_VAL:
        warnings.append(
            tr("Only {plural} in the test part, so each one moves test accuracy by {v:.0f} %: too coarse for a reading. Add rows for a reliable test.", plural=_plural(n_test, 'row'), v=100 / n_test)
        )
        return warnings, None
    t = round(100 * test_acc)
    if val_acc is None:
        return warnings, tr("{t}% on the test rows: rows used neither for training nor for judging the epochs.", t=t)
    v = round(100 * val_acc)
    if test_acc < val_acc - _TEST_GAP:
        return warnings, (
            tr("Lower than on validation ({t}% vs {v}%): the settings may have been tuned to the validation rows. Trust the test number: it is the honest one.", t=t, v=v)
        )
    if test_acc > val_acc + _TEST_GAP:
        return warnings, (
            tr("{t}% on the test rows vs {v}% on validation: small parts vary by chance, so neither number is exact.", t=t, v=v)
        )
    return warnings, (
        tr("Confirmed: {t}% on the test rows, in line with {v}% on validation. The numbers hold on rows used for nothing else.", t=t, v=v)
    )


def test_run(spec: GraphSpec, run_id: str) -> TestResult:
    """The final test: a run's weights on this graph's test rows (and, for
    comparison, on its validation and training rows). Says whether the weights
    were trained on this very split — only then is it a fair check."""
    payload = load_run(run_id)  # a stale id is "not found", whatever the graph
    check_trainable(spec, N_("test"))
    model, build = build_model(spec)
    if model.task_plan.task in ("reconstruction", "diffusion"):  # Stage 20
        return _generative_test(spec, run_id, payload, model)
    in_shape = _input_shape(build)
    mapped, _how = fit_state_dict(model, payload["state_dict"])
    model.load_state_dict(mapped)
    model.eval()
    num_classes = _infer_num_classes(model, in_shape)
    t = spec.train
    X, y, groups = make_rows(t.dataset, in_shape, num_classes, t, torch.device("cpu"))
    tr_rows, va, te = split_for(t, y, groups)
    if not te.numel():
        raise GraphError(
            (tr("there is no test part to measure: set Final test to 10 % or more and train again (the test rows have to be kept out of training), then press Test") if not t.test_fraction else tr("too few rows to keep a test part aside: add rows (every class needs a row to train on first)")),
            code="no_test_part" if not t.test_fraction else "few_rows",
        )
    regression = model.task_plan.task == "regression"  # Stage 28
    if regression:
        return _regression_test(spec, run_id, payload, model, X, y, tr_rows, va, te, in_shape, num_classes)
    loss_fn = nn.CrossEntropyLoss()

    rows = _eval_rows(t)

    def evaluate(idx: torch.Tensor) -> tuple[float, float]:
        with torch.no_grad():
            return _measure_labels(model, X[idx], y[idx], loss_fn, rows)

    test_loss, test_acc = evaluate(te)
    val_acc = evaluate(va)[1] if va.numel() else None
    train_acc = evaluate(tr_rows)[1] if tr_rows.numel() else None
    same = None if payload["data"] is None else payload["data"] == data_key(t, in_shape, num_classes)
    warnings, note = _test_reading(test_acc, val_acc, int(te.numel()), same)
    confirmed = val_acc is not None and int(te.numel()) >= _SMALL_VAL and abs(test_acc - val_acc) <= _TEST_GAP
    return TestResult(
        run_id=run_id,
        accuracy=test_acc,
        loss=test_loss,
        samples=int(te.numel()),
        val_accuracy=val_acc,
        train_accuracy=train_acc,
        val_samples=int(va.numel()),
        train_samples=int(tr_rows.numel()),
        same_split=same,
        note=note,
        confirmed=bool(confirmed),
        warnings=warnings,
    )


def _regression_test(spec: GraphSpec, run_id: str, payload: dict, model: nn.Module, X: torch.Tensor, y: torch.Tensor,
                     tr_rows: torch.Tensor, va: torch.Tensor, te: torch.Tensor, in_shape: Shape, num_classes: int) -> TestResult:
    """Stage 28 — the final test of a network that predicts a number: R² and the average error
    (in the target's units) on the test rows, against validation and training."""
    t = spec.train
    yt = y[tr_rows].double()
    y_mean, y_std = float(yt.mean()), float(yt.std(unbiased=False)) or 1.0
    loss_fn = nn.L1Loss() if _loss_name(t) == "mae" else nn.MSELoss()

    rows = _eval_rows(t)

    def evaluate(idx: torch.Tensor) -> tuple[float, float, float]:
        with torch.no_grad():
            out, target = _fit_values(_outputs(model, X[idx], rows), ((y[idx].double() - y_mean) / y_std).float())
            return float(loss_fn(out, target)), _r2(out, target), float((out - target).abs().mean()) * y_std

    test_loss, test_r2, test_mae = evaluate(te)
    val = evaluate(va) if va.numel() else None
    train = evaluate(tr_rows) if tr_rows.numel() else None
    same = None if payload["data"] is None else payload["data"] == data_key(t, in_shape, num_classes)
    warnings: list[str] = []
    if same is False:
        warnings.append(tr("These weights were trained on other data or another split, so some of the test rows may have been among their training rows: this test is not a fair check. Train again with the current settings, then test."))
    note = None
    if int(te.numel()) >= _SMALL_VAL:
        note = (tr("R² {t} on the test rows, {v} on validation; off by {mae} on average.", t=_dec(test_r2), v=_dec(val[1]), mae=_sig(test_mae))
                if val is not None else tr("R² {t} on the test rows; off by {mae} on average.", t=_dec(test_r2), mae=_sig(test_mae)))
    else:
        warnings.append(tr("Only {plural} in the test part: too few for a reliable reading. Add rows.", plural=_plural(int(te.numel()), 'row')))
    confirmed = val is not None and int(te.numel()) >= _SMALL_VAL and abs(test_r2 - val[1]) <= _OVERFIT_R2
    return TestResult(
        run_id=run_id, accuracy=test_r2, loss=test_loss, samples=int(te.numel()),
        val_accuracy=val[1] if val else None, train_accuracy=train[1] if train else None,
        val_samples=int(va.numel()), train_samples=int(tr_rows.numel()), same_split=same, note=note,
        confirmed=bool(confirmed), warnings=warnings, task="regression", metric="r2",
        mae=_num(test_mae), val_mae=_num(val[2]) if val else None, train_mae=_num(train[2]) if train else None,
    )


def adopt_weights(spec: GraphSpec, raw: bytes) -> WeightsInfo:
    """Load a weights file into this graph (it must fit), keep it as a run and
    say how it matched and whether it knows its training data."""
    check_trainable(spec, N_("load weights into"))  # a real-scale graph is refused before the file is read
    payload = read_weights(raw)
    model, build = build_model(spec)
    in_shape = _input_shape(build)
    mapped, how = fit_state_dict(model, payload["state_dict"])
    model.load_state_dict(mapped)
    num_classes = _infer_num_classes(model, in_shape)
    data = payload["data"]
    same = None if data is None else data == data_key(spec.train, in_shape, num_classes)
    run_id = save_run(weights_bytes(mapped, data=data, metrics=payload["metrics"]))
    note = (
        (tr("Weights loaded: all {mapped} tensors match this graph by name.", mapped=len(mapped)) if how == "names" else tr("Weights loaded by position: the names differ (as in a file saved by the exported script), but all {mapped} shapes match.", mapped=len(mapped)))
    )
    if same is False:
        note += tr(" They were trained on other data or another split, so Test will not be a fair check.")
    elif same is None:
        note += tr(" The file does not say which data it was trained on.")
    return WeightsInfo(
        run_id=run_id,
        tensors=len(mapped),
        params=int(sum(p.numel() for p in model.parameters())),
        matched=how,
        data_known=data is not None,
        same_split=same,
        metrics=payload["metrics"],
        note=note,
    )


#: Stage 19 — what random values suit each Input (moved to mlconstructor.generative in Stage 20)
_input_kinds = input_roles


# --------------------------------------------------------------------------- #
# Stage 20 — teach it to generate: reconstruction (autoencoder, VAE) and diffusion
# --------------------------------------------------------------------------- #
_GEN_EVAL_ROWS = 2048  # rows measured after every epoch (a fixed subset: the same rows each time)
_GALLERY_STEPS = 25    # sampler steps for the pictures shown while training


class _Gen:
    """Everything a generative run needs to know, in one place: the data, how its
    pictures map to the network's signal and back, the loss, and drawing."""

    def __init__(self, model: nn.Module, plan, spec: TrainSpec, device: torch.device):
        self.model, self.plan, self.spec, self.device = model, plan, spec, device
        self.order = list(model.input_ids)
        self.diffusion = plan.task == "diffusion"
        shape = plan.in_shapes[plan.image_input]
        X, y, self.groups = make_rows(spec.dataset, shape, int(spec.num_classes), spec, device)
        self.X, self.y = X.float(), y
        self.unit = bool(self.X.numel()) and float(self.X.min()) >= 0.0 and float(self.X.max()) <= 1.0
        self.classes = int(self.y.max()) + 1 if self.y.numel() and self.y.dim() == 1 else 0
        self.null = None
        if self.diffusion:
            self.alphas = noise_schedule(int(spec.diffusion_steps)).to(device)
            if plan.class_input:
                if plan.class_rows < self.classes:
                    raise GraphError(
                        tr("the class embedding has {class_rows} rows, but the data has {classes} classes: give it at least {classes} (one more, {v}, lets it also draw without a class, which makes the pictures sharper)", class_rows=plan.class_rows, classes=self.classes, v=self.classes + 1),
                        code="class_rows", facts={"classes": self.classes, "input": plan.class_input},
                    )
                if plan.class_rows > self.classes:
                    self.null = plan.class_rows - 1  # the spare row: "no class"
            self.kind = "mse"
            self.loss_name = tr("error in seeing the noise (mean squared)")
        else:
            want = spec.recon_loss
            self.kind = want if want != "auto" else ("bce" if plan.sigmoid_out and self.unit else "mse")
            self.per_example = max(1, math.prod(plan.out_shape))
            what = (tr("cross-entropy") if self.kind == "bce" else tr("mean squared error"))
            self.loss_name = tr("reconstruction error ({what})", what=what) + (" + KL" if plan.vae else "")

    # -- signal <-> picture
    def signal(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2 - 1 if (self.diffusion and self.unit) else x

    def picture(self, x: torch.Tensor) -> torch.Tensor:
        if self.unit:
            return ((x + 1) / 2 if self.diffusion else x).clamp(0, 1)
        flat = x.flatten(1)
        lo, hi = flat.min(1).values.view(-1, *[1] * (x.dim() - 1)), flat.max(1).values.view(-1, *[1] * (x.dim() - 1))
        return (x - lo) / (hi - lo + 1e-8)

    # -- the loss of a batch: (total, reconstruction, kl); the last two only for reconstruction
    def loss(self, xb: torch.Tensor, yb: torch.Tensor, gen: torch.Generator, train: bool):
        if self.diffusion:
            t, noise, xt = noisy_batch(self.signal(xb), self.alphas, gen)
            feeds = {self.plan.image_input: xt, self.plan.timestep_input: t.float().view(-1, 1)}
            if self.plan.class_input:
                lab = yb.float().clone()
                if train and self.null is not None:
                    drop = (torch.rand(lab.shape[0], generator=gen) < UNCOND_PROB).to(lab.device)
                    lab[drop] = float(self.null)
                feeds[self.plan.class_input] = lab.view(-1, 1)
            return F.mse_loss(self.model(*[feeds[i] for i in self.order]), noise), None, None
        out = self.model(xb)
        rec = recon_loss(out, xb, self.kind)
        kl = kl_total(self.model)
        kl = kl / self.per_example if torch.is_tensor(kl) else torch.zeros((), device=xb.device)
        return rec + kl, rec, kl

    def evaluate(self, Xs: torch.Tensor, ys: torch.Tensor) -> tuple[float, float | None, float | None]:
        """The loss on (at most _GEN_EVAL_ROWS of) a set, in eval mode, with the same
        noise every time — so epochs compare fairly and training's RNG is untouched."""
        was = self.model.training
        self.model.eval()
        gen = torch.Generator().manual_seed(int(self.spec.seed) + 707)
        Xs, ys = Xs[:_GEN_EVAL_ROWS], ys[:_GEN_EVAL_ROWS]
        tot = rec = kl = 0.0
        with torch.no_grad():
            for i in range(0, int(Xs.shape[0]), 256):
                xb, yb = Xs[i:i + 256], ys[i:i + 256]
                lv, rv, kv = self.loss(xb, yb, gen, train=False)
                m = int(xb.shape[0])
                tot += float(lv) * m
                if rv is not None:
                    rec += float(rv) * m
                    kl += float(kv) * m
        if was:
            self.model.train()
        n = max(1, int(Xs.shape[0]))
        return tot / n, (None if self.diffusion else rec / n), (None if self.diffusion else kl / n)

    # -- drawing
    def draw(self, count: int, labels: torch.Tensor | None, steps: int, guidance: float,
             gen: torch.Generator) -> torch.Tensor:
        """Pictures (count, C, H, W) in 0…1: diffusion samples (for `labels`, or free),
        or a VAE's decodings of random codes."""
        was = self.model.training
        self.model.eval()
        try:
            if not self.diffusion:
                # random codes from this draw's own seed: training's random numbers stay untouched
                seed = int(torch.randint(0, 2**31 - 1, (1,), generator=gen))
                devices = [self.device.index or 0] if self.device.type == "cuda" else []
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(seed)
                    set_prior(self.model, True)
                    try:
                        with torch.no_grad():
                            shape = (count, *self.plan.in_shapes[self.plan.image_input])
                            return self.picture(self.model(torch.zeros(shape, device=self.device)))
                    finally:
                        set_prior(self.model, False)
            plan, dev = self.plan, self.device
            lab = None
            if plan.class_input:
                if labels is not None:
                    lab = labels.float().view(-1, 1).to(dev)
                elif self.null is None:  # no "no class" row: draw random classes
                    lab = torch.randint(0, max(self.classes, 1), (count, 1), generator=gen).float().to(dev)
            free = None if self.null is None else torch.full((count, 1), float(self.null), device=dev)

            def predict(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                feeds = {plan.image_input: x, plan.timestep_input: t}
                if plan.class_input:
                    feeds[plan.class_input] = lab if lab is not None else free
                eps = self.model(*[feeds[i] for i in self.order])
                if plan.class_input and lab is not None and free is not None and guidance != 1.0:
                    feeds[plan.class_input] = free
                    plain = self.model(*[feeds[i] for i in self.order])
                    eps = guide(eps, plain, guidance)
                return eps

            shape = (count, *plan.in_shapes[plan.image_input])
            return self.picture(ddim_sample(predict, shape, self.alphas, steps, gen, dev))
        finally:
            if was:
                self.model.train()

    def gallery(self, steps: int, Xv: torch.Tensor | None) -> list[dict]:
        """What the gallery shows: diffusion — one picture per class (or ten free
        ones); reconstruction — originals over their reconstructions, and for a VAE
        new pictures from random codes."""
        gen = torch.Generator().manual_seed(int(self.spec.seed) + 909)
        if self.diffusion:
            if self.plan.class_input and self.classes:
                labels = torch.arange(10) % self.classes
                pics = self.draw(10, labels, steps, float(self.spec.guidance), gen)
                return image_items(pics, [str(int(v)) for v in labels])
            return image_items(self.draw(10, None, steps, float(self.spec.guidance), gen), ["new"] * 10)
        src = (Xv if Xv is not None and Xv.shape[0] else self.X)[:8]
        was = self.model.training
        self.model.eval()
        with torch.no_grad():
            rec = self.model(src)
        if was:
            self.model.train()
        items = image_items(self.picture(src), ["original"] * len(src)) + \
            image_items(self.picture(rec), ["reconstruction"] * len(src))
        if self.plan.vae:
            items += image_items(self.draw(8, None, steps, 1.0, gen), ["new"] * 8)
        return items


def _gen_fit(train_loss: float, val_loss: float | None, n_val: int) -> tuple[str, str | None]:
    """Stage 20 — a verdict for a generative run: its error on new pictures vs on the
    training ones."""
    if val_loss is None or n_val < _SMALL_VAL:
        return "unknown", None
    gap = (val_loss - train_loss) / max(abs(train_loss), 1e-8)
    if gap > 0.15:
        return "overfits", (tr("Its error on new pictures ({val_loss:.4f}) is {gap:.0%} higher than on the training ones ({train_loss:.4f}): it is starting to learn them by heart.", val_loss=val_loss, gap=gap, train_loss=train_loss))
    return "generalises", (tr("Its error on new pictures ({val_loss:.4f}) is about the same as on the training ones ({train_loss:.4f}): it learned what such pictures look like, not the pictures themselves.", val_loss=val_loss, train_loss=train_loss))


def _generative_iter(model: nn.Module, plan, spec: TrainSpec) -> Iterator[dict]:
    """Stage 20 — the training loop for reconstruction and diffusion. The same events
    as classification (start / step / epoch / done; the epoch carries losses, no
    accuracy) plus ``{"type": "samples", "epoch", "images"}`` — the gallery after
    every epoch."""
    if needs_closure(spec):  # Stage 31 (addition): L-BFGS needs the same loss at every evaluation
        raise full_loss_error()
    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    device = _device(spec.device)
    model = model.to(device)
    g = _Gen(model, plan, spec, device)
    X, y = g.X, g.y
    tr_idx, va_idx, te_idx = split_for(spec, y, g.groups)
    n_rows, n_val, n_test = int(X.shape[0]), int(va_idx.numel()), int(te_idx.numel())
    warnings = _split_warnings(spec, n_rows, n_val, n_test, y)
    if spec.early_stop:  # Stage 26
        warnings.append(tr("Early stopping watches a classifier's loss on the held-out rows; this network generates pictures, so it ran every epoch."))
    if growing_modules(model):  # Stage 34: growth runs in a classifier's or a regression's training only
        warnings.append(tr("A growing network grows while a classifier or a regression trains; this network generates pictures, "
                           "so its growing network did not grow and answers 0."))
    Xv = yv = None
    if n_val or n_test:
        if n_val:
            Xv, yv = X[va_idx.to(X.device)], y[va_idx.to(y.device)]
        X, y = X[tr_idx.to(X.device)], y[tr_idx.to(y.device)]
    g.X, g.y = X, y

    resumed = False
    if spec.resume and os.path.exists(_checkpoint_path(model)):
        try:
            model.load_state_dict(torch.load(_checkpoint_path(model), map_location=device))
            resumed = True
        except Exception:
            resumed = False

    n = int(X.shape[0])
    bs = min(spec.batch_size, n)
    opt = make_optimizer(model.parameters(), spec)  # Stage 31 (addition)
    total_params = int(sum(p.numel() for p in model.parameters()))
    gen = torch.Generator().manual_seed(int(spec.seed) + 303)  # timesteps, noise, dropped labels: per seed
    # the learning rate falls along a cosine to a tenth; a diffusion model draws with its averaged weights
    spans = batch_spans(n, bs)  # Stage 38: a lone last row joins the batch before it
    total_steps = spec.epochs * len(spans)
    if spec.steps:
        total_steps = min(total_steps, int(spec.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total_steps))
    ema = EMA(model, ema_decay(total_steps)) if plan.task == "diffusion" else None
    yield {
        "type": "start", "device": str(device), "resumed": resumed, "task": plan.task, "num_classes": g.classes,
        "samples": n_rows, "total_params": total_params, "train_samples": n, "val_samples": n_val,
        "test_samples": n_test, "total_steps": total_steps, "epochs": spec.epochs,
    }

    def _save() -> str:
        os.makedirs(_CKPT_DIR, exist_ok=True)
        torch.save(model.state_dict(), _checkpoint_path(model))
        return _checkpoint_key(model)

    loss_curve: list[float] = []
    val_loss_curve: list[float] = []
    step = 0
    stop = False
    best = math.inf
    ckpt_key: str | None = None
    watch = LayerWatch(model, spec.epochs)  # Stage 26
    watch.snapshot(0)
    diverged = None
    epochs_done = 0
    model.train()
    for epoch in range(spec.epochs):
        perm = torch.randperm(n)
        for a, b in spans:
            idx = perm[a:b]
            opt.zero_grad()
            loss, _rec, _kl = g.loss(X[idx], y[idx], gen, train=True)
            lv = float(loss.detach())
            if not math.isfinite(lv):  # Stage 26: the numbers broke — stop before the step
                watch.mark_broken()
                diverged, stop = step + 1, True
                break
            loss.backward()
            if not watch.after_backward():
                diverged, stop = step + 1, True
                break
            opt.step()
            balance_experts(model)  # Stage 39: a mixture of experts' balancing bias, once per step
            sched.step()
            if ema is not None:
                ema.update(model)
            loss_curve.append(lv)
            step += 1
            yield {"type": "step", "step": step, "loss": lv}
            if spec.steps and step >= spec.steps:
                stop = True
                break
        if not stop:
            epochs_done = epoch + 1
            tr_loss, tr_rec, tr_kl = g.evaluate(X, y)
            val_loss = val_rec = val_kl = None
            if Xv is not None:
                val_loss, val_rec, val_kl = g.evaluate(Xv, yv)
                val_loss_curve.append(val_loss)
            yield {"type": "epoch", "epoch": epoch + 1, "acc": None, "loss": tr_loss, "val_acc": None,
                   "val_loss": val_loss, "recon": val_rec if val_rec is not None else tr_rec,
                   "kl": val_kl if val_kl is not None else tr_kl}
            if ema is not None:
                ema.swap(model)  # the gallery draws with the averaged weights
            images = g.gallery(min(_GALLERY_STEPS, spec.sample_steps), Xv)
            if ema is not None:
                ema.swap(model)
            yield {"type": "samples", "epoch": epoch + 1, "images": images}
            watch.snapshot(epoch + 1)
            score = tr_loss if val_loss is None else val_loss
            if spec.checkpoint and score < best:
                best = score
                ckpt_key = _save()
        if stop:
            break
    watch.finish(epochs_done + 1 if stop else epochs_done)
    if diverged is not None:
        yield {"type": "stopped", "reason": "diverged", "epoch": None, "best_epoch": None, "step": diverged}

    if ema is not None:
        ema.swap(model)  # from here on the network is its averaged weights: measured, drawn with and kept
    model.eval()
    final_loss, final_rec, final_kl = g.evaluate(X, y)
    final_val = val_rec = val_kl = None
    if Xv is not None:
        final_val, val_rec, val_kl = g.evaluate(Xv, yv)
        if not val_loss_curve:
            val_loss_curve.append(final_val)
    if spec.checkpoint and ckpt_key is None:
        ckpt_key = _save()
    if diverged is not None:
        warnings.append(tr("Training broke down at step {step}: the numbers grew too large to count (the loss or a gradient became infinite), so it stopped there and kept the weights of the step before. Lower the learning rate — try a tenth of it.", step=diverged))
    gallery = g.gallery(int(spec.sample_steps), Xv)
    fit, fit_note = _gen_fit(final_loss, final_val, n_val)
    draw_classes = g.classes if (plan.task == "diffusion" and plan.class_input) else 0
    result = TrainResult(
        ok=True, loss_curve=loss_curve, acc_curve=[], final_loss=_num(final_loss), final_accuracy=0.0, steps=step,
        device=str(device), total_params=total_params, checkpoint=ckpt_key, best_accuracy=None, resumed=resumed,
        val_acc_curve=[], val_loss_curve=val_loss_curve, final_val_accuracy=None, final_val_loss=final_val,
        train_samples=n, val_samples=n_val, fit=fit, fit_note=fit_note, warnings=warnings, test_samples=n_test,
        task=plan.task, loss_name=g.loss_name,
        final_recon=val_rec if val_rec is not None else final_rec, final_kl=val_kl if val_kl is not None else final_kl,
        gallery=[GalleryImage(**it) for it in gallery], draw_classes=draw_classes,
        draw_free=(plan.task == "diffusion" and (not plan.class_input or g.null is not None)) or bool(plan.vae),
        seconds=round(time.perf_counter() - t0, 3),
        diverged_step=diverged, layers=watch.traces, layers_total=watch.total, grad_warnings=watch.warnings(),
    )
    if device.type == "cuda":
        model.to("cpu")
        del X, y, Xv, yv
        g.X = g.y = None
        torch.cuda.empty_cache()
    yield {"type": "done", "result": result}


def _generative_test(spec: GraphSpec, run_id: str, payload: dict, model: nn.Module) -> TestResult:
    """Stage 20 — the final test of a generative run: its error on the test pictures
    (and, to compare, on the validation and training ones)."""
    mapped, _how = fit_state_dict(model, payload["state_dict"])
    model.load_state_dict(mapped)
    model.eval()
    t = spec.train
    g = _Gen(model, model.task_plan, t, torch.device("cpu"))
    tr_rows, va, te = split_for(t, g.y, g.groups)
    if not te.numel():
        raise GraphError(
            tr("there is no test part to measure: set Final test to 10 % or more and train again (the test rows have to be kept out of training), then press Test"),
            code="no_test_part",
        )
    test_loss = g.evaluate(g.X[te], g.y[te])[0]
    val_loss = g.evaluate(g.X[va], g.y[va])[0] if va.numel() else None
    train_loss = g.evaluate(g.X[tr_rows], g.y[tr_rows])[0] if tr_rows.numel() else None
    shape = model.task_plan.in_shapes[model.task_plan.image_input]
    same = None if payload["data"] is None else payload["data"] == data_key(t, shape, int(t.num_classes))
    note = (tr("Error on pictures it never saw: {test_loss:.4f}", test_loss=test_loss) + (tr(" (new data while training: {val_loss:.4f})", val_loss=val_loss) if val_loss is not None else "") + ".")
    warnings = [] if same is not False else [
        tr("These weights were trained on other data or another split: some test pictures may have been trained on.")]
    return TestResult(run_id=run_id, accuracy=0.0, loss=test_loss, samples=int(te.numel()), val_accuracy=None,
                      train_accuracy=None, val_samples=int(va.numel()), train_samples=int(tr_rows.numel()), same_split=same,
                      note=note, warnings=warnings, task=model.task_plan.task, val_loss=val_loss, train_loss=train_loss)


def draw(spec: GraphSpec, run_id: str, count: int = 10, label: int | None = None, steps: int = 50,
         guidance: float = 1.0, seed: int = 0) -> DrawResult:
    """Stage 20 — draw pictures with a run's weights: diffusion removes noise step by
    step (for one class, or one of each); a VAE decodes random codes; a plain
    autoencoder can only reconstruct, so it shows originals and reconstructions."""
    payload = load_run(run_id)
    check_trainable(spec, N_("run"))
    model, _build = build_model(spec)
    plan = model.task_plan
    if plan.task not in ("reconstruction", "diffusion"):
        raise GraphError(tr("Draw needs a network that learned to generate: a VAE (reconstruction) or a diffusion model"),
                         code="draw_needs_generative")
    mapped, _how = fit_state_dict(model, payload["state_dict"])
    model.load_state_dict(mapped)
    g = _Gen(model, plan, spec.train, torch.device("cpu"))
    gen = torch.Generator().manual_seed(int(seed))
    start = time.perf_counter()
    note = None
    if plan.task == "diffusion":
        labels = None
        if plan.class_input and g.classes:
            if label is not None:
                if not 0 <= int(label) < g.classes:
                    raise GraphError(tr("the class must be between 0 and {v}", v=g.classes - 1), code="draw_class")
                labels = torch.full((count,), int(label))
            else:
                labels = torch.arange(count) % g.classes
        pics = g.draw(count, labels, steps, guidance, gen)
        names = [str(int(v)) for v in labels] if labels is not None else ["new"] * count
        items = image_items(pics, names)
    elif plan.vae:
        items = image_items(g.draw(count, None, steps, 1.0, gen), ["new"] * count)
    else:
        idx = torch.randperm(int(g.X.shape[0]), generator=gen)[:count]
        src = g.X[idx]
        model.eval()
        with torch.no_grad():
            rec = model(src)
        items = image_items(g.picture(src), ["original"] * len(src)) + image_items(g.picture(rec), ["reconstruction"] * len(src))
        note = (tr("A plain autoencoder only gives back what it is shown: add a VAE sampling layer between its encoder and decoder to draw new pictures from noise."))
    return DrawResult(run_id=run_id, task=plan.task, images=[GalleryImage(**it) for it in items],
                      ms=round((time.perf_counter() - start) * 1000.0, 1), note=note)


def run_once(spec: GraphSpec) -> RunResult:
    """Stage 19 — one forward pass on random inputs (a batch of two, from the run's
    seed), with the weights the network starts from: the proof that it really runs,
    what comes out and how long it takes. Works for a network with several inputs;
    a real-scale flagship is refused (too big to run here)."""
    check_trainable(spec, N_("run"))
    model, build = build_model(spec, seed=spec.train.seed)
    model.eval()
    g = torch.Generator().manual_seed(int(spec.train.seed))
    kinds = _input_kinds(spec, build)
    feeds: list[torch.Tensor] = []
    infos: list[RunInputInfo] = []
    for inp in build.inputs:
        kind, top = kinds[inp.id]
        shape = (2, *inp.shape)
        if kind == "tokens":
            x = torch.randint(0, max(int(top), 1), shape, generator=g).float()
        elif kind == "timestep" and top <= 1.0:
            x = torch.rand(shape, generator=g)
        elif kind == "timestep":
            x = torch.randint(0, max(int(top), 1), shape, generator=g).float()
        else:
            x = torch.randn(shape, generator=g)
        feeds.append(x)
        infos.append(RunInputInfo(id=inp.id, name=inp.name, shape=list(inp.shape), kind=kind))
    start = time.perf_counter()
    with torch.no_grad():
        y = model(*feeds)
    ms = (time.perf_counter() - start) * 1000.0
    first = y[0].float().flatten()
    finite = bool(torch.isfinite(first).all())
    vals = first[torch.isfinite(first)]
    stat = (lambda f: float(f(vals))) if vals.numel() else (lambda f: 0.0)
    return RunResult(
        inputs=infos, output_shape=list(y.shape[1:]), mean=stat(torch.mean),
        std=float(vals.std()) if vals.numel() > 1 else 0.0, min=stat(torch.min), max=stat(torch.max),
        sample=[round(float(v), 5) for v in first[:8]], finite=finite, ms=round(ms, 2),
        total_params=build.total_params,
    )


def generate(spec: GraphSpec, run_id: str, prompt: str = "", length: int = 200, temperature: float = 0.8,
             seed: int = 0, top_k: int = 0, top_p: float = 1.0) -> GenerateResult:
    """Stage 18 — continue a prompt with the weights of a run trained on "Your text":
    the model reads the last L tokens, scores every token of the text's vocabulary,
    and one is drawn; repeat. An empty prompt starts from the text's first characters.
    Stage 29 — tokens are characters or BPE pieces; the draw can keep to the top k
    tokens and to the most likely ones that make up p of the chances."""
    payload = load_run(run_id)  # a stale id is "not found", whatever the graph
    t = spec.train
    if canonical_dataset_id(t.dataset) != "text" or not (t.text or "").strip():
        raise GraphError(
            tr("Generate continues text: choose \"Your text\" as the dataset, add a text in Data, train, then generate"),
            code="generate_needs_text",
        )
    check_trainable(spec, N_("run"))
    model, build = build_model(spec)
    in_shape = _input_shape(build)
    if len(in_shape) != 1:
        raise GraphError(tr("Generate needs a language model: Input [L] -> Embedding -> ... -> LM head"),
                         code="generate_needs_lm")
    mapped, _how = fit_state_dict(model, payload["state_dict"])
    model.load_state_dict(mapped)
    model.eval()
    num_classes = _infer_num_classes(model, in_shape)
    vocab, merges = tokens_of(t, num_classes)
    context = int(in_shape[0])
    if not prompt:
        prompt = t.text[:context]
    known = set(vocab[: len(vocab) - len(merges)])  # the characters the vocabulary starts from
    unknown = sum(1 for c in prompt if c not in known)
    text = generate_text(model, vocab, context, prompt, int(length), float(temperature), int(seed), merges,
                         int(top_k), float(top_p))
    return GenerateResult(run_id=run_id, prompt=prompt, text=text.replace(UNKNOWN, "\ufffd"), unknown=unknown,
                          vocab_size=len(vocab), context=context)
