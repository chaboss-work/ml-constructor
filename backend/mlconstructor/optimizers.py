"""Stage 31 (addition) — the optimizers: every one torch offers that trains this way, how each is made,
and what it is good at.

Every entry is a torch optimizer with fixed settings (SGD with momentum is SGD with ``momentum=0.9``),
a learning rate it usually starts well with, its default weight decay, and four plain-words texts for
the editor's list: what it does, its strengths, the tasks it suits and what to watch out for. Not
offered: SparseAdam — it only takes sparse gradients, which no layer here makes.

L-BFGS takes several evaluations of the loss per step, so the training loop gives it a closure that
computes the loss on the same batch again; it cannot train a generative model (the noise changes every
evaluation).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .i18n import N_, tr


@dataclass(frozen=True)
class Opt:
    id: str
    name: str
    #: the torch.optim class and the settings this entry fixes
    cls: str
    kwargs: dict = field(default_factory=dict)
    #: a learning rate it usually starts well with, and its default weight decay
    lr: float = 1e-3
    decay: float = 0.0
    #: "sgd", "adam", "adaptive" or "full" (full-batch methods)
    family: str = "adam"
    summary: str = ""
    pros: str = ""
    best_for: str = ""
    watch: str = ""

    @property
    def takes_decay(self) -> bool:
        return self.cls not in ("Rprop", "LBFGS")


OPTIMIZERS: list[Opt] = [
    Opt("sgd", N_("SGD"), "SGD", {}, 0.05, 0.0, "sgd",
        N_("Plain stochastic gradient descent: every step moves the weights against the gradient of one batch, times the learning rate."),
        N_("The simplest and most predictable; no extra memory; with a well-chosen learning rate it often generalizes best."),
        N_("Seeing how training works; small models; a baseline to compare the others with."),
        N_("Slow in ravines and on plateaus; very sensitive to the learning rate (try 0.01–0.1).")),
    Opt("momentum", N_("SGD + momentum"), "SGD", {"momentum": 0.9}, 0.01, 0.0, "sgd",
        N_("SGD with a running velocity (momentum 0.9): the steps follow the average direction of the recent gradients."),
        N_("Rolls over small bumps and noise, speeds up along steady directions; still light on memory — the classic for CNNs."),
        N_("Image models (ResNet-style CNNs) trained for many epochs, often with a falling learning rate."),
        N_("Needs a tuned learning rate (often 0.01–0.1) and more epochs than Adam to shine.")),
    Opt("nesterov", N_("SGD + Nesterov"), "SGD", {"momentum": 0.9, "nesterov": True}, 0.01, 0.0, "sgd",
        N_("Momentum that looks ahead: the gradient is taken where the velocity is about to carry the weights."),
        N_("Corrects overshooting earlier than plain momentum — usually a little faster and steadier."),
        N_("Wherever SGD with momentum fits: CNNs, long training."),
        N_("The same tuning as SGD with momentum.")),
    Opt("adam", N_("Adam"), "Adam", {}, 1e-3, 0.0, "adam",
        N_("Adaptive moments: every weight gets a step size of its own from running averages of its gradient and of its square."),
        N_("Works out of the box on almost anything, forgiving about the learning rate (0.001 is a good start), quick early progress."),
        N_("The default: MLPs, transformers, RNNs, quick experiments, small datasets."),
        N_("Can generalize a little worse than SGD on image classification; its weight decay is mixed into the gradient — AdamW regularizes properly.")),
    Opt("adamw", N_("AdamW"), "AdamW", {}, 1e-3, 0.01, "adam",
        N_("Adam with decoupled weight decay: every step the weights shrink a little (0.01 by default), apart from the gradient step."),
        N_("Regularizes properly where Adam's weight decay does not — usually better on new data at the same speed; the standard for transformers."),
        N_("Transformers and language models, fine-tuning, any model that needs weight decay; a better default than Adam for long training."),
        N_("Weight decay is one more setting (0.01–0.1 is usual); on very short runs it differs little from Adam.")),
    Opt("amsgrad", N_("Adam (AMSGrad)"), "Adam", {"amsgrad": True}, 1e-3, 0.0, "adam",
        N_("Adam that never lets a weight's step grow back: it keeps the largest average of squared gradients seen."),
        N_("Fixes a flaw in Adam's convergence on some problems; more cautious and steadier late in training."),
        N_("When Adam's loss creeps back up or swings late in training."),
        N_("Often no better than Adam in practice, and sometimes slower.")),
    Opt("nadam", N_("NAdam"), "NAdam", {}, 2e-3, 0.0, "adam",
        N_("Adam with Nesterov momentum: the update looks one step ahead."),
        N_("Often converges a little faster than Adam with the same settings."),
        N_("A drop-in for Adam when you want faster early progress (RNNs, MLPs)."),
        N_("Like Adam, its weight decay is not decoupled; the gain is usually modest.")),
    Opt("radam", N_("RAdam"), "RAdam", {}, 1e-3, 0.0, "adam",
        N_("Rectified Adam: while Adam's estimate of the variance is still unreliable, it scales the adaptive step down — a warm-up built in."),
        N_("No separate warm-up to set up and no shaky start, which Adam can have; forgiving about the learning rate."),
        N_("Long training from scratch, transformers, larger learning rates."),
        N_("Its steps start small and grow over the first few hundred steps, so a short run learns little; over a long run it behaves much like Adam.")),
    Opt("adamax", N_("Adamax"), "Adamax", {}, 2e-3, 0.0, "adam",
        N_("A variant of Adam that scales the steps by the largest recent gradient instead of the average square."),
        N_("Very stable when gradients are sparse or now and then huge."),
        N_("Embeddings and models with rare but large gradients (texts with big vocabularies)."),
        N_("Rarely better than Adam on ordinary tasks; starts well at 0.002.")),
    Opt("rmsprop", N_("RMSprop"), "RMSprop", {}, 1e-3, 0.0, "adaptive",
        N_("Divides each step by a running average of the squared gradient: big gradients get small steps, small ones bigger."),
        N_("Copes well when the problem keeps changing; the classic for recurrent networks; light."),
        N_("RNNs and LSTMs, reinforcement learning, noisy objectives."),
        N_("Sensitive to the learning rate (try 0.001); no correction of its early estimates.")),
    Opt("adagrad", N_("Adagrad"), "Adagrad", {}, 1e-2, 0.0, "adaptive",
        N_("Adds up every squared gradient for good: weights that change often get ever smaller steps."),
        N_("Great for sparse features — rare ones keep large steps; only the learning rate to set."),
        N_("Sparse data: bags of words, recommendations, embeddings of rare categories."),
        N_("Its steps shrink for ever, so long training slows to a crawl.")),
    Opt("adadelta", N_("Adadelta"), "Adadelta", {}, 1.0, 0.0, "adaptive",
        N_("Adagrad without the ever-shrinking steps: it keeps running averages of both the gradients and the updates."),
        N_("Almost no learning rate to tune (1.0 works); its steps do not die out."),
        N_("When you would rather not search for a learning rate; older RNN and MLP setups."),
        N_("Usually slower than Adam; keep the learning rate near 1.0 — a small one makes it crawl.")),
    Opt("adafactor", N_("Adafactor"), "Adafactor", {}, 1e-2, 0.0, "adaptive",
        N_("Keeps row and column statistics instead of a full second moment per weight: Adam-like steps with far less memory."),
        N_("Light on memory — the optimizer's state for big matrices shrinks dramatically; built for large transformers."),
        N_("Large language and translation models (T5-style), where the optimizer's memory matters."),
        N_("On small models there is little to gain; it behaves differently from Adam, so settings do not carry over.")),
    Opt("asgd", N_("ASGD"), "ASGD", {}, 1e-2, 0.0, "sgd",
        N_("SGD that also keeps an average of the weights over time (Polyak averaging)."),
        N_("The averaged weights are less noisy and can do better on new data than the last ones."),
        N_("Convex or nearly convex problems, linear models, noisy SGD runs."),
        N_("The average pays off over long training, and it is kept beside the weights: the app trains and measures the current ones.")),
    Opt("rprop", N_("Rprop"), "Rprop", {}, 1e-2, 0.0, "full",
        N_("Looks only at the sign of the gradient: a weight's step grows while the sign stays and shrinks when it flips."),
        N_("Blind to the size of the gradient, so badly scaled problems do not upset it; fast on small full-batch problems."),
        N_("Small datasets trained on all rows at once (set the batch size to the number of rows)."),
        N_("Breaks down with small batches: noisy signs make the steps chaotic. No weight decay.")),
    Opt("lbfgs", N_("L-BFGS"), "LBFGS", {"max_iter": 10, "history_size": 10, "line_search_fn": "strong_wolfe"}, 1.0, 0.0, "full",
        N_("A quasi-Newton method: it estimates the curvature from its recent steps and takes Newton-like steps, evaluating the loss several times per step."),
        N_("Very few steps to converge on smooth, small problems — classic optimization at its best."),
        N_("Small models trained on all rows at once: a regression on a small table, fitting a curve."),
        N_("Needs the same loss at every evaluation — no small batches, no Dropout; memory grows with its history; it cannot train a generative model. No weight decay.")),
]
BY_ID: dict[str, Opt] = {o.id: o for o in OPTIMIZERS}
IDS: tuple[str, ...] = tuple(BY_ID)


def by_id(oid: str) -> Opt:
    return BY_ID.get(oid, BY_ID["adam"])


def settings(spec) -> tuple[str, dict]:
    """The torch.optim class and the keyword settings a run trains with (the learning rate aside)."""
    o = by_id(spec.optimizer)
    kw = dict(o.kwargs)
    decay = spec.weight_decay if getattr(spec, "weight_decay", None) is not None else o.decay
    if o.takes_decay and (decay or o.cls == "AdamW"):  # AdamW's own default is 0.01: a 0 must be said
        kw["weight_decay"] = float(decay)
    return o.cls, kw


def make_optimizer(params, spec):
    """The optimizer a run trains with: the chosen one, its fixed settings, the learning rate and the weight decay."""
    import torch

    cls, kw = settings(spec)
    return getattr(torch.optim, cls)(params, lr=spec.lr, **kw)


def needs_closure(spec) -> bool:
    """L-BFGS evaluates the loss several times per step, so it needs the same loss every time."""
    return by_id(spec.optimizer).cls == "LBFGS"


def take_step(opt, model, loss, again) -> bool:
    """The optimizer's step after ``loss.backward()``. L-BFGS evaluates the loss again with ``again()``
    (its first evaluation is the one just made, whose gradients are in place): a loss that is no longer
    a number counts as infinite there, so its line search steps back instead of on; and should the step
    still leave weights or a loss that are not numbers, the weights are put back as they were. False
    when that happened."""
    import torch

    from .llm_modules import balance_experts

    if not isinstance(opt, torch.optim.LBFGS):
        opt.step()
        balance_experts(model)  # Stage 39: a mixture of experts' balancing bias, once per step
        return True
    params = list(model.parameters())
    keep = [p.detach().clone() for p in params]
    first = [loss.detach()]

    def closure():
        if first:
            return first.pop()
        opt.zero_grad()
        value = again()
        value.backward()
        if not bool(torch.isfinite(value)):  # too far: the line search must step back, not on
            return torch.full_like(value.detach(), float("inf"))
        return value

    opt.step(closure)
    balance_experts(model)  # once per step, however many times L-BFGS measured the loss
    with torch.no_grad():
        ok = all(bool(torch.isfinite(p).all()) for p in params) and bool(torch.isfinite(again()))
        if not ok:
            for p, k in zip(params, keep):
                p.copy_(k)
    return ok


def export_lines(spec) -> list[str]:
    """The export's two constants: the optimizer's class and its settings, as the app trains."""
    cls, kw = settings(spec)
    return [f"OPTIMIZER = torch.optim.{cls}", f"OPTIMIZER_KW = {kw!r}"]


def catalog() -> list:
    """``GET /optimizers``: every optimizer with its texts in the request's language."""
    from .schema import OptimizerInfo

    return [OptimizerInfo(id=o.id, name=tr(o.name), torch=o.cls, family=o.family, lr=o.lr, decay=o.decay,
                          takes_decay=o.takes_decay, summary=tr(o.summary), pros=tr(o.pros), best_for=tr(o.best_for),
                          watch=tr(o.watch)) for o in OPTIMIZERS]
