"""Growing networks: GNG, SOINN, ESOINN and a genetic algorithm on one structure.

ML Constructor, Stage 33. Plain NumPy and nothing else: the app grows its networks with this very
file, and a network's Python export copies it whole, so the same data and the same seed grow the
same network, node for node, in the app and in the exported script.

A network is a set of nodes (prototypes: points in the space of the data) joined by edges that age.
An algorithm is its rules of growth: when a node is added, how the winner and its neighbours move,
when an edge dies, when a node is noise and goes. Every rule counts what it did, and every limit (at
most N nodes or edges, a node budget, a minimum distance, memory, time, the stop rules) tells when it
was reached: nothing is cut silently.

    X, y = make_shape("ring", points=1500, seed=0)
    result = grow(X, "gng", seed=0)
    result["nodes"], result["edges"], result["rules"], result["limits"]
"""

from __future__ import annotations

import math
import time

import numpy as np

ALGORITHMS = ("gng", "soinn", "esoinn", "ga")

#: every growth rule's starting value, per algorithm
DEFAULTS = {
    # Fritzke's growing neural gas (1995): a node every lam steps where the error is largest
    "gng": {"lam": 100, "eps_b": 0.2, "eps_n": 0.006, "max_age": 50, "alpha": 0.5, "beta": 0.0005},
    # Shen & Hasegawa's SOINN (2006), one layer: a node wherever an input is far from what it knows
    "soinn": {"lam": 100, "max_age": 50, "c": 1.0},
    # Furao, Ogura & Hasegawa's ESOINN (2007): SOINN with node density and subclasses
    "esoinn": {"lam": 100, "max_age": 50, "c1": 0.001, "c2": 1.0, "k": 1.0},
    # a genetic algorithm: a genome is a set of nodes (how many and where); edges come from the data
    "ga": {"population": 30, "tournament": 3, "elite": 2, "crossover": 0.7, "move": 0.3, "sigma": 0.1,
           "add": 0.2, "remove": 0.2, "node_cost": 0.01, "init_nodes": 8},
}

#: the limits of expansion and the stop rules (0 switches off the ones that can be off);
#: for the genetic algorithm a step is a generation
LIMITS = {"steps": 20000, "max_nodes": 100, "max_edges": 1000, "budget": 0, "min_dist": 0.0,
          "target_error": 0.0, "patience": 0, "seconds": 20.0, "memory_mb": 64.0}

#: the 2D shapes to grow on
SHAPES = ("ring", "rings", "moons", "spiral", "blobs", "overlap", "square")

EVAL_ROWS = 2000  # rows the quantization error is measured on (a fixed sample)
LABEL_ROWS = 5000  # rows the nodes' labels are voted by (and held-out rows they are scored on)
EVAL_WORK = 1_000_000  # numbers (rows x features) those samples hold at most: wider rows, fewer of them
LABEL_WORK = 2_000_000


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def make_shape(kind: str = "ring", points: int = 1500, noise: float = 0.0, clusters: int = 4, seed: int = 0):
    """A 2D shape to grow on: ``(X [points, 2], y [points])``; ``y`` is the part a point belongs to
    (a ring, a moon, a cluster) and -1 for the uniform noise that replaces a share ``noise`` of it."""
    rng = np.random.default_rng(seed)
    n = int(points)
    if kind == "ring":
        a = rng.uniform(0, 2 * math.pi, n)
        r = rng.uniform(0.9, 1.1, n)
        X, y = np.c_[r * np.cos(a), r * np.sin(a)], np.zeros(n, dtype=np.int64)
    elif kind == "rings":
        y = rng.integers(0, 2, n)
        a = rng.uniform(0, 2 * math.pi, n)
        r = np.where(y == 0, 0.45, 1.0) + rng.uniform(-0.06, 0.06, n)
        X = np.c_[r * np.cos(a), r * np.sin(a)]
    elif kind == "moons":
        y = rng.integers(0, 2, n)
        a = rng.uniform(0, math.pi, n)
        X = np.where(y[:, None] == 0, np.c_[np.cos(a), np.sin(a)], np.c_[1 - np.cos(a), 0.5 - np.sin(a)])
        X = (X - [0.5, 0.25]) * 0.8 + rng.normal(0, 0.05, (n, 2))
    elif kind == "spiral":
        y = rng.integers(0, 2, n)
        s = np.sqrt(rng.uniform(0.02, 1, n))
        a = 3 * math.pi * s + math.pi * y
        X = np.c_[s * np.cos(a), s * np.sin(a)] + rng.normal(0, 0.025, (n, 2))
    elif kind == "blobs":
        k = max(1, int(clusters))
        y = rng.integers(0, k, n)
        a = 2 * math.pi * np.arange(k) / k + 0.3
        centres = 0.7 * np.c_[np.cos(a), np.sin(a)] if k > 1 else np.zeros((1, 2))
        X = centres[y] + rng.normal(0, 0.09, (n, 2))
    elif kind == "overlap":
        # two clusters whose edges meet: a dense one and a looser one, a thin bridge between them
        y = (rng.uniform(0, 1, n) < 0.45).astype(np.int64)
        X = np.where(y[:, None] == 0, rng.normal([-0.45, 0.0], 0.2, (n, 2)), rng.normal([0.45, 0.0], 0.24, (n, 2)))
    elif kind == "square":
        X, y = rng.uniform(-1, 1, (n, 2)), np.zeros(n, dtype=np.int64)
    else:
        raise ValueError(f"unknown shape {kind!r}; known: {', '.join(SHAPES)}")
    if noise > 0:
        k = int(round(n * float(noise)))
        idx = rng.choice(n, size=k, replace=False)
        X[idx] = rng.uniform(-1.25, 1.25, (k, 2))
        y = y.copy()
        y[idx] = -1
    return X.astype(np.float64), y.astype(np.int64)


def split(X, y, seed: int = 0, held: float = 0.2):
    """The rows a network grows on and the held-out ones its labels are scored on (a fifth)."""
    idx = np.random.default_rng(int(seed) + 7).permutation(len(X))
    k = int(round(len(X) * (1 - held)))
    return X[idx[:k]], y[idx[:k]], X[idx[k:]], y[idx[k:]]


def pca2(X):
    """The plane the data spreads most in: ``(centre, axes [d, 2])``; 2D data is drawn as it is."""
    X = np.asarray(X, dtype=np.float64)
    d = X.shape[1]
    if d == 2:
        return np.zeros(2), np.eye(2)
    if d == 1:
        return np.zeros(1), np.array([[1.0, 0.0]])
    mu = X.mean(axis=0)
    Z = X - mu
    vals, vecs = np.linalg.eigh(Z.T @ Z / max(1, len(Z)))
    P = vecs[:, ::-1][:, :2].copy()
    for k in range(2):  # a fixed sign, so the picture does not flip
        j = int(np.argmax(np.abs(P[:, k])))
        if P[j, k] < 0:
            P[:, k] = -P[:, k]
    return mu, P


def nearest(W, X, block: int = 4096):
    """The nearest node (row of ``W``) to every row of ``X``, and the distance to it."""
    W = np.asarray(W, dtype=np.float64)
    ww = np.einsum("ij,ij->i", W, W)
    idx = np.empty(len(X), dtype=np.int64)
    dist = np.empty(len(X))
    for s in range(0, len(X), block):
        B = np.asarray(X[s:s + block], dtype=np.float64)
        d2 = np.einsum("ij,ij->i", B, B)[:, None] - 2 * B @ W.T + ww[None, :]
        j = np.argmin(d2, axis=1)
        idx[s:s + block] = j
        dist[s:s + block] = np.sqrt(np.maximum(d2[np.arange(len(B)), j], 0.0))
    return idx, dist


def label_nodes(W, X, y):
    """Each node's label: the one most rows it wins carry (-1: it wins none, or only noise)."""
    win, _ = nearest(W, X)
    labels = np.full(len(W), -1, dtype=np.int64)
    ok = y >= 0
    if not ok.any():
        return labels
    k = int(y[ok].max()) + 1
    votes = np.zeros((len(W), k))
    np.add.at(votes, (win[ok], y[ok]), 1)
    has = votes.sum(axis=1) > 0
    labels[has] = np.argmax(votes[has], axis=1)
    return labels


def predict(W, node_labels, X):
    """The label of the nearest labelled node for every row of ``X`` (a nearest-prototype classifier)."""
    keep = np.flatnonzero(np.asarray(node_labels) >= 0)
    if not len(keep):
        return np.full(len(X), -1, dtype=np.int64)
    idx, _ = nearest(np.asarray(W)[keep], X)
    return np.asarray(node_labels)[keep][idx]


def components(n: int, edges):
    """The connected component of every node (numbered in the order they are met)."""
    nb = [[] for _ in range(n)]
    for i, j in edges:
        nb[i].append(j)
        nb[j].append(i)
    comp = np.full(n, -1, dtype=np.int64)
    k = 0
    for s in range(n):
        if comp[s] >= 0:
            continue
        comp[s] = k
        stack = [s]
        while stack:
            i = stack.pop()
            for j in nb[i]:
                if comp[j] < 0:
                    comp[j] = k
                    stack.append(j)
        k += 1
    return comp


# --------------------------------------------------------------------------- #
# The structure
# --------------------------------------------------------------------------- #
class Net:
    """Nodes (rows of ``w``) and the edges between them: ``nb[i]`` maps each neighbour of node i to the
    edge's age. Per-node values: ``err`` (GNG's accumulated error), ``wins`` (how often it won), ``pts``
    and ``per`` (ESOINN's density: the points it earned, and the periods gone by since its first ones)
    and ``sub`` (ESOINN's subclass, -1: none yet)."""

    FIELDS = ("err", "wins", "pts", "per", "sub")

    def __init__(self, dim: int, cap: int = 16):
        self.dim = dim
        self.w = np.zeros((cap, dim))
        self.err = np.zeros(cap)
        self.wins = np.zeros(cap)
        self.pts = np.zeros(cap)
        self.per = np.zeros(cap)
        self.sub = np.full(cap, -1, dtype=np.int64)
        self.nb = []
        self.n = 0
        self.m = 0

    def add(self, x) -> int:
        if self.n == len(self.w):
            cap = 2 * len(self.w)
            w = np.zeros((cap, self.dim))
            w[: self.n] = self.w
            self.w = w
            for f in self.FIELDS:
                a = getattr(self, f)
                b = np.full(cap, -1, dtype=a.dtype) if f == "sub" else np.zeros(cap, dtype=a.dtype)
                b[: self.n] = a
                setattr(self, f, b)
        i = self.n
        self.w[i] = x
        for f in self.FIELDS:
            getattr(self, f)[i] = -1 if f == "sub" else 0
        self.nb.append({})
        self.n += 1
        return i

    def remove(self, i: int) -> None:
        """Take node i out with its edges; the last node moves into its place."""
        for j in list(self.nb[i]):
            self.unlink(i, j)
        last = self.n - 1
        if i != last:
            self.w[i] = self.w[last]
            for f in self.FIELDS:
                a = getattr(self, f)
                a[i] = a[last]
            self.nb[i] = self.nb[last]
            for j, age in self.nb[i].items():
                del self.nb[j][last]
                self.nb[j][i] = age
        self.nb.pop()
        self.n -= 1

    def remove_many(self, nodes) -> int:
        """Take several nodes out (the highest first, so moving the last node never touches the rest)."""
        done = 0
        for i in sorted(set(int(k) for k in nodes), reverse=True):
            if self.n <= 2:
                break
            self.remove(i)
            done += 1
        return done

    def link(self, i: int, j: int) -> bool:
        """An edge i-j of age 0; True when it is new."""
        new = j not in self.nb[i]
        self.nb[i][j] = 0
        self.nb[j][i] = 0
        if new:
            self.m += 1
        return new

    def unlink(self, i: int, j: int) -> None:
        if j in self.nb[i]:
            del self.nb[i][j]
            del self.nb[j][i]
            self.m -= 1

    def age(self, i: int) -> None:
        for j in self.nb[i]:
            a = self.nb[i][j] + 1
            self.nb[i][j] = a
            self.nb[j][i] = a

    def drop_old(self, i: int, max_age: float) -> list:
        """Remove node i's edges older than ``max_age``; the nodes it was joined to by them."""
        old = [j for j, a in self.nb[i].items() if a > max_age]
        for j in old:
            self.unlink(i, j)
        return old

    def nearest2(self, x):
        """The winner and the second nearest node, and their squared distances to x."""
        d = self.w[: self.n] - x
        d2 = np.einsum("ij,ij->i", d, d)
        s1 = int(np.argmin(d2))
        best = d2[s1]
        d2[s1] = np.inf
        s2 = int(np.argmin(d2))
        return s1, s2, float(best), float(d2[s2])

    def dist(self, i: int, js) -> np.ndarray:
        d = self.w[list(js)] - self.w[i]
        return np.sqrt(np.einsum("ij,ij->i", d, d))

    def threshold(self, i: int) -> float:
        """SOINN's similarity threshold: the farthest neighbour, or the nearest node when it has none."""
        if self.nb[i]:
            return float(self.dist(i, self.nb[i]).max())
        others = [k for k in range(self.n) if k != i]
        return float(self.dist(i, others).min()) if others else math.inf

    def edges(self) -> list:
        return [[i, j] for i in range(self.n) for j in sorted(self.nb[i]) if i < j]

    def nodes(self) -> np.ndarray:
        return self.w[: self.n].copy()


# --------------------------------------------------------------------------- #
# One growth run: the limits, what each rule and limit did, the history
# --------------------------------------------------------------------------- #
class Growth:
    def __init__(self, X, algorithm, params, limits, seed, snapshots, y, test, proj, on_snapshot):
        self.X = np.asarray(X, dtype=np.float64)
        self.N, self.dim = self.X.shape
        self.algorithm = algorithm
        self.p = {**DEFAULTS[algorithm], **(params or {})}
        self.L = {**LIMITS, **(limits or {})}
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        pick = np.random.default_rng(self.seed + 1)  # the fixed samples, apart from the growth's own draws
        eval_rows = min(EVAL_ROWS, max(200, EVAL_WORK // max(1, self.dim)))
        label_rows = min(LABEL_ROWS, max(500, LABEL_WORK // max(1, self.dim)))
        self.Q = self.X[pick.permutation(self.N)[:eval_rows]] if self.N > eval_rows else self.X
        self.y = None if y is None else np.asarray(y, dtype=np.int64)
        if self.y is not None and not (self.y >= 0).any():
            self.y = None
        if self.y is not None:
            sel = pick.permutation(self.N)[:label_rows] if self.N > label_rows else np.arange(self.N)
            self.lx, self.ly = self.X[sel], self.y[sel]
        self.test = None
        if test is not None and self.y is not None and len(test[0]):
            Xt, yt = np.asarray(test[0], dtype=np.float64), np.asarray(test[1], dtype=np.int64)
            if len(Xt) > label_rows:
                keep = pick.permutation(len(Xt))[:label_rows]
                Xt, yt = Xt[keep], yt[keep]
            self.test = (Xt, yt)
        self.mu, self.P = proj if proj is not None else pca2(self.X)
        self.snapshots = max(2, int(snapshots))
        self.on_snapshot = on_snapshot
        self.net = Net(self.dim)
        self.rules: dict = {}
        self.hits: dict = {}
        self.history: list = []
        self.curve: list = []
        self.generations: list = []
        self.t = 0
        self.added = 0  # nodes added in this period (the budget)
        self.peak = 0  # the most nodes so far, and the step it was reached (the stop rule "no growth")
        self.peak_t = 0
        self.stopped = "steps"
        self.started = time.perf_counter()
        self.bytes_per_node = 8 * self.dim

    # what the rules and limits did
    def count(self, rule: str, k: float = 1) -> None:
        self.rules[rule] = self.rules.get(rule, 0) + k

    def hit(self, limit: str, k: int = 1) -> None:
        h = self.hits.setdefault(limit, {"first": self.t, "count": 0})
        h["count"] += k
        h["last"] = self.t

    def may_add(self, x, nodes: int | None = None) -> bool:
        """May a node go in at x? Each limit that says no is told."""
        n = self.net.n if nodes is None else nodes
        if n >= self.L["max_nodes"]:
            self.hit("max_nodes")
            return False
        if (n + 1) * self.bytes_per_node > self.L["memory_mb"] * 2 ** 20:
            self.hit("memory")
            return False
        if self.L["budget"] and self.added >= self.L["budget"]:
            self.hit("budget")
            return False
        if self.L["min_dist"] and x is not None and self.net.n:
            d = self.net.w[: self.net.n] - x
            if float(np.sqrt(np.einsum("ij,ij->i", d, d).min())) < self.L["min_dist"]:
                self.hit("min_dist")
                return False
        return True

    def add(self, x) -> int:
        self.added += 1
        i = self.net.add(x)
        if self.net.n > self.peak:
            self.peak, self.peak_t = self.net.n, self.t
        return i

    def may_link(self, i: int, j: int) -> bool:
        if j in self.net.nb[i] or self.net.m < self.L["max_edges"]:
            return True
        self.hit("max_edges")
        return False

    def link(self, i: int, j: int) -> None:
        if self.may_link(i, j) and self.net.link(i, j):
            self.count("edge_new")

    def move(self, i: int, x, eps: float, rule: str) -> None:
        step = eps * (x - self.net.w[i])
        self.net.w[i] += step
        self.count(rule, float(np.sqrt(step @ step)))
        self.count(rule + "_n")

    def move_neighbours(self, i: int, x, eps: float) -> None:
        js = list(self.net.nb[i])
        if js:
            step = eps * (x - self.net.w[js])
            self.net.w[js] += step
            self.count("moved_n", float(np.sqrt(np.einsum("ij,ij->i", step, step)).sum()))
            self.count("moved_n_n", len(js))

    # measuring
    def quantization(self, W) -> float:
        return float(nearest(W, self.Q)[1].mean()) if len(W) else math.inf

    def labelled(self, W):
        """Node labels (by majority) and the share of held-out rows the nearest labelled node gets right."""
        if self.y is None or not len(W):
            return None, None
        labels = label_nodes(W, self.lx, self.ly)
        acc = None
        if self.test is not None:
            Xt, yt = self.test
            ok = yt >= 0
            if ok.any():
                acc = float((predict(W, labels, Xt[ok]) == yt[ok]).mean())
        return labels, acc

    def snapshot(self, W=None, edges=None, size=None, extra=None) -> dict:
        net = self.net
        W = net.nodes() if W is None else W
        edges = net.edges() if edges is None else edges
        comp = components(len(W), edges)
        labels, acc = self.labelled(W)
        qe = self.quantization(W)
        if size is None:
            size = net.wins[: net.n] if self.algorithm != "esoinn" else self.density()
        size = np.asarray(size, dtype=np.float64)
        top = float(size.max()) if len(size) and size.max() > 0 else 1.0
        xy = (W - self.mu) @ self.P if len(W) else np.zeros((0, 2))
        snap = {
            "step": self.t,
            "nodes": np.round(xy, 4).tolist(),
            "edges": [list(e) for e in edges],
            "comp": comp.tolist(),
            "size": np.round(size / top, 3).tolist(),
            "labels": None if labels is None else labels.tolist(),
            "n": int(len(W)),
            "m": int(len(edges)),
            "clusters": int(comp.max() + 1) if len(comp) else 0,
            "qe": round(qe, 6),
            "acc": None if acc is None else round(acc, 4),
        }
        if extra:
            snap.update(extra)
        if self.history and self.history[-1]["step"] == self.t:
            self.history[-1] = snap  # the same step again (after the final clean-up): the newer state
            self.curve[-1] = self.point(snap)
        else:
            self.history.append(snap)
            self.curve.append(self.point(snap))
        if self.on_snapshot is not None:
            self.on_snapshot(snap)
        return snap

    @staticmethod
    def point(snap: dict) -> dict:
        keys = ("step", "n", "m", "clusters", "qe", "acc", "best", "mean", "diversity")
        return {k: snap[k] for k in keys if k in snap}

    def density(self) -> np.ndarray:
        n = self.net.n
        return self.net.pts[:n] / np.maximum(self.net.per[:n], 1)

    def out_of_time(self) -> bool:
        if time.perf_counter() - self.started > self.L["seconds"]:
            self.stopped = "seconds"
            self.hit("seconds")
            return True
        return False

    # the online algorithms (GNG, SOINN, ESOINN): one input per step
    def run_online(self, algo) -> None:
        steps = int(self.L["steps"])
        every = max(1, steps // self.snapshots)
        lam = max(1, int(self.p.get("lam", 100)))
        algo.start()
        self.peak, self.peak_t = self.net.n, 0
        self.snapshot()
        for t in range(1, steps + 1):
            self.t = t
            x = self.X[self.rng.integers(self.N)]
            algo.step(t, x)
            if t % lam == 0:
                algo.period(t)
                self.added = 0
            stop = False
            if self.L["patience"] and t - self.peak_t >= self.L["patience"]:
                self.stopped = "patience"
                self.hit("patience")
                stop = True
            elif t % 64 == 0 and self.out_of_time():
                stop = True
            if t % every == 0 or t == steps or stop:
                snap = self.snapshot()
                if not stop and self.L["target_error"] and snap["qe"] <= self.L["target_error"]:
                    self.stopped = "target_error"
                    self.hit("target_error")
                    stop = True
            if stop:
                break
        algo.finish()
        self.snapshot()


class GNG:
    """Growing neural gas: the winner and its neighbours move towards each input; the winner's edges
    age and the old ones die; every ``lam`` steps a node goes in halfway between the node with the
    largest error and its worst neighbour; errors decay."""

    def __init__(self, g: Growth):
        self.g, self.net, self.p = g, g.net, g.p

    def start(self) -> None:
        a, b = self.g.rng.choice(self.g.N, size=2, replace=False)
        self.g.add(self.g.X[a])
        self.g.add(self.g.X[b])
        self.g.added = 0

    def step(self, t: int, x) -> None:
        g, net, p = self.g, self.net, self.p
        s1, s2, d1, _ = net.nearest2(x)
        net.wins[s1] += 1
        net.age(s1)
        net.err[s1] += d1
        g.move(s1, x, p["eps_b"], "moved_b")
        g.move_neighbours(s1, x, p["eps_n"])
        g.link(s1, s2)
        old = net.drop_old(s1, p["max_age"])
        if old:
            g.count("edge_died", len(old))
            lonely = [k for k in old + [s1] if not net.nb[k]]
            if lonely:
                g.count("node_lonely", net.remove_many(lonely))
        if t % max(1, int(p["lam"])) == 0:
            self.insert()
        net.err[: net.n] *= 1.0 - p["beta"]

    def insert(self) -> None:
        g, net, p = self.g, self.net, self.p
        q = int(np.argmax(net.err[: net.n]))
        if not net.nb[q]:
            return
        f = max(net.nb[q], key=lambda j: net.err[j])
        r = 0.5 * (net.w[q] + net.w[f])
        if not g.may_add(r):
            return
        if net.m + 1 > g.L["max_edges"]:  # the new node takes the place of an edge and adds one more
            g.hit("max_edges")
            return
        k = g.add(r)
        net.unlink(q, f)
        net.link(q, k)
        net.link(k, f)
        net.err[q] *= p["alpha"]
        net.err[f] *= p["alpha"]
        net.err[k] = net.err[q]
        g.count("insert")

    def period(self, t: int) -> None:
        pass

    def finish(self) -> None:
        pass


class SOINN:
    """A self-organising incremental network: an input far from the winner or the second (beyond its
    similarity threshold) becomes a node; otherwise the winner moves by 1/wins, its neighbours by
    1/(100 wins), the two are joined and old edges die; every ``lam`` steps lonely nodes and nodes with
    one neighbour that rarely win (under ``c`` times the mean) go as noise."""

    def __init__(self, g: Growth):
        self.g, self.net, self.p = g, g.net, g.p

    def start(self) -> None:
        a, b = self.g.rng.choice(self.g.N, size=2, replace=False)
        self.g.add(self.g.X[a])
        self.g.add(self.g.X[b])
        self.g.added = 0

    def new_node(self, x) -> bool:
        """An input beyond the threshold of the winner or the second becomes a node (if the limits let it)."""
        net, g = self.net, self.g
        if net.n < 2:
            g.add(x)
            return True
        s1, s2, d1, d2 = net.nearest2(x)
        if math.sqrt(d1) > net.threshold(s1) or math.sqrt(d2) > net.threshold(s2):
            if g.may_add(x):
                g.add(x)
                g.count("insert_new")
                return True
        return False

    def learn(self, x, s1: int, s2: int) -> None:
        g, net, p = self.g, self.net, self.p
        net.age(s1)
        g.link(s1, s2)
        self.adapt(x, s1)
        old = net.drop_old(s1, p["max_age"])
        if old:
            g.count("edge_died", len(old))

    def adapt(self, x, s1: int) -> None:
        net, g = self.net, self.g
        net.wins[s1] += 1
        g.move(s1, x, 1.0 / net.wins[s1], "moved_b")
        g.move_neighbours(s1, x, 1.0 / (100.0 * net.wins[s1]))

    def step(self, t: int, x) -> None:
        if self.new_node(x):
            return
        s1, s2, _, _ = self.net.nearest2(x)
        self.learn(x, s1, s2)

    def denoise(self) -> None:
        net = self.net
        n = net.n
        if n <= 2:
            return
        mean = float(net.wins[:n].mean())
        noise = [i for i in range(n) if not net.nb[i] or (len(net.nb[i]) == 1 and net.wins[i] < self.p["c"] * mean)]
        if noise:
            self.g.count("noise_removed", net.remove_many(noise))

    def period(self, t: int) -> None:
        self.denoise()

    def finish(self) -> None:
        for _ in range(5):  # the final clean-up: until a pass finds no noise
            n = self.net.n
            self.denoise()
            if self.net.n == n:
                break


class ESOINN(SOINN):
    """SOINN with density. A winning node earns 1 / (1 + k d)^2, d its mean distance to its neighbours in
    units of the network's mean edge length (so the density does not hang on the data's scale; a larger
    ``k`` makes it sharper, growing like 1 / d^2 as the nodes crowd); its density is the points it earns
    per period since its first ones. Every ``lam`` steps the subclasses are marked: each node that has been through a period
    climbs to its densest neighbour (the density averaged over a node and its neighbours) until a peak,
    and a peak with the nodes that reach it is a subclass; nodes newer than a period have none yet. Two
    subclasses join only when the density where they meet is high enough for their peaks (the merge
    rule: a peak under twice its subclass's mean density lets any join, under three times one at half
    its height, a sharper one only above its height); otherwise the edge between them goes and they
    stay apart. Then nodes of low density go as noise: with two neighbours under ``c1`` times the mean
    density (unless newer than a period: a new node between two others is a bridge, not yet judged),
    with one under ``c2`` times, with none always."""

    SMOOTH = True  # subclasses are marked on the density averaged over a node and its neighbours

    def __init__(self, g: Growth):
        super().__init__(g)
        self.hmax: dict = {}
        self.hmean: dict = {}
        self.unit = 0.0  # the mean edge length (updated every period; 0: none yet)

    def alpha(self, a: int) -> float:
        mean, top = self.hmean.get(a, 0.0), self.hmax.get(a, 0.0)
        if 2 * mean >= top:
            return 0.0
        if 3 * mean >= top:
            return 0.5
        return 1.0

    def hval(self, i: int, d) -> float:
        """Node i's density as the subclasses see it: averaged with its neighbours'."""
        js = list(self.net.nb[i])
        if not self.SMOOTH or not js:
            return float(d[i])
        return float((d[i] + d[js].sum()) / (1 + len(js)))

    def merge_ok(self, a: int, b: int, hi: float, hj: float) -> bool:
        low = min(hi, hj)
        return low > self.alpha(a) * self.hmax.get(a, 0.0) or low > self.alpha(b) * self.hmax.get(b, 0.0)

    def step(self, t: int, x) -> None:
        if self.new_node(x):
            return
        g, net, p = self.g, self.net, self.p
        s1, s2, _, _ = net.nearest2(x)
        net.age(s1)
        a, b = int(net.sub[s1]), int(net.sub[s2])
        if a < 0 or b < 0 or a == b:
            g.link(s1, s2)
        else:
            d = g.density()
            if self.merge_ok(a, b, self.hval(s1, d), self.hval(s2, d)):
                g.link(s1, s2)
            else:
                g.count("link_refused")
                if s2 in net.nb[s1]:
                    net.unlink(s1, s2)
                    g.count("edge_split")
        js = list(net.nb[s1]) or [s2]
        mean_d = float(net.dist(s1, js).mean())
        if self.unit <= 0:
            self.unit = mean_d or 1.0
        net.pts[s1] += 1.0 / (1.0 + self.p["k"] * mean_d / self.unit) ** 2
        self.adapt(x, s1)
        old = net.drop_old(s1, p["max_age"])
        if old:
            g.count("edge_died", len(old))

    def mark(self) -> None:
        """Mark the subclasses; then each edge between two of them either merges them or goes."""
        net, g = self.net, self.g
        n = net.n
        d = g.density()
        h = np.array([self.hval(i, d) for i in range(n)])
        old = net.per[:n] > 0
        up = np.arange(n)
        for i in range(n):
            if old[i]:
                best = i
                for j in net.nb[i]:
                    if old[j] and (h[j] > h[best] or (h[j] == h[best] and j < best)):
                        best = j
                up[i] = best
        root = np.full(n, -1, dtype=np.int64)
        for i in range(n):
            if old[i]:
                r, seen = i, 0
                while up[r] != r and seen <= n:
                    r = up[r]
                    seen += 1
                root[i] = r
        peaks = sorted(set(root[old].tolist()))
        number = {r: k for k, r in enumerate(peaks)}
        net.sub[:n] = [number[r] if r >= 0 else -1 for r in root.tolist()]
        self.stats(h)
        parent = list(range(len(peaks)))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        cut = []
        for i in range(n):
            for j in list(net.nb[i]):
                a, b = int(net.sub[i]), int(net.sub[j])
                if i < j and a >= 0 and b >= 0 and a != b:
                    if self.merge_ok(a, b, h[i], h[j]):
                        ra, rb = find(a), find(b)
                        if ra != rb:
                            parent[max(ra, rb)] = min(ra, rb)
                            g.count("merge")
                    else:
                        cut.append((i, j))
        for i, j in cut:
            if find(int(net.sub[i])) != find(int(net.sub[j])):
                net.unlink(i, j)
                g.count("edge_split")
        net.sub[:n] = [find(s) if s >= 0 else -1 for s in net.sub[:n].tolist()]
        self.stats(h)
        g.rules["subclasses"] = len(self.hmax)

    def stats(self, h) -> None:
        net = self.net
        self.hmax, self.hmean = {}, {}
        groups: dict = {}
        for i in range(net.n):
            if net.sub[i] >= 0:
                groups.setdefault(int(net.sub[i]), []).append(h[i])
        for a, vals in groups.items():
            self.hmax[a] = float(max(vals))
            self.hmean[a] = float(sum(vals) / len(vals))

    def denoise(self) -> None:
        net, g = self.net, self.g
        n = net.n
        if n <= 2:
            return
        h = g.density()
        mean = float(h.mean())
        noise = [i for i in range(n)
                 if not net.nb[i]
                 or (len(net.nb[i]) == 1 and h[i] < self.p["c2"] * mean)
                 or (len(net.nb[i]) == 2 and net.per[i] > 0 and h[i] < self.p["c1"] * mean)]  # a new bridge is kept
        if noise:
            g.count("noise_removed", net.remove_many(noise))

    def period(self, t: int) -> None:
        net = self.net
        n = net.n
        net.per[:n] += net.pts[:n] > 0  # the density is the points per period since a node's first ones
        lengths = [float(v) for i in range(n) if net.nb[i] for v in net.dist(i, net.nb[i])]
        if lengths:
            self.unit = sum(lengths) / len(lengths)
        self.mark()
        self.denoise()

    def finish(self) -> None:
        self.period(self.g.t)
        super().finish()


# --------------------------------------------------------------------------- #
# The genetic algorithm: a genome is a set of nodes
# --------------------------------------------------------------------------- #
class Genetic:
    """A population of genomes, each a set of nodes (how many and where). Fitness: how well the nodes
    cover the data (the quantization error, in units of the data's spread) or, with labels, how many
    rows the nearest node's label gets right; minus ``node_cost`` per node. Each generation keeps the
    ``elite`` best, picks parents by tournaments of ``tournament``, crosses two parents with
    probability ``crossover`` (one side of a random cut from each), then mutates: nodes move (each with
    probability ``move``, by about ``sigma`` of the spread), a node goes in (``add``) or out
    (``remove``). The best genome's edges come from the data: the two nodes nearest to a row are joined."""

    def __init__(self, g: Growth):
        self.g, self.p = g, g.p
        rows = max(200, 200000 // max(1, g.dim))
        self.E = g.X[np.random.default_rng(g.seed + 2).permutation(g.N)[:rows]] if g.N > rows else g.X
        self.spread = float(np.sqrt(((self.E - self.E.mean(axis=0)) ** 2).sum(axis=1)).mean()) or 1.0
        self.labels = None
        if g.y is not None:
            ey = g.y[np.random.default_rng(g.seed + 2).permutation(g.N)[:rows]] if g.N > rows else g.y
            if (ey >= 0).any():
                self.labels = ey

    def fitness(self, G) -> float:
        cost = self.p["node_cost"] * len(G)
        if self.labels is not None:
            lab = label_nodes(G, self.E, self.labels)
            ok = self.labels >= 0
            return float((predict(G, lab, self.E[ok]) == self.labels[ok]).mean()) - cost
        return -float(nearest(G, self.E)[1].mean()) / self.spread - cost

    def genome(self, rng):
        k = int(rng.integers(2, max(3, int(self.p["init_nodes"])) + 1))
        k = min(k, int(self.g.L["max_nodes"]))
        return self.E[rng.choice(len(self.E), size=k, replace=len(self.E) < k)].copy()

    def tournament(self, rng, fit) -> int:
        k = max(1, int(self.p["tournament"]))
        pick = rng.integers(0, len(fit), size=k)
        return int(pick[np.argmax(np.asarray(fit)[pick])])

    def cross(self, rng, A, B):
        u = rng.normal(size=self.g.dim)
        u /= np.linalg.norm(u) or 1.0
        cut = float(np.median(np.r_[A @ u, B @ u]))
        child = np.r_[A[A @ u < cut], B[B @ u >= cut]]
        return child if len(child) >= 2 else A.copy()

    def mutate(self, rng, G):
        g, p = self.g, self.p
        G = G.copy()
        moving = rng.uniform(size=len(G)) < p["move"]
        if moving.any():
            G[moving] += rng.normal(0, p["sigma"] * self.spread / math.sqrt(g.dim), (int(moving.sum()), g.dim))
            g.count("mut_move", int(moving.sum()))
        if rng.uniform() < p["add"]:
            x = self.E[rng.integers(len(self.E))]
            if self.may_add(G, x):
                G = np.r_[G, x[None, :]]
                g.added += 1
                g.count("mut_add")
        if rng.uniform() < p["remove"] and len(G) > 2:
            G = np.delete(G, int(rng.integers(len(G))), axis=0)
            g.count("mut_remove")
        return G

    def may_add(self, G, x) -> bool:
        g = self.g
        if len(G) >= g.L["max_nodes"]:
            g.hit("max_nodes")
            return False
        if (len(G) + 1) * g.bytes_per_node * int(self.p["population"]) > g.L["memory_mb"] * 2 ** 20:
            g.hit("memory")
            return False
        if g.L["budget"] and g.added >= g.L["budget"]:
            g.hit("budget")
            return False
        if g.L["min_dist"]:
            d = G - x
            if float(np.sqrt(np.einsum("ij,ij->i", d, d).min())) < g.L["min_dist"]:
                g.hit("min_dist")
                return False
        return True

    def edges(self, G) -> list:
        """The data's edges: the two nodes nearest to each row are joined (the most used first)."""
        if len(G) < 2:
            return []
        ww = np.einsum("ij,ij->i", G, G)
        d2 = np.einsum("ij,ij->i", self.E, self.E)[:, None] - 2 * self.E @ G.T + ww[None, :]
        two = np.argsort(d2, axis=1, kind="stable")[:, :2]
        pairs: dict = {}
        for a, b in two:
            e = (int(min(a, b)), int(max(a, b)))
            pairs[e] = pairs.get(e, 0) + 1
        ordered = sorted(pairs, key=lambda e: (-pairs[e], e))
        cap = int(self.g.L["max_edges"])
        if len(ordered) > cap:
            self.g.hit("max_edges", len(ordered) - cap)
            ordered = ordered[:cap]
        return [list(e) for e in sorted(ordered)]

    def diversity(self, pop) -> float:
        """How differently the genomes cover the data: the mean distance between their fingerprints
        (each genome's distance to its nearest node from 64 fixed rows), in units of the spread."""
        probe = self.E[:64]
        prints = np.array([nearest(G, probe)[1] for G in pop])
        if len(prints) < 2:
            return 0.0
        d = prints[:, None, :] - prints[None, :, :]
        dist = np.sqrt((d ** 2).mean(axis=2))
        k = len(prints)
        return float(dist.sum() / (k * (k - 1))) / self.spread

    def run(self) -> None:
        g, p = self.g, self.p
        rng = g.rng
        size = max(2, int(p["population"]))
        elite = min(max(0, int(p["elite"])), size)
        steps = int(g.L["steps"])
        every = max(1, steps // g.snapshots)
        pop = [self.genome(rng) for _ in range(size)]
        fit = [self.fitness(G) for G in pop]
        best_seen, best_t = max(fit), 0
        self.record(pop, fit)
        for t in range(1, steps + 1):
            g.t = t
            g.added = 0
            order = sorted(range(size), key=lambda i: -fit[i])
            nxt = [pop[i] for i in order[:elite]]
            nfit = [fit[i] for i in order[:elite]]
            if elite:
                g.count("elite", elite)
            while len(nxt) < size:
                A = pop[self.tournament(rng, fit)]
                if rng.uniform() < p["crossover"]:
                    B = pop[self.tournament(rng, fit)]
                    child = self.cross(rng, A, B)
                    g.count("crossover")
                else:
                    child = A
                child = self.mutate(rng, child)
                nxt.append(child)
                nfit.append(self.fitness(child))
            pop, fit = nxt, nfit
            stop = False
            if max(fit) > best_seen + 1e-12:
                best_seen, best_t = max(fit), t
                g.count("improved")
            if g.L["patience"] and t - best_t >= g.L["patience"]:
                g.stopped = "patience"
                g.hit("patience")
                stop = True
            elif g.out_of_time():
                stop = True
            if t % every == 0 or t == steps or stop:
                snap = self.record(pop, fit)
                if not stop and g.L["target_error"] and snap["qe"] <= g.L["target_error"]:
                    g.stopped = "target_error"
                    g.hit("target_error")
                    stop = True
            if stop:
                break
        self.best = pop[int(np.argmax(fit))]

    def record(self, pop, fit) -> dict:
        g = self.g
        b = int(np.argmax(fit))
        G = pop[b]
        self.best = G
        win, _ = nearest(G, self.E)
        size = np.bincount(win, minlength=len(G)).astype(np.float64)
        extra = {"best": round(float(fit[b]), 5), "mean": round(float(np.mean(fit)), 5),
                 "diversity": round(self.diversity(pop), 5)}
        g.generations.append({"generation": g.t, **extra, "nodes": int(len(G))})
        return g.snapshot(W=G, edges=self.edges(G), size=size, extra=extra)


# --------------------------------------------------------------------------- #
# Growing
# --------------------------------------------------------------------------- #
ONLINE = {"gng": GNG, "soinn": SOINN, "esoinn": ESOINN}


def grow(X, algorithm: str = "gng", params=None, limits=None, seed: int = 0, snapshots: int = 60,
         y=None, test=None, proj=None, on_snapshot=None) -> dict:
    """Grow a network on the rows ``X [N, d]``.

    ``params``: the growth rules (see DEFAULTS); ``limits``: the limits and stop rules (see LIMITS);
    ``y``: labels (-1: none) — the nodes are then labelled by majority, a nearest-node classifier,
    scored on ``test = (X_test, y_test)``; ``proj``: the plane the history is drawn in (``pca2``);
    ``on_snapshot``: called with each snapshot as the network grows.

    The result: the network (``nodes``, ``edges``, ``node_labels``, ``components``), what every rule
    did (``rules``), every limit reached, when first and how often (``limits``), why it stopped
    (``stopped``), and its history: ``history`` (snapshots to replay), ``curve`` (the numbers over the
    steps) and, for the genetic algorithm, ``generations``.
    """
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {algorithm!r}; known: {', '.join(ALGORITHMS)}")
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or len(X) < 2:
        raise ValueError("grow() needs at least 2 rows of numbers")
    g = Growth(X, algorithm, params, limits, seed, snapshots, y, test, proj, on_snapshot)
    if algorithm == "ga":
        algo = Genetic(g)
        algo.run()
        W = algo.best
        edges = algo.edges(W)
        size = np.bincount(nearest(W, algo.E)[0], minlength=len(W)).astype(np.float64)
    else:
        algo = ONLINE[algorithm](g)
        g.run_online(algo)
        W = g.net.nodes()
        edges = g.net.edges()
        size = g.net.wins[: g.net.n] if algorithm != "esoinn" else g.density()
    labels, acc = g.labelled(W)
    comp = components(len(W), edges)
    return {
        "algorithm": algorithm,
        "params": g.p,
        "limits_set": g.L,
        "seed": g.seed,
        "dim": g.dim,
        "rows": g.N,
        "steps": g.t,
        "stopped": g.stopped,
        "seconds": round(time.perf_counter() - g.started, 3),
        "nodes": W.tolist(),
        "edges": [list(e) for e in edges],
        "size": np.asarray(size, dtype=np.float64).tolist(),
        "components": comp.tolist(),
        "clusters": int(comp.max() + 1) if len(comp) else 0,
        "node_labels": None if labels is None else labels.tolist(),
        "qe": g.quantization(W),
        "accuracy": acc,
        "rules": g.rules,
        "limits": g.hits,
        "history": g.history,
        "curve": g.curve,
        "generations": g.generations,
        "centre": np.asarray(g.mu).tolist(),
        "axes": np.asarray(g.P).tolist(),
    }



class Stream:
    """Growing on rows as they come — a growing network inside a graph that trains (ML Constructor, Stage 34): the
    same rules and limits as :func:`grow`, the network kept between batches, no history. The first two rows are the
    first two nodes; every ``lam`` rows the algorithm's period runs (SOINN's clean-up, ESOINN's subclasses)."""

    def __init__(self, dim: int, algorithm: str = "gng", params=None, limits=None, seed: int = 0):
        if algorithm not in ONLINE:
            raise ValueError(f"a growing network in a graph grows row by row: {', '.join(ONLINE)}, not {algorithm!r}")
        dim = int(dim)
        plane = (np.zeros(dim), np.zeros((dim, 2)))  # nothing is drawn: no plane to look for
        self.g = Growth(np.zeros((2, dim)), algorithm, params, {"seconds": 1e12, **(limits or {})}, seed, 2, None, None,
                        plane, None)
        self.algo = ONLINE[algorithm](self.g)
        self.lam = max(1, int(self.g.p.get("lam", 100)))
        self.t = 0

    def load(self, nodes, edges=()) -> None:
        """Go on from a network grown before (a run's weights): its nodes and edges."""
        net = self.g.net
        for w in np.asarray(nodes, dtype=np.float64):
            net.add(w)
        for i, j in edges:
            if int(i) != int(j):
                net.link(int(i), int(j))
        self.g.peak = net.n

    def feed(self, rows) -> None:
        """Grow on these rows, one step each."""
        g, net = self.g, self.g.net
        for x in np.asarray(rows, dtype=np.float64):
            self.t += 1
            g.t = self.t
            if net.n < 2:
                g.add(x)
                continue
            self.algo.step(self.t, x)
            if self.t % self.lam == 0:
                self.algo.period(self.t)
                g.added = 0

    def finish(self) -> None:
        """The end of a growth phase: the algorithm's last clean-up."""
        if self.g.net.n > 2:
            self.algo.finish()

    def nodes(self) -> np.ndarray:
        return self.g.net.nodes()

    def edges(self) -> list:
        return self.g.net.edges()

    def summary(self) -> dict:
        """How far it grew, what every rule did and every limit reached."""
        n = self.g.net.n
        edges = self.edges()
        comp = components(n, edges)
        return {"rows": self.t, "nodes": n, "edges": len(edges), "clusters": int(comp.max() + 1) if n else 0,
                "rules": dict(self.g.rules), "limits": {k: dict(v) for k, v in self.g.hits.items()}}
