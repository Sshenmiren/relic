"""Numeric soul model and the self-improving loop.

Choice model (ideal point / multinomial logit):
    U_k = -beta * sum_d r_d * (theta_d - x_kd)^2  +  alpha * log q_k
    P(k) = softmax(U)
theta  : soul traits, stored internally in [0,1] (= (v+1)/2 for the [-1,1] schema)
x_kd   : blind-coded position of option k on trait d, mapped to [0,1]
r_d    : blind-coded relevance of dim d for this decision, in [0,1]
q_k    : optional LLM prior over options (role-play without soul); alpha = 0 ignores it

Belief over theta is a particle cloud. The loop is prequential (predict -> observe -> update):
each decision is scored with a belief built only from evidence and decisions dated before it,
so there is no train/test leakage inside a figure. Hyperparameters (beta, prior strength,
alpha) are tuned on dev figures and frozen before touching test figures.
"""
from __future__ import annotations
import math
import numpy as np

EPS = 1e-6

def to01(v, scale):
    """Map a raw trait value to [0,1]. scale = (lo, hi), e.g. (-1, 1) or (0, 100)."""
    lo, hi = scale
    return (float(v) - lo) / (hi - lo)

def decision_arrays(code, dim_ids, labels, scale=(-1, 1)):
    mid = (scale[0] + scale[1]) / 2
    r = np.array([code["relevance"].get(d, 0) / 3.0 for d in dim_ids])
    x = np.array([[to01(code["positions"].get(k, {}).get(d, mid), scale) for d in dim_ids] for k in labels])
    return r, x

def choice_probs(theta, r, x, beta, logq=None, alpha=0.0):
    """theta: (n, D) particles or (D,). Returns (n, K)."""
    th = np.atleast_2d(theta)
    d2 = ((th[:, None, :] - x[None, :, :]) ** 2 * r[None, None, :]).sum(-1)  # (n, K)
    u = -beta * d2
    if logq is not None and alpha:
        u = u + alpha * logq[None, :]
    u -= u.max(1, keepdims=True)
    p = np.exp(u); p /= p.sum(1, keepdims=True)
    return p

class Belief:
    def __init__(self, mu, sd, n=4000, seed=0):
        self.rng = np.random.default_rng(seed)
        self.p = np.clip(self.rng.normal(mu, sd, size=(n, len(mu))), 0, 1)
        self.w = np.full(n, 1.0 / n)
        self.sd = np.asarray(sd)

    def predict(self, r, x, beta, logq=None, alpha=0.0):
        return self.w @ choice_probs(self.p, r, x, beta, logq, alpha)

    def update(self, r, x, k, beta, logq=None, alpha=0.0):
        lik = choice_probs(self.p, r, x, beta, logq, alpha)[:, k]
        self.w = self.w * lik; self.w /= self.w.sum()
        ess = 1.0 / (self.w ** 2).sum()
        if ess < 0.5 * len(self.w):  # resample + small jitter (rejuvenation)
            idx = self.rng.choice(len(self.w), size=len(self.w), p=self.w)
            self.p = np.clip(self.p[idx] + self.rng.normal(0, 0.02, self.p.shape), 0, 1)
            self.w = np.full(len(self.w), 1.0 / len(self.w))

    def mean(self):
        return self.w @ self.p

def prior_from_builder(builder, dim_ids, strength=1.0, scale=(-1, 1)):
    """Builder scores -> (mu, sd) on [0,1]. Low confidence -> wide. strength scales certainty."""
    mu = np.array([to01(builder["scores"][d]["score"], scale) for d in dim_ids])
    conf = np.array([builder["scores"][d].get("conf", 0.5) for d in dim_ids])
    sd = 0.30 - 0.22 * conf  # conf 1 -> .08, conf 0 -> .30
    return mu, sd / max(strength, EPS)

def prequential(items, mu, sd, beta, alpha=0.0, update=True, seed=0):
    """items: time-ordered list of dict(r, x, k_real, logq?). Returns per-item probs of the
    real option and top-1 hits, each made BEFORE that item updates the belief."""
    b = Belief(mu, sd, seed=seed)
    out = []
    for it in items:
        logq = it.get("logq")
        p = b.predict(it["r"], it["x"], beta, logq, alpha)
        out.append({"id": it["id"], "p_real": float(p[it["k"]]), "hit": int(np.argmax(p) == it["k"]),
                    "probs": p.tolist()})
        if update:
            b.update(it["r"], it["x"], it["k"], beta, logq, alpha)
    return out, b.mean()

def summarize(rows):
    n = len(rows)
    return {"n": n, "logloss": -sum(math.log(max(r["p_real"], EPS)) for r in rows) / n,
            "acc": sum(r["hit"] for r in rows) / n,
            "brier_real": sum((1 - r["p_real"]) ** 2 for r in rows) / n}

GRID = {"beta": [2, 5, 10, 20, 40], "strength": [0.5, 1, 2], "alpha": [0.0, 0.5, 1.0]}

def tune(dev_figures, grid=GRID, scale=(-1, 1)):
    """dev_figures: list of (items, builder, dim_ids). Picks hyperparams by mean prequential
    log loss over dev figures only. Returns best params and the full table."""
    table = []
    for beta in grid["beta"]:
        for s in grid["strength"]:
            for a in grid["alpha"]:
                ll = []
                for items, builder, dim_ids in dev_figures:
                    if a and any(it.get("logq") is None for it in items):
                        continue
                    mu, sd = prior_from_builder(builder, dim_ids, s, scale)
                    rows, _ = prequential(items, mu, sd, beta, a)
                    ll.append(summarize(rows)["logloss"])
                if ll:
                    table.append({"beta": beta, "strength": s, "alpha": a, "logloss": float(np.mean(ll))})
    table.sort(key=lambda r: r["logloss"])
    return table[0], table

def paired_bootstrap(a, b, n=5000, seed=0):
    """a, b: per-item log losses (same items). Returns P(mean(a) < mean(b))."""
    rng = np.random.default_rng(seed)
    a = np.asarray(a); b = np.asarray(b); m = len(a)
    idx = rng.integers(0, m, size=(n, m))
    return float(((a[idx] - b[idx]).mean(1) < 0).mean())
