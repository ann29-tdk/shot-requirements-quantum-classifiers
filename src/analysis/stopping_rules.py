import os
import numpy as np, pandas as pd
from scipy.special import betaincc, log_ndtr
from scipy.stats import binom

from src.simulator import core as K
from src.training import models as M

ALPHA, T, W, STAGES = 0.01, 1024, 0.8, (128, 256, 512)
U1024 = int(binom.isf(ALPHA, T, 0.5)) + 1


def mirror(up):
    t = np.arange(T + 1)
    lo = t - up
    lo[up > t] = -1
    return np.ascontiguousarray(up.astype(np.int32)), np.ascontiguousarray(lo.astype(np.int32))


def smallest(ok):
    h = np.arange(T + 1)
    ok = ok & (h[None, :] <= np.arange(T + 1)[:, None])
    up = np.where(ok.any(1), ok.argmax(1), np.arange(T + 1) + 1)
    up[0] = T + 2
    return mirror(up)


t, h = np.arange(T + 1)[:, None].astype(float), np.arange(T + 1)[None, :].astype(float)


def bayes():
    k = np.minimum(h, t)
    return smallest(betaincc(k + 1, t - k + 1, 0.5) >= 1 - ALPHA)


def wald(d=0.05):
    lead = int(np.ceil(np.log((1 - ALPHA) / ALPHA) / np.log((0.5 + d) / (0.5 - d))))
    return smallest(2 * h - t >= lead) + (lead,)


def normal_mixture(r):
    S = 2 * np.minimum(h, t) - t
    with np.errstate(divide="ignore"):
        k = np.log(2) + 0.5 * np.log(r / (t + r)) + S**2 / (2 * (t + r)) + log_ndtr(S / np.sqrt(t + r))
    return smallest((k >= np.log(1 / ALPHA)) & (S > 0))


def bernstein(ratio=1.1):
    x, looks = 8.0, []
    while x < T:
        looks.append(int(round(x)))
        x = max(x * ratio, x + 1)
    looks = sorted(set(looks)) + [T]
    up = np.arange(T + 1) + 1
    up[0] = T + 2
    lo = np.full(T + 1, -1)
    for k, n in enumerate(looks, 1):
        l = np.log(2 * k * (k + 1) / ALPHA)
        c = np.arange(n + 1)
        m = c / n
        v = m * (1 - m) * n / (n - 1)
        ok = m - np.sqrt(2 * v * l / n) - 7 * l / (3 * (n - 1)) > 0.5
        if ok.any():
            up[n] = ok.argmax()
            lo[n] = n - up[n]
    f = lambda a: np.ascontiguousarray(a.astype(np.int32))
    return f(up), f(lo), K.looks(T, looks)


def bernstein_plugin(runs=4000, seed=3):
    rng = np.random.default_rng(seed)
    grid = np.r_[0.5, 0.505, np.linspace(0.51, 0.7, 20), np.linspace(0.72, 0.98, 14), 0.99, 0.999, 1.0]
    L = np.log(1 / ALPHA)
    out = np.empty((len(grid), 4))
    for g, p in enumerate(grid):
        x = (rng.random((runs, T)) < p).astype(float)
        n = np.arange(1, T + 1)
        mu = (0.5 + np.cumsum(x, 1)) / (n + 1)
        var = (0.25 + np.cumsum((x - mu) ** 2, 1)) / (n + 1)
        mu0 = np.c_[np.full(runs, 0.5), mu[:, :-1]]
        v0 = np.c_[np.full(runs, 0.25), var[:, :-1]]
        lam = np.minimum(np.sqrt(2 * L / (v0 * n * np.log(1 + n))), 0.5)
        S, V = np.cumsum(lam, 1), np.cumsum(4 * (x - mu0) ** 2 * (-np.log1p(-lam) - lam) / 4, 1)
        c, r = np.cumsum(lam * x, 1) / S, (L + V) / S
        a, b = c - r > 0.5, c + r < 0.5
        hit = a | b
        k = np.where(hit.any(1), hit.argmax(1), T - 1)
        up, dn = a[np.arange(runs), k], b[np.arange(runs), k]
        out[g] = (k + 1).mean(), up.mean(), dn.mean(), (~up & ~dn).mean()
    return grid, out


def population(pv):
    x = np.quantile(np.abs(pv - 0.5), (np.arange(50) + 0.5) / 50)
    u, _ = K.mix_bounds(0.5 + np.clip(x, 1e-4, 0.4999), np.full(50, -np.log(50)), 1 - 1e-9, ALPHA, T)
    return mirror(u.astype(int))


def margin(pv, S, beta):
    h = np.arange(S + 1)
    e = np.abs(h / S - pv[:, None]).ravel()
    w = binom.pmf(h, S, pv[:, None]).ravel() / len(pv)
    o = np.argsort(e)
    return float(e[o][np.searchsorted(np.cumsum(w[o]), beta)])


def escalation(p, pv, beta):
    up = np.full(T + 1, T + 2, np.int32)
    lo = np.full(T + 1, -1, np.int32)
    up[T], lo[T] = T // 2, T // 2 - 1
    for S in STAGES:
        d = margin(pv, S, beta)
        up[S] = int(np.floor(S * (0.5 + d) + 1e-9)) + 1
        lo[S] = int(np.ceil(S * (0.5 - d) - 1e-9)) - 1
    return K.fixed_shots(p, up, lo, K.looks(T, STAGES), T)


def forced(p):
    a, b = K.mixture_tables(T)
    u, l = np.empty(T + 1, np.int32), np.empty(T + 1, np.int32)
    out = np.empty((len(p), 6))
    lk = K.every(T)
    for i, x in enumerate(p):
        K._l.bet_bounds(T, float(x), W, np.log(1 / ALPHA), a, b, u, l)
        u[T], l[T] = T // 2, T // 2 - 1
        out[i] = K.fixed_shots(x, u, l, lk, T)[0]
    return out


def job(a):
    r, m = M.load(a[0], a[1], "one", a[2])
    y = r["y"] > 0.5
    p = np.clip((1 + r["S"]) / 2, 1e-9, 1 - 1e-9)
    pv = np.clip((1 + m.mean_score(M.data(a[0], a[2])[1][0])) / 2, 1e-9, 1 - 1e-9)
    rows = []

    def add(name, o):
        wrong = np.where(p > 0.5, o[:, 2], o[:, 1])
        right = np.where(y, o[:, 1], o[:, 2])
        rows.append(
            dict(
                task=a[0],
                circuit=a[1],
                seed=a[2],
                rule=name,
                shots=o[:, 0].mean(),
                wrong=wrong.mean(),
                above=(wrong > ALPHA).mean(),
                worst=wrong.max(),
                none=o[:, 3].mean(),
                accuracy=right.sum() / (1 - o[:, 3]).sum(),
            )
        )

    every = K.every(T)
    for name, (u, l, lk) in RULES.items():
        add(name, K.fixed_shots(p, u, l, every if lk is None else lk, T))
    for beta in (0.95, 0.99):
        add(f"escalation{beta}", escalation(p, pv, beta))
    add("population", K.fixed_shots(p, *population(pv), every, T))
    x, side = np.maximum(p, 1 - p), p > 0.5
    o = np.stack([np.interp(x, PLUG[0], PLUG[1][:, k]) for k in range(4)], 1)
    add(
        "bernstein_plugin",
        np.stack([o[:, 0], np.where(side, o[:, 1], o[:, 2]), np.where(side, o[:, 2], o[:, 1]), o[:, 3]], 1),
    )
    add("hedge_forced", forced(p))
    add("hedge", K.bet_shots(p, p, W, ALPHA, T))
    add("mix", K.bet_shots(p, 0.5, 0, ALPHA, T))
    for n in (128, T):
        c1 = binom.sf(n // 2 - 1, n, p)
        add(f"fixed{n}", np.stack([np.full(len(p), n), c1, 1 - c1, 0 * p], 1))
    s1, s2 = binom.sf(U1024 - 1, T, p), binom.cdf(T - U1024, T, p)
    add("fixed1024_certified", np.stack([np.full(len(p), T), s1, s2, 1 - s1 - s2], 1))
    one = (p > 0.5).astype(float)
    add("infinite", np.stack([np.full(len(p), np.nan), one, 1 - one, 0 * p], 1))
    return rows


RULES, PLUG = {}, None
if __name__ == "__main__":
    import multiprocessing as mp

    gs = K.group_sequential_bounds(K.SEVEN)
    RULES["gs7"] = gs[:3]
    RULES["hoeffding7"] = K.hoeffding_bounds(K.SEVEN)
    RULES["bayes"] = bayes() + (None,)
    w = wald()
    RULES["wald"] = w[:2] + (None,)
    print("Wald's test for margins of 0.05 stops at a lead of", w[2])
    for r in (1, 2, 5, 10, 20):
        RULES[f"normal{r}"] = normal_mixture(r) + (None,)
    RULES["bernstein"] = bernstein()
    PLUG = bernstein_plugin()
    at = np.interp([0.6, 0.8], PLUG[0], PLUG[1][:, 0])
    print("empirical Bernstein needs %.1f shots at p = 0.6 and %.1f at p = 0.8" % tuple(at))
    q = np.array([0.5 + 1e-9, 0.505, 0.51, 0.52, 0.55])
    wrong = {}
    for k, (u, l, lk) in RULES.items():
        wrong[k] = 100 * K.fixed_shots(q, u, l, K.every(T) if lk is None else lk, T)[:, 2]
    print("\nprobability of a wrong answer in percent against the probability of the likelier outcome")
    print(pd.DataFrame(wrong, index=q.round(3)).T.round(3).to_string())
    J = [(t, c, s) for t in M.TASKS for c in ("Q4L1", "Q4L3", "Q6L2", "Q8L1") for s in range(10)]
    K.mixture_tables(T)
    with mp.get_context("fork").Pool(2) as P:
        d = pd.DataFrame([x for r in P.imap_unordered(job, J) for x in r])
    d = d.sort_values(["rule", "task", "circuit", "seed"])
    d.to_csv(os.path.join(M.CACHE, "rivals.csv"), index=False)
    g = d.groupby("rule")[["shots", "wrong", "above", "worst", "none", "accuracy"]].mean()
    g["worst"] = d.groupby("rule").worst.max()
    g[["wrong", "above", "worst", "none", "accuracy"]] *= 100
    print("\nmeans over 240 circuits, all columns but the shots in percent")
    print(g.round(3).to_string())
