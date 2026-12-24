import os, pickle, sys
import numpy as np, pandas as pd

from src.simulator import core as K
from src.training import models as M

ALPHA, T, W, NMAX = 0.01, 1024, 0.8, 600
ETA = np.arange(1, 51) / 50
OVER, COUPLE = 0.01, 0.02
OUT = os.path.join(M.CACHE, "learn")


def online(p, d, rng):
    s = np.where(p >= 0.5, 1, -1)
    x, y = np.abs(p - 0.5), np.where(s > 0, d, 1 - d)
    lw = np.full(len(ETA), -np.log(len(ETA)))
    out, mean = np.empty((len(p), 6)), np.empty(len(p))
    tot, each = 0.0, np.zeros(len(ETA))
    every = K.every(T)
    for i in range(len(p)):
        q = np.clip(0.5 + ETA * x[i], 0.5 + 1e-9, 1 - 1e-6)
        mean[i] = np.exp(lw) @ ETA
        u, l = K.mix_bounds(q, lw, W, ALPHA, T)
        out[i] = K.fixed_shots(y[i], u, l, every, T)[0]
        c = np.cumsum(rng.random(T) < y[i])
        hit = (c >= u[1:]) | (c <= l[1:])
        n = int(hit.argmax()) + 1 if hit.any() else T
        g = c[n - 1] * np.log(2 * q) + (n - c[n - 1]) * np.log(2 * (1 - q))
        a = lw + g
        m = a.max()
        z = m + np.log(np.exp(a - m).sum())
        tot += z
        each += g
        lw = a - z
    return out, mean, each.max() - tot


def coherent(m, ang, strength, rng):
    n = m.n
    over = 1 + strength * OVER * rng.normal(size=n)
    ops, par = [], list(m.P["c"])
    ring = 0
    for t, q, k in m.ops:
        if t == K.RY:
            par.append(m.P["c"][k] * over[q])
            ops.append((t, q, len(par) - 1))
        else:
            ops.append((t, q, k))
        if t == K.CX:
            ring += 1
            if ring == n:
                ring = 0
                for j in range(n - 1):
                    par.append(strength * COUPLE * rng.normal())
                    ops += [(K.CX, j, j + 1), (K.RZ, j + 1, len(par) - 1), (K.CX, j, j + 1)]
    z = K.forward(n, np.array(ops, np.int32), np.array(par), ang * over)[:, 0]
    return np.clip((1 - z) / 2, 1e-6, 1 - 1e-6)


def job(a):
    task, circuit, seed, dev, strength = a
    f = os.path.join(OUT, f"{task}_{circuit}_{seed}_{dev}_{strength}.pkl")
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))["summary"]
    N = pickle.load(open(os.path.join(M.CACHE, "noise", f"{task}_{circuit}_{seed}_{dev}.pkl"), "rb"))
    p, d = N["p"], N["d"]
    rng = np.random.default_rng([seed, strength, M.TASKS.index(task), len(dev)])
    if strength:
        r, m = M.load(task, circuit, "one", seed)
        i = np.random.default_rng(7000 + seed).permutation(len(r["S"]))[:NMAX]
        pc = coherent(m, r["angles"][i], strength, rng)
        d = np.clip(d + N["eta"] * (pc - p), 1e-6, 1 - 1e-6)
    x = p - 0.5
    eta = (x * (d - 0.5)).sum() / (x * x).sum()
    o, mean, short = online(p, d, rng)
    none = K.bet_shots(d, 0.5, 0, ALPHA, T)
    best = K.bet_shots(d, d, W, ALPHA, T)
    res = dict(
        task=task,
        circuit=circuit,
        seed=seed,
        device=dev,
        strength=strength,
        eta=eta,
        residual=np.sqrt(np.mean((d - 0.5 - eta * x) ** 2) / np.mean((d - 0.5) ** 2)),
        changed=100 * ((d > 0.5) != (p > 0.5)).mean(),
        none=none[:, 0].mean(),
        oracle=best[:, 0].mean(),
        learned=o[:, 0].mean(),
        wrong=100 * np.where((d > 0.5) == (p > 0.5), o[:, 2], o[:, 1]).max(),
        open=100 * o[:, 3].mean(),
        short=short,
        eta_end=mean[-1],
    )
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(dict(summary=res, shots=o[:, :4], eta=mean, d=d), open(f, "wb"))
    return res


if __name__ == "__main__":
    import multiprocessing as mp

    J = [
        (t, c, s, d, k)
        for k in (0, 1, 2, 4)
        for s in range(5)
        for c in ("Q4L1", "Q4L3", "Q8L1")
        for t in M.TASKS
        for d in ("fez", "torino", "sherbrooke")
    ]
    K.mixture_tables(T)
    rows = []
    with mp.get_context("fork").Pool(2) as P:
        for i, r in enumerate(P.imap_unordered(job, J), 1):
            rows.append(r)
            print(i, "of", len(J), file=sys.stderr, flush=True)
    d = pd.DataFrame(rows).sort_values(["strength", "device", "task", "circuit", "seed"])
    d["excess"] = 100 * (d.learned / d.oracle - 1)
    d.to_csv(os.path.join(M.CACHE, "learn.csv"), index=False)
    print("means against the strength of the coherent errors, wrong, changed and excess in percent")
    print(d.groupby("strength").mean(numeric_only=True).drop(columns="seed").round(3).T.to_string())
    g = d.groupby("strength")
    print("\nlargest excess over the surrogate that knows the device in percent")
    print(g.excess.max().round(2).to_string())
    print("\nlargest shortfall of the capital %.3f nats, bound %.3f nats" % (d.short.max(), np.log(len(ETA))))
    print("largest probability of a wrong answer %.4f%%" % d.wrong.max())
