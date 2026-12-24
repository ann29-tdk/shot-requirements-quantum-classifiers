import os, sys
import numpy as np, pandas as pd

from src.simulator import core as K
from src.training import models as M
from ibm.recorded_shots import reader as R

ALPHA, T, W, B = 0.01, 1024, 0.8, 7
NEED = np.log(1 / ALPHA)
ETA = np.arange(1, 51) / 50
NAMES = ("qubit 2", "qubit 3", "parity")


def ideal():
    s = np.zeros((2,) * 4)
    s[0, 0, 0, 0] = 1
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)

    def h(s, q):
        return np.moveaxis(np.tensordot(H, np.moveaxis(s, q, 0), 1), 0, q)

    def flip(s, controls, q):
        s, i = s.copy(), [slice(None)] * 4
        for c in controls:
            i[c] = 1
        a, b = i.copy(), i.copy()
        a[q], b[q] = 0, 1
        s[tuple(a)], s[tuple(b)] = s[tuple(b)].copy(), s[tuple(a)].copy()
        return s

    out = []
    for i in range(R.STEPS):
        if i % 3 == 0:
            s = flip(h(h(s, 0), 1), (0,), 2)
        elif i % 3 == 1:
            s = flip(flip(s, (1,), 3), (), 0)
        else:
            s = flip(flip(s, (), 1), (0, 1), 2)
        P = (s**2).sum((0, 1))
        out.append((P[0].sum(), P[:, 0].sum(), P[0, 0] + P[1, 1]))
    return np.array(out).round(12)


def bounds(q, w):
    up, dn = K.mixture_tables(T)
    u, l = np.empty(T + 1, np.int32), np.empty(T + 1, np.int32)
    K._l.bet_bounds(T, float(np.clip(q, 1e-9, 1 - 1e-9)), float(w), NEED, up, dn, u, l)
    return u, l


def stop(c, u, l):
    hit = (c >= u[1:]) | (c <= l[1:])
    n = np.where(hit.any(1), hit.argmax(1) + 1, T)
    h = c[np.arange(len(c)), n - 1]
    return n, np.where(hit.any(1), np.where(h >= u[n], 1, -1), 0), h


def exact(p, q, w):
    v, i = np.unique(p, return_inverse=True)
    return K.bet_shots(v, q, w, ALPHA, T)[i, 0]


def learned(c, q, order):
    x, y = np.abs(q - 0.5), np.where((q > 0.5)[:, None], c, np.arange(1, T + 1) - c)
    lw = np.full(len(ETA), -np.log(len(ETA)))
    n, a, eta = np.empty(len(c)), np.empty(len(c)), np.empty(len(c))
    for i in order:
        k = np.clip(0.5 + ETA * x[i], 0.5 + 1e-9, 1 - 1e-6)
        eta[i] = np.exp(lw) @ ETA
        u, l = K.mix_bounds(k, lw, W, ALPHA, T)
        m, s, h = stop(y[i][None], u, l)
        n[i], a[i] = m[0], s[0] if q[i] > 0.5 else -s[0]
        lw = lw + h[0] * np.log(2 * k) + (m[0] - h[0]) * np.log(2 * (1 - k))
        t = lw.max()
        lw -= t + np.log(np.exp(lw - t).sum())
    return n, a, eta


def job(name):
    dst = os.path.join(R.STORE, f"replay_{name}.pkl")
    if os.path.exists(dst):
        return pd.read_pickle(dst)
    q2, q3, date = R.load("walker", name)
    J, S = q2.shape[0], q2.shape[2]
    pi = ideal()
    rng = np.random.default_rng([7, list(R.FAST).index(name)])
    rows = []
    for k in range(R.STEPS):
        x = np.stack([1 - q2[:, k], 1 - q3[:, k], (q2[:, k] == q3[:, k]).astype(np.uint8)])
        total = x.sum(-1)
        blocks = x[:, :, : B * T].reshape(3, J, B, T)
        c = np.cumsum(blocks, -1, dtype=np.int32)
        rest = (total[:, :, None] - c[..., -1]) / (S - T)
        perm = rng.permuted(x, axis=-1)[:, :, : B * T].reshape(3, J, B, T)
        cs = np.cumsum(perm, -1, dtype=np.int32)
        base = dict(processor=name, step=k + 1)
        jj, bb = [v.ravel() for v in np.meshgrid(np.arange(J), np.arange(B), indexing="ij")]
        cols = {}
        for r in range(3):
            f = c[r].reshape(-1, T)
            d = pd.DataFrame(dict(base, reading=r, job=jj, block=bb, ideal=pi[k, r], rest=rest[r].ravel()))
            u, l = bounds(0.5, 0)
            d["none"], d["none_a"], _ = stop(f, u, l)
            d["shuffled"], _, _ = stop(cs[r].reshape(-1, T), u, l)
            freq = np.repeat(np.round(np.clip(total[r] / S, 1e-3, 1 - 1e-3), 3), B)
            d["none_exact"] = exact(freq, 0.5, 0)
            if pi[k, r] != 0.5:
                for key, w in (("alone", 1.0), ("hedged", W)):
                    d[key], d[key + "_a"], _ = stop(f, *bounds(pi[k, r], w))
                d["alone_exact"] = exact(freq, pi[k, r], 1.0)
                d["first"], d["first_a"], _ = stop(f, *bounds((total[r, 0] + 1) / (S + 2), W))
                d.loc[jj == 0, ["first", "first_a"]] = d.loc[jj == 0, ["none", "none_a"]].to_numpy()
                g = np.round(np.clip(d["rest"].to_numpy(), 1e-3, 1 - 1e-3), 3)
                n, a = np.empty(len(f), int), np.empty(len(f), int)
                for v in np.unique(g):
                    i = g == v
                    n[i], a[i], _ = stop(f[i], *bounds(v, W))
                d["own"], d["own_a"] = n, a
            cols[r] = d
        use = [r for r in range(3) if pi[k, r] != 0.5]
        if use:
            f = np.concatenate([c[r].reshape(-1, T) for r in use])
            q = np.repeat(pi[k, use], J * B)
            order = np.arange(len(use) * J * B).reshape(len(use), -1).T.ravel()
            n, a, e = learned(f, q, order)
            for i, r in enumerate(use):
                s = slice(i * J * B, (i + 1) * J * B)
                cols[r]["learned"], cols[r]["learned_a"], cols[r]["eta"] = n[s], a[s], e[s]
        rows += list(cols.values())
    d = pd.concat(rows)
    d.to_pickle(dst)
    print(name, len(d), date[0], date[-1], file=sys.stderr, flush=True)
    return d


RULES = ("none", "alone", "hedged", "first", "learned", "own")
BINS = [0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.5]


def readings(name, d):
    q2, q3, _ = R.load("walker", name)
    rows = []
    for (k, r), g in d.groupby(["step", "reading"]):
        x = [1 - q2[:, k - 1], 1 - q3[:, k - 1], (q2[:, k - 1] == q3[:, k - 1])][r].astype(np.float32)
        f = x.mean(1, dtype=float)
        y = x - f[:, None]
        p, pi = f.mean(), g.ideal.iloc[0]
        row = dict(processor=name, step=k, reading=NAMES[r], ideal=pi, frequency=p)
        row["eta"] = (p - 0.5) / (pi - 0.5) if pi != 0.5 else np.nan
        row["drift"] = f.std() / np.sqrt(p * (1 - p) / x.shape[1])
        row["lag1"] = ((y[:, 1:] * y[:, :-1]).sum(1) / (y**2).sum(1)).mean()
        for n in RULES + ("shuffled", "none_exact", "alone_exact"):
            row[n] = g[n].mean()
        truth = np.sign(g.rest - 0.5)
        for n in RULES:
            a = g[n + "_a"]
            row[n + "_open"] = 100 * (a == 0).mean() if a.notna().all() else np.nan
            row[n + "_wrong"] = 100 * ((a != 0) & (a != truth)).mean() if a.notna().all() else np.nan
        row["changed"] = 100 * (truth != np.sign(pi - 0.5)).mean() if pi != 0.5 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import multiprocessing as mp

    K.mixture_tables(T)
    with mp.get_context("fork").Pool(2) as P:
        D = dict(zip(R.FAST, P.map(job, list(R.FAST), chunksize=1)))
    t = pd.concat([readings(n, d) for n, d in D.items()])
    t.to_csv(os.path.join(M.CACHE, "recorded.csv"), index=False)
    d = pd.concat(D.values())
    truth, margin = np.sign(d.rest - 0.5), pd.cut((d.rest - 0.5).abs(), BINS, right=False)
    rows = []
    for n in RULES:
        a = d[n + "_a"]
        k = a.notna()
        w = ((a != 0) & (a != truth))[k]
        for b, i in w.groupby(margin[k], observed=True):
            rows.append(dict(rule=n, margin_from=b.left, margin_to=b.right, inputs=len(i), wrong=int(i.sum())))
    pd.DataFrame(rows).to_csv(os.path.join(M.CACHE, "recorded_wrong.csv"), index=False)
    e = t[t.ideal != 0.5]
    print(len(d), "inputs, mean shots over the readings that the ideal circuit predicts")
    print(e.groupby("processor")[list(RULES)].mean().round(1).to_string())
    print("\nmeans over all")
    print(e[list(RULES)].mean().round(1).to_string())
    x = pd.DataFrame(rows).groupby("rule")[["inputs", "wrong"]].sum()
    print("\nwrong labels")
    print(x.assign(percent=(100 * x.wrong / x.inputs).round(3)).to_string())
