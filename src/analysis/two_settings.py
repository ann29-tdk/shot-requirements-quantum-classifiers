import os, pickle, sys
import numpy as np, pandas as pd

from src.simulator import core as K
from src.training import models as M

ALPHA, T, W, R, NMAX, PMIN = 0.01, 1024, 0.8, 400, 200, 0.05
OUT = os.path.join(M.CACHE, "settings")
RULES = ("none", "learned", "stakes", "design", "sharp3")


class TwoSettings:
    def __init__(s, circuit, seed):
        s.n, s.L, dep = M.CIRCUITS[circuit]
        s.ops, s.k = K.circuit(s.n, s.L, dep)
        s.opx = np.concatenate([s.ops, np.array([(K.RY, q, s.k + q) for q in range(s.n)], np.int32)])
        r = np.random.default_rng(2000 + seed)
        s.P = {
            "W": r.normal(0, 0.3 / np.sqrt(M.D_IN * s.L), (s.n, M.D_IN)),
            "b": np.zeros(s.n),
            "c": r.uniform(-np.pi, np.pi, s.k),
            "v": r.normal(0, 1, (2, s.n)) / s.n,
        }

    def parx(s):
        return np.r_[s.P["c"], np.full(s.n, -np.pi / 2)]

    def angles(s, X):
        return np.pi * np.tanh(X @ s.P["W"].T + s.P["b"])

    def weights(s):
        return 0.5 * s.P["v"] / np.abs(s.P["v"]).sum(1, keepdims=True)

    def means(s, ang):
        return K.forward(s.n, s.ops, s.P["c"], ang), K.forward(s.n, s.opx, s.parx(), ang)

    def mean_score(s, X):
        z, x = s.means(s.angles(X))
        w = s.weights()
        return z @ w[0] + x @ w[1]

    def loss(s, X, y):
        p = np.clip((1 + s.mean_score(X)) / 2, 1e-6, 1 - 1e-6)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def grad(s, X, y):
        th = np.tanh(X @ s.P["W"].T + s.P["b"])
        ang, m, n, w = np.pi * th, len(y), s.n, s.weights()
        z, x = s.means(ang)
        p = np.clip((1 + z @ w[0] + x @ w[1]) / 2, 1e-6, 1 - 1e-6)
        dS = 0.5 * (p - y) / (p * (1 - p)) / m
        c1, a1 = K.grad(n, s.ops, s.P["c"], ang, dS[:, None] * w[0])
        c2, a2 = K.grad(n, s.opx, s.parx(), ang, dS[:, None] * w[1])
        du = (a1 + a2) * np.pi * (1 - th**2)
        gw = np.stack([dS @ z, dS @ x])
        v = s.P["v"]
        a = np.abs(v).sum(1, keepdims=True)
        gv = 0.5 * (gw / a - np.sign(v) * (gw * v).sum(1, keepdims=True) / a**2)
        return {"W": du.T @ X, "b": du.sum(0), "c": c1 + c2[: s.k], "v": gv}


def train(task, circuit, seed, steps=1500, batch=64, lr=0.01):
    (X, y), (Xv, yv), (Xt, yt) = M.data(task, seed)
    m = TwoSettings(circuit, seed)
    r = np.random.default_rng(3000 + seed)
    A = {k: np.zeros_like(v) for k, v in m.P.items()}
    B = {k: np.zeros_like(v) for k, v in m.P.items()}
    best, keep, order, pos = np.inf, None, r.permutation(len(y)), 0
    for t in range(1, steps + 1):
        if pos + batch > len(y):
            order, pos = r.permutation(len(y)), 0
        i = order[pos : pos + batch]
        pos += batch
        g = m.grad(X[i], y[i])
        a = lr * (1.0 if t < steps * 2 // 3 else 0.3)
        for k in m.P:
            A[k] = 0.9 * A[k] + 0.1 * g[k]
            B[k] = 0.999 * B[k] + 0.001 * g[k] ** 2
            m.P[k] = m.P[k] - a * (A[k] / (1 - 0.9**t)) / (np.sqrt(B[k] / (1 - 0.999**t)) + 1e-8)
        if t % 50 == 0:
            l = m.loss(Xv[:600], yv[:600])
            if l < best:
                best, keep = l, {k: v.copy() for k, v in m.P.items()}
    m.P = keep
    return m, Xt, yt


def shot(law, val, mu, psi):
    pr = np.concatenate([psi[l] * law[l] for l in (0, 1)])
    s = np.concatenate([sum(mu) + (val[l] - mu[l]) / psi[l] for l in (0, 1)])
    return pr, s


def best_design(law, val, eps=1e-9):
    P = [(1 - eps) * p + eps / len(p) for p in law]
    a = np.array([-v.min() for v in val])
    A = a.sum()
    t = [(v + a[l]) / A for l, v in enumerate(val)]
    J = [np.stack([(l == 0) - t[l], (l == 1) - t[l]]) for l in (0, 1)]

    def value(x):
        if min(x) <= 0 or sum(x) > 1:
            return -np.inf, None
        f = [x[l] + (1 - sum(x)) * t[l] for l in (0, 1)]
        g = np.array([P[l] @ np.log(f[l]) for l in (0, 1)])
        return np.logaddexp(*g), (f, g)

    x = np.array([0.4995, 0.4995])
    v, (f, g) = value(x)
    for _ in range(200):
        psi = np.exp(g - np.logaddexp(*g))
        D, H = np.zeros(2), np.zeros((2, 2))
        for l in (0, 1):
            d = J[l] @ (P[l] / f[l])
            D += psi[l] * d
            H += psi[l] * (np.outer(d, d) - (J[l] * (P[l] / f[l] ** 2)) @ J[l].T)
        H -= np.outer(D, D)
        h = 1 / np.sqrt(-np.diag(H))
        step = -h * np.linalg.solve(H * np.outer(h, h) - 1e-12 * np.eye(2), h * D)
        r = 1.0
        while r > 1e-14:
            u = np.maximum(x + r * step, np.maximum(0.05 * x, 1e-100))
            if sum(u) <= 1 - 0.05 * (1 - sum(x)):
                w, y = value(u)
                if w > v + 1e-4 * max(D @ (u - x), 0):
                    break
            r *= 0.5
        else:
            break
        gain = w - v
        x, v, (f, g) = u, w, y
        if gain < 1e-14:
            break
    lam = (1 - sum(x)) / A
    return v, lam, x + lam * a, np.exp(g - np.logaddexp(*g))


def floor_rate(law, val):
    mean = [float(law[l] @ val[l]) for l in (0, 1)]
    mu = sum(mean)
    if mu < 0:
        val, mean, mu = [-v for v in val], [-m for m in mean], -mu
    X, Y = [], []
    for l in (0, 1):
        lo = val[l].min()
        x = np.linspace(mean[l], max(lo, mean[l] - mu), 60)[1:]
        x = x[x > lo + 1e-9]
        y = [K.kinf(law[l], val[l] - t, lo - t, val[l].max() - t)[0] for t in x]
        X.append(np.r_[0.0, mean[l] - x])
        Y.append(np.r_[0.0, y])
    f = lambda k: sum(np.interp(k, Y[l], X[l]) for l in (0, 1))
    a, b = 0.0, max(Y[0][-1], Y[1][-1])
    if f(b) < mu:
        return np.nan
    for _ in range(60):
        c = 0.5 * (a + b)
        a, b = (c, b) if f(c) < mu else (a, c)
    return b


def laws(m, X):
    n, w = m.n, m.weights()
    ang = m.angles(X)
    z = 1.0 - 2.0 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
    P = [K.forward(n, o, p, ang, probs=True)[1] for o, p in ((m.ops, m.P["c"]), (m.opx, m.parx()))]
    P = [np.maximum(p, 0) / np.maximum(p, 0).sum(1, keepdims=True) for p in P]
    return P, [z @ w[0], z @ w[1]]


def read(m, X, seeds, runs=R, rules=RULES):
    P, val = laws(m, X)
    out = {k: np.empty((len(X), 6)) for k in RULES}
    info = np.empty((len(X), 4))
    for j in range(len(X)):
        law = [P[l][j] for l in (0, 1)]
        mu = [float(law[l] @ val[l]) for l in (0, 1)]
        sd = [np.sqrt(max(law[l] @ val[l] ** 2 - mu[l] ** 2, 0)) for l in (0, 1)]
        side = 1.0 if sum(mu) > 0 else -1.0
        info[j] = sum(mu), best_design(law, [side * v for v in val])[0], sd[0], sd[1]
        run = lambda *x, **k: K.settings_shots(law, val, *x, alpha=ALPHA, T=T, R=runs, seed=int(seeds[j]), **k)

        def stake():
            pr, s = shot(law, val, [0.0, 0.0], [0.5, 0.5])
            lam = K.kinf(pr, s, s.min(), s.max())[1]
            return run(0.5, [0.0, 0.0], lam, W)

        def design(q):
            sg = 1.0 if q[0] @ val[0] + q[1] @ val[1] > 0 else -1.0
            _, lam, nu, psi = best_design(q, [sg * v for v in val])
            psi = np.clip(psi, PMIN, 1 - PMIN)
            return run(psi[0], (psi - nu) / (sg * lam), sg * lam, W, learn=1)

        cube = [x**3 / (x**3).sum() for x in law]
        do = {
            "none": lambda: run(0.5),
            "learned": lambda: run(0.0, learn=1),
            "stakes": stake,
            "design": lambda: design(law),
            "sharp3": lambda: design(cube),
        }
        for k in rules:
            out[k][j] = do[k]()
    return info, out


def wrong(info, o):
    return np.where(info[:, 0] > 0, o[:, 2], o[:, 1])


def job(a):
    task, circuit, seed = a
    f = os.path.join(OUT, f"{task}_{circuit}_{seed}.pkl")
    if os.path.exists(f):
        return a
    m, Xt, yt = train(task, circuit, seed)
    acc = float(((m.mean_score(Xt) > 0) == yt).mean())
    i = np.random.default_rng(9000 + seed).permutation(len(yt))[:NMAX]
    info, out = read(m, Xt[i], 1000 * seed + np.arange(len(i)))
    level = {}
    for k in RULES:
        j = int(wrong(info, out[k]).argmax())
        x, o = read(m, Xt[i[[j]]], [7_000_000 + 1000 * seed + j], 10000, (k,))
        level[k] = float(wrong(x, o[k])[0])
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(dict(acc=acc, info=info, out=out, level=level, w=m.weights(), P=m.P), open(f + ".tmp", "wb"))
    os.replace(f + ".tmp", f)
    return a


if __name__ == "__main__":
    import multiprocessing as mp

    J = [(t, c, s) for s in range(5) for c in ("Q4L3", "Q8L1") for t in M.TASKS]
    with mp.get_context("fork").Pool(2) as P:
        for i, a in enumerate(P.imap_unordered(job, J), 1):
            print(i, "of", len(J), file=sys.stderr, flush=True)
    rows = []
    for a in J:
        d = pickle.load(open(os.path.join(OUT, "%s_%s_%d.pkl" % a), "rb"))
        x, o = d["info"], d["out"]
        r = dict(task=a[0], circuit=a[1], seed=a[2], accuracy=100 * d["acc"])
        fl = K.certificate_nats(ALPHA) / x[:, 1]
        r["floor"] = np.minimum(fl, T).mean()
        r["spread"] = np.median(x[:, 2:].max(1) / x[:, 2:].min(1))
        ok = o["design"][:, 3] == 0
        for k in o:
            r[k], r[k + "_open"], r[k + "_wrong"] = o[k][:, 0].mean(), 100 * o[k][:, 3].mean(), 100 * d["level"][k]
            r[k + "_ratio"] = np.median(o[k][ok, 0] / fl[ok])
        rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(M.CACHE, "settings.csv"), index=False)
    print("means over the circuits, open and wrong in percent, ratio is shots over the floor")
    print(d.groupby("circuit").mean(numeric_only=True).drop(columns="seed").round(3).T.to_string())
    print("\nmeans over all", len(d), "circuits")
    print(d.drop(columns="seed").mean(numeric_only=True).round(3).to_string())
    print("\nlargest probability of a wrong answer in percent")
    print(d[[k + "_wrong" for k in RULES]].max().round(3).to_string())
