import os, pickle, sys
import numpy as np, pandas as pd

from src.simulator import core as K
from src.training import models as M
from src.analysis.one_qubit import features, ridge

ALPHA, T, W, R, NMAX = 0.01, 1024, 0.8, 1000, 400
SETS = {
    "mnist": ("mnist", (3, 5, 8, 9)),
    "fashion": ("fashion-mnist", (0, 2, 4, 6)),
    "kmnist": ("kmnist", (5, 6, 7, 8)),
}
OUT = os.path.join(M.CACHE, "four")


def data(task, seed):
    d, lab = SETS[task]
    g = lambda n: M._idx(os.path.join(M.DATA, d, n))
    rng = np.random.default_rng(1000 + seed)

    def part(X, y):
        k = np.isin(y, lab)
        return X[k].reshape(-1, 784) / 255.0, np.searchsorted(lab, y[k])

    X, y = part(g("train-images-idx3-ubyte"), g("train-labels-idx1-ubyte"))
    Xt, yt = part(g("t10k-images-idx3-ubyte"), g("t10k-labels-idx1-ubyte"))
    i = rng.permutation(len(y))
    k = round(0.1 * len(y))
    Xv, yv, X, y = X[i[:k]], y[i[:k]], X[i[k:]], y[i[k:]]
    mu = X.mean(0)
    A = X - mu
    _, V = np.linalg.eigh(A.T @ A)
    V = V[:, ::-1][:, : M.D_IN]
    sd = (A @ V).std(0)
    f = lambda Z: (Z - mu) @ V / sd
    return (f(X), y), (f(Xv), yv), (f(Xt), yt)


class Four:
    def __init__(s, circuit, seed):
        s.n, s.L, dep = M.CIRCUITS[circuit]
        s.ops, k = K.circuit(s.n, s.L, dep)
        r = np.random.default_rng(2000 + seed)
        s.P = {
            "W": r.normal(0, 0.3 / np.sqrt(M.D_IN * s.L), (s.n, M.D_IN)),
            "b": np.zeros(s.n),
            "c": r.uniform(-np.pi, np.pi, k),
        }

    def angles(s, X):
        return np.pi * np.tanh(X @ s.P["W"].T + s.P["b"])

    def law(s, ang):
        pr = K.forward(s.n, s.ops, s.P["c"], ang, probs=True)[1]
        return pr.reshape(len(ang), -1, 4).sum(1)

    def loss(s, X, y):
        return -np.log(np.maximum(s.law(s.angles(X))[np.arange(len(y)), y], 1e-6)).mean()

    def grad(s, X, y):
        th = np.tanh(X @ s.P["W"].T + s.P["b"])
        ang, m = np.pi * th, len(y)
        py = np.maximum(s.law(ang)[np.arange(m), y], 1e-6)
        diag = np.where((np.arange(2**s.n)[None, :] & 3) == y[:, None], -1.0 / (m * py[:, None]), 0.0)
        dc, da = K.grad_diag(s.n, s.ops, s.P["c"], ang, diag)
        du = da * np.pi * (1 - th**2)
        return {"W": du.T @ X, "b": du.sum(0), "c": dc}


def train(task, circuit, seed, steps=1500, batch=64, lr=0.01):
    (X, y), (Xv, yv), (Xt, yt) = data(task, seed)
    m = Four(circuit, seed)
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
    return m, (X, Xt, yt)


def pair_rate(p):
    s = np.sort(p, 1)[:, ::-1]
    r = s[:, 0] / (s[:, 0] + s[:, 1])
    return (s[:, 0] + s[:, 1]) * K.kl(r, 0.5)


def job(a):
    task, circuit, seed = a
    f = os.path.join(OUT, f"{task}_{circuit}_{seed}.pkl")
    if os.path.exists(f):
        return a
    m, (X, Xt, yt) = train(task, circuit, seed)
    n, L = m.n, m.L
    p_all = m.law(m.angles(Xt))
    rng = np.random.default_rng(8000 + seed)
    i = rng.permutation(len(yt))[:NMAX]
    p = np.clip(p_all[i], 1e-9, 1)
    p /= p.sum(1, keepdims=True)
    At, Atr = m.angles(Xt[i]), m.angles(X)
    J = Atr[rng.integers(0, len(Atr), 4000)] + rng.normal(0, 0.2, (4000, n))
    F, G = features(J, L, 2), features(At, L, 2)
    q2 = np.clip(G @ ridge(F, m.law(J)), 0.002, 1)
    q3 = np.clip(p, 1e-6, 1) ** 3
    Q = {"exact": p, "order2": q2 / q2.sum(1, keepdims=True), "sharp3": q3 / q3.sum(1, keepdims=True)}
    run = lambda q, w: np.array(
        [K.multi_shots(p[j], None if q is None else q[j], w, 1, ALPHA, T, R, 1000 * seed + j) for j in range(len(p))]
    )
    D = {"none": run(None, 0.0), "exact1": run(p, 1.0)}
    for k, q in Q.items():
        D[k + "8"] = run(q, W)
    h = np.stack([rng.multinomial(T, x / x.sum(), 400) for x in p])
    maj = h.argmax(2)
    D["fixed_wrong"] = (maj != p.argmax(1)[:, None]).mean(1)
    acc = float((p_all.argmax(1) == yt).mean())
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(dict(p=p, y=yt[i], acc=acc, Q=Q, D=D, P=m.P), open(f + ".tmp", "wb"))
    os.replace(f + ".tmp", f)
    return a


if __name__ == "__main__":
    import multiprocessing as mp

    J = [(t, c, s) for s in range(5) for c in ("Q4L1", "Q4L3", "Q8L1") for t in SETS]
    K.mixture_tables(T)
    with mp.get_context("fork").Pool(2) as P:
        for i, a in enumerate(P.imap_unordered(job, J), 1):
            print(i, "of", len(J), file=sys.stderr, flush=True)
    rows = []
    for a in J:
        d = pickle.load(open(os.path.join(OUT, "%s_%s_%d.pkl" % a), "rb"))
        p, D = d["p"], d["D"]
        fl = K.certificate_nats(ALPHA) / pair_rate(p)
        r = dict(task=a[0], circuit=a[1], seed=a[2], accuracy=100 * d["acc"], floor=np.minimum(fl, T).mean())
        r["agree"] = 100 * (d["Q"]["order2"].argmax(1) == p.argmax(1)).mean()
        r["fixed_wrong"] = 100 * D["fixed_wrong"].mean()
        for k in ("none", "exact1", "exact8", "order28", "sharp38"):
            r[k], r[k + "_open"], r[k + "_wrong"] = D[k][:, 0].mean(), 100 * D[k][:, 3].mean(), 100 * D[k][:, 2].mean()
            r[k + "_worst"] = 100 * D[k][:, 2].max()
        rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(M.CACHE, "four.csv"), index=False)
    print("means over 15 circuits per task, open, wrong and worst in percent")
    print(d.groupby("task").mean(numeric_only=True).drop(columns="seed").round(2).T.to_string())
    print("shots saved by the hedged exact surrogate %.1f%%" % (100 * (1 - d.exact8.mean() / d.none.mean())))
    top = []
    for a in J:
        d = pickle.load(open(os.path.join(OUT, "%s_%s_%d.pkl" % a), "rb"))
        for k, (q, w) in dict(
            none=("exact", 0.0),
            exact1=("exact", 1.0),
            exact8=("exact", W),
            order28=("order2", W),
            sharp38=("sharp3", W),
        ).items():
            for j in np.argsort(-d["D"][k][:, 2])[:3]:
                top.append((d["D"][k][j, 2], k, d["p"][j], d["Q"][q][j], w))
    top = sorted(top, key=lambda x: -x[0])[:40]
    again = [K.multi_shots(p, q, w, 1, ALPHA, T, 40000, 5_000_000 + i)[2] for i, (_, _, p, q, w) in enumerate(top)]
    x = pd.DataFrame(dict(rule=[x[1] for x in top], first=[x[0] for x in top], again=again))
    x.to_csv(os.path.join(M.CACHE, "four_level.csv"), index=False)
    print(
        "largest share of wrong answers for one input: %.4f in 1,000 runs, %.4f in 40,000 new runs"
        % (x["first"].max(), x.again.max())
    )
    rows = []
    for k in (2, 3, 4, 6, 8, 12, 16):
        p = np.r_[0.5, 0.3, np.full(k - 2, 0.2 / max(k - 2, 1))]
        p /= p.sum()
        o = {
            n: K.multi_shots(p, p, w, 1, ALPHA, T, 40000, k)[:4]
            for n, w in (("none", 0.0), ("hedged", W), ("exact", 1.0))
        }
        rate = pair_rate(p[None])[0]
        rows.append(
            dict(
                classes=k,
                floor=K.certificate_nats(ALPHA) / rate,
                **{n: o[n][0] for n in o},
                rate=rate,
                open=o["none"][3],
            )
        )
    d = pd.DataFrame(rows)
    d["saved"] = 100 * (1 - d.hedged / d.none)
    d.to_csv(os.path.join(M.CACHE, "classes.csv"), index=False)
    print("\nshots against the number of classes for an input with two leading classes")
    print(d.round(3).to_string(index=False))
