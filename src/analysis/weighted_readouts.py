import os, pickle, sys
import numpy as np, pandas as pd

from src.simulator import core as K
from src.training import models as M

ALPHA, T, W, NMAX, REP = 0.01, 1024, 0.8, 200, 400
OUT = os.path.join(M.CACHE, "heads")


def ece(p, y, bins=10):
    c = np.maximum(p, 1 - p)
    ok = (p > 0.5) == (y > 0.5)
    k = np.minimum(((c - 0.5) * 2 * bins).astype(int), bins - 1)
    return float(
        sum(abs(ok[k == b].mean() - c[k == b].mean()) * (k == b).mean() for b in range(bins) if (k == b).any())
    )


def job(a):
    task, circuit, readout, seed = a
    f = os.path.join(OUT, f"{task}_{circuit}_{readout}_{seed}.pkl")
    if os.path.exists(f):
        return a
    r, m = M.load(task, circuit, readout, seed)
    rng = np.random.default_rng(8000 + seed)
    i = rng.permutation(len(r["S"]))[:NMAX]
    s = m.scores()
    lo, hi = s.min(), s.max()
    _, P = K.forward(m.n, m.ops, m.P["c"], r["angles"][i], probs=True)
    P = np.maximum(P, 0)
    P /= P.sum(1, keepdims=True)
    mu = P @ s
    m2 = P @ s**2
    Z = np.empty((len(i), 14))
    for k in range(len(i)):
        v, lam, sg = K.kinf(P[k], s, lo, hi)
        b = -lo if mu[k] > 0 else hi
        q = np.clip(mu[k] / m2[k], -0.999 / hi, 0.999 / -lo)
        g = K.growth(P[k], s, q)
        o1 = K.score_mc(P[k], s, lo, hi, 0.0, 0.0, ALPHA, T, REP, seed=10 * k + 1)
        o2 = K.score_mc(P[k], s, lo, hi, q, W, ALPHA, T, REP, seed=10 * k + 2)
        o3 = K.score_mc(P[k], s, lo, hi, q, 1.0, ALPHA, T, REP, seed=10 * k + 3)
        Z[k] = [
            v,
            lam,
            q,
            g,
            mu[k],
            m2[k],
            b,
            o1[0],
            o1[3],
            o2[0],
            o2[3],
            o3[0],
            o3[3],
            o2[2] if mu[k] > 0 else o2[1],
        ]
    R = dict(
        Z=Z,
        prob=r["prob"][i],
        y=r["y"][i],
        acc=r["acc"],
        nll=r["nll"],
        ece=ece(r["prob"], r["y"]),
        scale=float(np.abs(m.P["v"][1:]).sum()) if "v" in m.P else 1.0,
    )
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(R, open(f + ".tmp", "wb"))
    os.replace(f + ".tmp", f)
    return a


def read_again(names, runs=40000, top=40):
    rows = []
    for a in names:
        Z = pickle.load(open(os.path.join(OUT, "%s_%s_%s_%d.pkl" % a), "rb"))["Z"]
        rows += [(Z[k, 13], a, k) for k in np.argsort(-Z[:, 13])[:3]]
    out = []
    for j, (first, a, k) in enumerate(sorted(rows, key=lambda x: -x[0])[:top]):
        r, m = M.load(*a)
        i = np.random.default_rng(8000 + a[3]).permutation(len(r["S"]))[:NMAX][k]
        s = m.scores()
        lo, hi = s.min(), s.max()
        P = np.maximum(K.forward(m.n, m.ops, m.P["c"], r["angles"][[i]], probs=True)[1][0], 0)
        P /= P.sum()
        mu = P @ s
        q = np.clip(mu / (P @ s**2), -0.999 / hi, 0.999 / -lo)
        o = K.score_mc(P, s, lo, hi, q, W, ALPHA, T, runs, seed=5_000_000 + j)
        out.append(dict(zip(("task", "circuit", "readout", "seed"), a), first=first, again=o[2] if mu > 0 else o[1]))
    return pd.DataFrame(out)


if __name__ == "__main__":
    import multiprocessing as mp

    J = [
        (t, c, ro, s)
        for s in range(int(sys.argv[2]))
        for c in sys.argv[1].split(",")
        for t in M.TASKS
        for ro in ("one", "unit", "free")
    ]
    with mp.get_context("fork").Pool(2) as P:
        for i, a in enumerate(P.imap_unordered(job, J), 1):
            print(i, "of", len(J), file=sys.stderr, flush=True)
    rows = []
    for t, c, ro, s in J:
        d = pickle.load(open(os.path.join(OUT, f"{t}_{c}_{ro}_{s}.pkl"), "rb"))
        rows.append(
            (ro, 100 * d["acc"], d["nll"], d["scale"], d["Z"][:, 0].mean(), d["Z"][:, 7].mean(), d["Z"][:, 9].mean())
        )
    table = pd.DataFrame(
        rows, columns="readout accuracy log_loss sum_abs_weights information no_surrogate hedged".split()
    )
    print(len(table), "models")
    print(table.groupby("readout").mean().round(4).to_string())
    d = read_again(J)
    d.to_csv(os.path.join(M.CACHE, "heads_level.csv"), index=False)
    print(
        "worst inputs, share of wrong answers in 400 and in 40,000 runs: %.4f %.4f" % (d["first"].max(), d.again.max())
    )
