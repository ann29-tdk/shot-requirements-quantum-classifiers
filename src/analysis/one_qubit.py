import itertools, os, pickle, sys
import numpy as np

from src.simulator import core as K
from src.training import models as M

ALPHA, T, W = 0.01, 1024, 0.8
OUT = os.path.join(M.CACHE, "one")
GS = K.group_sequential_bounds(K.SEVEN)[:3]
HF = K.hoeffding_bounds(K.SEVEN)
L7 = K.looks(T, K.SEVEN)
logit = lambda p: np.log(np.clip(p, 1e-9, 1) / np.clip(1 - p, 1e-9, 1))


def features(ang, L, order):
    n = ang.shape[1]
    one = [np.concatenate([f(k * ang[:, [j]]) for k in range(1, L + 1) for f in (np.cos, np.sin)], 1) for j in range(n)]
    cols = [np.ones((len(ang), 1))]
    for r in range(1, order + 1):
        for S in itertools.combinations(range(n), r):
            A = one[S[0]]
            for j in S[1:]:
                A = (A[:, :, None] * one[j][:, None, :]).reshape(len(ang), -1)
            cols.append(A)
    return np.concatenate(cols, 1)


def ridge(A, y, lam=1e-6):
    G = A.T @ A
    G[np.diag_indices_from(G)] += lam * len(A)
    return np.linalg.solve(G, A.T @ y)


def irls(A, h, m, lam, it=25):
    b = np.zeros(A.shape[1])
    D = np.full(A.shape[1], lam)
    D[0] = 1e-9
    f = h / m
    for _ in range(it):
        p = M.sig(A @ b)
        w = np.maximum(p * (1 - p), 1e-6) * m
        g = A.T @ (m * (f - p)) - D * b
        H = (A * w[:, None]).T @ A
        H[np.diag_indices_from(H)] += D
        d = np.linalg.solve(H, g)
        b = b + np.clip(d, -5, 5)
        if np.abs(d).max() < 1e-6:
            break
    return b


def surrogates(task, circuit, seed, m, r, p):
    n, L, _ = M.CIRCUITS[circuit]
    rng = np.random.default_rng(5000 + seed)
    (X, y), (Xv, yv), (Xt, _) = M.data(task, seed)
    f = lambda A: (1 + (-K.forward(n, m.ops, m.P["c"], A)[:, 0])) / 2
    At = r["angles"]
    Atr = m.angles(X)
    q = {}
    i = rng.integers(0, len(Atr), 4000)
    J = Atr[i] + rng.normal(0, 0.2, (4000, n))
    fj = f(J)
    for o in (1, 2, 3):
        if o == 3 and L > 1 and n > 4:
            continue
        c = ridge(features(J, L, o), fj)
        q[f"order{o}"] = np.clip(features(At, L, o) @ c, 0.002, 0.998)
    k = rng.permutation(len(Atr))[:2000]
    h = rng.binomial(64, np.clip(f(Atr[k]), 0, 1))
    cut = max(len(k) // 5, 40)
    A = features(Atr[k], L, 1 if L > 1 else 2)
    best = (np.inf, None)
    for lam in (0.3, 3, 30, 300):
        b = irls(A[cut:], h[cut:], 64.0, lam)
        z = A[:cut] @ b
        ll = -(h[:cut] * -np.logaddexp(0, -z) + (64 - h[:cut]) * -np.logaddexp(0, z)).sum()
        if ll < best[0]:
            best = (ll, lam)
    q["shots64"] = np.clip(M.sig(features(At, L, 1 if L > 1 else 2) @ irls(A, h, 64.0, best[1])), 0.002, 0.998)
    build = 64 * len(k)
    from sklearn.linear_model import LogisticRegression

    q["twin"] = np.clip(LogisticRegression(C=1.0, max_iter=2000).fit(X, y).predict_proba(Xt)[:, 1], 0.002, 0.998)
    q["sharp3"] = np.clip(M.sig(3 * logit(p)), 1e-6, 1 - 1e-6)
    q["flat3"] = M.sig(logit(p) / 3)
    q["flipped"] = 1 - p
    return q, build


def job(a):
    task, circuit, seed = a
    f = os.path.join(OUT, f"{task}_{circuit}_{seed}.pkl")
    if os.path.exists(f):
        return a
    r, m = M.load(task, circuit, "one", seed)
    p = np.clip((1 + r["S"]) / 2, 1e-9, 1 - 1e-9)
    R = {"p": p, "y": r["y"], "acc": r["acc"], "nll": r["nll"]}
    R["mix"] = K.bet_shots(p, 0.5, 0, ALPHA, T)
    R["exact"] = K.bet_shots(p, p, 1.0, ALPHA, T)
    R["hedge"] = K.bet_shots(p, p, W, ALPHA, T)
    R["gs7"] = K.fixed_shots(p, *GS)
    R["hoeff7"] = K.fixed_shots(p, *HF)
    R["mix7"] = K.bet_shots(p, 0.5, 0, ALPHA, T, L7)
    R["hedge7"] = K.bet_shots(p, p, W, ALPHA, T, L7)
    q, build = surrogates(task, circuit, seed, m, r, p)
    R["q"] = q
    R["build"] = build
    for k, v in q.items():
        R["w1_" + k] = K.bet_shots(p, v, 1.0, ALPHA, T)
        R["w8_" + k] = K.bet_shots(p, v, W, ALPHA, T)
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(R, open(f + ".tmp", "wb"))
    os.replace(f + ".tmp", f)
    return a


if __name__ == "__main__":
    import multiprocessing as mp
    import pandas as pd

    J = [(t, c, s) for s in range(int(sys.argv[2])) for c in sys.argv[1].split(",") for t in M.TASKS]
    K.mixture_tables(T)
    with mp.get_context("fork").Pool(2) as P:
        for i, a in enumerate(P.imap_unordered(job, J), 1):
            print(i, "of", len(J), file=sys.stderr, flush=True)
    rules = {
        "hoeff7": "Hoeffding",
        "gs7": "group_sequential",
        "mix": "no_surrogate",
        "hedge": "hedged",
        "exact": "exact",
    }
    rows, quality = [], []
    for t, c, s in J:
        d = pickle.load(open(os.path.join(OUT, f"{t}_{c}_{s}.pkl"), "rb"))
        rows.append([t] + [d[k][:, 0].mean() for k in rules])
        for k in d["q"]:
            q = np.clip(d["q"][k], 1e-9, 1 - 1e-9)
            same = 100 * ((q > 0.5) == (d["p"] > 0.5)).mean()
            quality.append((k, K.kl(d["p"], q).mean(), same, d["w1_" + k][:, 0].mean(), d["w8_" + k][:, 0].mean()))
    table = pd.DataFrame(rows, columns=["task"] + list(rules.values()))
    print("mean shots per input over", len(table), "circuits")
    print(table.groupby("task").mean().round(2).to_string())
    print("\nmeans over all circuits")
    print(table.mean(numeric_only=True).round(2).to_string())
    table = pd.DataFrame(quality, columns="surrogate regret_nats same_label_percent shots_w1 shots_w08".split())
    print("\nsurrogates of different quality, w1 follows the surrogate alone and w08 hedges with w = 0.8")
    print(table.groupby("surrogate").mean().round(4).to_string())
