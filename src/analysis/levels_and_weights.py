import glob, os, pickle, time
import numpy as np, pandas as pd

from src.simulator import core as K
from src.training import models as M

O = os.path.join(M.CACHE, "one")


def levels():
    p = np.array([0.55, 0.6, 0.7, 0.8, 0.9])
    rows = []
    for a in (0.05, 0.01, 0.001, 0.0001):
        T = 8192 if a < 0.01 else 4096
        f = K.floor_shots(p, a)
        e = K.bet_shots(p, p, 1.0, a, T)
        h = K.bet_shots(p, p, 0.8, a, T)
        m = K.bet_shots(p, 0.5, 0, a, T)
        for i in range(len(p)):
            rows.append((a, p[i], T, f[i], e[i, 0], h[i, 0], m[i, 0], max(e[i, 3], h[i, 3], m[i, 3])))
    return pd.DataFrame(rows, columns="alpha p T floor exact hedge mix undecided".split())


def population_levels(n=2001):
    p = np.concatenate([pickle.load(open(f, "rb"))["p"] for f in sorted(glob.glob(O + "/*.pkl"))])
    k = np.concatenate(
        [np.full(len(pickle.load(open(f, "rb"))["p"]), i) for i, f in enumerate(sorted(glob.glob(O + "/*.pkl")))]
    )
    m = np.abs(p - 0.5)
    g = 0.5 * np.linspace(0, 1, n) ** 1.5
    x = np.clip(0.5 + g, 0.5 + 1e-9, 1 - 1e-9)
    rows = []
    for a in (0.1, 0.05, 0.01, 0.001, 0.0001):
        for name, o in (("mix", K.bet_shots(x, 0.5, 0, a)), ("hedge", K.bet_shots(x, x, 0.8, a))):
            for q, c in (("shots", 0), ("open", 3)):
                v = np.interp(m, g, o[:, c])
                rows.append((a, name, q, np.mean(np.bincount(k, v) / np.bincount(k))))
    return pd.DataFrame(rows, columns="alpha rule what value".split()).pivot_table(
        index="alpha", columns=["what", "rule"], values="value"
    )


def timing(reps=5):
    rows = []
    rng = np.random.default_rng(0)
    for c in ("Q4L1", "Q4L3", "Q6L2", "Q8L1"):
        n, L, _ = M.CIRCUITS[c]
        r, m = M.load("mnist49", c, "one", 0)
        cf = K.fourier_coefficients(lambda A: -K.forward(n, m.ops, m.P["c"], A)[:, 0], n, L)
        X = rng.uniform(-np.pi, np.pi, (500, n))
        t = []
        for _ in range(reps):
            a = time.perf_counter()
            K.fourier_eval(cf, X, L)
            t.append(time.perf_counter() - a)
        rows.append((c, cf.size, 1e6 * min(t) / len(X)))
    q = rng.uniform(0.5, 1, 500)
    K.bet_shots(q, q, 0.8)
    t = []
    for _ in range(reps):
        a = time.perf_counter()
        K.bet_shots(q, q, 0.8)
        t.append(time.perf_counter() - a)
    rows.append(("stopping law", 0, 1e6 * min(t) / len(q)))
    return pd.DataFrame(rows, columns="what terms microseconds".split())


def weight_job(a):
    t, c, s = a
    d = pickle.load(open(f"{O}/{t}_{c}_{s}.pkl", "rb"))
    p = d["p"]
    i = np.random.default_rng(400 + s).permutation(len(p))[:500]
    p = p[i]
    out = []
    for n in ("exact", "shots64", "sharp3"):
        q = p if n == "exact" else np.clip(d["q"][n][i], 1e-6, 1 - 1e-6)
        for w in (0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0):
            r = K.bet_shots(p, q, w, 0.01, 1024)
            out.append((t, c, s, n, w, r[:, 0].mean(), 100 * r[:, 3].mean()))
    return out


if __name__ == "__main__":
    import multiprocessing as mp

    A = levels()
    A.to_csv(os.path.join(M.CACHE, "levels.csv"), index=False)
    for k in ("exact", "hedge", "mix"):
        A[k + "/floor"] = A[k] / A["floor"]
    print("mean shots for one input whose likelier outcome has probability p, at the level alpha and the cap T")
    print(A.set_index(["alpha", "p"]).round(3).to_string())
    B = population_levels()
    B.columns = [f"{b}_{a}" for a, b in B.columns]
    B["saving"] = 100 * (1 - B.hedge_shots / B.mix_shots)
    B.to_csv(os.path.join(M.CACHE, "population_levels.csv"))
    print("\nmeans over the test inputs of 240 circuits, open is the share without an answer and saving is in percent")
    print(B.round(3).to_string())
    c = timing()
    c.to_csv(os.path.join(M.CACHE, "timing.csv"), index=False)
    print("\nrun time per input on one core")
    print(c.round(1).to_string(index=False))
    J = [(t, c, s) for s in range(5) for c in ("Q4L1", "Q8L1") for t in M.TASKS]
    K.mixture_tables(1024)
    with mp.get_context("fork").Pool(2) as P:
        H = pd.DataFrame(
            sum(P.map(weight_job, J, chunksize=1), []),
            columns="task circuit seed surrogate w shots undecided".split(),
        )
    H.to_csv(os.path.join(M.CACHE, "weight.csv"), index=False)
    print("\nmean shots against the hedge weight w")
    print(H.pivot_table(index="w", columns="surrogate", values="shots").round(2).to_string())
