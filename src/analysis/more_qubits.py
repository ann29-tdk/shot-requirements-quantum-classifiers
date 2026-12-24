import os
from math import comb
import numpy as np, pandas as pd

from src.simulator import core as K
from src.training import models as M
from src.analysis.one_qubit import features, ridge

ALPHA, T, W = 0.01, 1024, 0.8


def job(a):
    t, c, s = a
    r, m = M.load(t, c, "one", s)
    n, L, _ = M.CIRCUITS[c]
    rng = np.random.default_rng(6000 + s)
    (X, y), _, _ = M.data(t, s)
    i = rng.permutation(len(r["S"]))[:600]
    p = np.clip((1 + r["S"][i]) / 2, 1e-6, 1 - 1e-6)
    At = r["angles"][i]
    Atr = m.angles(X)
    N = 6000 if n < M.WIDE else 20000
    k = rng.integers(0, len(Atr), N)
    J = Atr[k] + rng.normal(0, 0.2, (N, n))
    z = K.forward(n, m.ops, m.P["c"], J)[:, 0] if n < M.WIDE else K.ring_forward(n, 3, m.P["c"], J)
    f = (1 - z) / 2
    base = K.bet_shots(p, p, W, ALPHA, T)
    mix = K.bet_shots(p, 0.5, 0, ALPHA, T)
    out = [(t, c, n, s, 0, 0, np.nan, np.nan, mix[:, 0].mean()), (t, c, n, s, -1, 3**n, 0.0, 1.0, base[:, 0].mean())]
    for o in (1, 2, 3):
        cf = ridge(features(J, L, o), f, 1e-6)
        q = np.clip(features(At, L, o) @ cf, 0.002, 0.998)
        h = K.bet_shots(p, q, W, ALPHA, T)
        out.append(
            (
                t,
                c,
                n,
                s,
                o,
                sum(comb(n, j) * 2**j for j in range(o + 1)),
                K.kl(p, q).mean(),
                ((q > 0.5) == (p > 0.5)).mean(),
                h[:, 0].mean(),
            )
        )
    return out


if __name__ == "__main__":
    import multiprocessing as mp

    J = [
        (t, c, s)
        for t in ("mnist49", "pneumonia", "kmnist56")
        for c in ("Q4L1", "Q8L1", "Q10L1", "Q12L1", "Q16L1")
        for s in range(3)
    ]
    K.mixture_tables(T)
    with mp.get_context("fork").Pool(2) as P:
        d = pd.DataFrame(
            sum(P.map(job, J, chunksize=1), []), columns="task circuit n seed order terms regret agree shots".split()
        )
    d.to_csv(os.path.join(M.CACHE, "scale.csv"), index=False)
    print("order -1 is the exact surrogate, 0 the bet without one, 1 to 3 products of at most that many angles")
    print(d.groupby(["n", "order"])[["terms", "regret", "agree", "shots"]].mean().round(4).to_string())
