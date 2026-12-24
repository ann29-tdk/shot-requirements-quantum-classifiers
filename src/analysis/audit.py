import os, pickle
import numpy as np
from scipy.stats import binom

from src.training import models as M

ALPHA, T, W, DELTA = 0.01, 1024, 0.8, 0.05
CUTS = np.r_[0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.0]


def audit(law, q, shots, m, eps, runs, rng):
    N = len(q)
    lab = q > 0.5
    r = np.abs(q - 0.5)
    true = law[:, 0] > law[:, 1]
    wrong = lab != true
    risk = np.array([(wrong & (r >= c)).mean() for c in CUTS])
    skip = np.array([(r >= c).mean() for c in CUTS])
    rest = np.array([(shots * (r < c)).mean() for c in CUTS])
    i = rng.integers(0, N, (runs, m))
    u = rng.random((runs, m))
    ans = np.where(u < law[i, 0], 1, np.where(u < law[i, 0] + law[i, 1], 0, -1))
    bad = ans != lab[i]
    ok = np.ones(runs, bool)
    pick = np.full(runs, -1)
    for j, c in enumerate(CUTS):
        M_ = (bad & (r[i] >= c)).sum(1)
        ok &= binom.cdf(M_, m, (1 - ALPHA) * eps) <= DELTA
        pick[ok] = j
    z = pick < 0
    f = lambda a, d: np.where(z, d, a[np.maximum(pick, 0)])
    return dict(risk=f(risk, 0.0), skip=f(skip, 0.0), rest=f(rest, shots.mean()), audit=shots[i].sum(1), none=z.mean())


if __name__ == "__main__":
    rng = np.random.default_rng(11)
    O = os.path.join(M.CACHE, "one")
    rows = []
    for t in ("mnist49", "fashion06", "kmnist56", "pneumonia"):
        for c in ("Q4L1", "Q4L3", "Q6L2", "Q8L1"):
            for s in range(10):
                d = pickle.load(open(f"{O}/{t}_{c}_{s}.pkl", "rb"))
                p = d["p"]
                for name in ("exact", "order3", "order2", "shots64", "order1", "twin"):
                    q = p if name == "exact" else d["q"].get(name)
                    if q is None:
                        continue
                    h = d["hedge"] if name == "exact" else d["w8_" + name]
                    for eps, m in ((0.01, 500), (0.02, 250)):
                        a = audit(h[:, 1:4], q, h[:, 0], m, eps, 1000, rng)
                        rows.append(
                            (
                                t,
                                c,
                                s,
                                name,
                                eps,
                                m,
                                h[:, 0].mean(),
                                a["skip"].mean(),
                                a["rest"].mean(),
                                a["audit"].mean(),
                                a["none"],
                                (a["risk"] > eps).mean(),
                                a["risk"].mean(),
                                a["risk"].max(),
                                ((q > 0.5) != (p > 0.5)).mean(),
                            )
                        )
    import pandas as pd

    df = pd.DataFrame(
        rows,
        columns=(
            "task circuit seed surrogate eps m per_input skip rest audit none violated risk_mean risk_max disagree"
        ).split(),
    )
    df.to_csv(os.path.join(M.CACHE, "audit.csv"), index=False)
    g = df.groupby(["eps", "surrogate"])[
        ["disagree", "per_input", "skip", "rest", "audit", "none", "violated", "risk_mean"]
    ].mean()
    print("means over the circuits, all columns but the shots are shares")
    print(g.round(4).to_string())
    print("\nlargest share of violations in any setting", df.violated.max(), "\n")
    print(
        df[(df.eps == 0.01) & df.surrogate.isin(["exact", "order2", "shots64"])]
        .groupby(["surrogate", "task"])[["per_input", "skip", "rest", "audit", "violated"]]
        .mean()
        .round(4)
        .to_string()
    )
