import glob, os, pickle
import numpy as np, pandas as pd
from scipy.stats import norm

from src.training import models as M

ALPHA, T = 0.01, 1024
SUR = ["exact", "order3", "order2", "order1", "shots64", "twin", "flat3", "sharp3", "flipped"]


def predicted(p, q):
    m = np.maximum(p, 1 - p)
    s = np.clip(np.where(p > 0.5, q, 1 - q), 1e-9, 1 - 1e-9)
    ok = s > 0.5
    m, s = m[ok], s[ok]
    g = m * np.log(2 * s) + (1 - m) * np.log(2 * (1 - s))
    sd = np.sqrt(m * (1 - m)) * np.log(s / (1 - s))
    c = np.log(1 / ALPHA) + 0.5 * np.log(2 * s)
    t = np.r_[0.5, np.arange(2, T + 1, 2.0)]
    with np.errstate(all="ignore"):
        r = sd[:, None] * np.sqrt(t)
        H = norm.cdf((c[:, None] - g[:, None] * t) / r) - np.exp(np.clip(2 * g * c / sd**2, -700, 700))[
            :, None
        ] * norm.cdf((-c[:, None] - g[:, None] * t) / r)
    H = np.where(np.isfinite(H), np.clip(H, 0, 1), 1.0)
    v = np.trapezoid(np.c_[np.ones(len(m)), H], np.r_[0, t], axis=1)
    return (v.sum() + T * (~ok).sum()) / len(p)


def job(f):
    d = pickle.load(open(f, "rb"))
    p = d["p"]
    t, c, s = os.path.basename(f)[:-4].rsplit("_", 2)
    out = []
    for n in SUR:
        if n != "exact" and n not in d["q"]:
            continue
        q = p if n == "exact" else d["q"][n]
        out.append((t, c, int(s), n, (d["exact"] if n == "exact" else d["w1_" + n])[:, 0].mean(), predicted(p, q)))
    return out


if __name__ == "__main__":
    import multiprocessing as mp

    with mp.get_context("fork").Pool(2) as P:
        R = pd.DataFrame(
            sum(P.map(job, sorted(glob.glob(os.path.join(M.CACHE, "one", "*.pkl"))), chunksize=4), []),
            columns="task circuit seed surrogate exact predicted".split(),
        )
    R.to_csv(os.path.join(M.CACHE, "predict.csv"), index=False)
    r = R.predicted / R.exact
    print(len(R), "pairs of a circuit and a surrogate")
    print("predicted over exact shots: smallest %.3f, largest %.3f, mean %.3f" % (r.min(), r.max(), r.mean()))
    print("\nmean shots per input")
    print(R.groupby("surrogate")[["exact", "predicted"]].mean().round(2).to_string())
    print("\nsmallest and largest ratio")
    print(R.assign(r=r).groupby("surrogate").r.agg(["min", "max"]).round(3).to_string())
