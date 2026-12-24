import os, pickle
import numpy as np, pandas as pd

from src.simulator import core as K
from src.training import models as M
from src.analysis.audit import CUTS, DELTA
from scipy.stats import binom

ALPHA, W = 0.01, 0.8
O = os.path.join(M.CACHE, "one")


def cap_job(a):
    t, c, s = a
    p = pickle.load(open(f"{O}/{t}_{c}_{s}.pkl", "rb"))["p"]
    m = np.abs(p - 0.5)
    out = []
    for T in (64, 128, 256, 512, 1024, 2048, 4096):
        x = K.bet_shots(p, 0.5, 0, ALPHA, T)
        h = K.bet_shots(p, p, W, ALPHA, T)
        go = h[:, 3] < 0.5
        out.append(
            (
                t,
                c,
                s,
                T,
                x[:, 0].mean(),
                x[:, 3].mean(),
                h[:, 0].mean(),
                h[:, 3].mean(),
                (h[:, 0] * go).mean(),
                (np.where(go, h[:, 3], 1)).mean(),
                (~go).mean(),
                (m < 0.05).mean() / 0.05,
                m[~go].max() if (~go).any() else 0.0,
            )
        )
    return out


def policy_job(a):
    t, c, s = a
    d = pickle.load(open(f"{O}/{t}_{c}_{s}.pkl", "rb"))
    p = d["p"]
    T = 1024
    rng = np.random.default_rng(900 + s)
    out = []
    for name in ("exact", "order2", "shots64"):
        q = p if name == "exact" else np.clip(d["q"][name], 1e-6, 1 - 1e-6)
        h = d["hedge"] if name == "exact" else d["w8_" + name]
        go = K.bet_shots(q, q, W, ALPHA, T)[:, 3] < 0.5
        true = p > 0.5
        lab = q > 0.5
        r = np.abs(q - 0.5)
        A = (d["mix"][:, 0].mean(), 1 - d["mix"][:, 3].mean())
        B = (h[:, 0].mean(), 1 - h[:, 3].mean())
        C = ((h[:, 0] * go).mean(), ((1 - h[:, 3]) * go).mean())
        m, eps, runs = 500, 0.01, 400
        N = len(p)
        i = rng.integers(0, N, (runs, m))
        u = rng.random((runs, m))
        law = h[:, 1:4]
        ans = np.where(u < law[i, 0], 1, np.where(u < law[i, 0] + law[i, 1], 0, -1))
        bad = ans != lab[i]
        ok = np.ones(runs, bool)
        pick = np.full(runs, -1)
        for j, cu in enumerate(CUTS):
            ok &= binom.cdf((bad & (r[i] >= cu)).sum(1), m, (1 - ALPHA) * eps) <= DELTA
            pick[ok] = j
        sh = np.array([(h[:, 0] * go * (r < cu)).mean() for cu in CUTS] + [C[0]])
        la = np.array([(np.where(r >= cu, 1.0, (1 - h[:, 3]) * go)).mean() for cu in CUTS] + [C[1]])
        sk = np.array([(r >= cu).mean() for cu in CUTS] + [0.0])
        ri = np.array([((lab != true) & (r >= cu)).mean() for cu in CUTS] + [0.0])
        out.append(
            (
                t,
                c,
                s,
                name,
                *A,
                *B,
                *C,
                sh[pick].mean(),
                la[pick].mean(),
                sk[pick].mean(),
                h[i, 0].sum(1).mean(),
                (ri[pick] > eps).mean(),
                d["gs7"][:, 0].mean(),
                1 - d["gs7"][:, 3].mean(),
                d["hoeff7"][:, 0].mean(),
            )
        )
    return out


if __name__ == "__main__":
    import multiprocessing as mp

    J = [(t, c, s) for s in range(10) for c in ("Q4L1", "Q8L1") for t in M.TASKS]
    J2 = [
        (t, c, s)
        for s in range(10)
        for c in ("Q4L1", "Q4L3", "Q6L2", "Q8L1")
        for t in ("mnist49", "fashion06", "kmnist56", "pneumonia")
    ]
    for T in (64, 128, 256, 512, 1024, 2048, 4096):
        K.mixture_tables(T)
    with mp.get_context("fork").Pool(2) as P:
        a = pd.DataFrame(
            sum(P.map(cap_job, J, chunksize=2), []),
            columns="task circuit seed T mix mix_un hedge hedge_un refuse refuse_un refused f0 mstar".split(),
        )
        a.to_csv(os.path.join(M.CACHE, "cap.csv"), index=False)
        b = pd.DataFrame(
            sum(P.map(policy_job, J2, chunksize=2), []),
            columns=(
                "task circuit seed surrogate A A_lab B B_lab C C_lab D D_lab " "skip audit violated gs7 gs7_lab hoeff7"
            ).split(),
        )
        b.to_csv(os.path.join(M.CACHE, "policy.csv"), index=False)
    print("means against the cap T, un is the share without an answer")
    print(
        a.groupby("T")[["mix", "hedge", "refuse", "mix_un", "hedge_un", "refuse_un", "refused", "mstar"]]
        .mean()
        .round(4)
        .to_string()
    )
    C = np.log(1 / ALPHA) + np.log(1 / W)
    g = a.groupby(["task", "T"])[["hedge", "refuse", "f0"]].mean().reset_index()
    print("\nslope of the mean shots against the square root of the cap")
    for t, x in g.groupby("task"):
        r = np.sqrt(x["T"].values)
        k = x["T"].values >= 256
        print(
            t,
            "measured %.3f, predicted %.3f, with refusal measured %.3f, predicted %.3f"
            % (
                np.polyfit(r[k], x["hedge"].values[k], 1)[0],
                x["f0"].iloc[0] * np.sqrt(2 * C),
                np.polyfit(r[k], x["refuse"].values[k], 1)[0],
                x["f0"].iloc[0] * np.sqrt(C / 2),
            ),
        )
    print("\npolicies A without surrogate, B stakes, C stakes and refusal, D stakes, refusal and audit")
    print("lab is the share of inputs with a label")
    print(b.groupby("surrogate")[b.columns[4:]].mean().round(4).to_string())
    print("\nthe exact surrogate on each task")
    print(b[b.surrogate == "exact"].groupby("task")[b.columns[4:]].mean().round(3).to_string())
