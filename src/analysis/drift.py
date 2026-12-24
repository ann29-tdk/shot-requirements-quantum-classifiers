import os
import numpy as np, pandas as pd
from scipy.stats import binom

from src.simulator import core as K
from src.training import models as M
from src.analysis.audit import CUTS

ALPHA, T, W, DELTA, EPS, MA = 0.01, 1024, 0.8, 0.05, 0.01, 500
N, T0, PSI, THETA, STEP, CMIN, REP, G = 20000, 10000, 0.1, 2.0, 0.05, 0.1, 100, 40
MOVE = (0.0, 0.1, 0.2, 0.4)
KAP = (1 - ALPHA) * PSI * (1 - np.exp(-THETA))
N0 = (np.log(1 / DELTA) / KAP + 1) / EPS


def readings(p, q):
    lab = q > 0.5
    o = K.bet_shots(p, q, W, ALPHA, T)
    same = np.where(lab, o[:, 1], o[:, 2])
    return ((p > 0.5) != lab).astype(np.int32), 1 - same, o[:, 0], o


def first_audit(o, q, rng):
    i = rng.integers(0, len(q), MA)
    u = rng.random(MA)
    ans = np.where(u < o[i, 1], 1, np.where(u < o[i, 1] + o[i, 2], 0, -1))
    bad = ans != (q[i] > 0.5)
    pick = 1.0
    for c in CUTS:
        if binom.cdf((bad & (np.abs(q[i] - 0.5) >= c)).sum(), MA, (1 - ALPHA) * EPS) > DELTA:
            break
        pick = c
    return pick


def run(conf, wr, dis, sh, rho, c, seed):
    tr, out = np.empty(G), np.empty(6)
    f = lambda a: np.ascontiguousarray(np.asarray(a, float))
    K._l.stream(
        len(conf),
        f(conf),
        np.ascontiguousarray(wr.astype(np.int32)),
        f(dis),
        f(sh),
        N,
        T0,
        rho,
        THETA,
        float(np.log(1 / DELTA)),
        EPS,
        N0,
        ALPHA,
        c,
        STEP,
        seed,
        G,
        tr,
        out,
    )
    return tr, out


def job(a):
    task, circuit, seed = a
    r, m = M.load(task, circuit, "one", seed)
    p = np.clip((1 + r["S"]) / 2, 1e-9, 1 - 1e-9)
    q = p
    conf = np.abs(q - 0.5)
    w0, d0, s0, o0 = readings(p, q)
    rng = np.random.default_rng([seed, M.TASKS.index(task), int(circuit[1])])
    rows, tracks = [], []
    for mv in MOVE:
        par = m.P["c"] + mv * rng.normal(size=len(m.P["c"]))
        p1 = np.clip((1 - K.forward(m.n, m.ops, par, r["angles"])[:, 0]) / 2, 1e-9, 1 - 1e-9)
        w1, d1, s1, _ = readings(p1, q)
        wr, dis, sh = np.stack([w0, w1], 1), np.stack([d0, d1], 1), np.stack([s0, s1], 1)
        res = {"once": [], "running": []}
        for k in range(REP):
            c = first_audit(o0, q, rng)
            res["once"].append(run(conf, wr, dis, sh, 0.0, c, int(rng.integers(2**62))))
            res["running"].append(run(conf, wr, dis, sh, PSI, max(c, CMIN), int(rng.integers(2**62))))
        for k, v in res.items():
            o = np.mean([x[1] for x in v], 0)
            rows.append(
                dict(
                    task=task,
                    circuit=circuit,
                    seed=seed,
                    move=mv,
                    audit=k,
                    shots=o[0],
                    answered=100 * o[1],
                    wrong=o[2],
                    exceeded=100 * o[3],
                    disagreements=o[4],
                    probes=o[5],
                    changed=100 * w1.mean(),
                    changed_confident=100 * (w1 * (conf >= CMIN)).mean(),
                    all_shots=(sh[:, 0].mean() + sh[:, 1].mean()) / 2,
                )
            )
            tracks.append(np.mean([x[0] for x in v], 0))
    return rows, tracks


def within_a_run(trials=4000, seed=5):
    rng = np.random.default_rng(seed)
    up, dn = K.mixture_tables(T)
    u, l, o = np.empty(T + 1, np.int32), np.empty(T + 1, np.int32), np.empty(4)
    worst, t = 0.0, np.arange(T + 1)
    for _ in range(trials):
        q = 0.5 + rng.choice([-1, 1]) * rng.uniform(0, 0.5) * 0.999
        K._l.bet_bounds(T, q, W, np.log(1 / ALPHA), up, dn, u, l)
        top, per, ph = (
            rng.choice([1e-6, 0.005, 0.02, 0.1, 0.45]),
            rng.choice([20, 100, 500, 2000]),
            rng.uniform(0, 2 * np.pi),
        )
        kind = rng.integers(3)
        g = np.sin(2 * np.pi * t / per + ph)
        mar = top * (0.5 + 0.5 * g if kind == 0 else (g > 0) * 1.0 if kind == 1 else np.exp(-t / per))
        K._l.stop_dp_t(T, 0.5 + np.maximum(mar, 1e-9), u, l, o)
        worst = max(worst, o[2])
    return worst


if __name__ == "__main__":
    import multiprocessing as mp

    J = [
        (t, c, s)
        for t in ("mnist49", "fashion06", "kmnist56", "pneumonia")
        for c in ("Q4L1", "Q4L3", "Q6L2", "Q8L1")
        for s in range(10)
    ]
    K.mixture_tables(T)
    print(
        "allowance of %.1f labels, reached after %.0f inputs, one disagreement costs %.1f labels"
        % (EPS * N0, N0, THETA / KAP)
    )
    with mp.get_context("fork").Pool(2) as P:
        o = P.map(job, J, chunksize=2)
    d = pd.DataFrame([x for r, _ in o for x in r])
    d.to_csv(os.path.join(M.CACHE, "drift.csv"), index=False)
    tr = np.array([x for _, t in o for x in t])
    inside = within_a_run()
    np.savez(
        os.path.join(M.CACHE, "drift_tracks.npz"),
        tracks=tr,
        move=d.move.values,
        audit=np.array(d.audit, dtype="U8"),
        N=N,
        N0=N0,
        G=G,
        within=inside,
    )
    print("\nmeans against the move of the trained angles in radians")
    print(d.groupby(["move", "audit"]).mean(numeric_only=True).drop(columns="seed").round(3).to_string())
    print("\nlargest share of streams of one circuit that exceed the allowance in percent")
    print(d.groupby(["move", "audit"]).exceeded.max().unstack().to_string())
    print("\nlargest probability of a wrong answer with drift within a run %.4f%%" % (100 * inside))
