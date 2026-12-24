import os, pickle, sys
import numpy as np

from src.simulator import core as K
from src.training import models as M

ALPHA, T, W, NMAX = 0.01, 1024, 0.8, 600
OUT = os.path.join(M.CACHE, "noise")


def job(a):
    task, circuit, seed, dev = a
    f = os.path.join(OUT, f"{task}_{circuit}_{seed}_{dev}.pkl")
    if os.path.exists(f):
        return a
    from ibm.noise_models import noise as N

    r, m = M.load(task, circuit, "one", seed)
    n, L, _ = M.CIRCUITS[circuit]
    rng = np.random.default_rng(7000 + seed)
    i = rng.permutation(len(r["S"]))[:NMAX]
    p = np.clip((1 + r["S"][i]) / 2, 1e-6, 1 - 1e-6)
    pr = N.program(dev, n, m.ops, m.P["c"])
    d = np.clip(N.noisy_p1(pr, n, r["angles"][i], L), 1e-6, 1 - 1e-6)
    x = p - 0.5
    eta = float((x * (d - d.mean())).sum() / (x * (x - x.mean())).sum())
    R = dict(p=p, d=d, y=r["y"][i], eta=eta, n2=pr["n2"], chain=pr["chain"], duration=pr["duration"], R=pr["R"])
    R["mix"] = K.bet_shots(d, 0.5, 0, ALPHA, T)
    R["oracle"] = K.bet_shots(d, d, W, ALPHA, T)
    R["ideal1"] = K.bet_shots(d, p, 1.0, ALPHA, T)
    R["ideal8"] = K.bet_shots(d, p, W, ALPHA, T)
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(R, open(f + ".tmp", "wb"))
    os.replace(f + ".tmp", f)
    return a


if __name__ == "__main__":
    import multiprocessing as mp
    import pandas as pd

    J = [
        (t, c, s, d)
        for s in range(int(sys.argv[2]))
        for c in sys.argv[1].split(",")
        for t in M.TASKS
        for d in ("fez", "torino", "sherbrooke")
    ]
    K.mixture_tables(T)
    with mp.get_context("fork").Pool(2) as P:
        for i, a in enumerate(P.imap_unordered(job, J), 1):
            print(i, "of", len(J), file=sys.stderr, flush=True)
    rows = []
    for t, c, s, v in J:
        d = pickle.load(open(os.path.join(OUT, f"{t}_{c}_{s}_{v}.pkl"), "rb"))
        rows.append([v, c, d["n2"], d["eta"]] + [d[k][:, 0].mean() for k in ("mix", "oracle", "ideal1", "ideal8")])
    table = pd.DataFrame(
        rows, columns="processor circuit two_qubit_gates shrinkage no_surrogate knows_device ideal ideal_hedged".split()
    )
    print(len(table), "classifiers on noise models, mean shots per input")
    print(table.groupby(["processor", "circuit"]).mean().round(3).to_string())
    print("\nmeans over all")
    print(table.mean(numeric_only=True).round(3).to_string())
