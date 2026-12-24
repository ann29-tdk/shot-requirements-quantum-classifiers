import glob, itertools, os, pickle
import numpy as np, pandas as pd

from src.simulator import core as K
from src.training import models as M

ALPHA, T = 0.01, 1024
G = [8, 11, 16, 23, 32, 45, 64, 91, 128, 181, 256, 362, 512, 724]
C0 = [0, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000]
GRID = np.r_[np.linspace(0, 0.12, 61), np.linspace(0.122, 0.49999, 190)]


def library():
    L = [s + (T,) for k in range(4) for s in itertools.combinations(G, k)]
    L += [tuple(a * 2**j for j in range(12) if a * 2**j < T) + (T,) for a in (8, 11, 16, 23, 32, 45, 64)]
    return sorted(set(L))


def law(times):
    u, l, lk, _ = K.group_sequential_bounds(list(times), ALPHA, T)
    o = K.fixed_shots(0.5 + GRID, u, l, lk, T)
    return o[:, 0], o[:, 5], o[:, 3], o[:, 2]


if __name__ == "__main__":
    import multiprocessing as mp

    L = library()
    with mp.get_context("fork").Pool(2) as P:
        o = P.map(law, L, chunksize=8)
    S, N, U, E = (np.array([x[k] for x in o]) for k in range(4))
    print(len(L), "tests, largest probability of a wrong answer %.4f%%" % (100 * E.max()))
    at = lambda A, d, x: A[d, np.abs(GRID[None, :] - x[:, None]).argmin(1)]
    rows = []
    for f in sorted(glob.glob(os.path.join(M.CACHE, "one", "*.pkl"))):
        d = pickle.load(open(f, "rb"))
        name = os.path.basename(f)[:-4].split("_")
        x = np.abs(d["p"] - 0.5)
        ix = np.abs(GRID[None, :] - x[:, None]).argmin(1)
        hist = np.bincount(ix, minlength=len(GRID)) / len(ix)
        Q = {"exact": x, **{k: np.abs(d["q"][k] - 0.5) for k in ("order2", "shots64", "twin", "sharp3")}}
        for c in C0:
            cost = S + c * N
            j = int((cost @ hist).argmin())
            r = dict(task=name[0], circuit=name[1], seed=int(name[2]), c=c)
            r.update(
                common=cost[j] @ hist, common_shots=S[j] @ hist, common_batches=N[j] @ hist, common_open=U[j] @ hist
            )
            pick = cost.argmin(0)
            for k, q in Q.items():
                des = pick[np.abs(GRID[None, :] - q[:, None]).argmin(1)]
                r[k] = cost[des, ix].mean()
                if k == "exact":
                    r.update(
                        exact_shots=S[des, ix].mean(), exact_batches=N[des, ix].mean(), exact_open=U[des, ix].mean()
                    )
            rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(M.CACHE, "batchcost.csv"), index=False)
    g = d.groupby("c").mean(numeric_only=True).drop(columns="seed")
    for k in ("exact", "order2", "shots64", "twin", "sharp3"):
        g["save_" + k] = 100 * (1 - g[k] / g.common)
    print("\nmean cost per input against the cost c of a batch, save is in percent")
    print(g.round(3).T.to_string())
    print("\ntests that the exact surrogate picks, the first three and the last three")
    for c in (0, 100, 1000):
        j = [L[i] for i in np.unique((S + c * N).argmin(0))]
        print("c =", c, "with", len(j), "different tests:", *j[:3], *j[-3:])
