import multiprocessing as mp
import os, pickle, sys
import numpy as np

from src.training import models as M

FILE = os.path.join(M.ROOT, "results", "trained_parameters.npz")


def save():
    groups = {}
    for name in sorted(os.listdir(os.path.join(M.CACHE, "models"))):
        with open(os.path.join(M.CACHE, "models", name), "rb") as f:
            r = pickle.load(f)
        groups.setdefault((r["circuit"], r["readout"]), []).append(r)
    out = {}
    for (circuit, readout), models in groups.items():
        g = f"{circuit}_{readout}_"
        out[g + "task"] = np.array([r["task"] for r in models])
        out[g + "seed"] = np.array([r["seed"] for r in models])
        for k in models[0]["P"]:
            out[g + k] = np.stack([r["P"][k] for r in models])
    os.makedirs(os.path.dirname(FILE), exist_ok=True)
    np.savez_compressed(FILE, **out)


def restore_one(a):
    task, seed = a
    _, (Xv, yv), (Xt, yt) = M.data(task, seed)
    z, n = np.load(FILE), 0
    for name in z.files:
        if not name.endswith("_task"):
            continue
        circuit, readout = name.split("_")[:2]
        g = f"{circuit}_{readout}_"
        for i in np.flatnonzero((z[name] == task) & (z[g + "seed"] == seed)):
            if os.path.exists(M.path(task, circuit, readout, seed)):
                continue
            m = M.Hybrid(circuit, readout, seed)
            m.P = {k: z[g + k][i] for k in m.P}
            M.store(M.record(m, task, seed, m.loss(Xv[:600], yv[:600]), Xt, yt))
            n += 1
    return n


def restore():
    z = np.load(FILE)
    jobs = sorted({(str(t), int(s)) for k in z.files if k.endswith("_task") for t, s in zip(z[k], z[k[:-4] + "seed"])})
    with mp.get_context("fork").Pool(2) as P:
        print(sum(P.imap_unordered(restore_one, jobs)), "models restored")


if __name__ == "__main__":
    if sys.argv[1] == "save":
        save()
    else:
        restore()
    z = np.load(FILE)
    for name in z.files:
        if name.endswith("_task"):
            g = name[:-4]
            shapes = {
                k[len(g) :]: z[k].shape[1:] for k in z.files if k.startswith(g) and k[len(g) :] not in ("task", "seed")
            }
            print(g[:-1], len(z[name]), "models", shapes)
