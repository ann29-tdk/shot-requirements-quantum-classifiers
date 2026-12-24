import gzip, os, pickle, sys
import numpy as np

from src.simulator import core as K

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.environ.get("SHOTS_CACHE", os.path.join(ROOT, "cache"))
DATA = os.environ.get("SHOTS_DATA", os.path.join(ROOT, "data"))
SETS = {"mnist49": ("mnist", 4, 9), "fashion06": ("fashion-mnist", 0, 6), "kmnist56": ("kmnist", 5, 6)}
os.makedirs(CACHE, exist_ok=True)
TASKS = ["mnist49", "fashion06", "kmnist56", "breast", "pneumonia", "wdbc"]
CIRCUITS = {
    "Q4L1": (4, 1, 3),
    "Q4L3": (4, 3, 1),
    "Q6L2": (6, 2, 2),
    "Q8L1": (8, 1, 3),
    "Q10L1": (10, 1, 3),
    "Q12L1": (12, 1, 3),
    "Q16L1": (16, 1, 3),
}
WIDE = 14
D_IN = 16


def _idx(p):
    b = open(p, "rb").read() if os.path.exists(p) else gzip.open(p + ".gz").read()
    nd = b[3]
    sh = [int.from_bytes(b[4 + 4 * i : 8 + 4 * i], "big") for i in range(nd)]
    return np.frombuffer(b, np.uint8, offset=4 + 4 * nd).reshape(sh)


def raw(task):
    if task in SETS:
        d, a, b = SETS[task]
        g = lambda n: _idx(os.path.join(DATA, d, n))
        f = lambda X, y: (
            X[(y == a) | (y == b)].reshape(-1, 784) / 255.0,
            (y[(y == a) | (y == b)] == b).astype(float),
        )
        return (
            f(g("train-images-idx3-ubyte"), g("train-labels-idx1-ubyte")),
            None,
            f(g("t10k-images-idx3-ubyte"), g("t10k-labels-idx1-ubyte")),
        )
    if task in ("breast", "pneumonia"):
        z = np.load(os.path.join(DATA, task + "mnist.npz"))
        g = lambda s: (
            z[s + "_images"].reshape(len(z[s + "_images"]), -1) / 255.0,
            z[s + "_labels"].ravel().astype(float),
        )
        out = [g(s) for s in ("train", "val", "test")]
        return [(X, 1 - y) for X, y in out] if task == "breast" else out
    from sklearn.datasets import load_breast_cancer

    X, y = load_breast_cancer(return_X_y=True)
    return (X, 1.0 - y), None, None


def data(task, seed):
    rng = np.random.default_rng(1000 + seed)
    tr, va, te = raw(task)
    if task == "wdbc":
        X, y = tr
        i = rng.permutation(len(y))
        pos, neg = i[y[i] == 1], i[y[i] == 0]
        cut = lambda s: (s[: round(0.3 * len(s))], s[round(0.3 * len(s)) :])
        a, b = cut(pos)
        c, d = cut(neg)
        t, r = np.r_[a, c], np.r_[b, d]
        te = (X[t], y[t])
        m, s = X[r].mean(0), X[r].std(0)
        te = ((te[0] - m) / s, te[1])
        tr = ((X[r] - m) / s, y[r])
    X, y = tr
    if va is None:
        i = rng.permutation(len(y))
        k = max(round(0.1 * len(y)), 40)
        va = (X[i[:k]], y[i[:k]])
        X, y = X[i[k:]], y[i[k:]]
    mu = X.mean(0)
    A = X - mu
    _, V = np.linalg.eigh(A.T @ A)
    V = V[:, ::-1][:, :D_IN]
    sd = (A @ V).std(0)
    f = lambda Z: (Z - mu) @ V / sd
    return (f(X), y), (f(va[0]), va[1]), (f(te[0]), te[1])


def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


class Hybrid:
    def __init__(s, circuit, readout, seed):
        s.name, s.readout = circuit, readout
        s.n, s.L, dep = CIRCUITS[circuit]
        s.ops, k = K.circuit(s.n, s.L, dep)
        r = np.random.default_rng(2000 + seed)
        s.P = {
            "W": r.normal(0, 0.3 / np.sqrt(D_IN * s.L), (s.n, D_IN)),
            "b": np.zeros(s.n),
            "c": r.uniform(-np.pi, np.pi, k),
        }
        if readout != "one":
            s.P["v"] = np.r_[0.0, r.normal(0, 1, s.n)] / (s.n if readout == "unit" else 1.0)

    def angles(s, X):
        return np.pi * np.tanh(X @ s.P["W"].T + s.P["b"])

    def weights(s):
        if s.readout == "one":
            w = np.zeros(s.n + 1)
            w[1] = -1.0
            return w
        v = s.P["v"]
        return v / np.abs(v).sum() if s.readout == "unit" else v.copy()

    def scores(s):
        z = 1.0 - 2.0 * ((np.arange(2**s.n)[:, None] >> np.arange(s.n)) & 1)
        w = s.weights()
        return w[0] + z @ w[1:]

    def mean_score(s, X):
        w = s.weights()
        return w[0] + K.forward(s.n, s.ops, s.P["c"], s.angles(X)) @ w[1:]

    def prob(s, X):
        m = s.mean_score(X)
        return sig(m) if s.readout == "free" else np.clip((1 + m) / 2, 0, 1)

    def loss_grad(s, X, y):
        u = X @ s.P["W"].T + s.P["b"]
        th = np.tanh(u)
        ang = np.pi * th
        ez = K.forward(s.n, s.ops, s.P["c"], ang)
        m = len(y)
        w = s.weights()
        S = w[0] + ez @ w[1:]
        if s.readout == "free":
            p = sig(S)
            dS = (p - y) / m
            loss = np.mean(np.logaddexp(0, S) - y * S)
        else:
            p = np.clip((1 + S) / 2, 1e-6, 1 - 1e-6)
            loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
            dS = 0.5 * (p - y) / (p * (1 - p)) / m
        dc, da = K.grad(s.n, s.ops, s.P["c"], ang, dS[:, None] * w[1:])
        du = da * np.pi * (1 - th**2)
        g = {"W": du.T @ X, "b": du.sum(0), "c": dc}
        if s.readout != "one":
            gw = np.r_[dS.sum(), dS @ ez]
            if s.readout == "unit":
                v = s.P["v"]
                a = np.abs(v).sum()
                gw = gw / a - np.sign(v) * (gw @ v) / a**2
            g["v"] = gw
        return loss, g

    def loss_grad_wide(s, X, y):
        th = np.tanh(X @ s.P["W"].T + s.P["b"])
        loss, dc, da = K.ring_loss_grad(s.n, CIRCUITS[s.name][2], s.P["c"], np.pi * th, y)
        du = da * np.pi * (1 - th**2)
        return loss, {"W": du.T @ X, "b": du.sum(0), "c": dc}

    def loss(s, X, y):
        p = s.prob(X) if s.n < WIDE else (1 - K.ring_forward(s.n, CIRCUITS[s.name][2], s.P["c"], s.angles(X))) / 2
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def train(task, circuit, readout, seed, steps=1500, batch=64, lr=0.01):
    (X, y), (Xv, yv), (Xt, yt) = data(task, seed)
    m = Hybrid(circuit, readout, seed)
    r = np.random.default_rng(3000 + seed)
    M = {k: np.zeros_like(v) for k, v in m.P.items()}
    V = {k: np.zeros_like(v) for k, v in m.P.items()}
    best, keep, order, pos = np.inf, None, r.permutation(len(y)), 0
    Xv, yv = Xv[:600], yv[:600]
    for t in range(1, steps + 1):
        if pos + batch > len(y):
            order, pos = r.permutation(len(y)), 0
        i = order[pos : pos + batch]
        pos += batch
        _, g = (m.loss_grad if m.n < WIDE else m.loss_grad_wide)(X[i], y[i])
        a = lr * (1.0 if t < steps * 2 // 3 else 0.3)
        for k in m.P:
            M[k] = 0.9 * M[k] + 0.1 * g[k]
            V[k] = 0.999 * V[k] + 0.001 * g[k] ** 2
            m.P[k] = m.P[k] - a * (M[k] / (1 - 0.9**t)) / (np.sqrt(V[k] / (1 - 0.999**t)) + 1e-8)
        if t % 50 == 0:
            l = m.loss(Xv, yv)
            if l < best:
                best, keep = l, {k: v.copy() for k, v in m.P.items()}
    m.P = keep
    return record(m, task, seed, best, Xt, yt)


def record(m, task, seed, val_loss, X, y):
    S = m.mean_score(X)
    return dict(
        task=task,
        circuit=m.name,
        readout=m.readout,
        seed=seed,
        P=m.P,
        val_loss=val_loss,
        acc=float(((S > 0) == y).mean()),
        nll=float(m.loss(X, y)),
        S=S,
        prob=m.prob(X),
        y=y,
        angles=m.angles(X),
    )


def path(task, circuit, readout, seed):
    return os.path.join(CACHE, "models", f"{task}_{circuit}_{readout}_{seed}.pkl")


def job(a):
    f = path(*a[:4])
    if os.path.exists(f):
        return a
    steps = a[4] if len(a) > 4 else 1500
    store(train(*a[:4], steps=steps))
    return a


def store(r):
    f = path(r["task"], r["circuit"], r["readout"], r["seed"])
    os.makedirs(os.path.dirname(f), exist_ok=True)
    pickle.dump(r, open(f + ".tmp", "wb"))
    os.replace(f + ".tmp", f)


def load(task, circuit, readout, seed):
    r = pickle.load(open(path(task, circuit, readout, seed), "rb"))
    m = Hybrid(circuit, readout, seed)
    m.P = r["P"]
    return r, m


if __name__ == "__main__":
    import multiprocessing as mp
    import pandas as pd

    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    seeds = range(int(sys.argv[2]))
    circ = sys.argv[1].split(",")
    ro = sys.argv[3].split(",")
    tasks = sys.argv[4].split(",") if len(sys.argv) > 4 else TASKS
    steps = int(sys.argv[5]) if len(sys.argv) > 5 else 1500
    jobs = [(t, c, r, s, steps) for s in seeds for c in circ for t in tasks for r in ro]
    with mp.get_context("fork").Pool(2) as P:
        for i, a in enumerate(P.imap_unordered(job, jobs), 1):
            print(i, "of", len(jobs), a[:4], file=sys.stderr, flush=True)
    rows = [(c, r, t, load(t, c, r, s)[0]) for t, c, r, s, _ in jobs]
    table = pd.DataFrame(
        [(c, r, t, d["acc"], d["nll"], d["val_loss"]) for c, r, t, d in rows],
        columns="circuit readout task accuracy log_loss validation_loss".split(),
    )
    print(len(table), "trained models, test means over", len(seeds), "seeds")
    print(table.groupby(["circuit", "readout", "task"]).mean().round(4).to_string())
