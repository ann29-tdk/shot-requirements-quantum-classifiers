import csv, json, os, sys
import numpy as np
from scipy.special import betainc, betaincc, betaln

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results", "ibm")
ALPHA, T, W = 0.01, 1024, 0.8
ETA = np.arange(1, 51) / 50
NEED = np.log(1 / ALPHA)


def log_mixture(h, t):
    a, b = h + 0.5, t - h + 0.5
    c = t * np.log(2) + betaln(a, b) - betaln(0.5, 0.5) + np.log(2)
    return c + np.log(np.maximum(betaincc(a, b, 0.5), 1e-300)), c + np.log(np.maximum(betainc(a, b, 0.5), 1e-300))


def lse(a, axis=0):
    m = a.max(axis)
    return m + np.log(np.exp(a - np.expand_dims(m, axis)).sum(axis))


def read(x, q, logw, w):
    t = np.arange(1, T + 1)
    h = np.cumsum(x[:T])
    up, dn = log_mixture(h, t)
    if w > 0:
        k = lse(logw[:, None] + h * np.log(2 * q)[:, None] + (t - h) * np.log(2 * (1 - q))[:, None])
        side = np.logaddexp(np.log(w) + k, np.log1p(-w) + (up if q[0] > 0.5 else dn)) if w < 1 else k
        if q[0] > 0.5:
            up = side
        else:
            dn = side
        if w == 1:
            up, dn = (up, -np.inf + dn) if q[0] > 0.5 else (-np.inf + up, dn)
    hit = np.flatnonzero((up >= NEED) | (dn >= NEED))
    n = int(hit[0]) + 1 if len(hit) else T
    return n, (0 if not len(hit) else 1 if up[n - 1] >= NEED else -1), int(h[n - 1])


def main(f):
    d = np.load(f)
    models = json.load(open(os.path.join(HERE, "models.json")))
    rows = []
    for m in models:
        bits = np.unpackbits(d["bits_" + m["task"]], axis=1)[:, : int(d["shots"])]
        p, share = np.clip(m["ideal"], 1e-6, 1 - 1e-6), bits.mean(1)
        truth = np.where(share > 0.5, 1, -1)
        x, y = p - 0.5, share - 0.5
        eta = (x * y).sum() / (x * x).sum()
        rest = np.sqrt(np.mean((y - eta * x) ** 2)), np.sqrt(np.mean(share * (1 - share)) / bits.shape[1])
        print(
            f"{m['task']}: margins shrink by eta = {eta:.3f}, scatter about the line {rest[0]:.4f} "
            f"({rest[1]:.4f} expected from shot noise), same answer as the ideal circuit on "
            f"{100 * np.mean((p > 0.5) == (share > 0.5)):.0f}% of the inputs"
        )
        logw = np.full(len(ETA), -np.log(len(ETA)))
        res = {k: [] for k in ("no surrogate", "ideal surrogate", "ideal surrogate, hedged", "learned factor, hedged")}
        for i in range(len(p)):
            one = np.zeros(1)
            res["no surrogate"].append(read(bits[i], p[[i]], one, 0))
            res["ideal surrogate"].append(read(bits[i], p[[i]], one, 1))
            res["ideal surrogate, hedged"].append(read(bits[i], p[[i]], one, W))
            q = 0.5 + ETA * x[i]
            r = read(bits[i], q, logw, W)
            res["learned factor, hedged"].append(r)
            logw = logw + r[2] * np.log(2 * q) + (r[0] - r[2]) * np.log(2 * (1 - q))
            logw -= lse(logw)
        for k, v in res.items():
            n, a, _ = np.array(v).T
            row = dict(
                processor=str(d["backend"]),
                task=m["task"],
                rule=k,
                shots=round(float(n.mean()), 1),
                no_answer=int((a == 0).sum()),
                wrong=int(((a != 0) & (a != truth)).sum()),
                inputs=len(n),
                eta=round(float(eta), 4),
            )
            rows.append(row)
            print(
                f"  {k:26s} {row['shots']:7.1f} shots per input, {row['no_answer']:3d} without an answer, "
                f"{row['wrong']:2d} wrong"
            )
    os.makedirs(OUT, exist_ok=True)
    g = os.path.join(OUT, "replay_%s.csv" % str(d["backend"]))
    with open(g, "w", newline="") as o:
        w = csv.DictWriter(o, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1])
