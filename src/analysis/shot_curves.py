import os
import numpy as np, pandas as pd

from src.simulator import core as K
from src.training import models as M

ALPHA, T = 0.01, 4096
RULES = ("exact", "hedge", "mix", "gs7", "hoeff7")

if __name__ == "__main__":
    p = np.r_[np.linspace(0.55, 0.99, 89), 0.995]
    out = {"p": p, "floor": K.floor_shots(p)}
    for k, w in (("exact", 1.0), ("hedge", 0.8), ("mix", 0)):
        out[k] = K.bet_shots(p, p if w else 0.5, w, ALPHA, T)
    out["gs7"] = K.fixed_shots(p, *K.group_sequential_bounds(K.SEVEN)[:3])
    out["hoeff7"] = K.fixed_shots(p, *K.hoeffding_bounds(K.SEVEN))
    r = np.linspace(0.2, 1.95, 36)
    for q in (0.55, 0.6, 0.7, 0.8):
        m = q - 0.5
        ok = m * r < 0.495
        o = K.bet_shots(np.full(ok.sum(), q), 0.5 + m * r[ok], 1.0, ALPHA, T)
        base = K.bet_shots(q, q, 1.0, ALPHA, T)[0, 0]
        g = K.kl(q, 0.5) - K.kl(q, 0.5 + m * r[ok])
        th = np.where(g > 0, K.kl(q, 0.5) / np.where(g > 0, g, 1), np.inf)
        out[f"law_{q}"] = np.stack([r[ok], o[:, 0] / base, th, o[:, 3]], 1)
    np.savez(os.path.join(M.CACHE, "curve.npz"), **out)
    table = pd.DataFrame({"probability": p, "floor": out["floor"], **{k: out[k][:, 0] for k in RULES}})
    print("mean shots against the probability of the likelier outcome")
    print(table[::10].round(2).to_string(index=False))
