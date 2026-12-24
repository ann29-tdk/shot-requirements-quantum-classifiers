import os, warnings
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from src.training import models as M

if __name__ == "__main__":
    rows = []
    for t in M.TASKS:
        for s in range(10):
            (X, y), (Xv, yv), (Xt, yt) = M.data(t, s)
            lr = LogisticRegression(max_iter=2000).fit(X, y)
            best = None
            for al in (1e-4, 1e-2, 1):
                m = MLPClassifier(
                    (64,),
                    alpha=al,
                    max_iter=60 if len(y) > 2000 else 200,
                    early_stopping=len(y) > 2000,
                    random_state=s,
                ).fit(X, y)
                p = np.clip(m.predict_proba(Xv)[:, 1], 1e-6, 1 - 1e-6)
                l = -np.mean(yv * np.log(p) + (1 - yv) * np.log(1 - p))
                if best is None or l < best[0]:
                    best = (l, m)
            rows.append((t, s, len(y), len(yv), len(yt), yt.mean(), lr.score(Xt, yt), best[1].score(Xt, yt)))
    d = pd.DataFrame(rows, columns="task seed n_train n_val n_test pos lr mlp".split())
    d.to_csv(os.path.join(M.CACHE, "classical.csv"), index=False)
    print("test accuracy, means over ten seeds")
    print(d.groupby("task")[["lr", "mlp"]].mean().round(4).to_string())
