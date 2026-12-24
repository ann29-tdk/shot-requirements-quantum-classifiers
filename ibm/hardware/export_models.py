import json, os
import numpy as np

from src.training import models as M

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    out = []
    for task in ("pneumonia", "fashion06"):
        r, m = M.load(task, "Q4L1", "one", 0)
        p = (1 + r["S"]) / 2
        i = np.sort(np.random.default_rng(1).permutation(len(p))[:100])
        out.append(
            dict(
                task=task,
                n=int(m.n),
                ops=[[int(x) for x in o] for o in m.ops],
                params=[float(x) for x in m.P["c"]],
                angles=[[float(x) for x in a] for a in r["angles"][i]],
                ideal=[float(x) for x in p[i]],
                label=[int(x) for x in r["y"][i]],
            )
        )
    with open(os.path.join(HERE, "models.json"), "w") as f:
        json.dump(out, f)
    for o in out:
        print(o["task"], len(o["ops"]), "gates", len(o["params"]), "trained angles", len(o["ideal"]), "inputs")


if __name__ == "__main__":
    main()
