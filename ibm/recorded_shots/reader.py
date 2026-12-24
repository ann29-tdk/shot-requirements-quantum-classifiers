import glob, os, pickletools, sys
import numpy as np

from src.training import models as M

SOURCE = os.path.join(M.DATA, "fingerprint", "data")
STORE = os.path.join(M.CACHE, "recorded")
STEPS = 9
FAST = {
    "yorktown": "ibmq_5_yorktown",
    "athens": "ibmq_athens",
    "bogota": "ibmq_bogota",
    "casablanca": "ibmq_casablanca",
    "casablanca-bis": "ibmq_casablanca-bis",
    "lima": "ibmq_lima",
    "quito": "ibmq_quito",
    "santiago": "ibmq_santiago",
}
SLOW = {
    "belem": "ibmq_belem",
    "bogota": "ibmq_bogota",
    "quito": "ibmq_quito",
    "rome": "ibmq_rome",
}


def plain(path):
    stack, memo, mark = [], {}, object()

    def items():
        i = len(stack) - 1
        while stack[i] is not mark:
            i -= 1
        out = stack[i + 1 :]
        del stack[i:]
        return out

    with open(path, "rb") as f:
        for op, arg, _ in pickletools.genops(f.read()):
            n = op.name
            if n == "MEMOIZE":
                memo[len(memo)] = stack[-1]
            elif n in ("BINPUT", "LONG_BINPUT"):
                memo[arg] = stack[-1]
            elif n in ("BINGET", "LONG_BINGET"):
                stack.append(memo[arg])
            elif n in ("SHORT_BINUNICODE", "BINUNICODE", "BININT", "BININT1", "BININT2", "LONG1", "BINFLOAT"):
                stack.append(arg)
            elif n in ("SHORT_BINBYTES", "BINBYTES"):
                stack.append(arg)
            elif n in ("NONE", "NEWTRUE", "NEWFALSE"):
                stack.append({"NONE": None, "NEWTRUE": True, "NEWFALSE": False}[n])
            elif n == "MARK":
                stack.append(mark)
            elif n in ("EMPTY_LIST", "EMPTY_DICT", "EMPTY_TUPLE"):
                stack.append({"EMPTY_LIST": [], "EMPTY_DICT": {}, "EMPTY_TUPLE": ()}[n])
            elif n == "APPENDS":
                v = items()
                stack[-1].extend(v)
            elif n == "APPEND":
                v = stack.pop()
                stack[-1].append(v)
            elif n == "SETITEMS":
                v = items()
                stack[-1].update(zip(v[::2], v[1::2]))
            elif n == "SETITEM":
                v, k = stack.pop(), stack.pop()
                stack[-1][k] = v
            elif n in ("TUPLE1", "TUPLE2", "TUPLE3"):
                k = int(n[-1])
                stack[-k:] = [tuple(stack[-k:])]
            elif n == "TUPLE":
                stack.append(tuple(items()))
            elif n == "STACK_GLOBAL":
                name, module = stack.pop(), stack.pop()
                stack.append(f"{module}.{name}")
            elif n in ("REDUCE", "NEWOBJ"):
                a, f_ = stack.pop(), stack.pop()
                stack.append(["object", f_, a])
            elif n == "BUILD":
                s = stack.pop()
                stack[-1].append(s)
            elif n == "STOP":
                return stack.pop()
            elif n not in ("PROTO", "FRAME"):
                raise ValueError(f"{path}: unexpected opcode {n}")


def job(path):
    d = plain(path)
    out = np.array([[int(v, 16) for v in r["data"]["memory"]] for r in d["results"]], np.uint8)
    names = [r["header"]["name"] for r in d["results"]]
    k = [int(n.replace("circuit", "")) for n in names]
    assert out.shape[0] == STEPS and out.max() <= 3 and k == list(range(k[0], k[0] + STEPS)), path
    for r, o in zip(d["results"], out):
        assert {int(a, 16): b for a, b in r["data"]["counts"].items()} == dict(zip(*np.unique(o, return_counts=True)))
    b = d["date"][2][0]
    return out, np.datetime64(f"{b[0] * 256 + b[1]:04d}-{b[2]:02d}-{b[3]:02d}T{b[4]:02d}:{b[5]:02d}:{b[6]:02d}")


def collect():
    os.makedirs(STORE, exist_ok=True)
    for folder, names in (("walker", FAST), ("walkerSlow", SLOW)):
        for k, stem in names.items():
            dst = os.path.join(STORE, f"{folder}_{k}.npz")
            if os.path.exists(dst):
                continue
            files = sorted(glob.glob(os.path.join(SOURCE, folder, stem + "-" + "[0-9]" * 6 + ".p")))
            if not files:
                raise SystemExit(f"no recorded shots in {SOURCE}, see README.md")
            a = [job(f) for f in files]
            z = np.array([x for x, _ in a])
            np.savez(dst, q2=np.packbits(z & 1, -1), q3=np.packbits(z >> 1, -1), shape=z.shape, date=[x for _, x in a])
            print(folder, k, z.shape, file=sys.stderr, flush=True)


def load(folder, name):
    r = np.load(os.path.join(STORE, f"{folder}_{name}.npz"))
    n = int(r["shape"][2])
    i = np.argsort(r["date"], kind="stable")
    return np.unpackbits(r["q2"], -1, n)[i], np.unpackbits(r["q3"], -1, n)[i], r["date"][i]


if __name__ == "__main__":
    collect()
    for f in sorted(glob.glob(os.path.join(STORE, "walker*.npz"))):
        r = np.load(f)
        jobs, steps, shots = r["shape"]
        print(os.path.basename(f)[:-4], jobs, "jobs", steps, "circuits", shots, "shots", min(r["date"]), max(r["date"]))
