import itertools, warnings
import numpy as np

warnings.filterwarnings("ignore")
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector, ParameterExpression
from qiskit.quantum_info import SuperOp
from qiskit.transpiler import CouplingMap
from qiskit_aer.noise import NoiseModel, thermal_relaxation_error
from qiskit_ibm_runtime import fake_provider as fp
from src.simulator import core as K

DEV = {"fez": fp.FakeFez, "torino": fp.FakeTorino, "sherbrooke": fp.FakeSherbrooke}
_cache = {}


def device(name):
    if name in _cache:
        return _cache[name]
    b = DEV[name]()
    nm = NoiseModel.from_backend(b)
    two = "ecr" if "ecr" in b.target.operation_names else "cz"
    edges = {}
    for q, pr in b.target[two].items():
        if pr is not None and pr.error is not None and pr.error < 0.05:
            edges[tuple(q)] = pr.error
    _cache[name] = (b, nm, two, edges)
    return _cache[name]


def best_chain(name, n):
    b, nm, two, edges = device(name)
    adj = {}
    for (i, j), e in edges.items():
        adj.setdefault(i, {})[j] = min(e, adj.get(i, {}).get(j, 1))
        adj.setdefault(j, {})[i] = min(e, adj.get(j, {}).get(i, 1))
    ro = {q: b.target["measure"][(q,)].error or 0.5 for q in adj}
    best = (np.inf, None)

    def grow(path, cost):
        nonlocal best
        if cost >= best[0]:
            return
        if len(path) == n:
            best = (cost, list(path))
            return
        for j, e in adj[path[-1]].items():
            if j not in path:
                grow(path + [j], cost - 3 * np.log1p(-e) + 0.2 * ro[j] / n)

    for q in adj:
        grow([q], 0.2 * ro[q] / n)
    return best[1]


def logical(n, ops, par, th):
    qc = QuantumCircuit(n, 1)
    for t, q, k in ops:
        if t == K.ENC:
            qc.ry(th[int(k)], int(q))
        elif t == K.RY:
            qc.ry(float(par[k]), int(q))
        elif t == K.RZ:
            qc.rz(float(par[k]), int(q))
        else:
            qc.cx(int(q), int(k))
    qc.measure(0, 0)
    return qc


def compiled(name, n, ops, par, idle=True, seed=7):
    b, nm, two, _ = device(name)
    chain = best_chain(name, n)
    th = ParameterVector("t", n)
    qc = logical(n, ops, par, th)
    line = CouplingMap([[i, i + 1] for i in range(n - 1)] + [[i + 1, i] for i in range(n - 1)])
    best = None
    for s in range(seed, seed + 6):
        r = transpile(
            qc, coupling_map=line, basis_gates=["cz", "rz", "sx", "x"], optimization_level=3, seed_transpiler=s
        )
        c = r.count_ops().get("cz", 0)
        if best is None or c < best[0]:
            best = (c, r)
    qc = transpile(
        best[1],
        b,
        initial_layout=chain,
        optimization_level=1,
        routing_method="none",
        seed_transpiler=seed,
        **({"scheduling_method": "alap"} if idle else {}),
    )
    return qc, chain, th


def program(name, n, ops, par, idle=True):
    b, nm, two, _ = device(name)
    qc, chain, th = compiled(name, n, ops, par, idle)
    pos = {q: i for i, q in enumerate(chain)}
    dt = b.target.dt
    prop = b.target.qubit_properties
    out = []
    meas = None
    n2 = 0
    seen = set()
    for ins in qc.data:
        g, qs = ins.operation, [qc.find_bit(q).index for q in ins.qubits]
        if g.name == "barrier" or any(q not in pos for q in qs):
            continue
        if g.name == "measure":
            meas = qs[0]
            continue
        p = tuple(pos[q] for q in qs)
        if g.name == "rz":
            a = g.params[0]
            if isinstance(a, ParameterExpression) and a.parameters:
                c0 = float(a.bind({t: 0.0 for t in a.parameters}).numeric())
                co = np.zeros(n)
                for t in a.parameters:
                    co[list(th).index(t)] = (
                        float(a.bind({u: (1.0 if u == t else 0.0) for u in a.parameters}).numeric()) - c0
                    )
                out.append(("enc", p, (co, c0)))
            else:
                a = float(a)
                out.append(("fix", p, np.diag([1, np.exp(1j * a), np.exp(-1j * a), 1])))
            seen.add(qs[0])
            continue
        if g.name == "delay":
            if qs[0] not in seen:
                continue
            d = g.duration * (dt if g.unit == "dt" else 1.0)
            T1, T2 = prop[qs[0]].t1, prop[qs[0]].t2
            if d > 0:
                out.append(("fix", p, SuperOp(thermal_relaxation_error(T1, min(T2, 2 * T1), d)).data))
            continue
        S = SuperOp(g).data
        e = nm._local_quantum_errors.get(g.name, {}).get(tuple(qs))
        if e is not None:
            S = SuperOp(e).data @ S
        if len(qs) == 2:
            n2 += 1
        seen.update(qs)
        out.append(("fix", p, S))
    ro = nm._local_readout_errors.get((meas,))
    R = np.eye(2) if ro is None else np.asarray(ro.probabilities)
    return dict(
        ops=out,
        readout=pos[meas],
        R=R,
        n2=n2,
        chain=chain,
        depth=qc.depth(),
        duration=(qc.duration or 0) * (dt or 0) if idle else None,
    )


def _local(S):
    if S.shape[0] == 4:
        return S
    m = np.empty(16, int)
    for r0, r1, c0, c1 in itertools.product(range(2), repeat=4):
        m[(r0 + 2 * c0) + 4 * (r1 + 2 * c1)] = r0 + 2 * r1 + 4 * c0 + 8 * c1
    return S[np.ix_(m, m)]


def _apply(v, S, p, n, batch):
    ax = [batch + q for q in p][::-1]
    k = len(p)
    T = S.reshape((4,) * (2 * k))
    v = np.tensordot(T, v, axes=(list(range(k, 2 * k)), ax))
    return np.moveaxis(v, list(range(k)), ax)


def _enc_angle(o, X):
    co, c0 = o
    return X @ co + c0


def noisy_p1(prog, n, X, L, chunk=256):
    ops = [(k, p, _local(M) if k == "fix" else M) for k, p, M in prog["ops"]]
    r = prog["readout"]
    R = prog["R"]
    obs = np.array([R[0, 1], 0, 0, R[1, 1]], complex)
    one = np.array([1, 0, 0, 1], complex)
    out = np.empty(len(X))
    if L == 1:
        last = {}
        for i, (k, p, M) in enumerate(ops):
            if k == "enc":
                last[p[0]] = i
        O = np.ones(1, complex)
        for q in range(n):
            O = np.multiply.outer(O, obs if q == r else one)
        O = O[0]
        pre = {q: [] for q in range(n)}
        rest = []
        for i, o in enumerate(ops):
            if len(o[1]) == 1 and i <= last.get(o[1][0], -1):
                pre[o[1][0]].append(o)
            else:
                rest.append(o)
        for k, p, M in rest[::-1]:
            O = _apply(O, M.T, p, n, 0)
        W = O.reshape(1, -1)
        for q in range(n):
            v = np.zeros((len(X), 4), complex)
            v[:, 0] = 1
            for k, p, M in pre[q]:
                if k == "enc":
                    a = _enc_angle(M, X)
                    v = v * np.stack([np.ones(len(X)), np.exp(1j * a), np.exp(-1j * a), np.ones(len(X))], 1)
                else:
                    v = v @ M.T
            W = (
                np.einsum(
                    "mi,mij->mj",
                    v,
                    np.broadcast_to(W.reshape(W.shape[0], 4, -1), (len(X), 4, W.size // (W.shape[0] * 4))),
                )
                if q
                else np.tensordot(v, W.reshape(4, -1), axes=(1, 0))
            )
        return W[:, 0].real
    for s in range(0, len(X), chunk):
        A = X[s : s + chunk]
        m = len(A)
        v = np.zeros((m,) + (4,) * n, complex)
        v[(slice(None),) + (0,) * n] = 1
        for k, p, M in ops:
            if k == "enc":
                a = _enc_angle(M, A)
                D = np.stack([np.ones(m), np.exp(1j * a), np.exp(-1j * a), np.ones(m)], 1)
                sh = [m] + [1] * n
                sh[1 + p[0]] = 4
                v = v * D.reshape(sh)
            else:
                v = _apply(v, M, p, n, 1)
        for q in range(n):
            v = np.tensordot(v, obs if q == r else one, axes=(1, 0))
        out[s : s + chunk] = v.real
    return out
