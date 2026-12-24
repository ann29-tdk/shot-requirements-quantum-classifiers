import argparse, json, os, sys
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results", "ibm")
ENC, RY, RZ, CX = 0, 1, 2, 3


def circuit(m):
    th = ParameterVector("t", m["n"])
    q = QuantumCircuit(m["n"], 1)
    for kind, a, b in m["ops"]:
        if kind == ENC:
            q.ry(th[b], a)
        elif kind == RY:
            q.ry(m["params"][b], a)
        elif kind == RZ:
            q.rz(m["params"][b], a)
        else:
            q.cx(a, b)
    q.measure(0, 0)
    return q, th


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--backend")
    a.add_argument("--shots", type=int, default=4096)
    a.add_argument("--simulate", action="store_true")
    a = a.parse_args()
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    if a.simulate:
        from qiskit_ibm_runtime.fake_provider import FakeFez

        backend = FakeFez()
    else:
        service = QiskitRuntimeService()
        backend = service.backend(a.backend) if a.backend else service.least_busy(operational=True, simulator=False)
    models = json.load(open(os.path.join(HERE, "models.json")))
    pubs, gates = [], []
    for m in models:
        q, th = circuit(m)
        best = min(
            (transpile(q, backend, optimization_level=3, seed_transpiler=s) for s in range(8)),
            key=lambda c: c.num_nonlocal_gates(),
        )
        gates.append(best.num_nonlocal_gates())
        order = [int(p.name[p.name.index("[") + 1 : -1]) for p in best.parameters]
        pubs.append((best, np.asarray(m["angles"])[:, order], a.shots))
    print(backend.name, "two-qubit gates:", gates)
    options = {"simulator": {"seed_simulator": 1}} if a.simulate else None
    job = SamplerV2(mode=backend, options=options).run(pubs)
    print("job", job.job_id(), file=sys.stderr, flush=True)
    res = job.result()
    out = {}
    for m, r in zip(models, res):
        reg = next(iter(r.data.values()))
        bits = np.unpackbits(np.asarray(reg.array, np.uint8), axis=-1)[..., -1]
        out["bits_" + m["task"]] = np.packbits(bits, axis=1)
    os.makedirs(OUT, exist_ok=True)
    f = os.path.join(OUT, "shots_%s.npz" % backend.name)
    np.savez_compressed(f, shots=a.shots, backend=backend.name, gates=gates, job=str(job.job_id()), **out)
    print(len(models), "circuits", [len(m["angles"]) for m in models], "inputs", a.shots, "shots per input")
    if not a.simulate:
        print("usage:", job.metrics().get("usage"))


if __name__ == "__main__":
    main()
