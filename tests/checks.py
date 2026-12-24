import os, sys
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize
from scipy.special import betainc, betaln
from scipy.stats import binom

from src.simulator import core as K

A, W = 0.01, 0.8
bad = 0


def report(name, ok, detail=""):
    global bad
    bad += not ok
    print(f"{name:<62}{detail:<34}{'PASS' if ok else 'FAIL'}")


def recursion_against_simulation(runs=40000, T=1024):
    rng = np.random.default_rng(1)
    for p, q, w in ((0.6, 0.6, 0.8), (0.7, 0.5, 0.0), (0.65, 0.85, 0.8)):
        up, dn = K.mixture_tables(T)
        t = np.arange(1, T + 1)
        L = np.log(1 / A)
        n = np.empty(runs)
        y = np.zeros(runs)
        for r in range(runs):
            h = np.cumsum(rng.random(T) < p)
            kp, km = up[t, h], dn[t, h]
            if w > 0:
                kp = np.logaddexp(np.log(w) + h * np.log(2 * q) + (t - h) * np.log(2 * (1 - q)), np.log(1 - w) + kp)
            hit = (kp >= L) | (km >= L)
            i = int(hit.argmax()) if hit.any() else T - 1
            n[r] = i + 1
            if hit.any():
                y[r] = 1 if kp[i] >= L else -1
        o = K.bet_shots(p, q, w, A, T)[0]
        z = abs(n.mean() - o[0]) / (n.std() / np.sqrt(runs))
        e = abs((y == 1).mean() - o[1])
        report(
            f"recursion against {runs:,} runs, p={p}, q={q}, w={w}",
            z < 4 and e < 0.005,
            f"{n.mean():.2f} and {o[0]:.2f} shots",
        )


def best_bet():
    rng = np.random.default_rng(1)
    attained, below, found, cases = 0.0, 0.0, 0.0, 0
    while cases < 100:
        k = rng.integers(3, 9)
        s = rng.uniform(-1, 1, k)
        P = rng.dirichlet(np.ones(k))
        if P @ s <= 0.02 or s.min() > -0.2:
            continue
        cases += 1
        lam = brentq(lambda l: (P * s / (1 + l * s)).sum(), 0, -1 / s.min() * (1 - 1e-12))
        G = (P * np.log1p(lam * s)).sum()
        Q = P / (1 + lam * s)
        attained = max(attained, abs(Q.sum() - 1), abs(Q @ s), abs((P * np.log(P / Q)).sum() - G))
        r = minimize(
            lambda z: (P * np.log(P / np.maximum(z, 1e-15))).sum(),
            np.full(k, 1 / k),
            jac=lambda z: -P / np.maximum(z, 1e-15),
            bounds=[(1e-12, 1)] * k,
            constraints=[{"type": "eq", "fun": lambda z: z.sum() - 1}, {"type": "ineq", "fun": lambda z: -(z @ s)}],
            method="SLSQP",
            options=dict(maxiter=1000, ftol=1e-14),
        )
        below = max(below, G - r.fun)
        found = max(found, abs(r.fun - G) if r.success else 0)
    report("Lemma 1, the law in its proof attains the maximum", attained < 1e-10, f"error {attained:.1e}")
    report("Lemma 1, no law below it in a numerical search", below < 1e-9 and found < 1e-7, f"difference {found:.1e}")


def level():
    worst = max(
        K.bet_shots(0.5001, q, w, A, 4096)[0, 2]
        for q in (0.05, 0.3, 0.45, 0.55, 0.7, 0.95)
        for w in (0.0, 0.5, 0.8, 1.0)
    )
    report("Theorem 1, largest probability of a wrong answer", worst <= A, f"{100 * worst:.3f}%")


def floor_and_price():
    p = np.linspace(0.6, 0.98, 39)
    T = 4096
    ok2 = ok3 = okh = True
    for r in (0.5, 1.0, 1.4):
        q = np.clip(0.5 + r * (p - 0.5), None, 0.99)
        g = p * np.log(2 * q) + (1 - p) * np.log(2 * (1 - q))
        use = g > 1e-3
        x, y, z = K.bet_shots(p, q, 1.0, A, T), K.bet_shots(p, q, W, A, T), K.bet_shots(p, 0.5, 0, A * (1 - W), T)
        full = use & (x[:, 3] < 1e-6)
        L = np.log(1 / A)
        ok3 &= bool(((x[:, 0] >= L / g - 1e-6) & (x[:, 0] <= (L + np.log(2 * q)) / g + 1e-6))[full].all())
        okh &= bool(
            (
                y[:, 0]
                <= np.minimum(np.where(use, (L + np.log(1 / W) + np.log(2 * q)) / np.where(use, g, 1), np.inf), z[:, 0])
                + 1e-6
            ).all()
        )
        for v in (x, y):
            e = v[:, 3] <= 1 - 2 * A
            ok2 &= bool((v[e, 0] >= K.certificate_nats(A, v[e, 3]) / K.kl(p[e], 0.5) - 1e-6).all())
    report("Theorem 2, no rule below the floor", ok2)
    report("Theorem 3, both bounds", ok3)
    report("bound for the hedged bet", okh)


def noise_threshold():
    mu = np.linspace(1e-3, 0.99999, 20000)
    e = -np.log(1 - mu**2) / (2 * mu * np.arctanh(mu))
    p, q, eta, m = 0.5 + 0.7 * 0.3, 0.8, 0.7, 0.6
    ok = bool((np.diff(e) > -1e-12).all()) and abs(e[0] - 0.5) < 1e-4
    report("Corollary 3, threshold rises from one half", ok, f"{e[0]:.4f} to {e[-1]:.4f}")
    d = abs(p * np.log(2 * q) + (1 - p) * np.log(2 * (1 - q)) - (0.5 * np.log(1 - m * m) + eta * m * np.arctanh(m)))
    report("Corollary 3, growth rate", d < 1e-12, f"difference {d:.1e}")


def lag():
    worst = -9
    for t in range(1, 1025):
        h = np.arange((t + 1) // 2, t + 1)
        x = h / t
        k = (
            np.log(2)
            + t * np.log(2)
            + betaln(h + 0.5, t - h + 0.5)
            - np.log(np.pi)
            + np.log(1 - betainc(h + 0.5, t - h + 0.5, 0.5))
        )
        worst = max(worst, (t * K.kl(x, 0.5) - k - (0.5 * np.log(t) + np.log(2))).max())
    report("lag of the bettor without a surrogate, bound", worst <= 0, f"largest excess {worst:.3f}")


def square_root_law():
    C = np.log(100) + np.log(1 / W)
    sg = 0.2
    f = lambda x: 2 / (sg * np.sqrt(2 * np.pi)) * np.exp(-x * x / 2 / sg**2)
    T = 1e7
    x = np.sqrt(C / 2 / T)
    a = quad(lambda u: T * f(u), 0, x)[0]
    b = quad(lambda u: C / 2 / u**2 * f(u), x, 5 * sg, limit=500)[0]
    r = (a + b) / (f(0) * np.sqrt(2 * C * T))
    report(
        "Proposition 1, bill over prediction at a cap of 10^7",
        abs(r - 1) < 0.01 and abs(a / (a + b) - 0.5) < 0.01,
        f"{r:.4f}, share {a / (a + b):.4f}",
    )


def constants():
    c = float(K.certificate_nats(A))
    m = next(m for m in range(1, 1000) if binom.cdf(0, m, (1 - A) * 0.01) <= 0.05)
    n = int(np.ceil(np.log(0.05) / np.log(0.99)))
    report(
        "certificate, smallest bill, audit sizes",
        (round(c, 2), round(c / np.log(2), 1), n, m) == (4.5, 6.5, 299, 302),
        f"{c:.3f} nats, {c / np.log(2):.2f} shots, {n}, {m}",
    )


def exact_surrogate():
    rng = np.random.default_rng(3)
    worst = 0
    for n, L in ((4, 1), (3, 2)):
        ops, k = K.circuit(n, L, 2)
        par = rng.uniform(-np.pi, np.pi, k)
        f = lambda X: K.forward(n, ops, par, X)[:, 0]
        c = K.fourier_coefficients(f, n, L)
        X = rng.uniform(-np.pi, np.pi, (50, n))
        worst = max(worst, abs(K.fourier_eval(c, X, L) - f(X)).max())
    report("exact surrogate against the circuit", worst < 1e-12, f"difference {worst:.1e}")


def pennylane():
    try:
        import pennylane as qml
    except ImportError:
        print("PennyLane is not installed, its comparison was skipped")
        return
    rng = np.random.default_rng(4)
    n = 4
    ops, k = K.circuit(n, 2, 2)
    par, x = rng.uniform(-np.pi, np.pi, k), rng.uniform(-np.pi, np.pi, n)
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def f(par, x):
        for kind, a, b in ops:
            if kind == K.ENC:
                qml.RY(x[b], wires=int(a))
            elif kind == K.CX:
                qml.CNOT(wires=[int(a), int(b)])
            else:
                (qml.RY if kind == K.RY else qml.RZ)(par[b], wires=int(a))
        return [qml.expval(qml.PauliZ(j)) for j in range(n)]

    d = abs(np.array([float(v) for v in f(par, x)]) - K.forward(n, ops, par, x[None])[0]).max()
    report("circuit simulator against PennyLane", d < 1e-12, f"difference {d:.1e}")


def audit(runs=200000, m=500, eps=0.01, delta=0.05):
    rng = np.random.default_rng(12)
    ok = np.arange(m + 1) <= binom.ppf(delta, m, (1 - A) * eps) - 1
    assert binom.cdf(np.flatnonzero(ok).max(), m, (1 - A) * eps) <= delta
    worst = 0.0
    for k in (0, 1, 4, 9):
        risk = 1.0001 * eps * np.minimum(np.arange(1, 11), k + 1) / (k + 1)
        step = np.diff(np.r_[0, risk]) * (1 - A)
        M = np.cumsum(rng.multinomial(m, np.r_[step, 1 - step.sum()], runs)[:, :10], 1)
        last = np.where(ok[M].all(1), 10, ok[M].argmin(1)) - 1
        worst = max(worst, ((last >= 0) & (risk[last] > eps)).mean())
    report("Theorem 4, audits that accept a risk above the limit", worst <= delta, f"{100 * worst:.2f}% of 5% allowed")


def many_classes():
    from src.analysis.four_classes import pair_rate

    rng = np.random.default_rng(6)
    T, L = 1024, 1 / A
    p, runs = np.array([0.5, 0.3, 0.12, 0.08]), 3000
    J, js = len(p), 0
    n, right = np.empty(runs), 0
    for r in range(runs):
        c, dead = np.zeros(J), np.zeros(J, bool)
        cap, sur = np.ones(J), np.ones(J)
        for t, o in enumerate(rng.choice(J, T, p=p), 1):
            for k in range(J):
                rivals = [j for j in range(J) if j != k]
                lead = max(rivals, key=lambda j: (c[j], -j))
                q = max((c[lead] + 0.5) / (c[lead] + c[k] + 1), 0.5)
                cap[k] *= 2 * q if o == lead else 2 * (1 - q) if o == k else 1
                if k != js:
                    s = p[js] + p[k]
                    sur[k] *= 2 * p[js] / s if o == js else 2 * p[k] / s if o == k else 1
            c[o] += 1
            E = np.where(np.arange(J) == js, cap, W * sur + (1 - W) * cap)
            dead |= E >= L
            if dead.sum() >= J - 1:
                break
        n[r] = t
        right += dead.sum() == J - 1 and not dead[0]
    m = K.multi_shots(p, p, W, 1, A, T, 40000, 1)
    z = abs(n.mean() - m[0]) / (n.std() / np.sqrt(runs))
    report(
        "strike-off rule against a second program, four classes",
        z < 4 and right / runs > 0.98,
        f"{n.mean():.1f} and {m[0]:.1f} shots",
    )
    worst, low = 0.0, np.inf
    for i in range(80):
        J = rng.integers(3, 7)
        x = rng.dirichlet(np.ones(J))
        x[1] = x[0] * (1 + rng.choice([1e-6, 0.02, 0.1]))
        x = x / x.sum()
        q = np.clip(rng.dirichlet(np.ones(J)), 1e-3, 1)
        worst = max(worst, K.multi_shots(x, q / q.sum(), rng.choice([0, 0.8, 1.0]), 1, A, T, 10000, i)[2])
    report(
        "Theorem 5, largest probability of a wrong answer", worst < A + 3 * np.sqrt(A / 10000), f"{100 * worst:.2f}%"
    )
    for i in range(60):
        x = rng.dirichlet(np.ones(rng.integers(3, 7)) * 0.7)
        rate = pair_rate(x[None])[0]
        o = K.multi_shots(x, x, 1.0, 1, A, T, 20000, i)
        if o[3] < 1 - 2 * A and rate > 0.01:
            low = min(low, (o[0] + 4 * o[4] / np.sqrt(20000)) / (K.kl(1 - A - o[3], A) / rate))
    report("Theorem 5, no rule below the floor", low > 1, f"smallest ratio {low:.3f}")


def several_settings():
    from src.analysis.two_settings import best_design, floor_rate, shot

    rng = np.random.default_rng(7)
    off, gap, other, r1, r2 = 0.0, [], -np.inf, [], []

    def growth(law, val, lam, nu, psi):
        x = [np.maximum((nu[l] + lam * val[l]) / psi[l], 1e-300) for l in (0, 1)]
        return sum(psi[l] * (law[l] @ np.log(x[l])) for l in (0, 1))

    for _ in range(300):
        k = rng.choice([3, 8, 16])
        law = [rng.dirichlet(np.ones(k) * rng.choice([0.3, 1, 5])) for _ in range(2)]
        val = [np.sort(rng.uniform(-1, 1, k)) * rng.choice([0.2, 1]) for _ in range(2)]
        m = [law[l] @ val[l] for l in (0, 1)]
        g, u = rng.uniform(-1, 1, 2), rng.uniform(0.1, 0.9)
        pr, s = shot(law, val, list(g), np.array([u, 1 - u]))
        off = max(off, abs(pr @ s - sum(m)))
        if sum(m) < 0:
            val, m = [-v for v in val], [-x for x in m]
        if sum(m) < 1e-3 or val[0].min() + val[1].min() > -0.05:
            continue
        rate, lam, nu, psi = best_design(law, val)
        off = max(off, abs(rate - growth(law, val, lam, nu, psi)))
        gap.append(floor_rate(law, val) / rate - 1)
        for _ in range(30):
            q, n = rng.uniform(0.02, 0.98), nu[0] + rng.normal(0, 0.1)
            x = lam * np.exp(rng.normal(0, 0.3))
            if n + x * val[0].min() >= 0 and 1 - n + x * val[1].min() >= 0:
                other = max(other, growth(law, val, x, [n, 1 - n], [q, 1 - q]) / rate - 1)
    for mu in (3e-2, 3e-3):
        a, b = [], []
        for _ in range(20):
            law = [rng.dirichlet(np.ones(8) * 3) for _ in range(2)]
            val = [np.sort(rng.uniform(-1, 1, 8)) for _ in range(2)]
            val = [v - law[l] @ v + mu / 2 for l, v in enumerate(val)]
            sd = np.array([np.sqrt(law[l] @ val[l] ** 2 - mu**2 / 4) for l in (0, 1)])
            rate, _, _, psi = best_design(law, val)
            a.append(abs(rate / (mu**2 / (2 * sd.sum() ** 2)) - 1))
            b.append(abs(psi[0] - sd[0] / sd.sum()))
        r1.append(max(a))
        r2.append(max(b))
    report("Theorem 6, mean of the score and rate of the best bet", off < 1e-7, f"difference {off:.1e}")
    report(
        "Theorem 6, rate of the best bet against the definition",
        -1e-6 < min(gap) and max(gap) < 0.02,
        f"{1e4 * np.median(gap):.1f}e-4, at most {max(gap):.1e}",
    )
    report("Theorem 6, no other bet grows faster", other < 1e-6, f"best of the others {100 * other:.2f}%")
    report(
        "Theorem 6, limit of the rate, means 0.03 and 0.003",
        r1[0] < 0.06 and r1[1] < 0.006,
        f"{100 * r1[0]:.1f}%, {100 * r1[1]:.2f}%",
    )
    report(
        "Theorem 6, limit of the shares, means 0.03 and 0.003",
        r2[0] < 0.02 and r2[1] < 0.002,
        f"{r2[0]:.4f}, {r2[1]:.5f}",
    )


def two_settings_program(runs=3000):
    from src.analysis.two_settings import best_design, shot

    rng = np.random.default_rng(13)
    T, L, f = 1024, 1 / A, 10 ** (-2.5 + 2.5 * (np.arange(24) + 0.5) / 24)
    val = [np.array([-0.5, 0.1, 0.5]), np.array([-0.5, -0.2, 0.4])]
    law = [np.array([0.5, 0.15, 0.35]), np.array([0.5, 0.3, 0.2])]
    _, lam, nu, psi = best_design(law, [-v for v in val])
    half = np.array([0.5, 0.5])
    pr, s = shot(law, val, [0, 0], half)
    lam0 = K.kinf(pr, s, s.min(), s.max())[1]
    plans = {"design": (-lam, (psi - nu) / -lam, psi, True), "stake alone": (lam0, np.zeros(2), half, False)}
    for name, (lq, mu, ps, learn) in plans.items():
        n = np.empty(runs)
        for r in range(runs):
            up, dn, q = np.ones(24), np.ones(24), 1.0
            cnt, tot = np.zeros(2), np.zeros(2)
            for t in range(1, T + 1):
                m = tot / (cnt + 1) if learn else np.zeros(2)
                ends = [m.sum() + (e - m[l]) / ps[l] for l in (0, 1) for e in (val[l].min(), val[l].max())]
                l = int(rng.random() >= ps[0])
                o = val[l][np.searchsorted(np.cumsum(law[l]), rng.random())]
                x = m.sum() + (o - m[l]) / ps[l]
                up *= 1 + f / -min(ends) * x
                dn *= 1 - f / max(ends) * x
                q *= 1 + lq * (mu.sum() + (o - mu[l]) / ps[l])
                cnt[l] += 1
                tot[l] += o
                if up.mean() >= L or W * q + (1 - W) * dn.mean() >= L:
                    break
            n[r] = t
        o = K.settings_shots(law, val, ps[0], mu, lq, W, int(learn), A, T, 40000, seed=3)
        z = abs(n.mean() - o[0]) / (n.std() / np.sqrt(runs))
        report(
            f"two settings against a second program, {name}",
            z < 4 and o[2] > 0.95,
            f"{n.mean():.1f} and {o[0]:.1f} shots",
        )


def learning():
    from ibm.noise_models.learned_shrinkage import online

    rng = np.random.default_rng(8)
    p = np.clip(0.5 + rng.uniform(-0.5, 0.5, 300), 0.001, 0.999)
    worst = max(online(p, 0.5 + e * (p - 0.5), rng)[2] for e in (0.13, 0.5, 0.77, 1.0))
    report(
        "Proposition 3, shortfall over 300 inputs", worst <= np.log(50) + 1e-9, f"{worst:.3f} of {np.log(50):.3f} nats"
    )


def running_audit(runs=20000, N=2000, psi=0.1, delta=0.05):
    rng = np.random.default_rng(9)
    kap = (1 - np.exp(-2)) * (1 - A) * psi
    worst = 0.0
    for plan in ("always wrong", "wrong until the first disagreement", "wrong at random"):
        E, D, broken = np.zeros(runs), np.zeros(runs), np.zeros(runs, bool)
        for _ in range(N):
            w = np.ones(runs, bool) if plan == "always wrong" else D == 0 if plan[6] == "u" else rng.random(runs) < 0.3
            E += w
            D += w & (rng.random(runs) < psi * (1 - A))
            broken |= E > (2 * D + np.log(1 / delta)) / kap
        worst = max(worst, broken.mean())
    report("Theorem 7, share of streams that break the bound", worst <= delta, f"{100 * worst:.2f}% of 5% allowed")


def planned_batches(runs=200000, T=1024):
    rng = np.random.default_rng(11)
    worst, wrong = 0.0, 0.0
    for times, p in (((16, 64, 256, T), 0.62), ((45, T), 0.55), ((8, 32, 128, T), 0.9), ((23, 91, 362, T), 0.5)):
        u, l, look, _ = K.group_sequential_bounds(list(times), A, T)
        o = K.fixed_shots(p, u, l, look, T)[0]
        h, shots, batches = np.zeros(runs, int), np.zeros(runs), np.zeros(runs)
        answer, open_, last = np.zeros(runs), np.ones(runs, bool), 0
        for t in times:
            h[open_] += rng.binomial(t - last, p, open_.sum())
            shots[open_], last = t, t
            batches[open_] += 1
            answer[open_ & (h >= u[t])], answer[open_ & (h <= l[t])] = 1, -1
            open_ &= answer == 0
        for x, y in ((shots, o[0]), (batches, o[5]), (answer == 1, o[1]), (answer == -1, o[2]), (open_, o[3])):
            worst = max(worst, abs(x.mean() - y) / max(x.std() / np.sqrt(runs), 1e-6))
        wrong = max(wrong, o[2])
    report("planned batches against 200,000 simulated runs", worst < 4 and wrong <= A, f"largest z score {worst:.1f}")


def stream_program(runs=400, N=3000, T0=1000):
    rng = np.random.default_rng(12)
    m = 60
    conf = rng.uniform(0, 0.5, m)
    wrong = np.stack([np.zeros(m, int), (rng.random(m) < 0.1).astype(int)], 1)
    dis = np.where(wrong == 1, 0.995, rng.uniform(0, 0.02, (m, 2)))
    shots = rng.uniform(10, 300, (m, 2))
    eps, start, step, theta = 0.05, 800, 0.05, 2.0
    worst = 0.0
    for psi in (0.0, 0.3):
        kap = (1 - A) * psi * (1 - np.exp(-theta))
        slow, fast = np.empty((runs, 5)), np.empty((runs, 5))
        for r in range(runs):
            c, handed, missed, cost, served, over = 0.1, 0, 0, 0.0, 0, False
            for i, x in enumerate(rng.integers(0, m, N), 1):
                late, limit = int(i > T0), eps * max(i, start)
                trusted = conf[x] >= c and (psi == 0 or (theta * missed + np.log(20)) / kap + 1 <= limit)
                if trusted:
                    served += 1
                    handed += wrong[x, late]
                if not trusted or rng.random() < psi:
                    cost += shots[x, late]
                    if trusted and rng.random() < dis[x, late]:
                        missed, c = missed + 1, c + step
                over |= handed > limit
            slow[r] = cost / N, served / N, handed, over, missed
            out, track = np.empty(6), np.empty(1)
            K._l.stream(
                m,
                conf,
                wrong.astype(np.int32).copy(),
                dis.copy(),
                shots.copy(),
                N,
                T0,
                psi,
                theta,
                np.log(20),
                eps,
                start,
                A,
                0.1,
                step,
                r + 1,
                1,
                track,
                out,
            )
            fast[r] = out[:5]
        sd = np.sqrt((slow.var(0) + fast.var(0)) / runs)
        worst = max(worst, (abs(slow.mean(0) - fast.mean(0)) / np.maximum(sd, 1e-6)).max())
    report("streams with an audit against a second program", worst < 4, f"largest z score {worst:.1f}")


def fast_gradient():
    rng = np.random.default_rng(10)
    n, B = 10, 24
    ops, k = K.circuit(n, 1, 3)
    par, x, y = rng.uniform(-3, 3, k), rng.uniform(-3, 3, (B, n)), rng.integers(0, 2, B).astype(float)
    p = (1 - K.forward(n, ops, par, x)[:, 0]) / 2
    g = np.zeros((B, n))
    g[:, 0] = -0.5 * (p - y) / (p * (1 - p)) / B
    a, b = K.grad(n, ops, par, x, g)
    _, c, d = K.ring_loss_grad(n, 3, par, x, y)
    e = max(abs(a - c).max() / abs(a).max(), abs(b - d).max() / abs(b).max())
    report("fast gradient for wide circuits", e < 1e-5, f"relative difference {e:.1e}")


def recorded_shots(inputs=300, T=1024):
    import datetime, pickle, tempfile
    from ibm.recorded_shots import reader, replay_recorded as R

    from ibm.hardware import replay

    shots = dict(counts={"0x0": 3, "0x3": 1}, memory=["0x0", "0x3", "0x0", "0x0"])
    d = dict(name="x", ok=True, none=None, time=7.5, results=[dict(data=shots, label=[["c", 0]])], pair=(1, (2, "a")))
    with tempfile.TemporaryDirectory() as folder:
        f = os.path.join(folder, "a.p")
        with open(f, "wb") as h:
            pickle.dump(dict(d, date=datetime.datetime(2021, 2, 9)), h)
        e = reader.plain(f)
    report("reader of the recorded files", e.pop("date")[:2] == ["object", "datetime.datetime"] and e == d)
    rng = np.random.default_rng(12)
    x = rng.choice([-0.25, 0.25, 0.5], inputs)
    bits = (rng.random((inputs, T)) < 0.5 + 0.4 * x[:, None]).astype(int)
    c = np.cumsum(bits, 1, dtype=np.int32)
    n, a, _ = R.learned(c, 0.5 + x, range(inputs))
    logw, off = np.full(len(R.ETA), -np.log(len(R.ETA))), 0
    for i in range(inputs):
        p = np.clip([0.5 + x[i]], 1e-9, 1 - 1e-9)
        for w in (0.0, 0.8, 1.0):
            u, v, _ = R.stop(c[[i]], *R.bounds(p[0], w))
            off += (u[0], v[0]) != replay.read(bits[i], p, np.zeros(1), w)[:2]
        q = np.clip(0.5 + R.ETA * x[i], 1e-6, 1 - 1e-6)
        r = replay.read(bits[i], q, logw, 0.8)
        off += (n[i], a[i]) != r[:2]
        logw = logw + r[2] * np.log(2 * q) + (r[0] - r[2]) * np.log(2 * (1 - q))
        logw -= replay.lse(logw)
    report("replay of recorded shots against a second program", off == 0, f"{off} of {4 * inputs} differ")


if __name__ == "__main__":
    exact_surrogate()
    pennylane()
    best_bet()
    level()
    floor_and_price()
    noise_threshold()
    lag()
    square_root_law()
    constants()
    audit()
    many_classes()
    several_settings()
    two_settings_program()
    learning()
    running_audit()
    planned_batches()
    stream_program()
    fast_gradient()
    recorded_shots()
    recursion_against_simulation()
    print("all checks passed" if not bad else f"{bad} checks failed")
    sys.exit(bad > 0)
