import ctypes as C, os, subprocess
import numpy as np
from scipy.special import betaln, betainc, betaincc

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.join(HERE, "qcore.so")
if not os.path.exists(SO) or os.path.getmtime(SO) < os.path.getmtime(os.path.join(HERE, "qcore.c")):
    subprocess.run(
        [
            "gcc",
            "-O3",
            "-march=native",
            "-ffast-math",
            "-shared",
            "-fPIC",
            "-o",
            SO,
            os.path.join(HERE, "qcore.c"),
            "-lm",
        ],
        check=True,
    )
_l = C.CDLL(SO)
D = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
I = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
_l.q_forward.argtypes = [C.c_int, C.c_int, I, D, D, C.c_int, D, C.c_void_p]
_l.q_grad.argtypes = [C.c_int, C.c_int, I, D, C.c_int, D, C.c_int, D, D, D]
_l.q_grad_diag.argtypes = [C.c_int, C.c_int, I, D, C.c_int, D, C.c_int, D, D, D]
_l.mix_bounds.argtypes = [C.c_int, C.c_int, D, D, C.c_double, C.c_double, D, D, I, I]
_l.stop_dp_t.argtypes = [C.c_int, D, I, I, D]
_l.multi_mc.argtypes = [
    C.c_int,
    D,
    C.c_int,
    D,
    C.c_double,
    C.c_int,
    C.c_double,
    C.c_int,
    C.c_int,
    D,
    C.c_uint64,
    D,
]
_l.ring_loss_grad.argtypes = [C.c_int, C.c_int, D, D, D, C.c_int, C.c_int, D, D]
_l.ring_loss_grad.restype = C.c_double
_l.ring_forward.argtypes = [C.c_int, C.c_int, D, D, C.c_int, D]
_l.settings_mc.argtypes = [
    C.c_int,
    D,
    D,
    D,
    D,
    C.c_int,
    C.c_double,
    D,
    C.c_double,
    C.c_double,
    C.c_int,
    C.c_double,
    C.c_int,
    C.c_int,
] + [C.c_uint64, D]
_l.stream.argtypes = [C.c_int, D, I, D, D, C.c_int, C.c_int] + [C.c_double] * 8 + [C.c_uint64, C.c_int, D, D]
_l.bet_batch.argtypes = [C.c_int, C.c_int, D, D, C.c_double, D, D, D, I, D]
_l.fixed_batch.argtypes = [C.c_int, C.c_int, D, I, I, I, D]
_l.bet_bounds.argtypes = [C.c_int, C.c_double, C.c_double, C.c_double, D, D, I, I]
_l.score_mc.argtypes = [
    C.c_int,
    D,
    D,
    C.c_double,
    C.c_double,
    C.c_int,
    C.c_double,
    C.c_double,
    C.c_double,
    C.c_int,
    C.c_int,
    C.c_uint64,
    D,
]
_l.kinf_side.argtypes = [C.c_int, D, D, C.c_double, C.c_int, C.POINTER(C.c_double)]
_l.kinf_side.restype = C.c_double
_l.growth.argtypes = [C.c_int, D, D, C.c_double]
_l.growth.restype = C.c_double

ENC, RY, RZ, CX = 0, 1, 2, 3


def circuit(n, L, depth):
    ops, k = [], 0
    for _ in range(L):
        for q in range(n):
            ops.append((ENC, q, q))
        for _ in range(depth):
            for q in range(n):
                ops += [(RZ, q, k), (RY, q, k + 1), (RZ, q, k + 2)]
                k += 3
            for q in range(n):
                ops.append((CX, q, (q + 1) % n))
    return np.array(ops, np.int32), k


def forward(n, ops, par, ang, probs=False, chunk=64):
    ang = np.asarray(ang, float)
    m = len(ang)
    ez = np.empty((m, n))
    pr = np.empty((m, 2**n)) if probs else None
    for i in range(0, m, chunk):
        a = np.ascontiguousarray(ang[i : i + chunk].T)
        B = a.shape[1]
        e = np.empty((n, B))
        P = np.empty((2**n, B)) if probs else None
        _l.q_forward(n, len(ops), ops, par, a, B, e, P.ctypes.data if probs else None)
        ez[i : i + chunk] = e.T
        if probs:
            pr[i : i + chunk] = P.T
    return (ez, pr) if probs else ez


def grad(n, ops, par, ang, g):
    a = np.ascontiguousarray(np.asarray(ang, float).T)
    G = np.ascontiguousarray(np.asarray(g, float).T)
    dp = np.empty(len(par))
    da = np.empty_like(a)
    _l.q_grad(n, len(ops), ops, par, len(par), a, a.shape[1], G, dp, da)
    return dp, da.T


def grad_diag(n, ops, par, ang, diag):
    a = np.ascontiguousarray(np.asarray(ang, float).T)
    dp = np.empty(len(par))
    da = np.empty_like(a)
    _l.q_grad_diag(n, len(ops), ops, par, len(par), a, a.shape[1], np.ascontiguousarray(diag.T), dp, da)
    return dp, da.T


def ring_loss_grad(n, depth, par, ang, y, chunk=8):
    m, dp, da, loss = len(y), np.zeros(len(par)), np.empty((len(y), n)), 0.0
    for i in range(0, m, chunk):
        a = np.ascontiguousarray(ang[i : i + chunk].T)
        g, h = np.empty(len(par)), np.empty_like(a)
        yy = np.ascontiguousarray(y[i : i + chunk].astype(float))
        loss += _l.ring_loss_grad(n, depth, par, a, yy, a.shape[1], m, g, h)
        dp += g
        da[i : i + chunk] = h.T
    return loss, dp, da


def ring_forward(n, depth, par, ang, chunk=8):
    out = np.empty(len(ang))
    for i in range(0, len(ang), chunk):
        a = np.ascontiguousarray(ang[i : i + chunk].T)
        z = np.empty(a.shape[1])
        _l.ring_forward(n, depth, par, a, a.shape[1], z)
        out[i : i + chunk] = z
    return out


_tab = {}


def mixture_tables(T):
    if T in _tab:
        return _tab[T]
    t = np.arange(T + 1)[:, None]
    h = np.arange(T + 1)[None, :]
    h2 = np.minimum(h, t)
    a, b = h2 + 0.5, t - h2 + 0.5
    base = t * np.log(2) + betaln(a, b) - betaln(0.5, 0.5) + np.log(2)
    with np.errstate(divide="ignore"):
        up = base + np.log(np.maximum(betaincc(a, b, 0.5), 1e-300))
        dn = base + np.log(np.maximum(betainc(a, b, 0.5), 1e-300))
    _tab[T] = (np.ascontiguousarray(up), np.ascontiguousarray(dn))
    return _tab[T]


def every(T):
    x = np.ones(T + 1, np.int32)
    x[0] = 0
    return x


def looks(T, times):
    x = np.zeros(T + 1, np.int32)
    x[np.asarray(times)] = 1
    x[T] = 1
    return x


SEVEN = [16, 32, 64, 128, 256, 512, 1024]


def bet_shots(p, q, w, alpha=0.01, T=1024, look=None, thr=None):
    p = np.ascontiguousarray(np.atleast_1d(p).astype(float))
    q = np.ascontiguousarray(np.broadcast_to(np.asarray(q, float), p.shape).copy())
    q = np.clip(q, 1e-9, 1 - 1e-9)
    up, dn = mixture_tables(T)
    out = np.empty((len(p), 6))
    if w == 0:
        q = np.full(len(p), 0.5)
    th = (
        np.full(len(p), np.log(1 / alpha))
        if thr is None
        else np.ascontiguousarray(np.broadcast_to(np.asarray(thr, float), p.shape).copy())
    )
    _l.bet_batch(len(p), T, p, q, float(w), th, up, dn, every(T) if look is None else look, out)
    return out


def fixed_shots(p, up, lo, look, T=1024):
    p = np.ascontiguousarray(np.atleast_1d(p).astype(float))
    out = np.empty((len(p), 6))
    _l.fixed_batch(len(p), T, p, up, lo, look, out)
    return out


def hoeffding_bounds(times, alpha=0.01, T=1024):
    up = np.full(T + 1, T + 2, np.int32)
    lo = np.full(T + 1, -1, np.int32)
    K = len(times)
    for t in times:
        e = np.sqrt(np.log(2 * K / alpha) / (2 * t))
        up[t] = int(np.floor(t * (0.5 + e))) + 1
        lo[t] = int(np.ceil(t * (0.5 - e))) - 1
    return up, lo, looks(T, times)


def group_sequential_bounds(times, alpha=0.01, T=1024):
    from scipy.stats import binom

    K = len(times)
    up = np.full(T + 1, T + 2, np.int32)
    lo = np.full(T + 1, -1, np.int32)
    a = np.array([1.0])
    t0 = 0
    spent = 0.0
    for k, t in enumerate(times, 1):
        a = np.convolve(a, binom.pmf(np.arange(t - t0 + 1), t - t0, 0.5))
        t0 = t
        tail = np.cumsum(a[::-1])
        j = np.searchsorted(tail, k * alpha / K - spent, side="right")
        if j:
            spent += tail[j - 1]
            up[t] = t - j + 1
            lo[t] = j - 1
            a[t - j + 1 :] = 0
            a[:j] = 0
    return up, lo, looks(T, times), spent


def multi_shots(p, q=None, w=0.0, leader=1, alpha=0.01, T=1024, R=400, seed=0):
    p = np.asarray(p, float)
    c = np.cumsum(p)
    q = p if q is None else np.asarray(q, float)
    out = np.empty(5)
    _l.multi_mc(
        len(p),
        np.ascontiguousarray(c / c[-1]),
        int(np.argmax(p)),
        np.ascontiguousarray(q),
        float(w),
        int(leader),
        float(np.log(1 / alpha)),
        T,
        R,
        mixture_tables(T)[0],
        int(seed),
        out,
    )
    return out


def settings_shots(law, val, psi, mu=(0.0, 0.0), lam=0.0, w=0.0, learn=0, alpha=0.01, T=1024, R=400, G=24, seed=0):
    f = lambda a: np.ascontiguousarray(np.asarray(a, float))
    out = np.empty(6)
    cdf = np.concatenate([np.cumsum(x) / np.sum(x) for x in law])
    _l.settings_mc(
        len(law[0]),
        f(cdf),
        f(np.concatenate(val)),
        f([v.min() for v in val]),
        f([v.max() for v in val]),
        int(learn),
        float(psi),
        f(mu),
        float(lam),
        float(w),
        G,
        float(np.log(1 / alpha)),
        T,
        R,
        int(seed),
        out,
    )
    return out


def mix_bounds(q, logpi, w, alpha=0.01, T=1024):
    up, dn = mixture_tables(T)
    u, l = np.empty(T + 1, np.int32), np.empty(T + 1, np.int32)
    _l.mix_bounds(
        T,
        len(q),
        np.ascontiguousarray(np.asarray(q, float)),
        np.ascontiguousarray(np.asarray(logpi, float)),
        float(w),
        float(np.log(1 / alpha)),
        up,
        dn,
        u,
        l,
    )
    u[0], l[0] = T + 2, -1
    return u, l


def kl(p, q):
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(p > 0, p * np.log(p / q), 0.0)
        b = np.where(p < 1, (1 - p) * np.log((1 - p) / (1 - q)), 0.0)
    return a + b


def certificate_nats(alpha, undecided=0.0):
    return kl(np.maximum(1 - alpha - undecided, alpha), alpha)


def floor_shots(p, alpha=0.01, undecided=0.0):
    return certificate_nats(alpha, undecided) / np.maximum(kl(p, 0.5), 1e-300)


def kinf(pr, s, smin, smax):
    lam = C.c_double(0.0)
    sg = 1 if float(pr @ s) > 0 else -1
    v = _l.kinf_side(
        len(s), np.ascontiguousarray(pr), np.ascontiguousarray(s), float(-smin if sg > 0 else smax), sg, C.byref(lam)
    )
    return v, lam.value, sg


def growth(pr, s, lam):
    return _l.growth(len(s), np.ascontiguousarray(pr), np.ascontiguousarray(s), float(lam))


def score_mc(pr, s, smin, smax, lamq, w, alpha=0.01, T=1024, R=400, G=24, seed=0):
    out = np.empty(5)
    c = np.cumsum(pr)
    c /= c[-1]
    _l.score_mc(
        len(s),
        np.ascontiguousarray(c),
        np.ascontiguousarray(s),
        float(smin),
        float(smax),
        G,
        float(lamq),
        float(w),
        float(np.log(1 / alpha)),
        T,
        R,
        int(seed),
        out,
    )
    return out


def fourier_coefficients(fun, n, L):
    M = 2 * L + 1
    pts = 2 * np.pi * np.arange(M) / M
    g = np.meshgrid(*[pts] * n, indexing="ij")
    X = np.stack([a.ravel() for a in g], 1)
    v = np.asarray(fun(X))
    v = v.reshape((M,) * n + v.shape[1:])
    c = np.fft.fftn(v, axes=tuple(range(n))) / M**n
    idx = np.fft.fftfreq(M, 1 / M).astype(int)
    o = np.argsort(idx)
    for a in range(n):
        c = np.take(c, o, axis=a)
    return c


def fourier_eval(c, ang, L):
    n = ang.shape[1]
    w = np.arange(-L, L + 1)
    E = np.exp(1j * ang[:, :, None] * w[None, None, :])
    out = np.tensordot(E[:, 0], c, axes=([1], [0]))
    for j in range(1, n):
        out = np.einsum("mk,mk...->m...", E[:, j], out)
    return out.real
