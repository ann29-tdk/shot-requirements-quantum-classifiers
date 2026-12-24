#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

enum { ENC_RY = 0, RY = 1, RZ = 2, CNOT = 3 };

static void gate_ry_s(double* re, double* im, int n, int B, int q, double c, double s) {
    size_t N = (size_t)1 << n, step = (size_t)1 << q;
    for (size_t i = 0; i < N; i += 2 * step)
        for (size_t j = i; j < i + step; j++) {
            double *r0 = re + j * B, *r1 = re + (j + step) * B;
            double *i0 = im + j * B, *i1 = im + (j + step) * B;
            for (int b = 0; b < B; b++) {
                double a0 = r0[b], a1 = r1[b], d0 = i0[b], d1 = i1[b];
                r0[b] = c * a0 - s * a1;
                r1[b] = s * a0 + c * a1;
                i0[b] = c * d0 - s * d1;
                i1[b] = s * d0 + c * d1;
            }
        }
}
static void gate_ry_v(double* re, double* im, int n, int B, int q, const double* c, const double* s,
                      double sg) {
    size_t N = (size_t)1 << n, step = (size_t)1 << q;
    for (size_t i = 0; i < N; i += 2 * step)
        for (size_t j = i; j < i + step; j++) {
            double *r0 = re + j * B, *r1 = re + (j + step) * B;
            double *i0 = im + j * B, *i1 = im + (j + step) * B;
            for (int b = 0; b < B; b++) {
                double a0 = r0[b], a1 = r1[b], d0 = i0[b], d1 = i1[b], sb = sg * s[b], cb = c[b];
                r0[b] = cb * a0 - sb * a1;
                r1[b] = sb * a0 + cb * a1;
                i0[b] = cb * d0 - sb * d1;
                i1[b] = sb * d0 + cb * d1;
            }
        }
}
static void gate_rz_s(double* re, double* im, int n, int B, int q, double c, double s) {
    size_t N = (size_t)1 << n, step = (size_t)1 << q;
    for (size_t i = 0; i < N; i += 2 * step)
        for (size_t j = i; j < i + step; j++) {
            double *r0 = re + j * B, *r1 = re + (j + step) * B;
            double *i0 = im + j * B, *i1 = im + (j + step) * B;
            for (int b = 0; b < B; b++) {
                double a = r0[b], d = i0[b];
                r0[b] = c * a + s * d;
                i0[b] = c * d - s * a;
                a = r1[b];
                d = i1[b];
                r1[b] = c * a - s * d;
                i1[b] = c * d + s * a;
            }
        }
}
static void gate_cnot(double* re, double* im, int n, int B, int ctl, int tgt) {
    size_t N = (size_t)1 << n, bc = (size_t)1 << ctl, bt = (size_t)1 << tgt;
    for (size_t i = 0; i < N; i++)
        if ((i & bc) && !(i & bt)) {
            size_t j = i | bt;
            double *a = re + i * B, *c = re + j * B, *d = im + i * B, *e = im + j * B;
            for (int b = 0; b < B; b++) {
                double t = a[b];
                a[b] = c[b];
                c[b] = t;
                t = d[b];
                d[b] = e[b];
                e[b] = t;
            }
        }
}

static void apply(double* re, double* im, int n, int B, const int* op, const double* par, const double* ec,
                  const double* es, int inv) {
    int t = op[0], q = op[1], k = op[2];
    if (t == ENC_RY)
        gate_ry_v(re, im, n, B, q, ec + (size_t)k * B, es + (size_t)k * B, inv ? -1.0 : 1.0);
    else if (t == RY) {
        double h = 0.5 * par[k];
        gate_ry_s(re, im, n, B, q, cos(h), inv ? -sin(h) : sin(h));
    } else if (t == RZ) {
        double h = 0.5 * par[k];
        gate_rz_s(re, im, n, B, q, cos(h), inv ? -sin(h) : sin(h));
    } else
        gate_cnot(re, im, n, B, q, k);
}

int q_forward(int n, int nops, const int* ops, const double* par, const double* ang, int B, double* ez,
              double* probs) {
    size_t N = (size_t)1 << n;
    double *re = aligned_alloc(64, ((N * B * 8) + 63) / 64 * 64),
           *im = aligned_alloc(64, ((N * B * 8) + 63) / 64 * 64);
    double *ec = malloc(sizeof(double) * n * B), *es = malloc(sizeof(double) * n * B);
    if (!re || !im || !ec || !es)
        return 1;
    memset(re, 0, N * B * 8);
    memset(im, 0, N * B * 8);
    for (int b = 0; b < B; b++)
        re[b] = 1.0;
    for (int i = 0; i < n * B; i++) {
        ec[i] = cos(0.5 * ang[i]);
        es[i] = sin(0.5 * ang[i]);
    }
    for (int g = 0; g < nops; g++)
        apply(re, im, n, B, ops + 3 * g, par, ec, es, 0);
    if (ez)
        memset(ez, 0, sizeof(double) * n * B);
    for (size_t i = 0; i < N; i++) {
        double *r = re + i * B, *m = im + i * B;
        for (int b = 0; b < B; b++)
            r[b] = r[b] * r[b] + m[b] * m[b];
        if (probs)
            memcpy(probs + i * B, r, sizeof(double) * B);
        if (ez)
            for (int q = 0; q < n; q++) {
                double sg = (i >> q) & 1 ? -1.0 : 1.0;
                double* e = ez + (size_t)q * B;
                for (int b = 0; b < B; b++)
                    e[b] += sg * r[b];
            }
    }
    free(re);
    free(im);
    free(ec);
    free(es);
    return 0;
}

int q_grad_diag(int n, int nops, const int* ops, const double* par, int npar, const double* ang, int B,
                const double* diag, double* dpar, double* dang) {
    size_t N = (size_t)1 << n, bytes = ((N * B * 8) + 63) / 64 * 64;
    double *re = aligned_alloc(64, bytes), *im = aligned_alloc(64, bytes);
    double *lr = aligned_alloc(64, bytes), *li = aligned_alloc(64, bytes);
    double *ec = malloc(sizeof(double) * n * B), *es = malloc(sizeof(double) * n * B),
           *acc = malloc(sizeof(double) * B);
    if (!re || !im || !lr || !li || !ec || !es || !acc)
        return 1;
    memset(re, 0, N * B * 8);
    memset(im, 0, N * B * 8);
    for (int b = 0; b < B; b++)
        re[b] = 1.0;
    for (int i = 0; i < n * B; i++) {
        ec[i] = cos(0.5 * ang[i]);
        es[i] = sin(0.5 * ang[i]);
    }
    for (int k = 0; k < nops; k++)
        apply(re, im, n, B, ops + 3 * k, par, ec, es, 0);
    for (size_t i = 0; i < N * B; i++) {
        lr[i] = diag[i] * re[i];
        li[i] = diag[i] * im[i];
    }
    memset(dpar, 0, sizeof(double) * npar);
    memset(dang, 0, sizeof(double) * n * B);
    for (int k = nops - 1; k >= 0; k--) {
        const int* op = ops + 3 * k;
        int t = op[0], q = op[1];
        if (t != CNOT) {
            size_t step = (size_t)1 << q;
            for (int b = 0; b < B; b++)
                acc[b] = 0;
            for (size_t i = 0; i < N; i += 2 * step)
                for (size_t j = i; j < i + step; j++) {
                    size_t x0 = j * B, x1 = (j + step) * B;
                    double *p0r = re + x0, *p1r = re + x1, *p0i = im + x0, *p1i = im + x1;
                    double *l0r = lr + x0, *l1r = lr + x1, *l0i = li + x0, *l1i = li + x1;
                    if (t == RZ)
                        for (int b = 0; b < B; b++)
                            acc[b] +=
                                (l0r[b] * p0i[b] - l0i[b] * p0r[b]) - (l1r[b] * p1i[b] - l1i[b] * p1r[b]);
                    else
                        for (int b = 0; b < B; b++)
                            acc[b] +=
                                (l1r[b] * p0r[b] + l1i[b] * p0i[b]) - (l0r[b] * p1r[b] + l0i[b] * p1i[b]);
                }
            if (t == ENC_RY) {
                double* d = dang + (size_t)op[2] * B;
                for (int b = 0; b < B; b++)
                    d[b] += acc[b];
            } else {
                double s = 0;
                for (int b = 0; b < B; b++)
                    s += acc[b];
                dpar[op[2]] += s;
            }
        }
        apply(re, im, n, B, op, par, ec, es, 1);
        apply(lr, li, n, B, op, par, ec, es, 1);
    }
    free(re);
    free(im);
    free(lr);
    free(li);
    free(ec);
    free(es);
    free(acc);
    return 0;
}

int q_grad(int n, int nops, const int* ops, const double* par, int npar, const double* ang, int B,
           const double* g, double* dpar, double* dang) {
    size_t N = (size_t)1 << n;
    double* d = aligned_alloc(64, ((N * B * 8) + 63) / 64 * 64);
    if (!d)
        return 1;
    memset(d, 0, N * B * 8);
    for (size_t i = 0; i < N; i++)
        for (int q = 0; q < n; q++) {
            double sg = (i >> q) & 1 ? -1.0 : 1.0, *x = d + i * B;
            const double* gq = g + (size_t)q * B;
            for (int b = 0; b < B; b++)
                x[b] += sg * gq[b];
        }
    int e = q_grad_diag(n, nops, ops, par, npar, ang, B, d, dpar, dang);
    free(d);
    return e;
}

void stop_dp(int T, double p, const int* up, const int* lo, const int* look, double* out) {
    double *a = aligned_alloc(64, ((T + 2) * 8 + 63) / 64 * 64),
           *b = aligned_alloc(64, ((T + 2) * 8 + 63) / 64 * 64);
    memset(a, 0, (T + 2) * 8);
    memset(b, 0, (T + 2) * 8);
    double q = 1.0 - p, Et = 0, Pp = 0, Pm = 0, Er = 0;
    a[0] = 1.0;
    int L = 0, H = 0;
    int rounds = 0;
    for (int t = 1; t <= T; t++) {
        b[L] = q * a[L];
        for (int h = L + 1; h <= H; h++)
            b[h] = q * a[h] + p * a[h - 1];
        b[H + 1] = p * a[H];
        H++;
        double* tmp = a;
        a = b;
        b = tmp;
        if (look[t]) {
            rounds++;
            double sp = 0, sm = 0;
            int u = up[t], l = lo[t];
            while (H >= L && H >= u) {
                sp += a[H];
                a[H] = 0;
                H--;
            }
            while (L <= H && L <= l) {
                sm += a[L];
                a[L] = 0;
                L++;
            }
            Pp += sp;
            Pm += sm;
            Et += (sp + sm) * t;
            Er += (sp + sm) * rounds;
            if (H < L || 1.0 - Pp - Pm < 1e-12) {
                break;
            }
        }
    }
    double rest = 0;
    for (int h = L; h <= H; h++)
        rest += a[h];
    out[0] = Et + rest * T;
    out[1] = Pp;
    out[2] = Pm;
    out[3] = rest;
    out[4] = Et;
    out[5] = Er + rest * rounds;
    free(a);
    free(b);
}

static inline double lse(double x, double y) {
    double m = x > y ? x : y, d = x > y ? y - x : x - y;
    return m + log1p(exp(d));
}
void bet_bounds(int T, double q, double w, double thr, const double* logKp, const double* logKm, int* up,
                int* lo) {
    double l1 = log(2 * q), l0 = log(2 * (1 - q)), lw = log(w), lv = log1p(-w);
    int side = q > 0.5 ? 1 : (q < 0.5 ? -1 : 0);
    int u = 1, l = -1;
    for (int t = 1; t <= T; t++) {
        const double *Kp = logKp + (size_t)t * (T + 1), *Km = logKm + (size_t)t * (T + 1);

        while (u <= t) {
            double v;
            if (side == 1) {
                double s = lw + u * l1 + (t - u) * l0;
                v = w >= 1 ? u * l1 + (t - u) * l0 : lse(s, lv + Kp[u]);
            } else
                v = w >= 1 ? -1e300 : Kp[u];
            if (v >= thr)
                break;
            u++;
        }
        up[t] = u;

        int c = l + 1;
        while (c >= 0 && c <= t) {
            double v;
            if (side == -1) {
                double s = lw + c * l1 + (t - c) * l0;
                v = w >= 1 ? c * l1 + (t - c) * l0 : lse(s, lv + Km[c]);
            } else
                v = w >= 1 ? -1e300 : Km[c];
            if (v >= thr) {
                l = c;
                c++;
            } else
                break;
        }
        lo[t] = l;
        if (u > t)
            u = u;
    }
}

void bet_batch(int m, int T, const double* p, const double* q, double w, const double* thr,
               const double* logKp, const double* logKm, const int* look, double* out) {
    int *up = malloc(sizeof(int) * (T + 1)), *lo = malloc(sizeof(int) * (T + 1));
    for (int i = 0; i < m; i++) {
        bet_bounds(T, q[i], w, thr[i], logKp, logKm, up, lo);
        stop_dp(T, p[i], up, lo, look, out + 6 * i);
    }
    free(up);
    free(lo);
}

void fixed_batch(int m, int T, const double* p, const int* up, const int* lo, const int* look, double* out) {
    for (int i = 0; i < m; i++)
        stop_dp(T, p[i], up, lo, look, out + 6 * i);
}

static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
typedef struct {
    uint64_t s[4];
} rng_t;
static inline uint64_t nxt(rng_t* r) {
    uint64_t *s = r->s, res = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return res;
}
static inline double uni(rng_t* r) { return (nxt(r) >> 11) * 0x1.0p-53; }
static void seed(rng_t* r, uint64_t x) {
    for (int i = 0; i < 4; i++) {
        x += 0x9e3779b97f4a7c15ULL;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        r->s[i] = z ^ (z >> 31);
    }
}

void score_mc(int K, const double* cdf, const double* s, double smin, double smax, int G, double lamq,
              double w, double thr, int T, int R, uint64_t sd, double* out) {
    rng_t r;
    seed(&r, sd);
    double *cp = malloc(sizeof(double) * G), *cm = malloc(sizeof(double) * G),
           *gp = malloc(sizeof(double) * G), *gm = malloc(sizeof(double) * G);
    double lpmax = 1.0 / -smin, lmmax = 1.0 / smax;
    for (int g = 0; g < G; g++) {
        double f = pow(10.0, -2.5 + 2.5 * (g + 0.5) / G);
        gp[g] = f * lpmax;
        gm[g] = f * lmmax;
    }
    double et = 0, et2 = 0, pp = 0, pm = 0, pu = 0, need = exp(thr);
    for (int rep = 0; rep < R; rep++) {
        double kq = 1.0;
        for (int g = 0; g < G; g++) {
            cp[g] = 1.0;
            cm[g] = 1.0;
        }
        int t, dec = 0;
        for (t = 1; t <= T; t++) {
            double u = uni(&r);
            int a = 0, b = K - 1;
            while (a < b) {
                int m = (a + b) >> 1;
                if (cdf[m] > u)
                    b = m;
                else
                    a = m + 1;
            }
            double x = s[a], sp = 0, sm = 0;
            for (int g = 0; g < G; g++) {
                cp[g] *= 1.0 + gp[g] * x;
                sp += cp[g];
                cm[g] *= 1.0 - gm[g] * x;
                sm += cm[g];
            }
            sp /= G;
            sm /= G;
            if (w > 0) {
                kq *= 1.0 + lamq * x;
                if (lamq > 0)
                    sp = w * kq + (1 - w) * sp;
                else if (lamq < 0)
                    sm = w * kq + (1 - w) * sm;
            }
            if (sp >= need) {
                dec = 1;
                break;
            }
            if (sm >= need) {
                dec = -1;
                break;
            }
        }
        if (t > T)
            t = T;
        et += t;
        et2 += (double)t * t;
        if (dec == 1)
            pp++;
        else if (dec == -1)
            pm++;
        else
            pu++;
    }
    out[0] = et / R;
    out[1] = pp / R;
    out[2] = pm / R;
    out[3] = pu / R;
    out[4] = sqrt(fmax(0, et2 / R - out[0] * out[0]));
    free(cp);
    free(cm);
    free(gp);
    free(gm);
}

double kinf_side(int K, const double* pr, const double* s, double bound, int sign, double* lam_out) {
    double hi = 1.0 / bound, lo = 0, m1 = 0;
    for (int k = 0; k < K; k++)
        m1 += pr[k] * sign * s[k];
    if (m1 <= 0) {
        *lam_out = 0;
        return 0;
    }
    double top = hi * (1 - 1e-12);
    double d = 0;
    for (int k = 0; k < K; k++)
        d += pr[k] * sign * s[k] / (1 + top * sign * s[k]);
    double lam;
    if (d >= 0)
        lam = top;
    else {
        double b = top, a = lo;
        for (int it = 0; it < 80; it++) {
            lam = 0.5 * (a + b);
            d = 0;
            for (int k = 0; k < K; k++)
                d += pr[k] * sign * s[k] / (1 + lam * sign * s[k]);
            if (d > 0)
                a = lam;
            else
                b = lam;
        }
        lam = 0.5 * (a + b);
    }
    double v = 0;
    for (int k = 0; k < K; k++)
        if (pr[k] > 0)
            v += pr[k] * log1p(lam * sign * s[k]);
    *lam_out = lam * sign;
    return v;
}
double growth(int K, const double* pr, const double* s, double lam) {
    double v = 0;
    for (int k = 0; k < K; k++)
        if (pr[k] > 0)
            v += pr[k] * log1p(lam * s[k]);
    return v;
}

void stop_dp_t(int T, const double* p, const int* up, const int* lo, double* out) {
    double *a = calloc(T + 2, 8), *b = calloc(T + 2, 8), Et = 0, Pp = 0, Pm = 0;
    a[0] = 1.0;
    int L = 0, H = 0;
    for (int t = 1; t <= T && H >= L; t++) {
        double x = p[t], y = 1.0 - x;
        b[L] = y * a[L];
        for (int h = L + 1; h <= H; h++)
            b[h] = y * a[h] + x * a[h - 1];
        b[H + 1] = x * a[H];
        H++;
        double* tmp = a;
        a = b;
        b = tmp;
        while (H >= L && H >= up[t]) {
            Pp += a[H];
            Et += a[H] * t;
            a[H] = 0;
            H--;
        }
        while (L <= H && L <= lo[t]) {
            Pm += a[L];
            Et += a[L] * t;
            a[L] = 0;
            L++;
        }
    }
    double rest = 0;
    for (int h = L; h <= H; h++)
        rest += a[h];
    out[0] = Et + rest * T;
    out[1] = Pp;
    out[2] = Pm;
    out[3] = rest;
    free(a);
    free(b);
}

void mix_bounds(int T, int M, const double* q, const double* logpi, double w, double thr, const double* logKp,
                const double* logKm, int* up, int* lo) {
    double *l1 = malloc(8 * M), *l0 = malloc(8 * M), lw = log(w), lv = log1p(-w);
    for (int m = 0; m < M; m++) {
        l1[m] = log(2 * q[m]);
        l0[m] = log(2 * (1 - q[m]));
    }
    int u = 1, l = -1;
    for (int t = 1; t <= T; t++) {
        while (u <= t) {
            double top = -1e300, s = 0;
            for (int m = 0; m < M; m++) {
                double x = logpi[m] + u * l1[m] + (t - u) * l0[m];
                if (x > top)
                    top = x;
            }
            for (int m = 0; m < M; m++)
                s += exp(logpi[m] + u * l1[m] + (t - u) * l0[m] - top);
            if (lse(lw + top + log(s), lv + logKp[(size_t)t * (T + 1) + u]) >= thr)
                break;
            u++;
        }
        up[t] = u;
        while (l + 1 <= t && logKm[(size_t)t * (T + 1) + l + 1] >= thr)
            l++;
        lo[t] = l;
    }
    free(l1);
    free(l0);
}

void multi_mc(int K, const double* cdf, int cls, const double* q, double w, int leader, double thr, int T,
              int R, const double* logKp, uint64_t sd, double* out) {
    rng_t r;
    seed(&r, sd);
    double need = exp(thr), *C = malloc(8 * K * K), *L = malloc(8 * K), *a = malloc(8 * K),
           *b = malloc(8 * K);
    int *n = malloc(sizeof(int) * K), *dead = malloc(sizeof(int) * K), js = 0;
    if (w > 0) {
        for (int k = 1; k < K; k++)
            if (q[k] > q[js])
                js = k;
        for (int k = 0; k < K; k++) {
            a[k] = 2 * q[js] / (q[js] + q[k]);
            b[k] = 2 * q[k] / (q[js] + q[k]);
        }
    }
    double et = 0, e2 = 0, ok = 0, bad = 0, no = 0;
    for (int rep = 0; rep < R; rep++) {
        for (int k = 0; k < K; k++) {
            n[k] = 0;
            dead[k] = 0;
            L[k] = 1;
            for (int j = 0; j < K; j++)
                C[j * K + k] = 1;
        }
        int alive = K, t;
        for (t = 1; t <= T; t++) {
            double u = uni(&r);
            int o = 0;
            while (o < K - 1 && cdf[o] <= u)
                o++;
            if (leader)
                for (int k = 0; k < K; k++) {
                    int j = k == 0 ? 1 : 0;
                    for (int i = 0; i < K; i++)
                        if (i != k && n[i] > n[j])
                            j = i;
                    double p = (n[j] + 0.5) / (n[j] + n[k] + 1.0);
                    if (p < 0.5)
                        p = 0.5;
                    if (o == j)
                        C[k * K + k] *= 2 * p;
                    else if (o == k)
                        C[k * K + k] *= 2 * (1 - p);
                }
            n[o]++;
            if (!leader)
                for (int j = 0; j < K; j++)
                    if (j != o) {
                        size_t s = n[o] + n[j];
                        C[o * K + j] = exp(logKp[s * (T + 1) + n[o]]);
                        C[j * K + o] = exp(logKp[s * (T + 1) + n[j]]);
                    }
            if (w > 0) {
                if (o == js) {
                    for (int k = 0; k < K; k++)
                        if (k != js)
                            L[k] *= a[k];
                } else
                    L[o] *= b[o];
            }
            for (int k = 0; k < K; k++)
                if (!dead[k]) {
                    double E = 0;
                    if (leader)
                        E = C[k * K + k];
                    else {
                        for (int j = 0; j < K; j++)
                            if (j != k)
                                E += C[j * K + k];
                        E /= K - 1;
                    }
                    if (w > 0 && k != js)
                        E = w * L[k] + (1 - w) * E;
                    if (E >= need) {
                        dead[k] = 1;
                        alive--;
                    }
                }
            if (alive <= 1)
                break;
        }
        if (t > T)
            t = T;
        et += t;
        e2 += (double)t * t;
        if (alive == 1) {
            if (dead[cls])
                bad++;
            else
                ok++;
        } else
            no++;
    }
    out[0] = et / R;
    out[1] = ok / R;
    out[2] = bad / R;
    out[3] = no / R;
    out[4] = sqrt(fmax(0, e2 / R - out[0] * out[0]));
    free(C);
    free(L);
    free(a);
    free(b);
    free(n);
    free(dead);
}

void settings_mc(int K, const double* cdf, const double* val, const double* lo, const double* hi, int learn,
                 double psi, const double* mu, double lamq, double w, int G, double thr, int T, int R,
                 uint64_t sd, double* out) {
    rng_t r;
    seed(&r, sd);
    double *cp = malloc(8 * G), *cm = malloc(8 * G), *f = malloc(8 * G), need = exp(thr);
    for (int g = 0; g < G; g++)
        f[g] = pow(10.0, -2.5 + 2.5 * (g + 0.5) / G);
    double et = 0, e2 = 0, pp = 0, pm = 0, pu = 0, zero = 0;
    for (int rep = 0; rep < R; rep++) {
        double n[2] = {0, 0}, s1[2] = {0, 0}, s2[2] = {0, 0}, kq = 1;
        int t, dec = 0;
        for (int g = 0; g < G; g++)
            cp[g] = cm[g] = 1;
        for (t = 1; t <= T; t++) {
            double m[2] = {0, 0}, p = psi;
            if (learn)
                for (int l = 0; l < 2; l++)
                    m[l] = s1[l] / (n[l] + 1);
            if (p <= 0) {
                double d[2];
                for (int l = 0; l < 2; l++) {
                    double h = 0.5 * (hi[l] - lo[l]);
                    d[l] = sqrt((h * h + s2[l]) / (n[l] + 1) - m[l] * m[l]);
                }
                p = d[0] / (d[0] + d[1]);
                p = p < 0.1 ? 0.1 : p > 0.9 ? 0.9 : p;
            }
            double ps[2] = {p, 1 - p}, a = 1e300, b = -1e300;
            for (int l = 0; l < 2; l++) {
                double x = m[0] + m[1] + (lo[l] - m[l]) / ps[l], y = m[0] + m[1] + (hi[l] - m[l]) / ps[l];
                if (x < a)
                    a = x;
                if (y > b)
                    b = y;
            }
            a = a > -1e-3 ? 1e-3 : -a;
            b = b < 1e-3 ? 1e-3 : b;
            int l = uni(&r) >= p;
            double u = uni(&r);
            const double* c = cdf + l * K;
            int i = 0, j = K - 1;
            while (i < j) {
                int q = (i + j) >> 1;
                if (c[q] > u)
                    j = q;
                else
                    i = q + 1;
            }
            double o = val[l * K + i], x = m[0] + m[1] + (o - m[l]) / ps[l], sp = 0, sm = 0;
            for (int g = 0; g < G; g++) {
                cp[g] *= 1 + f[g] / a * x;
                sp += cp[g];
                cm[g] *= 1 - f[g] / b * x;
                sm += cm[g];
            }
            sp /= G;
            sm /= G;
            n[l]++;
            s1[l] += o;
            s2[l] += o * o;
            zero += l == 0;
            if (w > 0) {
                kq *= 1 + lamq * (mu[0] + mu[1] + (o - mu[l]) / ps[l]);
                if (lamq > 0)
                    sp = w * kq + (1 - w) * sp;
                else
                    sm = w * kq + (1 - w) * sm;
            }
            if (sp >= need) {
                dec = 1;
                break;
            }
            if (sm >= need) {
                dec = -1;
                break;
            }
        }
        if (t > T)
            t = T;
        et += t;
        e2 += (double)t * t;
        if (dec == 1)
            pp++;
        else if (dec == -1)
            pm++;
        else
            pu++;
    }
    out[0] = et / R;
    out[1] = pp / R;
    out[2] = pm / R;
    out[3] = pu / R;
    out[4] = sqrt(fmax(0, e2 / R - out[0] * out[0]));
    out[5] = zero / et;
    free(cp);
    free(cm);
    free(f);
}

void stream(int m, const double* conf, const int* wrong, const double* dis, const double* shots, int N,
            int t0, double rho, double theta, double ld, double eps, double n0, double alpha, double c,
            double step, uint64_t sd, int G, double* traj, double* out) {
    rng_t r;
    seed(&r, sd);
    double cost = 0, probe = 0;
    long W = 0, D = 0, ans = 0;
    int over = 0, g = 0;
    double kap = (1 - alpha) * rho * (1 - exp(-theta)), Bd = rho > 0 ? ld / kap : 0;
    for (int i = 1; i <= N; i++) {
        int x = (int)(uni(&r) * m), d = i > t0, k = 2 * x + d;
        double lim = eps * (i > n0 ? i : n0);
        if (conf[x] >= c && (rho <= 0 || Bd + 1 <= lim)) {
            ans++;
            W += wrong[k];
            if (rho > 0 && uni(&r) < rho) {
                cost += shots[k];
                probe += shots[k];
                if (uni(&r) < dis[k]) {
                    D++;
                    Bd = (theta * D + ld) / kap;
                    c += step;
                }
            }
        } else
            cost += shots[k];
        if (W > lim)
            over = 1;
        while (g < G && (double)i >= (g + 1.0) * N / G)
            traj[g++] = W;
    }
    out[0] = cost / N;
    out[1] = (double)ans / N;
    out[2] = W;
    out[3] = over;
    out[4] = D;
    out[5] = probe / N;
}

#include <complex.h>
typedef double complex cplx;
static void merged(const double* x, cplx U[4], cplx G[3][4]) {
    cplx z0 = cexp(-0.5 * I * x[0]), z2 = cexp(-0.5 * I * x[2]);
    double c = cos(0.5 * x[1]), s = sin(0.5 * x[1]);
    cplx V[4] = {z2 * c, -z2 * s, conj(z2) * s, conj(z2) * c};
    U[0] = V[0] * z0;
    U[1] = V[1] * conj(z0);
    U[2] = V[2] * z0;
    U[3] = V[3] * conj(z0);
    const cplx h = -0.5 * I;
    G[2][0] = h;
    G[2][1] = 0;
    G[2][2] = 0;
    G[2][3] = -h;

    G[1][0] = 0;
    G[1][1] = -0.5 * z2 * z2;
    G[1][2] = 0.5 * conj(z2 * z2);
    G[1][3] = 0;

    cplx W[4] = {h * V[0], -h * V[1], h * V[2], -h * V[3]};
    G[0][0] = W[0] * conj(V[0]) + W[1] * conj(V[1]);
    G[0][1] = W[0] * conj(V[2]) + W[1] * conj(V[3]);
    G[0][2] = W[2] * conj(V[0]) + W[3] * conj(V[1]);
    G[0][3] = W[2] * conj(V[2]) + W[3] * conj(V[3]);
}
static void gate_f(float* restrict re, float* restrict im, size_t N, int B, int q, const cplx U[4]) {
    size_t st = (size_t)1 << q;
    float a = creal(U[0]), b = cimag(U[0]), c = creal(U[1]), d = cimag(U[1]), e = creal(U[2]),
          f = cimag(U[2]), g = creal(U[3]), h = cimag(U[3]);
    for (size_t i = 0; i < N; i += 2 * st)
        for (size_t j = i; j < i + st; j++) {
            float *r0 = re + j * B, *r1 = re + (j + st) * B, *i0 = im + j * B, *i1 = im + (j + st) * B;
            for (int k = 0; k < B; k++) {
                float x = r0[k], y = i0[k], u = r1[k], v = i1[k];
                r0[k] = a * x - b * y + c * u - d * v;
                i0[k] = a * y + b * x + c * v + d * u;
                r1[k] = e * x - f * y + g * u - h * v;
                i1[k] = e * y + f * x + g * v + h * u;
            }
        }
}
static void permute_f(float* restrict to, const float* restrict from, size_t N, int B, const uint32_t* pi,
                      int inverse) {
    if (inverse)
        for (size_t i = 0; i < N; i++)
            memcpy(to + i * B, from + (size_t)pi[i] * B, sizeof(float) * B);
    else
        for (size_t i = 0; i < N; i++)
            memcpy(to + (size_t)pi[i] * B, from + i * B, sizeof(float) * B);
}
static uint32_t* ring_map(int n) {
    size_t N = (size_t)1 << n;
    uint32_t* pi = malloc(N * sizeof(uint32_t));
    for (size_t x = 0; x < N; x++) {
        uint32_t b = x & 1, o = b;
        for (int q = 1; q < n; q++) {
            b ^= (x >> q) & 1;
            o |= b << q;
        }
        pi[x] = o ^ b;
    }
    return pi;
}

static void ring_state(int n, int depth, const cplx* U, const double* ang, int B, const uint32_t* pi,
                       float** s) {
    size_t N = (size_t)1 << n;
    float* sw;
    memset(s[0], 0, N * B * sizeof(float));
    memset(s[1], 0, N * B * sizeof(float));
    for (int b = 0; b < B; b++)
        s[0][b] = 1;
    for (int q = 0; q < n; q++) {
        size_t st = (size_t)1 << q;
        for (int b = 0; b < B; b++) {
            float c = cos(0.5 * ang[q * B + b]), t = sin(0.5 * ang[q * B + b]);
            for (size_t i = 0; i < st; i++) {
                s[0][(i + st) * B + b] = t * s[0][i * B + b];
                s[0][i * B + b] *= c;
            }
        }
    }
    for (int l = 0; l < depth; l++) {
        for (int q = 0; q < n; q++)
            gate_f(s[0], s[1], N, B, q, U + 4 * (l * n + q));
        for (int k = 0; k < 2; k++) {
            permute_f(s[2], s[k], N, B, pi, 0);
            sw = s[k];
            s[k] = s[2];
            s[2] = sw;
        }
    }
}
static void ring_z(int n, int B, const float* re, const float* im, double* z) {
    size_t N = (size_t)1 << n;
    for (int b = 0; b < B; b++)
        z[b] = 0;
    for (size_t i = 0; i < N; i++) {
        double sg = i & 1 ? -1 : 1;
        for (int b = 0; b < B; b++)
            z[b] += sg * ((double)re[i * B + b] * re[i * B + b] + (double)im[i * B + b] * im[i * B + b]);
    }
}
void ring_forward(int n, int depth, const double* par, const double* ang, int B, double* z) {
    size_t by = (((size_t)1 << n) * B * sizeof(float) + 63) / 64 * 64;
    float* s[3];
    for (int k = 0; k < 3; k++)
        s[k] = aligned_alloc(64, by);
    cplx *U = malloc(sizeof(cplx) * 4 * n * depth), G[3][4];
    for (int k = 0; k < n * depth; k++)
        merged(par + 3 * k, U + 4 * k, G);
    uint32_t* pi = ring_map(n);
    ring_state(n, depth, U, ang, B, pi, s);
    ring_z(n, B, s[0], s[1], z);
    for (int k = 0; k < 3; k++)
        free(s[k]);
    free(U);
    free(pi);
}
double ring_loss_grad(int n, int depth, const double* par, const double* ang, const double* y, int B, int m,
                      double* dpar, double* dang) {
    size_t N = (size_t)1 << n, by = ((N * B * sizeof(float)) + 63) / 64 * 64;
    float* s[5];
    for (int k = 0; k < 5; k++) {
        s[k] = aligned_alloc(64, by);
    }
    float* sw;
    uint32_t* pi = ring_map(n);
    cplx *U = malloc(sizeof(cplx) * 4 * n * depth), (*G)[3][4] = malloc(sizeof(cplx) * 12 * n * depth);
    for (int k = 0; k < n * depth; k++)
        merged(par + 3 * k, U + 4 * k, G[k]);
    ring_state(n, depth, U, ang, B, pi, s);
    float *re = s[0], *im = s[1], *tm = s[2], *lr = s[3], *li = s[4];
    double loss = 0;
    {
        double z[64];
        float g[64];
        ring_z(n, B, re, im, z);
        for (int b = 0; b < B; b++) {
            double p = 0.5 * (1 - z[b]);
            p = p < 1e-6 ? 1e-6 : p > 1 - 1e-6 ? 1 - 1e-6 : p;
            loss -= (y[b] * log(p) + (1 - y[b]) * log(1 - p)) / m;
            g[b] = -0.5 * (p - y[b]) / (p * (1 - p)) / m;
        }
        for (size_t i = 0; i < N; i++) {
            float sg = i & 1 ? -1 : 1;
            for (int b = 0; b < B; b++) {
                lr[i * B + b] = sg * g[b] * re[i * B + b];
                li[i * B + b] = sg * g[b] * im[i * B + b];
            }
        }
    }
    float R[8][64];
    for (int l = depth - 1; l >= 0; l--) {
        float** a[4] = {&re, &im, &lr, &li};
        for (int k = 0; k < 4; k++) {
            permute_f(tm, *a[k], N, B, pi, 1);
            sw = *a[k];
            *a[k] = tm;
            tm = sw;
        }
        for (int q = 0; q < n; q++) {
            size_t st = (size_t)1 << q;
            double T[8] = {0};
            memset(R, 0, sizeof(R));
            for (size_t i = 0; i < N; i += 2 * st)
                for (size_t j = i; j < i + st; j++) {
                    float *p0 = re + j * B, *q0 = im + j * B, *p1 = re + (j + st) * B,
                          *q1 = im + (j + st) * B;
                    float *k0 = lr + j * B, *m0 = li + j * B, *k1 = lr + (j + st) * B,
                          *m1 = li + (j + st) * B;
                    for (int b = 0; b < B; b++) {
                        R[0][b] += k0[b] * p0[b] + m0[b] * q0[b];
                        R[1][b] += k0[b] * q0[b] - m0[b] * p0[b];
                        R[2][b] += k0[b] * p1[b] + m0[b] * q1[b];
                        R[3][b] += k0[b] * q1[b] - m0[b] * p1[b];
                        R[4][b] += k1[b] * p0[b] + m1[b] * q0[b];
                        R[5][b] += k1[b] * q0[b] - m1[b] * p0[b];
                        R[6][b] += k1[b] * p1[b] + m1[b] * q1[b];
                        R[7][b] += k1[b] * q1[b] - m1[b] * p1[b];
                    }
                }
            for (int k = 0; k < 8; k++)
                for (int b = 0; b < B; b++)
                    T[k] += R[k][b];
            int id = l * n + q;
            for (int x = 0; x < 3; x++) {
                cplx v = 0;
                for (int k = 0; k < 4; k++)
                    v += G[id][x][k] * (T[2 * k] + I * T[2 * k + 1]);
                dpar[3 * id + x] = 2 * creal(v);
            }
        }
        for (int q = 0; q < n; q++) {
            const cplx* u = U + 4 * (l * n + q);
            cplx v[4] = {conj(u[0]), conj(u[2]), conj(u[1]), conj(u[3])};
            gate_f(re, im, N, B, q, v);
            gate_f(lr, li, N, B, q, v);
        }
    }
    for (int q = 0; q < n; q++) {
        size_t st = (size_t)1 << q;
        memset(R, 0, sizeof(R));
        for (size_t i = 0; i < N; i += 2 * st)
            for (size_t j = i; j < i + st; j++) {
                float *p0 = re + j * B, *q0 = im + j * B, *p1 = re + (j + st) * B, *q1 = im + (j + st) * B;
                float *k0 = lr + j * B, *m0 = li + j * B, *k1 = lr + (j + st) * B, *m1 = li + (j + st) * B;
                for (int b = 0; b < B; b++)
                    R[0][b] += (k1[b] * p0[b] + m1[b] * q0[b]) - (k0[b] * p1[b] + m0[b] * q1[b]);
            }
        for (int b = 0; b < B; b++)
            dang[q * B + b] = R[0][b];
    }
    free(re);
    free(im);
    free(tm);
    free(lr);
    free(li);
    free(pi);
    free(U);
    free(G);
    return loss;
}
