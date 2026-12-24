import glob, json, os, pickle
import numpy as np, pandas as pd

from src.simulator import core as K
from src.training import models as M
from src.reporting import figures as F

C = M.CACHE
N = {}
ORDER = ["mnist49", "fashion06", "kmnist56", "breast", "pneumonia", "wdbc"]
f0 = lambda x: f"{x:,.0f}"
f1 = lambda x: f"{x:,.1f}"
f2 = lambda x: f"{x:.2f}"
f3 = lambda x: f"{x:.3f}"


def shots(x):
    return f"{x:,.1f}" if x < 100 else f"{x:,.0f}"


z = np.load(C + "/curve.npz")
p = z["p"]
kin = K.kl(p, 0.5)
at = lambda a: int(np.argmin(abs(p - a)))
for a, n in ((0.6, "60"), (0.7, "70"), (0.8, "80"), (0.9, "90")):
    i = at(a)
    for k in ("exact", "mix", "gs7", "hoeff7", "hedge"):
        N[f"one.{k}.{n}"] = shots(z[k][i, 0])
    N[f"one.gsr.{n}"] = f1(z["gs7"][i, 0] / z["floor"][i])
    N[f"one.hfr.{n}"] = f1(z["hoeff7"][i, 0] / z["floor"][i])
    N[f"led.ign.{n}"] = f2((z["mix"][i, 0] - z["exact"][i, 0]) * kin[i])
    N[f"led.over.{n}"] = f2((z["exact"][i, 0] - z["floor"][i]) * kin[i])
o = ((z["exact"][:, 0] - z["floor"]) * kin)[(p > 0.5999) & (p < 0.9001)]
N["led.over.lo"], N["led.over.hi"] = f2(min(o)), f2(max(o))
rng_ = (p >= 0.5949) & (p <= 0.9901)
N["led.ign.max"] = f2(((z["mix"][:, 0] - z["exact"][:, 0]) * kin)[rng_].max())
N["led.over.max"] = f2(((z["exact"][:, 0] - z["floor"]) * kin)[rng_].max())
N["one.exactmax"] = f1(100 * (z["exact"][:, 0] / z["floor"] - 1)[rng_ & (p <= 0.9)].max())
N["one.unmax"] = f2(100 * max(z[k][rng_, 3].max() for k in ("exact", "hedge", "mix", "gs7", "hoeff7")))
L = pd.read_csv(C + "/levels.csv")
L["e"] = 100 * (L.exact / L.floor - 1)
L["m"] = 100 * (L.mix / L.floor - 1)
for a, g in L[L.p > 0.55].groupby("alpha"):
    N[f"lev.exactmin.{a:g}"], N[f"lev.exactmax.{a:g}"], N[f"lev.mixmin.{a:g}"], N[f"lev.mixmax.{a:g}"] = (
        f1(g.e.min()),
        f1(g.e.max()),
        f1(g.m.min()),
        f1(g.m.max()),
    )
    for _, r in g.iterrows():
        N[f"lev.exact.{a:g}.{r.p:g}"] = f1(r.e)
N["lev.undecided"] = float(L[L.p > 0.55].undecided.max())
PL = pd.read_csv(C + "/population_levels.csv").set_index("alpha")
for a, r in PL.iterrows():
    N[f"lev.save.{a:g}"], N[f"lev.pop.{a:g}"], N[f"lev.popmix.{a:g}"] = (
        f1(r.saving),
        shots(r.hedge_shots),
        shots(r.mix_shots),
    )
    N[f"lev.popopen.{a:g}"] = f1(100 * r.hedge_open)
TI = pd.read_csv(C + "/timing.csv").set_index("what").microseconds
N["time.surrogate"] = f0(round(TI.drop("stopping law").max(), -1))
N["time.law"] = f0(round(TI["stopping law"], -1))
for n in ("0.55", "0.6", "0.7", "0.8"):
    v = z["law_" + n]
    for r in (0.5, 1.5):
        i = int(np.argmin(abs(v[:, 0] - r)))
        N[f"law.{n[2:].ljust(2, '0')}.{int(10 * r):02d}"] = f2(v[i, 1])
        N[f"law.un.{n[2:].ljust(2, '0')}.{int(10 * r):02d}"] = float(v[i, 3])
S = F.surrogate_table()
G = S.groupby("surrogate").mean(numeric_only=True)
full = S[S.surrogate == "order2"]
N["sur.n"] = f0(len(full))
N["sur.n3"] = f0((S.surrogate == "order3").sum())
mix, ex, he = full["mix"].mean(), full["exact"].mean(), full["hedge"].mean()
N["sur.mix"], N["sur.exact"], N["sur.hedge"] = f1(mix), f1(ex), f1(he)
N["sur.hedgecost"] = f1(he - ex)
lab = {
    "order3": "Three-angle products",
    "order2": "Two-angle products",
    "shots64": "Learned from 64 shots",
    "order1": "Single angles",
    "twin": "Trained on class labels",
    "flat3": "Underconfident",
    "sharp3": "Overconfident",
    "flipped": "Flipped",
}
rows = [("Exact", 0.0, 1.0, ex, he)]
for n in lab:
    r = G.loc[n]
    rows.append((lab[n], r.regret, r.agree, r.w1, r.w8))
    N[f"sur.w1.{n}"], N[f"sur.w8.{n}"], N[f"sur.agree.{n}"], N[f"sur.miss.{n}"], N[f"sur.regret.{n}"] = (
        f1(r.w1),
        f1(r.w8),
        f1(100 * r.agree),
        f1(100 * (1 - r.agree)),
        f3(r.regret),
    )
rows.sort(key=lambda r: r[1])
fm = lambda x: (
    "0" if x == 0 else "$<$0.0001" if x < 5e-5 else (f"{x:.4f}" if x < 0.01 else f"{x:.3f}" if x < 1 else f"{x:.2f}")
)
N["TAB_SURROGATES"] = "\n".join(f"{a} & {fm(b)} & {100 * c:.1f} & {shots(d)} & {f1(e)} \\\\" for a, b, c, d, e in rows)
w1 = [r[3] for r in rows]
N["sur.ordered"] = bool(np.all(np.diff(w1) > 0))
N["sur.sharpratio"] = f1(G.loc["sharp3", "w1"] / mix)
N["sur.sharpexact"] = f1(G.loc["sharp3", "w1"] / ex)
b = [pickle.load(open(f, "rb"))["build"] for f in sorted(glob.glob(C + "/one/*.pkl"))]
N["sur.build"] = f0(np.mean(b))
N["sur.buildmax"] = f0(max(b))
N["sur.payback"] = f0(np.mean(b) / (mix - G.loc["shots64", "w8"]))
H = pd.read_csv(C + "/weight.csv")
V = H.pivot_table(index="w", columns="surrogate", values="shots")
N["w.circuits"] = f0(len(H[(H.w == 0) & (H.surrogate == "exact")]))
N["w.table"] = V.round(2).to_dict()
N["w.exactspan"] = f1(V["exact"][0.6] - V["exact"][0.95])
N["w.sharpmax"] = f0(np.ceil(V["sharp3"][0.95]))
N["sur.gap.order2"] = f1(G.loc["order2", "w8"] - he)
N["sur.save.shots64"] = f1(mix - G.loc["shots64", "w8"])
N["sur.payback"] = f0(round(np.mean(b) / (mix - G.loc["shots64", "w8"]), -3))
R = pd.read_csv(C + "/predict.csv")
q = 100 * (R.predicted / R.exact - 1)
N["pred.lo"], N["pred.hi"], N["pred.max"], N["pred.n"], N["pred.mean"] = (
    f1(q.min()),
    f1(q.max()),
    f1(abs(q).max()),
    f0(len(R)),
    f1(abs(q).mean()),
)
D = F.task_means()
T = D.groupby("task").mean(numeric_only=True).loc[ORDER]
A = D.mean(numeric_only=True)
cols = ["hoeff7", "gs7", "mix7", "hedge7", "mix", "hedge", "exact"]
line = lambda n, r: n + " & " + " & ".join(shots(r[c]) for c in cols) + f" & {r.gs7_un:.1f} & {r.hedge_un:.1f} \\\\"
N["TAB_SHOTS"] = "\n".join(line(F.TASK[t], T.loc[t]) for t in ORDER) + "\n\\midrule\n" + line("All", A)
for c in cols:
    N[f"task.{c}"] = f1(A[c])
sv = 100 * (1 - T["hedge"] / T["mix"])
N["task.savemin"], N["task.savemax"], N["task.save"] = (
    f0(sv.min()),
    f0(sv.max()),
    f1(100 * (1 - A["hedge"] / A["mix"])),
)
N["task.savegs"] = f0(100 * (1 - A["hedge"] / A["gs7"]))
N["task.n"] = f0(len(D))
err = 0.0
for f in sorted(glob.glob(C + "/one/*.pkl")):
    d = pickle.load(open(f, "rb"))
    q = d["p"]
    for k, v in d.items():
        if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[1] == 6:
            err = max(err, float(np.where(q > 0.5, v[:, 2], v[:, 1]).max()))
N["err.max"] = f"{100 * err:.3f}"
g, conc = F.concentration()
i5 = int(np.argmin(abs(g - 0.05)))
c5 = [100 * conc[t][i5] for t in ORDER]
N["conc.min"], N["conc.max"] = f0(min(c5)), f0(max(c5))
N["conc"] = dict(zip(ORDER, c5))
cl = pd.read_csv(C + "/classical.csv") if os.path.exists(C + "/classical.csv") else None
cir = {}
med = {}
low = {}
for t in ORDER:
    a = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{C}/one/{t}_*.pkl"))]
    cir[t] = 100 * np.mean([d["acc"] for d in a])
    m = np.concatenate([abs(d["p"] - 0.5) for d in a])
    med[t] = np.median(m)
    low[t] = 100 * (m < 0.05).mean()
sizes = {}
for t in ORDER:
    tr, va, te = M.data(t, 0)
    sizes[t] = (len(tr[1]), len(va[1]), len(te[1]))
N["sizes"] = sizes
N["acc"] = cir
if cl is not None:
    q = cl.groupby("task").mean(numeric_only=True)
    N["classical"] = q.to_dict()
    word = "none one two three four five six".split()
    N["acc.mlpwins"] = word[sum(100 * q.loc[t, "mlp"] > cir[t] for t in ORDER)]
    N["acc.lrwins"] = word[sum(100 * q.loc[t, "lr"] > cir[t] for t in ORDER)]
    N["TAB_TASKS"] = "\n".join(
        f"{F.TASK[t]} & {sizes[t][0]:,} & {sizes[t][1]:,} & {sizes[t][2]:,} & {cir[t]:.1f} & "
        f"{100 * q.loc[t, 'lr']:.1f} & {100 * q.loc[t, 'mlp']:.1f} & {med[t]:.2f} & {low[t]:.1f} \\\\"
        for t in ORDER
    )
cap = pd.read_csv(C + "/cap.csv")
lc = np.log(1 / 0.01) + np.log(1 / 0.8)
g = cap.groupby(["task", "T"]).mean(numeric_only=True).reset_index()
dev, rdev = {}, {}
for t in ORDER:
    x = g[(g.task == t) & (g["T"] >= 256)]
    r = np.sqrt(x["T"].values)
    a, b_ = np.polyfit(r, x["hedge"].values, 1)[0], np.polyfit(r, x["refuse"].values, 1)[0]
    pa, pb = x["f0"].iloc[0] * np.sqrt(2 * lc), x["f0"].iloc[0] * np.sqrt(lc / 2)
    N[f"cap.meas.{t}"], N[f"cap.pred.{t}"], N[f"cap.rmeas.{t}"], N[f"cap.rpred.{t}"] = f2(a), f2(pa), f2(b_), f2(pb)
    dev[t], rdev[t] = 100 * abs(a / pa - 1), 100 * abs(b_ / pb - 1)
N["cap.devmax"] = f0(max(dev.values()))
N["cap.rdevmax"] = f0(max(rdev.values()))
N["cap.devtask"] = F.TASK[max(dev, key=dev.get)]
N["cap.rdevtask"] = F.TASK[max(rdev, key=rdev.get)]
x = cap[cap["T"] == 1024].mean(numeric_only=True)
N["cap.n"] = f0(len(cap[cap["T"] == 1024]))
N["cap.refused"], N["cap.hedge1024"], N["cap.refuse1024"], N["cap.un1024"], N["cap.run1024"] = (
    f1(100 * x.refused),
    f1(x.hedge),
    f1(x.refuse),
    f1(100 * x.hedge_un),
    f1(100 * x.refuse_un),
)
N["cap.mT"] = f3(np.sqrt(lc / 2 / 1024))
N["cap.mstar"] = f3(x.mstar)
RV = pd.read_csv(C + "/rivals.csv")
Z = RV.groupby("rule").mean(numeric_only=True)
pc = lambda x: "0" if x == 0 else "$<$0.001" if x < 5e-6 else f"{100 * x:.3f}" if x < 0.001 else f"{100 * x:.2f}"
normal = min((r for r in Z.index if r.startswith("normal")), key=lambda r: Z.loc[r, "shots"])
N["rul.normal"] = normal[6:]
KEYS = dict(
    f128=("fixed128", "Fixed budget, 128 shots"),
    f1024=("fixed1024", "Fixed budget, 1,024 shots"),
    e95=("escalation0.95", "Escalation, 95\\% margins"),
    e99=("escalation0.99", "Escalation, 99\\% margins"),
    wald=("wald", "Wald's test for margins of 0.05"),
    bayes=("bayes", "Posterior probability of 99\\%"),
    hf=("hedge_forced", "Hedged bet, majority at the cap"),
    eb=("bernstein_plugin", "Empirical Bernstein"),
    hoeff=("hoeffding7", "Hoeffding, seven looks"),
    gs=("gs7", "Group sequential, seven looks"),
    fixc=("fixed1024_certified", "One look at 1,024 shots"),
    normal=(normal, "Normal mixture"),
    pop=("population", "Bet, population margins known"),
    mix=("mix", "Bet without a surrogate"),
    hedge=("hedge", "Hedged bet on the exact surrogate"),
)
N["rul.exactacc"] = f2(100 * Z.loc["infinite", "accuracy"])


def rule(k):
    r = Z.loc[KEYS[k][0]]
    n_, a_ = f1(100 * r.none) if r.none > 5e-4 else "0", f1(100 * r.above) if r.above else "0"
    N[f"rul.shots.{k}"], N[f"rul.wrong.{k}"], N[f"rul.above.{k}"], N[f"rul.none.{k}"], N[f"rul.acc.{k}"] = (
        shots(r.shots),
        pc(r.wrong),
        a_,
        n_,
        f2(100 * r.accuracy),
    )
    N[f"rul.worst.{k}"] = f1(100 * RV[RV.rule == KEYS[k][0]].worst.max())
    return f"{KEYS[k][1]} & {shots(r.shots)} & {pc(r.wrong)} & {a_} & {n_} & {f1(100 * r.accuracy)} \\\\"


N["TAB_RULES"] = (
    "\n".join(rule(k) for k in ("f128", "f1024", "e95", "e99", "wald", "bayes", "hf"))
    + "\n\\midrule\n"
    + "\n".join(rule(k) for k in ("fixc", "eb", "hoeff", "gs", "pop", "normal", "mix", "hedge"))
)
near = []
for f in sorted(glob.glob(C + "/one/*.pkl")):
    d = pickle.load(open(f, "rb"))
    k_ = abs(d["p"] - 0.5) < 0.05
    near.append(((d["p"] > 0.5) == (d["y"] > 0.5))[k_])
N["rul.nearacc"] = f0(100 * np.concatenate(near).mean())
N["rul.bayessave"] = f0(100 * (1 - Z.loc["bayes", "shots"] / Z.loc["hedge", "shots"]))
N["rul.times"] = f0(1024 / Z.loc["hedge", "shots"])
one = 100 * (1 - D["hedge"] / D["mix"])
N["task.savecmin"], N["task.savecmax"] = f1(one.min()), f1(one.max())
pair = D.groupby(["task", "seed"])[["hedge", "mix"]].sum().unstack("task")
rg = np.random.default_rng(0)
bs = []
for _ in range(10000):
    i = rg.integers(0, len(pair), (len(pair), len(ORDER)))
    h_, m_ = (sum(pair[c][t].values[i[:, k]].sum() for k, t in enumerate(ORDER)) for c in ("hedge", "mix"))
    bs.append(100 * (1 - h_ / m_))
N["task.savelo"], N["task.savehi"] = (f1(x) for x in np.percentile(bs, [2.5, 97.5]))
se = (D.groupby("task")[cols].std() / np.sqrt(D.groupby("task")[cols].count())).max(axis=1)
N["task.sebreast"] = f1(np.ceil(10 * se["breast"]) / 10)
N["task.serest"] = f1(np.ceil(10 * se.drop("breast").max()) / 10)
N["task.se"] = se.to_dict()
P = pd.read_csv(C + "/policy.csv")
m = P.groupby("surrogate").mean(numeric_only=True)
for s in m.index:
    for k in "ABCD":
        N[f"pol.{k}.{s}"] = f1(m.loc[s, k])
e = m.loc["exact"]
N["pol.saveB"], N["pol.saveC"], N["pol.saveD"] = (
    f0(100 * (e.A - e.B) / e.A),
    f0(100 * (e.B - e.C) / e.A),
    f0(100 * (e.C - e.D) / e.A),
)
N["pol.saveCD"] = f0(100 * (e.B - e.D) / e.A)
N["pol.gs7"], N["pol.hoeff7"] = f1(e.gs7), f0(e.hoeff7)
labs = [100 * e[k + "_lab"] for k in "ABCD"]
N["pol.labmin"], N["pol.labmax"] = f1(min(labs)), f1(max(labs))
N["pol.audit"] = f0(round(e.audit, -2))
N["pol.breakeven"] = f0(round(e.audit / (e.C - e.D), -2))
N["pol.n"] = f0(len(P[P.surrogate == "exact"]))
N["pol.factor"] = f1(e.A / e.D)
U = pd.read_csv(C + "/audit.csv")
a1 = U[U.eps == 0.01].groupby("surrogate").mean(numeric_only=True)
wm = U[U.eps == 0.01].groupby("surrogate").violated.max()
lb = dict(
    exact="Exact",
    order3="Three-angle products",
    order2="Two-angle products",
    shots64="Learned from 64 shots",
    order1="Single angles",
    twin="Trained on class labels",
)
N["TAB_AUDIT"] = "\n".join(
    f"{lb[s]} & {100 * (1 - a1.loc[s, 'disagree']):.1f} & {100 * a1.loc[s, 'skip']:.1f} & "
    f"{f1(a1.loc[s, 'per_input'])} & {f1(a1.loc[s, 'rest'])} & {100 * wm[s]:.1f} \\\\"
    for s in lb
)
for s in lb:
    N[f"aud.skip.{s}"], N[f"aud.rest.{s}"], N[f"aud.before.{s}"], N[f"aud.cost.{s}"] = (
        f1(100 * a1.loc[s, "skip"]),
        f1(a1.loc[s, "rest"]),
        f1(a1.loc[s, "per_input"]),
        f0(round(a1.loc[s, "audit"], -2)),
    )
N["aud.worst"] = f1(100 * U.violated.max())
N["aud.settings"] = f0(len(U))
a2 = U[(U.eps == 0.02) & (U.surrogate == "exact")].mean(numeric_only=True)
N["aud.skip2"], N["aud.cost2"] = f1(100 * a2.skip), f0(round(a2.audit, -2))
N["aud.n"] = f0(len(U[(U.eps == 0.01) & (U.surrogate == "exact")]))
N["aud.n3"] = f0(len(U[(U.eps == 0.01) & (U.surrogate == "order3")]))
if len(glob.glob(C + "/noise/*.pkl")) >= 270:
    V = F.noise_table()
    N["dev.n"] = f0(len(V))
    ov = 100 * (V.online / V.oracle - 1)
    for d in ("fez", "torino", "sherbrooke"):
        N[f"dev.eta.{d}"] = f2(V[V.device == d].eta.mean())
        N[f"dev.etalo.{d}"] = f2(V[V.device == d].eta.min())
        N[f"dev.etahi.{d}"] = f2(V[V.device == d].eta.max())
    for k in ("mix", "oracle", "ideal1", "ideal8", "online"):
        N[f"dev.{k}"] = f1(V[k].mean())
    N["dev.onlinemean"], N["dev.onlinemax"], N["dev.onlineavg"] = (
        f1(ov.mean()),
        f0(ov.max()),
        f1(100 * (V.online.mean() / V.oracle.mean() - 1)),
    )
    N["dev.agree"] = f1(100 * V.agree.mean())
    N["dev.agreemin"] = f1(100 * V.agree.min())
    N["dev.resid"] = f1(100 * V.residual.mean())
    N["dev.err"] = f"{100 * V.err.max():.3f}"
    N["dev.un"] = f1(V.oracle_un.mean())
    N["dev.onun"] = f1(V.online_un.mean())
    V["law"] = np.where(V.eta > 0.5, V.eta**2 / (2 * V.eta - 1), np.inf)
    V["ratio"] = V.ideal1 / V.oracle
    N["dev.table"] = (
        V.groupby(["circuit", "device"])[["n2", "eta", "ratio", "law"]].mean().round(3).reset_index().to_dict("records")
    )
    from scipy.optimize import brentq

    N["dev.residmax"] = f1(100 * V.residual.max())
    four = V.circuit.isin(["Q4L1", "Q4L3"])
    N["dev.eta4"] = f2(V[four & (V.device != "sherbrooke")].eta.mean())
    N["dev.eta8.sherbrooke"] = f2(V[~four & (V.device == "sherbrooke")].eta.mean())
    for key, g_ in (("fez", 0), ("sher", 1), ("eight", 2)):
        _, cs, vs, _, _ = F.GROUPS[g_]
        x_, eta_ = F.noise_inputs(cs, vs)
        y_, c_ = F.binned(x_)
        N[f"dev.g.{key}.eta"] = f2(eta_)
        N[f"dev.g.{key}.crit"] = (
            f3(brentq(lambda m_: float(F.ideal_growth(eta_, m_)), 1e-4, 0.4999999)) if key != "fez" else None
        )
        N[f"dev.g.{key}.mid"], N[f"dev.g.{key}.end"], N[f"dev.g.{key}.min"], N[f"dev.g.{key}.bins"] = (
            f0(y_[8, 1]),
            f0(y_[-1, 1]),
            f0(y_[:, 1].min()),
            y_.round(2).tolist(),
        )
    N["dev.err"] = f"{100 * V.err.max():.3f}"
    n2 = V.groupby(["circuit", "device"]).n2.mean().unstack()
    ang = {c: M.K.circuit(*M.CIRCUITS[c])[1] for c in F.CIRC}
    tab = []
    from ibm.noise_models import noise as NZ

    def gates(c_, v_):
        r_, m_ = M.load("mnist49", c_, "one", 0)
        return int(NZ.compiled(v_, m_.n, m_.ops, m_.P["c"], idle=False)[0].count_ops()[NZ.device(v_)[2]])

    for c in F.CIRC:
        n, l, d = M.CIRCUITS[c]
        q = sorted({gates(c, v_) for v_ in ("fez", "torino", "sherbrooke")})
        assert c not in set(V.circuit) or set(V[V.circuit == c].n2) == set(q)
        tab.append(
            f"{c} & {n} & {l} & {d} & {ang[c]} & {(2 * l + 1) ** n:,} & " + " to ".join(str(x_) for x_ in q) + " \\\\"
        )
    N["TAB_CIRCUITS"] = "\n".join(tab)
    N["dev.n2lo"], N["dev.n2hi"] = f0(V.n2.min()), f0(V.n2.max())
if len(glob.glob(C + "/heads/*.pkl")) >= 360:
    Q = F.head_points()
    mod = (
        Q.groupby(["task", "circuit", "readout", "seed"])
        .agg(
            acc=("acc", "first"),
            nll=("nll", "first"),
            ece=("ece", "first"),
            scale=("scale", "first"),
            hedge=("hedge", "mean"),
            mix=("mix", "mean"),
            un=("hedge_un", "mean"),
            kinf=("kinf", "median"),
            conf=("conf", "median"),
        )
        .reset_index()
    )
    r = mod.groupby("readout").mean(numeric_only=True)
    N["head.n"] = f0(len(mod))
    for k in ("one", "unit", "free"):
        (
            N[f"head.acc.{k}"],
            N[f"head.nll.{k}"],
            N[f"head.ece.{k}"],
            N[f"head.hedge.{k}"],
            N[f"head.mix.{k}"],
            N[f"head.conf.{k}"],
            N[f"head.un.{k}"],
        ) = (
            f1(100 * r.loc[k, "acc"]),
            f3(r.loc[k, "nll"]),
            f3(r.loc[k, "ece"]),
            f0(r.loc[k, "hedge"]),
            f0(r.loc[k, "mix"]),
            f1(100 * r.loc[k, "conf"]),
            f1(100 * r.loc[k, "un"]),
        )
        x = Q[Q.readout == k]
        bb = x[(x.conf > 0.95) & (x.conf <= 0.99)]
        N[f"head.b95.{k}"] = f0(bb.hedge.median())
        N[f"head.mom.{k}"] = f1(100 * (x.moment / x.kinf).mean())
        y = x[x.hedge_un < 0.01]
        N[f"head.ratio.{k}"] = f1(100 * ((y.hedge * y.kinf / F.CERT).mean() - 1))
    rr = [float(N[f"head.ratio.{k}"]) for k in ("one", "unit", "free")]
    N["head.ratiolo"], N["head.ratiohi"] = f0(min(rr)), f0(max(rr))
    N["head.times"] = f1(r.loc["free", "hedge"] / r.loc["one", "hedge"])
    N["head.scale"] = f1(mod[mod.readout == "free"].scale.median())
    N["head.err"] = f1(100 * Q.err.max())
    N["head.again"] = f2(100 * pd.read_csv(C + "/heads_level.csv").again.max())
    N["head.kratio"] = f1(r.loc["one", "kinf"] / r.loc["free", "kinf"])
if os.path.exists(C + "/scale.csv"):
    X = pd.read_csv(C + "/scale.csv")
    g = X.groupby(["n", "order"]).mean(numeric_only=True)
    SIZES = sorted(X.n.unique())
    rows = []
    for n in SIZES:
        for o in (1, 2, 3):
            r = g.loc[(n, o)]
            rows.append(
                f"{n}, {o} & {r.terms:,.0f} & {fm(r.regret)} & {100 * r.agree:.1f} & {f1(r.shots)} & "
                f"{f1(g.loc[(n, -1), 'shots'])} & {f1(g.loc[(n, 0), 'shots'])} \\\\"
            )
            (
                N[f"scale.{n}.{o}.shots"],
                N[f"scale.{n}.{o}.agree"],
                N[f"scale.{n}.{o}.regret"],
                N[f"scale.{n}.{o}.terms"],
            ) = (f1(r.shots), f1(100 * r.agree), fm(r.regret), f"{r.terms:,.0f}")
        N[f"scale.{n}.exact"], N[f"scale.{n}.none"] = f1(g.loc[(n, -1), "shots"]), f1(g.loc[(n, 0), "shots"])
    q = [100 * (1 - g.loc[(n, -1), "shots"] / g.loc[(n, 0), "shots"]) for n in SIZES]
    N["scale.savemin"], N["scale.savemax"] = f1(min(q)), f1(max(q))
    N["scale.gap2"] = [float(g.loc[(n, 2), "shots"] - g.loc[(n, -1), "shots"]) for n in SIZES]
    N["TAB_SCALE"] = "\n".join(rows)
if os.path.exists(C + "/batchcost.csv"):
    q = pd.read_csv(C + "/batchcost.csv").groupby("c").mean(numeric_only=True)
    for k in ("exact", "order2", "shots64", "twin", "sharp3"):
        for c, r in q.iterrows():
            N[f"bat.save.{k}.{c:g}"] = f1(100 * (1 - r[k] / r.common))
        N[f"bat.maxsave.{k}"] = f0(100 * (1 - q[k] / q.common).max())
    for c, r in q.iterrows():
        N[f"bat.common.{c:g}"], N[f"bat.exact.{c:g}"] = shots(r.common), shots(r.exact)
        N[f"bat.cs.{c:g}"], N[f"bat.cb.{c:g}"] = shots(r.common_shots), f2(r.common_batches)
        N[f"bat.es.{c:g}"], N[f"bat.eb.{c:g}"] = shots(r.exact_shots), f2(r.exact_batches)
    N["bat.sharpratio"] = f1((q.sharp3 / q.common).max())
    N["bat.open"] = [
        float(100 * q.common_open.min()),
        float(100 * q.common_open.max()),
        float(100 * q.exact_open.min()),
        float(100 * q.exact_open.max()),
    ]
if os.path.exists(C + "/four.csv"):
    q = pd.read_csv(C + "/four.csv")
    g, a = q.groupby("task").mean(numeric_only=True), q.mean(numeric_only=True)
    nm = dict(mnist="MNIST", fashion="Fashion-MNIST", kmnist="KMNIST")
    line = lambda n, r: (
        f"{n} & {r.accuracy:.1f} & {r.agree:.1f} & {shots(r.none)} & {shots(r.exact8)} & "
        f"{shots(r.order28)} & {shots(r.sharp38)} & {r.exact8_open:.1f} \\\\"
    )
    N["TAB_FOUR"] = "\n".join(line(nm[t], g.loc[t]) for t in nm) + "\n\\midrule\n" + line("All", a)
    N["four.n"] = f0(len(q))
    for k in ("none", "exact1", "exact8", "order28", "sharp38"):
        N[f"four.{k}"], N[f"four.open.{k}"] = shots(a[k]), f1(a[k + "_open"])
    N["four.save"], N["four.save2"] = f0(100 * (1 - a.exact8 / a.none)), f0(100 * (1 - a.order28 / a.none))
    x = 100 * (1 - g.exact8 / g.none)
    N["four.savemin"], N["four.savemax"] = f0(x.min()), f0(x.max())
    N["four.worst"] = f1(max(q[k + "_worst"].max() for k in ("none", "exact1", "exact8", "order28", "sharp38")))
    N["four.wrong"] = f3(max(a[k + "_wrong"] for k in ("none", "exact1", "exact8", "order28", "sharp38")))
    N["four.fixed"] = f2(a.fixed_wrong)
    N["four.again"] = f2(100 * pd.read_csv(C + "/four_level.csv").again.max())
    N["four.times"] = f1(1024 / a.exact8)
    from src.analysis.four_classes import pair_rate

    low = lambda fs, rate: np.mean([(rate(pickle.load(open(f, "rb"))) < 0.005).mean() for f in sorted(glob.glob(fs))])
    N["four.low"] = f1(100 * low(C + "/four/*.pkl", lambda d: pair_rate(d["p"])))
    N["four.lowtwo"] = f1(100 * low(C + "/one/*.pkl", lambda d: K.kl(d["p"], 0.5)))
    q = pd.read_csv(C + "/classes.csv").set_index("classes")
    for k, r in q.iterrows():
        N[f"cls.save.{k}"], N[f"cls.none.{k}"], N[f"cls.hedged.{k}"], N[f"cls.floor.{k}"] = (
            f0(r.saved),
            f0(r.none),
            f0(r.hedged),
            f0(r.floor),
        )
        N[f"cls.nats.{k}"] = f1((r.none - r.exact) * r.rate)
    x = q[q.index >= 3]
    N["cls.hedgedmin"], N["cls.hedgedmax"], N["cls.nonemin"], N["cls.nonemax"] = (
        f0(v) for v in (x.hedged.min(), x.hedged.max(), x.none.min(), x.none.max())
    )
if os.path.exists(C + "/settings.csv"):
    q = pd.read_csv(C + "/settings.csv")
    a = q.mean(numeric_only=True)
    N["set.n"], N["set.acc"] = f0(len(q)), f1(a.accuracy)
    kk = ("none", "learned", "stakes", "design", "sharp3")
    for k in kk:
        N[f"set.{k}"], N[f"set.open.{k}"], N[f"set.ratio.{k}"] = shots(a[k]), f1(a[k + "_open"]), f2(a[k + "_ratio"])
        N[f"set.save.{k}"], N[f"set.over.{k}"] = f1(100 * (1 - a[k] / a.none)), f0(100 * (a[k + "_ratio"] - 1))
    N["set.worst"] = f2(max(q[k + "_wrong"].max() for k in kk))
    N["set.extra"] = f1(100 * (a.stakes - a.design) / a.none)
    y = [pickle.load(open(f, "rb"))["info"][:, 2:4] for f in sorted(glob.glob(C + "/settings/*.pkl"))]
    y = np.concatenate(y)
    N["set.spread"] = f1(np.median(y.max(1) / y.min(1)))
    N["set.equal"] = f1(100 * (np.mean(2 * (y**2).sum(1) / y.sum(1) ** 2) - 1))
if os.path.exists(C + "/learn.csv"):
    q = pd.read_csv(C + "/learn.csv")
    for k, r in q.groupby("strength").mean(numeric_only=True).iterrows():
        w_ = q[q.strength == k]
        for c in ("none", "oracle", "learned", "changed"):
            N[f"lrn.{c}.{k}"] = f1(r[c])
        N[f"lrn.resid.{k}"], N[f"lrn.excess.{k}"], N[f"lrn.worst.{k}"] = (
            f1(100 * r.residual),
            f1(100 * (r.learned / r.oracle - 1)),
            f1(100 * (w_.learned / w_.oracle - 1).max()),
        )
    N["lrn.short"], N["lrn.shortmean"], N["lrn.bound"] = f2(q.short.max()), f2(q.short.mean()), f2(np.log(50))
    N["lrn.err"] = f2(q.wrong.max())
    N["lrn.n"], N["lrn.all"], N["lrn.maxratio"] = (
        f0((q.strength == 0).sum()),
        f0(len(q)),
        f3((q.learned / q.none).max()),
    )
if os.path.exists(C + "/recorded.csv"):
    X, V = pd.read_csv(C + "/recorded.csv"), pd.read_csv(C + "/recorded_wrong.csv")
    P_ = X[X.ideal != 0.5]
    kk = ["none", "alone", "hedged", "first", "learned", "own"]
    g, a = P_.groupby("processor")[kk].mean(), P_[kk].mean()
    for k in kk:
        N[f"rec.{k}"] = f0(a[k])
        x = 100 * (1 - g[k] / g.none)
        N[f"rec.save.{k}"], N[f"rec.savemin.{k}"], N[f"rec.savemax.{k}"] = (
            f0(100 * (1 - a[k] / a.none)),
            f0(x.min()),
            f0(x.max()),
        )
        for t, r in g.iterrows():
            N[f"rec.{k}.{t}"] = f0(r[k])
    x = g.alone / g.none
    N["rec.times"], N["rec.timesmin"], N["rec.timesmax"] = f1(a.alone / a.none), f1(x.min()), f1(x.max())
    N["rec.excess"] = f1(100 * (a.learned / a.own - 1))
    N["rec.excessmax"] = f1(100 * (g.learned / g.own - 1).max())
    v = V.groupby("rule")[["inputs", "wrong"]].sum()
    N["rec.inputs"], N["rec.predicted"] = (f"{v.inputs[k]:,}".replace(",", "{,}") for k in ("none", "learned"))
    N["rec.wrong"] = f2(100 * v.wrong["none"] / v.inputs["none"])
    N["rec.wrongsur"] = f2((100 * v.wrong / v.inputs).drop("none").max())
    V["share"] = 100 * V.wrong / V.inputs
    far, near = V[V.margin_from >= 0.02], V[V.margin_from < 0.02]
    N["rec.wrongfar"] = f1(far.share.max())
    r = near.loc[near.share.idxmax()]
    N["rec.near"] = f"{r.wrong:.0f} of {r.inputs:,.0f}".replace(",", "{,}")
    r = X.groupby("processor")[["shuffled", "none"]].mean()
    N["rec.shuffle"] = f1(100 * abs(X.shuffled.mean() / X.none.mean() - 1))
    N["rec.shufflemax"] = f1((100 * (r.shuffled / r.none - 1)).abs().max())
    N["rec.exact"] = f1(100 * abs(X.none_exact.mean() / X.none.mean() - 1))
    N["rec.exactmed"] = f1((100 * (X.none_exact / X.none - 1)).abs().median())
    N["rec.lag"], N["rec.lagmax"] = f3(X.lag1.mean()), f3(X.lag1.abs().max())
    N["rec.drift"], N["rec.driftmed"] = f0(X.drift.max()), f1(X.drift.median())
    N["rec.etamax"], N["rec.etamed"] = f2(P_.eta.max()), f2(P_.eta.median())
    N["rec.flips"], N["rec.cases"] = int((P_.eta < 0).sum()), len(P_)
    N["rec.changed"] = f1(P_.changed.mean())
if os.path.exists(C + "/drift.csv"):
    q = pd.read_csv(C + "/drift.csv")
    g = q.groupby(["move", "audit"]).mean(numeric_only=True)
    rows = []
    for m_ in (0.0, 0.1, 0.2, 0.4):
        o_, r_ = g.loc[(m_, "once")], g.loc[(m_, "running")]
        rows.append(
            f"{m_:g} & {o_.changed:.1f} & {f0(o_.wrong)} & {o_.exceeded:.1f} & {o_.shots:.1f} & "
            f"{f0(r_.wrong)} & {r_.exceeded:.1f} & {shots(r_.shots)} & {shots(o_.all_shots)} \\\\"
        )
        for n_, x_ in (("once", o_), ("running", r_)):
            (
                N[f"dri.wrong.{n_}.{m_:g}"],
                N[f"dri.over.{n_}.{m_:g}"],
                N[f"dri.shots.{n_}.{m_:g}"],
                N[f"dri.ans.{n_}.{m_:g}"],
            ) = (
                f0(x_.wrong),
                f0(x_.exceeded),
                shots(x_.shots),
                f0(x_.answered),
            )
        N[f"dri.changed.{m_:g}"], N[f"dri.all.{m_:g}"] = f1(o_.changed), shots(o_.all_shots)
        N[f"dri.conf.{m_:g}"] = f1(o_.changed_confident)
    N["TAB_DRIFT"] = "\n".join(rows)
    N["dri.streams"] = f0(100 * len(q) / 2)
    N["dri.probes"] = f1(g.loc[(0.0, "running"), "probes"])
    N["dri.within"] = f2(100 * float(np.load(C + "/drift_tracks.npz")["within"]))
    N["dri.worst"] = f1(q[q.audit == "running"].exceeded.max())
c = float(K.certificate_nats(0.01))
N["th.cert"] = f2(c)
N["th.min"] = f1(c / np.log(2))
N["th.bound"] = f2((np.log(100) + np.log(2)) / c)
N["th.lim"] = f2(np.log(100) / c)
N["th.w"] = f2(np.log(1 / 0.8))
N["th.lag50"] = f2(0.5 * np.log(np.pi * 50 / 8))
N["th.m299"] = int(np.ceil(np.log(0.05) / np.log(0.99)))
N["th.m302"] = int(np.ceil(np.log(0.05) / np.log(1 - 0.0099)))
N["th.C"] = f2(lc)
json.dump(N, open(C + "/numbers.json", "w"), indent=1, default=float)
if __name__ == "__main__":
    print(len(N), "numbers and table bodies written to numbers.json")
