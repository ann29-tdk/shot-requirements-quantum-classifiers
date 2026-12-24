import glob, os, pickle
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

from src.simulator import core as K
from src.training import models as M

C = M.CACHE
BLUE, ORANGE, GREEN, PURPLE, GREY, DARK = "#1F5A99", "#C8641B", "#2B7A5E", "#7A4B94", "#6B6B6B", "#222222"
LB, LO, LG = "#C9DAEC", "#F3D3BB", "#DDDDDD"
TASK = {
    "mnist49": "MNIST 4/9",
    "fashion06": "Fashion-MNIST",
    "kmnist56": "KMNIST",
    "breast": "BreastMNIST",
    "pneumonia": "PneumoniaMNIST",
    "wdbc": "WDBC",
}
CIRC = ["Q4L1", "Q4L3", "Q6L2", "Q8L1"]
CERT = float(K.certificate_nats(0.01))


def plain(ax, axis, ticks, labels=None):
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_minor_locator(NullLocator())
    a.set_minor_formatter(NullFormatter())
    (ax.set_xticklabels if axis == "x" else ax.set_yticklabels)([f"{t:g}" for t in ticks] if labels is None else labels)


def margins(fig, l, r, t, b):
    W, H = fig.get_size_inches()
    fig.subplots_adjust(left=l / W, right=1 - r / W, top=1 - t / H, bottom=b / H)


def mark(letter, ax, name, inch):
    letter(ax, name, dx=-inch / (ax.get_position().width * ax.figure.get_size_inches()[0]), dy=1.0)


def one_input(W, letter):
    z = np.load(C + "/curve.npz")
    p = z["p"]
    k = p >= 0.5949
    k &= p <= 0.9901
    x = p[k]
    kin = K.kl(x, 0.5)
    g = {n: z[n][k, 0] for n in ("exact", "hedge", "mix", "gs7", "hoeff7")}
    fig, ax = plt.subplots(1, 2, figsize=(W, 0.36 * W + 0.75), gridspec_kw=dict(wspace=0.3))
    a, b = ax
    margins(fig, 0.47, 0.06, 0.52, 0.4)
    st = [
        ("hoeff7", GREY, 1.0, (0, (1, 1.2)), "Hoeffding, seven looks"),
        ("gs7", GREY, 1.2, (0, (5, 1.5)), "group sequential, seven looks"),
        ("mix", BLUE, 1.4, "-", "betting without a surrogate"),
        ("hedge", ORANGE, 1.6, "-", "exact surrogate, $w=0.8$"),
    ]
    for n, col, lw, ls, _ in st:
        a.plot(x, g[n], color=col, lw=lw, ls=ls)
    a.plot(x, z["floor"][k], color=DARK, lw=1.0)
    a.set_yscale("log")
    a.set_ylim(5, 700)
    plain(a, "y", [5, 10, 20, 50, 100, 200, 500])
    a.set_xlim(0.59, 1.0)
    plain(a, "x", [0.6, 0.7, 0.8, 0.9, 1.0], ["0.6", "0.7", "0.8", "0.9", "1.0"])
    a.set_xlabel("Probability of the likelier outcome")
    a.set_ylabel("Average number of shots")
    a.grid(axis="y", color="#E6E6E6", lw=0.6)
    a.set_axisbelow(True)
    h = [Line2D([], [], color=col, lw=lw, ls=ls) for _, col, lw, ls, _ in st] + [Line2D([], [], color=DARK, lw=1.0)]
    fig.legend(
        h,
        [q[-1] for q in st] + ["floor"],
        loc="upper center",
        ncol=3,
        handlelength=2.0,
        columnspacing=1.4,
        labelspacing=0.3,
        bbox_to_anchor=(0.5, 1.01),
    )
    lo, ov, ig = np.full(len(x), CERT), g["exact"] * kin, g["mix"] * kin
    b.fill_between(x, 0, lo, color=LG, lw=0)
    b.fill_between(x, lo, ov, color=LO, lw=0)
    b.fill_between(x, ov, np.maximum(ig, ov), color=LB, lw=0)
    b.plot(x, lo, color=DARK, lw=1.0)
    b.plot(x, ov, color=ORANGE, lw=1.4)
    b.plot(x, ig, color=BLUE, lw=1.4)
    b.plot(x, g["gs7"] * kin, color=GREY, lw=1.2, ls=(0, (5, 1.5)))
    b.set_xlim(0.59, 1.0)
    plain(b, "x", [0.6, 0.7, 0.8, 0.9, 1.0], ["0.6", "0.7", "0.8", "0.9", "1.0"])
    b.set_ylim(0, 10.6)
    b.set_yticks([0, 2, 4, 6, 8, 10])
    b.set_xlabel("Probability of the likelier outcome")
    b.set_ylabel(r"Bill $K_{\mathrm{inf}}\,\mathrm{E}[\tau]$ (nats)")
    s = plt.rcParams["legend.fontsize"]
    b.text(0.605, 2.2, "certificate", fontsize=s, color=DARK, va="center")
    b.text(0.85, 3.6, "overshoot", fontsize=s, color="#A04E12", va="center", ha="center")
    b.annotate("", (0.85, 4.68), (0.85, 3.95), arrowprops=dict(arrowstyle="-", color="#A04E12", lw=0.8))
    b.text(0.603, 5.27, "ignorance", fontsize=s, color=BLUE, va="center")
    mark(letter, a, "a", 0.42)
    mark(letter, b, "b", 0.4)
    return fig


SUR = [
    ("order3", "products of 3"),
    ("order2", "products of 2"),
    ("order1", "single angles"),
    ("shots64", "learned, 64 shots"),
    ("twin", "class labels only"),
    ("flat3", "underconfident"),
    ("sharp3", "overconfident"),
    ("flipped", "flipped"),
]


def surrogate_table():
    rows = []
    for f in sorted(glob.glob(C + "/one/*.pkl")):
        t, c, s = os.path.basename(f)[:-4].rsplit("_", 2)
        d = pickle.load(open(f, "rb"))
        p = d["p"]
        for n, _ in SUR:
            if n not in d["q"]:
                continue
            q = np.clip(d["q"][n], 1e-9, 1 - 1e-9)
            u, h = d["w1_" + n], d["w8_" + n]
            err = max(np.where(p > 0.5, v[:, 2], v[:, 1]).max() for v in (u, h))
            rows.append(
                (
                    t,
                    c,
                    int(s),
                    n,
                    K.kl(p, q).mean(),
                    ((q > 0.5) == (p > 0.5)).mean(),
                    u[:, 0].mean(),
                    h[:, 0].mean(),
                    u[:, 3].mean(),
                    h[:, 3].mean(),
                    d["mix"][:, 0].mean(),
                    d["exact"][:, 0].mean(),
                    d["hedge"][:, 0].mean(),
                    err,
                )
            )
    return pd.DataFrame(
        rows, columns="task circuit seed surrogate regret agree w1 w8 w1_un w8_un mix exact hedge err".split()
    )


def wrong_surrogate(W, letter):
    z = np.load(C + "/curve.npz")
    H = pd.read_csv(C + "/weight.csv")
    R = pd.read_csv(C + "/predict.csv")
    ht = 0.72 * W + 0.75
    fig = plt.figure(figsize=(W, ht))
    gs = fig.add_gridspec(2, 2, hspace=0.42 if W < 6 else 0.36, wspace=0.3)
    a, b, c, d = (fig.add_subplot(gs[i, j]) for i in (0, 1) for j in (0, 1))
    margins(fig, 0.47, 0.06, 0.18, 0.4)
    s = plt.rcParams["legend.fontsize"]
    r = np.linspace(0.12, 1.985, 400)
    a.plot(r, 1 / (r * (2 - r)), color=DARK, lw=1.1)
    st = (("0.55", "o", ORANGE), ("0.6", "s", BLUE), ("0.7", "^", GREEN), ("0.8", "D", PURPLE))
    for n, m, col in st:
        v = z["law_" + n]
        k = v[:, 3] < 0.02
        a.plot(v[k, 0][::2], v[k, 1][::2], m, color=col, ms=3.4, mfc="none", mew=0.9)
    a.set_yscale("log")
    a.set_ylim(0.93, 6.5)
    plain(a, "y", [1, 2, 3, 4, 5, 6])
    a.set_xlim(0.1, 2.1)
    a.axvline(2, color=GREY, lw=0.8, ls=(0, (4, 2)))
    a.set_xticks([0.5, 1, 1.5, 2])
    a.set_xlabel("Stake relative to the best stake, $r$")
    a.set_ylabel("Bill relative to the best stake")
    a.legend(
        [Line2D([], [], color=DARK, lw=1.1)]
        + [Line2D([], [], color=c_, marker=m_, ls="", mfc="none", ms=3.4, mew=0.9) for _, m_, c_ in st],
        ["$1/(r(2-r))$"] + [f"$p={n}$" for n, _, _ in st],
        loc="upper center",
        bbox_to_anchor=(0.53, 1.04),
        handlelength=1.4,
        labelspacing=0.22,
        handletextpad=0.5,
    )
    for n, col, m, ls, lab in (
        ("exact", ORANGE, "o", "-", "exact"),
        ("shots64", GREEN, "^", (0, (5, 1.5)), "learned, 64 shots"),
        ("sharp3", PURPLE, "s", (0, (1.5, 1.2)), "overconfident"),
    ):
        v = H[H.surrogate == n].groupby("w").shots.mean()
        b.plot(v.index, v.values, marker=m, color=col, ms=3.4, lw=1.2, ls=ls, label=lab)
    base = H[(H.surrogate == "exact") & (H.w == 0)].shots.mean()
    b.axhline(base, color=BLUE, lw=0.9, ls=(0, (4, 2)), zorder=0)
    b.set_xlabel("Share $w$ that follows the surrogate")
    b.set_ylabel("Shots per input")
    b.set_xlim(-0.04, 1.04)
    b.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    b.set_yscale("log")
    b.set_ylim(62, 270)
    plain(b, "y", [70, 100, 150, 200, 250])
    b.legend(loc="upper left", handlelength=2.2, labelspacing=0.25)
    S = surrogate_table().groupby("surrogate").mean(numeric_only=True)
    full = S.loc["order2"]
    pts = [("exact", 100.0, full["exact"], full["hedge"])] + [
        (n, 100 * S.loc[n, "agree"], S.loc[n, "w1"], S.loc[n, "w8"]) for n, _ in SUR if n != "flipped"
    ]
    for n, x, u, h in pts:
        c.plot([x, x], [h, u], color="#CFCFCF", lw=1.0, zorder=1)
        c.plot(x, u, "o", color=ORANGE, ms=4.4, zorder=3)
        c.plot(x, h, "o", mfc="white", mec=ORANGE, mew=1.0, ms=4.0, zorder=3)
    c.axhline(full["mix"], color=BLUE, lw=0.9, ls=(0, (4, 2)), zorder=0)
    c.set_yscale("log")
    c.set_ylim(62, 270)
    plain(c, "y", [70, 100, 150, 200, 250])
    c.set_ylabel("Shots per input")
    c.set_xlim(95, 100.35)
    c.set_xticks([95, 96, 97, 98, 99, 100])
    c.set_xlabel("Labels shared with the circuit (%)")
    lab = {
        "sharp3": ("overconfident", -0.2, 1.0, "right"),
        "twin": ("class labels only", 0.18, 1.02, "left"),
        "order1": ("single angles", 0.0, 1.11, "center"),
        "shots64": ("64 shots", 0.16, 1.0, "left"),
        "flat3": ("underconfident", -0.2, 1.01, "right"),
    }
    for n, x, u, h in pts:
        if n in lab:
            t, dx, fy, ha = lab[n]
            c.text(x + dx, u * fy, t, fontsize=s, ha=ha, va="center")
    c.legend(
        [
            Line2D([], [], marker="o", color=ORANGE, ls="", ms=4.4),
            Line2D([], [], marker="o", mfc="white", mec=ORANGE, ls="", ms=4.0),
            Line2D([], [], color=BLUE, lw=0.9, ls=(0, (4, 2))),
        ],
        ["$w=1$", "$w=0.8$", "no surrogate"],
        loc="upper left",
        handlelength=1.6,
        labelspacing=0.25,
        bbox_to_anchor=(0.0, 1.03),
    )
    d.plot([10, 1200], [10, 1200], color=DARK, lw=0.9, zorder=1)
    for ns, col, m, _ in (
        (("exact", "order3", "order2", "order1", "shots64"), ORANGE, "o", 0),
        (("twin",), GREEN, "^", 0),
        (("flat3", "sharp3"), PURPLE, "s", 0),
    ):
        q = R[R.surrogate.isin(ns)]
        d.plot(q.predicted, q.exact, m, color=col, mfc="none", ms=2.6, mew=0.6, zorder=2, rasterized=False)
    d.set_xscale("log")
    d.set_yscale("log")
    d.set_xlim(12, 620)
    d.set_ylim(12, 620)
    [plain(d, k, [20, 50, 100, 200, 500]) for k in "xy"]
    d.set_xlabel("Shots per input, predicted")
    d.set_ylabel("Shots per input, exact")
    d.legend(
        [
            Line2D([], [], marker=m, color=col, mfc="none", ls="", ms=3.6, mew=0.9)
            for col, m in ((ORANGE, "o"), (GREEN, "^"), (PURPLE, "s"))
        ],
        ["exact and fitted", "class labels only", "distorted"],
        loc="upper left",
        handlelength=1.0,
        labelspacing=0.25,
        handletextpad=0.4,
    )
    for ax, l in zip((a, b, c, d), "abcd"):
        mark(letter, ax, l, 0.42)
    return fig


def task_means():
    rows = []
    for f in sorted(glob.glob(C + "/one/*.pkl")):
        t, c, s = os.path.basename(f)[:-4].rsplit("_", 2)
        d = pickle.load(open(f, "rb"))
        rows.append(
            (
                t,
                c,
                int(s),
                *[d[k][:, 0].mean() for k in ("hoeff7", "gs7", "mix7", "hedge7", "mix", "hedge", "exact")],
                *[100 * d[k][:, 3].mean() for k in ("gs7", "mix", "hedge")],
            )
        )
    return pd.DataFrame(
        rows, columns="task circuit seed hoeff7 gs7 mix7 hedge7 mix hedge exact gs7_un mix_un hedge_un".split()
    )


def concentration(rule="hedge"):
    g = np.linspace(0, 1, 201)
    out = {}
    for t in M.TASKS:
        a = []
        for f in sorted(glob.glob(f"{C}/one/{t}_*.pkl")):
            d = pickle.load(open(f, "rb"))
            o = np.argsort(np.abs(d["p"] - 0.5))
            c = np.r_[0, np.cumsum(d[rule][o, 0])]
            a.append(np.interp(g, np.linspace(0, 1, len(c)), c / c[-1]))
        out[t] = np.mean(a, 0)
    return g, out


def tasks(W, letter):
    D = task_means()
    G = (
        D.groupby("task")
        .mean(numeric_only=True)
        .loc[["fashion06", "breast", "pneumonia", "kmnist56", "mnist49", "wdbc"]]
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 0.34 * W + 0.72), gridspec_kw=dict(wspace=0.3, width_ratios=[1.0, 1]))
    margins(fig, 0.95 if W < 6 else 1.08, 0.08, 0.5, 0.4)
    y = np.arange(len(G))[::-1]
    for i, t in enumerate(G.index):
        a.plot([G.loc[t, "hedge"], G.loc[t, "hoeff7"]], [y[i]] * 2, color="#CFCFCF", lw=1.0, zorder=1)
    st = (
        ("hedge", "o", ORANGE, ORANGE, "surrogate"),
        ("mix", "s", BLUE, BLUE, "no surrogate"),
        ("gs7", "D", GREY, GREY, "group sequential"),
        ("hoeff7", "D", GREY, "white", "Hoeffding"),
    )
    for k, m, col, fc, _ in st[::-1]:
        a.plot(G[k], y, m, color=col, mfc=fc, ms=4.4 if m != "D" else 3.8, mew=1.0, zorder=3, ls="")
    a.set_yticks(y, [TASK[t] for t in G.index])
    a.set_xlim(0, 205)
    a.set_ylim(-0.5, 5.5)
    a.set_xticks([0, 50, 100, 150, 200])
    a.set_xlabel("Shots per input")
    a.grid(axis="x", color="#E6E6E6", lw=0.6)
    a.set_axisbelow(True)
    fig.legend(
        [
            Line2D([], [], marker=m, color=col, mfc=fc, ls="", ms=4.4 if m != "D" else 3.8, mew=1.0)
            for _, m, col, fc, _ in st
        ],
        [q[-1] for q in st],
        loc="upper left",
        bbox_to_anchor=(0.045, 1.01),
        ncol=2,
        handlelength=0.9,
        columnspacing=1.0,
        handletextpad=0.4,
        labelspacing=0.3,
    )
    g, L = concentration()
    st = {
        "fashion06": ("-", ORANGE),
        "breast": ((0, (5, 1.5)), ORANGE),
        "pneumonia": ("-", BLUE),
        "kmnist56": ((0, (5, 1.5)), BLUE),
        "mnist49": ("-", GREEN),
        "wdbc": ((0, (5, 1.5)), GREEN),
    }
    for t, (ls, col) in st.items():
        b.plot(100 * g, 100 * L[t], ls=ls, color=col, lw=1.3, label=TASK[t])
    b.axvline(5, color=GREY, lw=0.8, ls=(0, (1, 1.5)))
    b.text(7, 6, "5% of the inputs", fontsize=plt.rcParams["legend.fontsize"], color=GREY, va="center")
    b.set_xlim(0, 100)
    b.set_ylim(0, 101)
    b.set_xlabel("Inputs, smallest margins first (%)")
    b.set_ylabel("Share of all shots (%)")
    b.set_xticks([0, 20, 40, 60, 80, 100])
    b.legend(loc="lower right", handlelength=2.0, labelspacing=0.28, borderaxespad=0.1, bbox_to_anchor=(1.0, 0.13))
    mark(letter, a, "a", 0.9 if W < 6 else 1.03)
    mark(letter, b, "b", 0.4)
    return fig


def population(W, letter):
    d = pd.read_csv(C + "/cap.csv")
    g = d.groupby(["task", "T"])[["mix", "hedge", "refuse", "f0"]].mean().reset_index()
    P = pd.read_csv(C + "/policy.csv")
    P = P[P.surrogate == "exact"].mean(numeric_only=True)
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(W, 0.36 * W + 0.62), gridspec_kw=dict(wspace=0.92 if W < 6 else 0.78, width_ratios=[1.05, 1])
    )
    margins(fig, 0.45, 0.06, 0.4, 0.4)
    s = plt.rcParams["legend.fontsize"]
    for t, m in (("fashion06", "o"), ("kmnist56", "s"), ("mnist49", "^")):
        x = g[g.task == t]
        a.plot(x["T"], x["hedge"], marker=m, color=ORANGE, ms=3.6, lw=1.2)
        a.plot(x["T"], x["refuse"], marker=m, color=GREEN, ms=3.6, lw=1.2, mfc="white")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(56, 4700)
    plain(a, "x", [64, 256, 1024, 4096], ["64", "256", "1,024", "4,096"])
    a.set_ylim(8, 330)
    plain(a, "y", [10, 20, 50, 100, 200])
    a.set_xlabel("Cap $T$ on the shots per input")
    a.set_ylabel("Shots per input")
    q = np.array([64, 180.0])
    a.plot(q, 60 * np.sqrt(q / 64), color=GREY, lw=0.9, ls=(0, (4, 2)))
    a.text(190, 60 * np.sqrt(180 / 64), "slope 1/2", fontsize=s, color=GREY, ha="left", va="center")
    fig.legend(
        [
            Line2D([], [], color=c_, lw=1.2, marker="o", ms=3.6, mfc=f_)
            for c_, f_ in ((ORANGE, ORANGE), (GREEN, "white"))
        ]
        + [Line2D([], [], color=DARK, marker=m, ls="", ms=3.6) for m in ("o", "s", "^")],
        ["every input measured", "hopeless inputs refused", TASK["fashion06"], TASK["kmnist56"], TASK["mnist49"]],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=5,
        handlelength=1.5,
        columnspacing=1.0,
        handletextpad=0.4,
        labelspacing=0.3,
    )
    v = [
        ("Hoeffding, seven looks", P.hoeff7, "white", GREY),
        ("group sequential", P.gs7, LG, GREY),
        ("betting, no surrogate", P.A, LB, BLUE),
        ("+ surrogate stakes", P.B, LO, ORANGE),
        ("+ refusal", P.C, "#CFE5DB", GREEN),
        ("+ audit", P.D, "#E3D6EA", PURPLE),
    ]
    y = np.arange(len(v))[::-1]
    for i, (n, x, fc, ec) in enumerate(v):
        b.barh(y[i], x, 0.68, color=fc, edgecolor=ec, lw=0.9)
        b.text(x + 3, y[i], f"{x:.0f}", va="center", ha="left", fontsize=s)
    b.set_yticks(y, [n for n, *_ in v])
    b.set_xlim(0, 128)
    b.set_xticks([0, 50, 100])
    b.set_xlabel("Shots per input")
    b.tick_params(axis="y", length=0)
    b.set_ylim(-0.6, 5.6)
    mark(letter, a, "a", 0.4)
    mark(letter, b, "b", 1.3 if W < 6 else 1.42)
    return fig


DEV = {
    "fez": ("ibm_fez", "o", BLUE),
    "torino": ("ibm_torino", "s", GREEN),
    "sherbrooke": ("ibm_sherbrooke", "^", ORANGE),
}


def learned(t, c, s, v, p):
    o = pickle.load(open(f"{C}/learn/{t}_{c}_{s}_{v}_0.pkl", "rb"))
    x = o["shots"].copy()
    low = p < 0.5
    x[low, 1], x[low, 2] = o["shots"][low, 2], o["shots"][low, 1]
    return x, o["eta"][-1]


def noise_table():
    rows = []
    for f in sorted(glob.glob(C + "/noise/*.pkl")):
        t, c, s, v = os.path.basename(f)[:-4].rsplit("_", 3)
        d = pickle.load(open(f, "rb"))
        d["online"], last = learned(t, c, s, v, d["p"])
        m = {k: d[k][:, 0].mean() for k in ("mix", "oracle", "ideal1", "ideal8", "online")}
        p, q = d["p"], d["d"]
        err = max(
            np.where(q > 0.5, d[k][:, 2], d[k][:, 1]).max() for k in ("mix", "oracle", "ideal1", "ideal8", "online")
        )
        e = d["eta"]
        dead = d["ideal1"][:, 3].mean()
        res = np.sqrt(np.mean((q - 0.5 - e * (p - 0.5)) ** 2) / np.mean((q - 0.5) ** 2))
        rows.append(
            (
                t,
                c,
                int(s),
                v,
                e,
                d["n2"],
                *m.values(),
                100 * d["oracle"][:, 3].mean(),
                100 * d["online"][:, 3].mean(),
                100 * dead,
                ((q > 0.5) == (p > 0.5)).mean(),
                err,
                res,
                last,
                d["duration"] * 1e6,
                q.mean() - 0.5 - e * (p.mean() - 0.5),
            )
        )
    return pd.DataFrame(
        rows,
        columns=(
            "task circuit seed device eta n2 mix oracle ideal1 ideal8 online oracle_un online_un ideal1_un "
            "agree err residual eta_fit duration offset"
        ).split(),
    )


GROUPS = [
    ("4 qubits, fez and torino", ("Q4L1", "Q4L3"), ("fez", "torino"), BLUE, "o"),
    ("4 qubits, sherbrooke", ("Q4L1", "Q4L3"), ("sherbrooke",), ORANGE, "^"),
    ("8 qubits, fez and torino", ("Q8L1",), ("fez", "torino"), GREEN, "s"),
]
EDGE = np.r_[np.arange(0, 0.451, 0.05), 0.475, 0.49, 0.5]


def noise_inputs(circuits, devs):
    out, eta = [], []
    for f in sorted(glob.glob(C + "/noise/*.pkl")):
        t, c, s, v = os.path.basename(f)[:-4].rsplit("_", 3)
        if c in circuits and v in devs:
            d = pickle.load(open(f, "rb"))
            on = learned(t, c, s, v, d["p"])[0]
            out.append(np.stack([np.abs(d["p"] - 0.5), d["ideal1"][:, 0], on[:, 0], d["oracle"][:, 0]], 1))
            eta.append(d["eta"])
    return np.concatenate(out), float(np.mean(eta))


def ideal_growth(eta, m):
    u = 2 * np.asarray(m, float)
    return 0.5 * np.log(1 - u**2) + eta * u * np.arctanh(u)


def binned(x):
    i = np.clip(np.digitize(x[:, 0], EDGE) - 1, 0, len(EDGE) - 2)
    return np.array([x[i == k].mean(0) for k in range(len(EDGE) - 1)]), np.bincount(i, minlength=len(EDGE) - 1)


def devices(W, letter):
    D = noise_table()
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 0.38 * W + 0.62), gridspec_kw=dict(wspace=0.3, width_ratios=[1, 1.15]))
    margins(fig, 0.47, 0.06, 0.4, 0.4)
    dc = {"fez": BLUE, "torino": GREEN, "sherbrooke": ORANGE}
    for v, (n, m, _) in DEV.items():
        x = (
            D[D.device == v]
            .groupby("circuit")
            .agg(n2=("n2", "mean"), eta=("eta", "mean"), lo=("eta", "min"), hi=("eta", "max"))
            .sort_values("n2")
        )
        col = dc[v]
        a.errorbar(
            x.n2,
            x.eta,
            yerr=[x.eta - x.lo, x.hi - x.eta],
            marker=m,
            color=col,
            ms=4.2,
            lw=1.1,
            capsize=2,
            elinewidth=0.8,
            mfc="white" if v == "torino" else col,
        )
    a.axhline(0.5, color=GREY, lw=0.8, ls=(0, (4, 2)))
    a.set_ylim(0, 1.02)
    a.set_xlim(28, 84)
    a.set_xticks([30, 40, 50, 60, 70, 80])
    a.set_xlabel("Two-qubit gates after compilation")
    a.set_ylabel(r"Shrinkage $\eta$ of the margins")
    a.set_yticks([0, 0.25, 0.5, 0.75, 1])
    a.legend(
        [
            Line2D([], [], marker=m, color=dc[v], ls="-", lw=1.1, ms=4.2, mfc="white" if v == "torino" else dc[v])
            for v, (n, m, _) in DEV.items()
        ],
        [n for n, *_ in DEV.values()],
        loc="lower left",
        handlelength=1.8,
        labelspacing=0.3,
    )
    mg = np.r_[np.linspace(0.004, 0.45, 60), np.linspace(0.455, 0.499, 40)]
    for n, cs, vs, col, m in GROUPS:
        x, eta = noise_inputs(cs, vs)
        y, _ = binned(x)
        p, q = 0.5 + eta * mg, 0.5 + mg
        b.plot(mg, K.bet_shots(p, q, 1.0, 0.01, 1024)[:, 0], color=col, lw=1.1)
        b.plot(mg, K.bet_shots(p, p, 0.8, 0.01, 1024)[:, 0], color=col, lw=1.1, ls=(0, (3, 1.5)))
        b.plot(y[:, 0], y[:, 1], m, color=col, ms=3.8, zorder=3)
        b.plot(y[:, 0], y[:, 2], m, color=col, mfc="white", ms=3.8, mew=0.9, zorder=3)
    b.set_yscale("log")
    b.set_ylim(8, 1300)
    plain(b, "y", [10, 20, 50, 100, 200, 500, 1000], ["10", "20", "50", "100", "200", "500", "1,000"])
    b.set_xlim(0, 0.505)
    b.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    b.set_xlabel("Margin of the ideal circuit")
    b.set_ylabel("Shots per input")
    h = [Line2D([], [], marker=m, color=col, lw=0, ms=4.0) for _, _, _, col, m in GROUPS] + [
        Line2D([], [], color=DARK, marker="o", lw=1.1, ms=3.8),
        Line2D([], [], color=DARK, marker="o", mfc="white", lw=1.1, ls=(0, (3, 1.5)), ms=3.8),
    ]
    fig.legend(
        h[:3],
        [g[0] for g in GROUPS],
        loc="upper left",
        ncol=3,
        handlelength=0.8,
        handletextpad=0.4,
        bbox_to_anchor=(0.0, 1.01),
        columnspacing=0.9,
    )
    fig.legend(
        h[3:],
        ["ideal", r"learned $\eta$"],
        loc="upper right",
        ncol=2,
        handlelength=1.9,
        handletextpad=0.4,
        bbox_to_anchor=(1.0, 1.01),
        columnspacing=0.9,
    )
    mark(letter, a, "a", 0.42)
    mark(letter, b, "b", 0.42)
    return fig


RECORDED = {
    "athens": "Athens",
    "bogota": "Bogota",
    "casablanca": "Casablanca",
    "casablanca-bis": "Casablanca, again",
    "lima": "Lima",
    "quito": "Quito",
    "santiago": "Santiago",
    "yorktown": "Yorktown",
}
STAKES = [
    ("alone", "ideal surrogate alone", ORANGE, "s", True),
    ("hedged", "ideal surrogate, hedged", ORANGE, "s", False),
    ("first", "frequencies of the first job", PURPLE, "^", False),
    ("learned", r"learned $\eta$", GREEN, "D", True),
    ("own", "frequencies of the same job", DARK, "o", False),
]


def recorded(W, letter):
    D = pd.read_csv(C + "/recorded.csv")
    P = D[D.ideal != 0.5]
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(W, 0.36 * W + 0.95), gridspec_kw=dict(wspace=1.45 / (0.36 * W), width_ratios=[1, 1.05])
    )
    margins(fig, 0.5, 0.06, 0.55, 0.4)
    a.plot([6, 1100], [6, 1100], color=DARK, lw=0.8, zorder=1)
    a.plot(P.alone_exact, P.alone, "s", color=ORANGE, mfc="white", ms=3.4, mew=0.8, zorder=2)
    a.plot(D.none_exact, D.none, "o", color=BLUE, ms=2.6, mew=0, zorder=3)
    for x in "xy":
        getattr(a, f"set_{x}scale")("log")
        getattr(a, f"set_{x}lim")(5.5, 1300)
        plain(a, x, [10, 100, 1000], ["10", "100", "1,000"])
    a.set_xlabel("Exact mean for independent shots")
    a.set_ylabel("Mean over recorded shots")
    a.legend(
        [
            Line2D([], [], marker="o", color=BLUE, lw=0, ms=3.2),
            Line2D([], [], marker="s", color=ORANGE, mfc="white", lw=0, ms=3.6),
        ],
        ["no surrogate", "ideal surrogate alone"],
        loc="upper left",
        handletextpad=0.3,
        borderaxespad=0.1,
        labelspacing=0.3,
    )
    g = P.groupby("processor")[["none"] + [k for k, *_ in STAKES]].mean()
    y = np.arange(len(RECORDED))[::-1]
    b.axvline(1, color=GREY, lw=0.8, ls=(0, (4, 2)))
    for k, _, col, m, full in STAKES:
        r = g[k] / g.none
        b.plot(r[list(RECORDED)], y, m, color=col, mfc=col if full else "white", ms=4.2, mew=0.9, zorder=3)
    b.set_yticks(y, RECORDED.values())
    b.set_ylim(-0.6, len(y) - 0.4)
    b.set_xlabel("Shots relative to no surrogate")
    b.grid(axis="y", color="#E6E6E6", lw=0.6)
    b.set_axisbelow(True)
    b.tick_params(axis="y", length=0)
    fig.legend(
        [Line2D([], [], marker=m, color=c, mfc=c if f else "white", lw=0, ms=4.4) for _, _, c, m, f in STAKES],
        [n for _, n, *_ in STAKES],
        loc="upper right",
        ncol=3,
        handletextpad=0.3,
        columnspacing=1.0,
        labelspacing=0.3,
        bbox_to_anchor=(1.0, 1.01),
    )
    mark(letter, a, "a", 0.45)
    mark(letter, b, "b", 1.05)
    return fig


RO = {
    "one": ("one qubit", ORANGE, "o", "-"),
    "unit": ("all qubits, unit weights", BLUE, "s", (0, (5, 1.5))),
    "free": ("all qubits, free weights", GREEN, "^", (0, (1.5, 1.2))),
}


def head_points():
    out = []
    for f in sorted(glob.glob(C + "/heads/*.pkl")):
        t, c, ro, s = os.path.basename(f)[:-4].rsplit("_", 3)
        R = pickle.load(open(f, "rb"))
        Z = R["Z"]
        out.append(
            pd.DataFrame(
                dict(
                    task=t,
                    circuit=c,
                    readout=ro,
                    seed=int(s),
                    kinf=Z[:, 0],
                    conf=np.maximum(R["prob"], 1 - R["prob"]),
                    moment=Z[:, 3],
                    mix=Z[:, 7],
                    mix_un=Z[:, 8],
                    hedge=Z[:, 9],
                    hedge_un=Z[:, 10],
                    err=Z[:, 13],
                    acc=R["acc"],
                    nll=R["nll"],
                    ece=R["ece"],
                    scale=R["scale"],
                )
            )
        )
    return pd.concat(out, ignore_index=True)


def readouts(W, letter):
    P = head_points()
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 0.37 * W + 0.74), gridspec_kw=dict(wspace=0.3))
    margins(fig, 0.5, 0.06, 0.4, 0.52)
    s = plt.rcParams["legend.fontsize"]
    e = np.geomspace(4e-3, 0.7, 13)
    x0 = np.sqrt(e[1:] * e[:-1])
    fc = lambda k, col: "none" if k != "one" else col
    sz = {"one": 3.2, "unit": 5.0, "free": 4.2}
    for k, (n, col, m, ls) in RO.items():
        q = P[(P.readout == k) & (P.hedge_un < 0.01)]
        i = np.digitize(q.kinf, e) - 1
        med = q.assign(i=i)[(i >= 0) & (i < 12)].groupby("i").hedge.median()
        a.plot(x0[med.index], med.values, m, color=col, mfc=fc(k, col), ms=sz[k], mew=1.0, zorder=3)
    x = np.geomspace(4e-3, 0.7, 50)
    a.plot(x, CERT / x, color=DARK, lw=1.0, zorder=1)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(3.5e-3, 0.8)
    a.set_ylim(5, 1500)
    plain(a, "x", [0.01, 0.1, 0.5], ["0.01", "0.1", "0.5"])
    plain(a, "y", [10, 100, 1000], ["10", "100", "1,000"])
    a.set_xlabel(r"Information per shot $K_{\mathrm{inf}}$ (nats)")
    a.set_ylabel("Shots, median")
    a.text(0.02, 160, "floor", fontsize=s, color=DARK, ha="right", va="center")
    cuts = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999])
    lab = ["50 to 60", "60 to 70", "70 to 80", "80 to 90", "90 to 95", "95 to 99", "99 to 99.9"]
    for k, (n, col, m, ls) in RO.items():
        q = P[P.readout == k]
        i = np.digitize(q.conf, cuts) - 1
        g = q.assign(i=i)[(i >= 0) & (i < 7)].groupby("i").hedge.median()
        b.plot(g.index, g.values, marker=m, color=col, mfc=fc(k, col), ms=sz[k], lw=1.2, ls=ls)
    b.set_yscale("log")
    b.set_ylim(5, 1500)
    plain(b, "y", [10, 100, 1000], ["10", "100", "1,000"])
    b.set_xticks(range(7), lab, rotation=35, ha="right", rotation_mode="anchor")
    b.set_xlabel("Displayed confidence (%)")
    b.set_ylabel("Shots, median")
    fig.legend(
        [
            Line2D([], [], marker=m, color=col, mfc=fc(k, col), ls=ls, lw=1.2, ms=sz[k])
            for k, (n, col, m, ls) in RO.items()
        ],
        [n for n, *_ in RO.values()],
        loc="upper center",
        ncol=3,
        handlelength=2.2,
        bbox_to_anchor=(0.5, 1.01),
        columnspacing=1.4,
    )
    mark(letter, a, "a", 0.45)
    mark(letter, b, "b", 0.45)
    return fig


def against_information(ax, x, curves, e, label):
    i = np.digitize(x, e)
    k = [j for j in range(1, len(e)) if (i == j).sum() >= 30]
    mid = [np.median(x[i == j]) for j in k]
    for y, m, col in curves:
        ax.plot(mid, [np.median(y[i == j]) for j in k], m, color=col, ms=3.8)
    g = np.geomspace(e[0], e[-1], 50)
    ax.plot(g, CERT / g, color=DARK, lw=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(label)
    plain(ax, "y", [10, 20, 50, 100, 200, 500], ["10", "20", "50", "100", "200", "500"])


def extensions(W, letter):
    fig, ax = plt.subplots(2, 2, figsize=(W, 0.68 * W + 0.55), gridspec_kw=dict(wspace=0.3, hspace=0.42))
    (a, b), (c, d) = ax
    margins(fig, 0.47, 0.06, 0.12, 0.4)
    x, y0, y1 = [], [], []
    for f in sorted(glob.glob(C + "/four/*.pkl")):
        z = pickle.load(open(f, "rb"))
        s = np.sort(z["p"], 1)[:, ::-1]
        r = s[:, 0] / (s[:, 0] + s[:, 1])
        x.append((s[:, 0] + s[:, 1]) * K.kl(r, 0.5))
        y0.append(z["D"]["none"][:, 0])
        y1.append(z["D"]["exact8"][:, 0])
    x, y0, y1 = (np.concatenate(v) for v in (x, y0, y1))
    against_information(
        a,
        x,
        ((y0, "s", BLUE), (y1, "o", ORANGE)),
        np.geomspace(0.012, 0.6932, 15),
        r"Information per shot, $\min_k K_k$ (nats)",
    )
    plain(a, "x", [0.02, 0.05, 0.1, 0.2, 0.5])
    a.set_ylabel("Shots, four classes")
    a.legend(["no surrogate", "exact surrogate, hedged", "floor"], loc="lower left", handlelength=1.6, labelspacing=0.3)
    x, y = [], {k: [] for k in ("none", "design")}
    for f in sorted(glob.glob(C + "/settings/*.pkl")):
        z = pickle.load(open(f, "rb"))
        x.append(z["info"][:, 1])
        for k in y:
            y[k].append(z["out"][k][:, 0])
    x, y = np.concatenate(x), {k: np.concatenate(v) for k, v in y.items()}
    ok = np.isfinite(x)
    against_information(
        b,
        x[ok],
        ((y["none"][ok], "s", BLUE), (y["design"][ok], "o", ORANGE)),
        np.geomspace(0.012, 1.0, 15),
        "Information per shot, best allocation (nats)",
    )
    plain(b, "x", [0.02, 0.05, 0.1, 0.2, 0.5, 1])
    b.set_ylabel("Shots, two settings")
    q = pd.read_csv(C + "/batchcost.csv").groupby("c").mean(numeric_only=True)
    q = q[q.index > 0]
    for k, n, col, m, ls in (
        ("exact", "exact", ORANGE, "o", "-"),
        ("order2", "two-angle products", GREEN, "^", "-"),
        ("shots64", "learned, 64 shots", PURPLE, "s", (0, (5, 1.5))),
    ):
        c.plot(q.index, 100 * (1 - q[k] / q.common), color=col, marker=m, ms=3.8, lw=1.3, ls=ls, label=n)
    c.axhline(0, color=GREY, lw=0.8, ls=(0, (4, 2)))
    c.set_xscale("log")
    plain(c, "x", [1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
    c.set_xlabel("Cost of starting a batch (shots)")
    c.set_ylabel("Cost saved by planning (%)")
    c.set_ylim(-9, 31)
    c.legend(loc="upper left", handlelength=2.0, labelspacing=0.3)
    z = np.load(C + "/drift_tracks.npz")
    t = np.arange(1, int(z["G"]) + 1) * int(z["N"]) / int(z["G"]) / 1000
    for n, col, ls in (("once", BLUE, "-"), ("running", ORANGE, "-")):
        for mv, lw in ((0.2, 1.6), (0.1, 0.9)):
            v = z["tracks"][(z["audit"] == n) & (z["move"] == mv)].mean(0)
            d.plot(np.r_[0, t], np.r_[0, v], color=col, lw=lw, ls=ls)
            if n == "once":
                d.text(
                    18.2,
                    np.interp(18.2, t, v) - (45 if mv == 0.2 else -14),
                    f"{mv:g} rad",
                    color=col,
                    ha="center",
                    va="center",
                    fontsize=plt.rcParams["legend.fontsize"],
                )
    d.plot([0, 3.6, 20], [36, 36, 200], color=DARK, lw=1.0, ls=(0, (4, 2)))
    d.legend(
        [
            Line2D([], [], color=BLUE, lw=1.6),
            Line2D([], [], color=ORANGE, lw=1.6),
            Line2D([], [], color=DARK, lw=1.0, ls=(0, (4, 2))),
        ],
        ["one audit at the start", "running audit", "allowance"],
        loc="upper left",
        handlelength=2.0,
        labelspacing=0.3,
    )
    d.plot([10, 10], [0, 130], color=GREY, lw=0.8, ls=(0, (1, 1.5)))
    d.set_xlim(0, 20)
    d.set_xticks([0, 5, 10, 15, 20])
    d.set_ylim(0, 215)
    d.set_xlabel("Inputs served (thousands)")
    d.set_ylabel("Wrong labels handed out")
    for p_, n in zip((a, b, c, d), "abcd"):
        mark(letter, p_, n, 0.42)
    return fig
