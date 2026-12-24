import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

from src.simulator import core as K

BLUE, ORANGE, GREY, DARK, PALEB, PALEO = "#1F5A99", "#C8641B", "#6B6B6B", "#222222", "#E4EDF7", "#FBEBDD"


def box(ax, x, y, w, h, txt, fc="white", ec=DARK, fs=8, lw=0.9, color=DARK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=color, zorder=3, linespacing=1.2)


def arrow(ax, a, b, color=DARK, lw=1.0, cs="arc3"):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle="-|>",
            mutation_scale=8,
            lw=lw,
            color=color,
            connectionstyle=cs,
            shrinkA=0,
            shrinkB=0,
            zorder=1,
        )
    )


def example_run(p=0.75, T=60, runs=3000):
    up, _ = K.mixture_tables(1024)
    t = np.arange(T + 1)
    best = (99,)
    for seed in range(runs):
        z = np.random.default_rng(seed).random(T) < p
        g = np.r_[0, np.cumsum(z)]
        u = (g * np.log(2 * p) + (t - g) * np.log(2 * (1 - p))) / np.log(10)
        v = up[t, g] / np.log(10)
        if (u >= 2).any() and (v >= 2).any():
            a, b = int(np.argmax(u >= 2)), int(np.argmax(v >= 2))
            d = abs(a - 37) + abs(b - 42)
            if d < best[0]:
                best = (d, a, b, u, v)
    return best[1:]


def draw(panel_letter, W=6.9):
    small = W < 6
    fs = 7 if small else 8
    f2 = 7
    H = 3.75 if small else 4.2
    fig = plt.figure(figsize=(W, H))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.0, 1.25] if small else [1.0, 1.15],
        width_ratios=[1.45, 1] if small else [1.3, 1],
        hspace=0.16,
        wspace=0.27 if small else 0.24,
        left=0.04,
        right=0.99,
        top=0.965,
        bottom=0.115,
    )
    ax = fig.add_subplot(gs[0, :])
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 4.3)
    ax.axis("off")
    box(ax, 0.05, 2.35, 1.15, 1.15, "input\n$x$", fs=fs)
    box(ax, 1.7, 2.35, 1.9, 1.15, "encoder\n(classical)", fs=fs)
    box(ax, 4.75, 2.35, 2.55, 1.15, "trained circuit\n$U(\\theta)$, measured", fc=PALEB, ec=BLUE, fs=fs)
    box(ax, 7.9, 2.35, 1.95, 1.15, "score of the\nshot, $S_t$", fc=PALEB, ec=BLUE, fs=fs)
    box(ax, 10.4, 1.5, 1.95, 2.0, "capital on\neach answer\n$K_t^{+},\\ K_t^{-}$", fs=fs)
    box(ax, 12.95, 1.95, 1.4, 1.1, "answer $\\hat y$\nor none", fs=fs)
    box(ax, 4.75, 0.25, 2.55, 1.15, "classical\nsurrogate", fc=PALEO, ec=ORANGE, fs=fs)
    box(ax, 7.9, 0.25, 1.95, 1.15, "stake $\\lambda(x)$", fc=PALEO, ec=ORANGE, fs=fs)
    arrow(ax, (1.2, 2.925), (1.7, 2.925))
    arrow(ax, (3.6, 2.925), (4.75, 2.925))
    ax.text(4.12, 3.08, "$\\theta(x)$", ha="center", va="bottom", fontsize=fs)
    arrow(ax, (7.3, 2.925), (7.9, 2.925), BLUE)
    arrow(ax, (9.85, 2.925), (10.4, 2.925), BLUE)
    arrow(ax, (7.3, 0.825), (7.9, 0.825), ORANGE)
    ax.plot([4.1, 4.1, 4.75], [2.925, 0.825, 0.825], color=DARK, lw=1.0, zorder=1)
    arrow(ax, (4.4, 0.825), (4.75, 0.825))
    ax.plot([9.85, 11.37, 11.37], [0.825, 0.825, 1.2], color=ORANGE, lw=1.0, zorder=1)
    arrow(ax, (11.37, 1.05), (11.37, 1.5), ORANGE)
    arrow(ax, (12.35, 2.5), (12.95, 2.5))
    ax.text(
        13.65,
        3.15,
        "when one\nreaches $1/\\alpha$",
        ha="center",
        va="bottom",
        fontsize=f2,
        color=GREY,
        linespacing=1.15,
    )
    ax.plot([11.37, 11.37, 6.02], [3.5, 3.87, 3.87], color=GREY, lw=0.9, ls=(0, (3, 2)))
    arrow(ax, (6.02, 3.89), (6.02, 3.5), GREY, 0.9)
    ax.text(
        8.7,
        3.93,
        "next shot while neither has reached $1/\\alpha$",
        ha="center",
        va="bottom",
        fontsize=f2,
        color=GREY,
    )
    ax.text(
        0.05,
        1.0,
        "quantum: paid\nper shot" if small else "quantum: paid per shot",
        fontsize=f2,
        color=BLUE,
        va="center",
        linespacing=1.1,
    )
    ax.text(
        0.05,
        0.25 if small else 0.45,
        "classical: free\nafter set-up" if small else "classical: free after set-up",
        fontsize=f2,
        color=ORANGE,
        va="center",
        linespacing=1.1,
    )
    panel_letter(ax, "a", dx=-0.028, dy=0.95)
    ax = fig.add_subplot(gs[1, 0])
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0.1, 6.2)
    ax.axis("off")
    ys = [5.0, 3.9, 2.8, 1.7]
    ax.add_patch(Rectangle((1.25, 1.1), 1.95, 4.5, fc=PALEO, ec="none", zorder=0))
    ax.add_patch(Rectangle((3.4, 1.1), 5.45, 4.5, fc=PALEB, ec="none", zorder=0))
    ax.text(2.22, 0.68, "upload $R(\\theta)$", ha="center", va="center", fontsize=fs, color=ORANGE)
    ax.text(6.12, 0.68, "trained block $V_\\ell$", ha="center", va="center", fontsize=fs, color=BLUE)
    for j, y in enumerate(ys):
        ax.plot([0.85, 9.35], [y, y], color=DARK, lw=0.8, zorder=1)
        ax.text(0.75, y, "$|0\\rangle$", ha="right", va="center", fontsize=fs)
        box(ax, 1.42, y - 0.38, 1.6, 0.76, f"$R_Y(\\theta_{j + 1})$", fs=f2, lw=0.8)
        box(ax, 3.55, y - 0.38, 1.9, 0.76, "$R_ZR_YR_Z$", fs=f2, lw=0.8)
        ax.add_patch(Rectangle((9.35, y - 0.36), 0.8, 0.72, fc="white", ec=DARK, lw=0.8, zorder=2))
        t = np.linspace(0, np.pi, 30)
        ax.plot(9.75 + 0.25 * np.cos(t), y - 0.13 + 0.25 * np.sin(t), color=DARK, lw=0.8, zorder=3)
        ax.plot([9.75, 9.93], [y - 0.13, y + 0.2], color=DARK, lw=0.8, zorder=3)
        ax.text(10.3, y, f"$z_{j + 1}$", ha="left", va="center", fontsize=fs)
    for k, (c, t) in enumerate([(0, 1), (1, 2), (2, 3), (3, 0)]):
        x = 6.0 + 0.78 * k
        ax.plot([x, x], [ys[c], ys[t]], color=DARK, lw=0.9, zorder=2)
        ax.plot(x, ys[c], "o", color=DARK, ms=3.0, zorder=3)
        ax.plot(x, ys[t], "o", mfc="white", mec=DARK, mew=0.9, ms=6.0, zorder=3)
        ax.plot(x, ys[t], "+", color=DARK, mew=0.9, ms=6.0, zorder=4)
    ax.plot([1.25, 1.25, 8.85, 8.85], [5.68, 5.8, 5.8, 5.68], color=GREY, lw=0.9)
    ax.text(5.05, 5.86, "repeated $L$ times", ha="center", va="bottom", fontsize=f2, color=GREY)
    panel_letter(ax, "b", dx=-0.05, dy=0.96)
    ax = fig.add_subplot(gs[1, 1])
    a, b, q, mix = example_run()
    t = np.arange(61)
    ax.axhline(2, color=GREY, lw=0.9, ls=(0, (4, 2)))
    ax.step(t[: a + 1], q[: a + 1], where="post", color=ORANGE, lw=1.6)
    ax.step(t[: b + 1], mix[: b + 1], where="post", color=BLUE, lw=1.1)
    ax.plot(a, q[a], "o", color=ORANGE, ms=4.6)
    ax.plot(b, mix[b], "s", color=BLUE, ms=4.2)
    ax.set_xlim(0, 60)
    ax.set_ylim(-0.95, 2.75)
    ax.set_yticks([-0.5, 0, 0.5, 1, 1.5, 2], ["0.3", "1", "3", "10", "32", "100"])
    ax.set_xticks([0, 20, 40, 60])
    ax.set_xlabel("Shots")
    ax.set_ylabel("Capital on the right answer")
    ax.text(59.8, 2.05, "$1/\\alpha$", fontsize=fs, color=GREY, va="bottom", ha="right")
    ax.text(1, 2.42, f"exact surrogate, {a} shots", color=ORANGE, fontsize=f2, ha="left", va="center")
    ax.text(60, -0.62, f"no surrogate, {b} shots", color=BLUE, fontsize=f2, ha="right", va="center")
    panel_letter(ax, "c", dx=-0.26 if small else -0.2, dy=1.0)
    return fig, (a, b)


def toc_graphic():
    a, b, q, mix = example_run()
    t = np.arange(61)
    fig, ax = plt.subplots(figsize=(55 / 25.4, 50 / 25.4))
    fig.subplots_adjust(left=0.2, right=0.965, top=0.965, bottom=0.19)
    ax.axhspan(2, 2.75, color=PALEO, lw=0)
    ax.axhline(2, color=GREY, lw=0.9, ls=(0, (4, 2)))
    ax.step(t[: b + 1], mix[: b + 1], where="post", color=BLUE, lw=1.1)
    ax.step(t[: a + 1], q[: a + 1], where="post", color=ORANGE, lw=1.7)
    ax.plot(a, q[a], "o", color=ORANGE, ms=4.6)
    ax.plot(b, mix[b], "s", color=BLUE, ms=4.2)
    ax.set_xlim(0, 46)
    ax.set_ylim(-0.95, 2.75)
    ax.set_yticks([0, 1, 2], ["1", "10", "100"])
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.tick_params(labelsize=7)
    ax.set_xlabel("Shots", fontsize=8, labelpad=1.5)
    ax.set_ylabel("Capital of the bet", fontsize=8, labelpad=1)
    ax.text(1.2, 2.37, "label accepted", color=DARK, fontsize=8, ha="left", va="center")
    ax.text(1.2, 1.45, "with a\nsurrogate", color=ORANGE, fontsize=8, ha="left", va="center", linespacing=1.1)
    ax.text(45.5, -0.45, "without a surrogate", color=BLUE, fontsize=8, ha="right", va="center")
    return fig
