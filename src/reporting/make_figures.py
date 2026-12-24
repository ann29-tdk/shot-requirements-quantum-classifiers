import os, sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.reporting import figures, scheme
from src.training import models

W = float(sys.argv[1]) if len(sys.argv) > 1 else 6.9
UPPER = len(sys.argv) > 2
OUT = os.path.join(models.ROOT, "figures")
BASE, NOTE, TICK = (8, 7.5, 7) if W < 6 else (9, 8, 7.5)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": BASE,
        "axes.labelsize": BASE,
        "axes.titlesize": BASE,
        "legend.fontsize": NOTE,
        "xtick.labelsize": TICK,
        "ytick.labelsize": TICK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "mathtext.cal": "Liberation Sans:italic",
        "mathtext.fallback": "stixsans",
    }
)


def letter(ax, name, dx=-0.18, dy=1.02):
    ax.text(
        dx,
        dy,
        f"({name.upper()})" if UPPER else name,
        transform=ax.transAxes,
        fontsize=BASE + 1,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    drawings = {
        "fig1_scheme": lambda: scheme.draw(letter, W)[0],
        "fig2_one_input": lambda: figures.one_input(W, letter),
        "fig3_wrong_surrogate": lambda: figures.wrong_surrogate(W, letter),
        "fig4_tasks": lambda: figures.tasks(W, letter),
        "fig5_population": lambda: figures.population(W, letter),
        "fig6_devices": lambda: figures.devices(W, letter),
        "fig7_recorded": lambda: figures.recorded(W, letter),
        "fig8_readouts": lambda: figures.readouts(W, letter),
        "fig9_extensions": lambda: figures.extensions(W, letter),
    }
    for name, draw in drawings.items():
        fig = draw()
        fig.savefig(os.path.join(OUT, name + ".pdf"))
        fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
        plt.close(fig)
        print(name)
    with plt.rc_context({"savefig.bbox": "standard"}):
        scheme.toc_graphic().savefig(os.path.join(OUT, "graphical_abstract.png"), dpi=600)
