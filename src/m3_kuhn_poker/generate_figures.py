"""Reproduce the two IEEE figures and sensitivity CSV.

Run from repository root: python -m src.m3_kuhn_poker.generate_figures
"""

from dataclasses import asdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .poker import build_poker_matrix, pure_strategies, textbook_equilibrium
from .analysis import sensitivity


def generate(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})

    def save(fig, stem):
        fig.savefig(out / (stem + ".pdf"), bbox_inches="tight", pad_inches=0.06)
        fig.savefig(out / (stem + ".png"), dpi=300, bbox_inches="tight", pad_inches=0.06)
        plt.close(fig)

    # Payoffs and textbook support in one reproducible matrix figure.
    A = build_poker_matrix()
    rows, cols = pure_strategies()
    sol = textbook_equilibrium()
    fig, ax = plt.subplots(figsize=(3.5, 2.75), layout="constrained")
    ax.imshow(A * 6, cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
    for i in range(8):
        for j in range(4):
            z = round(A[i, j] * 6)
            ax.text(j, i, f"{z:+d}" if z else "0", ha="center", va="center",
                    color="white" if abs(z) >= 2 else "#222222", fontsize=9)
    ax.set_xticks(range(4), [str(s) for s in cols], fontsize=7.5)
    ax.set_yticks(range(8), [str(s) for s in rows], fontsize=8)
    for tick, p in zip(ax.get_yticklabels(), sol.y_star):
        if p > 0:
            tick.set_weight("bold")
    for tick, p in zip(ax.get_xticklabels(), sol.x_star):
        if p > 0:
            tick.set_weight("bold")
    ax.set_xlabel("Chiến lược B")
    ax.set_ylabel("Chiến lược A")
    ax.set_title(r"Ma trận $6A$ (ante = bet = 1)")
    save(fig, "fig_m3_payoff")

    points = sensitivity()
    with (out / "sensitivity.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=asdict(points[0]).keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(map(asdict, points))
    r = np.array([p.ratio for p in points])
    val = np.array([p.value_per_ante for p in points])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 3.7), sharex=True, layout="constrained")
    ax1.plot(r, val, color="#245fa6", lw=2)
    ax1.scatter([0.5, 1, 2], [1/60, 1/18, 0], c="#b64b33", s=20, zorder=5)
    ax1.annotate(r"$1/18$", (1, 1/18), (1.4, .051), arrowprops={"arrowstyle":"-", "lw":.8})
    ax1.annotate(r"$1/60$", (.5, 1/60), (.12, .029), fontsize=8, arrowprops={"arrowstyle":"-", "lw":.7})
    ax1.set_ylabel(r"$v^*/a$")
    ax1.set_ylim(-.003, .065)
    # Lines break at discontinuities, so the vertical range marks a set of equilibria.
    for side, color, label, boundary in [("col", "#c25e29", "B: tố lá 1 sau check", 2),
                                         ("row", "#245fa6", "A: mở tố lá 1", 1)]:
        lo = np.array([getattr(p, side + "_bluff_min") for p in points])
        hi = np.array([getattr(p, side + "_bluff_max") for p in points])
        for mask, legend in [(r < boundary, label), (r > boundary, None)]:
            ax2.plot(r[mask], lo[mask], color=color, lw=1.9, ls="--" if side == "row" else "-", label=legend)
            ax2.fill_between(r[mask], lo[mask], hi[mask], color=color, alpha=.22)
        ax2.vlines(boundary, lo[r == boundary][0], hi[r == boundary][0], color=color, lw=4)
    ax2.set_ylabel("Xác suất bluff")
    ax2.set_xlabel(r"$r=b/a$")
    ax2.set_ylim(-.04, .58)
    ax2.legend(loc="upper right", fontsize=7.2)
    for ax in (ax1, ax2):
        ax.grid(alpha=.22, linestyle="--")
        for v in (1, 2):
            ax.axvline(v, color="#777777", lw=.7, ls=":")
    save(fig, "fig_m3_sensitivity")


if __name__ == "__main__":
    generate(Path(__file__).resolve().parents[2] / "report" / "figures" / "m3")
