"""Sinh hình cho Sec VI: chiến lược LP và Nash của Security Game."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .security import TARGETS, compare

OUT = Path(__file__).resolve().parents[2] / "report/figures/m5"


def main():
    result = compare()
    lp, nash = result["lp"], result["nash"][0]
    pos = np.arange(len(TARGETS))
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)
    for ax, key, title, lp_value in [
        (axes[0], "y", "Phòng thủ (y)", lp.y_star),
        (axes[1], "x", "Tấn công (x)", lp.x_star),
    ]:
        ax.bar(pos - 0.2, lp_value, 0.4, label="LP (tổng bằng 0)")
        ax.bar(pos + 0.2, nash[key], 0.4, label="Nash (tổng khác 0)", hatch="//")
        ax.set_xticks(pos, TARGETS, fontsize=8)
        ax.set_title(title)
    axes[0].set_ylabel("Xác suất")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_m5_security.pdf")
    print("Saved", OUT / "fig_m5_security.pdf")


if __name__ == "__main__":
    main()
