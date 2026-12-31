"""Generate the reproducible plots included in the TV1 report section."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .theory import ALTERED_PSR, plot_simplex_envelope, simulate_altered_psr


def _save(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_figures(output_dir: str | Path) -> list[Path]:
    """Write the two simplex plots and Monte Carlo convergence plot."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    two_column_game = np.array([[2.0, -1.0], [-1.0, 2.0], [0.5, 0.5]])
    _save(plot_simplex_envelope(two_column_game), target, "fig_m1_delta1")
    generated.extend([target / "fig_m1_delta1.pdf", target / "fig_m1_delta1.png"])

    _save(plot_simplex_envelope(ALTERED_PSR, resolution=90), target, "fig_m1_delta2")
    generated.extend([target / "fig_m1_delta2.pdf", target / "fig_m1_delta2.png"])

    simulation = simulate_altered_psr(rounds=100_000, seed=2026)
    fig, ax = plt.subplots(figsize=(6.2, 3.5), constrained_layout=True)
    step = np.arange(1, len(simulation["cumulative_mean"]) + 1)
    ax.plot(step, simulation["cumulative_mean"], lw=0.85, color="#1f77b4")
    ax.axhline(simulation["theoretical_value"], color="#d62728", ls="--", lw=1.5,
               label=rf"Lý thuyết $v^*={simulation['theoretical_value']:.4f}$")
    ax.set_xscale("log")
    ax.set_xlabel("Số lượt chơi (thang logarit)")
    ax.set_ylabel("Khoản trả trung bình tích lũy từ Hàng cho Cột")
    ax.set_title("Hội tụ Monte Carlo khi dùng chiến lược hỗn hợp tối ưu")
    ax.grid(True, alpha=0.25)
    ax.legend()
    _save(fig, target, "fig_m1_monte_carlo")
    generated.extend([target / "fig_m1_monte_carlo.pdf", target / "fig_m1_monte_carlo.png"])
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "report" / "figures" / "m1",
    )
    args = parser.parse_args()
    for path in generate_figures(args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
