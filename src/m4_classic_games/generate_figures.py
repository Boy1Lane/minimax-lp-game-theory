"""Sinh toàn bộ 4 hình chuẩn IEEE (PDF vector + PNG 300 DPI) và bảng số liệu cho mục TV4."""

import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.m4_classic_games import (
    analytical_heads_tails,
    analytical_morra_family,
    benchmark_number_game_scalability,
    build_number_game_matrix,
    deviation_payoff_curve,
    simulate_matrix_game,
    solve_heads_tails,
    solve_matching_coins,
    solve_morra,
    solve_number_game,
)


def _configure_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    plt.close(fig)


def generate_matching_coins_figure(out_dir: Path) -> None:
    """Hình 1: Chiến lược y1*(b/a) & đường thua lỗ xấu nhất (Nickel/Dime 5, 10)."""
    ratios = np.linspace(0.2, 5.0, 200)
    y1_curve = ratios / (1.0 + ratios)
    x1_curve = np.full_like(ratios, 0.5)
    dev = deviation_payoff_curve(a=5.0, b=10.0, n_points=201)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(4.4, 4.1), constrained_layout=True)

    ax1.plot(ratios, y1_curve, color="#1f77b4", lw=2.2, label=r"$y_1^* = \frac{b/a}{1 + b/a}$ (Row A)")
    ax1.plot(ratios, x1_curve, color="#ff7f0e", lw=2.0, ls="--", label=r"$x_1^* = 1/2$ (Col B)")
    ax1.scatter([2.0], [2.0 / 3.0], color="#d62728", zorder=5, s=36)
    ax1.annotate(
        "Nickel/Dime (2, 2/3)",
        xy=(2.0, 2.0 / 3.0),
        xytext=(2.55, 0.54),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
        fontsize=8.3,
    )
    ax1.set_title("(a) Chiến lược tối ưu theo tỷ số mệnh giá b/a (v* = 0)")
    ax1.set_xlabel("Tỷ số mệnh giá b/a")
    ax1.set_ylabel("Xác suất chọn xu a")
    ax1.set_ylim(0.1, 0.92)
    ax1.legend(loc="lower right")

    ax2.plot(dev["p_grid"], dev["payout_vs_col_a"], color="#1f77b4", ls="--", lw=1.4, label="Col B chọn a=5")
    ax2.plot(dev["p_grid"], dev["payout_vs_col_b"], color="#ff7f0e", ls=":", lw=1.6, label="Col B chọn b=10")
    ax2.plot(dev["p_grid"], dev["worst_case_payout"], color="#d62728", lw=2.3, label=r"$\max_j (A^T y)_j$")
    ax2.axvline(2.0 / 3.0, color="#2ca02c", ls="--", lw=1.2)
    ax2.scatter([2.0 / 3.0], [0.0], color="#2ca02c", zorder=5, s=40)
    ax2.annotate(
        r"$y_1^* = 2/3, v^* = 0$",
        xy=(2.0 / 3.0, 0.0),
        xytext=(0.14, -0.6),
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.0),
        fontsize=8.3,
    )
    ax2.set_title("(b) Mức thua tối đa của Row A với (a, b) = (5, 10)")
    ax2.set_xlabel(r"Xác suất $p = y_1$ (Row A giấu Nickel)")
    ax2.set_ylabel("Kỳ vọng A trả B (xu)")
    ax2.set_ylim(-10.8, 14.5)
    ax2.legend(loc="upper right", ncol=2, fontsize=7.8)

    _save_fig(fig, out_dir, "fig_m4_matching_coins")


def generate_number_game_figure(out_dir: Path, bench_records: list[dict[str, Any]]) -> None:
    """Hình 2: Heatmap góc trên 12x12 & Độ mở rộng thời gian + độ thưa Ex 11.2."""
    A12 = build_number_game_matrix(12)
    ns = [r["n"] for r in bench_records]
    times_ms = [r["solve_time_ms"] for r in bench_records]
    sparsities = [r["sparsity_ratio"] * 100.0 for r in bench_records]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.75), constrained_layout=True)

    im = ax1.imshow(A12, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
    ticks = np.arange(0, 12, 2)
    ax1.set_xticks(ticks)
    ax1.set_xticklabels([str(i + 1) for i in ticks])
    ax1.set_yticks(ticks)
    ax1.set_yticklabels([str(i + 1) for i in ticks])
    ax1.set_title(r"(a) Cấu trúc phản đối xứng góc trên $12 \times 12$")
    ax1.set_xlabel("Lựa chọn của Col B (j)")
    ax1.set_ylabel("Lựa chọn của Row A (i)")
    cbar = fig.colorbar(im, ax=ax1, ticks=[-1.0, 0.0, 1.0], fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel(r"$a_{ij}$", rotation=0, labelpad=10)

    ax2.plot(ns, times_ms, "o-", color="#1f77b4", lw=2.0, label="Thời gian giải LP (ms)")
    ax2.set_xscale("log")
    ax2.set_title(r"(b) Thời gian giải & Độ thưa ($|\mathrm{supp}| \equiv 3$)")
    ax2.set_xlabel("Kích thước N (thang log)")
    ax2.set_ylabel("Thời gian giải (ms)", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(ns, sparsities, "s--", color="#2ca02c", lw=1.8, label="Độ thưa 1 - 3/N (%)")
    ax2_r.set_ylabel("Độ thưa chiến lược (%)", color="#2ca02c")
    ax2_r.tick_params(axis="y", labelcolor="#2ca02c")
    ax2_r.set_ylim(65.0, 102.0)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="center right")

    _save_fig(fig, out_dir, "fig_m4_number_game_sparsity")


def generate_morra_figure(out_dir: Path) -> None:
    """Hình 3: Đoạn thẳng đa nghiệm tối ưu p in [4/7, 3/5] trong Morra."""
    fam = analytical_morra_family()
    p_grid = np.linspace(0.35, 0.80, 300)
    line_12 = 5.0 * p_grid - 3.0
    line_24 = 4.0 - 7.0 * p_grid
    worst_case = np.maximum(np.maximum(line_12, line_24), 0.0)

    fig, ax = plt.subplots(figsize=(4.2, 2.7), constrained_layout=True)
    ax.axvspan(fam["p_min"], fam["p_max"], color="#2ca02c", alpha=0.18, label=r"Miền tối ưu $p \in [4/7, 3/5]$")
    ax.plot(p_grid, line_12, "--", color="#1f77b4", lw=1.5, label=r"Gặp $(1,2)$: $5p - 3$")
    ax.plot(p_grid, line_24, ":", color="#ff7f0e", lw=1.7, label=r"Gặp $(2,4)$: $4 - 7p$")
    ax.plot(p_grid, worst_case, color="#d62728", lw=2.3, label=r"$\max_j (A^T y)_j$")
    ax.scatter([fam["p_min"], fam["p_max"]], [0.0, 0.0], color="#2ca02c", zorder=5, s=34)

    ax.annotate("4/7", xy=(fam["p_min"], 0.0), xytext=(0.48, -0.35),
                arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=0.9), fontsize=8.3)
    ax.annotate("3/5", xy=(fam["p_max"], 0.0), xytext=(0.65, -0.35),
                arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=0.9), fontsize=8.3)

    ax.set_title("Tập nghiệm cân bằng lồi trong The Game of Morra")
    ax.set_xlabel(r"Xác suất $p$ chọn $(1,3)$ trong $y = (0, p, 1-p, 0)^T$")
    ax.set_ylabel("Kỳ vọng A trả B")
    ax.set_ylim(-1.1, 1.95)
    ax.legend(loc="upper center", ncol=2, fontsize=7.8)

    _save_fig(fig, out_dir, "fig_m4_morra_equilibria")


def generate_heads_tails_figure(out_dir: Path) -> dict[str, Any]:
    """Hình 4: Độ nhạy thông tin theo W/F & Hội tụ Monte Carlo (Bluff vs Honest)."""
    ratios = np.linspace(0.5, 5.0, 181)
    info_vals = [analytical_heads_tails(win_stake=r, fold_penalty=1.0)["information_value"] for r in ratios]
    bluff_probs = [analytical_heads_tails(win_stake=r, fold_penalty=1.0)["bluff_prob_on_tails"] for r in ratios]

    ht = solve_heads_tails(win_stake=2.0, fold_penalty=1.0)
    sim_bluff = simulate_matrix_game(
        ht["payoff_reduced"], ht["x_star"], ht["y_reduced"], n_rounds=10_000, seed=2026
    )
    # Khi A không bluff (chơi thuần (S, F)), phản ứng tối ưu của B là Fold (x = [0, 1]) -> kỳ vọng 0
    sim_honest = simulate_matrix_game(
        ht["payoff_reduced"], np.array([0.0, 1.0]), np.array([0.0, 1.0]), n_rounds=10_000, seed=99
    )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(4.4, 4.15), constrained_layout=True)

    ax1.plot(ratios, info_vals, color="#1f77b4", lw=2.2, label=r"Giá trị thông tin $|v^*|/F$")
    ax1.scatter([2.0], [1.0 / 3.0], color="#d62728", zorder=5, s=36)
    ax1.annotate(
        "Sách (W/F=2, |v*|=1/3)",
        xy=(2.0, 1.0 / 3.0),
        xytext=(1.35, 0.54),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
        fontsize=8.2,
    )
    ax1.set_title("(a) Tác động tỷ số W/F lên giá trị thông tin & bluff")
    ax1.set_xlabel("Tỷ số W/F")
    ax1.set_ylabel(r"$|v^*| / F$", color="#1f77b4")
    ax1.set_ylim(-0.04, 0.72)
    ax1.tick_params(axis="y", labelcolor="#1f77b4")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(ratios, bluff_probs, "--", color="#ff7f0e", lw=1.9, label=r"Xác suất bluff $y_1^*$")
    ax1_r.set_ylabel(r"Xác suất bluff $y_1^*$", color="#ff7f0e")
    ax1_r.tick_params(axis="y", labelcolor="#ff7f0e")
    ax1_r.set_ylim(-0.05, 1.08)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="lower right")

    ax2.plot(
        sim_bluff["trace_rounds"],
        sim_bluff["trace_running_mean"],
        color="#2ca02c",
        lw=2.1,
        label=r"Tối ưu có Bluff ($v^* = -1/3$)",
    )
    ax2.plot(
        sim_honest["trace_rounds"],
        sim_honest["trace_running_mean"],
        "--",
        color="#7f7f7f",
        lw=1.8,
        label="Không Bluff (S, F) gặp Fold (0.0)",
    )
    ax2.axhline(-1.0 / 3.0, color="#2ca02c", ls=":", lw=1.2)
    ax2.axhline(0.0, color="#555555", ls=":", lw=1.0)
    ax2.set_title("(b) Hội tụ Monte Carlo 10.000 ván (W=2, F=1)")
    ax2.set_xlabel("Số ván chơi")
    ax2.set_ylabel("Trung bình A trả B ($)")
    ax2.set_ylim(-0.60, 0.15)
    ax2.legend(loc="lower right")

    _save_fig(fig, out_dir, "fig_m4_heads_tails_info")
    return {"bluff_sim": sim_bluff, "honest_sim": sim_honest}


def main() -> None:
    _configure_ieee_style()
    out_dir = ROOT_DIR / "report" / "figures" / "m4"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Làm ấm bộ giải SciPy để phép đo N=10 không dính độ trễ import module lần đầu
    solve_number_game(5)
    bench_sizes = [10, 25, 50, 100, 250, 500, 1000]
    bench_records = benchmark_number_game_scalability(sizes=bench_sizes)

    generate_matching_coins_figure(out_dir)
    generate_number_game_figure(out_dir, bench_records)
    generate_morra_figure(out_dir)
    ht_sims = generate_heads_tails_figure(out_dir)

    # Tóm tắt thực nghiệm cho 4 trò chơi để đối chiếu báo cáo
    mc = solve_matching_coins(5.0, 10.0)
    ng100 = solve_number_game(100)
    mr = solve_morra()
    ht = solve_heads_tails(2.0, 1.0)

    mc_sim = simulate_matrix_game(mc["payoff_matrix"], mc["x_star"], mc["y_star"], n_rounds=10_000, seed=2026)
    ng_sim = simulate_matrix_game(ng100["payoff_matrix"], ng100["solution"].x_star, ng100["solution"].y_star, n_rounds=10_000, seed=2026)
    mr_sim = simulate_matrix_game(mr["payoff_matrix"], mr["solution"].x_star, mr["solution"].y_star, n_rounds=10_000, seed=2026)

    summary = {
        "scalability_benchmark": bench_records,
        "monte_carlo_10k": {
            "matching_coins_5_10": {
                "lp_v": float(mc["solution"].value),
                "mc_mean": mc_sim["mean_payoff"],
                "mc_se": mc_sim["std_error"],
            },
            "number_game_100": {
                "lp_v": float(ng100["solution"].value),
                "mc_mean": ng_sim["mean_payoff"],
                "mc_se": ng_sim["std_error"],
                "solve_ms": ng100["solve_time_ms"],
                "support": ng100["support_indices"],
            },
            "morra_4x4": {
                "lp_v": float(mr["solution"].value),
                "lp_p": float(mr["solution"].y_star[1]),
                "mc_mean": mr_sim["mean_payoff"],
                "mc_se": mr_sim["std_error"],
            },
            "heads_tails_2_1": {
                "lp_v": float(ht["solution_reduced"].value),
                "mc_mean": ht_sims["bluff_sim"]["mean_payoff"],
                "mc_se": ht_sims["bluff_sim"]["std_error"],
                "honest_mean": ht_sims["honest_sim"]["mean_payoff"],
                "honest_se": ht_sims["honest_sim"]["std_error"],
            },
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
