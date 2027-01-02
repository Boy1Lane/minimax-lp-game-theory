"""Sinh biểu đồ chuẩn IEEE (PDF vector + PNG 300 DPI) và dữ liệu CSV/JSON cho mục TV2.

Chạy từ thư mục gốc repository:
    python -m src.m2_simplex_dominance.generate_figures
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.m2_simplex_dominance.benchmark import (
    BenchmarkRow,
    benchmark_rows_to_dicts,
    run_benchmark_suite,
)
from src.m2_simplex_dominance.dominance import EX_11_3_MATRIX, ieds_reduce


def _configure_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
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


def generate_ieds_ex11_3_figure(out_dir: Path) -> None:
    """Hình 1 (1 cột IEEE): Minh họa thứ tự 5 bước khử lặp IEDS trên ma trận 4x5 (Ex 11.3)."""
    A = np.array(EX_11_3_MATRIX, dtype=int)
    dom = ieds_reduce(A)
    m, n = A.shape

    # Ghi nhận thứ tự bước mà từng hàng/cột bị loại
    row_elim_step: dict[int, tuple[int, str]] = {}
    col_elim_step: dict[int, tuple[int, str]] = {}
    for st in dom.steps:
        if st.axis == "row":
            row_elim_step[st.eliminated_index] = (st.step_index, st.dominator_label)
        else:
            col_elim_step[st.eliminated_index] = (st.step_index, st.dominator_label)

    fig, ax = plt.subplots(figsize=(3.55, 2.55), constrained_layout=True)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(m - 0.5, -0.5)

    for i in range(m):
        for j in range(n):
            survives = (i in dom.active_rows) and (j in dom.active_cols)
            if survives:
                face = "#d8f3dc"
                edge = "#2d6a4f"
                lw = 1.8
                txt_color = "#1b4332"
                weight = "bold"
            else:
                # Xác định bước sớm nhất ô (i, j) bị loại khỏi ma trận con
                r_st = row_elim_step.get(i, (99, ""))[0]
                c_st = col_elim_step.get(j, (99, ""))[0]
                first_st = min(r_st, c_st)
                palette = {
                    1: "#ffe5ec",
                    2: "#fff0db",
                    3: "#fde2e4",
                    4: "#fff3b0",
                    5: "#e2ece9",
                }
                face = palette.get(first_st, "#f1f3f5")
                edge = "#ced4da"
                lw = 0.9
                txt_color = "#6c757d"
                weight = "normal"

            rect = patches.Rectangle(
                (j - 0.46, i - 0.44),
                0.92,
                0.88,
                linewidth=lw,
                edgecolor=edge,
                facecolor=face,
            )
            ax.add_patch(rect)
            ax.text(
                j,
                i - 0.05,
                f"{A[i, j]:+d}" if A[i, j] != 0 else "0",
                ha="center",
                va="center",
                fontsize=9.5,
                color=txt_color,
                fontweight=weight,
            )
            if survives:
                ax.text(
                    j,
                    i + 0.26,
                    "Lõi 2×2",
                    ha="center",
                    va="center",
                    fontsize=6.6,
                    color="#2d6a4f",
                    fontweight="bold",
                )

    x_labels = []
    for j in range(n):
        if j in col_elim_step:
            st_idx, dom_lbl = col_elim_step[j]
            x_labels.append(f"C{j + 1}\n(#{st_idx}:≤{dom_lbl})")
        else:
            x_labels.append(f"C{j + 1}*\n(x={2 if j == 1 else 1}/3)")

    y_labels = []
    for i in range(m):
        if i in row_elim_step:
            st_idx, dom_lbl = row_elim_step[i]
            y_labels.append(f"R{i + 1} (#{st_idx}: ≥{dom_lbl})")
        else:
            y_labels.append(f"R{i + 1}* (y={3 if i == 0 else 2}/5)")

    ax.set_xticks(range(n), x_labels, fontsize=7.1)
    ax.set_yticks(range(m), y_labels, fontsize=7.7)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Chuỗi khử lặp IEDS Bài tập 11.3 (4×5 → 2×2, v* = 0)", fontsize=9.2, pad=6)

    _save_fig(fig, out_dir, "fig_m2_ieds_ex11_3")


def generate_benchmark_scaling_figure(out_dir: Path, rows: list[BenchmarkRow]) -> None:
    """Hình 2 (2 cột IEEE): Thời gian thực thi log-scale và độ tăng trưởng cỡ bit mẫu số."""
    unif = [r for r in rows if r.family == "uniform"]
    doms = [r for r in rows if r.family == "dominated"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.75), constrained_layout=True)

    # Panel (a): Thời gian chạy (ms) trên thang log-log
    u_ex = [r for r in unif if r.exact_ms is not None]
    ax1.plot(
        [r.size for r in u_ex],
        [r.exact_ms for r in u_ex],
        "o-",
        color="#d62728",
        lw=2.0,
        ms=4.8,
        label="Exact Simplex (Uniform)",
    )
    ax1.plot(
        [r.size for r in unif],
        [r.scipy_ms for r in unif],
        "s--",
        color="#1f77b4",
        lw=1.9,
        ms=4.5,
        label="SciPy HiGHS (Uniform)",
    )
    d_ieds_ex = [r for r in doms if r.ieds_exact_ms is not None]
    ax1.plot(
        [r.size for r in d_ieds_ex],
        [r.ieds_exact_ms for r in d_ieds_ex],
        "^-.",
        color="#2ca02c",
        lw=2.0,
        ms=5.0,
        label="IEDS + Exact (Dominated)",
    )
    d_raw_ex = [r for r in doms if r.exact_ms is not None]
    ax1.plot(
        [r.size for r in d_raw_ex],
        [r.exact_ms for r in d_raw_ex],
        "v:",
        color="#ff7f0e",
        lw=1.6,
        ms=4.5,
        label="Exact không IEDS (Dominated)",
    )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.grid(True, alpha=0.26, linestyle="--")
    ax1.set_xlabel("Kích thước ma trận N × N (thang log)")
    ax1.set_ylabel("Thời gian thực thi trung bình (ms, log)")
    ax1.set_title("(a) So sánh thời gian giải LP (3×3 đến 100×100)")
    ax1.legend(loc="upper left", fontsize=7.3)

    # Panel (b): Cỡ bit mẫu số cực đại & Số bước xoay trên họ Uniform
    sizes_b = [r.size for r in u_ex]
    bits_b = [int(r.exact_max_bits or 1) for r in u_ex]
    pivs_b = [float(r.exact_pivots or 0.0) for r in u_ex]

    ax2.plot(
        sizes_b,
        bits_b,
        "o-",
        color="#6a4c93",
        lw=2.1,
        ms=5.0,
        label="Cỡ bit mẫu số cực đại (bits)",
    )
    ax2.axhline(53, color="#7f7f7f", ls=":", lw=1.1, label="Ngưỡng mantissa float64 (53-bit)")
    ax2.grid(True, alpha=0.26, linestyle="--")
    ax2.set_xlabel("Kích thước ma trận N × N")
    ax2.set_ylabel("Độ dài bit mẫu số cực đại", color="#6a4c93")
    ax2.tick_params(axis="y", labelcolor="#6a4c93")
    ax2.set_title("(b) Tăng trưởng cỡ bit Fraction & số bước xoay")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(
        sizes_b,
        pivs_b,
        "d--",
        color="#ca6702",
        lw=1.8,
        ms=4.5,
        label="Số bước xoay Simplex",
    )
    ax2_r.set_ylabel("Số bước xoay trung bình", color="#ca6702")
    ax2_r.tick_params(axis="y", labelcolor="#ca6702")

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.3)

    _save_fig(fig, out_dir, "fig_m2_benchmark_scaling")


def main() -> None:
    _configure_ieee_style()
    out_dir = ROOT_DIR / "report" / "figures" / "m2"
    out_dir.mkdir(parents=True, exist_ok=True)

    generate_ieds_ex11_3_figure(out_dir)

    rows = run_benchmark_suite(
        sizes=(3, 5, 10, 20, 30, 50, 100),
        seed=42,
        exact_uniform_max_size=100,
    )
    generate_benchmark_scaling_figure(out_dir, rows)

    records = benchmark_rows_to_dicts(rows)
    csv_path = out_dir / "benchmark_m2.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

    json_path = out_dir / "benchmark_m2.json"
    json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved figures and benchmark data to {out_dir}")
    print(json.dumps(records, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
