"""Khung thực nghiệm Benchmark so sánh Exact Simplex (`Fraction`), SciPy HiGHS và IEDS."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from src.core import solve_matrix_game

from .dominance import ieds_reduce
from .fraction_utils import fraction_matrix_to_numpy
from .simplex_solver import solve_exact_game


@dataclass
class BenchmarkRow:
    """Một dòng kết quả đo hiệu năng và độ chính xác trên một họ và kích thước ma trận."""

    family: str
    size: int
    trials: int
    exact_ms: float | None
    exact_pivots: float | None
    exact_max_bits: int | None
    exact_residual: float | None
    scipy_ms: float
    scipy_iters: float
    scipy_residual: float
    ieds_exact_ms: float | None
    ieds_scipy_ms: float
    ieds_reduced_dim: float
    ieds_pair_reduction_pct: float
    max_value_diff: float | None


def _saddle_residual(A: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    """Đo độ lệch yên ngựa `max_j (A^T y)_j - min_i (A x)_i >= 0` trên `float64`."""
    return float(abs(np.max(A.T @ y) - np.min(A @ x)))


def generate_uniform_game(size: int, rng: np.random.Generator, low: int = -50, high: int = 50) -> np.ndarray:
    """Sinh ma trận trò chơi nguyên ngẫu nhiên phân phối đều trong `[low, high]`."""
    return rng.integers(low, high + 1, size=(size, size), dtype=int)


def generate_hierarchical_dominated_game(
    size: int,
    rng: np.random.Generator,
    core_size: int = 4,
) -> np.ndarray:
    """Sinh ma trận `size x size` có lõi cạnh tranh `core_size x core_size` và các tầng bị thống trị.

    Các cột bị thống trị được gán phần thưởng giả rất cao trên các hàng bị thống trị (bẫy chiến thuật:
    chỉ tốt nếu đối phương mắc sai lầm, nhưng kém hơn chiến lược lõi một khi đối phương loại bỏ
    các hàng xấu). Cấu trúc này buộc Simplex không tiền xử lý phải xoay qua nhiều đỉnh trung gian,
    trong khi IEDS cắt tỉa trực tiếp về lõi `core_size x core_size` sau vài vòng quét.
    """
    k = min(core_size, size)
    A = np.zeros((size, size), dtype=int)
    A[:k, :k] = rng.integers(-30, 31, size=(k, k), dtype=int)

    if size > k:
        mid = k + max(1, (size - k) // 2)
        ref_cols_1 = [int(rng.integers(0, k)) for _ in range(mid)]
        ref_rows = [int(rng.integers(0, k)) for _ in range(size)]

        # Vòng 1 (khử cột k..mid-1): trên lõi 0..k-1, cột c < cột ref_c
        for c in range(k, mid):
            rc = ref_cols_1[c]
            A[:k, c] = A[:k, rc] - rng.integers(1, 5, size=k, dtype=int)

        # Hàng k..size-1: trên lõi 0..k-1 tốn kém hơn ref_r, nhưng trên cột k..mid-1 lại rẻ hơn ref_r
        # (vẫn đảm bảo A[r, c] < A[r, ref_c] để cột c bị loại ngay ở Vòng 1).
        for r in range(k, size):
            rr = ref_rows[r]
            A[r, :k] = A[rr, :k] + rng.integers(2, 7, size=k, dtype=int)
            for c in range(k, mid):
                A[r, c] = A[rr, c] - int(rng.integers(1, 3))

        # Vòng 3 (khử cột mid..size-1): trên lõi 0..k-1 kém hơn ref_c, nhưng trên hàng k..size-1
        # lại có phần thưởng bẫy rất lớn (+45..+70) khiến Simplex thô phải xoay nhiều bước!
        for c in range(mid, size):
            rc = int(rng.integers(0, k))
            A[:k, c] = A[:k, rc] - rng.integers(1, 4, size=k, dtype=int)
            A[k:, c] = rng.integers(45, 71, size=size - k, dtype=int)

    row_perm = rng.permutation(size)
    col_perm = rng.permutation(size)
    return A[np.ix_(row_perm, col_perm)]


def run_benchmark_suite(
    sizes: Sequence[int] = (3, 5, 10, 20, 30, 50, 100),
    seed: int = 42,
    exact_uniform_max_size: int = 50,
) -> list[BenchmarkRow]:
    """Chạy bộ benchmark đối chiếu `Exact Simplex (Fraction)`, `SciPy HiGHS`, và `IEDS + Solver`.

    Lưu ý: Trên ma trận ngẫu nhiên đều đặc `100 x 100`, mẫu số phân số tăng vọt hàng trăm chữ số
    (`> 800` bit). Tham số `exact_uniform_max_size` cho phép kiểm soát kích thước tối đa chạy
    Exact Simplex không tiền xử lý trên họ Uniform (mặc định đo tới `50` hoặc `100` tùy cấu hình),
    trong khi họ Hierarchical có IEDS luôn chạy trọn vẹn tới `100 x 100`!
    """
    rng = np.random.default_rng(seed)

    # Làm ấm SciPy HiGHS và Exact Simplex để loại trừ chi phí import lần đầu
    warmup_A = np.array([[0, 1, -2], [-3, 0, 4], [5, -6, 0]], dtype=int)
    solve_matrix_game(warmup_A, method="scipy")
    solve_exact_game(warmup_A, record_history=False)

    results: list[BenchmarkRow] = []

    for family in ("uniform", "dominated"):
        for size in sizes:
            if size <= 10:
                trials = 8
            elif size <= 30:
                trials = 4
            elif size <= 50:
                trials = 2
            else:
                trials = 1

            run_raw_exact = (family == "dominated") or (size <= exact_uniform_max_size)

            exact_times: list[float] = []
            exact_pivots_list: list[int] = []
            exact_bits_list: list[int] = []
            scipy_times: list[float] = []
            scipy_iters_list: list[int] = []
            scipy_res_list: list[float] = []
            ieds_exact_times: list[float] = []
            ieds_scipy_times: list[float] = []
            reduced_dims: list[float] = []
            pair_reductions: list[float] = []
            val_diffs: list[float] = []

            for _ in range(trials):
                if family == "uniform":
                    A_int = generate_uniform_game(size, rng)
                else:
                    core_k = max(2, min(8, size // 5 if size >= 15 else 2))
                    A_int = generate_hierarchical_dominated_game(size, rng, core_size=core_k)
                A_flt = A_int.astype(float)

                # 1. SciPy HiGHS trực tiếp
                t0 = time.perf_counter()
                sol_sp = solve_matrix_game(A_flt, method="scipy")
                scipy_times.append((time.perf_counter() - t0) * 1000.0)
                scipy_iters_list.append(int(sol_sp.iterations or 0))
                scipy_res_list.append(_saddle_residual(A_flt, sol_sp.x_star, sol_sp.y_star))

                # 2. Exact Vanderbei Simplex (Fraction) trực tiếp
                last_raw_exact_ms: float | None = None
                if run_raw_exact:
                    t0 = time.perf_counter()
                    res_ex = solve_exact_game(A_int, record_history=False, use_dominance=False)
                    last_raw_exact_ms = (time.perf_counter() - t0) * 1000.0
                    exact_times.append(last_raw_exact_ms)
                    exact_pivots_list.append(res_ex.iterations)
                    exact_bits_list.append(res_ex.max_denom_bits)
                    val_diffs.append(abs(float(res_ex.value) - sol_sp.value))

                # 3. IEDS + Exact Vanderbei Simplex
                t0 = time.perf_counter()
                dom = ieds_reduce(A_int, batch_sweep=True)
                t_ieds_ms = (time.perf_counter() - t0) * 1000.0
                m_red, n_red = dom.reduced_shape
                reduced_dims.append(0.5 * (m_red + n_red))
                pair_reductions.append(dom.pair_reduction_ratio * 100.0)

                if dom.num_steps == 0 and last_raw_exact_ms is not None:
                    ieds_exact_times.append(t_ieds_ms + last_raw_exact_ms)
                elif max(m_red, n_red) <= max(exact_uniform_max_size, 50):
                    t1 = time.perf_counter()
                    res_ieds_ex = solve_exact_game(dom.reduced_matrix, record_history=False)
                    t_sub_ex = (time.perf_counter() - t1) * 1000.0
                    ieds_exact_times.append(t_ieds_ms + t_sub_ex)
                    val_diffs.append(abs(float(res_ieds_ex.value) - sol_sp.value))

                # 4. IEDS + SciPy HiGHS (dùng tiền xử lý NumPy vector hóa nhanh cho SciPy)
                A_red_flt = fraction_matrix_to_numpy(dom.reduced_matrix)
                t2 = time.perf_counter()
                if m_red == 1 and n_red == 1:
                    _ = float(A_red_flt[0, 0])
                else:
                    solve_matrix_game(A_red_flt, method="scipy")
                t_sub_sp = (time.perf_counter() - t2) * 1000.0
                ieds_scipy_times.append(t_ieds_ms + t_sub_sp)

            results.append(
                BenchmarkRow(
                    family=family,
                    size=size,
                    trials=trials,
                    exact_ms=(float(np.mean(exact_times)) if exact_times else None),
                    exact_pivots=(float(np.mean(exact_pivots_list)) if exact_pivots_list else None),
                    exact_max_bits=(max(exact_bits_list) if exact_bits_list else None),
                    exact_residual=(0.0 if exact_times else None),
                    scipy_ms=float(np.mean(scipy_times)),
                    scipy_iters=float(np.mean(scipy_iters_list)),
                    scipy_residual=float(np.max(scipy_res_list)),
                    ieds_exact_ms=(float(np.mean(ieds_exact_times)) if ieds_exact_times else None),
                    ieds_scipy_ms=float(np.mean(ieds_scipy_times)),
                    ieds_reduced_dim=float(np.mean(reduced_dims)),
                    ieds_pair_reduction_pct=float(np.mean(pair_reductions)),
                    max_value_diff=(float(np.max(val_diffs)) if val_diffs else None),
                )
            )

    return results


def benchmark_rows_to_dicts(rows: Sequence[BenchmarkRow]) -> list[dict[str, Any]]:
    """Chuyển danh sách `BenchmarkRow` sang danh sách `dict` phục vụ xuất CSV / DataFrame."""
    return [
        {
            "family": r.family,
            "size": r.size,
            "trials": r.trials,
            "exact_ms": r.exact_ms,
            "exact_pivots": r.exact_pivots,
            "exact_max_bits": r.exact_max_bits,
            "exact_residual": r.exact_residual,
            "scipy_ms": r.scipy_ms,
            "scipy_iters": r.scipy_iters,
            "scipy_residual": r.scipy_residual,
            "ieds_exact_ms": r.ieds_exact_ms,
            "ieds_scipy_ms": r.ieds_scipy_ms,
            "ieds_reduced_dim": r.ieds_reduced_dim,
            "ieds_pair_reduction_pct": r.ieds_pair_reduction_pct,
            "max_value_diff": r.max_value_diff,
        }
        for r in rows
    ]
