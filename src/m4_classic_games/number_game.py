"""Bài tập 11.2 (Vanderbei, tr. 161): Trò chơi chọn số 1..N & hiện tượng tập hỗ trợ thưa."""

import time
from typing import Any

import numpy as np

from src.core import solve_matrix_game, verify_minimax_solution


def build_number_game_matrix(n: int = 100) -> np.ndarray:
    """Sinh ma trận trả thưởng N x N phản đối xứng cho trò chơi chọn số 1..N.

    - Nếu i == j: hòa (0).
    - Nếu i < j: A chọn số nhỏ hơn nên A thắng (-1), trừ khi j == i + 1 thì B thắng (+1).
    - Nếu i > j: B chọn số nhỏ hơn nên B thắng (+1), trừ khi i == j + 1 thì A thắng (-1).
    """
    if not isinstance(n, (int, np.integer)) or int(n) < 1:
        raise ValueError("Kích thước trò chơi N phải là số nguyên >= 1.")
    n_int = int(n)
    idx = np.arange(1, n_int + 1, dtype=int)
    diff = idx[:, None] - idx[None, :]  # diff[i, j] = i - j

    A = np.zeros((n_int, n_int), dtype=float)
    A[diff <= -2] = -1.0
    A[diff == -1] = 1.0
    A[diff == 1] = -1.0
    A[diff >= 2] = 1.0
    return A


def analytical_number_game(n: int = 100) -> dict[str, Any]:
    """Nghiệm chính xác duy nhất của trò chơi chọn số 1..N."""
    if not isinstance(n, (int, np.integer)) or int(n) < 1:
        raise ValueError("Kích thước trò chơi N phải là số nguyên >= 1.")
    n_int = int(n)
    strat = np.zeros(n_int, dtype=float)

    if n_int == 1:
        strat[0] = 1.0
        support = [1]
    elif n_int == 2:
        strat[1] = 1.0
        support = [2]
    else:
        strat[:3] = 1.0 / 3.0
        support = [1, 2, 3]

    return {
        "n": n_int,
        "x_star": strat.copy(),
        "y_star": strat.copy(),
        "value": 0.0,
        "support_indices": support,
        "support_size": len(support),
        "sparsity_ratio": 1.0 - len(support) / float(n_int),
    }


def solve_number_game(
    n: int = 100,
    method: str = "scipy",
    support_tol: float = 1e-6,
) -> dict[str, Any]:
    """Giải trò chơi chọn số 1..N bằng LP và phân tích tập hỗ trợ / độ thưa."""
    A = build_number_game_matrix(n)
    analytical = analytical_number_game(n)

    t0 = time.perf_counter()
    sol = solve_matrix_game(A, method=method)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    verification = verify_minimax_solution(A, sol.x_star, sol.y_star, sol.value)
    support_mask = (sol.x_star > support_tol) | (sol.y_star > support_tol)
    support_indices = (np.flatnonzero(support_mask) + 1).tolist()
    support_size = len(support_indices)

    return {
        "n": int(n),
        "payoff_matrix": A,
        "solution": sol,
        "verification": verification,
        "solve_time_ms": float(elapsed_ms),
        "support_indices": support_indices,
        "support_size": support_size,
        "sparsity_ratio": 1.0 - support_size / float(n),
        "analytical": analytical,
        "max_strategy_error": float(
            max(
                np.max(np.abs(sol.x_star - analytical["x_star"])),
                np.max(np.abs(sol.y_star - analytical["y_star"])),
            )
        ),
        "value_error": float(abs(sol.value - analytical["value"])),
        "dual_response_AT_y": A.T @ sol.y_star,
    }


def benchmark_number_game_scalability(
    sizes: list[int] | None = None,
    method: str = "scipy",
    support_tol: float = 1e-6,
) -> list[dict[str, Any]]:
    """Đo thời gian giải LP và độ bất biến tập hỗ trợ khi tăng N."""
    if sizes is None:
        sizes = [10, 25, 50, 100, 250, 500, 1000]

    records: list[dict[str, Any]] = []
    for n_val in sizes:
        res = solve_number_game(n=int(n_val), method=method, support_tol=support_tol)
        records.append(
            {
                "n": res["n"],
                "solve_time_ms": res["solve_time_ms"],
                "support_size": res["support_size"],
                "support_indices": res["support_indices"],
                "sparsity_ratio": res["sparsity_ratio"],
                "value": float(res["solution"].value),
                "max_strategy_error": res["max_strategy_error"],
                "is_valid": bool(res["verification"]["is_valid"]),
            }
        )
    return records
