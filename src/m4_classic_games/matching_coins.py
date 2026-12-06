"""Bài tập 11.1 (Vanderbei, tr. 161): Trò chơi Matching Coins tổng quát (a, b)."""

from typing import Any

import numpy as np

from src.core import solve_matrix_game, verify_minimax_solution


def _validate_denominations(a: float, b: float) -> tuple[float, float]:
    a_val = float(a)
    b_val = float(b)
    if not (np.isfinite(a_val) and np.isfinite(b_val)) or a_val <= 0.0 or b_val <= 0.0:
        raise ValueError("Mệnh giá đồng xu a và b phải là số thực dương hữu hạn.")
    return a_val, b_val


def build_matching_coins_matrix(a: float = 5.0, b: float = 10.0) -> np.ndarray:
    """Xây dựng ma trận trả thưởng 2x2 (Row A trả cho Col B) cho mệnh giá (a, b).

    Quy ước chiến lược: chỉ số 0 = giấu đồng xu a, chỉ số 1 = giấu đồng xu b.
    - Trùng nhau: A lấy cả hai đồng (lãi từ B bằng mệnh giá đồng xu B đặt, tức A trả -a hoặc -b).
    - Khác nhau: B lấy cả hai đồng (B thắng đồng xu của A, tức A trả +a hoặc +b).
    """
    a_val, b_val = _validate_denominations(a, b)
    return np.array(
        [
            [-a_val, a_val],
            [b_val, -b_val],
        ],
        dtype=float,
    )


def analytical_matching_coins(a: float = 5.0, b: float = 10.0) -> dict[str, Any]:
    """Tính công thức nghiệm đóng chính xác cho Matching Coins mệnh giá (a, b)."""
    a_val, b_val = _validate_denominations(a, b)
    A = build_matching_coins_matrix(a_val, b_val)
    total = a_val + b_val
    y_star = np.array([b_val / total, a_val / total], dtype=float)
    x_star = np.array([0.5, 0.5], dtype=float)

    return {
        "a": a_val,
        "b": b_val,
        "payoff_matrix": A,
        "row_labels": [f"Giấu a ({a_val:g})", f"Giấu b ({b_val:g})"],
        "col_labels": [f"Giấu a ({a_val:g})", f"Giấu b ({b_val:g})"],
        "x_star": x_star,
        "y_star": y_star,
        "value": 0.0,
        "is_symmetric": bool(np.allclose(A, -A.T)),
        "advantage": "Công bằng (v* = 0; không bên nào có lợi thế)",
    }


def solve_matching_coins(
    a: float = 5.0,
    b: float = 10.0,
    method: str = "scipy",
) -> dict[str, Any]:
    """Giải Matching Coins bằng LP (src.core) và đối chiếu nghiệm giải tích."""
    analytical = analytical_matching_coins(a, b)
    A = analytical["payoff_matrix"]
    sol = solve_matrix_game(A, method=method)
    verification = verify_minimax_solution(A, sol.x_star, sol.y_star, sol.value)

    return {
        **analytical,
        "solution": sol,
        "verification": verification,
        "max_x_error": float(np.max(np.abs(sol.x_star - analytical["x_star"]))),
        "max_y_error": float(np.max(np.abs(sol.y_star - analytical["y_star"]))),
        "value_error": float(abs(sol.value - analytical["value"])),
    }


def deviation_payoff_curve(
    a: float = 5.0,
    b: float = 10.0,
    n_points: int = 101,
) -> dict[str, np.ndarray]:
    """Tính mức thua tối đa của Row A khi chọn y = (p, 1 - p)^T theo p in [0, 1]."""
    a_val, b_val = _validate_denominations(a, b)
    if n_points < 2:
        raise ValueError("n_points phải >= 2.")
    p_grid = np.linspace(0.0, 1.0, n_points)
    payout_vs_col_a = -a_val * p_grid + b_val * (1.0 - p_grid)
    payout_vs_col_b = a_val * p_grid - b_val * (1.0 - p_grid)
    worst_case_payout = np.maximum(payout_vs_col_a, payout_vs_col_b)

    return {
        "p_grid": p_grid,
        "payout_vs_col_a": payout_vs_col_a,
        "payout_vs_col_b": payout_vs_col_b,
        "worst_case_payout": worst_case_payout,
    }
