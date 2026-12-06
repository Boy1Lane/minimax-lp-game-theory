"""Bài tập 11.8 (Vanderbei, tr. 162): Trò chơi đoán ngón tay The Game of Morra."""

from typing import Any

import numpy as np

from src.core import solve_matrix_game, verify_minimax_solution

MORRA_TUPLES: tuple[tuple[int, int], ...] = (
    (1, 2),
    (1, 3),
    (2, 3),
    (2, 4),
)
MORRA_STRATEGIES: list[str] = [f"({f}, {g})" for f, g in MORRA_TUPLES]


def build_morra_matrix() -> np.ndarray:
    """Sinh ma trận trả thưởng phản đối xứng 4x4 trực tiếp từ luật chơi Morra.

    Mỗi chiến lược thuần là cặp (f, g): giơ f in {1, 2} ngón và đoán tổng g.
    Chỉ các cặp khả thi (1, 2), (1, 3), (2, 3), (2, 4) mới có xác suất đoán đúng > 0.
    """
    k = len(MORRA_TUPLES)
    A = np.zeros((k, k), dtype=float)
    for i, (f_a, g_a) in enumerate(MORRA_TUPLES):
        for j, (f_b, g_b) in enumerate(MORRA_TUPLES):
            total_fingers = f_a + f_b
            a_right = g_a == total_fingers
            b_right = g_b == total_fingers
            if b_right and not a_right:
                A[i, j] = float(g_b)
            elif a_right and not b_right:
                A[i, j] = -float(g_a)
            else:
                A[i, j] = 0.0
    return A


def analytical_morra_family() -> dict[str, Any]:
    """Trả về họ vô số nghiệm tối ưu dạng đoạn thẳng lồi y* = x* = (0, p, 1-p, 0)^T."""
    p_min = 4.0 / 7.0
    p_max = 3.0 / 5.0
    vertex_low = np.array([0.0, p_min, 1.0 - p_min, 0.0], dtype=float)
    vertex_high = np.array([0.0, p_max, 1.0 - p_max, 0.0], dtype=float)
    midpoint = 0.5 * (vertex_low + vertex_high)

    return {
        "strategies": list(MORRA_STRATEGIES),
        "p_min": p_min,
        "p_max": p_max,
        "vertex_low": vertex_low,
        "vertex_high": vertex_high,
        "midpoint": midpoint,
        "value": 0.0,
    }


def evaluate_morra_mix(p: float) -> dict[str, Any]:
    """Đánh giá chiến lược y = (0, p, 1 - p, 0)^T với mọi p in [0, 1]."""
    p_val = float(p)
    if not np.isfinite(p_val) or p_val < 0.0 or p_val > 1.0:
        raise ValueError("Tham số trộn p phải thuộc đoạn [0, 1].")

    A = build_morra_matrix()
    y = np.array([0.0, p_val, 1.0 - p_val, 0.0], dtype=float)
    col_payouts = A.T @ y
    worst_case_payout = float(np.max(col_payouts))
    p_min = 4.0 / 7.0
    p_max = 3.0 / 5.0

    return {
        "p": p_val,
        "strategy": y,
        "col_payouts": col_payouts,
        "worst_case_payout": worst_case_payout,
        "is_minimax_optimal": (p_val >= p_min - 1e-9) and (p_val <= p_max + 1e-9),
    }


def solve_morra(method: str = "scipy") -> dict[str, Any]:
    """Giải bài toán Morra 4x4 bằng LP và đối chiếu với họ nghiệm đoạn [4/7, 3/5]."""
    A = build_morra_matrix()
    family = analytical_morra_family()
    sol = solve_matrix_game(A, method=method)
    verification = verify_minimax_solution(A, sol.x_star, sol.y_star, sol.value)

    p_y = float(sol.y_star[1])
    p_x = float(sol.x_star[1])
    in_optimal_segment = (
        abs(sol.y_star[0]) < 1e-6
        and abs(sol.y_star[3]) < 1e-6
        and abs(sol.x_star[0]) < 1e-6
        and abs(sol.x_star[3]) < 1e-6
        and (family["p_min"] - 1e-6 <= p_y <= family["p_max"] + 1e-6)
        and (family["p_min"] - 1e-6 <= p_x <= family["p_max"] + 1e-6)
    )

    return {
        "payoff_matrix": A,
        "strategies": list(MORRA_STRATEGIES),
        "family": family,
        "solution": sol,
        "verification": verification,
        "in_optimal_segment": bool(in_optimal_segment),
    }
