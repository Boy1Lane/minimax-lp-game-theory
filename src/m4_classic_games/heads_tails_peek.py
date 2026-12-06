"""Bài tập 11.9 (Vanderbei, tr. 162–163): Heads I Win — Tails You Lose."""

from typing import Any

import numpy as np

from src.core import solve_matrix_game, verify_minimax_solution

ROW_STRATEGIES_FULL: list[str] = ["(S, S)", "(S, F)", "(F, S)", "(F, F)"]
ROW_STRATEGIES_REDUCED: list[str] = ["(S, S)", "(S, F)"]
COL_STRATEGIES: list[str] = ["Stay", "Fold"]


def _validate_stakes(win_stake: float, fold_penalty: float) -> tuple[float, float]:
    w_val = float(win_stake)
    f_val = float(fold_penalty)
    if not (np.isfinite(w_val) and np.isfinite(f_val)) or w_val <= 0.0 or f_val <= 0.0:
        raise ValueError("Tiền cược showdown W và tiền phạt rút lui F phải dương.")
    return w_val, f_val


def build_heads_tails_matrices(
    win_stake: float = 2.0,
    fold_penalty: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sinh ma trận đầy đủ (4x2) và ma trận rút gọn (2x2) từ luật tung đồng xu.

    Người chơi A tung đồng xu công bằng (H/T xác suất 1/2), nhìn trộm rồi chọn cặp
    hành động (a_H, a_T) với S = Stay (chơi tiếp), F = Fold (rút lui chịu phạt F).
    Nếu A Stay, B chọn Stay (so mặt xu: H -> A thắng W, T -> B thắng W) hoặc Fold (B trả F).
    """
    w_val, f_val = _validate_stakes(win_stake, fold_penalty)
    row_actions = [("S", "S"), ("S", "F"), ("F", "S"), ("F", "F")]
    A_full = np.zeros((4, 2), dtype=float)

    for i, (act_h, act_t) in enumerate(row_actions):
        for j, b_act in enumerate(COL_STRATEGIES):
            # Kỳ vọng trên 2 kết quả đồng xác suất: Heads (A thắng nếu cả hai Stay) & Tails (B thắng)
            payoff_h = f_val if act_h == "F" else (-f_val if b_act == "Fold" else -w_val)
            payoff_t = f_val if act_t == "F" else (-f_val if b_act == "Fold" else w_val)
            A_full[i, j] = 0.5 * (payoff_h + payoff_t)

    A_reduced = A_full[:2, :].copy()
    return A_full, A_reduced


def find_dominated_rows_peek(
    payoff_matrix: np.ndarray,
    tol: float = 1e-12,
) -> list[int]:
    """Tìm các chỉ số hàng (của Row Minimizer) bị một hàng khác thống trị chặt hoặc yếu."""
    A = np.asarray(payoff_matrix, dtype=float)
    m = A.shape[0]
    dominated: list[int] = []
    for r in range(m):
        for s in range(m):
            if s == r:
                continue
            if np.all(A[s] <= A[r] + tol) and np.any(A[s] < A[r] - tol):
                dominated.append(r)
                break
    return dominated


def analytical_heads_tails(
    win_stake: float = 2.0,
    fold_penalty: float = 1.0,
) -> dict[str, Any]:
    """Nghiệm đóng chính xác cho Ex 11.9 theo cặp tham số (W, F)."""
    w_val, f_val = _validate_stakes(win_stake, fold_penalty)
    A_full, A_reduced = build_heads_tails_matrices(w_val, f_val)

    if w_val > f_val:
        denom = w_val + f_val
        y_red = np.array([(w_val - f_val) / denom, (2.0 * f_val) / denom], dtype=float)
        x_star = np.array([(2.0 * f_val) / denom, (w_val - f_val) / denom], dtype=float)
        value = -f_val * (w_val - f_val) / denom
        bluff_prob_on_tails = float(y_red[0])
    else:
        # Điểm yên ngựa thuần tại (S, S) vs Stay vì (F - W)/2 >= 0 > -F
        y_red = np.array([1.0, 0.0], dtype=float)
        x_star = np.array([1.0, 0.0], dtype=float)
        value = 0.0
        bluff_prob_on_tails = 1.0

    y_full = np.array([y_red[0], y_red[1], 0.0, 0.0], dtype=float)

    return {
        "win_stake": w_val,
        "fold_penalty": f_val,
        "payoff_full": A_full,
        "payoff_reduced": A_reduced,
        "row_labels_full": list(ROW_STRATEGIES_FULL),
        "row_labels_reduced": list(ROW_STRATEGIES_REDUCED),
        "col_labels": list(COL_STRATEGIES),
        "y_reduced": y_red,
        "y_full": y_full,
        "x_star": x_star,
        "value": float(value),
        "information_value": float(-value),
        "bluff_prob_on_tails": bluff_prob_on_tails,
        "b_call_prob": float(x_star[0]),
    }


def solve_heads_tails(
    win_stake: float = 2.0,
    fold_penalty: float = 1.0,
    method: str = "scipy",
) -> dict[str, Any]:
    """Giải cả ma trận đầy đủ 4x2 và rút gọn 2x2 bằng LP, đối chiếu nghiệm giải tích."""
    analytical = analytical_heads_tails(win_stake, fold_penalty)
    A_full = analytical["payoff_full"]
    A_red = analytical["payoff_reduced"]

    dominated_rows = find_dominated_rows_peek(A_full)
    sol_full = solve_matrix_game(A_full, method=method)
    sol_reduced = solve_matrix_game(A_red, method=method)

    ver_full = verify_minimax_solution(
        A_full, sol_full.x_star, sol_full.y_star, sol_full.value
    )
    ver_reduced = verify_minimax_solution(
        A_red, sol_reduced.x_star, sol_reduced.y_star, sol_reduced.value
    )

    return {
        **analytical,
        "dominated_rows": dominated_rows,
        "dominated_labels": [ROW_STRATEGIES_FULL[i] for i in dominated_rows],
        "solution_full": sol_full,
        "solution_reduced": sol_reduced,
        "verification_full": ver_full,
        "verification_reduced": ver_reduced,
        "full_vs_reduced_value_diff": float(abs(sol_full.value - sol_reduced.value)),
        "max_y_error": float(np.max(np.abs(sol_reduced.y_star - analytical["y_reduced"]))),
        "max_x_error": float(np.max(np.abs(sol_reduced.x_star - analytical["x_star"]))),
        "value_error": float(abs(sol_reduced.value - analytical["value"])),
    }
