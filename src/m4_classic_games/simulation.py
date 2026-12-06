"""Bộ mô phỏng Monte Carlo kiểm chứng thực nghiệm nghiệm Minimax cho trò chơi ma trận."""

from typing import Any

import numpy as np

from src.core import is_stochastic_vector


def simulate_matrix_game(
    payoff_matrix: Any,
    x_strat: Any,
    y_strat: Any,
    n_rounds: int = 10_000,
    seed: int = 42,
    max_trace_points: int = 400,
) -> dict[str, Any]:
    """Mô phỏng độc lập n_rounds ván chơi từ cặp chiến lược hỗn hợp (y, x)."""
    A = np.asarray(payoff_matrix, dtype=float)
    if A.ndim != 2:
        raise ValueError("Ma trận trả thưởng phải có 2 chiều.")
    m, n = A.shape

    y = np.asarray(y_strat, dtype=float)
    x = np.asarray(x_strat, dtype=float)
    if not is_stochastic_vector(y) or y.shape != (m,):
        raise ValueError(f"Chiến lược y không hợp lệ cho số hàng m={m}.")
    if not is_stochastic_vector(x) or x.shape != (n,):
        raise ValueError(f"Chiến lược x không hợp lệ cho số cột n={n}.")
    if int(n_rounds) < 1:
        raise ValueError("Số ván mô phỏng n_rounds phải >= 1.")

    rounds = int(n_rounds)
    # Chuẩn hóa lại để tránh sai số tổng 1 +- 1e-8 khi truyền vào rng.choice
    y_prob = np.clip(y, 0.0, None)
    y_prob /= y_prob.sum()
    x_prob = np.clip(x, 0.0, None)
    x_prob /= x_prob.sum()

    rng = np.random.default_rng(seed)
    row_actions = rng.choice(m, size=rounds, p=y_prob)
    col_actions = rng.choice(n, size=rounds, p=x_prob)
    outcomes = A[row_actions, col_actions]

    mean_payoff = float(np.mean(outcomes))
    std_dev = float(np.std(outcomes, ddof=1)) if rounds > 1 else 0.0
    std_error = float(std_dev / np.sqrt(rounds))
    ci_margin = 1.96 * std_error
    theoretical_payoff = float(y_prob @ A @ x_prob)

    cumsum = np.cumsum(outcomes, dtype=float)
    if rounds <= max_trace_points:
        sample_idx = np.arange(1, rounds + 1, dtype=int)
    else:
        sample_idx = np.unique(
            np.linspace(1, rounds, max_trace_points, dtype=int)
        )
    running_mean = cumsum[sample_idx - 1] / sample_idx.astype(float)

    return {
        "n_rounds": rounds,
        "seed": seed,
        "mean_payoff": mean_payoff,
        "std_dev": std_dev,
        "std_error": std_error,
        "ci_95_low": mean_payoff - ci_margin,
        "ci_95_high": mean_payoff + ci_margin,
        "theoretical_payoff": theoretical_payoff,
        "abs_error": float(abs(mean_payoff - theoretical_payoff)),
        "trace_rounds": sample_idx,
        "trace_running_mean": running_mean,
    }
