"""Các hàm kiểm chứng tính hợp lệ toán học cho nghiệm Minimax."""

from typing import Any


def is_stochastic_vector(vec: Any, tol: float = 1e-7) -> bool:
    """Kiểm tra vector xác suất hợp lệ: hữu hạn, không âm và có tổng bằng 1."""
    import numpy as np

    arr = np.asarray(vec, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        return False
    if not np.all(np.isfinite(arr)):
        return False
    if float(np.min(arr)) < -tol:
        return False
    return abs(float(np.sum(arr)) - 1.0) <= tol


def verify_minimax_solution(
    payoff_matrix: Any,
    x_star: Any,
    y_star: Any,
    value: float,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Kiểm chứng bộ (x*, y*, v*) có thỏa mãn Định lý Minimax hay không."""
    import numpy as np

    A = np.asarray(payoff_matrix, dtype=float)
    if A.ndim != 2:
        raise ValueError("Ma trận trả thưởng phải là mảng 2 chiều.")
    m, n = A.shape

    x = np.asarray(x_star, dtype=float)
    y = np.asarray(y_star, dtype=float)

    x_ok = is_stochastic_vector(x, tol=tol) and x.shape == (n,)
    y_ok = is_stochastic_vector(y, tol=tol) and y.shape == (m,)
    if not (x_ok and y_ok):
        return {
            "is_valid": False,
            "x_stochastic": x_ok,
            "y_stochastic": y_ok,
            "row_min": float("nan"),
            "col_max": float("nan"),
            "expected_payoff": float("nan"),
            "duality_gap": float("nan"),
        }

    row_min = float(np.min(A @ x))
    col_max = float(np.max(A.T @ y))
    expected_payoff = float(y @ A @ x)
    duality_gap = col_max - row_min

    primal_ok = row_min >= float(value) - tol
    dual_ok = col_max <= float(value) + tol
    gap_ok = abs(duality_gap) <= 2.0 * tol

    return {
        "is_valid": bool(x_ok and y_ok and primal_ok and dual_ok and gap_ok),
        "x_stochastic": x_ok,
        "y_stochastic": y_ok,
        "row_min": row_min,
        "col_max": col_max,
        "expected_payoff": expected_payoff,
        "duality_gap": duality_gap,
    }
