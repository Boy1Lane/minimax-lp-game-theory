"""Tìm cân bằng Nash bằng Support Enumeration (A, B là ma trận chi phí)."""

from itertools import combinations

import numpy as np
from scipy.optimize import linprog

from .lcp import is_nash, validate_bimatrix


def _supports(k):
    for size in range(1, k + 1):
        yield from combinations(range(k), size)


def _best_response_mix(C, rows, cols):
    """Tìm p có giá đỡ trong cols để mọi hàng trong rows đều có chi phí nhỏ nhất.

    Trả về None nếu không tồn tại.
    """
    m, n = C.shape
    # Biến: [p_1..p_n, v]. Hàng trong rows: C_i p = v; hàng khác: C_i p >= v.
    A_eq = [np.append(C[i], -1.0) for i in rows]
    A_eq.append(np.append(np.ones(n), 0.0))
    b_eq = [0.0] * len(rows) + [1.0]
    others = [i for i in range(m) if i not in rows]
    A_ub = [np.append(-C[i], 1.0) for i in others]
    bounds = [(0, None) if j in cols else (0, 0) for j in range(n)]
    res = linprog(
        np.zeros(n + 1),
        A_ub=A_ub or None,
        b_ub=[0.0] * len(others) if others else None,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds + [(None, None)],
        method="highs",
    )
    if not res.success:
        return None
    p = np.clip(res.x[:n], 0.0, None)
    return p / p.sum()


def support_enumeration(A, B, tol=1e-7, max_size=8):
    """Trả về danh sách (x, y). Game suy biến chỉ cho các điểm đại diện."""
    A, B = validate_bimatrix(A, B)
    m, n = A.shape
    if max(m, n) > max_size:
        raise ValueError(f"Support Enumeration chỉ dùng cho m, n <= {max_size}.")
    found = []
    for I in _supports(m):
        for J in _supports(n):
            x = _best_response_mix(A, I, J)
            if x is None:
                continue
            y = _best_response_mix(B.T, J, I)
            if y is None or not is_nash(A, B, x, y, tol):
                continue
            if not any(
                np.allclose(x, xf, atol=1e-6) and np.allclose(y, yf, atol=1e-6)
                for xf, yf in found
            ):
                found.append((x, y))
    return found
