"""Thuật toán Lemke-Howson (A, B là ma trận chi phí)."""

import numpy as np

from .lcp import validate_bimatrix


def _lex_min_row(T, col, slack_cols, tol):
    """Ratio test từ điển để chống lặp vòng khi game suy biến."""
    rows = [r for r in range(T.shape[0]) if T[r, col] > tol]
    for c in [-1, *slack_cols]:
        ratios = [T[r, c] / T[r, col] for r in rows]
        best = min(ratios)
        rows = [r for r, v in zip(rows, ratios) if v <= best + tol]
        if len(rows) == 1:
            break
    return rows[0]


def _pivot(T, basis, col, slack_cols, tol):
    """Đưa biến col vào cơ sở, trả về nhãn của biến rời cơ sở."""
    r = _lex_min_row(T, col, slack_cols, tol)
    T[r] /= T[r, col]
    for i in range(T.shape[0]):
        if i != r:
            T[i] -= T[i, col] * T[r]
    leaving, basis[r] = basis[r], col
    return leaving


def lemke_howson(A, B, dropped_label=0, max_iter=1000, tol=1e-10):
    """Trả về (x, y, số bước pivot). dropped_label thuộc [0, m + n)."""
    A, B = validate_bimatrix(A, B)
    m, n = A.shape
    if not 0 <= dropped_label < m + n:
        raise ValueError(f"dropped_label phải trong [0, {m + n}).")

    # Đổi chi phí thành lợi ích dương (tập Nash không đổi)
    P = A.max() + 1.0 - A
    Q = B.max() + 1.0 - B

    # Chỉ số cột của mỗi bảng trùng với nhãn: 0..m-1 (hàng), m..m+n-1 (cột)
    T_y = np.hstack([Q.T, np.eye(n), np.ones((n, 1))])
    T_x = np.hstack([np.eye(m), P, np.ones((m, 1))])
    bases = [list(range(m, m + n)), list(range(m))]
    slacks = [range(m, m + n), range(m)]
    tableaus = [T_y, T_x]

    side = 0 if dropped_label < m else 1
    entering = dropped_label
    for step in range(1, max_iter + 1):
        entering = _pivot(tableaus[side], bases[side], entering, slacks[side], tol)
        if entering == dropped_label:
            break
        side = 1 - side
    else:
        raise RuntimeError("Lemke-Howson vượt quá số bước cho phép.")

    y, x = np.zeros(m), np.zeros(n)
    for r, label in enumerate(bases[0]):
        if label < m:
            y[label] = T_y[r, -1]
    for r, label in enumerate(bases[1]):
        if label >= m:
            x[label - m] = T_x[r, -1]
    x, y = np.clip(x, 0, None), np.clip(y, 0, None)
    return x / x.sum(), y / y.sum(), step


def lemke_howson_all(A, B):
    """Chạy với mọi nhãn bỏ và lọc trùng. Không đảm bảo tìm hết cân bằng."""
    m, n = np.asarray(A).shape
    found = []
    for k in range(m + n):
        x, y, _ = lemke_howson(A, B, k)
        if not any(
            np.allclose(x, xf, atol=1e-6) and np.allclose(y, yf, atol=1e-6)
            for xf, yf in found
        ):
            found.append((x, y))
    return found
