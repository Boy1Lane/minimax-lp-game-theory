"""Chuyển đổi Bimatrix Game (A, B) sang LCP (Vanderbei Ex 11.7).

A, B là ma trận CHI PHÍ: cả hai người chơi đều tối thiểu hóa.
y: chiến lược người chơi hàng (m), x: chiến lược người chơi cột (n).
LCP (11.5): w = A x - e >= 0, z = B^T y - e >= 0, y.w = 0, x.z = 0.
"""

import numpy as np


def validate_bimatrix(A, B):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.ndim != 2 or A.size == 0 or A.shape != B.shape:
        raise ValueError("A, B phải là ma trận 2 chiều, khác rỗng, cùng kích thước.")
    if not (np.isfinite(A).all() and np.isfinite(B).all()):
        raise ValueError("A, B không được chứa NaN hoặc vô cực.")
    return A, B


def shift_positive(A, B):
    """Ex 11.7(a): cộng hằng số để mọi phần tử dương, tập Nash không đổi."""
    A, B = validate_bimatrix(A, B)
    shift_a = max(0.0, 1.0 - A.min())
    shift_b = max(0.0, 1.0 - B.min())
    return A + shift_a, B + shift_b, shift_a, shift_b


def build_lcp(A, B):
    """Trả về (M, q) sao cho [w; z] = q + M [y; x]."""
    A, B, _, _ = shift_positive(A, B)
    m, n = A.shape
    M = np.block([[np.zeros((m, m)), A], [B.T, np.zeros((n, n))]])
    return M, -np.ones(m + n)


def nash_to_lcp(A, B, x, y):
    """Ex 11.7(b): x' = x / (y^T A x), y' = y / (y^T B x). Yêu cầu A, B > 0."""
    A, B = validate_bimatrix(A, B)
    if A.min() <= 0 or B.min() <= 0:
        raise ValueError("Cần A, B > 0; hãy gọi shift_positive trước.")
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return x / (y @ A @ x), y / (y @ B @ x)


def lcp_to_nash(x_lcp, y_lcp):
    """Ex 11.7(c): chuẩn hóa nghiệm LCP thành vector xác suất."""
    x = np.asarray(x_lcp, dtype=float)
    y = np.asarray(y_lcp, dtype=float)
    if x.sum() <= 0 or y.sum() <= 0:
        raise ValueError("Nghiệm tầm thường (x = 0 hoặc y = 0) không cho cân bằng Nash.")
    return x / x.sum(), y / y.sum()


def lcp_residuals(A, B, x_lcp, y_lcp):
    """Phần dư của hệ (11.5) với A, B đã dương. Nghiệm đúng thì tất cả ~ 0."""
    A, B = validate_bimatrix(A, B)
    x = np.asarray(x_lcp, dtype=float)
    y = np.asarray(y_lcp, dtype=float)
    w = A @ x - 1.0
    z = B.T @ y - 1.0
    return {
        "primal": float(max(0.0, -x.min(), -y.min())),
        "slack": float(max(0.0, -w.min(), -z.min())),
        "complementarity": float(max(np.abs(y * w).max(), np.abs(x * z).max())),
    }


def nash_regrets(A, B, x, y):
    """Mức chi phí mỗi người giảm được nếu đơn phương đổi chiến lược."""
    A, B = validate_bimatrix(A, B)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    row = float(y @ A @ x - (A @ x).min())
    col = float(y @ B @ x - (B.T @ y).min())
    return row, col


def is_nash(A, B, x, y, tol=1e-8):
    return max(nash_regrets(A, B, x, y)) <= tol
