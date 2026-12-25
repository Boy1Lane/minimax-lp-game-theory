"""Attacker-Defender Security Game.

Hàng = người phòng thủ (chọn mục tiêu bảo vệ), cột = kẻ tấn công (chọn mục
tiêu đánh). A, B là chi phí của mỗi bên.
"""

import numpy as np

from src.core import solve_matrix_game

from .support_enum import support_enumeration

TARGETS = ["Web server", "Database", "Mail server"]
DEFENDER_VALUES = [5, 10, 3]
ATTACKER_VALUES = [4, 8, 5]


def security_game(defender_values, attacker_values, penalty=2.0):
    """A[i,j]: thiệt hại phòng thủ; B[i,j]: chi phí kẻ tấn công (âm = lãi)."""
    d = np.asarray(defender_values, dtype=float)
    a = np.asarray(attacker_values, dtype=float)
    if d.ndim != 1 or d.shape != a.shape or d.size < 2:
        raise ValueError("Cần hai vector giá trị cùng độ dài (>= 2).")
    k = d.size
    covered = np.eye(k, dtype=bool)
    A = np.where(covered, 0.0, np.tile(d, (k, 1)))
    B = np.where(covered, float(penalty), np.tile(-a, (k, 1)))
    return A, B


def compare(defender_values=DEFENDER_VALUES, attacker_values=ATTACKER_VALUES,
            penalty=2.0, tol=1e-7):
    """So sánh mô hình tổng bằng 0 (LP) với tổng khác 0 (LCP)."""
    A, B = security_game(defender_values, attacker_values, penalty)
    lp = solve_matrix_game(A)
    nash = [
        {"x": x, "y": y, "defender_cost": float(y @ A @ x),
         "attacker_cost": float(y @ B @ x)}
        for x, y in support_enumeration(A, B)
    ]
    # Phòng thủ dùng chiến lược minimax nhưng kẻ tấn công tối ưu theo B
    attacker = B.T @ lp.y_star
    best = np.flatnonzero(attacker <= attacker.min() + tol)
    naive = float((A.T @ lp.y_star)[best].max())
    return {"A": A, "B": B, "lp": lp, "nash": nash, "naive_cost": naive}


def main():
    np.set_printoptions(precision=4, suppress=True)
    result = compare()
    lp = result["lp"]
    print("A =\n", result["A"], "\nB =\n", result["B"])
    print(f"LP (B=-A): y={lp.y_star} x={lp.x_star} v={lp.value:.4f}")
    for r in result["nash"]:
        print(f"LCP      : y={r['y']} x={r['x']} "
              f"chi phí thủ={r['defender_cost']:.4f} công={r['attacker_cost']:.4f}")
    print(f"Dùng y của LP khi đối thủ theo B: chi phí thủ={result['naive_cost']:.4f}")


if __name__ == "__main__":
    main()
