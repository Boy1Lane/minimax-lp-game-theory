"""Thực nghiệm: cân bằng Nash, phần dư LCP, Price of Anarchy và B = -A."""

import numpy as np

from src.core import solve_matrix_game

from .lcp import lcp_residuals, nash_to_lcp, shift_positive
from .presets import PRESETS
from .support_enum import support_enumeration


def analyze(A, B):
    """Trả về (danh sách cân bằng, chi phí xã hội tối ưu, PoA)."""
    Ap, Bp, _, _ = shift_positive(A, B)
    optimum = float((A + B).min())
    rows = []
    for x, y in support_enumeration(A, B):
        residual = max(lcp_residuals(Ap, Bp, *nash_to_lcp(Ap, Bp, x, y)).values())
        rows.append({"x": x, "y": y, "row_cost": float(y @ A @ x),
                     "col_cost": float(y @ B @ x), "residual": residual})
    worst = max(r["row_cost"] + r["col_cost"] for r in rows)
    poa = worst / optimum if optimum > 0 else float("nan")
    return rows, optimum, poa


def main():
    np.set_printoptions(precision=4, suppress=True)
    for name, game in PRESETS.items():
        rows, optimum, poa = analyze(game["A"], game["B"])
        print(f"\n== {name} | tối ưu xã hội = {optimum:g} | PoA = {poa:.4f}")
        for r in rows:
            print(f"  y={r['y']} x={r['x']} chi phí=({r['row_cost']:.4f}, "
                  f"{r['col_cost']:.4f}) phần dư={r['residual']:.1e}")

    A = np.array([[0, 1, -2], [-3, 0, 4], [5, -6, 0]])
    lp = solve_matrix_game(A)
    x, y = support_enumeration(A, -A)[0]
    print("\n== Kiểm chứng B = -A (Altered PSR)")
    print(f"  LP : v={lp.value:.8f} x={lp.x_star} y={lp.y_star}")
    print(f"  LCP: v={y @ A @ x:.8f} x={x} y={y}")


if __name__ == "__main__":
    main()
