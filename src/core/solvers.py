"""Registry quản lý bộ giải và bộ giải mặc định dùng SciPy HiGHS (Day-0 Stub)."""

from typing import Any

from .interface import GameSolution, SolverProtocol

_SOLVER_REGISTRY: dict[str, SolverProtocol] = {}


def register_solver(name: str, solver: SolverProtocol) -> None:
    """Đăng ký một bộ giải mới vào hệ thống theo tên duy nhất."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Tên solver không được để trống.")
    _SOLVER_REGISTRY[key] = solver


def list_solvers() -> list[str]:
    """Liệt kê tên các bộ giải hiện có trong registry."""
    return sorted(_SOLVER_REGISTRY.keys())


def solve_matrix_game(
    payoff_matrix: Any,
    method: str = "scipy",
    **kwargs: Any,
) -> GameSolution:
    """Giải trò chơi ma trận A theo phương pháp được chỉ định.

    Mặc định dùng `method="scipy"` để TV1, TV3, TV4, TV5 chạy độc lập từ Ngày 0.
    Khi TV2 đăng ký `"vanderbei_simplex"`, chỉ cần đổi tham số `method`.
    """
    key = method.strip().lower()
    if key not in _SOLVER_REGISTRY:
        available = ", ".join(list_solvers()) or "<trống>"
        raise KeyError(
            f"Không tìm thấy solver '{method}'. Các solver khả dụng: {available}."
        )
    return _SOLVER_REGISTRY[key](payoff_matrix, **kwargs)


def _solve_scipy(payoff_matrix: Any, **kwargs: Any) -> GameSolution:
    """Giải LP gốc (11.3) và LP đối ngẫu (11.4) bằng SciPy HiGHS."""
    import numpy as np
    from scipy.optimize import linprog

    tol = float(kwargs.get("tol", 1e-6))
    A = np.asarray(payoff_matrix, dtype=float)
    if A.ndim != 2:
        raise ValueError(f"Ma trận trả thưởng phải có 2 chiều, nhận được {A.ndim}D.")
    m, n = A.shape
    if m == 0 or n == 0:
        raise ValueError("Ma trận trả thưởng không được rỗng.")
    if not np.all(np.isfinite(A)):
        raise ValueError("Ma trận trả thưởng chứa giá trị NaN hoặc vô cực.")

    # LP gốc (Vanderbei Eq. 11.3 — Column player tối đa hóa v):
    # Biến z = [x_1, ..., x_n, v]^T; min -v s.t. -A x + v e_m <= 0, e_n^T x = 1, x >= 0
    c_primal = np.zeros(n + 1, dtype=float)
    c_primal[-1] = -1.0
    A_ub_primal = np.hstack([-A, np.ones((m, 1), dtype=float)])
    b_ub_primal = np.zeros(m, dtype=float)
    A_eq_primal = np.hstack([np.ones((1, n), dtype=float), np.zeros((1, 1), dtype=float)])
    b_eq_primal = np.array([1.0], dtype=float)
    bounds_primal = [(0.0, None)] * n + [(None, None)]

    res_primal = linprog(
        c=c_primal,
        A_ub=A_ub_primal,
        b_ub=b_ub_primal,
        A_eq=A_eq_primal,
        b_eq=b_eq_primal,
        bounds=bounds_primal,
        method="highs",
    )
    if not res_primal.success:
        raise RuntimeError(f"Giải LP gốc (11.3) thất bại: {res_primal.message}")

    # LP đối ngẫu (Vanderbei Eq. 11.4 — Row player tối thiểu hóa u):
    # Biến w = [y_1, ..., y_m, u]^T; min +u s.t. A^T y - u e_n <= 0, e_m^T y = 1, y >= 0
    c_dual = np.zeros(m + 1, dtype=float)
    c_dual[-1] = 1.0
    A_ub_dual = np.hstack([A.T, -np.ones((n, 1), dtype=float)])
    b_ub_dual = np.zeros(n, dtype=float)
    A_eq_dual = np.hstack([np.ones((1, m), dtype=float), np.zeros((1, 1), dtype=float)])
    b_eq_dual = np.array([1.0], dtype=float)
    bounds_dual = [(0.0, None)] * m + [(None, None)]

    res_dual = linprog(
        c=c_dual,
        A_ub=A_ub_dual,
        b_ub=b_ub_dual,
        A_eq=A_eq_dual,
        b_eq=b_eq_dual,
        bounds=bounds_dual,
        method="highs",
    )
    if not res_dual.success:
        raise RuntimeError(f"Giải LP đối ngẫu (11.4) thất bại: {res_dual.message}")

    v_star = float(res_primal.x[-1])
    u_star = float(res_dual.x[-1])
    duality_gap = abs(v_star - u_star)
    if duality_gap > tol:
        raise RuntimeError(
            f"Khoảng cách đối ngẫu vượt ngưỡng ({duality_gap:.3e} > {tol:.3e})."
        )

    x_star = np.clip(res_primal.x[:n], 0.0, None)
    y_star = np.clip(res_dual.x[:m], 0.0, None)
    x_sum = float(x_star.sum())
    y_sum = float(y_star.sum())
    if x_sum <= 0.0 or y_sum <= 0.0:
        raise RuntimeError("Vector chiến lược thu được có tổng bằng 0.")
    x_star = x_star / x_sum
    y_star = y_star / y_sum

    nit_primal = int(getattr(res_primal, "nit", 0) or 0)
    nit_dual = int(getattr(res_dual, "nit", 0) or 0)

    return GameSolution(
        x_star=x_star,
        y_star=y_star,
        value=0.5 * (v_star + u_star),
        solver_name="scipy",
        iterations=nit_primal,
        metadata={
            "v_primal": v_star,
            "u_dual": u_star,
            "duality_gap": duality_gap,
            "dual_iterations": nit_dual,
        },
    )


register_solver("scipy", _solve_scipy)


def _solve_vanderbei_simplex_lazy(payoff_matrix: Any, **kwargs: Any) -> GameSolution:
    """Giải trò chơi ma trận bằng Vanderbei Simplex Dictionary phân số chính xác (TV2)."""
    from src.m2_simplex_dominance.simplex_solver import solve_vanderbei_simplex

    return solve_vanderbei_simplex(payoff_matrix, **kwargs)


register_solver("vanderbei_simplex", _solve_vanderbei_simplex_lazy)
