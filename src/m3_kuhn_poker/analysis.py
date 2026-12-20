"""Numerical sensitivity and equilibrium certificates for Kuhn poker."""

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import linprog

from src.core import solve_matrix_game
from .poker import build_poker_matrix, pure_strategies, validate_stakes


@dataclass(frozen=True)
class SensitivityPoint:
    ratio: float
    value_per_ante: float
    row_bluff: float
    col_bluff: float
    row_bluff_min: float
    row_bluff_max: float
    col_bluff_min: float
    col_bluff_max: float


def _range(matrix: np.ndarray, value: float, objective: np.ndarray, player: str) -> tuple[float, float]:
    """Min/max an action probability over the entire optimal-strategy polytope."""
    if player == "A":
        A_ub, b_ub = matrix.T, np.full(matrix.shape[1], value)
    else:
        A_ub, b_ub = -matrix, np.full(matrix.shape[0], -value)
    extrema = []
    for c in (objective, -objective):
        result = linprog(c, A_ub=A_ub, b_ub=b_ub,
                         A_eq=np.ones((1, len(c))), b_eq=[1],
                         bounds=(0, None), method="highs")
        if not result.success:
            raise RuntimeError(f"Không tìm được biên xác suất tối ưu: {result.message}")
        extrema.append(float(np.clip(result.x @ objective, 0, 1)))
    if abs(extrema[0] - extrema[1]) < 1e-9:
        midpoint = sum(extrema) / 2
        return midpoint, midpoint
    return extrema[0], extrema[1]


def sensitivity(ratios: Iterable[float] | None = None) -> list[SensitivityPoint]:
    """Sweep positive bet/ante ratios with ante=1, including equilibrium ranges."""
    if ratios is None:
        ratios = sorted(set(np.linspace(0.1, 5, 99).round(10)) | {0.5, 1.0, 2.0})
    rows, cols = pure_strategies()
    row_obj = np.array([float(s[0] == 3) for s in rows])
    col_obj = np.array([float(s[0] == 3) for s in cols])
    points = []
    for r in ratios:
        _, b = validate_stakes(1, r)
        A = build_poker_matrix(1, b)
        sol = solve_matrix_game(A, method="scipy")
        row_range = _range(A, sol.value, row_obj, "A")
        col_range = _range(A, sol.value, col_obj, "B")
        points.append(SensitivityPoint(
            b, 0.0 if abs(sol.value) < 1e-12 else sol.value, float(sol.y_star @ row_obj), float(sol.x_star @ col_obj),
            *row_range, *col_range,
        ))
    return points


def reduction_certificates(ante: float = 1, bet: float = 1) -> list[dict]:
    """Each deleted pure plan has a surviving weakly better pure plan.

    Rows minimize payment; columns maximize. Check replacements in both rounds
    against all opponent plans present before that round.
    """
    results = []
    for stage in (0, 1):
        matrix = build_poker_matrix(ante, bet, stage=stage)
        prev = pure_strategies(stage)
        keep = pure_strategies(stage + 1)
        for idx, side in enumerate(("A", "B")):
            candidates = [prev[idx].index(s) for s in keep[idx]]
            for i, plan in enumerate(prev[idx]):
                if plan in keep[idx]:
                    continue
                vectors = matrix if idx == 0 else -matrix.T
                replacement = next((j for j in candidates if np.all(vectors[j] <= vectors[i] + 1e-10)), None)
                results.append({"round": stage + 1, "player": side, "removed": plan,
                                "replacement": None if replacement is None else prev[idx][replacement]})
    return results
