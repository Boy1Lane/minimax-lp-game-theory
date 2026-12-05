"""Kiểm thử Shared Contract (`src.core`) đối chiếu các kết quả chuẩn trong Vanderbei Ch. 11."""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core import (
    is_stochastic_vector,
    list_solvers,
    solve_matrix_game,
    verify_minimax_solution,
)


def test_scipy_solver_registered() -> None:
    """Bộ giải mặc định `scipy` phải được đăng ký sẵn từ Ngày 0."""
    assert "scipy" in list_solvers()


def test_is_stochastic_vector() -> None:
    """Kiểm tra điều kiện vector xác suất hợp lệ và không hợp lệ."""
    assert is_stochastic_vector([0.2, 0.3, 0.5])
    assert not is_stochastic_vector([0.5, 0.6])
    assert not is_stochastic_vector([-0.1, 1.1])
    assert not is_stochastic_vector([])


def test_standard_paper_scissors_rock() -> None:
    """Oẳn Tù Tì đối xứng: v* = 0, x* = y* = [1/3, 1/3, 1/3] (Vanderbei, tr. 152)."""
    A = np.array(
        [
            [0.0, 1.0, -1.0],
            [-1.0, 0.0, 1.0],
            [1.0, -1.0, 0.0],
        ]
    )
    sol = solve_matrix_game(A, method="scipy")
    expected = np.full(3, 1.0 / 3.0)

    assert sol.value == pytest.approx(0.0, abs=1e-7)
    assert np.allclose(sol.x_star, expected, atol=1e-7)
    assert np.allclose(sol.y_star, expected, atol=1e-7)
    assert verify_minimax_solution(A, sol.x_star, sol.y_star, sol.value)["is_valid"]


def test_altered_paper_scissors_rock() -> None:
    """Altered PSR (Vanderbei, tr. 152 & 157): x*=[40,36,26]/102, y*=[62,27,13]/102, v*=-16/102."""
    A = np.array(
        [
            [0.0, 1.0, -2.0],
            [-3.0, 0.0, 4.0],
            [5.0, -6.0, 0.0],
        ]
    )
    sol = solve_matrix_game(A, method="scipy")
    expected_x = np.array([40.0, 36.0, 26.0]) / 102.0
    expected_y = np.array([62.0, 27.0, 13.0]) / 102.0

    assert sol.value == pytest.approx(-16.0 / 102.0, abs=1e-7)
    assert np.allclose(sol.x_star, expected_x, atol=1e-7)
    assert np.allclose(sol.y_star, expected_y, atol=1e-7)
    assert verify_minimax_solution(A, sol.x_star, sol.y_star, sol.value)["is_valid"]


def test_kuhn_simplified_poker_reduced_matrix() -> None:
    """Kuhn Simplified Poker ma trận rút gọn 8x4 (Vanderbei, tr. 160): v* = 1/18."""
    A = (
        np.array(
            [
                [0, 0, 1, 1],
                [0, -1, 2, 1],
                [1, 1, -1, -1],
                [1, 0, 0, -1],
                [-1, 2, 0, 3],
                [-1, 1, 1, 3],
                [0, 3, -2, 1],
                [0, 2, -1, 1],
            ],
            dtype=float,
        )
        / 6.0
    )
    sol = solve_matrix_game(A, method="scipy")

    assert sol.value == pytest.approx(1.0 / 18.0, abs=1e-7)
    assert verify_minimax_solution(A, sol.x_star, sol.y_star, sol.value)["is_valid"]
