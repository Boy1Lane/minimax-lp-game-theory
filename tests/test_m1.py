"""Tests for the TV1 LP, pure saddle, simplex geometry, and Monte Carlo helpers."""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core import solve_matrix_game, verify_minimax_solution
from src.m1_theory_viz import (
    ALTERED_PSR,
    build_lp_formulations,
    entry_fee_summary,
    find_pure_saddle_points,
    is_skew_symmetric,
    lower_envelope_2column,
    plot_simplex_envelope,
    simulate_altered_psr,
    simplex_envelope_grid,
)


def test_lp_formulations_use_column_maximizer_and_row_minimizer() -> None:
    result = build_lp_formulations([[1, -2], [3, 4], [0, 5]])

    assert result["shape"] == (3, 2)
    assert result["column_player_role"] == "maximizer"
    assert result["row_player_role"] == "minimizer"
    assert "max" in result["column_player_lp"]
    assert "Ax\\ge v e_m" in result["column_player_lp"]
    assert "min" in result["row_player_lp"]
    assert "A^T y\\le u e_n" in result["row_player_lp"]
    assert r"\begin{bmatrix}" in result["matrix_latex"]


def test_pure_saddle_point_and_no_saddle_case() -> None:
    points = find_pure_saddle_points([[2, 3], [1, 4]])
    assert points == [{"row": 0, "column": 1, "value": 3.0}]
    assert find_pure_saddle_points([[1, -1], [-1, 1]]) == []


def test_pure_saddle_points_include_all_ties() -> None:
    assert find_pure_saddle_points([[1, 1], [0, 0]]) == [
        {"row": 1, "column": 0, "value": 0.0},
        {"row": 1, "column": 1, "value": 0.0},
    ]


def test_skew_symmetry_handles_square_and_rectangular_matrices() -> None:
    assert is_skew_symmetric([[0, 2], [-2, 0]])
    assert is_skew_symmetric([[0, 0], [0, 0]])
    assert not is_skew_symmetric([[0, 2], [2, 0]])
    assert not is_skew_symmetric([[0, 1, 2], [-1, 0, 3]])


def test_lower_envelope_on_delta_one() -> None:
    data = lower_envelope_2column([[1, -1], [-1, 1]], n_points=101)
    assert data["p_column_1"][0] == pytest.approx(0.0)
    assert data["p_column_1"][-1] == pytest.approx(1.0)
    assert data["best_probability"] == pytest.approx(0.5)
    assert data["best_value_on_grid"] == pytest.approx(0.0)
    assert data["row_payoffs"].shape == (101, 2)


def test_lower_envelope_approximates_optimum_between_grid_points() -> None:
    n_points = 100
    data = lower_envelope_2column([[1, -1], [-1, 1]], n_points=n_points)

    assert data["best_probability"] == pytest.approx(0.5, abs=1 / (2 * (n_points - 1)))
    assert data["best_value_on_grid"] == pytest.approx(-1 / (n_points - 1))


def test_simplex_grid_is_on_delta_two_and_matches_payoff_definition() -> None:
    data = simplex_envelope_grid(ALTERED_PSR, resolution=12)
    strategies = data["strategies"]

    assert np.allclose(strategies.sum(axis=1), 1.0)
    assert np.all(strategies >= 0.0)
    assert data["lower_envelope"].shape == (len(strategies),)
    for x, payoff in zip(strategies, data["lower_envelope"]):
        assert payoff == pytest.approx(float(np.min(ALTERED_PSR @ x)))


def test_geometry_plot_supports_two_and_three_columns() -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    for matrix in ([[1, -1], [-1, 1]], ALTERED_PSR):
        fig = plot_simplex_envelope(matrix, resolution=12)
        assert fig.axes
        plt.close(fig)
    with pytest.raises(ValueError):
        plot_simplex_envelope(np.ones((2, 4)))


def test_altered_psr_reference_solution_and_minimax_certificate() -> None:
    expected_x = np.array([40, 36, 26], dtype=float) / 102
    expected_y = np.array([62, 27, 13], dtype=float) / 102
    solution = solve_matrix_game(ALTERED_PSR)

    assert np.allclose(solution.x_star, expected_x, atol=1e-7)
    assert np.allclose(solution.y_star, expected_y, atol=1e-7)
    assert solution.value == pytest.approx(-16 / 102, abs=1e-7)
    assert verify_minimax_solution(
        ALTERED_PSR, solution.x_star, solution.y_star, solution.value
    )["is_valid"]


def test_monte_carlo_converges_to_altered_psr_value_and_entry_fee() -> None:
    result = simulate_altered_psr(rounds=200_000, seed=1234)
    target = -16 / 102
    assert result["sample_mean"] == pytest.approx(target, abs=0.035)
    assert result["theoretical_value"] == pytest.approx(target, abs=1e-7)
    assert len(result["cumulative_mean"]) == 200_000

    fees = entry_fee_summary(target)
    assert fees["row_expected_net"] == pytest.approx(16 / 102)
    assert fees["column_expected_net"] == pytest.approx(-16 / 102)
    assert fees["row_break_even_fee"] == pytest.approx(16 / 102)
    assert fees["column_break_even_fee"] == 0.0


def test_batched_monte_carlo_uses_all_rounds_and_is_reproducible() -> None:
    kwargs = {
        "rounds": 200_000,
        "seed": 1234,
        "trace_points": 1_500,
        "include_payouts": False,
    }
    result = simulate_altered_psr(**kwargs)
    repeated = simulate_altered_psr(**kwargs)

    assert result["payouts"] is None
    assert len(result["cumulative_mean"]) == 1_500
    assert result["sample_mean"] == pytest.approx(-16 / 102, abs=0.035)
    assert result["sample_mean"] == pytest.approx(result["cumulative_mean"][-1])
    np.testing.assert_array_equal(result["cumulative_mean"], repeated["cumulative_mean"])


@pytest.mark.parametrize("function", [find_pure_saddle_points, is_skew_symmetric])
@pytest.mark.parametrize("tol", [-1.0, np.nan, np.inf])
def test_tolerance_must_be_finite_and_non_negative(function, tol: float) -> None:
    with pytest.raises(ValueError, match="tol must be a finite non-negative number"):
        function([[0, 1], [-1, 0]], tol=tol)


@pytest.mark.parametrize(
    "matrix",
    [[], [[1], [np.nan]], [[1, 2], [3, np.inf]]],
)
def test_invalid_matrices_are_rejected(matrix: list[list[float]]) -> None:
    with pytest.raises(ValueError):
        build_lp_formulations(matrix)


def test_helpers_reject_wrong_dimensions_and_bad_sizes() -> None:
    with pytest.raises(ValueError):
        lower_envelope_2column([[1, 2, 3]])
    with pytest.raises(ValueError):
        simplex_envelope_grid([[1, 2]])
    with pytest.raises(ValueError):
        simulate_altered_psr(rounds=0)
