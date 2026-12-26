"""Unit tests cho TV5: Bimatrix LCP (Ex 11.7)."""

import numpy as np
import pytest

from src.m5_bimatrix_lcp.lcp import (
    build_lcp,
    is_nash,
    lcp_residuals,
    lcp_to_nash,
    nash_to_lcp,
    shift_positive,
)

# Prisoner's Dilemma (số năm tù = chi phí); chỉ số 0: im lặng, 1: khai
PD_A = np.array([[1, 3], [0, 2]])
PD_B = PD_A.T


def test_shift_positive_keeps_equilibrium():
    A, B, _, _ = shift_positive(PD_A, PD_B)
    assert A.min() > 0 and B.min() > 0
    assert is_nash(PD_A, PD_B, [0, 1], [0, 1])
    assert is_nash(A, B, [0, 1], [0, 1])
    assert not is_nash(A, B, [1, 0], [1, 0])


@pytest.mark.parametrize(
    "A, B, x, y",
    [
        (PD_A, PD_B, [0, 1], [0, 1]),
        ([[1, -1], [-1, 1]], [[-1, 1], [1, -1]], [0.5, 0.5], [0.5, 0.5]),
    ],
)
def test_nash_lcp_roundtrip(A, B, x, y):
    Ap, Bp, _, _ = shift_positive(A, B)
    x_lcp, y_lcp = nash_to_lcp(Ap, Bp, x, y)
    assert max(lcp_residuals(Ap, Bp, x_lcp, y_lcp).values()) < 1e-9

    M, q = build_lcp(A, B)
    u = np.concatenate([y_lcp, x_lcp])
    s = q + M @ u
    assert s.min() > -1e-9
    assert abs(u @ s) < 1e-9

    x_back, y_back = lcp_to_nash(x_lcp, y_lcp)
    np.testing.assert_allclose(x_back, x)
    np.testing.assert_allclose(y_back, y)


def test_trivial_solution_rejected():
    with pytest.raises(ValueError):
        lcp_to_nash([0, 0], [0, 0])

# --- Support Enumeration ---
from src.core import solve_matrix_game
from src.m5_bimatrix_lcp.support_enum import support_enumeration

# Chi phí = -payoff
BOS_A = np.array([[-2, 0], [0, -1]])
BOS_B = np.array([[-1, 0], [0, -2]])
CHICKEN_A = np.array([[0, 1], [-1, 10]])
ALTERED_PSR = np.array([[0, 1, -2], [-3, 0, 4], [5, -6, 0]])


@pytest.mark.parametrize(
    "A, B, count",
    [(PD_A, PD_B, 1), (BOS_A, BOS_B, 3), (CHICKEN_A, CHICKEN_A.T, 3)],
)
def test_equilibrium_count(A, B, count):
    equilibria = support_enumeration(A, B)
    assert len(equilibria) == count
    Ap, Bp, _, _ = shift_positive(A, B)
    for x, y in equilibria:
        x_lcp, y_lcp = nash_to_lcp(Ap, Bp, x, y)
        assert max(lcp_residuals(Ap, Bp, x_lcp, y_lcp).values()) < 1e-7


def test_zero_sum_matches_core_lp():
    value = solve_matrix_game(ALTERED_PSR).value
    equilibria = support_enumeration(ALTERED_PSR, -ALTERED_PSR)
    assert equilibria
    for x, y in equilibria:
        assert y @ ALTERED_PSR @ x == pytest.approx(value)
        assert value == pytest.approx(-16 / 102)


# --- Lemke-Howson ---
from src.m5_bimatrix_lcp.lemke_howson import lemke_howson, lemke_howson_all


@pytest.mark.parametrize(
    "A, B",
    [(PD_A, PD_B), (BOS_A, BOS_B), (CHICKEN_A, CHICKEN_A.T),
     (ALTERED_PSR, -ALTERED_PSR), (np.zeros((3, 2)), np.zeros((3, 2)))],
)
def test_lemke_howson_every_label(A, B):
    for k in range(sum(A.shape)):
        x, y, _ = lemke_howson(A, B, k)
        assert is_nash(A, B, x, y, 1e-7)


@pytest.mark.parametrize("seed", range(30))
def test_lemke_howson_random_games(seed):
    rng = np.random.default_rng(seed)
    m, n = rng.integers(2, 7, size=2)
    A = rng.integers(-5, 6, size=(m, n))
    B = rng.integers(-5, 6, size=(m, n))
    for x, y in lemke_howson_all(A, B):
        assert is_nash(A, B, x, y, 1e-7)


# --- Security Game ---
from src.m5_bimatrix_lcp.security import compare, security_game


def test_security_game_shapes_and_costs():
    A, B = security_game([5, 10], [4, 8], penalty=2)
    np.testing.assert_allclose(A, [[0, 10], [5, 0]])
    np.testing.assert_allclose(B, [[2, -8], [-4, 2]])


def test_security_game_equilibria():
    result = compare()
    assert result["nash"]
    for r in result["nash"]:
        assert is_nash(result["A"], result["B"], r["x"], r["y"], 1e-7)


def test_security_game_invalid_input():
    with pytest.raises(ValueError):
        security_game([1, 2], [1, 2, 3])


# --- Streamlit ---
def test_streamlit_page_smoke():
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    page = Path(__file__).parents[1] / "demo/pages/5_Bimatrix_LCP_Security.py"
    app = AppTest.from_file(str(page), default_timeout=30).run()
    assert not app.exception
    for name in ["Battle of the Sexes", "Chicken", "Tự nhập"]:
        app.selectbox[0].select(name).run()
        assert not app.exception
