"""Unit tests cho TV4 (`src/m4_classic_games/`): Ex 11.1, 11.2, 11.8, 11.9 & Monte Carlo."""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core import verify_minimax_solution
from src.m4_classic_games import (
    analytical_heads_tails,
    analytical_matching_coins,
    analytical_morra_family,
    analytical_number_game,
    benchmark_number_game_scalability,
    build_heads_tails_matrices,
    build_matching_coins_matrix,
    build_morra_matrix,
    build_number_game_matrix,
    deviation_payoff_curve,
    evaluate_morra_mix,
    find_dominated_rows_peek,
    simulate_matrix_game,
    solve_heads_tails,
    solve_matching_coins,
    solve_morra,
    solve_number_game,
)


# ---------------------------------------------------------------------------
# Bài tập 11.1: Matching Coins (Nickel / Dime & tổng quát a, b)
# ---------------------------------------------------------------------------


def test_matching_coins_nickel_dime() -> None:
    """Nickel/Dime (a=5, b=10): y* = [2/3, 1/3], x* = [1/2, 1/2], v* = 0."""
    res = solve_matching_coins(a=5.0, b=10.0)
    sol = res["solution"]

    assert res["verification"]["is_valid"]
    assert sol.value == pytest.approx(0.0, abs=1e-7)
    assert np.allclose(sol.y_star, [2.0 / 3.0, 1.0 / 3.0], atol=1e-6)
    assert np.allclose(sol.x_star, [0.5, 0.5], atol=1e-6)
    assert not res["is_symmetric"]


@pytest.mark.parametrize("a,b", [(1.0, 3.0), (7.0, 7.0), (2.5, 12.5), (100.0, 25.0)])
def test_matching_coins_general_denominations(a: float, b: float) -> None:
    """Công thức tổng quát (a, b): y* = [b/(a+b), a/(a+b)], x* = [1/2, 1/2], v* = 0."""
    res = solve_matching_coins(a=a, b=b)
    assert res["verification"]["is_valid"]
    assert res["max_x_error"] < 1e-6
    assert res["max_y_error"] < 1e-6
    assert res["value_error"] < 1e-6

    curve = deviation_payoff_curve(a=a, b=b, n_points=201)
    min_idx = int(np.argmin(curve["worst_case_payout"]))
    assert curve["p_grid"][min_idx] == pytest.approx(b / (a + b), abs=0.01)
    assert curve["worst_case_payout"][min_idx] >= -1e-9


def test_matching_coins_invalid_inputs() -> None:
    """Mệnh giá <= 0 hoặc không hữu hạn phải báo ValueError."""
    with pytest.raises(ValueError):
        build_matching_coins_matrix(0.0, 10.0)
    with pytest.raises(ValueError):
        analytical_matching_coins(5.0, -2.0)
    with pytest.raises(ValueError):
        build_matching_coins_matrix(float("nan"), 10.0)


# ---------------------------------------------------------------------------
# Bài tập 11.2: 1-to-N Number Game & Độ thưa tập hỗ trợ
# ---------------------------------------------------------------------------


def test_number_game_small_edge_cases() -> None:
    """N=1 và N=2 là các trường hợp biên đặc biệt."""
    res1 = solve_number_game(1)
    assert res1["verification"]["is_valid"]
    assert res1["support_indices"] == [1]
    assert np.allclose(res1["solution"].x_star, [1.0], atol=1e-7)

    res2 = solve_number_game(2)
    assert res2["verification"]["is_valid"]
    assert res2["support_indices"] == [2]
    assert np.allclose(res2["solution"].x_star, [0.0, 1.0], atol=1e-7)
    assert np.allclose(res2["solution"].y_star, [0.0, 1.0], atol=1e-7)


@pytest.mark.parametrize("n", [3, 10, 50, 100])
def test_number_game_sparse_support_and_complementary_slackness(n: int) -> None:
    """Với mọi N >= 3: nghiệm duy nhất là [1/3, 1/3, 1/3, 0, ...] và v* = 0."""
    A = build_number_game_matrix(n)
    assert np.allclose(A, -A.T)

    res = solve_number_game(n)
    sol = res["solution"]
    assert res["verification"]["is_valid"]
    assert sol.value == pytest.approx(0.0, abs=1e-7)
    assert res["support_indices"] == [1, 2, 3]
    assert res["support_size"] == 3
    assert res["sparsity_ratio"] == pytest.approx(1.0 - 3.0 / n, abs=1e-9)
    assert res["max_strategy_error"] < 1e-6

    # Kiểm chứng điều kiện bù yếu trên A^T y*: =0 với j=1,2,3; -1/3 với j=4; -1 với j>=5
    dual_resp = res["dual_response_AT_y"]
    assert np.allclose(dual_resp[:3], 0.0, atol=1e-6)
    if n >= 4:
        assert dual_resp[3] == pytest.approx(-1.0 / 3.0, abs=1e-6)
    if n >= 5:
        assert np.allclose(dual_resp[4:], -1.0, atol=1e-6)


def test_number_game_scalability_and_validation() -> None:
    """Kiểm tra benchmark độ mở rộng và bắt lỗi N < 1."""
    records = benchmark_number_game_scalability(sizes=[5, 10, 25])
    assert len(records) == 3
    assert all(r["is_valid"] and r["support_size"] == 3 for r in records)

    with pytest.raises(ValueError):
        build_number_game_matrix(0)
    with pytest.raises(ValueError):
        analytical_number_game(-5)


# ---------------------------------------------------------------------------
# Bài tập 11.8: The Game of Morra
# ---------------------------------------------------------------------------


def test_morra_matrix_and_optimal_segment() -> None:
    """Morra 4x4 phản đối xứng, v* = 0 và mọi p in [4/7, 3/5] đều tối ưu."""
    A = build_morra_matrix()
    expected_A = np.array(
        [
            [0.0, -2.0, 3.0, 0.0],
            [2.0, 0.0, 0.0, -3.0],
            [-3.0, 0.0, 0.0, 4.0],
            [0.0, 3.0, -4.0, 0.0],
        ]
    )
    assert np.allclose(A, expected_A)
    assert np.allclose(A, -A.T)

    res = solve_morra()
    sol = res["solution"]
    assert res["verification"]["is_valid"]
    assert sol.value == pytest.approx(0.0, abs=1e-7)
    assert res["in_optimal_segment"]

    family = analytical_morra_family()
    for candidate in (family["vertex_low"], family["vertex_high"], family["midpoint"]):
        check = verify_minimax_solution(A, candidate, candidate, 0.0)
        assert check["is_valid"]

    # Điểm ngoài đoạn [4/7, 3/5] cho mức thua tối đa > 0
    assert evaluate_morra_mix(4.0 / 7.0)["is_minimax_optimal"]
    assert evaluate_morra_mix(0.585)["is_minimax_optimal"]
    assert evaluate_morra_mix(3.0 / 5.0)["is_minimax_optimal"]

    low_out = evaluate_morra_mix(0.5)
    high_out = evaluate_morra_mix(0.7)
    assert not low_out["is_minimax_optimal"] and low_out["worst_case_payout"] > 0.0
    assert not high_out["is_minimax_optimal"] and high_out["worst_case_payout"] > 0.0

    with pytest.raises(ValueError):
        evaluate_morra_mix(1.2)


# ---------------------------------------------------------------------------
# Bài tập 11.9: Heads I Win — Tails You Lose
# ---------------------------------------------------------------------------


def test_heads_tails_textbook_and_dominance() -> None:
    """Ex 11.9 chuẩn (W=2, F=1): khử hàng (F,S), (F,F); y*=[1/3,2/3], x*=[2/3,1/3], v*=-1/3."""
    A_full, A_red = build_heads_tails_matrices(win_stake=2.0, fold_penalty=1.0)
    assert np.allclose(
        A_full,
        [
            [0.0, -1.0],
            [-0.5, 0.0],
            [1.5, 0.0],
            [1.0, 1.0],
        ],
    )
    assert np.allclose(A_red, [[0.0, -1.0], [-0.5, 0.0]])
    assert find_dominated_rows_peek(A_full) == [2, 3]

    res = solve_heads_tails(win_stake=2.0, fold_penalty=1.0)
    assert res["verification_full"]["is_valid"]
    assert res["verification_reduced"]["is_valid"]
    assert res["full_vs_reduced_value_diff"] < 1e-7
    assert res["solution_reduced"].value == pytest.approx(-1.0 / 3.0, abs=1e-7)
    assert np.allclose(res["solution_reduced"].y_star, [1.0 / 3.0, 2.0 / 3.0], atol=1e-6)
    assert np.allclose(res["solution_reduced"].x_star, [2.0 / 3.0, 1.0 / 3.0], atol=1e-6)
    assert res["information_value"] == pytest.approx(1.0 / 3.0, abs=1e-7)


def test_heads_tails_parametric_and_degenerate_regimes() -> None:
    """Kiểm chứng miền W > F (bluffing) và miền suy biến W <= F (yên ngựa thuần v*=0)."""
    res_high = solve_heads_tails(win_stake=5.0, fold_penalty=1.0)
    assert res_high["verification_reduced"]["is_valid"]
    assert res_high["max_x_error"] < 1e-6
    assert res_high["max_y_error"] < 1e-6
    assert res_high["solution_reduced"].value == pytest.approx(-2.0 / 3.0, abs=1e-7)

    res_low = solve_heads_tails(win_stake=1.0, fold_penalty=2.0)
    assert res_low["verification_reduced"]["is_valid"]
    assert res_low["solution_reduced"].value == pytest.approx(0.0, abs=1e-7)
    assert np.allclose(res_low["solution_reduced"].y_star, [1.0, 0.0], atol=1e-6)
    assert np.allclose(res_low["solution_reduced"].x_star, [1.0, 0.0], atol=1e-6)

    with pytest.raises(ValueError):
        analytical_heads_tails(0.0, 1.0)


# ---------------------------------------------------------------------------
# Kiểm chứng Monte Carlo 10.000 ván cho cả 4 trò chơi
# ---------------------------------------------------------------------------


def test_monte_carlo_validation_all_four_games() -> None:
    """Trung bình thực nghiệm 10.000 ván nằm trong 3.5 * std_error quanh v*."""
    mc = solve_matching_coins(5.0, 10.0)
    ng = solve_number_game(20)
    mr = solve_morra()
    ht = solve_heads_tails(2.0, 1.0)

    cases = [
        (mc["payoff_matrix"], mc["x_star"], mc["y_star"], 0.0),
        (ng["payoff_matrix"], ng["solution"].x_star, ng["solution"].y_star, 0.0),
        (mr["payoff_matrix"], mr["solution"].x_star, mr["solution"].y_star, 0.0),
        (ht["payoff_reduced"], ht["x_star"], ht["y_reduced"], -1.0 / 3.0),
    ]
    for A, x_star, y_star, expected_v in cases:
        sim = simulate_matrix_game(A, x_star, y_star, n_rounds=10_000, seed=2026)
        assert sim["trace_rounds"][-1] == 10_000
        assert sim["trace_running_mean"][-1] == pytest.approx(sim["mean_payoff"], abs=1e-12)
        assert abs(sim["mean_payoff"] - expected_v) <= 3.5 * max(sim["std_error"], 1e-4)
