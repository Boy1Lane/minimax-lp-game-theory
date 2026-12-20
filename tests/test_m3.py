"""Acceptance tests for TV3 — sign, reduction, LP, sensitivity and interactive bot."""

from fractions import Fraction
import numpy as np
import pytest

from src.core import verify_minimax_solution
from src.m3_kuhn_poker import (
    DEALS, PokerRound, behavioral_probabilities, build_poker_matrix, compare_forms,
    deal_payoffs, equilibrium_family, line_probabilities, play_pure_deal,
    pure_strategies, reduction_certificates, sensitivity, solve_poker, start_round,
    terminal_result, textbook_equilibrium,
)


def test_strategy_counts_and_order():
    for stage, shape in enumerate([(27,64),(12,8),(8,4)]):
        rows, cols = pure_strategies(stage)
        assert (len(rows), len(cols)) == shape
        assert len(set(rows)) == shape[0] and len(set(cols)) == shape[1]
    assert pure_strategies()[0][0] == (1,1,2)
    assert pure_strategies()[1][-1] == (3,2,4)


@pytest.mark.parametrize("history,payment", [
    (("pass","pass"),-2), (("pass","bet","pass"),2),
    (("pass","bet","bet"),-3), (("bet","pass"),-2), (("bet","bet"),-3),
])
def test_terminal_histories(history, payment):
    assert terminal_result(3,1,history,2,1).payment == payment


def test_textbook_deal_table_and_reduced_matrix():
    np.testing.assert_array_equal(deal_payoffs((3,1,2),(3,2,4)), [2,2,1,1,-2,-1])
    assert deal_payoffs((3,1,2),(3,2,4)).mean() == .5
    expected = np.array([[0,0,1,1],[0,-1,2,1],[1,1,-1,-1],[1,0,0,-1],
                         [-1,2,0,3],[-1,1,1,3],[0,3,-2,1],[0,2,-1,1]]) / 6
    np.testing.assert_allclose(build_poker_matrix(), expected, atol=1e-12)


@pytest.mark.parametrize("ante,bet", [(1,.1),(2,1),(1,1),(1,1.5),(1,2),(1,5)])
def test_reduction_and_full_verification(ante,bet):
    c = compare_forms(ante,bet)
    assert c["full_matrix"].shape == (27,64)
    assert c["reduced_matrix"].shape == (8,4)
    assert c["value_gap"] < 1e-9
    assert c["full_check"]["is_valid"] and c["reduced_check"]["is_valid"] and c["lifted_check"]["is_valid"]
    certificates = reduction_certificates(ante,bet)
    assert len(certificates) == 27+64-8-4
    assert all(c["replacement"] is not None for c in certificates)


def test_textbook_and_exercise_values():
    textbook = textbook_equilibrium()
    matrix = build_poker_matrix()
    assert verify_minimax_solution(matrix,textbook.x_star,textbook.y_star,1/18)["is_valid"]
    assert solve_poker().value == pytest.approx(1/18)
    p = line_probabilities(textbook.y_star,"A")
    np.testing.assert_allclose(p, [[5/6,0,1/6],[1/2,1/2,0],[0,1/2,1/2]])
    ex = solve_poker(2,1)
    assert ex.value == pytest.approx(1/30)
    np.testing.assert_allclose(behavioral_probabilities(ex.x_star,"B")["bet_after_check"],[1/5,0,1])
    np.testing.assert_allclose(behavioral_probabilities(ex.y_star,"A")["open_bet"],[1/5,0,1])


@pytest.mark.parametrize("alpha", [0,1/24,1/6,1/3])
def test_family(alpha):
    sol = equilibrium_family(alpha)
    assert sol.value == pytest.approx(1/18)
    assert verify_minimax_solution(build_poker_matrix(),sol.x_star,sol.y_star,sol.value)["is_valid"]
    assert behavioral_probabilities(sol.y_star,"A")["open_bet"][0] == pytest.approx(alpha)


@pytest.mark.parametrize("r,alpha", [(0.1,0.1/2.1),(.5,.2),(1.5,0),(2,0)])
def test_general_analytical(r, alpha):
    sol = equilibrium_family(alpha,1,r)
    assert verify_minimax_solution(build_poker_matrix(1,r),sol.x_star,sol.y_star,sol.value)["is_valid"]


def test_sensitivity_ranges_and_values():
    points = sensitivity([.1,.5,1,1.5,2,5])
    for p in points:
        r = p.ratio
        expected = (r*r/(6*(2+r)) if r<=1 else r*(2-r)/(6*(2+r)) if r<=2 else 0)
        assert p.value_per_ante == pytest.approx(expected)
        assert p.row_bluff_min-1e-8 <= p.row_bluff <= p.row_bluff_max+1e-8
        assert p.col_bluff_min-1e-8 <= p.col_bluff <= p.col_bluff_max+1e-8
    assert points[2].row_bluff_min == pytest.approx(0)
    assert points[2].row_bluff_max == pytest.approx(1/3)
    assert points[4].col_bluff_min == pytest.approx(0)
    assert points[4].col_bluff_max == pytest.approx(1/2)


def test_invalid_parameters_and_illegal_actions():
    for ante, bet in [(0,1),(1,-1),(float("nan"),1),(1,float("inf"))]:
        with pytest.raises(ValueError):
            build_poker_matrix(ante,bet)
    with pytest.raises(ValueError):
        terminal_result(1,1,("bet","bet"))
    with pytest.raises(ValueError):
        terminal_result(1,2,("pass","bet"))
    with pytest.raises(ValueError):
        equilibrium_family(.1,2,1)


@pytest.mark.parametrize("human", ["A","B"])
def test_bot_contingent_plan_and_sign(human):
    rng = np.random.default_rng(42)
    sol = solve_poker()
    for _ in range(50):
        round_ = start_round(sol,1,1,human,rng)
        assert round_.cards in DEALS
        while round_.result is None:
            assert round_.turn == human
            round_.human_action("bet" if rng.random() < .5 else "pass")
        assert len(round_.history) in (2,3)
        assert round_.human_profit == (round_.result.payment if human == "B" else -round_.result.payment)
        with pytest.raises(ValueError):
            round_.human_action("bet")


def test_bot_behavior_does_not_use_human_card():
    # Same private bot card and pure plan => same action even if human card changes.
    for a in (2,3):
        round_ = PokerRound("A", (a,1), (3,1,4),1,1)
        round_.human_action("pass")
        assert round_.history == ("pass","bet")
        assert round_.turn == "A"


def test_streamlit_arena_smoke():
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "demo/pages/3_Kuhn_Poker_Arena.py"
    app = AppTest.from_file(str(path),default_timeout=30).run()
    assert not app.exception
    next(b for b in app.button if b.label=="Chia bài mới").click().run()
    assert not app.exception
    for _ in range(2):
        actions = [b for b in app.button if b.label in ("Check","Tố","Theo tố","Bỏ bài")]
        if not actions:
            break
        actions[0].click().run()
        assert not app.exception
    assert app.session_state["m3_records"]
    app.radio[0].set_value("B").run()
    assert not app.exception
