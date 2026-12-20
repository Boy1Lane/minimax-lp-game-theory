"""Kuhn's three-card poker in Vanderbei's sign convention (A pays B).

Player A acts first and minimizes; player B maximizes. Each pure strategy is
a contingent plan indexed by card 1, 2, 3, with the line numbers from §11.4.
All balances are net of the ante, not the total pot.
"""

from dataclasses import dataclass
from itertools import permutations, product
from math import isfinite
from typing import Literal

import numpy as np

from src.core import GameSolution, solve_matrix_game, verify_minimax_solution

Strategy = tuple[int, int, int]
Action = Literal["pass", "bet"]
DEALS = tuple(permutations((1, 2, 3), 2))
ROW_LINES = {1: ("pass", "pass"), 2: ("pass", "bet"), 3: ("bet", None)}
COL_LINES = {
    1: ("pass", "pass"), 2: ("pass", "bet"),
    3: ("bet", "pass"), 4: ("bet", "bet"),
}


def validate_stakes(ante: float, bet: float) -> tuple[float, float]:
    a, b = float(ante), float(bet)
    if not (isfinite(a) and isfinite(b) and a > 0 and b > 0 and isfinite(a + b)):
        raise ValueError("Ante và bet phải hữu hạn và dương.")
    return a, b


def pure_strategies(stage: int = 2) -> tuple[tuple[Strategy, ...], tuple[Strategy, ...]]:
    """stage=0: 27×64; stage=1: 12×8; stage=2: 8×4, lexicographic order."""
    if stage == 0:
        return tuple(product(range(1, 4), repeat=3)), tuple(product(range(1, 5), repeat=3))
    if stage == 1:
        return tuple(product((1, 3), (1, 2, 3), (2, 3))), tuple(product((1, 3), (1, 2, 3, 4), (4,)))
    if stage == 2:
        return tuple(product((1, 3), (1, 2), (2, 3))), tuple(product((1, 3), (1, 2), (4,)))
    raise ValueError("stage phải là 0, 1 hoặc 2.")


@dataclass(frozen=True)
class Terminal:
    history: tuple[Action, ...]
    winner: Literal["A", "B"]
    payment: float  # net A -> B


def terminal_result(card_a: int, card_b: int, history: tuple[Action, ...],
                    ante: float = 1, bet: float = 1) -> Terminal:
    """Resolve one of the five legal terminal histories."""
    a, b = validate_stakes(ante, bet)
    if (card_a, card_b) not in DEALS:
        raise ValueError("Hai lá bài phải khác nhau và thuộc {1, 2, 3}.")
    showdown = ("pass", "pass"), ("pass", "bet", "bet"), ("bet", "bet")
    if history in showdown:
        winner = "A" if card_a > card_b else "B"
        amount = a if history == ("pass", "pass") else a + b
    elif history == ("pass", "bet", "pass"):
        winner, amount = "B", a
    elif history == ("bet", "pass"):
        winner, amount = "A", a
    else:
        raise ValueError("Lịch sử không phải kết thúc hợp lệ.")
    return Terminal(history, winner, amount if winner == "B" else -amount)


def play_pure_deal(row: Strategy, col: Strategy, card_a: int, card_b: int,
                   ante: float = 1, bet: float = 1) -> Terminal:
    """Play one deal with complete pure plans from each participant."""
    if (card_a, card_b) not in DEALS:
        raise ValueError("Cặp bài không hợp lệ.")
    if len(row) != 3 or len(col) != 3 or any(i not in ROW_LINES for i in row) or any(i not in COL_LINES for i in col):
        raise ValueError("Chiến lược thuần không hợp lệ.")
    first, reply = ROW_LINES[row[card_a - 1]]
    response = COL_LINES[col[card_b - 1]][int(first == "bet")]
    history = (first, response)
    if history == ("pass", "bet"):
        history += (reply,)
    return terminal_result(card_a, card_b, history, ante, bet)


def deal_payoffs(row: Strategy, col: Strategy, ante: float = 1, bet: float = 1) -> np.ndarray:
    return np.array([play_pure_deal(row, col, i, j, ante, bet).payment for i, j in DEALS])


def build_poker_matrix(ante: float = 1, bet: float = 1, *, reduced: bool = True,
                       stage: int | None = None) -> np.ndarray:
    """Generate an expected payment matrix by averaging the six ordered deals."""
    a, b = validate_stakes(ante, bet)
    rows, cols = pure_strategies((2 if reduced else 0) if stage is None else stage)
    return np.array([[deal_payoffs(y, x, a, b).mean() for x in cols] for y in rows])


def lift_strategy(weights: np.ndarray, *, player: Literal["A", "B"], stage: int = 2) -> np.ndarray:
    """Embed a reduced mixed plan in the corresponding full strategy space."""
    if player not in ("A", "B"):
        raise ValueError("player phải là A hoặc B.")
    idx = int(player == "B")
    small, full = pure_strategies(stage)[idx], pure_strategies(0)[idx]
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (len(small),):
        raise ValueError("Số xác suất không khớp số chiến lược.")
    result = np.zeros(len(full))
    for p, s in zip(weights, small):
        result[full.index(s)] = p
    return result


def solve_poker(ante: float = 1, bet: float = 1, *, reduced: bool = True) -> GameSolution:
    matrix = build_poker_matrix(ante, bet, reduced=reduced)
    solution = solve_matrix_game(matrix, method="scipy")
    if not verify_minimax_solution(matrix, solution.x_star, solution.y_star, solution.value)["is_valid"]:
        raise RuntimeError("LP không vượt qua kiểm chứng minimax.")
    return solution


def compare_forms(ante: float = 1, bet: float = 1) -> dict:
    """Check equal value and that lifted reduced strategies work in the full game."""
    full = build_poker_matrix(ante, bet, reduced=False)
    reduced = build_poker_matrix(ante, bet)
    s0 = solve_matrix_game(full, method="scipy")
    s2 = solve_matrix_game(reduced, method="scipy")
    check_full = verify_minimax_solution(full, s0.x_star, s0.y_star, s0.value)
    check_reduced = verify_minimax_solution(reduced, s2.x_star, s2.y_star, s2.value)
    check_lifted = verify_minimax_solution(
        full, lift_strategy(s2.x_star, player="B"), lift_strategy(s2.y_star, player="A"), s2.value
    )
    return {"full_matrix": full, "reduced_matrix": reduced, "full": s0, "reduced": s2,
            "full_check": check_full, "reduced_check": check_reduced, "lifted_check": check_lifted,
            "value_gap": abs(s0.value - s2.value)}


def line_probabilities(weights: np.ndarray, player: Literal["A", "B"], stage: int = 2) -> np.ndarray:
    """Marginal probabilities of the textbook line on each card; rows are cards."""
    idx = {"A": 0, "B": 1}[player]
    plans = pure_strategies(stage)[idx]
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (len(plans),) or not np.isfinite(weights).all() or np.min(weights) < -1e-8 or not np.isclose(weights.sum(), 1):
        raise ValueError("Vector xác suất chiến lược không hợp lệ.")
    result = np.zeros((3, 3 + idx))
    for plan, p in zip(plans, weights):
        for card, line in enumerate(plan):
            result[card, line - 1] += p
    return result


def behavioral_probabilities(weights: np.ndarray, player: Literal["A", "B"], stage: int = 2) -> dict:
    """Conditional betting probabilities; unreachable A replies are NaN."""
    p = line_probabilities(weights, player, stage)
    if player == "A":
        checks = p[:, 0] + p[:, 1]
        return {"open_bet": p[:, 2],
                "call_after_check": np.divide(p[:, 1], checks, out=np.full(3, np.nan), where=checks > 1e-12)}
    return {"bet_after_check": p[:, 2] + p[:, 3], "call_after_bet": p[:, 1] + p[:, 3]}


def textbook_equilibrium() -> GameSolution:
    """The particular (non-unique) solution from Vanderbei, in canonical order."""
    y = np.array([1/2, 0, 0, 1/3, 0, 0, 0, 1/6])
    x = np.array([2/3, 0, 0, 1/3])
    return GameSolution(x_star=x, y_star=y, value=1/18, solver_name="textbook")


def independent_plan_mix(line_probs: np.ndarray, player: Literal["A", "B"]) -> np.ndarray:
    """Construct a normal-form mix from independent per-card line probabilities."""
    plans = pure_strategies()[int(player == "B")]
    return np.array([np.prod([line_probs[i, line - 1] for i, line in enumerate(s)]) for s in plans])


def equilibrium_family(alpha: float, ante: float = 1, bet: float = 1) -> GameSolution:
    """Analytical equilibria for 0 < bet/ante <= 2.

    alpha is A's conditional opening-bet frequency on card 1. At equal stakes
    its interval is [0, 1/3]; for smaller bets alpha=t, for larger bets alpha=0.
    The independent mix is realization-equivalent
    to any correlated mix with the same per-card line marginals.
    """
    a, b = validate_stakes(ante, bet)
    t = b / (2*a + b)
    if b > 2*a or not isfinite(alpha) or not 0 <= alpha <= t:
        raise ValueError("Cần 0 < bet/ante <= 2 và 0 <= alpha <= bet/(2*ante+bet).")
    if (b < a and not np.isclose(alpha, t, atol=1e-12, rtol=0)) or (b > a and alpha != 0):
        raise ValueError("Khi bet < ante cần alpha=t; khi bet > ante cần alpha=0.")
    gamma, d = alpha/t, 1 - 2*t
    c = d + alpha
    rows = np.array([[1-alpha, 0, alpha], [1-c, c, 0], [0, 1-gamma, gamma]])
    cols = np.array([[1-t, 0, t, 0], [1-d, d, 0, 0], [0, 0, 0, 1]])
    y, x = independent_plan_mix(rows, "A"), independent_plan_mix(cols, "B")
    value = float(y @ build_poker_matrix(a, b) @ x)
    return GameSolution(x_star=x, y_star=y, value=value, solver_name="analytical-family")
