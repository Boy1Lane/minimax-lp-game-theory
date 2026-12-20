"""State machine for an educational human-vs-minimax simulation (no real stakes)."""

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from src.core import GameSolution
from .poker import (
    Action, COL_LINES, DEALS, ROW_LINES, Strategy, Terminal, pure_strategies,
    terminal_result, validate_stakes,
)


@dataclass
class PokerRound:
    human: Literal["A", "B"]
    cards: tuple[int, int]
    bot_plan: Strategy
    ante: float
    bet: float
    history: tuple[Action, ...] = field(default_factory=tuple)
    result: Terminal | None = None
    xray_seen: bool = False

    @property
    def turn(self) -> Literal["A", "B"] | None:
        if self.result is not None:
            return None
        return "B" if len(self.history) == 1 else "A"

    @property
    def human_card(self) -> int:
        return self.cards[int(self.human == "B")]

    @property
    def bot_card(self) -> int:
        return self.cards[int(self.human == "A")]

    @property
    def human_profit(self) -> float | None:
        if self.result is None:
            return None
        return self.result.payment if self.human == "B" else -self.result.payment

    def _act(self, action: Action) -> None:
        if self.turn is None or action not in ("pass", "bet"):
            raise ValueError("Hành động không hợp lệ.")
        self.history += (action,)
        if self.history not in (("pass",), ("bet",), ("pass", "bet")):
            self.result = terminal_result(*self.cards, self.history, self.ante, self.bet)

    def advance_bot(self) -> None:
        while self.turn is not None and self.turn != self.human:
            line = self.bot_plan[self.bot_card - 1]
            if self.turn == "A":
                action = ROW_LINES[line][int(bool(self.history))]
            else:
                action = COL_LINES[line][int(self.history == ("bet",))]
            self._act(action)

    def human_action(self, action: Action) -> None:
        if self.turn != self.human:
            raise ValueError("Chưa đến lượt người chơi.")
        self._act(action)
        self.advance_bot()


def start_round(solution: GameSolution, ante: float, bet: float, human: Literal["A", "B"],
                rng: np.random.Generator | None = None) -> PokerRound:
    """Sample a single private bot plan independently of the uniformly dealt cards.

    The bot never conditions an action on the human's private card. Sampling
    once (rather than at every decision) preserves the mixed-plan correlations.
    """
    a, b = validate_stakes(ante, bet)
    if human not in ("A", "B"):
        raise ValueError("human phải là A hoặc B.")
    rng = np.random.default_rng() if rng is None else rng
    side = int(human == "A")
    plans = pure_strategies()[side]
    probabilities = solution.x_star if side else solution.y_star
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(plans),) or np.min(probabilities) < -1e-8 or not np.isclose(probabilities.sum(), 1):
        raise ValueError("Bot cần nghiệm LP của ma trận rút gọn.")
    probabilities = np.clip(probabilities, 0, None)
    plan = plans[int(rng.choice(len(plans), p=probabilities/probabilities.sum()))]
    cards = DEALS[int(rng.integers(len(DEALS)))]
    round_ = PokerRound(human, cards, plan, a, b)
    round_.advance_bot()
    return round_
