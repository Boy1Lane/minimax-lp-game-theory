"""Module TV4 (nhánh tv4/classic-games-benchmarks): 4 Trò chơi cổ điển & Độ thưa."""

from .heads_tails_peek import (
    COL_STRATEGIES,
    ROW_STRATEGIES_FULL,
    ROW_STRATEGIES_REDUCED,
    analytical_heads_tails,
    build_heads_tails_matrices,
    find_dominated_rows_peek,
    solve_heads_tails,
)
from .matching_coins import (
    analytical_matching_coins,
    build_matching_coins_matrix,
    deviation_payoff_curve,
    solve_matching_coins,
)
from .morra import (
    MORRA_STRATEGIES,
    MORRA_TUPLES,
    analytical_morra_family,
    build_morra_matrix,
    evaluate_morra_mix,
    solve_morra,
)
from .number_game import (
    analytical_number_game,
    benchmark_number_game_scalability,
    build_number_game_matrix,
    solve_number_game,
)
from .simulation import simulate_matrix_game

__all__ = [
    "build_matching_coins_matrix",
    "analytical_matching_coins",
    "solve_matching_coins",
    "deviation_payoff_curve",
    "build_number_game_matrix",
    "analytical_number_game",
    "solve_number_game",
    "benchmark_number_game_scalability",
    "MORRA_TUPLES",
    "MORRA_STRATEGIES",
    "build_morra_matrix",
    "analytical_morra_family",
    "evaluate_morra_mix",
    "solve_morra",
    "ROW_STRATEGIES_FULL",
    "ROW_STRATEGIES_REDUCED",
    "COL_STRATEGIES",
    "build_heads_tails_matrices",
    "find_dominated_rows_peek",
    "analytical_heads_tails",
    "solve_heads_tails",
    "simulate_matrix_game",
]
