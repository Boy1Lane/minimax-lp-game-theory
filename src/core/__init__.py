"""Shared Contract (giao diện chuẩn) giữa 5 module của nhóm."""

from .interface import GameSolution, SolverProtocol
from .solvers import list_solvers, register_solver, solve_matrix_game
from .validation import is_stochastic_vector, verify_minimax_solution

__all__ = [
    "GameSolution",
    "SolverProtocol",
    "solve_matrix_game",
    "register_solver",
    "list_solvers",
    "is_stochastic_vector",
    "verify_minimax_solution",
]
