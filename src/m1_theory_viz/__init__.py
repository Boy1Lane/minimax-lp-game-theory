"""Module TV1: nền tảng LP, Minimax và trực quan hóa hình học."""

from .theory import (
    ALTERED_PSR,
    build_lp_formulations,
    entry_fee_summary,
    find_pure_saddle_points,
    interactive_simplex_surface,
    is_skew_symmetric,
    lower_envelope_2column,
    plot_simplex_envelope,
    simulate_altered_psr,
    simplex_envelope_grid,
)

__all__ = [
    "ALTERED_PSR",
    "build_lp_formulations",
    "entry_fee_summary",
    "find_pure_saddle_points",
    "interactive_simplex_surface",
    "is_skew_symmetric",
    "lower_envelope_2column",
    "plot_simplex_envelope",
    "simulate_altered_psr",
    "simplex_envelope_grid",
]
