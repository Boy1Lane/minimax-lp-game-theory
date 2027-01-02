"""Module TV2 (nhánh tv2/simplex-dictionary-dominance): Simplex Dictionary & Dominance."""

from .benchmark import (
    BenchmarkRow,
    benchmark_rows_to_dicts,
    generate_hierarchical_dominated_game,
    generate_uniform_game,
    run_benchmark_suite,
)
from .dictionary import (
    AUX_X0_ID,
    FREE_V_ID,
    DictionarySnapshot,
    PivotRule,
    RatioCandidate,
    SimplexDictionary,
    var_name,
)
from .dominance import (
    ALTERED_PSR_MATRIX,
    EX_11_3_MATRIX,
    STANDARD_PSR_MATRIX,
    DominanceResult,
    DominanceStep,
    ieds_reduce,
    lift_exact_strategies,
)
from .fraction_utils import (
    format_fraction_latex,
    format_fraction_str,
    fraction_matrix_to_numpy,
    fraction_vector_to_numpy,
    lcm_denominators,
    max_denominator_bits,
    to_fraction,
    to_fraction_matrix,
)
from .simplex_solver import (
    ExactSimplexResult,
    solve_exact_game,
    solve_vanderbei_simplex,
    verify_exact_minimax,
)

__all__ = [
    "ALTERED_PSR_MATRIX",
    "AUX_X0_ID",
    "BenchmarkRow",
    "DictionarySnapshot",
    "DominanceResult",
    "DominanceStep",
    "EX_11_3_MATRIX",
    "ExactSimplexResult",
    "FREE_V_ID",
    "PivotRule",
    "RatioCandidate",
    "STANDARD_PSR_MATRIX",
    "SimplexDictionary",
    "benchmark_rows_to_dicts",
    "format_fraction_latex",
    "format_fraction_str",
    "fraction_matrix_to_numpy",
    "fraction_vector_to_numpy",
    "generate_hierarchical_dominated_game",
    "generate_uniform_game",
    "ieds_reduce",
    "lcm_denominators",
    "lift_exact_strategies",
    "max_denominator_bits",
    "run_benchmark_suite",
    "solve_exact_game",
    "solve_vanderbei_simplex",
    "to_fraction",
    "to_fraction_matrix",
    "var_name",
    "verify_exact_minimax",
]
