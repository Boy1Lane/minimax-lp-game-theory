"""Core mathematical helpers and visualizations for the TV1 theory module."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np


ALTERED_PSR = np.array(
    [[0.0, 1.0, -2.0], [-3.0, 0.0, 4.0], [5.0, -6.0, 0.0]], dtype=float
)


def _payoff_matrix(payoff_matrix: Any) -> np.ndarray:
    matrix = np.asarray(payoff_matrix, dtype=float)
    if matrix.ndim != 2 or 0 in matrix.shape:
        raise ValueError("Payoff matrix must be a non-empty 2D array.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Payoff matrix must contain only finite values.")
    return matrix


def _tolerance(tol: float) -> float:
    """Validate an absolute tolerance used in numerical comparisons."""
    try:
        value = float(tol)
    except (TypeError, ValueError) as exc:
        raise ValueError("tol must be a finite non-negative number.") from exc
    if not np.isfinite(value) or value < 0:
        raise ValueError("tol must be a finite non-negative number.")
    return value


def build_lp_formulations(payoff_matrix: Any) -> dict[str, Any]:
    """Return the two game LPs and their LaTeX forms using the repo convention."""
    matrix = _payoff_matrix(payoff_matrix)
    m, n = matrix.shape
    rows = r"\\".join(" & ".join(f"{v:g}" for v in row) for row in matrix)
    latex_matrix = rf"A = \begin{{bmatrix}}{rows}\end{{bmatrix}}"
    primal_latex = (
        r"\begin{aligned}"
        r"\max_{x,v}\quad & v\\"
        r"\text{s.t.}\quad & Ax\ge v e_m\\"
        r"&e_n^T x=1\\"
        r"&x\ge0,\quad v\in\mathbb{R}"
        r"\end{aligned}"
    )
    dual_latex = (
        r"\begin{aligned}"
        r"\min_{y,u}\quad & u\\"
        r"\text{s.t.}\quad & A^T y\le u e_n\\"
        r"&e_m^T y=1\\"
        r"&y\ge0,\quad u\in\mathbb{R}"
        r"\end{aligned}"
    )
    return {
        "shape": (m, n),
        "matrix_latex": latex_matrix,
        "column_player_lp": primal_latex,
        "row_player_lp": dual_latex,
        "column_player_role": "maximizer",
        "row_player_role": "minimizer",
    }


def find_pure_saddle_points(payoff_matrix: Any, tol: float = 1e-9) -> list[dict[str, float | int]]:
    """Find pure saddle points: entries that are simultaneously the maximum in their row and the minimum in their column."""
    matrix = _payoff_matrix(payoff_matrix)
    tol = _tolerance(tol)
    row_maxima = np.max(matrix, axis=1)
    column_minima = np.min(matrix, axis=0)
    points: list[dict[str, float | int]] = []
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = float(matrix[i, j])
            if np.isclose(value, row_maxima[i], atol=tol, rtol=0) and np.isclose(
                value, column_minima[j], atol=tol, rtol=0
            ):
                points.append({"row": i, "column": j, "value": value})
    return points


def is_skew_symmetric(payoff_matrix: Any, tol: float = 1e-9) -> bool:
    """Return whether a square payoff matrix satisfies A = -A.T."""
    matrix = _payoff_matrix(payoff_matrix)
    tol = _tolerance(tol)
    return matrix.shape[0] == matrix.shape[1] and bool(
        np.allclose(matrix, -matrix.T, atol=tol, rtol=0)
    )


def lower_envelope_2column(payoff_matrix: Any, n_points: int = 401) -> dict[str, np.ndarray | float]:
    """Sample v(x)=min_i (Ax)_i over the one-dimensional simplex."""
    matrix = _payoff_matrix(payoff_matrix)
    if matrix.shape[1] != 2:
        raise ValueError("The one-dimensional simplex plot requires exactly two columns.")
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")
    p = np.linspace(0.0, 1.0, n_points)
    strategies = np.column_stack((p, 1.0 - p))
    row_payoffs = strategies @ matrix.T
    envelope = np.min(row_payoffs, axis=1)
    best = int(np.argmax(envelope))
    return {
        "p_column_1": p,
        "row_payoffs": row_payoffs,
        "lower_envelope": envelope,
        "best_probability": float(p[best]),
        "best_value_on_grid": float(envelope[best]),
    }


def simplex_envelope_grid(payoff_matrix: Any, resolution: int = 61) -> dict[str, np.ndarray]:
    """Sample the lower envelope on Δ2 for three-column games."""
    matrix = _payoff_matrix(payoff_matrix)
    if matrix.shape[1] != 3:
        raise ValueError("The triangular simplex grid requires exactly three columns.")
    if resolution < 3:
        raise ValueError("resolution must be at least 3.")
    xs: list[tuple[float, float, float]] = []
    values: list[float] = []
    for i in range(resolution + 1):
        for j in range(resolution + 1 - i):
            x0 = i / resolution
            x1 = j / resolution
            x2 = (resolution - i - j) / resolution
            x = np.array([x0, x1, x2])
            xs.append((x0, x1, x2))
            values.append(float(np.min(matrix @ x)))
    return {"strategies": np.asarray(xs), "lower_envelope": np.asarray(values)}


def plot_simplex_envelope(payoff_matrix: Any, resolution: int = 61):
    """Plot the lower envelope over Δ1 (line chart) or Δ2 (triangular contour)."""
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri

    matrix = _payoff_matrix(payoff_matrix)
    fig = plt.figure(figsize=(4.8, 2.8), constrained_layout=True)
    if matrix.shape[1] == 2:
        data = lower_envelope_2column(matrix, n_points=max(201, resolution * 3))
        p = data["p_column_1"]
        row_payoffs = data["row_payoffs"]
        for idx in range(matrix.shape[0]):
            fig.gca().plot(p, row_payoffs[:, idx], alpha=0.55, lw=1.0)
        fig.gca().plot(p, data["lower_envelope"], color="black", lw=2.4, label="Bao dưới")
        fig.gca().set_xlabel(r"Xác suất chọn cột 1, $x_1$")
        fig.gca().set_ylabel(r"Khoản bảo đảm $\min_i(Ax)_i$")
        fig.gca().set_title("Mức bảo đảm trên simplex chiến lược hỗn hợp $Δ_1$")
        fig.gca().legend()
    elif matrix.shape[1] == 3:
        data = simplex_envelope_grid(matrix, resolution=resolution)
        strategies = data["strategies"]
        triangulation = mtri.Triangulation(strategies[:, 0], strategies[:, 1])
        ax = fig.add_subplot(111, projection="3d")
        surface = ax.plot_trisurf(
            strategies[:, 0], strategies[:, 1], data["lower_envelope"],
            triangles=triangulation.triangles, cmap="plasma", linewidth=0.15,
            antialiased=True, alpha=0.92,
        )
        ax.set_xlabel(r"Tỉ lệ chiến lược 1, $x_1$", fontsize=8, labelpad=3)
        ax.set_ylabel(r"Tỉ lệ chiến lược 2, $x_2$", fontsize=8, labelpad=3)
        ax.set_zlabel(r"$\min_i(Ax)_i$", fontsize=8, labelpad=3)
        ax.set_title("Mức bảo đảm trên simplex chiến lược hỗn hợp $Δ_2$", fontsize=10, pad=5)
        ax.tick_params(axis="both", which="major", labelsize=7, pad=1)
        ax.tick_params(axis="z", which="major", labelsize=7, pad=1)
        colorbar = fig.colorbar(surface, ax=ax, shrink=0.66, pad=0.08)
        colorbar.set_label("Khoản bảo đảm", fontsize=8, labelpad=5)
        colorbar.ax.tick_params(labelsize=7, pad=1)
    else:
        plt.close(fig)
        raise ValueError("Visualization supports games with two or three columns.")
    return fig


def interactive_simplex_surface(payoff_matrix: Any, resolution: int = 55):
    """Return a rotatable Plotly surface for three-column games on Δ2."""
    import matplotlib.tri as mtri
    import plotly.graph_objects as go

    matrix = _payoff_matrix(payoff_matrix)
    if matrix.shape[1] != 3:
        raise ValueError("The interactive simplex surface requires exactly three columns.")
    data = simplex_envelope_grid(matrix, resolution=resolution)
    strategies = data["strategies"]
    values = data["lower_envelope"]
    triangulation = mtri.Triangulation(strategies[:, 0], strategies[:, 1])
    figure = go.Figure(
        data=[
            go.Mesh3d(
                x=strategies[:, 0],
                y=strategies[:, 1],
                z=values,
                i=triangulation.triangles[:, 0],
                j=triangulation.triangles[:, 1],
                k=triangulation.triangles[:, 2],
                intensity=values,
                colorscale="Plasma",
                colorbar={"title": "Khoản bảo đảm", "thickness": 14, "len": 0.7},
                opacity=0.95,
                customdata=1.0 - strategies[:, 0] - strategies[:, 1],
                hovertemplate=(
                    "x₁ = %{x:.2f}<br>x₂ = %{y:.2f}<br>x₃ = %{customdata:.2f}"
                    "<br>Mức bảo đảm = %{z:.3f}<extra></extra>"
                ),
            )
        ]
    )
    figure.update_layout(
        width=620,
        height=390,
        margin={"l": 8, "r": 8, "t": 48, "b": 8},
        title={"text": "Mức bảo đảm trên simplex chiến lược hỗn hợp Δ₂", "x": 0.02, "xanchor": "left", "font": {"size": 13}},
        scene={
            "dragmode": "orbit",
            "aspectmode": "cube",
            "xaxis": {"title": "Tỉ lệ chiến lược 1, x₁", "range": [0, 1], "tickfont": {"size": 9}},
            "yaxis": {"title": "Tỉ lệ chiến lược 2, x₂", "range": [0, 1], "tickfont": {"size": 9}},
            "zaxis": {"title": "minᵢ(Ax)ᵢ", "tickfont": {"size": 9}},
        },
    )
    return figure


@lru_cache(maxsize=1)
def _altered_psr_optimal_solution():
    """Solve the fixed Altered PSR game once and reuse its immutable inputs."""
    from src.core import solve_matrix_game

    return solve_matrix_game(ALTERED_PSR)


def simulate_altered_psr(
    rounds: int = 100_000,
    seed: int | None = 7,
    *,
    trace_points: int | None = None,
    include_payouts: bool = True,
) -> dict[str, Any]:
    """Simulate optimal play, optionally aggregating rounds between trace points.

    When ``include_payouts`` is false, each interval is sampled as a multinomial
    count over the nine action pairs. This preserves the exact distribution of
    the total payout for all ``rounds`` while storing only the requested trace.
    """
    if rounds < 1:
        raise ValueError("rounds must be positive.")
    if trace_points is not None and trace_points < 2:
        raise ValueError("trace_points must be at least 2 when provided.")
    solution = _altered_psr_optimal_solution()
    rng = np.random.default_rng(seed)

    if include_payouts:
        row_actions = rng.choice(ALTERED_PSR.shape[0], size=rounds, p=solution.y_star)
        column_actions = rng.choice(ALTERED_PSR.shape[1], size=rounds, p=solution.x_star)
        payouts = ALTERED_PSR[row_actions, column_actions]
        cumulative_mean = np.cumsum(payouts) / np.arange(1, rounds + 1)
        sample_mean = float(np.mean(payouts))
    else:
        points = min(rounds, trace_points if trace_points is not None else 1_500)
        checkpoints = np.linspace(1, rounds, points, dtype=np.int64)
        payoff_values, payoff_groups = np.unique(ALTERED_PSR.ravel(), return_inverse=True)
        joint_probabilities = np.outer(solution.y_star, solution.x_star).ravel()
        payoff_probabilities = np.bincount(
            payoff_groups, weights=joint_probabilities, minlength=len(payoff_values)
        )
        cumulative_totals = np.empty(points, dtype=float)
        previous = 0
        total = 0.0
        for index, checkpoint in enumerate(checkpoints):
            batch_size = int(checkpoint - previous)
            counts = rng.multinomial(batch_size, payoff_probabilities)
            total += float(counts @ payoff_values)
            cumulative_totals[index] = total
            previous = int(checkpoint)
        cumulative_mean = cumulative_totals / checkpoints
        sample_mean = float(cumulative_totals[-1] / rounds)
        payouts = None

    return {
        "payouts": payouts,
        "cumulative_mean": cumulative_mean,
        "sample_mean": sample_mean,
        "theoretical_value": float(solution.value),
        "row_strategy": np.asarray(solution.y_star),
        "column_strategy": np.asarray(solution.x_star),
        "row_expected_net": float(-solution.value),
        "column_expected_net": float(solution.value),
    }


def entry_fee_summary(value: float) -> dict[str, float]:
    """Give each player's expected net and fair maximum entry fee."""
    row_net = -float(value)
    column_net = float(value)
    return {
        "row_expected_net": row_net,
        "column_expected_net": column_net,
        "row_break_even_fee": max(0.0, row_net),
        "column_break_even_fee": max(0.0, column_net),
    }
