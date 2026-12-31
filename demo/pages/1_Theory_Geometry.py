"""Interactive introduction to zero-sum matrix games and minimax geometry."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core import solve_matrix_game, verify_minimax_solution
from src.m1_theory_viz import (
    ALTERED_PSR,
    build_lp_formulations,
    entry_fee_summary,
    find_pure_saddle_points,
    interactive_simplex_surface,
    is_skew_symmetric,
    plot_simplex_envelope,
    simulate_altered_psr,
)


st.set_page_config(page_title="Theory & Minimax Geometry", page_icon="📐", layout="wide")
st.title("TV1 — Trò chơi ma trận, Minimax và hình học")
st.caption(
    "Quy ước Vanderbei: Row dùng y và tối thiểu hóa khoản trả; "
    "Column dùng x và tối đa hóa khoản nhận."
)


@st.cache_data(show_spinner=False)
def cached_altered_psr_simulation(rounds: int, seed: int):
    """Reuse deterministic simulations when the same settings are requested."""
    return simulate_altered_psr(
        rounds=rounds,
        seed=seed,
        trace_points=1_500,
        include_payouts=False,
    )


def strategy_vector_latex(symbol: str, probabilities: np.ndarray) -> str:
    entries = r"\\".join(f"{probability:.4f}" for probability in probabilities)
    return rf"{symbol}^* = \begin{{bmatrix}}{entries}\end{{bmatrix}}"

preset_name = st.selectbox(
    "Ma trận mẫu",
    ["Altered Paper–Scissors–Rock", "Matching Pennies", "Tùy chỉnh"],
)
presets = {
    "Altered Paper–Scissors–Rock": ALTERED_PSR,
    "Matching Pennies": np.array([[1.0, -1.0], [-1.0, 1.0]]),
    "Tùy chỉnh": np.array([[0.0, 1.0], [-1.0, 0.0]]),
}
if preset_name == "Tùy chỉnh":
    row_col, column_col = st.columns(2)
    custom_rows = int(
        row_col.number_input("Số chiến lược của Row", min_value=2, max_value=8, value=2, step=1)
    )
    custom_columns = int(
        column_col.number_input("Số chiến lược của Column", min_value=2, max_value=8, value=2, step=1)
    )
    initial = np.zeros((custom_rows, custom_columns), dtype=float)
    if (custom_rows, custom_columns) == (2, 2):
        initial = presets["Tùy chỉnh"]
else:
    initial = presets[preset_name]
st.markdown("**Ma trận chi trả A** — mỗi ô là số tiền Row trả Column.")
row_labels = [f"Hàng {i + 1}" for i in range(initial.shape[0])]
column_labels = [f"Cột {j + 1}" for j in range(initial.shape[1])]
matrix_editor_data = pd.DataFrame(initial, index=row_labels, columns=column_labels)
matrix_editor_data.index.name = "Hàng"
edited = st.data_editor(
    matrix_editor_data,
    width="stretch",
    hide_index=False,
    column_config={name: st.column_config.NumberColumn(name) for name in column_labels},
    key=f"payoff-{preset_name}-{initial.shape}",
)
A = edited.to_numpy(dtype=float)

if A.ndim != 2 or 0 in A.shape or not np.all(np.isfinite(A)):
    st.error("Nhập một ma trận chữ nhật, không rỗng và chỉ gồm số hữu hạn.")
    st.stop()

try:
    solution = solve_matrix_game(A)
except Exception as exc:  # Surface solver errors in the interactive page.
    st.exception(exc)
    st.stop()

verified = verify_minimax_solution(A, solution.x_star, solution.y_star, solution.value)
col1, col2, col3 = st.columns(3)
col1.metric("Giá trị trò chơi v*", f"{solution.value:.6g}")
col2.metric("Giá trị đối ngẫu u*", f"{solution.metadata.get('u_dual', solution.value):.6g}")
col3.metric("Nghiệm Minimax hợp lệ", "Có" if verified["is_valid"] else "Không")

tab_theory, tab_geometry, tab_monte_carlo = st.tabs(
    ["Hai LP và điểm yên ngựa", "Hình học đơn hình", "Monte Carlo & phí tham gia"]
)

with tab_theory:
    formulations = build_lp_formulations(A)
    st.latex(formulations["matrix_latex"])
    lp_column, lp_row = st.columns(2, gap="large")
    with lp_column:
        with st.container(border=True):
            st.markdown("**Column player — LP gốc (11.3), bài toán tối đa hóa**")
            st.latex(
                r"\begin{aligned}"
                r"\max_{x,v}\quad & v\\"
                r"\text{s.t.}\quad & Ax\ge v e_m\\"
                r"&e_n^T x=1\\"
                r"&x\ge0,\quad v\in\mathbb{R}"
                r"\end{aligned}"
            )
    with lp_row:
        with st.container(border=True):
            st.markdown("**Row player — LP đối ngẫu (11.4), bài toán tối thiểu hóa**")
            st.latex(
                r"\begin{aligned}"
                r"\min_{y,u}\quad & u\\"
                r"\text{s.t.}\quad & A^T y\le u e_n\\"
                r"&e_m^T y=1\\"
                r"&y\ge0,\quad u\in\mathbb{R}"
                r"\end{aligned}"
            )
    with st.container(border=True):
        st.markdown("**Giá trị Minimax**")
        value_column, value_row = st.columns(2, gap="large")
        with value_column:
            st.caption("Column")
            st.latex(r"v^* = \max_{x\in\Delta_n}\min_i (Ax)_i")
        with value_row:
            st.caption("Row")
            st.latex(r"u^* = \min_{y\in\Delta_m}\max_j (A^T y)_j")
    column_strategy, row_strategy = st.columns(2)
    with column_strategy:
        st.markdown("**Chiến lược tối ưu của Column, $x^*$**")
        st.latex(strategy_vector_latex("x", solution.x_star))
    with row_strategy:
        st.markdown("**Chiến lược tối ưu của Row, $y^*$**")
        st.latex(strategy_vector_latex("y", solution.y_star))
    saddles = find_pure_saddle_points(A)
    if saddles:
        saddle_text = "; ".join(
            f"hàng {point['row'] + 1}, cột {point['column'] + 1} "
            f"(mức chi trả {point['value']:g})"
            for point in saddles
        )
        st.success(f"Có {len(saddles)} điểm yên ngựa thuần: {saddle_text}.")
    else:
        st.info("Không có điểm yên ngựa thuần; nghiệm tối ưu cần chiến lược hỗn hợp.")
    skew_symmetric = is_skew_symmetric(A)
    if skew_symmetric:
        st.success("Ma trận phản đối xứng. Trò chơi công bằng, giá trị Minimax v* = 0.")
    else:
        st.info("Ma trận không phản đối xứng.")

with tab_geometry:
    if A.shape[1] not in (2, 3):
        st.info("Biểu đồ hiện hỗ trợ 2 hoặc 3 chiến lược thuần cho người chơi Column.")
    else:
        _, chart_center, _ = st.columns([1, 2, 1], gap="small")
        with chart_center:
            if A.shape[1] == 3:
                st.plotly_chart(
                    interactive_simplex_surface(A, resolution=55),
                    use_container_width=False,
                    config={"displayModeBar": False, "scrollZoom": True},
                )
                st.caption("Kéo chuột để xoay hình quanh các góc; cuộn để phóng to hoặc thu nhỏ.")
            else:
                st.pyplot(
                    plot_simplex_envelope(A, resolution=55),
                    clear_figure=True,
                    use_container_width=False,
                )
                st.caption(
                    "Đường bao biểu diễn mức nhận tối thiểu của Column, "
                    "minᵢ(Ax) khi Column chọn x. Đây là phép lấy mẫu trên lưới; "
                    "xác suất tối ưu hiển thị là xấp xỉ theo số điểm lấy mẫu."
                )

with tab_monte_carlo:
    if not np.array_equal(A, ALTERED_PSR):
        st.info("Thí nghiệm hội tụ bên dưới dùng ma trận Altered Paper–Scissors–Rock chuẩn.")
    rounds = st.slider("Số ván", min_value=1_000, max_value=200_000, value=50_000, step=1_000)
    seed = st.number_input("Seed để tái lập", min_value=0, value=7, step=1)
    run = st.button("Chạy mô phỏng tối ưu", type="primary")
    if run:
        sim = cached_altered_psr_simulation(rounds=int(rounds), seed=int(seed))
        mean_column, theory_column = st.columns(2, gap="large")
        mean_column.metric("Trung bình mô phỏng", f"{sim['sample_mean']:.5f}")
        theory_column.metric("Giá trị lý thuyết", f"{sim['theoretical_value']:.5f}")
        trace = sim["cumulative_mean"]
        trace_rounds = np.linspace(1, int(rounds), len(trace), dtype=int)
        st.line_chart(
            {
                "Ván": trace_rounds,
                "Trung bình tích lũy": trace,
            },
            x="Ván",
            x_label="Số ván",
            y_label="Khoản trả trung bình",
        )
        st.caption(
            f"Đã mô phỏng đủ {int(rounds):,} ván; đường hội tụ được ghi tại "
            f"{len(trace):,} mốc."
        )
        fees = entry_fee_summary(sim["theoretical_value"])
        st.write(
            "Mức phí hòa vốn tối đa (nếu phí trả cho bên thứ ba): "
            f"Row ≈ {fees['row_break_even_fee']:.4f}; "
            f"Column ≈ {fees['column_break_even_fee']:.4f} đơn vị tiền mỗi ván."
        )
    else:
        st.caption("Nhấn nút để mô phỏng hai chiến lược tối ưu độc lập qua nhiều ván.")
