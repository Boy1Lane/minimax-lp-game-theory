"""Trang Demo TV2 — Simplex Dictionary từ đầu (`Fraction`), Khử Thống Trị (Ex 11.3) & Benchmark."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core import solve_matrix_game
from src.m2_simplex_dominance import (
    ALTERED_PSR_MATRIX,
    EX_11_3_MATRIX,
    STANDARD_PSR_MATRIX,
    PivotRule,
    benchmark_rows_to_dicts,
    format_fraction_latex,
    format_fraction_str,
    ieds_reduce,
    run_benchmark_suite,
    solve_exact_game,
    var_name,
)

KUHN_POKER_6A = [
    [0, 0, 1, 1],
    [0, -1, 2, 1],
    [1, 1, -1, -1],
    [1, 0, 0, -1],
    [-1, 2, 0, 3],
    [-1, 1, 1, 3],
    [0, 3, -2, 1],
    [0, 2, -1, 1],
]

DEGENERATE_GAME = [
    [0, 0, 1, -1],
    [0, 1, -1, 0],
    [1, -1, 0, 0],
    [-1, 0, 0, 0],
]

PRESET_CATALOG: dict[str, dict[str, object]] = {
    "Altered Paper–Scissors–Rock (3×3, tr. 152 & 157)": {
        "matrix": ALTERED_PSR_MATRIX,
        "scale_divisor": 1,
        "row_labels": ["R1 (Paper)", "R2 (Scissors)", "R3 (Rock)"],
        "col_labels": ["C1 (Paper)", "C2 (Scissors)", "C3 (Rock)"],
        "default_ieds": False,
        "note": "Ví dụ trung tâm mục 3 sách Vanderbei: bảng tối ưu nhân mẫu chung 102, v* = -16/102.",
    },
    "Bài tập 11.3 — Khử thống trị lặp 4×5 → 2×2 (tr. 161)": {
        "matrix": EX_11_3_MATRIX,
        "scale_divisor": 1,
        "row_labels": ["R1", "R2", "R3", "R4"],
        "col_labels": ["C1", "C2", "C3", "C4", "C5"],
        "default_ieds": True,
        "note": "Chuỗi 5 bước khử xen kẽ (-C4 → -R2 → -C1 → -R3 → -C5) thu gọn về lõi 2×2, v* = 0.",
    },
    "Standard Paper–Scissors–Rock (3×3 đối xứng)": {
        "matrix": STANDARD_PSR_MATRIX,
        "scale_divisor": 1,
        "row_labels": ["R1 (Paper)", "R2 (Scissors)", "R3 (Rock)"],
        "col_labels": ["C1 (Paper)", "C2 (Scissors)", "C3 (Rock)"],
        "default_ieds": False,
        "note": "Trò chơi phản đối xứng A = -A^T: x* = y* = (1/3, 1/3, 1/3)^T, v* = 0.",
    },
    "Kuhn Simplified Poker rút gọn (8×4, tr. 160)": {
        "matrix": KUHN_POKER_6A,
        "scale_divisor": 6,
        "row_labels": [
            "A(1,1,2)",
            "A(1,1,3)",
            "A(1,2,2)",
            "A(1,2,3)",
            "A(3,1,2)",
            "A(3,1,3)",
            "A(3,2,2)",
            "A(3,2,3)",
        ],
        "col_labels": ["B(1,1,4)", "B(1,2,4)", "B(3,1,4)", "B(3,2,4)"],
        "default_ieds": False,
        "note": "Ma trận phần tử phân số bội của 1/6 (tr. 160): nghiệm chính xác v* = 1/18.",
    },
    "Ma trận Suy biến 4×4 (Kiểm thử Quy tắc Bland)": {
        "matrix": DEGENERATE_GAME,
        "scale_divisor": 1,
        "row_labels": ["R1", "R2", "R3", "R4"],
        "col_labels": ["C1", "C2", "C3", "C4"],
        "default_ieds": False,
        "note": "Nhiều hằng số cơ sở bằng 0 đồng thời gây phép xoay suy biến (tỉ số chặn = 0).",
    },
    "Tự nhập / Sinh ngẫu nhiên (m × n)": {
        "matrix": [[2, -1, 3], [-2, 4, -1], [1, -3, 2]],
        "scale_divisor": 1,
        "row_labels": ["R1", "R2", "R3"],
        "col_labels": ["C1", "C2", "C3"],
        "default_ieds": False,
        "note": "Chỉnh sửa trực tiếp các ô trong bảng hoặc sinh ngẫu nhiên ma trận nguyên.",
    },
}

st.set_page_config(page_title="TV2: Simplex & Dominance", page_icon="🧮", layout="wide")
st.title("TV2 — Vanderbei Simplex Dictionary (`Fraction`), Khử Thống Trị & Benchmark")
st.caption(
    "Nhánh Git: `tv2/simplex-dictionary-dominance` • Quy ước Vanderbei Ch. 11: "
    "Row player ($y$, Minimizer) trả $a_{ij}$ cho Column player ($x$, Maximizer)."
)

# ---------------------------------------------------------------------------
# SIDEBAR CẤU HÌNH
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Cấu hình Bài toán & Bộ giải")
    preset_name = st.selectbox("Chọn ma trận trò chơi:", list(PRESET_CATALOG.keys()), index=0)
    preset_cfg = PRESET_CATALOG[preset_name]

    use_ieds = st.toggle(
        "Tiền xử lý khử thống trị lặp (IEDS)",
        value=bool(preset_cfg["default_ieds"]),
    )
    rule_choice = st.radio(
        "Quy tắc chọn biến xoay (Pivot Rule):",
        options=["vanderbei", "bland"],
        format_func=lambda r: (
            "Vanderbei (Hệ số dương lớn nhất)"
            if r == "vanderbei"
            else "Bland (Chỉ số nhỏ nhất — chống lặp)"
        ),
    )
    pivot_rule: PivotRule = "bland" if rule_choice == "bland" else "vanderbei"
    integer_scaled = st.toggle(
        "Nhân hệ số nguyên mẫu chung (LCM, kiểu 102ξ)",
        value=True,
    )

    with st.expander("Tùy chọn nâng cao (Minh họa Phase I)"):
        force_phase1 = st.checkbox(
            "Chọn biến ra làm xuất hiện b_i < 0 (kích hoạt Phase I với x0)",
            value=False,
        )

# Chuẩn bị ma trận đầu vào
if preset_name == "Tự nhập / Sinh ngẫu nhiên (m × n)":
    c_dim1, c_dim2, c_dim3 = st.columns([1, 1, 1.2])
    m_custom = int(c_dim1.number_input("Số hàng m:", min_value=1, max_value=10, value=3))
    n_custom = int(c_dim2.number_input("Số cột n:", min_value=1, max_value=10, value=3))
    rand_seed = int(c_dim3.number_input("Seed sinh ngẫu nhiên:", min_value=0, max_value=9999, value=2026))

    rng_init = np.random.default_rng(rand_seed)
    default_custom = rng_init.integers(-6, 7, size=(m_custom, n_custom)).astype(float)
    st.markdown("**Chỉnh sửa ma trận trả thưởng $A$ (Row trả cho Column):**")
    edited_arr = np.asarray(
        st.data_editor(
            default_custom,
            key=f"m2_editor_{m_custom}_{n_custom}_{rand_seed}",
            width="stretch",
        ),
        dtype=float,
    )
    if not np.all(np.isfinite(edited_arr)):
        st.error("Ma trận chứa ô trống hoặc không hợp lệ. Đang thay tạm bằng 0.")
        edited_arr = np.nan_to_num(edited_arr, nan=0.0, posinf=0.0, neginf=0.0)
    raw_matrix = [[Fraction(str(round(float(cell), 6))) for cell in row] for row in edited_arr]
    row_labels = [f"R{i + 1}" for i in range(m_custom)]
    col_labels = [f"C{j + 1}" for j in range(n_custom)]
else:
    base_mat = preset_cfg["matrix"]  # type: ignore[assignment]
    div = int(preset_cfg["scale_divisor"])  # type: ignore[arg-type]
    raw_matrix = [[Fraction(int(cell), div) for cell in row] for row in base_mat]  # type: ignore[union-attr]
    row_labels = list(preset_cfg["row_labels"])  # type: ignore[arg-type]
    col_labels = list(preset_cfg["col_labels"])  # type: ignore[arg-type]
    st.info(str(preset_cfg["note"]))

# Chạy IEDS (luôn tính để hiển thị ở Tab 1, và áp dụng vào Simplex nếu bật use_ieds)
dom_info = ieds_reduce(raw_matrix, row_labels=row_labels, col_labels=col_labels)

target_for_v = dom_info.reduced_matrix if use_ieds else raw_matrix
forced_row: int | None = None
if force_phase1 and len(target_for_v) >= 2 and len(target_for_v[0]) >= 2:
    # Chọn hàng có phần tử cột cuối lớn nhất để ép xuất hiện hằng số âm b_i = a_in - a_kn < 0
    last_col_vals = [target_for_v[i][-1] for i in range(len(target_for_v))]
    if max(last_col_vals) > min(last_col_vals):
        forced_row = max(range(len(target_for_v)), key=lambda i: last_col_vals[i])

exact_res = solve_exact_game(
    raw_matrix,
    pivot_rule=pivot_rule,
    use_dominance=use_ieds,
    record_history=True,
    free_v_leaving_row=forced_row,
)

A_float = np.array([[float(c) for c in row] for row in raw_matrix], dtype=float)
scipy_sol = solve_matrix_game(A_float, method="scipy")
val_diff = abs(float(exact_res.value) - scipy_sol.value)

# Đồng bộ bộ đếm Stepper trong session_state khi cấu hình đổi
state_sig = (
    preset_name,
    len(raw_matrix),
    len(raw_matrix[0]),
    use_ieds,
    pivot_rule,
    forced_row,
    tuple(tuple(row) for row in raw_matrix),
)
if st.session_state.get("m2_state_sig") != state_sig:
    st.session_state["m2_state_sig"] = state_sig
    st.session_state["m2_dom_step"] = 0
    st.session_state["m2_dict_step"] = len(exact_res.snapshots) - 1

# ---------------------------------------------------------------------------
# THẺ CHỈ SỐ TỔNG QUAN
# ---------------------------------------------------------------------------
m_c1, m_c2, m_c3, m_c4 = st.columns(4)
m_c1.metric(
    "Giá trị trò chơi v* (Exact)",
    format_fraction_str(exact_res.value),
    f"≈ {float(exact_res.value):+.6f}",
)
m_c2.metric(
    "Tổng số bước xoay Simplex",
    f"{exact_res.iterations} bước",
    (
        f"Phase I: {exact_res.phase1_iterations} • Phase II: {exact_res.phase2_iterations}"
        if exact_res.used_phase1
        else f"LCM tối ưu = {exact_res.optimal_lcm_scale}"
    ),
)
m_c3.metric(
    "Rút gọn Khử thống trị (IEDS)",
    f"{dom_info.original_shape[0]}×{dom_info.original_shape[1]} → "
    f"{dom_info.reduced_shape[0]}×{dom_info.reduced_shape[1]}",
    f"Giảm {dom_info.pair_reduction_ratio * 100:.1f}% cặp chiến lược ({dom_info.num_steps} bước)",
)
m_c4.metric(
    "Độ lệch so với SciPy HiGHS",
    f"{val_diff:.2e}",
    f"Max mẫu số: {exact_res.max_denom_bits} bits",
)

tab_dict, tab_dom, tab_bench = st.tabs(
    [
        "1. Bảng Từ Điển Simplex (Vanderbei Stepper)",
        "2. Khử Thống Trị Lặp (IEDS — Ex 11.3)",
        "3. Benchmark Hiệu năng (3×3 → 100×100)",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: VANDERBEI SIMPLEX DICTIONARY STEPPER
# ---------------------------------------------------------------------------
with tab_dict:
    snaps = exact_res.snapshots
    num_snaps = len(snaps)
    cur_idx = int(np.clip(st.session_state.get("m2_dict_step", num_snaps - 1), 0, num_snaps - 1))

    b1, b2, b3, b4, b_slider = st.columns([0.85, 0.85, 0.85, 0.95, 2.5])
    if b1.button("⏮ Bước 0", width="stretch", key="dict_first"):
        cur_idx = 0
    if b2.button("◀ Lùi", width="stretch", key="dict_prev"):
        cur_idx = max(0, cur_idx - 1)
    if b3.button("Tiếp ▶", width="stretch", key="dict_next"):
        cur_idx = min(num_snaps - 1, cur_idx + 1)
    if b4.button("⏭ Tối ưu", type="primary", width="stretch", key="dict_last"):
        cur_idx = num_snaps - 1
    cur_idx = int(
        b_slider.slider(
            "Chọn bảng từ điển:",
            min_value=0,
            max_value=max(0, num_snaps - 1),
            value=cur_idx,
            key="dict_slider_ctrl",
        )
    )
    st.session_state["m2_dict_step"] = cur_idx

    snap = snaps[cur_idx]
    st.markdown(f"**Bước `{cur_idx}/{num_snaps - 1}` (`{snap.phase}`):** {snap.description}")

    left_dict, right_info = st.columns([1.45, 1.0])
    with left_dict:
        use_int_here = integer_scaled and (snap.phase != "init_with_v")
        st.latex(snap.to_latex(integer_scaled=use_int_here))
        if use_int_here and snap.lcm_scale > 1:
            st.caption(
                f"Bảng đã nhân hai vế với mẫu số chung nhỏ nhất `LCM = {snap.lcm_scale}` "
                "(đúng phong cách nhân 102 ở trang 157 sách Vanderbei)."
            )

    with right_info:
        st.markdown("**Thông tin Phép Xoay & Cỡ Bit:**")
        info_rows = [
            {"Thuộc tính": "Giá trị mục tiêu hiện tại", "Giá trị": format_fraction_str(snap.z0)},
            {
                "Thuộc tính": "Biến vào cơ sở (Entering)",
                "Giá trị": var_name(snap.entering_var) if snap.entering_var is not None else "—",
            },
            {
                "Thuộc tính": "Biến rời cơ sở (Leaving)",
                "Giá trị": var_name(snap.leaving_var) if snap.leaving_var is not None else "—",
            },
            {
                "Thuộc tính": "Tỉ số chặn nhỏ nhất",
                "Giá trị": format_fraction_str(snap.min_ratio) if snap.min_ratio is not None else "—",
            },
            {"Thuộc tính": "Hệ số nhân nguyên LCM", "Giá trị": str(snap.lcm_scale)},
            {"Thuộc tính": "Độ dài bit mẫu số cực đại", "Giá trị": f"{snap.max_denom_bits} bits"},
        ]
        st.dataframe(pd.DataFrame(info_rows), hide_index=True, width="stretch")

        if snap.ratio_candidates:
            st.markdown("**Bảng kiểm tra tỉ số chặn (Ratio Test trước khi xoay bước này):**")
            ratio_df = pd.DataFrame(
                [
                    {
                        "Biến cơ sở": cand.basic_label,
                        "Hằng số b_i": format_fraction_str(cand.rhs),
                        "Hệ số cột vào": format_fraction_str(cand.coeff),
                        "Tỉ số chặn": format_fraction_str(cand.ratio),
                        "Chọn ra": "✓" if cand.basic_var == snap.leaving_var else "",
                    }
                    for cand in snap.ratio_candidates
                ]
            )
            st.dataframe(ratio_df, hide_index=True, width="stretch")

    st.divider()
    st.subheader("Trích xuất Nghiệm Tối ưu Gốc – Đối ngẫu & Đối chiếu SciPy HiGHS")
    x_ltx = ",\\; ".join(format_fraction_latex(v) for v in exact_res.x_star)
    y_ltx = ",\\; ".join(format_fraction_latex(v) for v in exact_res.y_star)
    st.latex(
        rf"x^* = \left[{x_ltx}\right]^T, \qquad "
        rf"y^* = \left[{y_ltx}\right]^T, \qquad "
        rf"v^* = {format_fraction_latex(exact_res.value)}"
    )

    c_sol_x, c_sol_y = st.columns(2)
    with c_sol_x:
        st.markdown("**Column Player $x^*$ (Maximizer — đọc từ cột hằng số cơ sở):**")
        df_x = pd.DataFrame(
            {
                "Chiến lược": col_labels,
                "Exact (Fraction)": [format_fraction_str(v) for v in exact_res.x_star],
                "Exact (Float)": [round(float(v), 6) for v in exact_res.x_star],
                "SciPy HiGHS": [round(float(v), 6) for v in scipy_sol.x_star],
            }
        )
        st.dataframe(df_x, hide_index=True, width="stretch")
    with c_sol_y:
        st.markdown("**Row Player $y^*$ (Minimizer — đọc qua bù yếu trên dòng $\\xi$):**")
        df_y = pd.DataFrame(
            {
                "Chiến lược": row_labels,
                "Exact (Fraction)": [format_fraction_str(v) for v in exact_res.y_star],
                "Exact (Float)": [round(float(v), 6) for v in exact_res.y_star],
                "SciPy HiGHS": [round(float(v), 6) for v in scipy_sol.y_star],
            }
        )
        st.dataframe(df_y, hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# TAB 2: KHỬ THỐNG TRỊ LẶP (IEDS STEPPER)
# ---------------------------------------------------------------------------
with tab_dom:
    total_dom = dom_info.num_steps
    if total_dom == 0:
        st.warning(
            "Ma trận này không có hàng hoặc cột nào bị thống trị (0 bước rút gọn IEDS). "
            "Hãy chọn **Bài tập 11.3 — Khử thống trị lặp 4×5 → 2×2** ở thanh bên để xem chuỗi 5 bước!"
        )
        df_orig = pd.DataFrame(
            [[format_fraction_str(c) for c in r] for r in dom_info.original_matrix],
            index=row_labels,
            columns=col_labels,
        )
        st.dataframe(df_orig, width="stretch")
    else:
        d_idx = int(np.clip(st.session_state.get("m2_dom_step", 0), 0, total_dom))
        d1, d2, d3, d4, d_sl = st.columns([0.9, 0.85, 0.85, 1.0, 2.4])
        if d1.button("⏮ Ban đầu", width="stretch", key="dom_first"):
            d_idx = 0
        if d2.button("◀ Lùi bước", width="stretch", key="dom_prev"):
            d_idx = max(0, d_idx - 1)
        if d3.button("Tiếp bước ▶", width="stretch", key="dom_next"):
            d_idx = min(total_dom, d_idx + 1)
        if d4.button("⏭ Sau rút gọn", type="primary", width="stretch", key="dom_last"):
            d_idx = total_dom
        d_idx = int(
            d_sl.slider(
                "Tiến trình khử thống trị:",
                min_value=0,
                max_value=total_dom,
                value=d_idx,
                key="dom_slider_ctrl",
            )
        )
        st.session_state["m2_dom_step"] = d_idx

        if d_idx == 0:
            act_r = list(range(dom_info.original_shape[0]))
            act_c = list(range(dom_info.original_shape[1]))
            st.info(
                f"**Bước 0/{total_dom}:** Ma trận gốc kích thước "
                f"`{len(act_r)} × {len(act_c)}`. Bấm **Tiếp bước ▶** để xem bước loại đầu tiên."
            )
        else:
            st_obj = dom_info.steps[d_idx - 1]
            act_r = st_obj.active_rows_after
            act_c = st_obj.active_cols_after
            st.success(f"**Bước {d_idx}/{total_dom}:** {st_obj.explanation}")

        c_sub, c_log = st.columns([1.15, 1.35])
        with c_sub:
            st.markdown(f"**Ma trận con còn lại (`{len(act_r)} × {len(act_c)}`):**")
            sub_df = pd.DataFrame(
                [[format_fraction_str(dom_info.original_matrix[i][j]) for j in act_c] for i in act_r],
                index=[row_labels[i] for i in act_r],
                columns=[col_labels[j] for j in act_c],
            )
            st.dataframe(sub_df, width="stretch")

        with c_log:
            st.markdown("**Nhật ký toàn bộ các bước khử lặp IEDS:**")
            log_df = pd.DataFrame(
                [
                    {
                        "Bước": s.step_index,
                        "Chiều": "Hàng (Row Min)" if s.axis == "row" else "Cột (Col Max)",
                        "Loại bỏ": s.eliminated_label,
                        "Bởi": s.dominator_label,
                        "Cỡ còn lại": f"{len(s.active_rows_after)}×{len(s.active_cols_after)}",
                    }
                    for s in dom_info.steps
                ]
            )
            st.dataframe(log_df, hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# TAB 3: BENCHMARK HIỆU NĂNG & ĐỘ CHÍNH XÁC
# ---------------------------------------------------------------------------
with tab_bench:
    st.subheader("Đối chiếu Hiệu năng & Độ chính xác: Exact Fraction vs. SciPy HiGHS vs. IEDS")
    csv_file = ROOT_DIR / "report" / "figures" / "m2" / "benchmark_m2.csv"

    run_live = st.button("Chạy đo nhanh trực tiếp (3×3 → 30×30, seed=42)")
    if run_live:
        live_rows = run_benchmark_suite(sizes=(3, 5, 10, 20, 30), seed=42, exact_uniform_max_size=30)
        bench_df = pd.DataFrame(benchmark_rows_to_dicts(live_rows))
    elif csv_file.exists():
        bench_df = pd.read_csv(csv_file)
        st.caption("Đang hiển thị dữ liệu benchmark chuẩn tới `100 × 100` từ `report/figures/m2/benchmark_m2.csv`.")
    else:
        live_rows = run_benchmark_suite(sizes=(3, 5, 10, 20), seed=42, exact_uniform_max_size=20)
        bench_df = pd.DataFrame(benchmark_rows_to_dicts(live_rows))

    st.dataframe(bench_df, hide_index=True, width="stretch")

    unif_df = bench_df[bench_df["family"] == "uniform"]
    dom_df = bench_df[bench_df["family"] == "dominated"]

    g_left, g_right = st.columns(2)
    with g_left:
        fig_t = go.Figure()
        u_valid = unif_df.dropna(subset=["exact_ms"])
        fig_t.add_trace(
            go.Scatter(
                x=u_valid["size"],
                y=u_valid["exact_ms"],
                mode="lines+markers",
                name="Exact Simplex (Uniform)",
            )
        )
        fig_t.add_trace(
            go.Scatter(
                x=unif_df["size"],
                y=unif_df["scipy_ms"],
                mode="lines+markers",
                name="SciPy HiGHS (Uniform)",
                line=dict(dash="dash"),
            )
        )
        d_valid = dom_df.dropna(subset=["ieds_exact_ms"])
        fig_t.add_trace(
            go.Scatter(
                x=d_valid["size"],
                y=d_valid["ieds_exact_ms"],
                mode="lines+markers",
                name="IEDS + Exact (Dominated)",
            )
        )
        fig_t.update_layout(
            title="Thời gian thực thi trung bình (ms — thang log)",
            xaxis_title="Kích thước ma trận N × N",
            yaxis_title="Thời gian (ms)",
            xaxis_type="log",
            yaxis_type="log",
            height=360,
            margin=dict(l=20, r=20, t=45, b=30),
        )
        st.plotly_chart(fig_t, width="stretch")

    with g_right:
        fig_b = go.Figure()
        fig_b.add_trace(
            go.Scatter(
                x=u_valid["size"],
                y=u_valid["exact_max_bits"],
                mode="lines+markers",
                name="Độ dài bit mẫu số cực đại (Exact)",
            )
        )
        fig_b.add_hline(
            y=53,
            line_dash="dot",
            annotation_text="Giới hạn mantissa float64 (53 bits)",
        )
        fig_b.update_layout(
            title="Sự phình cỡ bit mẫu số Fraction trên ma trận ngẫu nhiên đều",
            xaxis_title="Kích thước ma trận N × N",
            yaxis_title="Số bit mẫu số (bits)",
            height=360,
            margin=dict(l=20, r=20, t=45, b=30),
        )
        st.plotly_chart(fig_b, width="stretch")

    st.download_button(
        "Tải bảng số liệu Benchmark CSV",
        bench_df.to_csv(index=False),
        file_name="benchmark_m2.csv",
        mime="text/csv",
    )
