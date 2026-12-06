"""Trang Demo TV4 — Phòng thí nghiệm 4 Trò chơi Tổng bằng 0 Kinh điển."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.m4_classic_games import (
    COL_STRATEGIES,
    MORRA_STRATEGIES,
    ROW_STRATEGIES_FULL,
    ROW_STRATEGIES_REDUCED,
    analytical_heads_tails,
    benchmark_number_game_scalability,
    deviation_payoff_curve,
    evaluate_morra_mix,
    simulate_matrix_game,
    solve_heads_tails,
    solve_matching_coins,
    solve_morra,
    solve_number_game,
)


st.set_page_config(page_title="TV4: Classic Games Lab", page_icon="🎲", layout="wide")

st.title("TV4 — Phòng thí nghiệm 4 Trò chơi Tổng bằng 0 Kinh điển")
st.caption(
    "Nhánh Git: `tv4/classic-games-benchmarks` • Nguồn: Vanderbei Ch. 11 (Exercises 11.1, 11.2, 11.8, 11.9)"
)

with st.expander("Bảng tổng quan 4 trò chơi chuẩn mực (Quy ước Vanderbei: Row A trả Col B)", expanded=False):
    summary_df = pd.DataFrame(
        [
            {
                "Bài tập": "Ex 11.1 — Matching Coins",
                "Kích thước": "2 x 2",
                "Tính chất ma trận": "Không đối xứng (khi a != b)",
                "Giá trị trò chơi v*": "0 (Công bằng)",
                "Điểm nhấn học thuật": "y* = (b/(a+b), a/(a+b)) phụ thuộc mệnh giá nhưng v* = 0",
            },
            {
                "Bài tập": "Ex 11.2 — 1-to-N Number Game",
                "Kích thước": "N x N (mặc định 100 x 100)",
                "Tính chất ma trận": "Phản đối xứng (A = -A^T)",
                "Giá trị trò chơi v*": "0 (Công bằng)",
                "Điểm nhấn học thuật": "Tập hỗ trợ duy nhất {1, 2, 3} bất biến với mọi N >= 3",
            },
            {
                "Bài tập": "Ex 11.8 — The Game of Morra",
                "Kích thước": "4 x 4",
                "Tính chất ma trận": "Phản đối xứng (A = -A^T)",
                "Giá trị trò chơi v*": "0 (Công bằng)",
                "Điểm nhấn học thuật": "Đoạn nghiệm tối ưu lồi p in [4/7, 3/5] (đa nghiệm)",
            },
            {
                "Bài tập": "Ex 11.9 — Heads I Win, Tails You Lose",
                "Kích thước": "4 x 2 -> 2 x 2",
                "Tính chất ma trận": "Thông tin bất đối xứng",
                "Giá trị trò chơi v*": "-1/3 (Lợi thế A)",
                "Điểm nhấn học thuật": "Khử chiến lược thống trị & bluffing tạo giá trị thông tin +1/3",
            },
        ]
    )
    st.dataframe(summary_df, hide_index=True, width="stretch")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Ex 11.1: Matching Coins",
        "2. Ex 11.2: 1-to-N Number Game",
        "3. Ex 11.8: Game of Morra",
        "4. Ex 11.9: Peek Coin (Bluffing)",
    ]
)


# ---------------------------------------------------------------------------
# TAB 1: EX 11.1 — MATCHING COINS
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Bài tập 11.1: Matching Coins Tổng quát (Nickel / Dime & mệnh giá a, b)")
    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns(3)
    with c_ctrl1:
        a_val = st.slider("Mệnh giá đồng xu a (xu):", min_value=1.0, max_value=50.0, value=5.0, step=1.0, key="mc_a")
    with c_ctrl2:
        b_val = st.slider("Mệnh giá đồng xu b (xu):", min_value=1.0, max_value=50.0, value=10.0, step=1.0, key="mc_b")
    with c_ctrl3:
        mc_rounds = st.number_input(
            "Số ván Monte Carlo:", min_value=500, max_value=50_000, value=10_000, step=1000, key="mc_rounds"
        )

    mc_res = solve_matching_coins(a=a_val, b=b_val)
    sol_mc = mc_res["solution"]
    ana_y = mc_res["y_star"]
    ana_x = mc_res["x_star"]

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Giá trị trò chơi v*", f"{sol_mc.value:.6f}", delta="Công bằng (0)")
    col_m2.metric("Row A chọn a: y1*", f"{sol_mc.y_star[0]:.4f}", f"Giải tích: {ana_y[0]:.4f}")
    col_m3.metric("Col B chọn a: x1*", f"{sol_mc.x_star[0]:.4f}", f"Giải tích: {ana_x[0]:.4f}")
    col_m4.metric("Kiểm chứng Minimax", "ĐẠT" if mc_res["verification"]["is_valid"] else "LỖI")

    col_left, col_right = st.columns([1.0, 1.35])
    with col_left:
        st.markdown("**Ma trận trả thưởng A (Row A trả cho Col B):**")
        df_mc = pd.DataFrame(
            mc_res["payoff_matrix"],
            index=mc_res["row_labels"],
            columns=mc_res["col_labels"],
        )
        st.dataframe(df_mc, width="stretch")

        sim_mc = simulate_matrix_game(
            mc_res["payoff_matrix"], sol_mc.x_star, sol_mc.y_star, n_rounds=int(mc_rounds), seed=42
        )
        st.info(
            f"Mô phỏng {int(mc_rounds):,} ván: trung bình thực nghiệm = **{sim_mc['mean_payoff']:+.4f}** "
            f"(KTC 95%: [{sim_mc['ci_95_low']:+.4f}, {sim_mc['ci_95_high']:+.4f}]) — lý thuyết = **0.0000**."
        )

    with col_right:
        curve = deviation_payoff_curve(a=a_val, b=b_val, n_points=101)
        fig_mc = go.Figure()
        fig_mc.add_trace(
            go.Scatter(
                x=curve["p_grid"],
                y=curve["payout_vs_col_a"],
                name="Col B chọn xu a",
                line=dict(dash="dash", color="#1f77b4"),
            )
        )
        fig_mc.add_trace(
            go.Scatter(
                x=curve["p_grid"],
                y=curve["payout_vs_col_b"],
                name="Col B chọn xu b",
                line=dict(dash="dot", color="#ff7f0e"),
            )
        )
        fig_mc.add_trace(
            go.Scatter(
                x=curve["p_grid"],
                y=curve["worst_case_payout"],
                name="Mức thua tối đa max_j (A^T y)_j",
                line=dict(width=3, color="#d62728"),
            )
        )
        fig_mc.add_vline(
            x=ana_y[0],
            line_dash="dash",
            line_color="#2ca02c",
            annotation_text=f"y1* = {ana_y[0]:.3f}",
        )
        fig_mc.update_layout(
            title="Hàm thua lỗ xấu nhất của Row A theo xác suất giấu xu a (p = y1)",
            xaxis_title="Xác suất p = y1 (Row A chọn đồng xu a)",
            yaxis_title="Kỳ vọng A trả cho B",
            height=360,
            margin=dict(l=30, r=20, t=45, b=35),
        )
        st.plotly_chart(fig_mc, width="stretch")


# ---------------------------------------------------------------------------
# TAB 2: EX 11.2 — 1-TO-N NUMBER GAME & ĐỘ THƯA
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Bài tập 11.2: Trò chơi Chọn số 1–N & Hiện tượng Tập Hỗ trợ Cực thưa")
    c_ng1, c_ng2 = st.columns([1.2, 1.0])
    with c_ng1:
        n_val = st.slider("Kích thước không gian số N:", min_value=2, max_value=150, value=100, step=1, key="ng_n")
    with c_ng2:
        run_bench = st.checkbox("Chạy benchmark độ mở rộng (N = 10..500)", value=False, key="ng_bench")

    ng_res = solve_number_game(n=int(n_val))
    sol_ng = ng_res["solution"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Giá trị trò chơi v*", f"{sol_ng.value:.6f}")
    m2.metric("Kích thước tập hỗ trợ", f"{ng_res['support_size']} / {int(n_val)}")
    m3.metric("Độ thưa (Sparsity)", f"{ng_res['sparsity_ratio'] * 100:.2f}%")
    m4.metric("Thời gian giải LP", f"{ng_res['solve_time_ms']:.2f} ms")

    st.success(
        f"Tập hỗ trợ tối ưu (chỉ số 1-based): **{ng_res['support_indices']}** "
        f"(sai số tối đa so với nghiệm giải tích: `{ng_res['max_strategy_error']:.2e}`)."
    )

    col_ng_l, col_ng_r = st.columns(2)
    with col_ng_l:
        k_show = min(int(n_val), 15)
        sub_A = ng_res["payoff_matrix"][:k_show, :k_show]
        labels_k = [str(i) for i in range(1, k_show + 1)]
        fig_heat = go.Figure(
            data=go.Heatmap(
                z=sub_A,
                x=labels_k,
                y=labels_k,
                colorscale="RdBu_r",
                zmid=0.0,
                colorbar=dict(title="a_ij"),
            )
        )
        fig_heat.update_layout(
            title=f"Cấu trúc khối góc trên {k_show}x{k_show} của ma trận phản đối xứng A",
            xaxis_title="Lựa chọn của Col B (j)",
            yaxis_title="Lựa chọn của Row A (i)",
            yaxis=dict(autorange="reversed"),
            height=380,
            margin=dict(l=30, r=20, t=45, b=35),
        )
        st.plotly_chart(fig_heat, width="stretch")

    with col_ng_r:
        k_bar = min(int(n_val), 15)
        fig_bar = go.Figure()
        fig_bar.add_trace(
            go.Bar(
                x=[str(i) for i in range(1, k_bar + 1)],
                y=sol_ng.x_star[:k_bar],
                name="Chiến lược tối ưu x* = y*",
                marker_color=["#2ca02c" if i < 3 else "#adb5bd" for i in range(k_bar)],
            )
        )
        if int(n_val) >= 4:
            fig_bar.add_trace(
                go.Scatter(
                    x=[str(i) for i in range(1, k_bar + 1)],
                    y=ng_res["dual_response_AT_y"][:k_bar],
                    name="Phản ứng (A^T y*)_j (chứng minh bù yếu)",
                    mode="lines+markers",
                    yaxis="y2",
                    line=dict(color="#d62728", width=2),
                )
            )
        fig_bar.update_layout(
            title=f"Phân phối xác suất tối ưu & (A^T y*)_j trên {k_bar} số đầu",
            xaxis_title="Số nguyên được chọn",
            yaxis=dict(title="Xác suất tối ưu", range=[0.0, 1.05 if n_val == 2 else 0.45]),
            yaxis2=dict(title="(A^T y*)_j", overlaying="y", side="right", range=[-1.15, 0.2]),
            height=380,
            margin=dict(l=30, r=30, t=45, b=35),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig_bar, width="stretch")

    if run_bench:
        bench_records = benchmark_number_game_scalability(sizes=[10, 25, 50, 100, 250, 500])
        bench_df = pd.DataFrame(bench_records)
        st.markdown("**Kết quả benchmark độ mở rộng theo kích thước N:**")
        st.dataframe(bench_df, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# TAB 3: EX 11.8 — THE GAME OF MORRA
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Bài tập 11.8: Trò chơi Đoán ngón tay (The Game of Morra)")
    mr_res = solve_morra()
    sol_mr = mr_res["solution"]
    fam = mr_res["family"]

    col_mr_l, col_mr_r = st.columns([1.0, 1.35])
    with col_mr_l:
        st.markdown("**Ma trận trả thưởng phản đối xứng 4x4 (cặp (ngón, đoán tổng)):**")
        df_morra = pd.DataFrame(
            mr_res["payoff_matrix"],
            index=MORRA_STRATEGIES,
            columns=MORRA_STRATEGIES,
        )
        st.dataframe(df_morra, width="stretch")

        p_mix = st.slider(
            "Thử nghiệm tham số trộn p cho y = (0, p, 1-p, 0)^T:",
            min_value=0.0,
            max_value=1.0,
            value=0.585,
            step=0.005,
            key="mr_p",
        )
        eval_mr = evaluate_morra_mix(p_mix)
        st.metric(
            "Mức thua tối đa max_j (A^T y)_j",
            f"{eval_mr['worst_case_payout']:.4f}",
            delta="Tối ưu Minimax (v*=0)" if eval_mr["is_minimax_optimal"] else "Chưa tối ưu (>0)",
            delta_color="normal" if eval_mr["is_minimax_optimal"] else "inverse",
        )
        st.caption(
            f"Nghiệm LP SciPy trả về: y* = {np.round(sol_mr.y_star, 4).tolist()} "
            f"| Đoạn tối ưu lý thuyết: p in [4/7 ≈ {fam['p_min']:.4f}, 3/5 = {fam['p_max']:.4f}]."
        )

        sim_mr = simulate_matrix_game(
            mr_res["payoff_matrix"],
            eval_mr["strategy"],
            eval_mr["strategy"],
            n_rounds=10_000,
            seed=42,
        )
        st.info(
            f"Monte Carlo 10.000 ván với p={p_mix:.3f}: "
            f"mean = **{sim_mr['mean_payoff']:+.4f}** (lý thuyết = {sim_mr['theoretical_payoff']:+.4f})."
        )

    with col_mr_r:
        p_grid = np.linspace(0.0, 1.0, 201)
        line_12 = 5.0 * p_grid - 3.0
        line_24 = 4.0 - 7.0 * p_grid
        worst_mr = np.maximum(np.maximum(line_12, line_24), 0.0)

        fig_mr = go.Figure()
        fig_mr.add_vrect(
            x0=fam["p_min"],
            x1=fam["p_max"],
            fillcolor="rgba(44, 160, 44, 0.18)",
            line_width=0,
            annotation_text="Đoạn cân bằng [4/7, 3/5]",
            annotation_position="top left",
        )
        fig_mr.add_trace(go.Scatter(x=p_grid, y=line_12, name="Gặp (1, 2): 5p - 3", line=dict(dash="dash")))
        fig_mr.add_trace(go.Scatter(x=p_grid, y=line_24, name="Gặp (2, 4): 4 - 7p", line=dict(dash="dot")))
        fig_mr.add_trace(
            go.Scatter(
                x=p_grid,
                y=worst_mr,
                name="max_j (A^T y)_j",
                line=dict(color="#d62728", width=3),
            )
        )
        fig_mr.add_trace(
            go.Scatter(
                x=[p_mix],
                y=[eval_mr["worst_case_payout"]],
                mode="markers",
                name="Điểm p đang chọn",
                marker=dict(size=12, color="#1f77b4"),
            )
        )
        fig_mr.update_layout(
            title="Vùng đáy bằng Minimax (đa nghiệm) trong trò chơi Morra",
            xaxis_title="Xác suất p chọn (1, 3) (với 1 - p chọn (2, 3))",
            yaxis_title="Kỳ vọng Row A trả cho Col B",
            height=410,
            margin=dict(l=30, r=20, t=45, b=35),
        )
        st.plotly_chart(fig_mr, width="stretch")


# ---------------------------------------------------------------------------
# TAB 4: EX 11.9 — HEADS I WIN, TAILS YOU LOSE
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Bài tập 11.9: Heads I Win — Tails You Lose (Nhìn trộm & Bluffing)")
    c_ht1, c_ht2, c_ht3 = st.columns(3)
    with c_ht1:
        w_val = st.slider("Tiền cược showdown W ($):", min_value=0.5, max_value=10.0, value=2.0, step=0.5, key="ht_w")
    with c_ht2:
        f_val = st.slider("Tiền phạt rút lui F ($):", min_value=0.5, max_value=5.0, value=1.0, step=0.5, key="ht_f")
    with c_ht3:
        ht_rounds = st.number_input(
            "Số ván mô phỏng:", min_value=500, max_value=50_000, value=10_000, step=1000, key="ht_rounds"
        )

    ht_res = solve_heads_tails(win_stake=w_val, fold_penalty=f_val)
    sol_ht = ht_res["solution_reduced"]

    hm1, hm2, hm3, hm4 = st.columns(4)
    hm1.metric("Giá trị trò chơi v*", f"{sol_ht.value:+.4f}", "Lợi thế Row A" if sol_ht.value < 0 else "Hòa (0)")
    hm2.metric("Giá trị thông tin |v*|", f"${ht_res['information_value']:.4f}/ván")
    hm3.metric("Xác suất A bluff khi Tails", f"{sol_ht.y_star[0]:.4f}")
    hm4.metric("Xác suất B theo (Stay)", f"{sol_ht.x_star[0]:.4f}")

    c_mat1, c_mat2 = st.columns(2)
    with c_mat1:
        st.markdown("**Ma trận đầy đủ 4x2 (trước khi khử):**")
        df_ht_full = pd.DataFrame(
            ht_res["payoff_full"],
            index=[
                f"{lbl} [BỊ THỐNG TRỊ]" if idx in ht_res["dominated_rows"] else lbl
                for idx, lbl in enumerate(ROW_STRATEGIES_FULL)
            ],
            columns=COL_STRATEGIES,
        )
        st.dataframe(df_ht_full, width="stretch")
    with c_mat2:
        st.markdown("**Ma trận rút gọn 2x2 (sau khi khử (F,S) & (F,F)):**")
        df_ht_red = pd.DataFrame(
            ht_res["payoff_reduced"],
            index=ROW_STRATEGIES_REDUCED,
            columns=COL_STRATEGIES,
        )
        st.dataframe(df_ht_red, width="stretch")

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        ratios = np.linspace(0.5, 5.0, 91)
        info_vals = [analytical_heads_tails(win_stake=r * f_val, fold_penalty=f_val)["information_value"] for r in ratios]
        bluff_probs = [analytical_heads_tails(win_stake=r * f_val, fold_penalty=f_val)["bluff_prob_on_tails"] for r in ratios]

        fig_sens = go.Figure()
        fig_sens.add_trace(go.Scatter(x=ratios, y=info_vals, name="Giá trị thông tin |v*| / F", line=dict(color="#1f77b4", width=3)))
        fig_sens.add_trace(
            go.Scatter(
                x=ratios,
                y=bluff_probs,
                name="Xác suất bluff khi Tails y1*",
                yaxis="y2",
                line=dict(color="#ff7f0e", width=2, dash="dash"),
            )
        )
        fig_sens.add_vline(x=w_val / f_val, line_dash="dot", line_color="#2ca02c", annotation_text=f"W/F = {w_val/f_val:.2f}")
        fig_sens.update_layout(
            title="Độ nhạy giá trị thông tin & tần suất bluff theo tỷ lệ W/F",
            xaxis_title="Tỷ số W / F",
            yaxis=dict(title="Giá trị thông tin |v*|"),
            yaxis2=dict(title="Xác suất bluff y1*", overlaying="y", side="right", range=[0.0, 1.05]),
            height=360,
            margin=dict(l=30, r=30, t=45, b=35),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig_sens, width="stretch")

    with col_g2:
        sim_opt = simulate_matrix_game(
            ht_res["payoff_reduced"], sol_ht.x_star, sol_ht.y_star, n_rounds=int(ht_rounds), seed=42
        )
        sim_honest = simulate_matrix_game(
            ht_res["payoff_reduced"], np.array([0.0, 1.0]), np.array([0.0, 1.0]), n_rounds=int(ht_rounds), seed=99
        )
        fig_conv = go.Figure()
        fig_conv.add_trace(
            go.Scatter(
                x=sim_opt["trace_rounds"],
                y=sim_opt["trace_running_mean"],
                name=f"Chiến lược tối ưu có Bluff (lý thuyết v*={sol_ht.value:+.3f})",
                line=dict(color="#2ca02c", width=2.5),
            )
        )
        fig_conv.add_trace(
            go.Scatter(
                x=sim_honest["trace_rounds"],
                y=sim_honest["trace_running_mean"],
                name="Không Bluff (S, F) gặp B phản ứng tối ưu Fold (0.0)",
                line=dict(color="#7f7f7f", width=2, dash="dash"),
            )
        )
        fig_conv.add_hline(y=sol_ht.value, line_dash="dot", line_color="#2ca02c")
        fig_conv.update_layout(
            title="Hội tụ Monte Carlo: Tác động của Bluffing lên lợi nhuận A",
            xaxis_title="Số ván chơi",
            yaxis_title="Trung bình tích lũy A trả cho B ($)",
            height=360,
            margin=dict(l=30, r=20, t=45, b=35),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig_conv, width="stretch")
