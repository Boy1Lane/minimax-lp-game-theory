"""TV3 — interactive, simulated Kuhn Poker and LP analysis."""

from dataclasses import asdict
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

from src.m3_kuhn_poker import (
    behavioral_probabilities, compare_forms, equilibrium_family,
    pure_strategies, sensitivity, start_round,
)

st.set_page_config(page_title="Kuhn Poker Arena", page_icon="♠️", layout="wide")
st.title("Kuhn Poker Arena")
st.caption("Thành viên 3 · Quy hoạch tuyến tính & Minimax · Không dùng tiền thật.")

with st.sidebar:
    st.header("Thiết lập ván chơi")
    ante = st.number_input("Ante (điểm)", min_value=0.1, max_value=100.0, value=1.0, step=0.5)
    bet = st.number_input("Bet (điểm)", min_value=0.1, max_value=100.0, value=1.0, step=0.5)
    human = st.radio("Vai trò của bạn", ["A", "B"], format_func=lambda x: "A — đi trước" if x == "A" else "B — đi sau")
    xray = st.toggle("X-Ray: xem bài và chiến lược bot", value=False)
    reset = st.button("Đặt lại thống kê", use_container_width=True)

@st.cache_data(show_spinner=False)
def get_comparison(a, b):
    return compare_forms(a, b)

@st.cache_data(show_spinner=False)
def get_sensitivity():
    return pd.DataFrame([asdict(p) for p in sensitivity()])

comparison = get_comparison(ante, bet)
solution = comparison["reduced"]
key = (ante, bet, human)
if reset or st.session_state.get("m3_config") != key:
    st.session_state.m3_config = key
    st.session_state.m3_round = None
    st.session_state.m3_records = []

def fmt_fraction(p):
    return str(Fraction(float(p)).limit_denominator(10000))

def new_round():
    st.session_state.m3_round = start_round(solution, ante, bet, human)
    st.session_state.m3_round.xray_seen = xray

def act(action):
    round_ = st.session_state.m3_round
    round_.xray_seen |= xray
    round_.human_action(action)
    if round_.result is not None:
        st.session_state.m3_records.append({"profit": round_.human_profit, "xray": round_.xray_seen})

tab_arena, tab_matrix, tab_sensitivity = st.tabs(["Đấu Bot Minimax", "Ma trận & nghiệm LP", "Bài 11.4 & độ nhạy"])

with tab_arena:
    st.markdown("Hai người nhận hai lá khác nhau từ {1, 2, 3}. Mỗi người góp ante; nếu cùng tố, lá cao hơn thắng cả ante và bet của đối phương. Nếu bỏ bài, người tố thắng ante.")
    human_value = solution.value if human == "B" else -solution.value
    records = st.session_state.m3_records
    profits = np.array([rec["profit"] for rec in records], dtype=float)
    a, b, c = st.columns(3)
    a.metric("Số ván đã chơi", len(profits))
    b.metric("Lãi/lỗ tích lũy", f"{profits.sum():+.2f} điểm")
    c.metric("Mốc minimax mỗi ván", f"{human_value:+.4f} điểm")
    round_ = st.session_state.m3_round
    if round_ is not None and round_.result is None:
        round_.xray_seen |= xray

    left, right = st.columns(2)
    with left:
        st.subheader(f"Bạn · Người {human}")
        st.markdown(f"## {'🂠' if round_ is None else round_.human_card}")
    with right:
        st.subheader(f"Bot · Người {'B' if human == 'A' else 'A'}")
        reveal = round_ is not None and (xray or round_.result is not None)
        st.markdown(f"## {round_.bot_card if reveal else '🂠'}")

    if round_ is None or round_.result is not None:
        if round_ is not None:
            if round_.human_profit > 0:
                st.success(f"Bạn thắng {round_.human_profit:.2f} điểm.")
            else:
                st.error(f"Bạn thua {-round_.human_profit:.2f} điểm.")
        st.button("Chia bài mới", type="primary", on_click=new_round)
    else:
        st.info("Đến lượt bạn.")
        pass_label, bet_label = ("Bỏ bài", "Theo tố") if round_.history and round_.history[-1] == "bet" else ("Check", "Tố")
        a, b = st.columns(2)
        a.button(pass_label, use_container_width=True, on_click=act, args=("pass",))
        b.button(bet_label, use_container_width=True, type="primary", on_click=act, args=("bet",))
    if round_ is not None:
        labels = []
        for i, action in enumerate(round_.history):
            actor = "B" if i == 1 else "A"
            facing_bet = i > 0 and round_.history[i-1] == "bet"
            label = ("Theo tố" if facing_bet else "Tố") if action == "bet" else ("Bỏ bài" if facing_bet else "Check")
            labels.append(f"{actor}: {label}")
        st.write("**Diễn biến:** " + (" → ".join(labels) if labels else "Chưa có hành động"))

    if xray:
        bot_side = "B" if human == "A" else "A"
        weights = solution.x_star if bot_side == "B" else solution.y_star
        behavior = behavioral_probabilities(weights, bot_side)
        prob = behavior["bet_after_check" if bot_side == "B" else "open_bet"][0]
        st.warning(f"X-Ray tiết lộ thông tin riêng. Bot bluff với lá 1: {prob:.1%}. Ván bật X-Ray không phải kiểm chứng chơi công bằng.")
        if round_ is not None:
            st.write(f"Kế hoạch thuần đã lấy mẫu: {round_.bot_plan}")
        st.dataframe(pd.DataFrame(behavior, index=[1, 2, 3]).rename_axis("Lá bài").style.format("{:.1%}", na_rep="—"), use_container_width=True)
    if len(profits):
        n = np.arange(len(profits) + 1)
        fig = go.Figure([
            go.Scatter(x=n, y=np.r_[0, profits.cumsum()], name="Lãi/lỗ thực tế", mode="lines+markers"),
            go.Scatter(x=n, y=n*human_value, name="Mốc nếu cả hai chơi minimax", line=dict(dash="dash")),
        ])
        fig.update_layout(xaxis_title="Số ván", yaxis_title="Điểm tích lũy", height=340, margin=dict(l=0,r=0,t=16,b=0))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Mốc lý thuyết là kỳ vọng khi cả hai tối ưu, không bảo đảm lợi nhuận mỗi ván. Có {sum(rec['xray'] for rec in records)} ván X-Ray.")

with tab_matrix:
    st.subheader("27 × 64 → 12 × 8 → 8 × 4")
    c1, c2, c3 = st.columns(3)
    c1.metric("LP đầy đủ", f"{comparison['full'].value:+.8f}")
    c2.metric("LP rút gọn", f"{solution.value:+.8f}")
    c3.metric("Chênh lệch", f"{comparison['value_gap']:.2e}")
    if comparison["lifted_check"]["is_valid"]:
        st.success("Nghiệm rút gọn sau khi bổ sung xác suất 0 vẫn thỏa minimax trong ma trận đầy đủ.")
    else:
        st.error("Không đạt kiểm chứng minimax khi mở rộng nghiệm.")
    rows, cols = pure_strategies()
    st.dataframe(pd.DataFrame(comparison["reduced_matrix"], index=list(map(str,rows)), columns=list(map(str,cols))).style.format("{:+.4f}"), use_container_width=True)
    with st.expander("Ma trận 27 × 64"):
        rows0, cols0 = pure_strategies(0)
        st.dataframe(pd.DataFrame(comparison["full_matrix"], index=list(map(str,rows0)), columns=list(map(str,cols0))), use_container_width=True)
    a, b = st.columns(2)
    for panel, title, plans, weights in [(a,"A — minimizer",rows,solution.y_star),(b,"B — maximizer",cols,solution.x_star)]:
        with panel:
            st.write(f"**{title}**")
            st.dataframe(pd.DataFrame({"Chiến lược": list(map(str,plans)), "Xác suất": list(map(fmt_fraction,weights))}), hide_index=True, use_container_width=True)
            st.bar_chart(pd.Series(weights, index=list(map(str,plans))))
    st.markdown("**Bluffing:** tố khi cầm lá 1. **Underbidding:** A check khi cầm lá 3, chờ đối thủ tố. LP có thể chọn các nghiệm khác nhau dù cùng giá trị.")
    if np.isclose(ante, bet, rtol=0, atol=1e-12):
        alpha = st.slider("Họ cân bằng: xác suất A bluff khi cầm lá 1", min_value=0., max_value=1/3, value=1/6, step=1/300)
        family = equilibrium_family(alpha, ante, bet)
        p = behavioral_probabilities(family.y_star,"A")
        st.write(f"A tố lá 3: {p['open_bet'][2]:.1%} · A theo tố với lá 2 sau check: {p['call_after_check'][1]:.1%} · Giá trị: {family.value:.6f}")

with tab_sensitivity:
    st.subheader("Exercise 11.4 — ante 2, bet 1")
    example = get_comparison(2.,1.)["reduced"]
    st.metric("Giá trị A trả B", f"{fmt_fraction(example.value)} điểm/ván")
    st.write("y* =", list(map(fmt_fraction,example.y_star)), " · x* =", list(map(fmt_fraction,example.x_star)))
    st.caption("B đi sau có lợi thế trung bình 1/30 điểm/ván ở cân bằng. Khi thay đổi tỷ lệ, chuẩn hóa ante=1.")
    frame = get_sensitivity()
    fig = go.Figure(go.Scatter(x=frame.ratio, y=frame.value_per_ante, name="v*/ante", line=dict(color="#2467b2")))
    fig.add_vline(x=1, line_dash="dot")
    fig.add_vline(x=2, line_dash="dot")
    fig.update_layout(height=300, xaxis_title="r = bet/ante", yaxis_title="v*/ante", margin=dict(l=0,r=0,t=12,b=0))
    st.plotly_chart(fig, use_container_width=True)
    fig = go.Figure()
    for side, label, color, boundary in [("col","B: tố lá 1 sau check","#cb6a24",2.), ("row","A: tố lá 1","#2467b2",1.)]:
        for condition, show in [(frame.ratio < boundary, True),(frame.ratio > boundary, False)]:
            fig.add_trace(go.Scatter(x=frame.ratio[condition],y=frame[f"{side}_bluff_min"][condition],name=label, legendgroup=side, showlegend=show,line=dict(color=color, dash="dash" if side == "row" else "solid")))
        row = frame[frame.ratio == boundary].iloc[0]
        fig.add_trace(go.Scatter(x=[boundary,boundary],y=[row[f"{side}_bluff_min"],row[f"{side}_bluff_max"]],showlegend=False,mode="lines+markers",line=dict(color=color,width=5)))
    fig.update_layout(height=330, xaxis_title="r = bet/ante", yaxis_title="Xác suất bluff", yaxis_tickformat=".0%", margin=dict(l=0,r=0,t=12,b=0))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Đoạn thẳng đứng là khoảng xác suất của toàn bộ nghiệm LP tối ưu (không phải sai số). Hai đường trùng nhau khi r < 1.")
    st.download_button("Tải dữ liệu độ nhạy CSV", frame.to_csv(index=False), "kuhn_poker_sensitivity.csv", "text/csv")
