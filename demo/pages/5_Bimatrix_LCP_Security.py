"""Trang Demo TV5 — Bimatrix Games, LCP Nash (Ex 11.7) & Security Game."""

from pathlib import Path
import sys

import numpy as np
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core import solve_matrix_game
from src.m5_bimatrix_lcp.lcp import lcp_residuals, nash_to_lcp, shift_positive
from src.m5_bimatrix_lcp.lemke_howson import lemke_howson
from src.m5_bimatrix_lcp.presets import PRESETS
from src.m5_bimatrix_lcp.security import (
    ATTACKER_VALUES, DEFENDER_VALUES, TARGETS, compare)
from src.m5_bimatrix_lcp.support_enum import support_enumeration

st.set_page_config(page_title="TV5: Bimatrix & Security", page_icon="🛡️", layout="wide")
st.title("TV5 — Trò chơi Bimatrix, LCP Cân bằng Nash & Security Game")
st.caption("A, B là ma trận chi phí: cả hai người chơi đều muốn giảm chi phí.")


def fmt(v):
    return "[" + ", ".join(f"{t:.4f}" for t in v) + "]"


def show_equilibria(A, B):
    Ap, Bp, _, _ = shift_positive(A, B)
    table = []
    for x, y in support_enumeration(A, B):
        res = lcp_residuals(Ap, Bp, *nash_to_lcp(Ap, Bp, x, y))
        table.append({"y (hàng)": fmt(y), "x (cột)": fmt(x),
                      "Chi phí hàng": float(y @ A @ x),
                      "Chi phí cột": float(y @ B @ x),
                      "Phần dư LCP": f"{max(res.values()):.1e}"})
    st.subheader(f"Cân bằng Nash (Support Enumeration): {len(table)}")
    st.dataframe(table, hide_index=True)


tab_game, tab_security = st.tabs(["Bimatrix Game", "Security Game"])

with tab_game:
    name = st.selectbox("Chọn game", [*PRESETS, "Tự nhập"])
    if name == "Tự nhập":
        c1, c2 = st.columns(2)
        m = int(c1.number_input("Số hàng", 2, 6, 2))
        n = int(c2.number_input("Số cột", 2, 6, 2))
        A0, B0 = np.zeros((m, n)), np.zeros((m, n))
    else:
        A0, B0 = PRESETS[name]["A"], PRESETS[name]["B"]
        st.write("Hành động:", ", ".join(PRESETS[name]["actions"]))
    c1, c2 = st.columns(2)
    c1.write("Ma trận A (người hàng)")
    A = np.asarray(c1.data_editor(A0.astype(float), key=f"A_{name}_{A0.shape}"), float)
    c2.write("Ma trận B (người cột)")
    B = np.asarray(c2.data_editor(B0.astype(float), key=f"B_{name}_{B0.shape}"), float)

    if not (np.isfinite(A).all() and np.isfinite(B).all()):
        st.error("Ma trận còn ô trống.")
    else:
        show_equilibria(A, B)

        st.subheader("Lemke–Howson")
        label = st.selectbox("Nhãn bỏ", range(sum(A.shape)))
        x, y, steps = lemke_howson(A, B, label)
        st.write(f"y = {fmt(y)}, x = {fmt(x)}, số bước pivot: {steps}")

        if np.allclose(B, -A):
            lp = solve_matrix_game(A)
            st.subheader("Đối chiếu LP (B = -A)")
            st.write(f"v* = {lp.value:.6f}, y* = {fmt(lp.y_star)}, x* = {fmt(lp.x_star)}")

with tab_security:
    st.write("Hàng: mục tiêu được bảo vệ. Cột: mục tiêu bị tấn công.")
    defender, attacker = [], []
    for col, target, d, a in zip(st.columns(3), TARGETS, DEFENDER_VALUES, ATTACKER_VALUES):
        defender.append(col.slider(f"{target}: thiệt hại phòng thủ", 1, 20, d))
        attacker.append(col.slider(f"{target}: lợi ích tấn công", 1, 20, a))
    penalty = st.slider("Mức phạt khi bị bắt", 0.0, 10.0, 2.0)

    result = compare(defender, attacker, penalty)
    lp = result["lp"]
    st.subheader("Tổng bằng 0 (LP)")
    st.write(f"y* = {fmt(lp.y_star)}, x* = {fmt(lp.x_star)}, v* = {lp.value:.4f}")
    st.subheader("Tổng khác 0 (LCP)")
    show_equilibria(result["A"], result["B"])
    st.metric("Chi phí thủ nếu dùng y* của LP (kẻ tấn công quan sát được)",
              f"{result['naive_cost']:.4f}")
