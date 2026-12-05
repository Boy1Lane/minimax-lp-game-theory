"""Trang Demo TV1 — Nền tảng LP, Định lý Minimax, Hình học & Monte Carlo."""

from pathlib import Path
import sys

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


st.set_page_config(page_title="TV1: Theory & Geometry", page_icon="📐", layout="wide")

st.title("TV1 — Nền tảng LP, Định lý Minimax & Trực quan hóa Hình học")
st.caption("Nhánh Git: `tv1/theory-minimax-geometry` • Thư mục: `src/m1_theory_viz/`")

st.info(
    "Trang khung Ngày 0 cho Thành viên 1. Thực hiện công việc trên nhánh "
    "`tv1/theory-minimax-geometry` và giữ nguyên chữ ký từ `src.core`."
)

st.markdown(
    """
### Checklist tính năng sẽ triển khai ở đây
- [ ] Sinh tự động biểu diễn Primal LP (11.3) & Dual LP (11.4) dạng LaTeX từ ma trận $A$.
- [ ] Kiểm tra điểm yên ngựa thuần (Ex 11.5) và tính đối xứng $A = -A^T$.
- [ ] Vẽ đồ thị bao dưới $v(x) = \\min_i (Ax)_i$ trên $\\Delta_1$ (2D) và $\\Delta_2$ (3D/contour cho Altered PSR).
- [ ] Mô phỏng Monte Carlo kiểm chứng hội tụ về $v^* = -16/102$ và bài toán phí tham gia.
"""
)
