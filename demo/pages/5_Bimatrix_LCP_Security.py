"""Trang Demo TV5 — Bimatrix Games, LCP Nash (Ex 11.7) & Security Game."""

from pathlib import Path
import sys

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


st.set_page_config(page_title="TV5: Bimatrix & Security", page_icon="🛡️", layout="wide")

st.title("TV5 — Trò chơi Bimatrix, LCP Cân bằng Nash & Security Game")
st.caption("Nhánh Git: `tv5/bimatrix-lcp-security` • Thư mục: `src/m5_bimatrix_lcp/`")

st.info(
    "Trang khung Ngày 0 cho Thành viên 5. Thực hiện công việc trên nhánh "
    "`tv5/bimatrix-lcp-security` và đối chiếu trường hợp $B = -A$ với `src.core`."
)

st.markdown(
    """
### Checklist tính năng sẽ triển khai ở đây
- [ ] Chuyển đổi cặp ma trận chi phí $(A, B)$ sang hệ LCP chuẩn (Vanderbei Eq. 11.5) với phép dịch dương.
- [ ] Giải Cân bằng Nash bằng Lemke–Howson / Support Enumeration và kiểm tra phần dư điều kiện bù.
- [ ] Bộ preset kinh điển (*Prisoner's Dilemma*, *Battle of the Sexes*, *Chicken*) và kiểm chứng $B = -A$.
- [ ] Mô hình **Attacker–Defender Security Game** so sánh phiên bản tổng bằng 0 (LP) vs. tổng khác 0 (LCP).
"""
)
