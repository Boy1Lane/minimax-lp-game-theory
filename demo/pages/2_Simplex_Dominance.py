"""Trang Demo TV2 — Simplex Dictionary từ đầu, Dominance (Ex 11.3) & Benchmark."""

from pathlib import Path
import sys

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


st.set_page_config(page_title="TV2: Simplex & Dominance", page_icon="🧮", layout="wide")

st.title("TV2 — Simplex Dictionary (`Fraction`), Khử Thống Trị & Benchmark")
st.caption("Nhánh Git: `tv2/simplex-dictionary-dominance` • Thư mục: `src/m2_simplex_dominance/`")

st.info(
    "Trang khung Ngày 0 cho Thành viên 2. Thực hiện công việc trên nhánh "
    "`tv2/simplex-dictionary-dominance` và đăng ký solver `vanderbei_simplex` vào `src.core`."
)

st.markdown(
    """
### Checklist tính năng sẽ triển khai ở đây
- [ ] Trình mô phỏng từng bước xoay bảng từ điển (Simplex Dictionary Stepper) dùng `fractions.Fraction`.
- [ ] Nhật ký khử hàng/cột thống trị lặp (IEDS) cho ma trận tùy chọn & Ex 11.3 ($4 \\times 5 \\to 2 \\times 2$).
- [ ] Đối chiếu bảng từ điển cuối nhân mẫu chung $102$ của Altered PSR (tr. 157).
- [ ] Biểu đồ benchmark tốc độ & độ chính xác giữa `vanderbei_simplex`, `scipy`, và `IEDS + Solver`.
"""
)
