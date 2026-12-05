"""Trang Demo TV4 — 4 Trò chơi cổ điển (Ex 11.1, 11.2, 11.8, 11.9) & Độ thưa."""

from pathlib import Path
import sys

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


st.set_page_config(page_title="TV4: Classic Games Lab", page_icon="🎲", layout="wide")

st.title("TV4 — Phòng thí nghiệm 4 Trò chơi Tổng bằng 0 Kinh điển")
st.caption("Nhánh Git: `tv4/classic-games-benchmarks` • Thư mục: `src/m4_classic_games/`")

st.info(
    "Trang khung Ngày 0 cho Thành viên 4. Thực hiện công việc trên nhánh "
    "`tv4/classic-games-benchmarks` và gọi `solve_matrix_game` từ `src.core`."
)

st.markdown(
    """
### Checklist tính năng sẽ triển khai ở đây
- [ ] **Ex 11.1 — Matching Coins:** Giải trực tiếp theo $(a, b)$ và đối chiếu công thức nghiệm đóng.
- [ ] **Ex 11.2 — 1-to-N Number Game:** Heatmap ma trận $N \\times N$, phân bố tập hỗ trợ thưa & thí nghiệm mở rộng $N$.
- [ ] **Ex 11.8 — The Game of Morra:** Liệt kê chiến lược, ma trận $4 \\times 4$ và nghiệm cân bằng $v^* = 0$.
- [ ] **Ex 11.9 — Heads I Win, Tails You Lose:** Khử hàng thống trị, giải LP khi được nhìn trộm và mô phỏng 10.000 ván.
"""
)
