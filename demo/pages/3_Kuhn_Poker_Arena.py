"""Trang Demo TV3 — Kuhn Simplified Poker, Bluffing/Underbidding & Ex 11.4."""

from pathlib import Path
import sys

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


st.set_page_config(page_title="TV3: Kuhn Poker Arena", page_icon="🃏", layout="wide")

st.title("TV3 — Kuhn Simplified Poker Arena & Phân tích Bluffing")
st.caption("Nhánh Git: `tv3/kuhn-poker-bluffing` • Thư mục: `src/m3_kuhn_poker/`")

st.info(
    "Trang khung Ngày 0 cho Thành viên 3. Thực hiện công việc trên nhánh "
    "`tv3/kuhn-poker-bluffing` và gọi `solve_matrix_game` từ `src.core`."
)

st.markdown(
    """
### Checklist tính năng sẽ triển khai ở đây
- [ ] Trò chơi tương tác **Human vs. Minimax Poker Bot** (tùy chỉnh `ante`, `bet`, chế độ X-Ray soi bài & xác suất bluff).
- [ ] Sinh & đối chiếu ma trận đầy đủ $27 \\times 64$ vs. ma trận rút gọn $8 \\times 4$ (kiểm chứng $v^* = 1/18$).
- [ ] Giải Ex 11.4 (`ante = 2, bet = 1`) và đồ thị độ nhạy theo tỷ lệ $r = \\text{bet}/\\text{ante}$.
"""
)
