"""Trang chủ ứng dụng Demo Seminar LP & Game Theory (Streamlit Multi-page)."""

from pathlib import Path
import sys

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core import list_solvers, solve_matrix_game, verify_minimax_solution


st.set_page_config(
    page_title="LP & Game Theory Studio",
    page_icon="♟️",
    layout="wide",
)

st.title("Quy hoạch Tuyến tính & Lý thuyết Trò chơi (Vanderbei — Chương 11)")
st.caption(
    "Ứng dụng minh họa trực quan cho Seminar Nhóm 5 thành viên • Báo cáo chuẩn IEEEtran (Tiếng Việt)"
)

st.markdown(
    """
### Quy ước ký hiệu toán học chuẩn (Khóa cố định)
- Ma trận trả thưởng $A = [a_{ij}] \\in \\mathbb{R}^{m \\times n}$ biểu diễn số tiền **Người chơi Hàng ($y$)** trả cho **Người chơi Cột ($x$)**.
- **Row player ($y$):** Minimizer ($\\min_y \\max_x y^T A x$ — giải LP đối ngẫu 11.4).
- **Column player ($x$):** Maximizer ($\\max_x \\min_y y^T A x$ — giải LP gốc 11.3).
- **Kỳ vọng trả thưởng:** $y^T A x$.
- **Ngoại lệ Bài tập 11.7 (Bimatrix Games):** Cặp ma trận chi phí $(A, B)$ — cả hai người chơi đều tối thiểu hóa chi phí của mình (trường hợp tổng bằng 0 tương ứng với $B = -A$).
"""
)

st.divider()
st.subheader("Kiểm chứng nhanh Shared Contract (`src.core`) — Altered Paper–Scissors–Rock")

ALTERED_PSR = [
    [0.0, 1.0, -2.0],
    [-3.0, 0.0, 4.0],
    [5.0, -6.0, 0.0],
]

col_left, col_right = st.columns([1, 1.4])
with col_left:
    st.markdown("**Ma trận trả thưởng $A$ (Vanderbei, tr. 152):**")
    st.code("[[0, 1, -2], [-3, 0, 4], [5, -6, 0]]", language="python")
    available = list_solvers()
    selected_solver = st.selectbox("Chọn Solver đã đăng ký:", available, index=0)
    run_btn = st.button("Giải bằng Shared Contract", type="primary")

with col_right:
    if run_btn:
        try:
            sol = solve_matrix_game(ALTERED_PSR, method=selected_solver)
            check = verify_minimax_solution(
                ALTERED_PSR, sol.x_star, sol.y_star, sol.value
            )
            st.success(
                f"Giá trị trò chơi $v^* = {sol.value:.8f}$ (Kỳ vọng sách: $-16/102 \\approx -0.15686275$)"
            )
            st.write("**Column player $x^*$ (Maximizer):**", sol.x_star.round(6).tolist())
            st.write("**Row player $y^*$ (Minimizer):**", sol.y_star.round(6).tolist())
            st.json(check)
        except ImportError as exc:
            st.warning(
                f"Chưa cài đủ thư viện tính toán (`numpy`/`scipy`): {exc}. "
                "Hãy chạy `pip install -r requirements.txt` trong `.venv`."
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Lỗi khi chạy solver: {exc}")
    else:
        st.info(
            "Bấm nút **Giải bằng Shared Contract** để kiểm tra kết nối `src/core` "
            "và đối chiếu nghiệm Altered PSR với trang 157 trong giáo trình."
        )

st.divider()
st.subheader("Danh sách 5 trang Demo theo từng thành viên")
st.markdown(
    """
Chọn từng trang ở thanh điều hướng bên trái (Sidebar):
1. **Theory & Geometry (`TV1`)** — `tv1/theory-minimax-geometry`: Mô hình hóa LP, Minimax, hình học $\\Delta_1/\\Delta_2$ & Monte Carlo.
2. **Simplex & Dominance (`TV2`)** — `tv2/simplex-dictionary-dominance`: Simplex Dictionary phân số chính xác, Ex 11.3 & Benchmark.
3. **Kuhn Poker Arena (`TV3`)** — `tv3/kuhn-poker-bluffing`: Đấu trực tiếp với Minimax Poker Bot, Bluffing & Ex 11.4.
4. **Classic Games Lab (`TV4`)** — `tv4/classic-games-benchmarks`: Matching Coins, 1–100 Game (độ thưa), Morra & Peek Coin.
5. **Bimatrix LCP & Security (`TV5`)** — `tv5/bimatrix-lcp-security`: Ex 11.7 Nash $\\leftrightarrow$ LCP, Lemke–Howson & Security Game.
"""
)
