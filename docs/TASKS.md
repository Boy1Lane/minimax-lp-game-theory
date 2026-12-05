# Bảng Phân Công Chi Tiết & Tiêu Chí Nghiệm Thu (5 Thành Viên)

Tài liệu tham chiếu gốc: `game_theory.pdf` — **Chapter 11: Game Theory** (tr. 151–163, *R. J. Vanderbei, Linear Programming, 2014*).

## Quy tắc cốt lõi để làm việc song song không phụ thuộc

1. **Dùng Shared Contract `src/core` từ Ngày 0:**
   - TV1, TV3, TV4, TV5 gọi `from src.core import solve_matrix_game, verify_minimax_solution` với `method="scipy"` ngay từ đầu — **không phải chờ TV2 hoàn thành thuật toán Simplex từ đầu**.
   - TV2 tuân thủ đúng chữ ký `SolverProtocol` trong `src/core/interface.py` để khi xong chỉ cần đăng ký `"vanderbei_simplex"`.
2. **Định mức trang Báo cáo IEEE (`IEEEtran` 2 cột, Tiếng Việt):**
   - Yêu cầu giảng viên: **15–20 trang**. Mục tiêu an toàn của nhóm: **17–19 trang** (kể cả References).
   - Mỗi thành viên tự kiểm soát độ dài file `.tex` của mình đúng khung bên dưới.

---

## Phân bổ khối lượng & Đầu việc từng thành viên

### TV1 — `tv1/theory-minimax-geometry`
- **File sở hữu:**
  - Code & Test: `src/m1_theory_viz/`, `tests/test_m1.py`, `demo/pages/1_Theory_Geometry.py`
  - Báo cáo: `report/sections/sec1_intro.tex`, `report/sections/sec2_foundations.tex`, `report/sections/sec7_conclusion.tex`, `report/figures/m1/`, `report/bib/m1.bib`
- **Định mức trang:** ~3.5 – 4.0 trang (`Sec. I` + `Sec. II` + `Sec. VII` ghép cuối kỳ).
- **Nội dung lý thuyết & bài tập:**
  - Sec 1 (tr. 151–153): Định nghĩa trò chơi ma trận $m \times n$, chiến lược thuần vs. chiến lược hỗn hợp ($y, x \ge 0, e^T y = 1, e^T x = 1$), kỳ vọng $y^T A x$, Oẳn Tù Tì chuẩn & Altered PSR.
  - Sec 2 (tr. 153–155): Bài toán phòng thủ tốt nhất (11.1), suy ra cực tiểu đạt tại đỉnh/chiến lược thuần, thiết lập Primal LP (11.3) cho Column player và Dual LP (11.4) cho Row player.
  - Sec 3 lý thuyết (tr. 155): Chứng minh Định lý Minimax (Theorem 11.1) từ Đối ngẫu Mạnh (so sánh với tiếp cận Điểm bất động Brouwer 1928 của von Neumann), giá trị trò chơi $v^* = u^*$, trò chơi công bằng ($v^* = 0$), đối xứng ($A = -A^T$).
  - Ex 11.5: Điều kiện cần và đủ để $(r, s)$ đồng thời là chiến lược thuần tối ưu (điểm yên ngựa).
  - Ex 11.6: Chứng minh $\max_x \min_y y^T A x = \min_y \max_x y^T A x$ từ Theorem 11.1.
- **Sản phẩm Code & Demo:**
  - Chuyển đổi tự động ma trận $A$ sang công thức LP (11.3) & (11.4) dạng LaTeX; hàm kiểm tra điểm yên ngựa và tính đối xứng.
  - Trực quan hóa bao dưới $v(x) = \min_i (Ax)_i$ trên đơn hình $\Delta_1$ (2D cho game $m \times 2$) và $\Delta_2$ (3D/contour cho Altered PSR $3 \times 3$).
  - Mô phỏng Monte Carlo $N$ ván Altered PSR kiểm chứng hội tụ về $v^* = -16/102$ và minh họa bài toán phí tham gia trò chơi (tr. 152).

---

### TV2 — `tv2/simplex-dictionary-dominance`
- **File sở hữu:**
  - Code & Test: `src/m2_simplex_dominance/`, `tests/test_m2.py`, `demo/pages/2_Simplex_Dominance.py`
  - Báo cáo: `report/sections/sec3_algorithms.tex`, `report/figures/m2/`, `report/bib/m2.bib`
- **Định mức trang:** ~3.5 – 4.0 trang.
- **Nội dung lý thuyết & bài tập:**
  - Sec 3 thuật toán (tr. 155–157): Xử lý 2 điểm phi chuẩn của LP trò chơi: (i) khử ràng buộc $e^T x = 1$ bằng $x_n = 1 - \sum_{j=1}^{n-1} x_j$ và tái sử dụng $x_n$ làm biến bù; (ii) đưa biến tự do $v$ vào cơ sở bằng bước xoay tùy ý (tránh chia cho 0) rồi loại bỏ hàng $v = \xi$.
  - Trình bày đầy đủ chuỗi bảng từ điển Simplex của Altered PSR tới từ điển tối ưu nhân mẫu chung $102$: $x^* = [40, 36, 26]^T/102$, $y^* = [62, 27, 13]^T/102$, $v^* = -16/102$ (và giải thích cách đọc $y^*$ qua tính bù yếu của $x_4, x_5, x_6$).
  - Ex 11.3 (tr. 161): Chứng minh 2 định lý khử hàng thống trị (a) và cột bị thống trị (b); thực hiện khử lặp IEDS rút gọn ma trận $4 \times 5$ trong sách về $2 \times 2$ và giải nghiệm tối ưu.
- **Sản phẩm Code & Demo:**
  - Cài đặt từ đầu **Vanderbei Simplex Dictionary** dùng số hữu tỷ chính xác `fractions.Fraction` (Phase I + Bland's rule chống lặp vòng + ghi lịch sử từng bảng từ điển), đăng ký `"vanderbei_simplex"` vào `src/core/solvers.py`.
  - Bộ tiền xử lý **IEDS (Iterated Elimination of Dominated Strategies)** ghi vết chi tiết từng bước loại hàng/cột và giải Ex 11.3.
  - Benchmark so sánh thời gian & số pivot giữa Custom Exact Simplex (`Fraction`), `SciPy HiGHS`, và `IEDS + Solver` trên kích thước $3 \times 3 \to 100 \times 100$.
  - Trang Demo *Simplex Dictionary & Dominance Stepper* cho phép bấm từng bước xoay pivot và khử thống trị trực tiếp.

---

### TV3 — `tv3/kuhn-poker-bluffing`
- **File sở hữu:**
  - Code & Test: `src/m3_kuhn_poker/`, `tests/test_m3.py`, `demo/pages/3_Kuhn_Poker_Arena.py`
  - Báo cáo: `report/sections/sec4_kuhn_poker.tex`, `report/figures/m3/`, `report/bib/m3.bib`
- **Định mức trang:** ~3.0 – 3.5 trang.
- **Nội dung lý thuyết & bài tập:**
  - Sec 4 (tr. 157–161): Mô hình Kuhn Simplified Poker (bộ bài $\{1, 2, 3\}$, ante $\$1$, bet $\$1$, 5 kịch bản kết thúc), không gian chiến lược thuần $3^3 \times 4^3 = 27 \times 64 = 1{,}728$ cặp, tính kỳ vọng trên 6 hoán vị chia bài (tái hiện bảng tr. 159).
  - Rút gọn 2 vòng theo tính lý trí ($1{,}728 \to 12 \times 8 = 96 \to 8 \times 4 = 32$), xây dựng ma trận $8 \times 4$ (tr. 160).
  - Giải nghiệm $y^* = [1/2, 0, 0, 1/3, 0, 0, 0, 1/6]^T$, $x^* = [2/3, 0, 0, 1/3]^T$, giá trị $v^* = 1/18$. Phân tích ý nghĩa toán học của **Bluffing** (tố láo khi cầm 1) và **Underbidding** (giấu bài khi cầm 3), cùng họ đa nghiệm tối ưu tham số hóa theo tần suất bluff $\alpha \in [0, 1/3]$ (Kuhn 1950).
  - Ex 11.4 (tr. 161): Giải Simplified Poker với ante $\$2$, bet $\$1$; mở rộng phân tích độ nhạy theo tỷ lệ $r = \text{bet}/\text{ante}$.
- **Sản phẩm Code & Demo:**
  - Bộ sinh tự động ma trận Kuhn Poker theo tham số `(ante, bet)` ở cả hai dạng: đầy đủ $27 \times 64$ và rút gọn $8 \times 4$; kiểm chứng LP của hai ma trận cho cùng $v^*$.
  - Phân tích độ nhạy $r = \text{bet}/\text{ante} \in [0.1, 5.0]$ và giải chi tiết Ex 11.4.
  - Trang Demo *Human vs. Minimax Poker Bot*: chơi trực tiếp với Bot dùng chiến lược tối ưu LP, theo dõi lãi/lỗ tích lũy so với $v^*$ và bật *X-Ray* xem bài + tỷ lệ bluff của Bot.

---

### TV4 — `tv4/classic-games-benchmarks`
- **File sở hữu:**
  - Code & Test: `src/m4_classic_games/`, `tests/test_m4.py`, `demo/pages/4_Classic_Games_Lab.py`
  - Báo cáo: `report/sections/sec5_classic_benchmarks.tex`, `report/figures/m4/`, `report/bib/m4.bib`
- **Định mức trang:** ~3.0 – 3.5 trang.
- **Nội dung lý thuyết & bài tập:**
  - Ex 11.1 (Matching Coins — Nickel/Dime): Giải trường hợp $(5, 10)$ và chứng minh công thức nghiệm đóng tổng quát cho mệnh giá $(a, b)$; xác định người chơi có lợi thế.
  - Ex 11.2 (The 1-to-100 Number Game): Mô hình hóa ma trận $100 \times 100$; chứng minh hiện tượng **tập hỗ trợ tối ưu cực thưa và bất biến** (chỉ tập trung ở vài số nhỏ nhất) ngay cả khi mở rộng $N \in \{10, 50, 100, 500, 1000\}$.
  - Ex 11.8 (The Game of Morra): Liệt kê 4 chiến lược thuần hợp lệ, lập ma trận phản đối xứng $4 \times 4$, thiết lập LP cho Row player, chứng minh $v^* = 0$ và tìm tập nghiệm tối ưu.
  - Ex 11.9 (Heads I Win — Tails You Lose): Liệt kê chiến lược khả kiểm khi người A được nhìn trộm đồng xu, khử các hàng bị thống trị, thiết lập và giải LP tìm chiến lược bluff tối ưu, thảo luận định lượng câu hỏi (f) của sách về giá trị thông tin và tính thú vị của trò chơi.
- **Sản phẩm Code & Demo:**
  - 4 module sinh ma trận + đối chiếu nghiệm giải tích và nghiệm LP: `matching_coins.py`, `number_game.py`, `morra.py`, `heads_tails_peek.py`.
  - Thí nghiệm độ mở rộng thời gian giải và heatmap phân bố tập hỗ trợ cho Ex 11.2 theo $N$.
  - Trang Demo *Classical Zero-Sum Games Lab*: chọn 1 trong 4 trò chơi, chỉnh tham số ($a, b, N$, tiền thưởng/phạt nhìn trộm), xem heatmap ma trận, phân phối xác suất tối ưu và mô phỏng Monte Carlo $10{,}000$ ván.

---

### TV5 — `tv5/bimatrix-lcp-security`
- **File sở hữu:**
  - Code & Test: `src/m5_bimatrix_lcp/`, `tests/test_m5.py`, `demo/pages/5_Bimatrix_LCP_Security.py`
  - Báo cáo: `report/sections/sec6_bimatrix_lcp.tex`, `report/figures/m5/`, `report/bib/m5.bib`
- **Định mức trang:** ~3.5 – 4.0 trang.
- **Nội dung lý thuyết & bài tập:**
  - Ex 11.7 (tr. 161–162, Eq. 11.5): Định nghĩa Cân bằng Nash cho trò chơi hai ma trận chi phí $(A, B)$; chứng minh trọn vẹn 3 câu **(a)** giả sử $A, B > 0$ không mất tổng quát, **(b)** Cân bằng Nash $\implies$ nghiệm LCP (11.5), và **(c)** nghiệm LCP (11.5) $\implies$ Cân bằng Nash.
  - Trình bày thuật toán **Lemke–Howson** (gợi ý ở Exercise 18.7) và so sánh Zero-Sum LP ($\mathsf{P}$, giá trị duy nhất) vs. General-Sum LCP ($\mathsf{PPAD}$-complete, đa cân bằng Nash, *Price of Anarchy*).
  - **Ứng dụng mở rộng:** Mô hình hóa **Attacker–Defender Network Security Game** ở cả hai phiên bản tổng bằng 0 (LP) và tổng khác 0 (LCP).
- **Sản phẩm Code & Demo:**
  - Bộ chuyển đổi Bimatrix $\to$ LCP (dịch dương $A, B > 0$, lập hệ Eq. 11.5, kiểm tra phần dư điều kiện bù $y_i w_i, x_j z_j$).
  - Bộ giải **Lemke–Howson / Support Enumeration** tìm Cân bằng Nash; thực nghiệm trên *Prisoner's Dilemma*, *Battle of the Sexes*, *Chicken*, *Security Game*, và kiểm thử chéo trường hợp $B = -A$ khớp `solve_matrix_game`.
  - Trang Demo *Bimatrix Nash & Security Game Explorer*: nhập $(A, B)$ hoặc tùy chỉnh hệ thống mục tiêu an ninh mạng, hiển thị các điểm Nash, phần dư LCP và so sánh trực quan LP vs. LCP.

---

## Tiêu chí nghiệm thu chung (Definition of Done)

- [ ] `pytest -v` pass 100% trên toàn bộ `test_core.py` và `test_m1.py`..`test_m5.py`.
- [ ] `streamlit run demo/app.py` chạy mượt cả 5 trang demo, không văng exception.
- [ ] `report/main.tex` biên dịch PDF thành công không lỗi, tổng số trang nằm trong khoảng **15–20 trang** chuẩn `IEEEtran` 2 cột, không tràn lề (`Overfull \hbox`).
- [ ] Toàn bộ kết quả số và hình vẽ đưa vào báo cáo đều được sinh ra từ code trong `src/` (có thể tái lập lại được).
