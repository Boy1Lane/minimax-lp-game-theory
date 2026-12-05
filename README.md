# Minimax LP & Game Theory Studio

Dự án Seminar **Quy hoạch Tuyến tính (Linear Programming)** — Nhóm 5 thành viên, xây dựng dựa trên **Chương 11: Game Theory** (tr. 151–163) trong giáo trình *R. J. Vanderbei, Linear Programming: Foundations and Extensions (4th Ed., Springer, 2014)*.

Mục tiêu của repository:
1. **Báo cáo học thuật chuẩn IEEE (`IEEEtran` 2 cột, Tiếng Việt)** dài **15–20 trang** (mục tiêu an toàn: **17–19 trang**).
2. **Mã nguồn Python sạch, kiểm thử đầy đủ (`pytest`) và ứng dụng demo tương tác (`Streamlit`)** bám sát toàn bộ lý thuyết (Sections 1–4) và bài tập mở rộng (Exercises 11.1–11.9).

---

## Quy ước ký hiệu toán học (Khóa cố định từ Ngày 0)

Để đảm bảo 5 thành viên ghép bài báo cáo và mã nguồn không bị ngược dấu, toàn bộ dự án tuân thủ **chính xác quy ước trong Vanderbei (Chương 11)**:

- **Ma trận trả thưởng** $A = [a_{ij}] \in \mathbb{R}^{m \times n}$: phần tử $a_{ij}$ là số tiền **Người chơi Hàng (Row player, chiến lược hỗn hợp $y \in \Delta_m$)** **trả cho** **Người chơi Cột (Column player, chiến lược hỗn hợp $x \in \Delta_n$)**.
- **Vai trò tối ưu hóa:**
  - **Row player ($y$) = Minimizer**: $\min_y \max_x y^T A x$ (giải LP đối ngẫu $(11.4)$ để tối thiểu hóa mức thua tối đa $u$).
  - **Column player ($x$) = Maximizer**: $\max_x \min_y y^T A x$ (giải LP gốc $(11.3)$ để tối đa hóa mức thắng tối thiểu $v$).
  - **Kỳ vọng trả thưởng:** $y^T A x = \sum_{i=1}^m \sum_{j=1}^n y_i a_{ij} x_j$.
  - **Ví dụ kiểm chứng chuẩn (Altered Paper–Scissors–Rock, tr. 152 & 157):** Với
    $$A = \begin{bmatrix} 0 & 1 & -2 \\ -3 & 0 & 4 \\ 5 & -6 & 0 \end{bmatrix},$$
    ta có $x^* = \left[\frac{40}{102}, \frac{36}{102}, \frac{26}{102}\right]^T$, $y^* = \left[\frac{62}{102}, \frac{27}{102}, \frac{13}{102}\right]^T$, và giá trị trò chơi $v^* = -\frac{16}{102}$ (Row player có lợi thế, thắng trung bình $\approx 15.69$ xu/ván).
- **Ngoại lệ tường minh cho Bài tập 11.7 (Bimatrix Games):** Cặp ma trận $(A, B)$ biểu diễn **chi phí phải trả** của hai người chơi ($a_{ij}$ là tiền Row player trả, $b_{ij}$ là tiền Column player trả). Do đó **cả hai người chơi đều tối thiểu hóa chi phí**: $y^{*T} A x^* \le y^T A x^*$ và $y^{*T} B x^* \le y^{*T} B x$. Khi kiểm chứng trường hợp tổng bằng 0 tương ứng với ma trận trả thưởng $A$, đặt $B = -A$.

---

## Phân công nhánh công việc (5 thành viên song song)

| Thành viên | Branch Git | Phạm vi nội dung (`game_theory.pdf`) | Thư mục code & test | Trang Demo Streamlit | File LaTeX (`report/sections/`) |
|---|---|---|---|---|---|
| **TV1** | `tv1/theory-minimax-geometry` | Sec 1–3 (Lý thuyết), Ex 11.5, 11.6, Hình học & Monte Carlo | `src/m1_theory_viz/`, `tests/test_m1.py` | `demo/pages/1_Theory_Geometry.py` | `sec1_intro.tex`, `sec2_foundations.tex`, `sec7_conclusion.tex` |
| **TV2** | `tv2/simplex-dictionary-dominance` | Sec 3 (Simplex Dictionary từ đầu `Fraction`), Ex 11.3 (Dominance), Benchmark | `src/m2_simplex_dominance/`, `tests/test_m2.py` | `demo/pages/2_Simplex_Dominance.py` | `sec3_algorithms.tex` |
| **TV3** | `tv3/kuhn-poker-bluffing` | Sec 4 (Kuhn Simplified Poker, Bluffing/Underbidding), Ex 11.4, Độ nhạy `bet/ante` | `src/m3_kuhn_poker/`, `tests/test_m3.py` | `demo/pages/3_Kuhn_Poker_Arena.py` | `sec4_kuhn_poker.tex` |
| **TV4** | `tv4/classic-games-benchmarks` | Ex 11.1 (Matching Coins), 11.2 (1–100 Game & Sparsity), 11.8 (Morra), 11.9 (Peek Coin) | `src/m4_classic_games/`, `tests/test_m4.py` | `demo/pages/4_Classic_Games_Lab.py` | `sec5_classic_benchmarks.tex` |
| **TV5** | `tv5/bimatrix-lcp-security` | Ex 11.7 (Bimatrix Nash $\leftrightarrow$ LCP), Lemke–Howson, Security Game | `src/m5_bimatrix_lcp/`, `tests/test_m5.py` | `demo/pages/5_Bimatrix_LCP_Security.py` | `sec6_bimatrix_lcp.tex` |

Xem chi tiết đầu việc, định mức trang và tiêu chí nghiệm thu tại [docs/TASKS.md](docs/TASKS.md).

---

## Cấu trúc thư mục

```text
minimax-lp-game-theory/
├── README.md
├── requirements.txt
├── docs/
│   └── TASKS.md                     # Chi tiết đầu việc & checklist 5 thành viên
├── src/
│   ├── core/                        # Shared Contract (KHÓA — chỉ thay đổi khi cả nhóm duyệt)
│   │   ├── interface.py             # GameSolution, SolverProtocol
│   │   ├── solvers.py               # Registry + wrapper "scipy" dùng sẵn từ Ngày 0
│   │   └── validation.py            # Kiểm tra vector ngẫu nhiên & điều kiện Minimax
│   ├── m1_theory_viz/               # [TV1]
│   ├── m2_simplex_dominance/        # [TV2]
│   ├── m3_kuhn_poker/               # [TV3]
│   ├── m4_classic_games/            # [TV4]
│   └── m5_bimatrix_lcp/             # [TV5]
├── demo/
│   ├── app.py                       # Trang chủ Streamlit
│   └── pages/                       # 5 trang demo độc lập cho TV1..TV5
├── tests/                           # Unit tests (test_core.py + test_m1..m5.py)
└── report/                          # Báo cáo LaTeX chuẩn IEEEtran (Tiếng Việt)
    ├── main.tex
    ├── macros.tex
    ├── sections/                    # sec1..sec7 (mỗi người sở hữu file riêng)
    ├── figures/                     # m1/ .. m5/
    └── bib/                         # m1.bib .. m5.bib
```

---

## Hướng dẫn cài đặt & chạy nhanh (Windows PowerShell)

### 1. Tạo môi trường ảo và cài thư viện
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Chạy kiểm thử tự động (`pytest`)
```powershell
pytest -v
```

### 3. Chạy ứng dụng Demo Streamlit
```powershell
streamlit run demo/app.py
```

### 4. Biên dịch báo cáo LaTeX (`report/main.tex`)
Khuyên dùng **Overleaf** (chọn compiler `pdfLaTeX`, hỗ trợ sẵn gói tiếng Việt `T5`/`babel`) hoặc chạy tại local nếu đã cài TeX Live / MiKTeX:
```powershell
Set-Location report
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

---

## Quy trình làm việc Git (Tránh xung đột 100%)

1. **Chuyển đúng nhánh của bạn** trước khi code hoặc viết báo cáo:
   ```powershell
   git checkout tv4/classic-games-benchmarks
   ```
2. **Quy tắc sở hữu thư mục:** Mỗi thành viên chỉ chỉnh sửa code trong `src/mX_*/`, `tests/test_mX.py`, `demo/pages/X_*.py` và báo cáo trong `report/sections/sec...tex`, `report/figures/mX/`, `report/bib/mX.bib`.
3. **Không sửa `src/core/`, `report/macros.tex`, `report/main.tex`** trừ khi có Pull Request được cả nhóm thống nhất (ví dụ: TV2 đăng ký thêm solver `"vanderbei_simplex"` vào `src/core/solvers.py`).
4. **Kiểm tra trước khi tạo Pull Request vào `main`:**
   - `pytest -v` chạy pass toàn bộ test của module mình (và `test_core.py`).
   - `streamlit run demo/app.py` mở trang của mình không báo lỗi.
   - Phần `.tex` biên dịch sạch, không lỗi cú pháp và đúng định mức số trang.
