# TV3 – Kuhn Poker / Bluffing

Phạm vi: Vanderbei, *Linear Programming: Foundations and Extensions*, 4th ed.,
Chương 11 §4 (tr. 157–161), Exercise 11.4. Quy ước A trả B; A minimizer, B
maximizer. Tất cả ván chơi dùng điểm mô phỏng, không có tiền thật.

## Chạy từ thư mục gốc repo

```bash
pip install -r requirements.txt
python -m pytest -v tests/test_core.py tests/test_m3.py
python -m src.m3_kuhn_poker.generate_figures
streamlit run demo/app.py
```

Mở trang **Kuhn Poker Arena**. Config mới sẽ đặt lại lịch sử ván; X-Ray hiện
bài bot và xác suất bluff để minh họa, không phải chơi với thông tin ẩn chuẩn.

## API

```python
from src.m3_kuhn_poker import (
    build_poker_matrix, compare_forms, solve_poker, equilibrium_family, sensitivity,
)

A = build_poker_matrix(ante=1, bet=1, reduced=True)
A_full = build_poker_matrix(1, 1, reduced=False)
print(A.shape, A_full.shape)                 # (8, 4), (27, 64)
print(solve_poker().value)                   # 1/18
print(solve_poker(ante=2, bet=1).value)       # 1/30 (Ex. 11.4)
print(compare_forms()["lifted_check"])       # kiểm chứng nghiệm trên full game
print(equilibrium_family(alpha=1/6).value)   # 1/18
print(sensitivity([0.5, 1, 2, 5]))          # giá trị chuẩn hóa & khoảng bluff
```

`pure_strategies(stage=0|1|2)` trả về các bộ chiến lược theo thứ tự từ
điển; `reduction_certificates` chứng nhận từng kế hoạch bị loại bị thống trị
yếu. `equilibrium_family` trả họ nghiệm độc lập theo lá bài, không yêu cầu
trọng số từng kế hoạch trùng nghiệm trong sách. `textbook_equilibrium()`
trả đúng vector được nêu trong phân công. Bộ giải thực tế gọi
`src.core.solve_matrix_game(..., method="scipy")`.

Hình PDF/PNG và CSV trong `report/figures/m3/` được sinh từ module; báo cáo
tích hợp ở `report/sections/sec4_kuhn_poker.tex`.
