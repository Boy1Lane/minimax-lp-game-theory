"""Unit tests toàn diện cho TV2 (`src/m2_simplex_dominance/`): Vanderbei Simplex, IEDS (Ex 11.3) & UI."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core import list_solvers, solve_matrix_game, verify_minimax_solution
from src.m2_simplex_dominance import (
    ALTERED_PSR_MATRIX,
    EX_11_3_MATRIX,
    STANDARD_PSR_MATRIX,
    SimplexDictionary,
    ieds_reduce,
    run_benchmark_suite,
    solve_exact_game,
    to_fraction,
    to_fraction_matrix,
    verify_exact_minimax,
)
from src.m2_simplex_dominance.simplex_solver import _run_simplex_loop


# ---------------------------------------------------------------------------
# 1. ĐĂNG KÝ CORE & VÍ DỤ GIÁO KHOA CHUẨN VANDERBEI CHƯƠNG 11
# ---------------------------------------------------------------------------


def test_vanderbei_simplex_registered_in_core() -> None:
    """Solver `'vanderbei_simplex'` phải xuất hiện sẵn trong `list_solvers()` của `src.core`."""
    assert "vanderbei_simplex" in list_solvers()


def test_altered_psr_exact_dictionary_and_102_scaling() -> None:
    """Altered PSR (Vanderbei tr. 152–157): đúng 2 bước xoay, nhân nguyên 102, nghiệm phân số khớp tuyệt đối."""
    res = solve_exact_game(ALTERED_PSR_MATRIX, pivot_rule="vanderbei", record_history=True)

    assert not res.used_phase1
    assert res.iterations == 2
    assert res.optimal_lcm_scale == 102
    assert res.value == Fraction(-16, 102)
    assert res.x_star == [Fraction(40, 102), Fraction(36, 102), Fraction(26, 102)]
    assert res.y_star == [Fraction(62, 102), Fraction(27, 102), Fraction(13, 102)]

    # Kiểm tra các bảng từ điển trung gian: [0]=init_with_v, [1]=free_v_eliminated, [2]=pivot1, [3]=optimal
    assert len(res.snapshots) == 4
    opt_snap = res.snapshots[-1]
    assert opt_snap.lcm_scale == 102
    assert opt_snap.basic_vars == [1, 2, 3]
    assert opt_snap.nonbasic_vars == [5, 6, 4]
    assert [c * 102 for c in opt_snap.obj_coeffs] == [Fraction(-27), Fraction(-13), Fraction(-62)]
    assert [rhs * 102 for rhs in opt_snap.b] == [Fraction(40), Fraction(36), Fraction(26)]

    ltx = opt_snap.to_latex(integer_scaled=True)
    assert r"102\xi" in ltx
    assert "62x_{4}" in ltx

    # Kiểm tra gọi qua giao diện chung `solve_matrix_game` (tương thích `.round(6)` của demo/app.py)
    core_sol = solve_matrix_game(ALTERED_PSR_MATRIX, method="vanderbei_simplex")
    assert isinstance(core_sol.x_star, np.ndarray)
    assert isinstance(core_sol.y_star, np.ndarray)
    assert core_sol.x_star.round(6).tolist() == pytest.approx([0.392157, 0.352941, 0.254902])
    assert verify_minimax_solution(
        ALTERED_PSR_MATRIX, core_sol.x_star, core_sol.y_star, core_sol.value
    )["is_valid"]


def test_standard_psr_and_kuhn_poker_exact() -> None:
    """Oẳn Tù Tì chuẩn (v* = 0) và Kuhn Simplified Poker 8x4 (v* = 1/18) dạng float chia 6.0."""
    psr = solve_exact_game(STANDARD_PSR_MATRIX)
    assert psr.value == Fraction(0)
    assert psr.x_star == [Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)]
    assert psr.y_star == [Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)]

    kuhn_8x4_float = (
        np.array(
            [
                [0, 0, 1, 1],
                [0, -1, 2, 1],
                [1, 1, -1, -1],
                [1, 0, 0, -1],
                [-1, 2, 0, 3],
                [-1, 1, 1, 3],
                [0, 3, -2, 1],
                [0, 2, -1, 1],
            ],
            dtype=float,
        )
        / 6.0
    )
    kuhn_res = solve_exact_game(kuhn_8x4_float)
    assert kuhn_res.value == Fraction(1, 18)
    assert verify_exact_minimax(
        to_fraction_matrix(kuhn_8x4_float),
        kuhn_res.x_star,
        kuhn_res.y_star,
        kuhn_res.value,
    )


# ---------------------------------------------------------------------------
# 2. BÀI TẬP 11.3 — KHỬ THỐNG TRỊ LẶP (IEDS) 4x5 -> 2x2
# ---------------------------------------------------------------------------


def test_exercise_11_3_ieds_five_step_reduction_and_equilibrium() -> None:
    """Bài tập 11.3 (Vanderbei tr. 161): đúng chuỗi 5 bước (-C4, -R2, -C1, -R3, -C5) về 2x2 và v* = 0."""
    dom = ieds_reduce(EX_11_3_MATRIX)

    assert dom.original_shape == (4, 5)
    assert dom.reduced_shape == (2, 2)
    assert dom.num_steps == 5
    assert [s.eliminated_label for s in dom.steps] == ["C4", "R2", "C1", "R3", "C5"]
    assert dom.active_rows == [0, 3]  # R1, R4
    assert dom.active_cols == [1, 2]  # C2, C3
    assert dom.reduced_matrix == [
        [Fraction(2), Fraction(-4)],
        [Fraction(-3), Fraction(6)],
    ]

    # Giải kết hợp IEDS + Simplex phân số và kiểm chứng nghiệm nâng ngược trên ma trận gốc 4x5
    res_with_ieds = solve_exact_game(EX_11_3_MATRIX, use_dominance=True)
    assert res_with_ieds.value == Fraction(0)
    assert res_with_ieds.y_star == [Fraction(3, 5), Fraction(0), Fraction(0), Fraction(2, 5)]
    assert res_with_ieds.x_star == [
        Fraction(0),
        Fraction(2, 3),
        Fraction(1, 3),
        Fraction(0),
        Fraction(0),
    ]

    # Giải trực tiếp không qua IEDS cũng phải cho cùng giá trị trò chơi v* = 0
    res_direct = solve_exact_game(EX_11_3_MATRIX, use_dominance=False)
    assert res_direct.value == Fraction(0)


def test_ieds_duplicate_rows_and_cols_do_not_empty_matrix() -> None:
    """Khi hai hàng hoặc hai cột bằng hệt nhau, IEDS chỉ loại từng bản sao và giữ lại ít nhất 1x1."""
    dup_A = [
        [3, 3, 5],
        [3, 3, 5],
        [4, 4, 6],
    ]
    dom = ieds_reduce(dup_A)
    assert dom.reduced_shape == (1, 1)
    assert dom.active_rows == [0]
    assert dom.active_cols == [2]

    sol = solve_exact_game(dup_A, use_dominance=True)
    assert sol.value == Fraction(5)
    assert sol.y_star == [Fraction(1), Fraction(0), Fraction(0)]
    assert sol.x_star == [Fraction(0), Fraction(0), Fraction(1)]


# ---------------------------------------------------------------------------
# 3. PHASE I, SUY BIẾN / QUY TẮC BLAND & TRƯỜNG HỢP BIÊN
# ---------------------------------------------------------------------------


def test_phase1_triggered_when_forcing_non_minimum_free_v_row() -> None:
    """Ép biến tự do v xoay qua hàng có a_in không nhỏ nhất tạo b_i < 0 -> Phase I khôi phục đúng nghiệm."""
    # Ở Altered PSR, cột cuối là [-2, 4, 0]^T. Chọn hàng k=1 (a_23 = 4) khiến b_0 = -2 - 4 = -6 < 0!
    res_p1 = solve_exact_game(ALTERED_PSR_MATRIX, free_v_leaving_row=1, record_history=True)

    assert res_p1.used_phase1
    assert res_p1.phase1_iterations >= 1
    assert res_p1.value == Fraction(-16, 102)
    assert res_p1.x_star == [Fraction(40, 102), Fraction(36, 102), Fraction(26, 102)]
    assert res_p1.y_star == [Fraction(62, 102), Fraction(27, 102), Fraction(13, 102)]
    assert any(s.phase == "phase1" for s in res_p1.snapshots)


def test_chvatal_beale_cycling_dictionary_terminates_with_bland() -> None:
    """Từ điển suy biến kinh điển của Beale/Chvátal (1983, tr. 31) dừng hữu hạn tại xi* = 5/4 với Bland."""
    cycling_dict = SimplexDictionary(
        basic_vars=[5, 6, 7],
        nonbasic_vars=[1, 2, 3, 4],
        b=[Fraction(0), Fraction(0), Fraction(1)],
        D=[
            [Fraction(-1, 4), Fraction(8), Fraction(1), Fraction(-9)],
            [Fraction(-1, 2), Fraction(12), Fraction(1, 2), Fraction(-3)],
            [Fraction(0), Fraction(0), Fraction(-1), Fraction(0)],
        ],
        z0=Fraction(0),
        obj_coeffs=[Fraction(3, 4), Fraction(-20), Fraction(1, 2), Fraction(-6)],
    )
    pivots, _, _ = _run_simplex_loop(
        dictionary=cycling_dict,
        phase_label="phase2",
        pivot_rule="bland",
        record_history=False,
        snapshots=[],
        max_iterations=50,
    )
    assert cycling_dict.is_optimal()
    assert cycling_dict.is_feasible()
    assert cycling_dict.z0 == Fraction(5, 4)
    assert pivots < 20


@pytest.mark.parametrize(
    "edge_matrix, expected_val",
    [
        ([[7]], Fraction(7)),
        ([[4], [-3], [9]], Fraction(-3)),
        ([[-5, 2, 0, 8]], Fraction(8)),
        ([[0, 0], [0, 0]], Fraction(0)),
        ([[-10, -4], [-7, -2]], Fraction(-4)),
    ],
)
def test_edge_shapes_and_constant_signs(edge_matrix: list[list[int]], expected_val: Fraction) -> None:
    """Kiểm tra ma trận 1x1, mx1, 1xn, toàn 0 và toàn âm."""
    res = solve_exact_game(edge_matrix)
    assert res.value == expected_val
    assert verify_exact_minimax(to_fraction_matrix(edge_matrix), res.x_star, res.y_star, res.value)


def test_invalid_inputs_rejected() -> None:
    """Ma trận rỗng, không đều cột, boolean hoặc NaN/Inf phải ném ngoại lệ rõ ràng."""
    with pytest.raises(ValueError):
        to_fraction_matrix([])
    with pytest.raises(ValueError):
        to_fraction_matrix([[]])
    with pytest.raises(ValueError):
        to_fraction_matrix([[1, 2], [3]])
    with pytest.raises(ValueError):
        to_fraction(float("nan"))
    with pytest.raises(TypeError):
        to_fraction(True)


# ---------------------------------------------------------------------------
# 4. ĐỐI CHIẾU CHÉO NGẪU NHIÊN VỚI SCIPY HIGHS & KIỂM THỬ BENCHMARK / STREAMLIT
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(30))
def test_random_games_match_scipy_highs(seed: int) -> None:
    """Đối chiếu 30 ma trận ngẫu nhiên (kể cả không vuông) giữa Exact Simplex, IEDS+Exact và SciPy."""
    rng = np.random.default_rng(1000 + seed)
    m = int(rng.integers(1, 10))
    n = int(rng.integers(1, 10))
    A = rng.integers(-25, 26, size=(m, n))

    sol_scipy = solve_matrix_game(A, method="scipy")
    sol_exact = solve_matrix_game(A, method="vanderbei_simplex")
    sol_ieds = solve_matrix_game(A, method="vanderbei_simplex", use_dominance=True)

    assert sol_exact.value == pytest.approx(sol_scipy.value, abs=1e-6)
    assert sol_ieds.value == pytest.approx(sol_scipy.value, abs=1e-6)
    assert sol_exact.metadata["value_exact"] == sol_ieds.metadata["value_exact"]
    assert verify_minimax_solution(A, sol_exact.x_star, sol_exact.y_star, sol_exact.value)["is_valid"]
    assert verify_minimax_solution(A, sol_ieds.x_star, sol_ieds.y_star, sol_ieds.value)["is_valid"]


def test_benchmark_suite_small_run() -> None:
    """Kiểm tra pipeline benchmark chạy ổn định trên kích thước nhỏ."""
    rows = run_benchmark_suite(sizes=(3, 6), seed=42, exact_uniform_max_size=6)
    assert len(rows) == 4  # 2 families x 2 sizes
    assert all(r.max_value_diff is not None and r.max_value_diff < 1e-6 for r in rows)


def test_streamlit_m2_page_smoke() -> None:
    """Kiểm thử tự động giao diện Streamlit Trang 2 bằng `AppTest` không phát sinh lỗi."""
    from streamlit.testing.v1 import AppTest

    page_path = ROOT_DIR / "demo" / "pages" / "2_Simplex_Dominance.py"
    app = AppTest.from_file(str(page_path), default_timeout=30).run()
    assert not app.exception

    # Chuyển sang preset Bài tập 11.3 và thử tương tác nút Stepper + Toggle
    app.selectbox[0].select("Bài tập 11.3 — Khử thống trị lặp 4×5 → 2×2 (tr. 161)").run()
    assert not app.exception

    app.radio[0].set_value("bland").run()
    assert not app.exception
