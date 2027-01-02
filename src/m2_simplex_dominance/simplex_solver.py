"""Bộ giải Vanderbei Simplex Dictionary từ đầu (`fractions.Fraction`) cho Matrix Games."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from src.core.interface import GameSolution

from .dictionary import (
    AUX_X0_ID,
    FREE_V_ID,
    DictionarySnapshot,
    PivotRule,
    SimplexDictionary,
    var_name,
)
from .dominance import DominanceResult, ieds_reduce, lift_exact_strategies
from .fraction_utils import (
    format_fraction_str,
    fraction_vector_to_numpy,
    to_fraction_matrix,
)


@dataclass
class ExactSimplexResult:
    """Kết quả chi tiết nghiệm hữu tỷ chính xác và lịch sử các bảng từ điển."""

    x_star: list[Fraction]
    y_star: list[Fraction]
    value: Fraction
    iterations: int
    phase1_iterations: int
    phase2_iterations: int
    used_phase1: bool
    used_bland_fallback: bool
    max_denom_bits: int
    optimal_lcm_scale: int
    free_v_leaving_slack: int | None
    snapshots: list[DictionarySnapshot] = field(default_factory=list)
    dominance_result: DominanceResult | None = None


def verify_exact_minimax(
    A: list[list[Fraction]],
    x_star: list[Fraction],
    y_star: list[Fraction],
    value: Fraction,
) -> bool:
    """Hậu kiểm chính xác tuyệt đối (0 sai số) điều kiện yên ngựa Minimax bằng `Fraction`."""
    ZERO = Fraction(0)
    ONE = Fraction(1)
    m, n = len(A), len(A[0])
    if len(x_star) != n or len(y_star) != m:
        return False
    if any(x < ZERO for x in x_star) or sum(x_star, ZERO) != ONE:
        return False
    if any(y < ZERO for y in y_star) or sum(y_star, ZERO) != ONE:
        return False

    row_payoffs = [sum((A[i][j] * x_star[j] for j in range(n)), ZERO) for i in range(m)]
    col_payoffs = [sum((A[i][j] * y_star[i] for i in range(m)), ZERO) for j in range(n)]
    return min(row_payoffs) == value and max(col_payoffs) == value


def _run_simplex_loop(
    dictionary: SimplexDictionary,
    phase_label: str,
    pivot_rule: PivotRule,
    record_history: bool,
    snapshots: list[DictionarySnapshot],
    max_iterations: int,
) -> tuple[int, bool, int]:
    """Vòng lặp xoay từ điển Phase I hoặc Phase II kèm cơ chế chống lặp vòng Bland."""
    active_rule: PivotRule = pivot_rule
    used_bland_fallback = False
    visited_bases: set[frozenset[int]] = {dictionary.basis_signature()}
    consecutive_zero_steps = 0
    pivots = 0
    peak_bits = dictionary.max_denom_bits()

    while not dictionary.is_optimal():
        if pivots >= max_iterations:
            raise RuntimeError(
                f"Simplex vượt quá giới hạn {max_iterations} bước xoay ở {phase_label}."
            )

        enter_col = dictionary.choose_entering(rule=active_rule)
        if enter_col is None:
            break

        leave_row, min_ratio, candidates = dictionary.choose_leaving(enter_col)
        if leave_row is None or min_ratio is None:
            raise RuntimeError(f"Bài toán từ điển không bị chặn (Unbounded) ở {phase_label}.")

        enter_var = dictionary.nonbasic_vars[enter_col]
        leave_var = dictionary.basic_vars[leave_row]
        pivot_coeff = dictionary.D[leave_row][enter_col]

        dictionary.pivot(enter_col, leave_row)
        pivots += 1

        # Mẫu số của mọi phần tử trong từ điển đều là ước của định thức cơ sở hiện hành;
        # kiểm tra nhanh trên b và obj_coeffs trong vòng lặp, rồi quét toàn bảng ở cuối.
        cur_bits = max(
            (v.denominator.bit_length() for v in (*dictionary.b, *dictionary.obj_coeffs, dictionary.z0)),
            default=1,
        )
        if cur_bits > peak_bits:
            peak_bits = cur_bits

        if min_ratio == 0:
            consecutive_zero_steps += 1
        else:
            consecutive_zero_steps = 0

        sig = dictionary.basis_signature()
        if active_rule != "bland" and (sig in visited_bases or consecutive_zero_steps >= 15):
            active_rule = "bland"
            used_bland_fallback = True
        visited_bases.add(sig)

        if record_history:
            rule_note = " [Bland]" if active_rule == "bland" else ""
            desc = (
                f"{phase_label} — Bước xoay {pivots}{rule_note}: "
                f"{var_name(enter_var)} vào cơ sở, {var_name(leave_var)} rời cơ sở "
                f"(tỉ số chặn = {format_fraction_str(min_ratio)}, "
                f"mục tiêu = {format_fraction_str(dictionary.z0)})."
            )
            snapshots.append(
                dictionary.snapshot(
                    step_index=len(snapshots),
                    phase=phase_label,
                    description=desc,
                    entering_var=enter_var,
                    leaving_var=leave_var,
                    pivot_coeff=pivot_coeff,
                    min_ratio=min_ratio,
                    ratio_candidates=candidates,
                )
            )

    return pivots, used_bland_fallback, peak_bits


def _run_phase1_to_feasibility(
    dictionary: SimplexDictionary,
    pivot_rule: PivotRule,
    record_history: bool,
    snapshots: list[DictionarySnapshot],
    max_iterations: int,
) -> tuple[int, bool, int]:
    """Đưa từ điển có hằng số cơ sở âm `b_i < 0` về từ điển khả thi bằng Phase I (`x_0`)."""
    ZERO = Fraction(0)
    ONE = Fraction(1)

    # Lưu biểu diễn hàm mục tiêu gốc theo mã biến: xi_orig = orig_z0 + sum_v orig_weights[v] * x_v
    orig_obj_name = dictionary.obj_name
    orig_z0 = dictionary.z0
    orig_weights: dict[int, Fraction] = {
        var_id: coeff
        for var_id, coeff in zip(dictionary.nonbasic_vars, dictionary.obj_coeffs)
        if coeff != ZERO
    }

    # Bổ sung biến giả x_0 >= 0 vào tất cả các hàng với hệ số +1 và đặt xi_aux = -x_0
    dictionary.nonbasic_vars.append(AUX_X0_ID)
    for row in dictionary.D:
        row.append(ONE)
    dictionary.obj_name = r"\xi_{\mathrm{aux}}"
    dictionary.z0 = ZERO
    dictionary.obj_coeffs = [ZERO] * (len(dictionary.nonbasic_vars) - 1) + [-ONE]

    # Phép xoay đặc biệt đầu tiên: x_0 vào cơ sở, hàng có b_i âm nhất rời cơ sở
    x0_col = len(dictionary.nonbasic_vars) - 1
    most_neg_row = min(
        range(len(dictionary.b)),
        key=lambda idx: (dictionary.b[idx], dictionary.basic_vars[idx]),
    )
    leave_var = dictionary.basic_vars[most_neg_row]
    pivot_coeff = dictionary.D[most_neg_row][x0_col]
    dictionary.pivot(x0_col, most_neg_row)
    p1_pivots = 1
    peak_bits = dictionary.max_denom_bits()

    if record_history:
        snapshots.append(
            dictionary.snapshot(
                step_index=len(snapshots),
                phase="phase1",
                description=(
                    f"Phase I — Khởi tạo khả thi: đưa biến phụ x0 vào cơ sở, "
                    f"{var_name(leave_var)} rời cơ sở (xi_aux = {format_fraction_str(dictionary.z0)})."
                ),
                entering_var=AUX_X0_ID,
                leaving_var=leave_var,
                pivot_coeff=pivot_coeff,
            )
        )

    extra_pivots, used_bland, loop_bits = _run_simplex_loop(
        dictionary=dictionary,
        phase_label="phase1",
        pivot_rule=pivot_rule,
        record_history=record_history,
        snapshots=snapshots,
        max_iterations=max_iterations,
    )
    p1_pivots += extra_pivots
    peak_bits = max(peak_bits, loop_bits)

    if dictionary.z0 < ZERO:
        raise RuntimeError(
            f"Bài toán LP vô nghiệm (Phase I kết thúc với xi_aux* = {dictionary.z0} < 0)."
        )

    # Nếu x_0 vẫn nằm trong cơ sở (với giá trị b == 0), xoay suy biến đẩy x_0 ra phi cơ sở
    if AUX_X0_ID in dictionary.basic_vars:
        r0 = dictionary.basic_vars.index(AUX_X0_ID)
        nonzero_col = next(
            (q for q, val in enumerate(dictionary.D[r0]) if val != ZERO),
            None,
        )
        if nonzero_col is not None:
            enter_var = dictionary.nonbasic_vars[nonzero_col]
            piv_c = dictionary.D[r0][nonzero_col]
            dictionary.pivot(nonzero_col, r0)
            p1_pivots += 1
            if record_history:
                snapshots.append(
                    dictionary.snapshot(
                        step_index=len(snapshots),
                        phase="phase1",
                        description=(
                            f"Phase I — Đẩy biến phụ x0 = 0 ra khỏi cơ sở bằng phép xoay suy biến "
                            f"với {var_name(enter_var)}."
                        ),
                        entering_var=enter_var,
                        leaving_var=AUX_X0_ID,
                        pivot_coeff=piv_c,
                        min_ratio=ZERO,
                    )
                )

    # Xóa cột x_0 khỏi các biến phi cơ sở
    if AUX_X0_ID in dictionary.nonbasic_vars:
        col_x0 = dictionary.nonbasic_vars.index(AUX_X0_ID)
        dictionary.nonbasic_vars.pop(col_x0)
        for row in dictionary.D:
            row.pop(col_x0)

    # Khôi phục hàm mục tiêu gốc xi theo cơ sở hiện hành
    num_nb = len(dictionary.nonbasic_vars)
    new_z0 = orig_z0
    new_obj_coeffs = [ZERO] * num_nb
    basic_lookup = {b_var: idx for idx, b_var in enumerate(dictionary.basic_vars)}
    nonbasic_lookup = {nb_var: idx for idx, nb_var in enumerate(dictionary.nonbasic_vars)}

    for var_id, weight in orig_weights.items():
        if var_id in nonbasic_lookup:
            q = nonbasic_lookup[var_id]
            new_obj_coeffs[q] += weight
        elif var_id in basic_lookup:
            r = basic_lookup[var_id]
            new_z0 += weight * dictionary.b[r]
            for q in range(num_nb):
                new_obj_coeffs[q] += weight * dictionary.D[r][q]

    dictionary.obj_name = orig_obj_name
    dictionary.z0 = new_z0
    dictionary.obj_coeffs = new_obj_coeffs
    peak_bits = max(peak_bits, dictionary.max_denom_bits())

    if record_history:
        snapshots.append(
            dictionary.snapshot(
                step_index=len(snapshots),
                phase="phase2",
                description=(
                    f"Kết thúc Phase I (xi_aux* = 0): xóa x0 và khôi phục hàm mục tiêu gốc "
                    f"xi = {format_fraction_str(dictionary.z0)}."
                ),
            )
        )

    return p1_pivots, used_bland, peak_bits


def _solve_core_fraction_matrix(
    A: list[list[Fraction]],
    pivot_rule: PivotRule = "vanderbei",
    record_history: bool = True,
    free_v_leaving_row: int | None = None,
    max_iterations: int = 20_000,
) -> ExactSimplexResult:
    """Giải trực tiếp ma trận `Fraction` A bằng chuẩn hóa từ điển của Vanderbei (tr. 156–157)."""
    ZERO = Fraction(0)
    ONE = Fraction(1)
    m, n = len(A), len(A[0])

    # Trường hợp suy biến kích thước n == 1: Column player chỉ có duy nhất x_1 = 1
    if n == 1:
        col_vals = [A[i][0] for i in range(m)]
        best_row = min(range(m), key=lambda i: col_vals[i])
        v_star = col_vals[best_row]
        x_star = [ONE]
        y_star = [ONE if i == best_row else ZERO for i in range(m)]
        snapshots: list[DictionarySnapshot] = []
        if record_history:
            trivial_dict = SimplexDictionary(
                basic_vars=[1],
                nonbasic_vars=[],
                b=[ONE],
                D=[[]],
                z0=v_star,
                obj_coeffs=[],
            )
            snapshots.append(
                trivial_dict.snapshot(
                    step_index=0,
                    phase="optimal",
                    description=f"Trò chơi 1 cột (n = 1): x1* = 1 cố định, v* = min_i a_{{i1}} = {format_fraction_str(v_star)}.",
                )
            )
        return ExactSimplexResult(
            x_star=x_star,
            y_star=y_star,
            value=v_star,
            iterations=0,
            phase1_iterations=0,
            phase2_iterations=0,
            used_phase1=False,
            used_bland_fallback=False,
            max_denom_bits=v_star.denominator.bit_length(),
            optimal_lcm_scale=v_star.denominator,
            free_v_leaving_slack=None,
            snapshots=snapshots,
        )

    # Bước 1 (Vanderbei tr. 156): Khử x_n = 1 - sum_{j=1}^{n-1} x_j, tái sử dụng x_n làm biến bù
    # Biến phi cơ sở ban đầu (trước khi xoay biến tự do v): [x_1, ..., x_{n-1}, v]
    # Biến cơ sở ban đầu: [x_{n+1}, ..., x_{n+m}, x_n]
    snapshots = []
    if record_history:
        init_nb = list(range(1, n)) + [FREE_V_ID]
        init_b_vars = [n + 1 + i for i in range(m)] + [n]
        init_rhs = [A[i][n - 1] for i in range(m)] + [ONE]
        init_D: list[list[Fraction]] = []
        for i in range(m):
            a_in = A[i][n - 1]
            row_d = [A[i][j] - a_in for j in range(n - 1)] + [-ONE]
            init_D.append(row_d)
        init_D.append([-ONE] * (n - 1) + [ZERO])
        init_obj = [ZERO] * (n - 1) + [ONE]

        dict_with_v = SimplexDictionary(
            basic_vars=init_b_vars,
            nonbasic_vars=init_nb,
            b=init_rhs,
            D=init_D,
            z0=ZERO,
            obj_coeffs=init_obj,
        )
        snapshots.append(
            dict_with_v.snapshot(
                step_index=0,
                phase="init_with_v",
                description=(
                    f"Từ điển khởi tạo sau khi thế x{n} = 1 - "
                    + " - ".join(f"x{j}" for j in range(1, n))
                    + " (chứa biến tự do v chưa vào cơ sở)."
                ),
            )
        )

    # Bước 2 (Vanderbei tr. 156–157): Xoay biến tự do v vào cơ sở qua hàng k và xóa dòng v = xi
    if free_v_leaving_row is None:
        k = min(range(m), key=lambda i: (A[i][n - 1], i))
    else:
        if not (0 <= free_v_leaving_row < m):
            raise ValueError(f"free_v_leaving_row phải nằm trong [0, {m - 1}].")
        k = free_v_leaving_row

    leaving_slack_var = n + 1 + k
    a_kn = A[k][n - 1]

    # Danh sách biến phi cơ sở sau khi x_{n+k} thế chỗ v: [x_1, ..., x_{n-1}, x_{n+k}]
    nonbasic_vars = list(range(1, n)) + [leaving_slack_var]
    basic_vars: list[int] = []
    b_vec: list[Fraction] = []
    D_mat: list[list[Fraction]] = []

    # Biểu thức v = a_kn + sum_{j=1}^{n-1} (a_kj - a_kn) x_j - x_{n+k}
    v_coeffs_x = [A[k][j] - a_kn for j in range(n - 1)]
    obj_coeffs = list(v_coeffs_x) + [-ONE]
    z0 = a_kn

    for i in range(m):
        if i == k:
            continue
        basic_vars.append(n + 1 + i)
        a_in = A[i][n - 1]
        b_vec.append(a_in - a_kn)
        row_coeffs = [(A[i][j] - a_in) - v_coeffs_x[j] for j in range(n - 1)] + [ONE]
        D_mat.append(row_coeffs)

    # Hàng cuối cùng: biến bù x_n = 1 - x_1 - ... - x_{n-1} + 0 * x_{n+k}
    basic_vars.append(n)
    b_vec.append(ONE)
    D_mat.append([-ONE] * (n - 1) + [ZERO])

    dictionary = SimplexDictionary(
        basic_vars=basic_vars,
        nonbasic_vars=nonbasic_vars,
        b=b_vec,
        D=D_mat,
        z0=z0,
        obj_coeffs=obj_coeffs,
    )
    peak_bits = dictionary.max_denom_bits()

    if record_history:
        feas_note = "khả thi ngay" if dictionary.is_feasible() else "chưa khả thi -> cần Phase I"
        snapshots.append(
            dictionary.snapshot(
                step_index=len(snapshots),
                phase="free_v_eliminated",
                description=(
                    f"Đưa biến tự do v vào cơ sở, {var_name(leaving_slack_var)} rời cơ sở "
                    f"và loại bỏ phương trình v = xi ({feas_note})."
                ),
                entering_var=FREE_V_ID,
                leaving_var=leaving_slack_var,
                pivot_coeff=-ONE,
            )
        )

    # Bước 3: Chạy Phase I nếu tồn tại b_i < 0
    used_phase1 = False
    p1_iters = 0
    used_bland_p1 = False
    if not dictionary.is_feasible():
        used_phase1 = True
        p1_iters, used_bland_p1, p1_bits = _run_phase1_to_feasibility(
            dictionary=dictionary,
            pivot_rule=pivot_rule,
            record_history=record_history,
            snapshots=snapshots,
            max_iterations=max_iterations,
        )
        peak_bits = max(peak_bits, p1_bits)

    # Bước 4: Chạy Phase II đến từ điển tối ưu
    p2_iters, used_bland_p2, p2_bits = _run_simplex_loop(
        dictionary=dictionary,
        phase_label="phase2",
        pivot_rule=pivot_rule,
        record_history=record_history,
        snapshots=snapshots,
        max_iterations=max_iterations,
    )
    peak_bits = max(peak_bits, p2_bits, dictionary.max_denom_bits())

    if record_history:
        if snapshots:
            snapshots[-1].phase = "optimal"
            snapshots[-1].description += (
                f" [Đạt tối ưu: v* = {format_fraction_str(dictionary.z0)}, "
                f"nhân nguyên LCM = {dictionary.lcm_scale()}]."
            )

    # Bước 5: Trích xuất x* (từ biến cơ sở x_1..x_n) và y* (từ hệ số âm của x_{n+1}..x_{n+m} trên dòng xi)
    v_star = dictionary.z0
    basic_map = {var_id: dictionary.b[idx] for idx, var_id in enumerate(dictionary.basic_vars)}
    nonbasic_obj_map = {
        var_id: dictionary.obj_coeffs[idx]
        for idx, var_id in enumerate(dictionary.nonbasic_vars)
    }

    x_star = [basic_map.get(j + 1, ZERO) for j in range(n)]
    y_star = [-nonbasic_obj_map.get(n + 1 + i, ZERO) for i in range(m)]

    if not verify_exact_minimax(A, x_star, y_star, v_star):
        raise RuntimeError("Lỗi hậu kiểm nội bộ: nghiệm trích xuất không thỏa đẳng thức Minimax.")

    return ExactSimplexResult(
        x_star=x_star,
        y_star=y_star,
        value=v_star,
        iterations=p1_iters + p2_iters,
        phase1_iterations=p1_iters,
        phase2_iterations=p2_iters,
        used_phase1=used_phase1,
        used_bland_fallback=(pivot_rule == "bland" or used_bland_p1 or used_bland_p2),
        max_denom_bits=peak_bits,
        optimal_lcm_scale=dictionary.lcm_scale(),
        free_v_leaving_slack=leaving_slack_var,
        snapshots=snapshots,
    )


def solve_exact_game(
    payoff_matrix: Any,
    *,
    pivot_rule: PivotRule = "vanderbei",
    use_dominance: bool = False,
    strict_dominance: bool = False,
    record_history: bool = True,
    free_v_leaving_row: int | None = None,
    max_iterations: int = 20_000,
) -> ExactSimplexResult:
    """Giải trò chơi ma trận với nghiệm phân số chính xác tuyệt đối (hỗ trợ tiền xử lý IEDS)."""
    A_full = to_fraction_matrix(payoff_matrix)
    dom_res: DominanceResult | None = None
    target_A = A_full

    if use_dominance:
        dom_res = ieds_reduce(A_full, strict=strict_dominance)
        target_A = dom_res.reduced_matrix

    core_res = _solve_core_fraction_matrix(
        target_A,
        pivot_rule=pivot_rule,
        record_history=record_history,
        free_v_leaving_row=free_v_leaving_row,
        max_iterations=max_iterations,
    )

    if dom_res is not None:
        x_full, y_full = lift_exact_strategies(core_res.x_star, core_res.y_star, dom_res)
        if not verify_exact_minimax(A_full, x_full, y_full, core_res.value):
            raise RuntimeError("Nghiệm sau khi nâng từ IEDS không thỏa điều kiện Minimax trên ma trận gốc.")
        core_res.x_star = x_full
        core_res.y_star = y_full
        core_res.dominance_result = dom_res

    return core_res


def solve_vanderbei_simplex(payoff_matrix: Any, **kwargs: Any) -> GameSolution:
    """Wrapper tuân thủ `SolverProtocol` để đăng ký vào `src.core` dưới tên `'vanderbei_simplex'`.

    Trả về `x_star`, `y_star` kiểu `np.ndarray` (`float64`) để tương thích 100% với `demo/app.py`
    và `verify_minimax_solution`, đồng thời đính kèm nghiệm `Fraction` chính xác trong `metadata`.
    """
    pivot_rule: PivotRule = kwargs.get("pivot_rule", "vanderbei")
    use_dominance: bool = bool(kwargs.get("use_dominance", False))
    record_history: bool = bool(kwargs.get("record_history", False))
    free_v_leaving_row: int | None = kwargs.get("free_v_leaving_row", None)
    max_iterations: int = int(kwargs.get("max_iterations", 20_000))

    exact = solve_exact_game(
        payoff_matrix,
        pivot_rule=pivot_rule,
        use_dominance=use_dominance,
        record_history=record_history,
        free_v_leaving_row=free_v_leaving_row,
        max_iterations=max_iterations,
    )

    metadata: dict[str, Any] = {
        "x_exact": exact.x_star,
        "y_exact": exact.y_star,
        "value_exact": exact.value,
        "optimal_lcm_scale": exact.optimal_lcm_scale,
        "max_denom_bits": exact.max_denom_bits,
        "phase1_iterations": exact.phase1_iterations,
        "phase2_iterations": exact.phase2_iterations,
        "used_phase1": exact.used_phase1,
        "used_bland_fallback": exact.used_bland_fallback,
        "duality_gap": 0.0,
    }
    if record_history:
        metadata["snapshots"] = exact.snapshots
    if exact.dominance_result is not None:
        metadata["dominance_steps"] = exact.dominance_result.steps
        metadata["reduced_shape"] = exact.dominance_result.reduced_shape

    solver_tag = "vanderbei_simplex+ieds" if use_dominance else "vanderbei_simplex"
    return GameSolution(
        x_star=fraction_vector_to_numpy(exact.x_star),
        y_star=fraction_vector_to_numpy(exact.y_star),
        value=float(exact.value),
        solver_name=solver_tag,
        iterations=exact.iterations,
        metadata=metadata,
    )
