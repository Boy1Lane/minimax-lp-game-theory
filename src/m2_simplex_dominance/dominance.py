"""Khử lặp các chiến lược bị thống trị (IEDS) theo Bài tập 11.3 (Vanderbei, tr. 161)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

from .fraction_utils import format_fraction_str, to_fraction_matrix

ScanOrder = Literal["col_first", "row_first"]

# Các ma trận chuẩn trong Chương 11 sách R. J. Vanderbei
STANDARD_PSR_MATRIX: list[list[int]] = [
    [0, 1, -1],
    [-1, 0, 1],
    [1, -1, 0],
]

ALTERED_PSR_MATRIX: list[list[int]] = [
    [0, 1, -2],
    [-3, 0, 4],
    [5, -6, 0],
]

EX_11_3_MATRIX: list[list[int]] = [
    [-6, 2, -4, -7, -5],
    [0, 4, -2, -9, -1],
    [-7, 3, -3, -8, -2],
    [2, -3, 6, 0, 3],
]


@dataclass(frozen=True)
class DominanceStep:
    """Một bước khử đơn lẻ một hàng hoặc một cột trong thuật toán IEDS."""

    step_index: int
    axis: Literal["row", "col"]
    eliminated_index: int
    dominator_index: int
    eliminated_label: str
    dominator_label: str
    eliminated_vector: list[Fraction]
    dominator_vector: list[Fraction]
    active_rows_before: list[int]
    active_cols_before: list[int]
    active_rows_after: list[int]
    active_cols_after: list[int]
    explanation: str


@dataclass
class DominanceResult:
    """Kết quả đầy đủ của quá trình tiền xử lý khử thống trị lặp (IEDS)."""

    original_matrix: list[list[Fraction]]
    reduced_matrix: list[list[Fraction]]
    active_rows: list[int]
    active_cols: list[int]
    eliminated_rows: list[int]
    eliminated_cols: list[int]
    row_labels: list[str]
    col_labels: list[str]
    steps: list[DominanceStep]

    @property
    def original_shape(self) -> tuple[int, int]:
        return (len(self.original_matrix), len(self.original_matrix[0]))

    @property
    def reduced_shape(self) -> tuple[int, int]:
        return (len(self.reduced_matrix), len(self.reduced_matrix[0]))

    @property
    def num_steps(self) -> int:
        return len(self.steps)

    @property
    def pair_reduction_ratio(self) -> float:
        m, n = self.original_shape
        m_red, n_red = self.reduced_shape
        return 1.0 - (m_red * n_red) / float(m * n)


def _row_dominates(
    row_r: list[Fraction],
    row_s: list[Fraction],
    active_cols: list[int],
    r: int,
    s: int,
    strict: bool,
) -> bool:
    """Kiểm tra hàng `r` có bị loại bởi hàng `s` (`row_r >= row_s` trên `active_cols`) không."""
    if strict:
        for j in active_cols:
            if row_r[j] <= row_s[j]:
                return False
        return True

    any_strict = False
    for j in active_cols:
        diff = row_r[j] - row_s[j]
        if diff < 0:
            return False
        if diff > 0:
            any_strict = True
    return any_strict or (r > s)


def _col_dominates(
    A: list[list[Fraction]],
    active_rows: list[int],
    r: int,
    s: int,
    strict: bool,
) -> bool:
    """Kiểm tra cột `s` có bị loại bởi cột `r` (`col_r >= col_s` trên `active_rows`) không."""
    if strict:
        for i in active_rows:
            if A[i][r] <= A[i][s]:
                return False
        return True

    any_strict = False
    for i in active_rows:
        diff = A[i][r] - A[i][s]
        if diff < 0:
            return False
        if diff > 0:
            any_strict = True
    return any_strict or (s > r)


def _find_eliminable_row(
    A: list[list[Fraction]],
    active_rows: list[int],
    active_cols: list[int],
    strict: bool,
) -> tuple[int, int] | None:
    """Tìm cặp `(r, s)` đầu tiên sao cho hàng `r` bị loại bởi hàng `s`."""
    if len(active_rows) <= 1:
        return None
    for r in active_rows:
        row_r = A[r]
        for s in active_rows:
            if r != s and _row_dominates(row_r, A[s], active_cols, r, s, strict):
                return r, s
    return None


def _find_eliminable_col(
    A: list[list[Fraction]],
    active_rows: list[int],
    active_cols: list[int],
    strict: bool,
) -> tuple[int, int] | None:
    """Tìm cặp `(s, r)` đầu tiên sao cho cột `s` bị loại bởi cột `r`."""
    if len(active_cols) <= 1:
        return None
    for s in active_cols:
        for r in active_cols:
            if s != r and _col_dominates(A, active_rows, r, s, strict):
                return s, r
    return None


def ieds_reduce(
    payoff_matrix: Any,
    strict: bool = False,
    scan_order: ScanOrder = "col_first",
    row_labels: Sequence[str] | None = None,
    col_labels: Sequence[str] | None = None,
    batch_sweep: bool = False,
) -> DominanceResult:
    """Thực hiện khử lặp các chiến lược bị thống trị (IEDS) với số học `Fraction` chính xác.

    - `batch_sweep=False` (mặc định): Mỗi bước loại đúng 1 hàng hoặc 1 cột kèm lời giải thích
      chi tiết từng bước phục vụ trình diễn Stepper và kiểm chứng Bài tập 11.3.
    - `batch_sweep=True`: Loại đồng loạt mọi hàng (hoặc cột) bị thống trị bởi các chiến lược
      sống sót trong cùng một vòng quét (tăng tốc vượt bậc cho tiền xử lý ma trận lớn 100x100).
    """
    A = to_fraction_matrix(payoff_matrix)
    m, n = len(A), len(A[0])

    r_labels = (
        list(row_labels)
        if row_labels is not None
        else [f"R{i + 1}" for i in range(m)]
    )
    c_labels = (
        list(col_labels)
        if col_labels is not None
        else [f"C{j + 1}" for j in range(n)]
    )
    if len(r_labels) != m or len(c_labels) != n:
        raise ValueError("Độ dài nhãn hàng/cột không khớp kích thước ma trận.")

    active_rows = list(range(m))
    active_cols = list(range(n))
    eliminated_rows: list[int] = []
    eliminated_cols: list[int] = []
    steps: list[DominanceStep] = []

    if batch_sweep:
        checks = ("col", "row") if scan_order == "col_first" else ("row", "col")
        while len(active_rows) > 1 or len(active_cols) > 1:
            progressed = False
            for axis in checks:
                if axis == "row" and len(active_rows) > 1:
                    removed_set: set[int] = set()
                    batch_pairs: list[tuple[int, int]] = []
                    for r in active_rows:
                        if len(active_rows) - len(removed_set) <= 1:
                            break
                        row_r = A[r]
                        for s in active_rows:
                            if s == r or s in removed_set:
                                continue
                            if _row_dominates(row_r, A[s], active_cols, r, s, strict):
                                removed_set.add(r)
                                batch_pairs.append((r, s))
                                break
                    if batch_pairs:
                        progressed = True
                        for elim_r, dom_s in batch_pairs:
                            rows_before = list(active_rows)
                            cols_before = list(active_cols)
                            active_rows.remove(elim_r)
                            eliminated_rows.append(elim_r)
                            steps.append(
                                DominanceStep(
                                    step_index=len(steps) + 1,
                                    axis="row",
                                    eliminated_index=elim_r,
                                    dominator_index=dom_s,
                                    eliminated_label=r_labels[elim_r],
                                    dominator_label=r_labels[dom_s],
                                    eliminated_vector=[],
                                    dominator_vector=[],
                                    active_rows_before=rows_before,
                                    active_cols_before=cols_before,
                                    active_rows_after=list(active_rows),
                                    active_cols_after=list(active_cols),
                                    explanation=f"Loại hàng {r_labels[elim_r]} bởi {r_labels[dom_s]}.",
                                )
                            )
                elif axis == "col" and len(active_cols) > 1:
                    removed_c: set[int] = set()
                    batch_c_pairs: list[tuple[int, int]] = []
                    for s in active_cols:
                        if len(active_cols) - len(removed_c) <= 1:
                            break
                        for r in active_cols:
                            if r == s or r in removed_c:
                                continue
                            if _col_dominates(A, active_rows, r, s, strict):
                                removed_c.add(s)
                                batch_c_pairs.append((s, r))
                                break
                    if batch_c_pairs:
                        progressed = True
                        for elim_s, dom_r in batch_c_pairs:
                            rows_before = list(active_rows)
                            cols_before = list(active_cols)
                            active_cols.remove(elim_s)
                            eliminated_cols.append(elim_s)
                            steps.append(
                                DominanceStep(
                                    step_index=len(steps) + 1,
                                    axis="col",
                                    eliminated_index=elim_s,
                                    dominator_index=dom_r,
                                    eliminated_label=c_labels[elim_s],
                                    dominator_label=c_labels[dom_r],
                                    eliminated_vector=[],
                                    dominator_vector=[],
                                    active_rows_before=rows_before,
                                    active_cols_before=cols_before,
                                    active_rows_after=list(active_rows),
                                    active_cols_after=list(active_cols),
                                    explanation=f"Loại cột {c_labels[elim_s]} bởi {c_labels[dom_r]}.",
                                )
                            )
            if not progressed:
                break

        reduced_matrix = [[A[i][j] for j in active_cols] for i in active_rows]
        return DominanceResult(
            original_matrix=A,
            reduced_matrix=reduced_matrix,
            active_rows=active_rows,
            active_cols=active_cols,
            eliminated_rows=eliminated_rows,
            eliminated_cols=eliminated_cols,
            row_labels=r_labels,
            col_labels=c_labels,
            steps=steps,
        )

    cmp_sym = ">" if strict else ">="
    le_sym = "<" if strict else "<="

    while len(active_rows) > 1 or len(active_cols) > 1:
        step_recorded = False
        checks = ("col", "row") if scan_order == "col_first" else ("row", "col")

        for axis in checks:
            if axis == "row":
                found_row = _find_eliminable_row(A, active_rows, active_cols, strict=strict)
                if found_row is not None:
                    elim_r, dom_s = found_row
                    rows_before = list(active_rows)
                    cols_before = list(active_cols)
                    vec_elim = [A[elim_r][j] for j in active_cols]
                    vec_dom = [A[dom_s][j] for j in active_cols]
                    active_rows.remove(elim_r)
                    eliminated_rows.append(elim_r)

                    cols_str = ", ".join(c_labels[j] for j in cols_before)
                    v_e_str = "[" + ", ".join(format_fraction_str(v) for v in vec_elim) + "]"
                    v_d_str = "[" + ", ".join(format_fraction_str(v) for v in vec_dom) + "]"
                    expl = (
                        f"Loại hàng {r_labels[elim_r]} (y_{elim_r + 1}* = 0): trên các cột {{{cols_str}}}, "
                        f"{r_labels[elim_r]} = {v_e_str} {cmp_sym} {r_labels[dom_s]} = {v_d_str} "
                        f"(Row player là Minimizer nên không chọn hàng có chi phí lớn hơn)."
                    )
                    steps.append(
                        DominanceStep(
                            step_index=len(steps) + 1,
                            axis="row",
                            eliminated_index=elim_r,
                            dominator_index=dom_s,
                            eliminated_label=r_labels[elim_r],
                            dominator_label=r_labels[dom_s],
                            eliminated_vector=vec_elim,
                            dominator_vector=vec_dom,
                            active_rows_before=rows_before,
                            active_cols_before=cols_before,
                            active_rows_after=list(active_rows),
                            active_cols_after=list(active_cols),
                            explanation=expl,
                        )
                    )
                    step_recorded = True
                    break
            else:
                found_col = _find_eliminable_col(A, active_rows, active_cols, strict=strict)
                if found_col is not None:
                    elim_s, dom_r = found_col
                    rows_before = list(active_rows)
                    cols_before = list(active_cols)
                    vec_elim = [A[i][elim_s] for i in active_rows]
                    vec_dom = [A[i][dom_r] for i in active_rows]
                    active_cols.remove(elim_s)
                    eliminated_cols.append(elim_s)

                    rows_str = ", ".join(r_labels[i] for i in rows_before)
                    v_e_str = "[" + ", ".join(format_fraction_str(v) for v in vec_elim) + "]^T"
                    v_d_str = "[" + ", ".join(format_fraction_str(v) for v in vec_dom) + "]^T"
                    expl = (
                        f"Loại cột {c_labels[elim_s]} (x_{elim_s + 1}* = 0): trên các hàng {{{rows_str}}}, "
                        f"{c_labels[elim_s]} = {v_e_str} {le_sym} {c_labels[dom_r]} = {v_d_str} "
                        f"(Column player là Maximizer nên loại cột có thu nhập thấp hơn)."
                    )
                    steps.append(
                        DominanceStep(
                            step_index=len(steps) + 1,
                            axis="col",
                            eliminated_index=elim_s,
                            dominator_index=dom_r,
                            eliminated_label=c_labels[elim_s],
                            dominator_label=c_labels[dom_r],
                            eliminated_vector=vec_elim,
                            dominator_vector=vec_dom,
                            active_rows_before=rows_before,
                            active_cols_before=cols_before,
                            active_rows_after=list(active_rows),
                            active_cols_after=list(active_cols),
                            explanation=expl,
                        )
                    )
                    step_recorded = True
                    break

        if not step_recorded:
            break

    reduced_matrix = [[A[i][j] for j in active_cols] for i in active_rows]
    return DominanceResult(
        original_matrix=A,
        reduced_matrix=reduced_matrix,
        active_rows=active_rows,
        active_cols=active_cols,
        eliminated_rows=eliminated_rows,
        eliminated_cols=eliminated_cols,
        row_labels=r_labels,
        col_labels=c_labels,
        steps=steps,
    )


def lift_exact_strategies(
    x_reduced: Sequence[Fraction],
    y_reduced: Sequence[Fraction],
    dominance_result: DominanceResult,
) -> tuple[list[Fraction], list[Fraction]]:
    """Nâng cặp nghiệm tối ưu `(x_red*, y_red*)` từ ma trận rút gọn về không gian gốc."""
    m, n = dominance_result.original_shape
    if len(y_reduced) != len(dominance_result.active_rows):
        raise ValueError("Chiều của y_reduced không khớp số hàng còn lại sau IEDS.")
    if len(x_reduced) != len(dominance_result.active_cols):
        raise ValueError("Chiều của x_reduced không khớp số cột còn lại sau IEDS.")

    ZERO = Fraction(0)
    x_full = [ZERO] * n
    y_full = [ZERO] * m

    for pos, orig_col in enumerate(dominance_result.active_cols):
        x_full[orig_col] = Fraction(x_reduced[pos])
    for pos, orig_row in enumerate(dominance_result.active_rows):
        y_full[orig_row] = Fraction(y_reduced[pos])

    return x_full, y_full
