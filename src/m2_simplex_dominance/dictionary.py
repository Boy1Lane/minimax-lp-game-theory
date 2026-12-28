"""Cấu trúc bảng từ điển Simplex (Vanderbei Dictionary) dùng số hữu tỷ chính xác."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Literal

from .fraction_utils import (
    format_fraction_latex,
    format_fraction_str,
    lcm_denominators,
    max_denominator_bits,
)

PivotRule = Literal["vanderbei", "bland"]

FREE_V_ID = -1
AUX_X0_ID = 0


def var_name(var_id: int, latex: bool = False) -> str:
    """Ánh xạ mã định danh biến nguyên sang tên hiển thị chuẩn Vanderbei.

    - `-1` -> biến tự do `v`
    - `0`  -> biến phụ Phase I `x_0`
    - `k >= 1` -> `x_k` (`1..n` là biến chiến lược cột / slack x_n; `n+1..n+m` là biến bù hàng).
    """
    if var_id == FREE_V_ID:
        return "v"
    if var_id < 0:
        raise ValueError(f"Mã biến không hợp lệ: {var_id}")
    return f"x_{{{var_id}}}" if latex else f"x{var_id}"


@dataclass(frozen=True)
class RatioCandidate:
    """Thông tin kiểm tra tỉ số chặn (ratio test) trên một hàng cơ sở."""

    row_pos: int
    basic_var: int
    coeff: Fraction
    rhs: Fraction
    ratio: Fraction

    @property
    def basic_label(self) -> str:
        return var_name(self.basic_var, latex=False)


@dataclass
class DictionarySnapshot:
    """Ảnh chụp đầy đủ của một bảng từ điển Simplex tại một thời điểm."""

    step_index: int
    phase: str
    description: str
    obj_name: str
    z0: Fraction
    obj_coeffs: list[Fraction]
    basic_vars: list[int]
    nonbasic_vars: list[int]
    b: list[Fraction]
    D: list[list[Fraction]]
    entering_var: int | None = None
    leaving_var: int | None = None
    pivot_coeff: Fraction | None = None
    min_ratio: Fraction | None = None
    ratio_candidates: list[RatioCandidate] = field(default_factory=list)
    lcm_scale: int = 1
    max_denom_bits: int = 1

    def to_latex(self, integer_scaled: bool = False) -> str:
        """Xuất bảng từ điển sang biểu thức LaTeX `array` đúng chuẩn Vanderbei (tr. 156–157)."""
        scale = self.lcm_scale if integer_scaled else 1
        num_nb = len(self.nonbasic_vars)
        col_spec = "rcr" + "cr" * num_nb

        def _lhs(symbol_ltx: str) -> str:
            return f"{scale}{symbol_ltx}" if scale != 1 else symbol_ltx

        def _const(val: Fraction) -> str:
            scaled = val * scale
            return str(scaled.numerator) if integer_scaled else format_fraction_latex(val)

        def _term(coeff: Fraction, nb_var: int) -> str:
            if coeff == 0:
                return "& &"
            sign = "+" if coeff > 0 else "-"
            abs_c = abs(coeff) * scale if integer_scaled else abs(coeff)
            v_ltx = var_name(nb_var, latex=True)
            if abs_c == 1:
                coeff_ltx = ""
            elif integer_scaled:
                coeff_ltx = str(abs_c.numerator)
            else:
                coeff_ltx = format_fraction_latex(abs_c)
            return f"& {sign} & {coeff_ltx}{v_ltx}"

        lines: list[str] = [rf"\begin{{array}}{{{col_spec}}}"]
        obj_terms = " ".join(
            _term(self.obj_coeffs[q], self.nonbasic_vars[q]) for q in range(num_nb)
        )
        lines.append(rf"  {_lhs(self.obj_name)} &=& {_const(self.z0)} {obj_terms} \\ \hline")

        for i, b_var in enumerate(self.basic_vars):
            row_terms = " ".join(
                _term(self.D[i][q], self.nonbasic_vars[q]) for q in range(num_nb)
            )
            suffix = r" \\" if i < len(self.basic_vars) - 1 else ""
            lines.append(
                rf"  {_lhs(var_name(b_var, latex=True))} &=& {_const(self.b[i])} {row_terms}{suffix}"
            )

        lines.append(r"\end{array}")
        return "\n".join(lines)

    def to_plain_text(self, integer_scaled: bool = False) -> str:
        """Xuất bảng từ điển dạng văn bản thuần dễ đọc cho log và debug."""
        scale = self.lcm_scale if integer_scaled else 1
        prefix = f"{scale}*" if scale != 1 else ""

        def _fmt(val: Fraction) -> str:
            return format_fraction_str(val * scale if integer_scaled else val)

        def _expr(const: Fraction, coeffs: list[Fraction]) -> str:
            parts = [_fmt(const)]
            for c, nb in zip(coeffs, self.nonbasic_vars):
                if c == 0:
                    continue
                sgn = "+" if c > 0 else "-"
                mag = abs(c) * scale if integer_scaled else abs(c)
                c_str = "" if mag == 1 else f"{format_fraction_str(mag)}*"
                parts.append(f"{sgn} {c_str}{var_name(nb)}")
            return " ".join(parts)

        rows = [f"{prefix}xi = {_expr(self.z0, self.obj_coeffs)}", "-" * 44]
        for b_var, rhs, d_row in zip(self.basic_vars, self.b, self.D):
            rows.append(f"{prefix}{var_name(b_var)} = {_expr(rhs, d_row)}")
        return "\n".join(rows)


class SimplexDictionary:
    """Bảng từ điển Simplex lưu trữ và biến đổi hoàn toàn trên `fractions.Fraction`.

    Dạng chuẩn Vanderbei:
        xi     = z0   + sum_q obj_coeffs[q] * x_{nonbasic[q]}
        x_{B_i} = b[i] + sum_q D[i][q]       * x_{nonbasic[q]}
    """

    def __init__(
        self,
        basic_vars: list[int],
        nonbasic_vars: list[int],
        b: list[Fraction],
        D: list[list[Fraction]],
        z0: Fraction = Fraction(0),
        obj_coeffs: list[Fraction] | None = None,
        obj_name: str = r"\xi",
    ) -> None:
        num_b = len(basic_vars)
        num_nb = len(nonbasic_vars)
        if len(b) != num_b or len(D) != num_b:
            raise ValueError("Kích thước vector b và ma trận D không khớp số biến cơ sở.")
        if any(len(row) != num_nb for row in D):
            raise ValueError("Số cột của D không khớp số biến phi cơ sở.")
        if obj_coeffs is None:
            obj_coeffs = [Fraction(0)] * num_nb
        elif len(obj_coeffs) != num_nb:
            raise ValueError("Kích thước obj_coeffs không khớp số biến phi cơ sở.")

        self.basic_vars = list(basic_vars)
        self.nonbasic_vars = list(nonbasic_vars)
        self.b = [Fraction(v) for v in b]
        self.D = [[Fraction(cell) for cell in row] for row in D]
        self.z0 = Fraction(z0)
        self.obj_coeffs = [Fraction(c) for c in obj_coeffs]
        self.obj_name = obj_name

    def all_fractions(self) -> list[Fraction]:
        """Thu thập mọi phân số hiện diện trong bảng từ điển."""
        vals = [self.z0, *self.obj_coeffs, *self.b]
        for row in self.D:
            vals.extend(row)
        return vals

    def lcm_scale(self) -> int:
        """Hệ số nguyên dương nhỏ nhất nhân toàn bảng thành số nguyên (như hệ số 102 tr. 157)."""
        return lcm_denominators(self.all_fractions())

    def max_denom_bits(self) -> int:
        """Độ dài bit mẫu số cực đại hiện tại trong bảng từ điển."""
        return max_denominator_bits(self.all_fractions())

    def is_feasible(self) -> bool:
        """Từ điển khả thi gốc khi mọi hằng số cơ sở đều không âm."""
        return all(rhs >= 0 for rhs in self.b)

    def is_optimal(self) -> bool:
        """Từ điển đạt tối ưu (cực đại hóa) khi mọi hệ số dòng mục tiêu đều <= 0."""
        return all(c <= 0 for c in self.obj_coeffs)

    def basis_signature(self) -> frozenset[int]:
        """Chữ ký tập cơ sở để phát hiện suy biến lặp vòng."""
        return frozenset(self.basic_vars)

    def choose_entering(self, rule: PivotRule = "vanderbei") -> int | None:
        """Chọn chỉ số cột `p` của biến phi cơ sở đi vào cơ sở.

        - `vanderbei`: chọn hệ số mục tiêu dương lớn nhất (hòa thì chọn mã biến nhỏ nhất).
        - `bland`: chọn biến có mã định danh nhỏ nhất trong các biến có hệ số dương.
        """
        positive_cols = [q for q, c in enumerate(self.obj_coeffs) if c > 0]
        if not positive_cols:
            return None
        if rule == "bland":
            return min(positive_cols, key=lambda q: self.nonbasic_vars[q])
        return min(positive_cols, key=lambda q: (-self.obj_coeffs[q], self.nonbasic_vars[q]))

    def compute_ratios(self, entering_col: int) -> list[RatioCandidate]:
        """Tính danh sách các tỉ số chặn hợp lệ (`D[i][entering_col] < 0`)."""
        ZERO = Fraction(0)
        candidates: list[RatioCandidate] = []
        for i, row in enumerate(self.D):
            coeff = row[entering_col]
            if coeff < ZERO:
                ratio = self.b[i] / (-coeff)
                candidates.append(
                    RatioCandidate(
                        row_pos=i,
                        basic_var=self.basic_vars[i],
                        coeff=coeff,
                        rhs=self.b[i],
                        ratio=ratio,
                    )
                )
        return candidates

    def choose_leaving(
        self,
        entering_col: int,
    ) -> tuple[int | None, Fraction | None, list[RatioCandidate]]:
        """Chọn chỉ số hàng `r` của biến cơ sở rời cơ sở theo tỉ số chặn nhỏ nhất.

        Khi nhiều hàng đạt cùng tỉ số chặn nhỏ nhất, luôn phá hòa theo mã biến nhỏ nhất
        (tuân thủ quy tắc Bland và đồng thời ưu tiên đẩy biến phụ `x_0` ra khỏi cơ sở ở Phase I).
        """
        candidates = self.compute_ratios(entering_col)
        if not candidates:
            return None, None, []
        winner = min(candidates, key=lambda cand: (cand.ratio, cand.basic_var))
        return winner.row_pos, winner.ratio, candidates

    def pivot(self, entering_col: int, leaving_row: int) -> None:
        """Thực hiện phép xoay đại số chính xác đưa cột `entering_col` vào, hàng `leaving_row` ra.

        Hỗ trợ cả phép xoay Simplex chuẩn (`D[r][p] < 0`) lẫn phép xoay tự do/Phase I (`D[r][p] != 0`).
        Tối ưu hóa bỏ qua các hàng và cột có hệ số bằng 0 để tăng tốc trên ma trận 100x100.
        """
        ZERO = Fraction(0)
        ONE = Fraction(1)
        pivot_elem = self.D[leaving_row][entering_col]
        if pivot_elem == ZERO:
            raise ZeroDivisionError("Không thể xoay tại phần tử pivot bằng 0.")

        alpha = -pivot_elem
        num_nb = len(self.nonbasic_vars)

        # 1. Biến đổi hàng pivot (giải theo biến vào)
        old_pivot_row = self.D[leaving_row]
        new_b_r = self.b[leaving_row] / alpha
        inv_pivot = -ONE / alpha  # == 1 / pivot_elem

        new_pivot_row = [ZERO] * num_nb
        nonzero_cols: list[tuple[int, Fraction]] = []
        for q in range(num_nb):
            if q == entering_col:
                new_pivot_row[q] = inv_pivot
            else:
                val = old_pivot_row[q]
                if val != ZERO:
                    scaled = val / alpha
                    new_pivot_row[q] = scaled
                    nonzero_cols.append((q, scaled))

        self.b[leaving_row] = new_b_r
        self.D[leaving_row] = new_pivot_row

        # 2. Thế hàng pivot mới vào tất cả các hàng cơ sở khác có D[i][entering_col] != 0
        for i, row in enumerate(self.D):
            if i == leaving_row:
                continue
            factor = row[entering_col]
            if factor == ZERO:
                continue
            if new_b_r != ZERO:
                self.b[i] = self.b[i] + factor * new_b_r
            row[entering_col] = factor * inv_pivot
            for q, scaled_rq in nonzero_cols:
                row[q] = row[q] + factor * scaled_rq

        # 3. Thế hàng pivot mới vào dòng hàm mục tiêu xi
        c_enter = self.obj_coeffs[entering_col]
        if c_enter != ZERO:
            if new_b_r != ZERO:
                self.z0 = self.z0 + c_enter * new_b_r
            self.obj_coeffs[entering_col] = c_enter * inv_pivot
            for q, scaled_rq in nonzero_cols:
                self.obj_coeffs[q] = self.obj_coeffs[q] + c_enter * scaled_rq

        # 4. Hoán đổi nhãn biến cơ sở và phi cơ sở
        self.basic_vars[leaving_row], self.nonbasic_vars[entering_col] = (
            self.nonbasic_vars[entering_col],
            self.basic_vars[leaving_row],
        )

    def snapshot(
        self,
        step_index: int,
        phase: str,
        description: str,
        entering_var: int | None = None,
        leaving_var: int | None = None,
        pivot_coeff: Fraction | None = None,
        min_ratio: Fraction | None = None,
        ratio_candidates: list[RatioCandidate] | None = None,
    ) -> DictionarySnapshot:
        """Tạo bản sao bất biến trạng thái từ điển hiện tại phục vụ ghi vết Stepper."""
        return DictionarySnapshot(
            step_index=step_index,
            phase=phase,
            description=description,
            obj_name=self.obj_name,
            z0=self.z0,
            obj_coeffs=list(self.obj_coeffs),
            basic_vars=list(self.basic_vars),
            nonbasic_vars=list(self.nonbasic_vars),
            b=list(self.b),
            D=[list(row) for row in self.D],
            entering_var=entering_var,
            leaving_var=leaving_var,
            pivot_coeff=pivot_coeff,
            min_ratio=min_ratio,
            ratio_candidates=list(ratio_candidates or []),
            lcm_scale=self.lcm_scale(),
            max_denom_bits=self.max_denom_bits(),
        )
