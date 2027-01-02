"""Tiện ích số học phân số chính xác (`fractions.Fraction`) và định dạng LaTeX."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction
import math
from typing import Any

import numpy as np

MAX_FLOAT_LIMIT_DENOMINATOR = 10_000_000
FLOAT_SNAP_REL_TOL = 1e-12


def to_fraction(val: Any) -> Fraction:
    """Chuyển đổi một giá trị số bất kỳ sang `Fraction` không nhiễu nhị phân IEEE-754.

    - Giữ nguyên tuyệt đối với `Fraction`, `int`, `np.integer`, chuỗi phân số `"p/q"`.
    - Với `float` (ví dụ `1/6` từ mảng NumPy chia 6.0), tự động khôi phục phân số tối giản
      nếu sai khác tương đối nhỏ hơn `1e-12` để tránh mẫu số nhị phân $2^{53}$.
    """
    if isinstance(val, Fraction):
        return val
    if isinstance(val, (bool, np.bool_)):
        raise TypeError("Giá trị boolean không hợp lệ trong ma trận trả thưởng.")
    if isinstance(val, (int, np.integer)):
        return Fraction(int(val))
    if isinstance(val, str):
        text = val.strip()
        if not text:
            raise ValueError("Chuỗi rỗng không thể chuyển thành Fraction.")
        return Fraction(text)
    if isinstance(val, (float, np.floating)):
        f_val = float(val)
        if not math.isfinite(f_val):
            raise ValueError("Ma trận trả thưởng chứa giá trị NaN hoặc vô cực.")
        if f_val == 0.0:
            return Fraction(0)
        candidate = Fraction(f_val).limit_denominator(MAX_FLOAT_LIMIT_DENOMINATOR)
        if abs(float(candidate) - f_val) <= FLOAT_SNAP_REL_TOL * max(1.0, abs(f_val)):
            return candidate
        return Fraction(f_val)
    raise TypeError(f"Kiểu dữ liệu không được hỗ trợ cho Fraction: {type(val)!r}")


def to_fraction_matrix(payoff_matrix: Any) -> list[list[Fraction]]:
    """Kiểm tra tính hợp lệ và chuyển ma trận 2 chiều sang `list[list[Fraction]]`."""
    if isinstance(payoff_matrix, np.ndarray):
        if payoff_matrix.ndim != 2:
            raise ValueError(
                f"Ma trận trả thưởng phải có 2 chiều, nhận được {payoff_matrix.ndim}D."
            )
        rows_raw: Sequence[Any] = payoff_matrix.tolist()
    elif isinstance(payoff_matrix, Sequence) and not isinstance(payoff_matrix, (str, bytes)):
        rows_raw = payoff_matrix
    else:
        raise ValueError("Ma trận trả thưởng phải là mảng 2 chiều hoặc danh sách lồng nhau.")

    m = len(rows_raw)
    if m == 0:
        raise ValueError("Ma trận trả thưởng không được rỗng.")

    first_row = rows_raw[0]
    if not isinstance(first_row, Sequence) or isinstance(first_row, (str, bytes)):
        raise ValueError("Ma trận trả thưởng phải có 2 chiều.")
    n = len(first_row)
    if n == 0:
        raise ValueError("Ma trận trả thưởng không được có số cột bằng 0.")

    mat: list[list[Fraction]] = []
    for r_idx, row in enumerate(rows_raw):
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
            raise ValueError(f"Hàng {r_idx} không phải dãy hợp lệ.")
        if len(row) != n:
            raise ValueError(
                f"Ma trận không đều cột: hàng 0 có {n} cột nhưng hàng {r_idx} có {len(row)} cột."
            )
        mat.append([to_fraction(cell) for cell in row])
    return mat


def fraction_vector_to_numpy(vec: Sequence[Fraction]) -> np.ndarray:
    """Chuyển vector `Fraction` sang `np.ndarray` (`float64`) cho giao diện `GameSolution`."""
    return np.array([float(v) for v in vec], dtype=float)


def fraction_matrix_to_numpy(mat: Sequence[Sequence[Fraction]]) -> np.ndarray:
    """Chuyển ma trận `Fraction` sang `np.ndarray` (`float64`)."""
    return np.array([[float(cell) for cell in row] for row in mat], dtype=float)


def lcm_denominators(values: Iterable[Fraction]) -> int:
    """Tìm bội chung nhỏ nhất (LCM >= 1) của tất cả mẫu số để nhân nguyên bảng từ điển."""
    denoms = {v.denominator for v in values if v.denominator != 1}
    if not denoms:
        return 1
    return math.lcm(*denoms)


def max_denominator_bits(values: Iterable[Fraction]) -> int:
    """Độ dài bit lớn nhất của mẫu số trong tập phân số (phục vụ phân tích cỡ bit)."""
    max_bits = 1
    for v in values:
        bits = v.denominator.bit_length()
        if bits > max_bits:
            max_bits = bits
    return max_bits


def format_fraction_str(q: Fraction) -> str:
    """Định dạng `Fraction` ngắn gọn dạng chuỗi văn bản (`p` hoặc `p/d`)."""
    if q.denominator == 1:
        return str(q.numerator)
    return f"{q.numerator}/{q.denominator}"


def format_fraction_latex(q: Fraction) -> str:
    """Định dạng `Fraction` sang LaTeX (`-\\frac{|p|}{d}` hoặc số nguyên)."""
    if q.denominator == 1:
        return str(q.numerator)
    if q.numerator < 0:
        return rf"-\frac{{{abs(q.numerator)}}}{{{q.denominator}}}"
    return rf"\frac{{{q.numerator}}}{{{q.denominator}}}"
