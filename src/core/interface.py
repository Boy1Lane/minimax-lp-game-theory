"""Định nghĩa kiểu dữ liệu đầu ra và giao thức Solver dùng chung."""

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class GameSolution:
    """Kết quả nghiệm tối ưu của trò chơi ma trận hai người tổng bằng 0.

    Quy ước theo R. J. Vanderbei (Chương 11):
    - A = [a_ij] là ma trận chi trả từ Row player (y) sang Column player (x).
    - x_star: chiến lược hỗn hợp tối ưu của Column player (Maximizer, chiều n).
    - y_star: chiến lược hỗn hợp tối ưu của Row player (Minimizer, chiều m).
    - value: giá trị trò chơi v* = u* = y*^T A x*.
    """

    x_star: Any
    y_star: Any
    value: float
    solver_name: str
    iterations: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class SolverProtocol(Protocol):
    """Giao thức chuẩn mà mọi bộ giải trò chơi ma trận phải tuân thủ."""

    def __call__(self, payoff_matrix: Any, **kwargs: Any) -> GameSolution:
        """Giải trò chơi ma trận A và trả về đối tượng GameSolution."""
        ...
