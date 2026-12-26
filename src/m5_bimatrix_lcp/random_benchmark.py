"""So sánh Lemke-Howson và Support Enumeration trên game ngẫu nhiên."""

import numpy as np

from .lemke_howson import lemke_howson
from .support_enum import support_enumeration


def run(size, games=20, seed=2026):
    rng = np.random.default_rng(seed + size)
    pivots, total, found = [], 0, 0
    for _ in range(games):
        A = rng.integers(0, 100, size=(size, size))
        B = rng.integers(0, 100, size=(size, size))
        all_eq = support_enumeration(A, B)
        lh = []
        for k in range(2 * size):
            x, y, steps = lemke_howson(A, B, k)
            pivots.append(steps)
            if not any(np.allclose(x, a, atol=1e-6) and np.allclose(y, b, atol=1e-6)
                       for a, b in lh):
                lh.append((x, y))
        total += len(all_eq)
        found += len(lh)
    return total / games, found / games, float(np.mean(pivots)), max(pivots)


def main():
    for size in range(2, 6):
        ne, lh, mean, worst = run(size)
        print(f"{size}x{size}: SE={ne:.2f} LH={lh:.2f} pivot_tb={mean:.2f} max={worst}")


if __name__ == "__main__":
    main()
