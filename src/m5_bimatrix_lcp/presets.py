"""Game kinh điển dạng ma trận CHI PHÍ (càng nhỏ càng tốt)."""

import numpy as np

PRESETS = {
    "Prisoner's Dilemma": {
        "A": np.array([[1, 3], [0, 2]]),
        "B": np.array([[1, 0], [3, 2]]),
        "actions": ["Im lặng", "Khai"],
    },
    "Battle of the Sexes": {
        "A": np.array([[1, 3], [3, 2]]),
        "B": np.array([[2, 3], [3, 1]]),
        "actions": ["Bóng đá", "Opera"],
    },
    "Chicken": {
        "A": np.array([[2, 3], [1, 12]]),
        "B": np.array([[2, 1], [3, 12]]),
        "actions": ["Né", "Lao tới"],
    },
}
