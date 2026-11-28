import numpy as np

def quantise_input(x: np.ndarray, scale: float, zeroPoint: int) -> np.ndarray:
    """float input in [0, 1] -> int8, rounding half away from zero like C++ lroundf."""
    v = x / scale
    v = np.sign(v) * np.floor(np.abs(v) + 0.5)
    return np.clip(v + zeroPoint, -128, 127).astype(np.int8)
