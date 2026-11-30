import math


def decay_weight(staleness: float, lam: float = 0.05) -> float:
    """Exponential temporal decay: w = exp(-lam * staleness).

    staleness: time since the update was produced (same units as 1/lam)
    lam: decay rate, must be >= 0
    """
    if staleness < 0:
        raise ValueError("staleness cannot be negative")
    if lam < 0:
        raise ValueError("lam must be non-negative")
    return math.exp(-lam * staleness)
