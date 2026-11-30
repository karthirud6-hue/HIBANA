import numpy as np

from src.temporal_decay import decay_weight


class FedAsyncBuffer:
    """Buffer of asynchronous client updates, aggregated with temporal decay weights."""

    def __init__(self, lam: float = 0.05):
        if lam < 0:
            raise ValueError("lam must be non-negative")
        self.lam = lam
        self._updates: list[tuple[np.ndarray, float]] = []

    def add(self, update, produced_at: float) -> None:
        self._updates.append((np.asarray(update, dtype=float), produced_at))

    def __len__(self) -> int:
        return len(self._updates)

    def aggregate(self, now: float) -> np.ndarray:
        if not self._updates:
            raise ValueError("cannot aggregate an empty buffer")
        if any(produced_at > now for _, produced_at in self._updates):
            raise ValueError("an update was produced after 'now'")

        updates = np.stack([u for u, _ in self._updates])
        raw = np.array(
            [decay_weight(now - produced_at, self.lam) for _, produced_at in self._updates]
        )
        weights = raw / raw.sum()
        return np.average(updates, axis=0, weights=weights)

    def clear(self) -> None:
        self._updates.clear()
