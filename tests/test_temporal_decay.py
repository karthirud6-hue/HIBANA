import math
import pytest
from src.temporal_decay import decay_weight


def test_fresh_update_has_full_weight():
    assert decay_weight(0.0) == 1.0


def test_weight_decreases_with_staleness():
    assert decay_weight(1.0) > decay_weight(5.0)


def test_matches_formula():
    assert math.isclose(decay_weight(2.0, lam=0.1), math.exp(-0.2))


def test_negative_staleness_rejected():
    with pytest.raises(ValueError):
        decay_weight(-1.0)
