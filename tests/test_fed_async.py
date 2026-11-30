import numpy as np
import pytest
from src.fed_async import FedAsyncBuffer


def test_empty_buffer_raises():
    buf = FedAsyncBuffer()
    with pytest.raises(ValueError):
        buf.aggregate(now=0.0)


def test_single_update_returned_unchanged():
    buf = FedAsyncBuffer(lam=0.05)
    buf.add(np.array([1.0, 2.0]), produced_at=0.0)
    result = buf.aggregate(now=10.0)
    np.testing.assert_allclose(result, [1.0, 2.0])


def test_fresh_update_dominates_stale_one():
    buf = FedAsyncBuffer(lam=0.5)
    buf.add(np.array([0.0]), produced_at=0.0)
    buf.add(np.array([10.0]), produced_at=10.0)
    result = buf.aggregate(now=10.0)
    assert result[0] > 5.0


def test_equal_staleness_gives_simple_mean():
    buf = FedAsyncBuffer(lam=0.05)
    buf.add(np.array([2.0]), produced_at=5.0)
    buf.add(np.array([4.0]), produced_at=5.0)
    result = buf.aggregate(now=8.0)
    np.testing.assert_allclose(result, [3.0])


def test_future_update_rejected():
    buf = FedAsyncBuffer()
    buf.add(np.array([1.0]), produced_at=5.0)
    with pytest.raises(ValueError):
        buf.aggregate(now=4.0)


def test_negative_lam_rejected():
    with pytest.raises(ValueError):
        FedAsyncBuffer(lam=-0.1)
