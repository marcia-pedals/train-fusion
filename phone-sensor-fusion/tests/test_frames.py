"""Resampling the motion sensors onto the features' grid (features/frames.py)."""

import numpy as np
import pytest

from features import frames


def _times(hz, seconds=20.0):
    """Uneven sample times, as phones give them."""
    n = int(seconds * hz)
    return (np.arange(n) + np.random.default_rng(1).uniform(-0.05, 0.05, n)) / hz


def _tone(t, f):
    return np.stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones_like(t)], axis=1)


@pytest.mark.parametrize("hz", [200, 416, 500])
def test_fast_samples_are_low_passed(hz):
    t = _times(hz)
    inner = slice(20, -20)  # (the ends, where the filter's reach isn't covered, are interpolated)
    grid = np.arange(0, t[-1], 1 / frames.IMU_FS)
    kept = frames.uniform_imu(t, _tone(t, 10.0))
    assert len(kept) == len(grid)
    assert np.abs(kept - _tone(grid, 10.0))[inner].max() < 0.03
    if hz > 200:  # (90 Hz at 200 Hz is nearly at the samples' own limit)
        folded = frames.uniform_imu(t, _tone(t, 90.0))  # would read as 10 Hz
        assert np.abs(folded[inner, :2]).max() < 0.03
        assert np.allclose(folded[inner, 2], 1)


def test_slow_samples_are_interpolated():
    """As before: what the model was fitted on doesn't change."""
    t = _times(100)
    x = _tone(t, 30.0)
    grid = np.arange(0, t[-1], 1 / frames.IMU_FS)
    assert np.array_equal(frames.uniform_imu(t, x), np.stack([np.interp(grid, t, c) for c in x.T], axis=1))


def test_a_gap_is_interpolated_over():
    t = _times(400)
    t = t[(t < 8) | (t > 9)]
    x = np.stack([t, 2 * t, np.ones_like(t)], axis=1)
    out = frames.uniform_imu(t, x)
    grid = np.arange(0, t[-1], 1 / frames.IMU_FS)
    assert np.isfinite(out).all()
    assert np.abs(out[:, 0] - np.maximum(grid, t[0])).max() < 0.01
