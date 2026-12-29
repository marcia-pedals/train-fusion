"""Unit tests for EN 12299 frequency-weighting filters and spatial binning."""

import numpy as np
from scipy import signal

from comfort.filters import apply_weighting, discrete_event_pde, moving_rms, wb_sos, wd_sos
from comfort.joint import fit_joint_profile
from comfort.pipeline import (
    _train_axes_gyro_frame,
    aggregate_track,
    bin_ride_series,
    fully_resting_mask,
    leg_positions,
)
from features import phone_state
from labels.frames import CLOSE_CHIME, MOVING, OPEN, OPEN_CHIME, POST, PRE
from maps import track as trackmod


def _gain(sos: np.ndarray, freq_hz: float, fs: float = 100.0) -> float:
    _, h = signal.sosfreqz(sos, worN=[freq_hz], fs=fs)
    return float(abs(h[0]))


def test_wd_frequency_response():
    """W_d horizontal weighting matches ISO 2631-1 / EN 12299 reference gains."""
    sos = wd_sos(100.0)
    # Reference gains from ISO 2631-1 Table 3 (within ~5% accounting for 100 Hz bilinear warping)
    assert abs(_gain(sos, 0.4) - 0.70) < 0.05
    assert abs(_gain(sos, 1.0) - 1.01) < 0.04
    assert abs(_gain(sos, 2.0) - 0.89) < 0.04
    assert abs(_gain(sos, 4.0) - 0.51) < 0.04
    assert abs(_gain(sos, 8.0) - 0.25) < 0.03
    assert _gain(sos, 20.0) < 0.12
    assert _gain(sos, 0.05) < 0.02  # DC / curving rejected


def test_wb_frequency_response():
    """W_b vertical weighting matches EN 12299 / BS 6841 reference gains."""
    sos = wb_sos(100.0)
    assert abs(_gain(sos, 0.4) - 0.28) < 0.04
    assert abs(_gain(sos, 1.0) - 0.40) < 0.04
    assert abs(_gain(sos, 2.5) - 0.50) < 0.06
    assert abs(_gain(sos, 5.0) - 0.96) < 0.07
    assert abs(_gain(sos, 8.0) - 1.04) < 0.07
    assert abs(_gain(sos, 16.0) - 0.88) < 0.08
    assert _gain(sos, 0.05) < 0.01  # DC / gravity rejected


def test_apply_weighting_and_moving_rms_sine():
    """A pure 1 Hz sine wave of amplitude A has W_d-weighted RMS ≈ A / sqrt(2) * |W_d(1 Hz)|."""
    fs = 100.0
    t = np.arange(0, 30.0, 1.0 / fs)
    amp = 0.5
    x = 9.81 + amp * np.sin(2.0 * np.pi * 1.0 * t)
    sos = wd_sos(fs)
    y = apply_weighting(x, sos)
    centers, rms = moving_rms(y, win_samples=500, step=25)
    # After filter settling (~5 s), RMS should match analytical value closely
    expected = (amp / np.sqrt(2.0)) * _gain(sos, 1.0, fs)
    settled = rms[centers / fs > 8.0]
    assert np.allclose(settled, expected, rtol=0.03)


def test_leg_positions_and_binning():
    tr = trackmod.load()
    s0, s1 = float(tr.stand(trackmod.SOUTH)[0]), float(tr.stand(trackmod.SOUTH)[1])
    map_m = s1 - s0
    v_smooth = np.full(100, map_m / 100.0)
    legs = [{"from_station": tr.stations[0], "to_station": tr.stations[1],
             "t_from_s": 0.0, "t_to_s": 100.0, "map_m": map_m}]
    t_eval = np.array([0.0, 25.0, 50.0, 75.0, 100.0, 110.0])
    s_eval = leg_positions(v_smooth, legs, tr, trackmod.SOUTH, t_eval)
    assert np.allclose(s_eval[:5], np.linspace(s0, s1, 5), atol=1e-6)
    assert np.isnan(s_eval[5])

    binned = bin_ride_series(
        np.array([10.0, 15.0, 60.0]),
        {"x": np.array([0.2, 0.4, 0.8])},
        np.array([True, True, True]),
        n_bins=5, bin_m=25.0,
    )
    assert np.isclose(binned["x"][0], 0.3)
    assert np.isnan(binned["x"][1])
    assert np.isclose(binned["x"][2], 0.8)


def test_aggregate_track_percentiles():
    tr = trackmod.load()
    n_bins = int(np.ceil(float(tr.profile(trackmod.SOUTH).s[-1]) / 25.0))
    rides = []
    for k, val in enumerate([0.1, 0.2, 0.3, 0.4, 0.5]):
        arr = np.full(n_bins, np.nan)
        arr[10] = val
        rides.append({
            "id": f"r{k}", "track": "sb", "from_station": tr.stations[0],
            "to_station": tr.stations[1], "phone": "resting",
            "binned": {"x": arr, "y": arr * 2, "z": arr * 3, "xyz": arr * 4},
        })
    agg = aggregate_track(rides, tr, trackmod.SOUTH, 25.0)
    assert agg["n"][10] == 5
    assert agg["n"][11] == 0
    assert np.isclose(agg["agg"]["p50"]["x"][10], 0.3)
    assert np.isclose(agg["agg"]["mean"]["x"][10], 0.3)
    assert np.isclose(agg["agg"]["p10"]["x"][10], 0.14)
    assert np.isclose(agg["agg"]["p90"]["x"][10], 0.46)
    assert agg["agg"]["p50"]["x"][11] is None


def test_fully_resting_mask():
    phone = np.full(30, phone_state.RESTING, dtype=int)
    phone[15] = phone_state.HELD  # single non-resting second at t=15
    m = fully_resting_mask(phone, pad_s=5)
    # Edges within 5 s of start/end are False
    assert not m[:5].any()
    assert not m[-5:].any()
    # [5..9] are all >=5 s from start and from t=15
    assert m[5:10].all()
    # [10..20] are within 5 s of t=15
    assert not m[10:21].any()
    # [21..24] are >=5 s from t=15 and from end (29)
    assert m[21:25].all()
    # Short recording shorter than 2*pad + 1 -> all False
    assert not fully_resting_mask(np.zeros(8, dtype=int), pad_s=5).any()


def test_discrete_event_pde_and_max_binning():
    fs = 100.0
    t = np.arange(0, 20.0, 1.0 / fs)
    # Small oscillation -> below EN 12299 dead-band, P_DE should be 0%
    quiet = 0.2 * np.sin(2.0 * np.pi * 1.0 * t)
    _, pde_q = discrete_event_pde(quiet, fs)
    assert np.all(pde_q == 0.0)
    # Large 1 Hz lateral swing (peak-to-peak ~3.0 m/s^2) -> positive P_DE
    # 0.1662 * 3.0 - 0.37 = 0.1286 -> ~12.9%
    loud = 1.5 * np.sin(2.0 * np.pi * 1.0 * t)
    centers, pde_l = discrete_event_pde(loud, fs)
    settled = pde_l[centers / fs > 5.0]
    assert np.all((settled > 8.0) & (settled < 20.0))

    # Max reducer in bin_ride_series keeps peak value in bin
    binned = bin_ride_series(
        np.array([10.0, 15.0, 20.0]),
        {"x": np.array([0.2, 0.9, 0.4])},
        np.array([True, True, True]),
        n_bins=3, bin_m=25.0, reducer="max",
    )
    assert np.isclose(binned["x"][0], 0.9)
    assert np.isnan(binned["x"][1])


def test_fit_joint_profile_recovers_gains_and_extrapolates_ends():
    # 4 rides with known gains [0.5, 1.0, 1.0, 2.0] over 100 bins.
    # Only ride 3 (gain=2.0) covers bins 80..99, testing end-of-line bias removal.
    b_true = np.linspace(0.10, 0.30, 100)
    g_true = np.array([0.5, 1.0, 1.0, 2.0])
    mat = g_true[:, None] * b_true[None, :]
    mat[:3, 80:] = np.nan
    # Inject a huge outlier on ride 0 at bin 40
    mat[0, 40] = 5.0

    profile, gains, sigmas = fit_joint_profile(mat)
    assert np.allclose(gains, g_true, rtol=0.02)
    mask = np.arange(100) != 40
    assert np.allclose(profile[mask], b_true[mask], rtol=0.01)
    # 50x outlier on 1 of 4 rides at bin 40 should barely move the Huber-inferred profile
    assert abs(profile[40] - b_true[40]) < 0.015
    assert np.all(np.isfinite(sigmas))


def test_train_axes_gyro_frame_smoke():
    """`_train_axes_gyro_frame` runs against current `model.along` API and returns orthonormal axes."""
    T = 40
    acc_frame = np.tile([0.0, 0.0, -1.0], (T, 1))
    # Simulate forward acceleration along +x on t=10..15 (accel reads -u)
    acc_frame[10:16, 0] = -0.1
    frame_q = np.tile([0.0, 0.0, 0.0, 1.0], (T, 1))
    # Lateral sway along y
    sway = np.zeros((T, 3, 3), dtype=float)
    sway[12:35, 1, 1] = 0.05
    open_chime = np.zeros(T, dtype=float)
    close_chime = np.zeros(T, dtype=float)
    open_chime[2:5] = 0.9
    close_chime[6:9] = 0.9
    f = {
        "acc_frame": acc_frame,
        "frame_q": frame_q,
        "sway_cov_frame": sway,
        "gyro_rms": np.full(T, -3.0),
        "open_chime": open_chime,
        "close_chime": close_chime,
    }
    mode = np.zeros((T, 6), dtype=float)
    mode[:2, PRE] = 1.0
    mode[2:5, OPEN_CHIME] = 1.0
    mode[5:6, OPEN] = 1.0
    mode[6:9, CLOSE_CHIME] = 1.0
    mode[9:10, POST] = 1.0
    mode[10:, MOVING] = 1.0
    v = np.zeros(T, dtype=float)
    v[10:16] = np.linspace(2.0, 12.0, 6)
    v[16:] = 12.0
    meta = {
        "T": T,
        "series": {
            "v_smooth": v.tolist(),
            "v_smooth_sd": np.full(T, 0.5).tolist(),
            "mode_smooth": mode.tolist(),
            "mode_filt": mode.tolist(),
            "phone": np.zeros(T, dtype=int).tolist(),
        },
    }
    u3, c3, up, calm_stop = _train_axes_gyro_frame(f, meta)
    assert u3.shape == (T, 3) and c3.shape == (T, 3) and up.shape == (T, 3)
    assert calm_stop.shape == (T,) and calm_stop.dtype == bool
    # Orthonormal basis at every second
    assert np.allclose(np.linalg.norm(u3, axis=1), 1.0, atol=1e-6)
    assert np.allclose(np.linalg.norm(c3, axis=1), 1.0, atol=1e-6)
    assert np.allclose(np.linalg.norm(up, axis=1), 1.0, atol=1e-6)
    assert np.allclose((u3 * up).sum(axis=1), 0.0, atol=1e-6)
    assert np.allclose((c3 * up).sum(axis=1), 0.0, atol=1e-6)
    assert np.allclose((u3 * c3).sum(axis=1), 0.0, atol=1e-6)
    # Forward axis aligns with +x (tolerance for small synthetic sequence)
    assert np.all(u3[10:, 0] > 0.9)
