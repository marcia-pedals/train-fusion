"""Candidate non-station holds (e.g. signal holds where the train stands with doors closed
between stations), to be checked by eye/ear before writing `<labels>/<id>/holds.csv`.

Combines four independent 1 Hz cues against each ride's own station-dwell floor:
  - calibrated world-frame magnetometer rate (`device_motion["mag"]` rotated by `q`, uT/s):
    rotation-invariant, so it separates dead stops from movement even when held in a hand;
  - high-band accelerometer vibration (15-45 Hz dB): sharp 10-20 dB drop at dead stops;
  - low-band accelerometer vibration (2-10 Hz dB);
  - audio rumble (20-70 Hz dB).

Where the phone is calm around a candidate's edges (`turn < 0.35 rad/s`), `t_start` and
`t_end` are refined to sub-second accuracy using the local gyro-frame longitudinal
acceleration (`labels.stop_times_accel.refine_hold_bounds`).

    python -m labels.propose_holds <recording-id> [...]
    python -m labels.propose_holds --all
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal

from common import paths
from common.dsp import quat_rotate
from common.recording import Recording
from features import frames
from labels import load
from labels.stop_times_accel import TURN_GATE, refine_hold_bounds

MIN_HOLD_S = 8
CLOSE_GAP_S = 3
STOP_MARGIN_S = 18.0   # ignore seconds within this margin of a known station stop's chimes
MAG_HOLD_UT_S = 1.2    # world-frame calibrated mag rate below which the train is near standstill


@dataclass
class HoldCandidate:
    t_start: float
    t_end: float
    leg: str
    mag_med: float
    rumble_rel: float
    vib_hi_rel: float
    vib_lo_rel: float
    start_turn: float
    end_turn: float


def _band_rms_1hz(x: np.ndarray, fs: int, band: tuple[float, float], T: int) -> np.ndarray:
    sos = signal.butter(4, band, btype="band", fs=fs, output="sos")
    n = T * fs
    x64 = np.asarray(x[:n], dtype=np.float64)
    if x64.ndim == 1:
        y = signal.sosfilt(sos, x64)
        p = y * y
    else:
        y = signal.sosfilt(sos, x64, axis=0)
        p = (y * y).sum(axis=1)
    if len(p) < n:
        p = np.r_[p, np.full(n - len(p), float(p[-1]) if len(p) else 0.0)]
    return 10.0 * np.log10(np.maximum(p.reshape(T, fs).mean(axis=1), 1e-16))


def _cal_mag_rate_1hz(rec: Recording, T: int) -> np.ndarray:
    """1 Hz world-frame calibrated magnetometer rate |dB_world/dt| in uT/s (nan if absent)."""
    out = np.full(T, np.nan, dtype=np.float64)
    if not rec.has("device_motion"):
        return out
    dm = rec.device_motion
    if "mag" not in dm or "q" not in dm or len(dm["t"]) < 20:
        return out
    mag = dm["mag"]
    q = dm["q"]
    t_dm = dm["t"]
    ok = np.isfinite(mag).all(axis=1) & np.isfinite(q).all(axis=1)
    if ok.sum() < 20:
        return out
    bw = quat_rotate(q[ok], mag[ok])
    t_ok = t_dm[ok]
    t_grid = np.arange(T, dtype=np.float64) + 0.5
    bw1 = np.stack([np.interp(t_grid, t_ok, bw[:, i]) for i in range(3)], axis=1)
    # Central 1 s difference (uT/s)
    rate = np.zeros(T, dtype=np.float64)
    if T > 2:
        rate[1:-1] = 0.5 * np.linalg.norm(bw1[2:] - bw1[:-2], axis=1)
        rate[0] = rate[1]
        rate[-1] = rate[-2]
    rate[np.linalg.norm(bw1, axis=1) < 1.0] = np.nan
    return rate


def _stop_spans_and_legs(rid: str, T: int) -> tuple[list[tuple[float, float, str]], np.ndarray]:
    """Return known stop intervals `(t_lo, t_hi, station)` and boolean mask of known dwell seconds."""
    dwell = np.zeros(T, dtype=bool)
    spans: list[tuple[float, float, str]] = []
    stops_path = paths.LABELS / rid / "stops.csv"
    if not stops_path.exists():
        return spans, dwell
    for st in load.stops(rid):
        ts = st.times
        if not len(ts):
            continue
        a = float(st.t_still) if np.isfinite(st.t_still) else float(ts.min())
        b = float(st.t_leave) if np.isfinite(st.t_leave) else float(ts.max())
        spans.append((a, b, st.station))
        if st.doors and np.isfinite(st.t_open) and np.isfinite(st.t_close):
            i0 = max(0, int(np.ceil(st.t_open)))
            i1 = min(T, int(np.floor(st.t_close)))
            if i1 > i0:
                dwell[i0:i1] = True
    return spans, dwell


def find_holds(rid: str, min_dur_s: int = MIN_HOLD_S) -> list[HoldCandidate]:
    """Scan one recording for non-station hold candidates between station stops."""
    rec = Recording(rid)
    ta, a_raw = rec.accel
    tg, g_raw = rec.gyro
    aud = frames.aligned_audio(rec)
    T = int(min(float(ta[-1]), len(aud) / frames.FS, rec.duration))
    if T < 30:
        return []

    a100 = frames.uniform_imu(ta, a_raw)
    g100 = frames.uniform_imu(tg, g_raw)
    rumble = _band_rms_1hz(aud, frames.FS, (20.0, 70.0), T)
    vib_lo = _band_rms_1hz(a100, frames.IMU_FS, (2.0, 10.0), T)
    vib_hi = _band_rms_1hz(a100, frames.IMU_FS, (15.0, 45.0), T)
    gyro_rms = frames.gyro_ac_rms(g100, T)
    mag_rate = _cal_mag_rate_1hz(rec, T)

    spans, dwell = _stop_spans_and_legs(rid, T)

    # Active ride window: between first and last known stop (or whole ride if unlabelled)
    active = np.ones(T, dtype=bool)
    if len(spans) >= 2:
        active[:max(0, int(spans[0][1] + STOP_MARGIN_S))] = False
        active[min(T, int(spans[-1][0] - STOP_MARGIN_S)):] = False
    for a, b, _ in spans:
        i0 = max(0, int(a - STOP_MARGIN_S))
        i1 = min(T, int(b + STOP_MARGIN_S))
        active[i0:i1] = False

    # Reference dwell floor (from labelled station dwells, else bottom 10th percentile)
    ok_r = np.isfinite(rumble) & (rumble > -100.0)
    if dwell.sum() >= 15 and (dwell & ok_r).sum() >= 10:
        rum_floor = float(np.median(rumble[dwell & ok_r]))
    else:
        rum_floor = float(np.quantile(rumble[ok_r], 0.10)) if ok_r.any() else -60.0

    rest_mask = gyro_rms < -1.52  # ~0.03 rad/s
    if (dwell & rest_mask).sum() >= 15:
        vh_floor = float(np.median(vib_hi[dwell & rest_mask]))
        vl_floor = float(np.median(vib_lo[dwell & rest_mask]))
    elif rest_mask.sum() >= 30:
        vh_floor = float(np.quantile(vib_hi[rest_mask], 0.08))
        vl_floor = float(np.quantile(vib_lo[rest_mask], 0.08))
    else:
        vh_floor = float(np.quantile(vib_hi, 0.08))
        vl_floor = float(np.quantile(vib_lo, 0.08))

    # Multi-sensor standstill mask
    has_mag = np.isfinite(mag_rate)
    rum_low = ok_r & (rumble <= rum_floor + 3.5)
    vh_low = rest_mask & (vib_hi <= vh_floor + 4.5)
    vl_low = rest_mask & (vib_lo <= vl_floor + 5.0)
    mag_low = has_mag & (mag_rate <= MAG_HOLD_UT_S)

    # With calibrated mag:
    #   - resting phone: require low mag AND low high-band vibration (rejects slow-rolling trains)
    #   - held phone: require low mag AND low audio rumble
    # Without calibrated mag: require resting AND low vib_hi AND low vib_lo AND low rumble
    stand_with_mag = mag_low & ((rest_mask & vh_low & (rumble <= rum_floor + 6.0))
                                | ((~rest_mask) & rum_low))
    stand_no_mag = (~has_mag) & vh_low & rum_low & vl_low
    stand = active & (stand_with_mag | stand_no_mag)

    # Bridge brief passing-train or phone-bump gaps (<= CLOSE_GAP_S)
    stand_closed = ndimage.binary_closing(stand, np.ones(CLOSE_GAP_S + 1, dtype=bool))
    lab, _ = ndimage.label(stand_closed)

    ta_a = (ta, a_raw)
    tg_g_dm = (rec.device_motion["t"], rec.device_motion["rot"], True) if rec.has("device_motion") else (tg, g_raw, False)

    out: list[HoldCandidate] = []
    for (sl,) in ndimage.find_objects(lab):
        a0, b0 = int(sl.start), int(sl.stop)
        if b0 - a0 < min_dur_s:
            continue
        # Verify the core isn't mostly bridged gap
        if stand[a0:b0].mean() < 0.65:
            continue
        # Determine surrounding leg name if stops.csv exists
        leg = ""
        for p, q in zip(spans[:-1], spans[1:]):
            if p[1] <= a0 and b0 <= q[0]:
                leg = f"{p[2]} > {q[2]}"
                break
        ns, ts_turn, ne, te_turn = refine_hold_bounds(rec, float(a0), float(b0),
                                                      turn_gate=TURN_GATE, ta_a=ta_a, tg_g_dm=tg_g_dm)
        mr = mag_rate[a0:b0]
        mag_med = float(np.nanmedian(mr)) if np.isfinite(mr).any() else np.nan
        out.append(HoldCandidate(
            t_start=round(ns, 2),
            t_end=round(ne, 2),
            leg=leg,
            mag_med=round(mag_med, 2) if np.isfinite(mag_med) else np.nan,
            rumble_rel=round(float(np.median(rumble[a0:b0]) - rum_floor), 1),
            vib_hi_rel=round(float(np.median(vib_hi[a0:b0]) - vh_floor), 1),
            vib_lo_rel=round(float(np.median(vib_lo[a0:b0]) - vl_floor), 1),
            start_turn=ts_turn,
            end_turn=te_turn,
        ))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rids", nargs="*", help="Recording IDs to scan")
    ap.add_argument("--all", action="store_true", help="Scan all labelled recordings")
    ap.add_argument("--min-dur", type=int, default=MIN_HOLD_S, help=f"Minimum hold duration s (default {MIN_HOLD_S})")
    args = ap.parse_args(argv)

    rids = paths.labelled_ids() if args.all else args.rids
    if not rids:
        ap.error("Specify one or more recording IDs, or --all.")

    for rid in rids:
        cands = find_holds(rid, min_dur_s=args.min_dur)
        if not cands and args.all:
            continue
        print(f"## {rid}  ({len(cands)} candidate{'s' if len(cands) != 1 else ''})")
        for c in cands:
            leg_s = f"  [{c.leg}]" if c.leg else ""
            print(f"  {c.t_start:7.2f} - {c.t_end:7.2f} ({c.t_end - c.t_start:5.1f} s)"
                  f"  mag={c.mag_med:4.2f} uT/s  rum={c.rumble_rel:+4.1f} dB"
                  f"  vibH={c.vib_hi_rel:+4.1f} dB  vibL={c.vib_lo_rel:+4.1f} dB"
                  f"  turn={c.start_turn:.2f}/{c.end_turn:.2f}{leg_s}")


if __name__ == "__main__":
    main()
