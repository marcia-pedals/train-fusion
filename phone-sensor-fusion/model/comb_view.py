"""What the viewer's combs page shows (viewer/src/combs/): all three fitted spectral combs
(audio motor tone, resting accelerometer wheel/bogie, held accelerometer wheel) fitted on
every labelled ride, together with their ratio spectra, detected peaks, joint 2-D
wheel/wheelbase tables, on-line vs detuned prominence distributions, and raw vs isotonic LLR.

    <run>/combs.json
      z_edges, z2_edges, v_edges, detune, smooth, smooth_2d, llr_clip, min_v, peak_min_v
      combs         list of fitted comb objects:
        key, title, source, phone
        config        ratio_range, ratio_step, peak_prominence_db, max_partials, joint_wheel_1x
        n_frames, n_fast_frames
        ratios_grid, ratio_spectrum
        detected_peaks   [{ratio_peak, centroid, height_db, prominence_db, selected}]
        partials         1-D partials [{index, ratio, wavelength_m, height_db, prominence_db,
                           n_frames, band_counts, llr, raw_llr, p_on, p_off,
                           mean_llr_on, mean_llr_off, mean_z_on, mean_z_off}]
        joints           2-D joint pairs [{index, r1, r2, wavelength1_m, wavelength2_m,
                           merged_ratio, r_2x_ref, loc_min_v, rs_hi, z_edges, n_frames,
                           band_counts, llr, raw_llr, p_on, p_off, mean_llr_on, mean_llr_off,
                           mean_z1_on, mean_z2_on, mean_z1_off, mean_z2_off}]

Can also be run directly to add combs.json to an existing run folder:

    python -m model.comb_view <run_name>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import paths
from features import comb, frames as feat_frames, phone_state
from labels.frames import FrameLabels, frame_labels


def build(frames: list[dict], labels: list[FrameLabels]) -> dict:
    """Fit all three combs with full diagnostics using the exact same masks & settings as
    model/fit.py."""
    phone_p = phone_state.fit(frames, labels)
    phones = [phone_state.apply(phone_p, f) for f in frames]
    rest, held = (
        [(ph.argmax(axis=1) == k) & (l.phone == k) for ph, l in zip(phones, labels)]
        for k in (phone_state.RESTING, phone_state.HELD)
    )
    vs = [np.nan_to_num(l.v) for l in labels]
    known = [l.confident & np.isfinite(l.v) for l in labels]

    tone_specs = [comb.steady_removed(f, "tone_spec") for f in frames]
    acc_specs = [comb.steady_removed(f, "accel_spec") for f in frames]

    specs_list = [
        (
            "tone",
            "Audio motor tone",
            "audio",
            "all",
            comb.fit_diagnostics(
                tone_specs, frames[0]["tone_f"], vs, known,
                ratio_range=(12.0, 66.0), ratio_step=0.05,
            ),
        ),
        (
            "wheel/resting",
            "Accelerometer wheel & bogie (resting)",
            "accel",
            "resting",
            comb.fit_diagnostics(
                acc_specs, frames[0]["accel_f"], vs, [k & m for k, m in zip(known, rest)],
                ratio_range=(0.2, 1.38), ratio_step=0.0025,
                peak_prominence=comb.WHEEL_PEAK_PROMINENCE_DB,
                max_partials=comb.WHEEL_MAX_PARTIALS,
                joint_wheel_1x=True,
            ),
        ),
        (
            "wheel/held",
            "Accelerometer wheel (held)",
            "accel",
            "held",
            comb.fit_diagnostics(
                acc_specs, frames[0]["accel_f"], vs, [k & m for k, m in zip(known, held)],
                ratio_range=(0.2, 1.38), ratio_step=0.0025,
            ),
        ),
    ]

    combs_out = []
    for key, title, source, phone, diag in specs_list:
        if diag is None:
            continue
        combs_out.append({
            "key": key,
            "title": title,
            "source": source,
            "phone": phone,
            **diag,
        })

    return {
        "z_edges": comb.Z_EDGES.tolist(),
        "z2_edges": comb.Z2_EDGES.tolist(),
        "v_edges": comb.V_EDGES.tolist(),
        "detune": comb.DETUNE.tolist(),
        "min_v": comb.MIN_V,
        "peak_min_v": comb.PEAK_MIN_V,
        "smooth": comb.SMOOTH,
        "smooth_2d": comb.SMOOTH_2D,
        "llr_clip": list(comb.LLR_CLIP),
        "combs": combs_out,
    }


def export(frames: list[dict], labels: list[FrameLabels], run: Path) -> None:
    out = build(frames, labels)
    (run / "combs.json").write_text(json.dumps(out, separators=(",", ":")))


def main() -> None:
    ap = argparse.ArgumentParser(description="Write combs.json for one or more existing evaluation runs.")
    ap.add_argument("runs", nargs="+", help="Run folder name(s) under data/phone-sensor-fusion/eval/runs/")
    args = ap.parse_args()
    cache: dict[tuple[str, ...], str] = {}
    for name in args.runs:
        run = paths.RUNS / name
        if not run.exists():
            raise SystemExit(f"run not found: {run}")
        rides_dir = run / "rides"
        if rides_dir.exists():
            ids = tuple(sorted(p.name for p in rides_dir.iterdir() if p.is_dir() and (paths.LABELS / p.name / "speed.csv").exists()))
        else:
            ids = tuple(rid for rid in paths.labelled_ids() if (paths.LABELS / rid / "speed.csv").exists())
        if ids not in cache:
            F = []
            for rid in ids:
                f = feat_frames.load(rid, check=False, exclude=("tone_spec", "accel_spec"))
                comb.preload_steady(f, rid)
                F.append(f)
            L = [frame_labels(rid) for rid in ids]
            cache[ids] = json.dumps(build(F, L), separators=(",", ":"))
        dest = run / "combs.json"
        dest.write_text(cache[ids])
        print(f"wrote {dest} ({len(cache[ids]) / 1e3:.1f} KB, {len(ids)} rides)")


if __name__ == "__main__":
    main()
