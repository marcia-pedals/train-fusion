"""What the viewer's ride page shows, per test ride, written by pipeline.py next to the
evaluation (from the same cross-validated inference). What the model says goes into the
run's folder, <run>/rides/<id>/; the spectrograms, the same whatever the model, are
shared by every run, in data/phone-sensor-fusion/rides/<id>/:

  <run>/rides/<id>/
  meta.json        per-second series (speed, modes, regimes (standing first, then
                   states.REGIMES), the most likely (Viterbi) path's mode, regime and
                   speed, the causal localiser's
                   belief about the truth, and its best guess through the ride, right,
                   wrong or confidently wrong), the stops the localiser is given
                   (stations.stops; live: from the filtered modes; hindsight: from the
                   smoothed ones) and the distance it is given between each two, the
                   stops the labels make under the same rule and the distance between
                   each two,
                   the labelled door events and stops, where the
                   audio is, and how to read the binary files (spec and accel: in the shared folder)
  speed_filt.bin, speed_smooth.bin
                   the belief over speed per second, filtered and smoothed, uint8
                   [second][0 = standing, 1.. = speed grid], each second scaled to its peak (sqrt)
  comb_tone.bin, comb_wheel.bin
                   what the audio (motor tone) and accelerometer (wheel) line spectra say
                   about speed: the log-likelihood terms the HMM gets, same layout as the
                   speed beliefs (standing gets 0), uint8 128 + 127 x ll / COMB_LL_MAX

  rides/<id>/
  spec.bin, spec.json
                   audio spectrogram: written with the features (features/spectrogram.py),
                   not here; its shape is copied into each run's meta.json
  accel.bin        accelerometer line spectrum, 1 frame/s, 0..50 Hz, uint8 [second][bin]

Recording time t is seconds since the recording started; frame n covers [n, n + 1).
The audio file itself is served from the recording (vite.config.ts); `audio_t0` is the
recording time of its first sample.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import paths
from common.recording import Recording
from features import frames, phone_state, spectrogram
from labels import load
from labels.frames import CLOSE_CHIME, MOVING, OPEN, OPEN_CHIME, POST, PRE, UNKNOWN, FrameLabels, MODE_NAMES
from maps import track as trackmod
from model import emissions, fit, states, stations
from model.infer import Result

ACC_DB_MAX = 20.0  # accelerometer line prominence, 0..this dB mapped to 0..255
COMB_LL_MAX = 5.0  # comb log-likelihoods, nats: -this..this mapped to 1..255


def _r(x, nd=3):
    """Array -> JSON list, nan -> null."""
    x = np.asarray(x, dtype=float)
    if np.isfinite(x).all():
        return np.round(x, nd).tolist()
    if x.ndim > 1:
        return [_r(row, nd) for row in x]
    return [None if not np.isfinite(v) else round(float(v), nd) for v in x]


def _peak_scaled(p: np.ndarray) -> np.ndarray:
    m = p.max(axis=1, keepdims=True)
    return np.round(255 * np.sqrt(p / np.maximum(m, 1e-300))).astype(np.uint8)


_SPEEDS = np.r_[0.0, states.V_MOVING]  # the columns of states.speed_probs()


def _over_regimes(post: np.ndarray) -> np.ndarray:
    """[T, N] state probabilities -> [T, 1 + N_R]: standing, then each regime."""
    return np.c_[post[:, :states.N_STOPPED].sum(axis=1), states.regime_probs(post)]


def _guesses(place: np.ndarray, best_wrong: np.ndarray, wrong: np.ndarray) -> list[dict]:
    """The causal localiser's best guess through the ride, as stretches [t0, t1) of one
    (station, direction) and one status: "right", "wrong" (not the truth) or "confident"
    (confidently wrong, evaluate.FIX_P). Nothing before its first stop."""
    stations = trackmod.load().stations
    out = []
    for t in np.flatnonzero(place[:, 0] >= 0):
        a, d = (int(x) for x in place[t])
        g = {"station": stations[a], "dir": "south" if d == 0 else "north",
             "status": "confident" if wrong[t] else "wrong" if best_wrong[t] else "right"}
        if out and out[-1]["t1"] == t and all(out[-1][k] == g[k] for k in g):
            out[-1]["t1"] = int(t) + 1
        else:
            out.append({"t0": int(t), "t1": int(t) + 1, **g})
    return out


def _loc_patterns(trace: dict) -> dict | None:
    """Live pattern posteriors: either 1 Hz change-point series (`pattern_p_t`, `pattern_p_series`)
    from PF or legacy piecewise-constant stop-time posteriors (`pattern_p_filt`)."""
    pats = trace.get("patterns")
    if not pats:
        return None
    tr = trackmod.load()
    if trace.get("pattern_p_series") is not None and trace.get("pattern_p_t") is not None:
        ts = [int(t) for t in trace["pattern_p_t"]]
        ps = np.asarray(trace["pattern_p_series"], float)
        if len(ts) == 0:
            return None
    else:
        p_filt = trace.get("pattern_p_filt")
        if p_filt is None:
            return None
        priors = np.array([p.prior for p in pats], float)
        priors = priors / priors.sum()
        t_stop = [int(t) for t in trace["stops"]]
        if len(t_stop) and t_stop[0] == 0:
            ts = t_stop
            ps = np.asarray(p_filt, float)
        else:
            ts = [0, *t_stop]
            ps = np.vstack([priors[None, :], p_filt]) if len(p_filt) else priors[None, :]
    names = [f"{p.route or ('Unknown' if p.is_unknown else 'Pattern')} {'SB' if p.direction == 0 else 'NB'}"
             for p in pats]
    unknown = [bool(p.is_unknown) for p in pats]
    # For patterns sharing the same (name, unknown), compute stops beyond their common intersection
    groups: dict[tuple[str, bool], list[int]] = {}
    for m, key in enumerate(zip(names, unknown)):
        groups.setdefault(key, []).append(m)
    extra: list[list[str]] = [[] for _ in pats]
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        common = set.intersection(*(set(pats[m].stops) for m in idxs))
        for m in idxs:
            extra[m] = [tr.stations[s] for s in pats[m].stops if s not in common]
    ends = [[tr.stations[p.stops[0]], tr.stations[p.stops[-1]]] for p in pats]
    return {
        "names": names,
        "unknown": unknown,
        "ends": ends,
        "extra": extra,
        "t": ts,
        "p": _r(ps, 3),
    }


def _true_stops(lab: FrameLabels, stops: list[load.Stop]) -> list[dict]:
    """The stops the labels make under the localiser's own rule (stations.stops): from the
    first labelled door chime, then each labelled stand of STAND_MIN_S after moving for
    STAND_AFTER_MOVING_S. Each with the distance (m) from the one before (None for the
    first): the map distance if both are at labelled stops (within one's labelled times;
    the first's reaching back to the start of the recording, the last's on to its end),
    else the labelled speed summed between them, if it is labelled throughout."""
    T = len(lab.mode)
    chime = {"open_chime": (lab.mode == OPEN_CHIME).astype(float), "close_chime": (lab.mode == CLOSE_CHIME).astype(float)}
    # standing: a labelled mode other than moving; where the mode isn't labelled, the
    # labelled speed; where neither is, as the second before
    stand = np.zeros(T, bool)
    for t in range(T):
        if lab.mode[t] != UNKNOWN:
            stand[t] = lab.mode[t] != MOVING
        elif np.isfinite(lab.v[t]):
            stand[t] = lab.v[t] < 0.5
        else:
            stand[t] = stand[t - 1] if t else True
    ts = stations.stops_from(stations.start(chime), stand)
    spans = [[st.times.min(), st.times.max()] for st in stops]
    if spans:
        spans[0][0], spans[-1][1] = 0, T
    at = [next((st.station for st, (a, b) in zip(stops, spans) if a <= t + 0.5 <= b), None) for t in ts]
    out = []
    for k, t in enumerate(ts):
        m = None
        if k and at[k] is not None and at[k - 1] is not None:
            m = round(load.leg_m(at[k - 1], at[k]), 1)
        elif k and np.isfinite(lab.v[ts[k - 1]:t]).all():
            m = round(float(np.sum(lab.v[ts[k - 1]:t])), 1)
        out.append({"t": int(t), "m": m})
    return out


def _comb_u8(ll: np.ndarray) -> np.ndarray:
    """[T, N_V] log-likelihood over moving speeds -> [T, 1 + N_V] uint8, standing (0) first."""
    x = np.c_[np.zeros(len(ll)), ll]
    return np.round(128 + 127 * np.clip(x / COMB_LL_MAX, -1, 1)).astype(np.uint8)


def _levels(p: dict, f: dict, rumble_offset: float | None = None,
            rumble_offset_live: np.ndarray | None = None) -> dict:
    """The level measurements and the curves the model expects them on (model/emissions.py
    _level_ll): per curve the speed knots, mean level at each, sd and the weight its
    log-likelihood gets; None where the training data had too little for one."""
    curve = lambda q: q and {k: q[k] for k in ("knots", "mean", "sd", "weight") if k in q}
    lv = p["level"]
    rq = lv["rumble"]
    rumble_curve = curve(rq)
    if rumble_curve:
        if "stopped_mean" in rq:
            st = rq["stopped_mean"]
            # Viewer indexes stopped_mean by label mode 1..5 (PRE..POST); map merged POST -> CLOSED
            rumble_curve["stopped_mean"] = [st[states.idx(m)] for m in (PRE, OPEN_CHIME, OPEN, CLOSE_CHIME, POST)]
        for k in ("ar_phi", "ar_sd", "ar_weight"):
            if k in rq:
                rumble_curve[k] = rq[k]
        if rumble_offset is not None:
            rumble_curve["mean"] = [round(m + rumble_offset, 3) for m in rumble_curve["mean"]]
            if "stopped_mean" in rumble_curve:
                rumble_curve["stopped_mean"] = [round(m + rumble_offset, 3) for m in rumble_curve["stopped_mean"]]
    rumble_out: dict = {"x": _r(f["rumble_db"], 2), "curve": rumble_curve}
    if rumble_offset is not None:
        rumble_out["offset"] = round(float(rumble_offset), 2)
    if rumble_offset_live is not None:
        rumble_out["offset_live"] = _r(rumble_offset_live, 2)
    out = {
        "rumble": rumble_out,
        "vib": {"x": _r(f["vib_db"], 2), "curve": curve(lv.get("vib"))},
    }
    if "sway_cov_live" in f:
        out["sway"] = {
            "x": _r(frames.sway_db(f["sway_cov_live"]), 2),
            "curve": curve(lv.get("sway")),
            "curve_held": curve(lv.get("sway_held")),
        }
    return out


def _interval(post: np.ndarray, p: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Per second, the central `p` interval of the belief over speed."""
    cdf = np.cumsum(states.speed_probs(post), axis=1)
    lo = _SPEEDS[np.argmax(cdf >= (1 - p) / 2, axis=1)]
    hi = _SPEEDS[np.argmax(cdf >= 1 - (1 - p) / 2, axis=1)]
    return lo, hi


def _events(rid: str, stops: list[load.Stop]) -> list[dict]:
    """Labelled door chimes: the start and end of each opening and closing chime, at the
    stops and wherever modes.csv has more (doors reopened during a hold)."""
    out = []
    for st in stops:
        for kind, t in (("open", st.t_open), ("open_end", st.t_open_end), ("close", st.t_close), ("close_end", st.t_close_end)):
            if np.isfinite(t):
                out.append({"t": float(t), "kind": kind, "station": st.station})
    for a, b, mode in load.modes(rid):
        if mode in ("open_chime", "close_chime"):
            kind = mode.split("_")[0]
            out += [{"t": a, "kind": kind, "station": None}, {"t": b, "kind": f"{kind}_end", "station": None}]
    return sorted(out, key=lambda e: e["t"])


def export(rid: str, p: dict, res: Result, f: dict, lab: FrameLabels, stops: list[load.Stop], trace: dict, run: Path) -> None:
    """`p`: the parameters `res` was inferred with; `trace`: what evaluate.ride() filled in
    about the causal localiser; `run`: the run's folder."""
    shared = paths.derived("rides", rid, "meta.json").parent
    out = run / "rides" / rid
    out.mkdir(parents=True, exist_ok=True)
    rec = Recording(rid)
    T = len(res.v)

    acc_shape = (T, len(f["accel_f"]))
    acc_path = shared / "accel.bin"
    if not acc_path.exists() or acc_path.stat().st_size != acc_shape[0] * acc_shape[1]:
        raw_acc = f["accel_spec"] if "accel_spec" in f else frames.load_array(rid, "accel_spec")
        acc = np.round(255 * np.clip(raw_acc.astype(float) / ACC_DB_MAX, 0, 1)).astype(np.uint8)
        acc.tofile(acc_path)
    _peak_scaled(states.speed_probs(res.alpha)).tofile(out / "speed_filt.bin")
    _peak_scaled(states.speed_probs(res.gamma)).tofile(out / "speed_smooth.bin")
    phone_now = res.phone
    _comb_u8(res.tone_ll if res.tone_ll is not None else emissions.tone_ll(p, f)).tofile(out / "comb_tone.bin")
    _comb_u8(res.wheel_ll if res.wheel_ll is not None else emissions.wheel_ll(p, f, phone_now)).tofile(out / "comb_wheel.bin")

    v_filt_sd = np.sqrt(np.maximum(res.alpha @ states.V**2 - res.v_filt**2, 0))
    filt_lo, filt_hi = _interval(res.alpha)
    smooth_lo, smooth_hi = _interval(res.gamma)
    seg = rec.meta["audio"]["segments"][0]
    meta = {
        "id": rid, "T": T,
        "audio": {"file": seg["file"], "t0": float(rec.audio_t0)},
        "spec": spectrogram.shape(rid),
        "accel": {"file": "accel.bin", "fps": 1, "bins": int(acc_shape[1]), "frames": int(acc_shape[0]),
                  "fmax": float(f["accel_f"][-1])},
        "speed_post": {"filt": "speed_filt.bin", "smooth": "speed_smooth.bin", "bins": states.N_V + 1,
                       "dv": states.DV},
        "comb": {"tone": "comb_tone.bin", "wheel": "comb_wheel.bin", "ll_max": COMB_LL_MAX},
        "levels": _levels(p, f, res.rumble_offset, res.rumble_offset_live),
        "phone_states": list(phone_state.STATES),
        "mode_names": MODE_NAMES,
        "regime_names": list(states.REGIMES),
        "stops": [{"station": s.station, **{k: (float(v) if np.isfinite(v) else None) for k, v in
                   (("t_arrive", s.t_arrive), ("t_open", s.t_open), ("t_open_end", s.t_open_end),
                    ("t_close", s.t_close), ("t_close_end", s.t_close_end), ("t_depart", s.t_depart),
                    ("t_arrive_manual", s.t_arrive_manual), ("t_depart_manual", s.t_depart_manual))}}
                  for s in stops],
        "holds": [{"t_start": float(h.t_start), "t_end": float(h.t_end), "leg": h.leg} for h in load.holds(rid)],
        "events": _events(rid, stops),
        "series": {
            "v_smooth": _r(res.v, 2), "v_smooth_sd": _r(res.v_sd, 2),
            "v_filt": _r(res.v_filt, 2), "v_filt_sd": _r(v_filt_sd, 2),
            "v_filt_lo": _r(filt_lo, 2), "v_filt_hi": _r(filt_hi, 2),
            "v_smooth_lo": _r(smooth_lo, 2), "v_smooth_hi": _r(smooth_hi, 2),
            "v_label": _r(lab.v, 2), "v_label_confident": [int(c) for c in lab.confident],
            "v_label_source": [str(x) for x in lab.source],
            "mode_filt": _r(res.mode_p_filt, 3), "mode_smooth": _r(res.mode_p, 3),
            "mode_label": [int(m) for m in lab.mode],
            "mode_path": [int(m) for m in res.path_mode], "v_path": _r(res.path_v, 2),
            "regime_filt": _r(_over_regimes(res.alpha), 3), "regime_smooth": _r(_over_regimes(res.gamma), 3),
            "regime_path": [int(r) + 1 for r in res.path_regime],
            "loc_p_true": _r(trace["p_true"], 3), "loc_p_best": _r(trace["p_best"], 3),
            "loc_p_wrong": _r(trace["p_top_wrong"], 3),
            "phone": [int(k) for k in phone_now],
            "open_chime": _r(f["open_chime"], 2), "close_chime": _r(f["close_chime"], 2),
        },
        "chime_edges": list(fit.CHIME_EDGES),
        "loc_stops": [int(t) for t in trace["stops"]],
        "loc_stops_m": _r(trace["stops_m"], 1),
        "loc_stops_hindsight": [int(t) for t in trace["stops_hindsight"]],
        "loc_stops_hindsight_m": _r(trace["stops_hindsight_m"], 1),
        "true_stops": _true_stops(lab, stops),
        "loc_guesses": _guesses(trace["best_place"], trace["best_wrong"], trace["wrong"]),
        **({"loc_patterns": lp} if (lp := _loc_patterns(trace)) is not None else {}),
    }
    (out / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))


def write_stop_events(rid: str, stop_events_by_method: dict[str, list[dict]], run: Path) -> None:
    """Attach cross-validated detected stop events (1 Hz & 10 Hz across lags) to a ride's meta.json."""
    meta_path = run / "rides" / rid / "meta.json"
    if not meta_path.exists():
        return
    meta = json.loads(meta_path.read_text())
    meta["stop_events"] = stop_events_by_method
    meta_path.write_text(json.dumps(meta, separators=(",", ":")))


def write_stop_instances(rid: str, stop_instances: list[dict], run: Path) -> None:
    """Attach cross-validated real-time stop-timeline instances to a ride's meta.json."""
    meta_path = run / "rides" / rid / "meta.json"
    if not meta_path.exists():
        return
    meta = json.loads(meta_path.read_text())
    meta["stop_instances"] = stop_instances
    meta_path.write_text(json.dumps(meta, separators=(",", ":")))
