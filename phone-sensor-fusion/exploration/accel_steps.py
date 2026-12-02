"""Can short-term *changes* in acceleration stand in for calibrated along-track acceleration?

The idea: a regime change (coasting -> braking, say) is a step in the train's acceleration.
The difference between the mean acceleration just after a moment and just before it,

    d(t) = mean a over [t + GAP, t + GAP + W]  -  mean a over [t - GAP - W, t - GAP],

needs no zero (offset) and, as a horizontal magnitude, no axis or sign. Hand motion has
bounded position, so its mean over W seconds is (change in hand velocity) / W: small. What
it can't survive is tilt (1 degree = 0.17 m/s^2), so each sample is first rotated into a
frame that doesn't turn with the phone:

  gyro   the gyroscope integrated (bias: its median while resting, else over the ride).
         Gravity is constant in that frame over a few seconds, so it cancels in d
  ios    iOS's own attitude (device_motion.csv), z up. Its tilt is corrected towards the
         accelerometer, so a sustained train acceleration may leak into "gravity": the
         leak test below measures how fast

Against the labels: the labelled speed's own d (same windows), and the sideways
acceleration on curves, v^2 * curvature at the labelled position, which the horizontal
magnitude can't tell from a regime change.

Leak test: on resting stretches with iOS device motion, the acceleration along the
stretch's principal axis from the raw accelerometer (zero = stretch mean: no leak) and from
iOS's user_accel, averaged over the onsets of long accelerations and brakings.

Caveat: on legs where the phone lay still the labelled speed *is* the integrated
accelerometer (labels/build_speed.py, source "accel"), so agreement there is partly by
construction; legs labelled from the motor tone ("tone") are independent.

Writes data/phone-sensor-fusion/exploration/accel_steps.json, which the viewer's
#/accel-steps page draws.

    python -m exploration.accel_steps
"""

import json

import numpy as np

from common import paths
from common.recording import Recording
from labels import load
from labels.frames import frame_labels
from labels.position import position
from maps import track as trackmod
from maps.track import DECLINATION_DEG
from model import fit, states

G = 9.80665
W, GAP = 3.0, 1.0
REACH = int(np.ceil(W + GAP)) + 1  # frames either side a window touches
CHANGE, QUIET = 0.3, 0.1  # |labelled d| at least / below this, m/s^2
THRESH = 0.25  # detection threshold on |measured d| for the rates
LAT_BIG = 0.15  # |sideways d| above this counts as "on a curve"
LEAK_SPAN = (-5, 40)
EV_SPAN = 20  # s either side of a labelled arrival / departure
ARRIVE_BEFORE_OPEN, DEPART_AFTER_CLOSE = 2.0, 5.1
PHONE = ("resting", "held", "handled")


def qmul(a, b):
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def qrot(q, v):
    u, w = q[:, :3], q[:, 3:4]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def integrate_gyro(t, w):
    """Phone -> (drifting, arbitrary) inertial frame quaternions at each sample: prefix
    product of the per-sample rotations, by doubling."""
    dt = np.diff(t, prepend=t[0])[:, None]
    rv = w * dt
    ang = np.linalg.norm(rv, axis=1, keepdims=True)
    axis = np.divide(rv, ang, out=np.zeros_like(rv), where=ang > 0)
    q = np.concatenate([axis * np.sin(ang / 2), np.cos(ang / 2)], axis=1)
    k = 1
    while k < len(q):
        q[k:] = qmul(q[:-k].copy(), q[k:])
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        k *= 2
    return q


def window_means(t, x, centres, lo, hi):
    """Mean of x (sampled at t) over [c + lo, c + hi] for every centre c."""
    dt = np.diff(t, prepend=t[0])
    C = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x[1:] * dt[1:, None] if x.ndim > 1 else x[1:] * dt[1:], axis=0)])
    a, b = centres + lo, centres + hi
    interp = (lambda p: np.stack([np.interp(p, t, C[:, j]) for j in range(C.shape[1])], 1)) if x.ndim > 1 else (lambda p: np.interp(p, t, C))
    return (interp(b) - interp(a)) / (hi - lo)


def step(t, x, centres):
    return window_means(t, x, centres, GAP, GAP + W) - window_means(t, x, centres, -GAP - W, -GAP)


def horizontal(d, up):
    return d - (d * up).sum(1, keepdims=True) * up


def nan_list(x, nd=3):
    return [None if not np.isfinite(v) else round(float(v), nd) for v in x]


def leak_curves(rec, lab, regime):
    """Event-aligned mean acceleration along the resting stretch's axis: labelled, raw
    accelerometer, iOS user_accel. Onsets of >= 20 s accelerating and >= 12 s braking."""
    dm = rec.device_motion
    T = len(lab.v)
    c = np.arange(T) + 0.5
    raw = np.stack([np.interp(c, dm["t"], dm["gravity"][:, j] + dm["user_accel"][:, j]) for j in range(3)], 1)
    user = np.stack([np.interp(c, dm["t"], dm["user_accel"][:, j]) for j in range(3)], 1)
    a_lab = np.gradient(lab.v)
    out = {"accel": [], "brake": []}
    rest = np.r_[False, lab.phone == 0, False]
    e = np.flatnonzero(rest[1:] != rest[:-1])
    for a, b in zip(e[::2], e[1::2]):
        a, b = a + 3, b - 3
        if b - a < 90:
            continue
        sl = slice(a, b)
        g = raw[sl].mean(0)
        up = -g / np.linalg.norm(g)
        hr = horizontal(raw[sl] - g, np.tile(up, (b - a, 1)))
        axis = np.linalg.eigh(np.cov(hr.T))[1][:, -1]
        ar, au = -G * hr @ axis, -G * horizontal(user[sl], np.tile(up, (b - a, 1))) @ axis
        ok = np.isfinite(a_lab[sl]) & lab.confident[sl]
        if ok.sum() < 30:
            continue
        s = np.sign(np.corrcoef(ar[ok], a_lab[sl][ok])[0, 1])
        ar, au = ar * s, au * s
        r = regime[sl]
        for kind, want, min_len in (("accel", (states.ACCEL_PART, states.ACCEL_FULL), 20), ("brake", (states.BRAKING,), 12)):
            isw = np.isin(r, want)
            for i in np.flatnonzero(isw[1:] & ~isw[:-1]) + 1:
                if i + LEAK_SPAN[0] < 0 or i + LEAK_SPAN[1] > len(r) or not isw[i:i + min_len].all():
                    continue
                j = slice(i + LEAK_SPAN[0], i + LEAK_SPAN[1])
                if not lab.confident[sl][j].all():
                    continue
                out[kind].append(np.stack([a_lab[sl][j], ar[j], au[j]]))
    return out


def ride(rid, name, label_regime, tr):
    rec = Recording(rid)
    lab = frame_labels(rid)
    T = len(lab.v)
    centres = np.arange(T, dtype=float)  # frame t's boundary with t - 1: where a change into frame t happens
    ta, acc = rec.accel
    tg, gyr = rec.gyro
    gyr = np.stack([np.interp(ta, tg, gyr[:, j]) for j in range(3)], 1)
    frame_of = np.clip(ta.astype(int), 0, T - 1)
    resting = lab.phone[frame_of] == 0
    bias = np.median(gyr[resting], 0) if resting.sum() > 6000 else np.median(gyr, 0)
    q = integrate_gyro(ta, gyr - bias)
    fw = qrot(q, acc)  # reading in g, inertial frame
    up_g = -window_means(ta, fw, centres, -30, 30)
    up_g /= np.linalg.norm(up_g, axis=1, keepdims=True)
    d_gyro = horizontal(-G * step(ta, fw, centres), up_g)

    out = {"name": name, "T": T, "has_ios": rec.has("device_motion"), "bias_mrad_s": (bias * 1000).round(2).tolist()}
    d_ios = np.full((T, 3), np.nan)
    if rec.has("device_motion"):
        dm = rec.device_motion
        qi = dm["q"] / np.linalg.norm(dm["q"], axis=1, keepdims=True)
        f = dm["gravity"] + dm["user_accel"]
        if qrot(qi[::100], dm["gravity"][::100])[:, 2].mean() > qrot(qi[::100] * [-1, -1, -1, 1], dm["gravity"][::100])[:, 2].mean():
            qi = qi * [-1, -1, -1, 1]
        fwi = qrot(qi, f)
        d_ios = -G * step(dm["t"], fwi, centres)
        d_ios[:, 2] = 0
        bias_ios = np.median(np.stack([np.interp(dm["t"], tg, rec.gyro[1][:, j]) for j in range(3)], 1) - dm["rot"], 0)
        out["bias_ios_mrad_s"] = (bias_ios * 1000).round(2).tolist()

    # labels
    tc = np.arange(T) + 0.5
    v = lab.v.copy()
    ok_v = np.isfinite(v)
    vi = np.interp(tc, tc[ok_v], v[ok_v]) if ok_v.any() else np.zeros(T)
    d_lab = step(tc, np.gradient(vi), centres)
    try:
        pos, direction = position(rid)
    except Exception:
        pos, direction = np.full(T, np.nan), 1
    kappa = tr.curvature_at(np.nan_to_num(pos))
    lat = np.where(np.isfinite(pos), vi**2 * kappa, np.nan)
    lat_f = np.nan_to_num(lat)
    d_lat = window_means(tc, lat_f, centres, GAP, GAP + W) - window_means(tc, lat_f, centres, -GAP - W, -GAP)

    # signed along-track from iOS's heading
    d_ios_long = np.full(T, np.nan)
    if out["has_ios"]:
        hm = np.radians(tr.heading_at(np.nan_to_num(pos), direction) - DECLINATION_DEG)
        u = np.stack([np.cos(hm), -np.sin(hm), np.zeros(T)], 1)  # world x magnetic north, y west
        d_ios_long = np.where(np.isfinite(pos), (d_ios * u).sum(1), np.nan)

    # usable frames: labels confident and finite, on the train, one phone state, over the windows
    good = lab.confident & ok_v & (lab.on_train == 1)
    usable = np.zeros(T, bool)
    state = np.full(T, -1)
    src = np.full(T, "", dtype=object)
    for t in range(REACH, T - REACH):
        sl = slice(t - REACH, t + REACH)
        if good[sl].all() and (lab.phone[sl] == lab.phone[t]).all():
            usable[t] = True
            state[t] = lab.phone[t]
            s = set(lab.source[sl]) - {"dwell"}
            src[t] = s.pop() if len(s) == 1 else ("dwell" if not s else "mixed")
    # standing at a platform the whole span, one phone state: the train's acceleration is 0
    standing = np.zeros(T, bool)
    for t in range(REACH, T - REACH):
        sl = slice(t - REACH, t + REACH)
        if (lab.v[sl] == 0).all() and (lab.phone[sl] == lab.phone[t]).all() and (lab.on_train[sl] == 1).all():
            standing[t] = True
    events = []
    for st in load.stops(rid):
        # unlabelled wheel stop / start: from the chimes (on the rides that have both: open
        # chime 2.0 s after the stop, +-0.6; start 5.1 s after the close chime ends, 4.8-10)
        arrive = st.t_arrive if np.isfinite(st.t_arrive) else st.t_open - ARRIVE_BEFORE_OPEN
        depart = st.t_depart if np.isfinite(st.t_depart) else st.t_close_end + DEPART_AFTER_CLOSE
        for kind, te in (("arrive", arrive), ("depart", depart)):
            if np.isfinite(te) and EV_SPAN < te < T - EV_SPAN:
                ph = lab.phone[int(te) - 5:int(te) + 5]
                # 0 resting throughout, 1 in a hand throughout (held or handled), -1 mixed
                events.append({"kind": kind, "t": round(float(te), 1), "state": 0 if (ph == 0).all() else (1 if (ph > 0).all() else -1)})
    out["events"] = events
    regime = label_regime(lab.v, lab.confident)
    regime = np.where(lab.v < 0.3, 4, regime)  # standing

    out["series"] = {
        "v": nan_list(lab.v, 2), "regime": regime.tolist(), "usable": usable.astype(int).tolist(),
        "state": state.tolist(), "src": src.tolist(), "standing": standing.astype(int).tolist(),
        "phone": lab.phone.tolist(),
        "d_lab": nan_list(d_lab), "d_lat": nan_list(np.where(np.isfinite(pos), d_lat, np.nan)),
        "d_gyro": nan_list(np.linalg.norm(d_gyro, axis=1)),
        "d_ios": nan_list(np.linalg.norm(d_ios, axis=1)), "d_ios_long": nan_list(d_ios_long),
    }
    leaks = leak_curves(rec, lab, regime) if out["has_ios"] else {"accel": [], "brake": []}
    return out, leaks


def summarise(rides):
    """Per method x phone state x label source: how |measured d| separates changes from quiet."""
    rows = []
    cols = {k: [] for k in ("d_lab", "d_lat", "d_gyro", "d_ios", "state", "src", "ride", "usable", "regime")}
    for r in rides:
        s = r["series"]
        for k in cols:
            if k == "ride":
                cols[k].append(np.full(r["T"], r["name"], dtype=object))
            elif k in ("state", "usable", "regime"):
                cols[k].append(np.array(s[k]))
            elif k == "src":
                cols[k].append(np.array(s[k], dtype=object))
            else:
                cols[k].append(np.array([np.nan if x is None else x for x in s[k]], float))
    c = {k: np.concatenate(v) for k, v in cols.items()}
    lab_abs = np.abs(c["d_lab"])
    change = c["usable"].astype(bool) & (lab_abs >= CHANGE)
    quiet = c["usable"].astype(bool) & (lab_abs < QUIET)
    for method in ("d_gyro", "d_ios"):
        for st in range(3):
            for src in ("all", "tone", "accel"):
                sel = c["state"] == st
                if src != "all":
                    sel &= c["src"] == src
                m = np.isfinite(c[method])
                ch, qu = change & sel & m, quiet & sel & m
                if qu.sum() < 30:
                    continue
                x_ch, x_qu = c[method][ch], c[method][qu]
                has_ch = len(x_ch) >= 10
                # AUC: P(|d| at a change > |d| when quiet)
                allx = np.concatenate([x_ch, x_qu])
                rk = allx.argsort().argsort() + 1
                auc = (rk[:len(x_ch)].sum() - len(x_ch) * (len(x_ch) + 1) / 2) / (len(x_ch) * len(x_qu)) if has_ch else np.nan
                fp = x_qu > THRESH
                on_curve = np.abs(c["d_lat"][qu]) > LAT_BIG
                mv = sel & m & c["usable"].astype(bool) & (c["regime"] != 4)
                res_long = c[method][mv] - lab_abs[mv]
                res_both = c[method][mv] - np.hypot(lab_abs[mv], np.nan_to_num(c["d_lat"][mv]))
                rows.append({
                    "method": method[2:], "state": PHONE[st], "src": src,
                    "rides": sorted(set(c["ride"][sel & m & c["usable"].astype(bool)])),
                    "n_change": int(ch.sum()), "n_quiet": int(qu.sum()),
                    "quiet_median": round(float(np.median(x_qu)), 3), "quiet_p90": round(float(np.percentile(x_qu, 90)), 3),
                    "ratio_median": round(float(np.median(x_ch / lab_abs[ch])), 3) if has_ch else None,
                    "auc": round(float(auc), 3) if has_ch else None,
                    "hit_rate": round(float((x_ch > THRESH).mean()), 3) if has_ch else None,
                    "false_per_min": round(float(fp.mean() * 60), 2),
                    "false_on_curve": round(float(on_curve[fp].mean()), 3) if fp.any() else None,
                    "resid_mad_long": round(float(np.median(np.abs(res_long))), 3) if len(res_long) else None,
                    "resid_mad_with_lat": round(float(np.median(np.abs(res_both))), 3) if len(res_both) else None,
                })
    return rows


def standing_noise(rides):
    """|measured d| while standing at a platform (pure phone motion), per method and phone state."""
    rows = []
    for method in ("d_gyro", "d_ios"):
        for st in range(3):
            x = np.concatenate([np.array([np.nan if v is None else v for v in r["series"][method]], float)[
                (np.array(r["series"]["standing"]) == 1) & (np.array(r["series"]["phone"]) == st)] for r in rides])
            x = x[np.isfinite(x)]
            if len(x) < 30:
                continue
            rows.append({"method": method[2:], "state": PHONE[st], "n": len(x),
                         "rides": sorted({r["name"] for r in rides if ((np.array(r["series"]["standing"]) == 1) & (np.array(r["series"]["phone"]) == st)).sum() and r["series"][method][0] is not None or False}),
                         "median": round(float(np.median(x)), 3), "p90": round(float(np.percentile(x, 90)), 3),
                         "over_thresh": round(float((x > THRESH).mean()), 3)})
    return rows


def event_curves(rides):
    """Median |measured d| against time from each labelled arrival / departure, per method and
    phone state at the event."""
    out = []
    lags = np.arange(-EV_SPAN, EV_SPAN + 1)
    for method in ("d_gyro", "d_ios"):
        for kind in ("depart", "arrive"):
            for st in range(2):
                curves = []
                for r in rides:
                    x = np.array([np.nan if v is None else v for v in r["series"][method]], float)
                    for e in r["events"]:
                        if e["kind"] == kind and e["state"] == st:
                            curves.append(np.interp(e["t"] + lags, np.arange(len(x)), x))
                curves = [c for c in curves if np.isfinite(c).all()]
                if len(curves) < 3:
                    continue
                C = np.array(curves)
                out.append({"method": method[2:], "kind": kind, "state": ("resting", "in a hand")[st], "n": len(C), "lag": lags.tolist(),
                            "median": nan_list(np.median(C, 0)), "p25": nan_list(np.percentile(C, 25, 0)),
                            "p75": nan_list(np.percentile(C, 75, 0))})
    return out


def main():
    tr = trackmod.load()
    params = json.loads((paths.PARAMS / "all.json").read_text())
    label_regime = fit.regime_labels(params["dynamics"]["split"])
    names = load.ride_names()
    rides, leaks = [], {"accel": [], "brake": []}
    for rid in paths.labelled_ids():
        name = names.get(rid, "?")
        print(f"ride {name}", flush=True)
        r, lk = ride(rid, name, label_regime, tr)
        rides.append(r)
        for k in leaks:
            leaks[k] += lk[k]
    leak_out = {}
    for k, ev in leaks.items():
        if ev:
            m = np.mean(ev, axis=0)
            leak_out[k] = {"n": len(ev), "t": list(range(*LEAK_SPAN)), "label": nan_list(m[0]), "raw": nan_list(m[1]), "ios": nan_list(m[2])}
    out = {"params": {"W": W, "GAP": GAP, "CHANGE": CHANGE, "QUIET": QUIET, "THRESH": THRESH, "LAT_BIG": LAT_BIG},
           "summary": summarise(rides), "standing": standing_noise(rides), "events": event_curves(rides), "leak": leak_out, "rides": rides}
    for k, l in leak_out.items():
        print("leak", k, l["n"], "t, label, raw, ios:", [(t, l["label"][i], l["raw"][i], l["ios"][i]) for i, t in enumerate(l["t"]) if t in (-2, 2, 5, 10, 20, 39)])
    p = paths.derived("exploration", "accel_steps.json")
    p.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    print(f"wrote {p}")
    for row in out["summary"] + out["standing"]:
        print(row)
    for e in out["events"]:
        m = e["median"]
        print(e["method"], e["kind"], e["state"], e["n"], "median |d| at -10, -3, 0, +3, +10 s:", [m[EV_SPAN + k] for k in (-10, -3, 0, 3, 10)])


if __name__ == "__main__":
    main()
