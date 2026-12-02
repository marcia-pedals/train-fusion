"""Does the integrated gyro keep track of the phone's orientation over a whole leg, even
with the phone in a hand?

In the gyro-integrated frame (exploration/accel_steps.py), per leg:

  launch impulse   integral of the acceleration over the first TL s after the wheels start,
                   gravity taken from the standing seconds before: points along travel
  landing impulse  over the last TB s before the wheels stop, gravity from the standing
                   seconds after: points against travel
  turn             the angle about the vertical from the launch direction to minus the
                   landing direction. If the gyro kept track, it equals the track's own turn
                   between the two stations (the map's heading); the difference is yaw drift
  tilt drift       the angle between the gravity measured standing at each end. Gravity
                   doesn't move, so this is the drift in the other two axes, no map needed

Hand motion integrates to a hand velocity change (~0.1 m/s) against a train's ~10 m/s, so
the impulses survive a hand. Wheel start / stop come from the labels, or from the chimes
where they aren't labelled (accel_steps.py's offsets).

Writes data/phone-sensor-fusion/exploration/leg_heading.json (the viewer's #/accel-steps
page, last section).

    python -m exploration.leg_heading
"""

import json

import numpy as np
from scipy.spatial.transform import Rotation

from common import paths
from common.recording import Recording
from exploration.accel_steps import (ARRIVE_BEFORE_OPEN, DEPART_AFTER_CLOSE, G, integrate_gyro, qrot,
                                     window_means)
from labels import load
from labels.frames import frame_labels
from maps import track as trackmod

TL, TB = 15.0, 15.0  # s of launch / landing integrated
GN_ITER = 3
STAND = (1.0, 8.0)  # standing seconds used for gravity: this far before departure / after arrival


def wrap(deg):
    return (deg + 180) % 360 - 180


def resting_bias(rid):
    """The gyro's median while the phone rests, mrad/s-scale rad/s; None if it hardly rests."""
    rec, lab = Recording(rid), frame_labels(rid)
    ta, _ = rec.accel
    tg, gyr = rec.gyro
    resting = lab.phone[np.clip(tg.astype(int), 0, len(lab.v) - 1)] == 0
    return np.median(gyr[resting], 0) if resting.sum() > 6000 else None


def ride(rid, name, tr, pooled):
    """The legs with the gyro bias as accel_steps.py takes it (median while resting, else
    over the ride) and with a bias fitted so that gravity agrees across every leg's two
    standing ends (no map: the yaw error stays an independent check)."""
    rec = Recording(rid)
    lab = frame_labels(rid)
    T = len(lab.v)
    ta, acc = rec.accel
    tg, gyr = rec.gyro
    gyr = np.stack([np.interp(ta, tg, gyr[:, j]) for j in range(3)], 1)
    frame_of = np.clip(ta.astype(int), 0, T - 1)
    resting = lab.phone[frame_of] == 0
    b0 = np.median(gyr[resting], 0) if resting.sum() > 6000 else np.median(gyr, 0)
    # Gauss-Newton on the bias. A small extra bias db tilts the frame at t by
    # psi(t) = -(integral of R(s) db ds) (world axes), which moves the measured up by
    # -psi x up; so up1 - up0 changes by [up1]x M db, M = integral over the leg of R(s) ds.
    b = b0.copy()
    for _ in range(GN_ITER):
        rows = legs(rid, name, tr, lab, ta, acc, gyr, b, tilt_only=True)
        if not rows:
            break
        r = np.concatenate([x[0] for x in rows])
        J = np.concatenate([skew(x[1]) @ x[2] for x in rows])
        b = b - np.linalg.lstsq(J, r, rcond=None)[0]
    fitted = legs(rid, name, tr, lab, ta, acc, gyr, b)
    other = legs(rid, name, tr, lab, ta, acc, gyr, pooled)
    out = legs(rid, name, tr, lab, ta, acc, gyr, b0)
    for l, f, o in zip(out, fitted, other):
        l["pooled"] = {k: o[k] for k in ("turn", "yaw_err", "tilt_drift")} | {"bias": (pooled * 1000).round(2).tolist()}
        l["bias"] = (b0 * 1000).round(2).tolist()
        l["fit"] = {k: f[k] for k in ("turn", "yaw_err", "tilt_drift")} | {"bias": (b * 1000).round(2).tolist()}
    return out


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def legs(rid, name, tr, lab, ta, acc, gyr, bias, tilt_only=False):
    T = len(lab.v)
    q = integrate_gyro(ta, gyr - bias)
    fw = qrot(q, acc)
    swept = np.r_[0, np.cumsum(np.linalg.norm(gyr - bias, axis=1)[1:] * np.diff(ta))]

    stops, s_of = load.stops(rid), load.station_s()
    direction = 1 if load.journey(rid)["direction"] == "south" else -1
    mean = lambda c, lo, hi: window_means(ta, fw, np.array([c]), lo, hi)[0]
    out = []
    for i, (p, n) in enumerate(zip(stops[:-1], stops[1:])):
        dep = p.t_depart if np.isfinite(p.t_depart) else p.t_close_end + DEPART_AFTER_CLOSE
        arr = n.t_arrive if np.isfinite(n.t_arrive) else n.t_open - ARRIVE_BEFORE_OPEN
        if not (np.isfinite(dep) and np.isfinite(arr)) or arr - dep < TL + TB + 10 or dep - STAND[1] < 0 or arr + STAND[1] > T:
            continue
        g0, g1 = mean(dep, -STAND[1], -STAND[0]), mean(arr, STAND[0], STAND[1])
        up0, up1 = -g0 / np.linalg.norm(g0), -g1 / np.linalg.norm(g1)
        if tilt_only:
            k0, k1 = np.searchsorted(ta, [dep, arr])
            R = Rotation.from_quat(q[k0:k1]).as_matrix()
            M = (R * np.diff(ta[k0:k1 + 1])[:, None, None]).sum(0)
            out.append((up1 - up0, up1, M))
            continue
        JL = -G * (mean(dep, 0, TL) - g0) * TL  # m/s, inertial-ish frame
        JB = -G * (mean(arr, -TB, 0) - g1) * TB
        up = (up0 + up1) / np.linalg.norm(up0 + up1)
        hL, hB = JL - (JL @ up) * up, JB - (JB @ up) * up
        a, b = hL, -hB
        turn = np.degrees(np.arctan2(up @ np.cross(a, b), a @ b))  # counter-clockwise (left) positive
        h0 = tr.heading_at(s_of[p.station], direction)
        h1 = tr.heading_at(s_of[n.station], direction)
        turn_map = -wrap(h1 - h0)  # compass is clockwise
        sl = slice(int(dep), int(arr))
        ph = lab.phone[sl]
        k0, k1 = np.searchsorted(ta, [dep, arr])
        v = lab.v
        out.append({
            "ride": name, "leg": i + 1, "duration": round(arr - dep, 1),
            "est": bool(not np.isfinite(p.t_depart) or not np.isfinite(n.t_arrive)),
            "share": [round(float((ph == k).mean()), 3) for k in range(3)],
            "swept_deg": round(float(np.degrees(swept[k1] - swept[k0])), 0),
            "JL": round(float(np.linalg.norm(hL)), 2), "JB": round(float(np.linalg.norm(hB)), 2),
            "JL_vert": round(float(JL @ up), 2), "JB_vert": round(float(JB @ up), 2),
            "vL": None if not np.isfinite(v[min(int(dep + TL), T - 1)]) else round(float(v[int(dep + TL)]), 1),
            "vB": None if not np.isfinite(v[max(int(arr - TB), 0)]) else round(float(v[int(arr - TB)]), 1),
            "turn": round(float(turn), 1), "turn_map": round(float(turn_map), 1),
            "yaw_err": round(float(wrap(turn - turn_map)), 1),
            "tilt_drift": round(float(np.degrees(np.arccos(np.clip(up0 @ up1, -1, 1)))), 2),
        })
    return out


def main():
    tr = trackmod.load()
    names = load.ride_names()
    legs = []
    ids = paths.labelled_ids()
    rest = {rid: resting_bias(rid) for rid in ids}
    for rid in ids:
        # the same phone's bias, measured resting on the other rides
        pooled = np.median([b for r, b in rest.items() if r != rid and b is not None], axis=0)
        legs += ride(rid, names.get(rid, "?"), tr, pooled)
    p = paths.derived("exploration", "leg_heading.json")
    p.write_text(json.dumps({"TL": TL, "TB": TB, "legs": legs}, allow_nan=False))
    print(f"wrote {p}")
    print(f"{'ride':4} {'leg':>3} {'dur':>5} {'rest':>5} {'held':>5} {'hndl':>5} {'swept':>6} {'JL':>5} {'vL':>5} {'JB':>5} {'vB':>5} {'turn':>6} {'map':>6} {'yawErr':>6} {'tilt':>5} est")
    for l in legs:
        print(f"{l['ride']:4} {l['leg']:3d} {l['duration']:5.0f} {l['share'][0]:5.2f} {l['share'][1]:5.2f} {l['share'][2]:5.2f} {l['swept_deg']:6.0f} "
              f"{l['JL']:5.1f} {l['vL'] if l['vL'] is not None else float('nan'):5.1f} {l['JB']:5.1f} {l['vB'] if l['vB'] is not None else float('nan'):5.1f} "
              f"{l['turn']:6.1f} {l['turn_map']:6.1f} {l['yaw_err']:6.1f} {l['tilt_drift']:5.2f} {'*' if l['est'] else ' '}"
              f"  fitted: yaw {l['fit']['yaw_err']:6.1f} tilt {l['fit']['tilt_drift']:5.2f}"
              f"  other rides: yaw {l['pooled']['yaw_err']:6.1f} tilt {l['pooled']['tilt_drift']:5.2f}")
    for k in ("median", "fit", "pooled"):
        for grp, sel in (("resting", lambda l: l["share"][0] > 0.95), ("held", lambda l: l["share"][1] > 0.8), ("mixed", lambda l: l["share"][0] <= 0.95 and l["share"][1] <= 0.8)):
            e = np.array([abs(l["yaw_err"] if k == "median" else l[k]["yaw_err"]) for l in legs if sel(l)])
            t = np.array([l["tilt_drift"] if k == "median" else l[k]["tilt_drift"] for l in legs if sel(l)])
            print(f"bias {k:6} {grp:7} n={len(e):2d}  |yaw err| median {np.median(e):5.1f} 90% {np.percentile(e, 90):5.1f}   tilt median {np.median(t):4.2f} 90% {np.percentile(t, 90):4.2f}")
    print("bias (mrad/s) median vs fitted:", sorted({(l['ride'], tuple(l['bias']), tuple(l['fit']['bias'])) for l in legs}))


if __name__ == "__main__":
    main()
