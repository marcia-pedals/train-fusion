"""Model-assisted speed-label review and repair.

Runs the fitted HMM smoother (`params/all.json` by default) on one or more labelled
recordings, compares its smoothed speed belief against `speed.csv` leg by leg, flags
regions where confident labels disagree with a map-accurate smoothed trajectory (or where
non-accel legs have missing / unconfident speeds, e.g. low speeds below the motor tone's
audible range or speech-covered stretches), draws review plots, and optionally writes
map-scaled smoothed speeds (`source = "smooth"`) back into `speed.csv`.

Platform dwells (`source = "dwell"`), verified non-station holds (`source = "hold"`), and
good resting accelerometer legs (`source = "accel"`) are left untouched; an `accel` leg is
only flagged as `FIX` when a map-accurate smoothed trajectory disagrees strongly over a
sustained stretch (e.g. a phone bump or linear drift across a long leg). Any leg where the
smoothed trajectory itself misses the map distance by more than `MAX_SMOOTH_ERR` (3 %) or
has high speed uncertainty (`v_sd` p90 > `MAX_V_SD`) is marked `CHECK` and never
auto-applied unless explicitly chosen with `--legs`.

    python -m labels.review_speed <recording-id> [...]             # inspect + review plot
    python -m labels.review_speed <recording-id> --write           # apply FILL / FIX legs
    python -m labels.review_speed <recording-id> --write --legs 1,3
    python -m labels.review_speed --all [--write] [--jobs N]       # all labelled rides
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common import parallel, paths
from features import comb, frames
from labels import load
from labels.frames import MOVING, FrameLabels, frame_labels
from model import infer, states

MAX_SMOOTH_ERR = 0.03     # max |smooth_dist / map_m - 1| to auto-accept a smoothed leg
MAX_V_SD = 1.0            # m/s: smoothed speed sd threshold for confident frames (and p90 gate)
DISAGREE_MPS = 2.0        # m/s: per-frame |v_smooth - v_label| threshold for flagging a region
TONE_FIX_MAX_MPS = 2.5    # m/s: max |diff| on confident non-accel frames to mark FIX vs FILL
TONE_FIX_MIN_S = 3        # s: minimum frames > DISAGREE_MPS to mark a non-accel leg FIX
ACCEL_FIX_MEAN_MPS = 1.2  # m/s: mean |diff| on an accel leg to flag as broken (FIX)
ACCEL_FIX_MAX_MPS = 3.0   # m/s: max |diff| on an accel leg to flag as broken (FIX)
ACCEL_FIX_MIN_S = 10      # s: minimum frames > DISAGREE_MPS on an accel leg to flag FIX
ACCEL_WARN_MAX_MPS = 2.5  # m/s: smaller accel disagreement -> WARN (keep accel, review plot)
ACCEL_WARN_MIN_S = 5
FULL_CONF_FRAC = 0.95     # non-accel legs with confident share below this are candidates for FILL


@dataclass
class LegReview:
    leg_num: int
    leg: str
    map_m: float
    frame_idx: np.ndarray     # frame indices belonging to this leg (excluding dwell/hold)
    source: str               # predominant current source on this leg ("accel", "tone", "smooth", "")
    conf_frac: float          # share of frames currently confident
    smooth_err: float         # (sum(v_smooth) / map_m) - 1 before scaling
    sd_p90: float             # 90th-percentile v_smooth_sd on this leg
    mean_diff: float          # mean |v_smooth_scaled - v_label| on confident frames (nan if none)
    max_diff: float           # max  |v_smooth_scaled - v_label| on confident frames (nan if none)
    n_disagree: int           # confident frames with |v_smooth_scaled - v_label| > DISAGREE_MPS
    disagree_spans: list[tuple[int, int]]  # contiguous [t0, t1] frame spans of disagreement
    status: str               # "OK", "FILL", "FIX", "WARN", "CHECK"
    v_label: np.ndarray       # current speed.csv v on frame_idx
    conf_label: np.ndarray    # current confident bool on frame_idx
    v_smooth_scaled: np.ndarray  # map-scaled smoothed speed on frame_idx
    v_smooth_sd: np.ndarray   # smoothed speed sd on frame_idx


@dataclass
class RideReview:
    rid: str
    legs: list[LegReview]


def _contiguous_spans(frame_idx: np.ndarray, mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous [t_start, t_end] recording-second spans where `mask` is True."""
    sel = frame_idx[mask]
    if not len(sel):
        return []
    breaks = np.flatnonzero(np.diff(sel) > 1)
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, len(sel) - 1]
    return [(int(sel[a]), int(sel[b])) for a, b in zip(starts, ends)]


def classify_leg(
    source: str,
    conf_frac: float,
    smooth_err: float,
    sd_p90: float,
    mean_diff: float,
    max_diff: float,
    n_disagree: int,
    *,
    max_err: float = MAX_SMOOTH_ERR,
    max_v_sd: float = MAX_V_SD,
    force: bool = False,
) -> str:
    """Decide a leg's review status: OK, FILL, FIX, WARN, or CHECK."""
    smooth_ok = np.isfinite(smooth_err) and abs(smooth_err) <= max_err and sd_p90 <= max_v_sd
    has_diff = np.isfinite(max_diff)
    if source == "accel":
        if (smooth_ok and has_diff and mean_diff >= ACCEL_FIX_MEAN_MPS
                and max_diff >= ACCEL_FIX_MAX_MPS and n_disagree >= ACCEL_FIX_MIN_S):
            return "FIX"
        if has_diff and max_diff >= ACCEL_WARN_MAX_MPS and n_disagree >= ACCEL_WARN_MIN_S:
            return "WARN"
        return "OK"
    if source == "smooth" and not force:
        if not smooth_ok:
            return "CHECK"
        if has_diff and max_diff >= TONE_FIX_MAX_MPS and n_disagree >= TONE_FIX_MIN_S:
            return "FIX"
        return "OK"
    # Non-accel leg ("tone", unlabelled, or "smooth" with --force)
    if not smooth_ok:
        return "CHECK"
    if has_diff and max_diff >= TONE_FIX_MAX_MPS and n_disagree >= TONE_FIX_MIN_S:
        return "FIX"
    if conf_frac < FULL_CONF_FRAC or force:
        return "FILL"
    return "OK"


def review_legs_from_series(
    stops: list[load.Stop],
    lab: FrameLabels,
    v_smooth: np.ndarray,
    v_smooth_sd: np.ndarray,
    p_moving: np.ndarray,
    *,
    max_err: float = MAX_SMOOTH_ERR,
    max_v_sd: float = MAX_V_SD,
    force: bool = False,
) -> list[LegReview]:
    """Compare smoothed speed beliefs against `lab` leg by leg (pure array logic, testable)."""
    T = min(len(lab.v), len(v_smooth))
    out: list[LegReview] = []
    for i, (p_st, q_st) in enumerate(zip(stops[:-1], stops[1:]), start=1):
        leg = f"{p_st.station} > {q_st.station}"
        dist = load.leg_m(p_st.station, q_st.station)
        m = (lab.leg[:T] == leg) & (lab.source[:T] != "dwell") & (lab.source[:T] != "hold")
        idx = np.flatnonzero(m)
        if not len(idx):
            continue
        srcs = [str(s) for s in lab.source[idx] if s]
        src = max(set(srcs), key=srcs.count) if srcs else ""

        v_raw = np.where(p_moving[idx] < 0.5, 0.0, np.maximum(v_smooth[idx], 0.0))
        sd_s = np.asarray(v_smooth_sd[idx], dtype=float)
        sm_sum = float(v_raw.sum() * states.DT)
        if sm_sum > 0.0 and dist > 0.0:
            sm_err = sm_sum / dist - 1.0
            v_sc = v_raw * (dist / sm_sum)
        else:
            sm_err = float("nan")
            v_sc = v_raw
        sd_p90 = float(np.percentile(sd_s, 90))

        v_lab = np.asarray(lab.v[idx], dtype=float)
        c_lab = np.asarray(lab.confident[idx], dtype=bool) & np.isfinite(v_lab)
        conf_frac = float(c_lab.mean())
        if c_lab.any():
            diff = np.abs(v_sc[c_lab] - v_lab[c_lab])
            mean_d = float(diff.mean())
            max_d = float(diff.max())
            dis_mask = np.zeros(len(idx), dtype=bool)
            dis_mask[c_lab] = diff > DISAGREE_MPS
            n_dis = int(dis_mask.sum())
            spans = _contiguous_spans(idx, dis_mask)
        else:
            mean_d = max_d = float("nan")
            n_dis = 0
            spans = []

        status = classify_leg(
            src, conf_frac, sm_err, sd_p90, mean_d, max_d, n_dis,
            max_err=max_err, max_v_sd=max_v_sd, force=force,
        )
        out.append(LegReview(
            leg_num=i, leg=leg, map_m=dist, frame_idx=idx, source=src,
            conf_frac=conf_frac, smooth_err=sm_err, sd_p90=sd_p90,
            mean_diff=mean_d, max_diff=max_d, n_disagree=n_dis,
            disagree_spans=spans, status=status, v_label=v_lab,
            conf_label=c_lab, v_smooth_scaled=v_sc, v_smooth_sd=sd_s,
        ))
    return out


def analyze_ride(
    rid: str,
    p: dict,
    *,
    max_err: float = MAX_SMOOTH_ERR,
    max_v_sd: float = MAX_V_SD,
    force: bool = False,
) -> RideReview:
    """Run the smoothed HMM on `rid` and review every leg against its current `speed.csv`."""
    f = frames.load(rid)
    if all(comb.steady_path(rid, k).exists() for k in comb.BACKGROUND):
        comb.preload_steady(f, rid)
    res = infer.infer(p, f)
    stops = load.stops(rid)
    lab = frame_labels(rid)
    legs = review_legs_from_series(
        stops, lab, res.v, res.v_sd, res.mode_p[:, MOVING],
        max_err=max_err, max_v_sd=max_v_sd, force=force,
    )
    return RideReview(rid=rid, legs=legs)


def apply_fixes(
    speed_csv_path: Path,
    legs: list[LegReview],
    *,
    only_legs: set[int] | None = None,
    max_v_sd: float = MAX_V_SD,
) -> list[int]:
    """Update `speed.csv` in place for accepted legs (`FILL` / `FIX`, or `only_legs`),
    preserving `dwell` and `hold` rows and untouched legs. Returns applied leg numbers."""
    selected = [
        lr for lr in legs
        if (only_legs is not None and lr.leg_num in only_legs)
        or (only_legs is None and lr.status in ("FILL", "FIX"))
    ]
    if not selected:
        return []

    updates: dict[int, tuple[float, int]] = {}
    for lr in selected:
        for fi, vs, sd in zip(lr.frame_idx, lr.v_smooth_scaled, lr.v_smooth_sd):
            updates[int(fi)] = (max(float(vs), 0.0), 1 if float(sd) < max_v_sd else 0)

    with speed_csv_path.open("r", newline="") as fh:
        rows = list(csv.DictReader(fh))

    for r in rows:
        if r["source"] in ("dwell", "hold"):
            continue
        fi = int(float(r["t"]))
        if fi in updates:
            vs, cf = updates[fi]
            r["v_mps"] = f"{vs:.2f}"
            r["source"] = "smooth"
            r["confident"] = str(cf)

    tmp = speed_csv_path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "v_mps", "source", "confident", "leg"])
        for r in rows:
            w.writerow([r["t"], r["v_mps"], r["source"], r["confident"], r["leg"]])
    tmp.replace(speed_csv_path)
    return [lr.leg_num for lr in selected]


def write_review_plot(review: RideReview, *, all_legs: bool = False) -> Path | None:
    """Write a multi-panel review plot of flagged (or all) legs to derived/labels/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = review.legs if all_legs else [lr for lr in review.legs if lr.status != "OK"]
    if not show:
        return None

    fig, axes = plt.subplots(len(show), 1, figsize=(11, 2.4 * len(show)), squeeze=False)
    for ax, lr in zip(axes[:, 0], show):
        t = lr.frame_idx + 0.5
        # Current label: solid where confident, faint dashed where unconfident
        ax.plot(t, lr.v_label, color="#9ab8d8", lw=1.0, ls="--", label="label (unconf)")
        v_conf = np.where(lr.conf_label, lr.v_label, np.nan)
        ax.plot(t, v_conf, color="#1f77b4", lw=1.5, label=f"label ({lr.source or 'none'}, conf)")
        # Smoothed speed with +-1 sd band
        ax.fill_between(
            t,
            np.maximum(lr.v_smooth_scaled - lr.v_smooth_sd, 0.0),
            lr.v_smooth_scaled + lr.v_smooth_sd,
            color="#ff7f0e", alpha=0.2,
        )
        ax.plot(t, lr.v_smooth_scaled, color="#ff7f0e", lw=1.4, label="v_smooth (scaled)")
        for a, b in lr.disagree_spans:
            ax.axvspan(a, b + 1, color="#d62728", alpha=0.14)
        md_s = f"{lr.max_diff:.1f}" if np.isfinite(lr.max_diff) else "n/a"
        err_s = f"{lr.smooth_err:+.1%}" if np.isfinite(lr.smooth_err) else "nan"
        ax.set_title(
            f"Leg {lr.leg_num}: {lr.leg} ({lr.map_m:.0f} m) — {lr.source or 'none'} -> {lr.status} | "
            f"conf {lr.conf_frac:.0%}, smooth err {err_s}, sd90 {lr.sd_p90:.2f}, max|Δv| {md_s} m/s",
            fontsize=9, loc="left",
        )
        ax.set_ylabel("m/s", fontsize=8)
        ax.grid(True, alpha=0.25)
        ax.set_ylim(bottom=0)
    axes[0, 0].legend(loc="upper right", fontsize=7.5, ncol=3)
    axes[-1, 0].set_xlabel("recording time (s)", fontsize=8)
    fig.suptitle(f"{review.rid} ({load.describe(review.rid)})", fontsize=10)
    fig.tight_layout()
    out = paths.derived("labels", f"{review.rid}.speed_review.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def format_ride_report(review: RideReview, applied: list[int] | None = None) -> str:
    lines = [f"## {review.rid} ({load.describe(review.rid)})"]
    applied_set = set(applied or ())
    for lr in review.legs:
        err_s = f"{lr.smooth_err:+5.1%}" if np.isfinite(lr.smooth_err) else "  nan"
        md_s = f"{lr.max_diff:4.1f}" if np.isfinite(lr.max_diff) else " n/a"
        spans = ""
        if lr.disagree_spans:
            spans = "  disagree: " + ", ".join(f"{a}-{b}s" for a, b in lr.disagree_spans[:5])
            if len(lr.disagree_spans) > 5:
                spans += f" (+{len(lr.disagree_spans) - 5} more)"
        mark = " [WRITTEN]" if lr.leg_num in applied_set else ""
        lines.append(
            f"  L{lr.leg_num:02d} {lr.leg:36s} {lr.source or 'none':6s} conf={lr.conf_frac:4.0%} "
            f"sm_err={err_s} sd90={lr.sd_p90:4.2f} max|d|={md_s} -> {lr.status:5s}{mark}{spans}"
        )
    return "\n".join(lines)


_W_PARAMS: dict | None = None


def _init_worker(p: dict) -> None:
    global _W_PARAMS
    _W_PARAMS = p


def _worker_analyze(args: tuple[str, float, float, bool]) -> RideReview:
    rid, max_err, max_v_sd, force = args
    return analyze_ride(rid, _W_PARAMS, max_err=max_err, max_v_sd=max_v_sd, force=force)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Review and optionally fix speed.csv against smoothed HMM speed beliefs.")
    ap.add_argument("rids", nargs="*", help="recording id(s) to review")
    ap.add_argument("--all", action="store_true", help="review every labelled recording")
    ap.add_argument("--write", action="store_true", help="apply FILL/FIX legs (or --legs) to speed.csv")
    ap.add_argument("--legs", help="comma-separated 1-indexed leg numbers to apply with --write (single ride)")
    ap.add_argument("--force", action="store_true", help="re-evaluate legs already marked source=smooth")
    ap.add_argument("--max-err", type=float, default=MAX_SMOOTH_ERR,
                    help=f"max |smooth_dist/map_m - 1| for auto-accept (default: {MAX_SMOOTH_ERR})")
    ap.add_argument("--max-sd", type=float, default=MAX_V_SD,
                    help=f"max smoothed speed sd (m/s) for confident frames and p90 gate (default: {MAX_V_SD})")
    ap.add_argument("--params", type=Path, default=paths.PARAMS / "all.json",
                    help="model parameters JSON (default: params/all.json)")
    ap.add_argument("--plot", action="store_true", help="write review PNGs including OK legs")
    ap.add_argument("--no-plot", action="store_true", help="do not write review PNGs")
    ap.add_argument("--jobs", type=int, default=parallel.default_jobs(),
                    help="parallel workers when reviewing multiple recordings")
    args = ap.parse_args(argv)

    if args.all:
        ids = paths.labelled_ids()
    elif args.rids:
        ids = args.rids
    else:
        raise SystemExit("pass one or more recording ids, or --all")

    only_legs: set[int] | None = None
    if args.legs:
        if len(ids) != 1:
            raise SystemExit("--legs can only be used with a single recording id")
        only_legs = {int(x.strip()) for x in args.legs.split(",") if x.strip()}

    p = json.loads(args.params.read_text())
    jobs = min(max(args.jobs, 1), len(ids))
    if jobs == 1 or len(ids) == 1:
        reviews = [analyze_ride(rid, p, max_err=args.max_err, max_v_sd=args.max_sd, force=args.force) for rid in ids]
    else:
        with parallel.pool(jobs, initializer=_init_worker, initargs=(p,)) as ex:
            reviews = list(ex.map(_worker_analyze, [(rid, args.max_err, args.max_sd, args.force) for rid in ids]))

    totals: dict[str, int] = {}
    written_legs = 0
    written_rides = 0
    for rev in reviews:
        for lr in rev.legs:
            totals[lr.status] = totals.get(lr.status, 0) + 1
        applied: list[int] = []
        if args.write:
            applied = apply_fixes(paths.LABELS / rev.rid / "speed.csv", rev.legs,
                                  only_legs=only_legs, max_v_sd=args.max_sd)
            if applied:
                written_legs += len(applied)
                written_rides += 1
        print(format_ride_report(rev, applied))
        if not args.no_plot:
            plot_path = write_review_plot(rev, all_legs=args.plot)
            if plot_path is not None:
                print(f"  plot: {plot_path}")

    summary = ", ".join(f"{k}={totals[k]}" for k in ("OK", "FILL", "FIX", "WARN", "CHECK") if k in totals)
    print(f"\nSummary ({len(reviews)} ride(s)): {summary}")
    if args.write:
        print(f"Updated {written_legs} leg(s) across {written_rides} ride(s).")


if __name__ == "__main__":
    main()
