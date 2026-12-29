"""Contact sheets for checking when the wheels stop and start at each station.

One row per stop: left, the 30 s before the door-open chime (arrival); right, the 30 s
from the door-close chime end (departure). Each panel shows the low audio spectrum (motor
tone), and under it the local gyro-stabilised longitudinal acceleration (`stop_times_accel`),
the gyro rotation rate, and vertical markers for:
  - cyan solid:   door open / close chime
  - lime dashed:  local gyro-frame accel `t_arrive` / `t_depart` (when `turn < 0.35 rad/s`)
  - orange dot:   manual app wheel taps from `meta.json` (`wheel_start_stop_uptime_s`)

    python -m labels.stop_sheets <recording-id>
    python -m labels.stop_sheets <recording-id> "<open times>" "<close times>"
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from common import paths
from common.recording import Recording
from labels import load
from labels.stop_times_accel import THRESH_MPS2, detect_wheel_times, local_gyro_long_accel


def panel(ax_s, ax_a, grid, a_rel, gm, f, tt, db, t0, t1, mark, wheel_t=np.nan, manual_t=np.nan):
    m = (tt >= t0) & (tt <= t1)
    ax_s.pcolormesh(tt[m], f, db[:, m], shading="auto", cmap="magma", vmin=-5, vmax=22)
    ax_s.axvline(mark, color="cyan", lw=0.8)
    if grid is not None:
        k = (grid >= t0) & (grid <= t1)
        ax_a.plot(grid[k], a_rel[k], color="tab:blue", lw=0.9, label="a_long (m/s^2)")
        ax_a.axhline(0.0, color="gray", lw=0.5, alpha=0.6)
        ax_a.axhline(THRESH_MPS2, color="gray", lw=0.5, ls=":", alpha=0.6)
        ax_a.axhline(-THRESH_MPS2, color="gray", lw=0.5, ls=":", alpha=0.6)
        ax_a.set_ylim(-1.2, 1.2)
        ax2 = ax_a.twinx()
        ax2.semilogy(grid[k], np.clip(gm[k], 1e-3, 10.0), color="k", lw=0.6, alpha=0.7)
        ax2.set_ylim(1e-3, 5.0)
    for ax in (ax_s, ax_a):
        ax.set_xlim(t0, t1)
        ax.set_xticks(np.arange(np.ceil(t0), t1, 2))
        ax.set_xticks(np.arange(np.ceil(t0), t1, 1), minor=True)
        ax.grid(alpha=0.4, which="both")
        ax.tick_params(labelsize=7)
        if np.isfinite(wheel_t) and t0 <= wheel_t <= t1:
            ax.axvline(wheel_t, color="lime", lw=1.0, ls="--")
        if np.isfinite(manual_t) and t0 <= manual_t <= t1:
            ax.axvline(manual_t, color="orange", lw=1.1, ls=":")
    ax_a.axvline(mark, color="c", lw=0.8)


def main(rid: str, opens: list[float] | None = None, closes: list[float] | None = None) -> None:
    rec = Recording(rid)
    ta0, x = rec.audio()
    f, tt, S = signal.spectrogram(np.asarray(x), fs=16000, nperseg=2048, noverlap=2048 - 512)
    keep = f <= 700
    f, S = f[keep], S[keep]
    db = 10 * np.log10(S + 1e-16)
    db -= np.median(db, axis=1, keepdims=True)
    tt = tt + ta0

    stops_path = paths.LABELS / rid / "stops.csv"
    if opens is None and closes is None and stops_path.exists():
        stop_list = load.stops(rid)
    else:
        opens = opens or []
        closes = closes or []
        n_m = max(len(opens), len(closes))
        stop_list = [
            load.Stop(
                f"Stop {i + 1}",
                np.nan,
                opens[i] if i < len(opens) else np.nan,
                np.nan,
                closes[i] if i < len(closes) else np.nan,
                closes[i] if i < len(closes) else np.nan,
                np.nan,
            )
            for i in range(n_m)
        ]

    taps = load.manual_wheel_taps(rid)
    man_arr, man_dep, _ = load.match_manual_wheel_taps(taps, stop_list)
    ta_a = rec.accel
    tg_g_dm = (rec.device_motion["t"], rec.device_motion["rot"], True) if rec.has("device_motion") else (*rec.gyro, False)

    n = max(1, len(stop_list))
    fig, ax = plt.subplots(2 * n, 2, figsize=(24, 4.2 * n),
                           gridspec_kw={"height_ratios": [2, 1] * n}, squeeze=False)
    for i, st in enumerate(stop_list):
        c_end = st.t_close_end if np.isfinite(st.t_close_end) else st.t_close
        wt = detect_wheel_times(rec, st.t_open, st.t_close, c_end, ta_a=ta_a, tg_g_dm=tg_g_dm)
        if np.isfinite(st.t_open):
            res_a = local_gyro_long_accel(rec, st.t_open, st.t_close, c_end, edge="arrive", ta_a=ta_a, tg_g_dm=tg_g_dm)
            grid_a, a_rel_a, gm_a = res_a if res_a is not None else (None, None, None)
            panel(ax[2 * i, 0], ax[2 * i + 1, 0], grid_a, a_rel_a, gm_a, f, tt, db,
                  st.t_open - 30, st.t_open + 2, st.t_open, wt.t_arrive, man_arr[i])
            ax[2 * i, 0].set_title(
                f"{st.station} arrive before open {st.t_open:.1f}  (acc={wt.t_arrive:.2f}, turn={wt.arr_turn:.2f})",
                fontsize=9,
            )
        if np.isfinite(c_end):
            res_d = local_gyro_long_accel(rec, st.t_open, st.t_close, c_end, edge="depart", ta_a=ta_a, tg_g_dm=tg_g_dm)
            grid_d, a_rel_d, gm_d = res_d if res_d is not None else (None, None, None)
            t1_d = max(c_end + 30, wt.t_depart + 10) if np.isfinite(wt.t_depart) else c_end + 30
            panel(ax[2 * i, 1], ax[2 * i + 1, 1], grid_d, a_rel_d, gm_d, f, tt, db,
                  c_end - 2, t1_d, c_end, wt.t_depart, man_dep[i])
            ax[2 * i, 1].set_title(
                f"{st.station} depart after close {c_end:.1f}  (acc={wt.t_depart:.2f}, turn={wt.dep_turn:.2f})",
                fontsize=9,
            )
    fig.tight_layout()
    out = paths.derived("labels", f"{rid}.stops.png")
    fig.savefig(out, dpi=60)
    print(out)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        main(sys.argv[1])
    elif len(sys.argv) == 4:
        main(sys.argv[1], [float(v) for v in sys.argv[2].split()], [float(v) for v in sys.argv[3].split()])
    else:
        sys.exit(__doc__)
