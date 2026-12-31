"""Turn a recording's measurements into the HMM's ingredients, using learned parameters:

  log_emissions   log p(frame's measurements | state), [T, N]
  transition      the [N, N] matrix P(next state | state): train dynamics (regime and
                  speed) and the station-stop cycle
  accel_factor    p(along-track acceleration read for a step | the step's speed change),
                  which multiplies the transition matrix's nonzeros for that step

Each measurement can be switched off (`use`), which is how the ablations are run.
"""

from __future__ import annotations

import bisect
from collections import deque
import math

import numpy as np

from features import comb, frames, phone_state
from labels.frames import CLOSE_CHIME, MOVING, OPEN, OPEN_CHIME, PRE
from model import states
from model.fit import CHIME_EDGES

ALL = ("chime", "tone", "wheel", "rumble", "vib", "sway", "accel")
P_DOOR_OPEN = 0.002  # per s: doors opening from a closed-door stand
ACCEL_OUTLIER = (0.05, 1.0)  # share and sd (m/s^2) of readings that aren't the train (a nudge)
LEVEL_OUTLIER, LEVEL_FLOOR = 0.1, 0.1  # share of such levels; their density relative to the peak
# Per-recording rumble gain offset (dB): different phones and mic modes differ by ~10 dB, and
# seats/pockets by several dB. Fitted relative to standing (mu(0) = 0); estimated per recording
# in infer.py (robustly for smoothing, causally via RumbleLive for filtering).
RUMBLE_OFFSET_MAX_SD = 2.0  # hindsight: max posterior sd of mu(v) (dB) for a frame to vote on offset
RUMBLE_OFFSET_MIN_FRAMES = 5
RUMBLE_LIVE_INIT_N = 5  # causal: confident frames before the offset locks on
RUMBLE_LIVE_MAX_W = 120  # causal: rolling median window (s) so mid-ride shifts adapt
RUMBLE_LIVE_MAX_SD = 1.5  # causal: max posterior sd of mu(v) (dB) to update the offset
RUMBLE_LIVE_CRUISE_V = 12.0  # causal: min speed (m/s) for non-door frames to update offset (skips PRE/POST)
# Smooth 0..1 power gates for line-spectrum emissions: when the relevant sensor band is at
# the quiet standing floor, line_prominence exposes steady HVAC/compressor hums as sharp
# false speed peaks before steady_removed's 30 s window catches up.
WHEEL_VIB_GATE_DB = (-60.0, -50.0)   # resting 2-10 Hz vib_db ramp (dB)
WHEEL_SWAY_GATE_DB = (-38.0, -28.0)  # held 0.5-1.5 Hz sway_db ramp (dB of (m/s^2)^2)
TONE_RUMBLE_GATE_DB = (-1.0, 4.0)    # audio rumble_db - rumble_offset ramp (dB rel. OPEN)
# per s: from any state straight into a heard door chime (open or close). The model has no
# idea of "not on the train", and what it hears on a platform can look like a moving train
# (steady platform tones sit where the motor tone is at 36 m/s), from which no braking curve
# reaches the stop in time. A door chime is unmistakable, so it is allowed to override
# whatever was believed before, at this price (close chimes included for recordings that
# start after the doors are already open, e.g. at a terminus). Consequence: before the first
# chime of a recording that starts on a platform, the model's output is meaningless.
# Only into a second where that chime is heard (model/infer.py): otherwise, where the speed
# is believed too high to brake to the coming stop, a door cycle nobody heard is cheaper
# than hard braking, and the train "stops" early and creeps to the platform.
P_REANCHOR = 1e-6
N_ST = states.N_STOPPED


def _level_speed_mu(q: dict) -> np.ndarray:
    """[N_ST + N_V] expected level (dB) for the 4 stopped states then each moving speed."""
    knots, mean = np.asarray(q["knots"]), np.asarray(q["mean"])
    st = np.asarray(q["stopped_mean"], float) if "stopped_mean" in q else np.full(N_ST, mean[0], float)
    return np.r_[st, np.interp(states.V_MOVING, knots[1:], mean[1:])]


def level_mu(q: dict) -> np.ndarray:
    """[N] expected level (dB) in each HMM state."""
    m = _level_speed_mu(q)
    out = np.empty(states.N)
    out[:N_ST] = m[:N_ST]
    out[N_ST:] = states.over_regimes(m[N_ST:])
    return out


def _level_ll(q: dict, x: np.ndarray, offset: float | np.ndarray = 0.0,
              sd: float | np.ndarray | None = None) -> np.ndarray:
    """[T, N] weighted Gaussian log-likelihood of a level measurement per state."""
    mu = _level_speed_mu(q)
    s = q["sd"] if sd is None else (np.asarray(sd)[:, None] if np.ndim(sd) else sd)
    z2 = (((x - offset)[:, None] - mu[None, :]) / s) ** 2
    # a Gaussian plus a flat floor: a level that fits no speed (a voice, a passing train,
    # the phone being handled) then says nothing, instead of forcing the least bad speed
    ll = q["weight"] * np.log((1 - LEVEL_OUTLIER) * np.exp(-0.5 * z2) + LEVEL_OUTLIER * LEVEL_FLOOR)
    out = np.empty((len(x), states.N))
    out[:, :N_ST] = ll[:, :N_ST]
    out[:, N_ST:] = states.over_regimes(ll[:, N_ST:])
    return out


def rumble_ll(q: dict, x: np.ndarray, offset: float | np.ndarray = 0.0,
              sd: float | np.ndarray | None = None) -> np.ndarray:
    """[T, N] rumble log-likelihood with a per-recording or per-frame gain `offset` (dB)."""
    return _level_ll(q, x, offset=offset, sd=sd)


def ar1_rumble_factor(y: float | np.ndarray, dmu: np.ndarray, sd: float | np.ndarray, weight: float) -> np.ndarray:
    """Transition likelihood factor p(x_t | x_{t-1}, s_{t-1}, s_t)^weight for an AR(1) rumble
    residual: `y = (x_t - offset) - phi * (x_{t-1} - offset)`, `dmu = mu[s_t] - phi * mu[s_{t-1}]`."""
    z = (y - dmu) * (1.0 / sd)
    z *= z
    z *= -0.5
    np.exp(z, out=z)
    z *= 1.0 - LEVEL_OUTLIER
    z += LEVEL_OUTLIER * LEVEL_FLOOR
    np.power(z, weight, out=z)
    return z


def log_ar1_rumble_factor(y: float | np.ndarray, dmu: np.ndarray, sd: float | np.ndarray, weight: float) -> np.ndarray:
    """Log of `ar1_rumble_factor` without the exp/power/log roundtrip."""
    z = (y - dmu) * (1.0 / sd)
    z *= z
    z *= -0.5
    np.exp(z, out=z)
    z *= 1.0 - LEVEL_OUTLIER
    z += LEVEL_OUTLIER * LEVEL_FLOOR
    np.log(z, out=z)
    z *= weight
    return z


DOOR_STATES = (states.idx(OPEN_CHIME), states.idx(OPEN), states.idx(CLOSE_CHIME))


def estimate_rumble_offset(q: dict, x: np.ndarray, gamma: np.ndarray,
                           door_only: bool = False) -> float | None:
    """Robust per-recording gain offset (dB) maximising the Gaussian+outlier rumble
    log-likelihood over frames where `gamma` is confident about the expected level mu(v).
    With `door_only=True` (when no speed sensors were present in Pass 1), only frames inside
    door cycles (OPEN_CHIME / OPEN / CLOSE_CHIME) vote, avoiding unanchored LONG_WAIT_S spans.
    Strictly shift-invariant: adding C to `x` shifts the returned offset by exact +C."""
    mu = level_mu(q)
    mu_t = gamma @ mu
    var_t = np.maximum(gamma @ (mu ** 2) - mu_t ** 2, 0.0)
    ok = np.isfinite(x) & (var_t <= RUMBLE_OFFSET_MAX_SD ** 2)
    if door_only:
        ok &= gamma[:, DOOR_STATES].sum(axis=1) > 0.8
    if ok.sum() < RUMBLE_OFFSET_MIN_FRAMES:
        return None
    y = np.asarray(x[ok], float) - mu_t[ok]
    s2 = q["sd"] ** 2 + var_t[ok]
    lo, hi = float(np.percentile(y, 5)), float(np.percentile(y, 95))
    n_grid = max(1, int(np.ceil((hi - lo) / 0.5)) + 1)
    grid = np.linspace(lo, hi, n_grid)
    z2 = (y[:, None] - grid[None, :]) ** 2 / s2[:, None]
    ll = np.log((1 - LEVEL_OUTLIER) * np.exp(-0.5 * z2) + LEVEL_OUTLIER * LEVEL_FLOOR).sum(axis=0)
    d = float(grid[int(np.argmax(ll))])
    for _ in range(5):
        p_core = (1 - LEVEL_OUTLIER) * np.exp(-0.5 * (y - d) ** 2 / s2)
        w = (p_core / (p_core + LEVEL_OUTLIER * LEVEL_FLOOR)) / s2
        ws = float(w.sum())
        if ws <= 0:
            break
        d = float((w @ y) / ws)
    return d


class RumbleLive:
    """Causal per-recording gain offset tracker for `rumble_db`.

    Maintains a rolling window of the last `RUMBLE_LIVE_MAX_W` confident residuals
    (`x_t - E[mu(s_t)]`) and tracks their median (`delta`) with exact shift invariance and
    standard-error variance `sd^2 / len(buf)`. Emits zero log-likelihood until
    `RUMBLE_LIVE_INIT_N` observations arrive, and forgets pre-boarding platform audio on a
    `P_REANCHOR` jump.
    """

    def __init__(self, q: dict):
        self.mu_speed = _level_speed_mu(q)
        self.mu = level_mu(q)
        self.mu2 = self.mu ** 2
        self.sd = float(q["sd"])
        self._sd2 = self.sd * self.sd
        self.weight = float(q["weight"])
        self.ar_phi = float(q.get("ar_phi", 0.0))
        self.ar_sd = float(q.get("ar_sd", self.sd))
        self._ar_sd2 = self.ar_sd * self.ar_sd
        self._one_minus_phi2 = (1.0 - self.ar_phi) ** 2
        self.ar_weight = float(q.get("ar_weight", self.weight))
        self.buf: deque[float] = deque()
        self._sorted: list[float] = []
        self.delta: float | None = None
        self._out: np.ndarray | None = None

    def copy(self) -> RumbleLive:
        """Cheap snapshot sharing immutable parameters while copying mutable tracker state."""
        c = object.__new__(RumbleLive)
        c.mu_speed, c.mu, c.mu2 = self.mu_speed, self.mu, self.mu2
        c.sd, c._sd2, c.weight = self.sd, self._sd2, self.weight
        c.ar_phi, c.ar_sd, c._ar_sd2 = self.ar_phi, self.ar_sd, self._ar_sd2
        c._one_minus_phi2, c.ar_weight = self._one_minus_phi2, self.ar_weight
        c.buf = deque(self.buf)
        c._sorted = list(self._sorted)
        c.delta = self.delta
        c._out = None
        return c

    def _offset_var(self) -> float:
        n = len(self.buf)
        return self._sd2 / (n if n else 1)

    def emit(self, x_t: float) -> np.ndarray | float:
        """[N] log-likelihood for frame t (or 0.0 before locking on), using only past frames."""
        if self.delta is None or not math.isfinite(x_t):
            return 0.0
        sd_eff = math.sqrt(self._sd2 + self._offset_var())
        z2 = ((float(x_t) - self.delta - self.mu_speed) / sd_eff) ** 2
        ll = self.weight * np.log((1 - LEVEL_OUTLIER) * np.exp(-0.5 * z2) + LEVEL_OUTLIER * LEVEL_FLOOR)
        if self._out is None:
            self._out = np.empty(states.N)
        self._out[:N_ST] = ll[:N_ST]
        self._out[N_ST:] = states.over_regimes(ll[N_ST:])
        return self._out.copy()

    def ar_obs(self, x_prev: float, x_cur: float) -> tuple[float, float] | None:
        """Causal AR(1) innovation `(y, sd_eff)` for transition t -> t+1, or None if not ready."""
        d = self.delta
        if d is None or self.ar_phi <= 0.0 or not (math.isfinite(x_prev) and math.isfinite(x_cur)):
            return None
        y = (x_cur - d) - self.ar_phi * (x_prev - d)
        n = len(self.buf)
        sd_eff = math.sqrt(self._ar_sd2 + self._one_minus_phi2 * (self._sd2 / (n if n else 1)))
        return y, sd_eff

    def update(self, x_t: float, post: np.ndarray, door_only: bool = False,
               handled: bool = False) -> None:
        """Fold frame t's rumble reading into the causal offset estimate given a state
        posterior `post`. Updates only on door cycles (OPEN_CHIME / OPEN / CLOSE_CHIME)
        or confident fast cruises (E[v] >= RUMBLE_LIVE_CRUISE_V), skipping PRE/POST and
        HANDLED frames."""
        if handled or not math.isfinite(x_t):
            return
        d0, d1, d2 = DOOR_STATES
        in_door = (float(post[d0]) + float(post[d1]) + float(post[d2])) > 0.8
        if door_only:
            if not in_door:
                return
        elif not in_door and float(post @ states.V) < RUMBLE_LIVE_CRUISE_V:
            return
        mu_t = float(post @ self.mu)
        var_t = float(post @ self.mu2) - mu_t * mu_t
        if var_t > RUMBLE_LIVE_MAX_SD * RUMBLE_LIVE_MAX_SD:
            return
        val = float(x_t) - mu_t
        buf = self.buf
        sbuf = self._sorted
        buf.append(val)
        bisect.insort(sbuf, val)
        if len(buf) > RUMBLE_LIVE_MAX_W:
            old = buf.popleft()
            del sbuf[bisect.bisect_left(sbuf, old)]
        n = len(sbuf)
        if n >= RUMBLE_LIVE_INIT_N:
            mid = n >> 1
            self.delta = sbuf[mid] if (n & 1) else 0.5 * (sbuf[mid - 1] + sbuf[mid])

    def forget(self, p_jump: float) -> None:
        """Discard pre-boarding audio when the HMM re-anchors onto a door-open chime."""
        if 1.0 - float(p_jump) < 0.5:
            self.buf.clear()
            self._sorted.clear()
            self.delta = None


def _relative(ll: np.ndarray) -> np.ndarray:
    """Make a line-spectrum likelihood say only *which* speed, not *whether* moving: scale
    it so that its average over speeds is 1 (the same as standing still gets). Otherwise
    any frame full of spectral lines (speech) would read as motion at some speed."""
    m = ll.max(axis=1, keepdims=True)
    return ll - (m + np.log(np.mean(np.exp(ll - m), axis=1, keepdims=True)))


def tone_ll(p: dict, f: dict) -> np.ndarray:
    """[T, N_V] log-likelihood of each speed from the audio's motor-tone lines."""
    spec = comb.steady_removed(f, "tone_spec")
    return _relative(comb.apply(p["tone"], spec, f["tone_f"], states.V_MOVING, frames.TONE_POOL_BINS))


def _ramp(x, lo: float, hi: float):
    """Linear 0..1 ramp over `[lo, hi]`."""
    return np.clip((np.asarray(x, float) - lo) / (hi - lo), 0.0, 1.0)


def tone_rumble_gate(rumble_db, offset: float):
    """Smooth 0..1 gate for `tone_ll` from audio rumble relative to the ride's OPEN offset."""
    lo, hi = TONE_RUMBLE_GATE_DB
    if np.ndim(rumble_db) == 0:
        x = float(rumble_db)
        if not math.isfinite(x):
            return 1.0
        w = (x - offset - lo) / (hi - lo)
        return 0.0 if w <= 0.0 else (1.0 if w >= 1.0 else w)
    x = np.asarray(rumble_db, float)
    w = _ramp(x - offset, lo, hi)
    return np.where(np.isfinite(x), w, 1.0)


def wheel_ll(p: dict, f: dict, phone_state_now: np.ndarray) -> np.ndarray:
    """[T, N_V] log-likelihood of each speed from the accelerometer's wheel-rotation
    lines; zero while the phone is being handled, and smoothly gated to zero at the
    quiet standing floor (resting: 2-10 Hz `vib_db`; held: 0.5-1.5 Hz `sway_db`)."""
    T = len(phone_state_now)
    out = np.zeros((T, states.N_V))
    tables = p["wheel"]
    m = phone_state_now != phone_state.HANDLED
    if tables and m.any():
        spec = comb.steady_removed(f, "accel_spec")  # over the whole recording, before picking frames
        out[m] = _relative(comb.apply(tables, spec[m], f["accel_f"], states.V_MOVING, frames.ACC_POOL_BINS))
        w = np.ones(T, dtype=float)
        rest = phone_state_now == phone_state.RESTING
        held = phone_state_now == phone_state.HELD
        if rest.any() and "vib_db" in f:
            w[rest] = _ramp(f["vib_db"][:T][rest], *WHEEL_VIB_GATE_DB)
        if held.any() and "sway_cov_live" in f:
            w[held] = _ramp(frames.sway_db(f["sway_cov_live"][:T])[held], *WHEEL_SWAY_GATE_DB)
        out *= w[:, None]
    return out


def log_emissions(p: dict, f: dict, phone: np.ndarray, use=ALL, parts: dict | None = None) -> np.ndarray:
    """phone: [T] state per frame from features/phone_state.py; it decides which measurements count."""
    T = len(phone)
    lb = np.zeros((T, states.N))
    resting = phone == phone_state.RESTING
    held = phone == phone_state.HELD
    if "tone" in use:
        tl = tone_ll(p, f)
        if parts is not None:
            parts["tone"] = tl
        lb[:, N_ST:] += states.over_regimes(tl)
    if "wheel" in use:
        wl = wheel_ll(p, f, phone)
        if parts is not None:
            parts["wheel"] = wl
        lb[:, N_ST:] += states.over_regimes(wl)
    if "rumble" in use and p["level"]["rumble"]:
        lb += _level_ll(p["level"]["rumble"], f["rumble_db"])
    if "vib" in use and resting.any():  # a resting phone only (model/fit.py)
        q = p["level"].get("vib")
        if q:
            lb[resting] += _level_ll(q, f["vib_db"][resting])
    if "sway" in use and "sway_cov_live" in f:
        sw = frames.sway_db(f["sway_cov_live"][:T])
        if resting.any():
            q = p["level"].get("sway")
            if q:
                lb[resting] += _level_ll(q, sw[resting])
        if held.any():
            q = p["level"].get("sway_held")
            if q:
                lb[held] += _level_ll(q, sw[held])
    if "chime" in use:
        for name, mode in (("open", OPEN_CHIME), ("close", CLOSE_CHIME)):
            cat = np.digitize(f[f"{name}_chime"], CHIME_EDGES)
            ll_in = np.log(np.asarray(p["chime"][name]["in"]))[cat]
            ll_out = np.log(np.asarray(p["chime"][name]["out"]))[cat]
            lb += ll_out[:, None]
            lb[:, states.idx(mode)] += ll_in - ll_out
    return lb


def transition(p: dict, reanchor: bool = True) -> np.ndarray:
    """[N, N] per-second transitions; `reanchor`: with the jump into the door-open chime
    from anywhere (P_REANCHOR), which model/infer.py allows only where a chime is heard."""
    d = p["dynamics"]
    M = d["max_step"]
    p_step = np.asarray(d["p_step"])  # [regime, speed (0, then the grid), step]
    p_regime = np.asarray(d["p_regime"])  # [regime, speed, next regime]
    A = np.zeros((states.N, states.N))
    # moving: the next second's regime, then a step of DV drawn for that regime; reaching
    # 0 = stopping
    j = np.arange(states.N_V)  # speed (j + 1) * DV
    for r in range(states.N_R):
        for r2 in range(states.N_R):
            for s in range(-M, M + 1):
                pr = p_regime[r, j + 1, r2] * p_step[r2, j + 1, s + M]
                k = j + s
                to = np.where(k < 0, states.idx(PRE), states.moving(r2, np.minimum(k, states.N_V - 1)))
                np.add.at(A, (states.moving(r, j), to), pr)
    # pulling away from a stand: in the regime trains were seen to pull away in, by the
    # positive steps of that regime at speed 0
    launch = np.zeros(states.N)
    for r, pr in enumerate(d["p_launch"]):
        up = p_step[r, 0, M + 1:]
        if pr > 0 and up.sum() > 0:
            launch[states.moving(r, np.arange(M))] = pr * up / up.sum()
    launch /= launch.sum()
    dwell = {m: 1.0 / max(v, 1.01) for m, v in ((int(k), v) for k, v in p["dwell"].items())}
    closed, open_ch, open_, close_ch = (states.idx(m) for m in (PRE, OPEN_CHIME, OPEN, CLOSE_CHIME))
    # 4-state stop cycle: CLOSED -> OPEN_CHIME -> OPEN -> CLOSE_CHIME -> CLOSED, with
    # stopping and pulling away at the single doors-closed state
    A[closed, open_ch] = P_DOOR_OPEN
    A[closed] += dwell[PRE] * launch
    A[open_ch, open_] = dwell[OPEN_CHIME]
    A[open_, close_ch] = dwell[OPEN]
    A[close_ch, closed] = dwell[CLOSE_CHIME]
    for i in range(states.N_STOPPED):
        A[i, i] = 1.0 - A[i].sum()
    if reanchor:
        A *= 1 - P_REANCHOR
        A[:, states.idx(OPEN_CHIME)] += P_REANCHOR
    assert (A >= 0).all() and np.allclose(A.sum(axis=1), 1, atol=1e-3)
    return A / A.sum(axis=1, keepdims=True)


def accel_factor(a_meas: float, sd: float, dv: np.ndarray) -> np.ndarray:
    """Likelihood of the along-track acceleration read for a step (model/along.py: `a_meas`
    m/s^2, good to `sd`) for transitions whose speed change is `dv` (any shape:
    model/infer.py passes one per distinct speed change of the transition matrix)."""
    eps, sd_out = ACCEL_OUTLIER
    good = np.exp(-0.5 * ((a_meas - dv / states.DT) / sd) ** 2) / sd
    out = np.exp(-0.5 * (a_meas / sd_out) ** 2) / sd_out
    return (1 - eps) * good + eps * out


def prior() -> np.ndarray:
    """Before any measurement: equally likely moving (any regime and speed) or standing (any mode)."""
    n = states.N - N_ST
    return np.r_[np.full(N_ST, 0.5 / N_ST), np.full(n, 0.5 / n)]
