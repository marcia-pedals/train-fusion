"""Turn a recording's measurements into the HMM's ingredients, using learned parameters:

  log_emissions   log p(frame's measurements | state), [T, N]
  transition      the [N, N] matrix P(next state | state): train dynamics (regime and
                  speed) and the station-stop cycle
  accel_factor    p(along-track acceleration read for a step | the step's speed change),
                  which multiplies the transition matrix's nonzeros for that step

Each measurement can be switched off (`use`), which is how the ablations are run.
"""

from __future__ import annotations

import numpy as np

from features import comb, frames, phone_state
from labels.frames import CLOSE_CHIME, MOVING, OPEN, OPEN_CHIME, POST, PRE
from model import states
from model.fit import CHIME_EDGES

ALL = ("chime", "tone", "wheel", "rumble", "vib", "accel")
P_RESUME = 0.01  # per s: pulling away again without the doors having opened (signal stop)
P_REOPEN = 0.002  # per s: doors re-opening after they closed
ACCEL_OUTLIER = (0.05, 1.0)  # share and sd (m/s^2) of readings that aren't the train (a nudge)
LEVEL_OUTLIER, LEVEL_FLOOR = 0.1, 0.1  # share of such levels; their density relative to the peak
# Per-recording rumble gain offset (dB): different phones and mic modes differ by ~10 dB, and
# seats/pockets by several dB. Fitted relative to standing (mu(0) = 0); estimated per recording
# in infer.py (robustly for smoothing, causally via RumbleLive for filtering).
RUMBLE_OFFSET_MAX_SD = 2.0  # hindsight: max posterior sd of mu(v) (dB) for a frame to vote on offset
RUMBLE_OFFSET_MIN_FRAMES = 5
RUMBLE_LIVE_INIT_N = 5  # causal: confident frames before the offset locks on
RUMBLE_LIVE_MAX_W = 120.0  # causal: effective forgetting window (s) so mid-ride shifts adapt
RUMBLE_LIVE_MAX_SD = 1.5  # causal: max posterior sd of mu(v) (dB) to update the offset
RUMBLE_LIVE_INIT_SD = 2.5  # causal: initial offset uncertainty floor (dB), shrinks with effective count
RUMBLE_LIVE_CRUISE_V = 12.0  # causal: min speed (m/s) for non-door frames to update offset (skips PRE/POST)
RUMBLE_LIVE_GRID_HALF = 40.0  # causal: 1-D offset grid spans [y0 - HALF, y0 + HALF] (exact shift invariance)
RUMBLE_LIVE_GRID_STEP = 0.5  # dB
_RUMBLE_LIVE_OFFSETS = np.arange(-RUMBLE_LIVE_GRID_HALF, RUMBLE_LIVE_GRID_HALF + 0.5 * RUMBLE_LIVE_GRID_STEP,
                                 RUMBLE_LIVE_GRID_STEP)
# per s: from any state straight into the door-open chime. The model has no idea of "not
# on the train", and what it hears on a platform can look like a moving train (steady
# platform tones sit where the motor tone is at 36 m/s), from which no braking curve
# reaches the stop in time. A door-open chime is unmistakable, so it is allowed to
# override whatever was believed before, at this price. Consequence: before the first
# chime of a recording that starts on a platform, the model's output is meaningless.
# Only into a second where an open chime is heard (model/infer.py): otherwise, where the
# speed is believed too high to brake to the coming stop, a door cycle nobody heard is
# cheaper than hard braking, and the train "stops" early and creeps to the platform.
P_REANCHOR = 1e-6
N_ST = states.N_STOPPED


def _level_speed_mu(q: dict) -> np.ndarray:
    """[N_ST + N_V] expected level (dB) for the 5 stopped modes then each moving speed."""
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
    z2 = ((y - dmu) / sd) ** 2
    return ((1 - LEVEL_OUTLIER) * np.exp(-0.5 * z2) + LEVEL_OUTLIER * LEVEL_FLOOR) ** weight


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

    Updated from the rumble-free state posterior (preventing confirmation-bias loops):
      - Maintains a 1-D log-posterior over gain offsets on a 0.5 dB grid anchored on the
        first observation (`y0 +- RUMBLE_LIVE_GRID_HALF`, preserving exact shift invariance),
        using the same Gaussian+outlier likelihood as `estimate_rumble_offset()` with
        exponential forgetting (`decay = 1 - 1 / RUMBLE_LIVE_MAX_W`) so mid-ride gain shifts
        and loud initial bursts (platform noise, passing trains) cannot trap the estimate.
      - Emits zero log-likelihood until RUMBLE_LIVE_INIT_N confident observations arrive;
        thereafter summarizes the grid posterior by its mean (`delta`) and variance
        (`_offset_var`, inflating automatically when two modes compete).
      - On a P_REANCHOR jump (e.g. boarding at the first door chime), forgets pre-boarding
        platform audio.
    """

    def __init__(self, q: dict):
        self.mu_speed = _level_speed_mu(q)
        self.mu = level_mu(q)
        self.mu2 = self.mu ** 2
        self.sd = float(q["sd"])
        self.weight = float(q["weight"])
        self.ar_phi = float(q.get("ar_phi", 0.0))
        self.ar_sd = float(q.get("ar_sd", self.sd))
        self.ar_weight = float(q.get("ar_weight", self.weight))
        self.delta: float | None = None
        self.w_sum = 0.0
        self._n_obs = 0
        self._post_var = 0.0
        self._grid: np.ndarray | None = None
        self._log_p: np.ndarray | None = None
        self._out = np.empty(states.N)

    def copy(self) -> RumbleLive:
        """Cheap snapshot sharing immutable parameters while copying mutable tracker state."""
        c = object.__new__(RumbleLive)
        c.mu_speed, c.mu, c.mu2 = self.mu_speed, self.mu, self.mu2
        c.sd, c.weight = self.sd, self.weight
        c.ar_phi, c.ar_sd, c.ar_weight = self.ar_phi, self.ar_sd, self.ar_weight
        c.delta = self.delta
        c.w_sum = self.w_sum
        c._n_obs = self._n_obs
        c._post_var = self._post_var
        c._grid = self._grid  # immutable once anchored on y0
        c._log_p = None if self._log_p is None else self._log_p.copy()
        c._out = np.empty(states.N)
        return c

    def _offset_var(self) -> float:
        floor_var = (RUMBLE_LIVE_INIT_SD ** 2) / (1.0 + self.w_sum / 20.0)
        return max(self._post_var, floor_var)

    def _summarize(self) -> None:
        p = np.exp(self._log_p)
        p /= float(p.sum())
        mean = float(p @ self._grid)
        self.delta = mean
        self._post_var = max(float(p @ ((self._grid - mean) ** 2)), 0.0)

    def emit(self, x_t: float) -> np.ndarray | float:
        """[N] log-likelihood for frame t (or 0.0 before locking on), using only past frames."""
        if self.delta is None or not np.isfinite(x_t):
            return 0.0
        sd_eff = np.sqrt(self.sd ** 2 + self._offset_var())
        z2 = ((float(x_t) - self.delta - self.mu_speed) / sd_eff) ** 2
        ll = self.weight * np.log((1 - LEVEL_OUTLIER) * np.exp(-0.5 * z2) + LEVEL_OUTLIER * LEVEL_FLOOR)
        self._out[:N_ST] = ll[:N_ST]
        self._out[N_ST:] = states.over_regimes(ll[N_ST:])
        return self._out.copy()

    def ar_obs(self, x_prev: float, x_cur: float) -> tuple[float, float] | None:
        """Causal AR(1) innovation `(y, sd_eff)` for transition t -> t+1, or None if not ready."""
        if self.delta is None or self.ar_phi <= 0.0 or not (np.isfinite(x_prev) and np.isfinite(x_cur)):
            return None
        y = (float(x_cur) - self.delta) - self.ar_phi * (float(x_prev) - self.delta)
        sd_eff = float(np.sqrt(self.ar_sd ** 2 + ((1.0 - self.ar_phi) ** 2) * self._offset_var()))
        return y, sd_eff

    def update(self, x_t: float, post: np.ndarray, door_only: bool = False,
               handled: bool = False) -> None:
        """Fold frame t's rumble reading into the causal offset estimate given a rumble-free
        state posterior `post`. Updates only on door cycles (OPEN_CHIME / OPEN / CLOSE_CHIME)
        or confident fast cruises (E[v] >= RUMBLE_LIVE_CRUISE_V), skipping PRE/POST (where
        closed-door HVAC varies widely and slow undetected departures would pull the offset)
        and skipping HANDLED frames (where finger/pocket contact dumps 10-45 Hz chassis noise
        into the microphone)."""
        if handled or not np.isfinite(x_t):
            return
        in_door = float(post[list(DOOR_STATES)].sum()) > 0.8
        if door_only:
            if not in_door:
                return
        elif not in_door and float(post @ states.V) < RUMBLE_LIVE_CRUISE_V:
            return
        mu_t = float(post @ self.mu)
        var_t = max(float(post @ self.mu2) - mu_t * mu_t, 0.0)
        if var_t > RUMBLE_LIVE_MAX_SD ** 2:
            return
        y = float(x_t) - mu_t
        if self._grid is None:
            self._grid = y + _RUMBLE_LIVE_OFFSETS
            self._log_p = np.zeros_like(self._grid)
        s2 = self.sd ** 2 + var_t
        ll = np.log((1 - LEVEL_OUTLIER) * np.exp(-0.5 * ((y - self._grid) ** 2) / s2) + LEVEL_OUTLIER * LEVEL_FLOOR)
        decay = 1.0 - 1.0 / RUMBLE_LIVE_MAX_W
        self._log_p = decay * self._log_p + ll
        self._log_p -= float(self._log_p.max())
        self.w_sum = decay * self.w_sum + 1.0
        self._n_obs += 1
        if self._n_obs >= RUMBLE_LIVE_INIT_N:
            self._summarize()

    def forget(self, p_jump: float) -> None:
        """Discard pre-boarding audio when the HMM re-anchors onto a door-open chime."""
        keep = max(1.0 - float(p_jump), 0.0)
        if keep < 0.5:
            self.delta = None
            self.w_sum = 0.0
            self._n_obs = 0
            self._post_var = 0.0
            self._grid = None
            self._log_p = None
        elif self._log_p is not None:
            self._log_p *= keep
            self._log_p -= float(self._log_p.max())
            self.w_sum *= keep
            if self.delta is not None:
                self._summarize()


def _relative(ll: np.ndarray) -> np.ndarray:
    """Make a line-spectrum likelihood say only *which* speed, not *whether* moving: scale
    it so that its average over speeds is 1 (the same as standing still gets). Otherwise
    any frame full of spectral lines (speech) would read as motion at some speed."""
    m = ll.max(axis=1, keepdims=True)
    return ll - (m + np.log(np.mean(np.exp(ll - m), axis=1, keepdims=True)))


def wheel_tables(p: dict, name: str) -> tuple[dict | None, bool]:
    """The wheel-line tables for a phone state ("resting" / "held"), and whether they had
    to be borrowed from the other state because the training data had none of this one.
    Borrowed tables are miscalibrated (the line is fainter in a hand), but the lines are at
    the same frequencies, and with one ride of each kind it is the only way either gets used."""
    own = p["wheel"][name]
    if own:
        return own, False
    return p["wheel"]["held" if name == "resting" else "resting"], True


def tone_ll(p: dict, f: dict) -> np.ndarray:
    """[T, N_V] log-likelihood of each speed from the audio's motor-tone lines."""
    spec = comb.steady_removed(f, "tone_spec")
    return _relative(comb.apply(p["tone"], spec, f["tone_f"], states.V_MOVING, frames.TONE_POOL_BINS))


def wheel_ll(p: dict, f: dict, phone_state_now: np.ndarray) -> np.ndarray:
    """[T, N_V] log-likelihood of each speed from the accelerometer's wheel-rotation
    lines; zero while the phone is being handled."""
    out = np.zeros((len(phone_state_now), states.N_V))
    spec = comb.steady_removed(f, "accel_spec")  # over the whole recording, before picking frames
    for k, name in ((phone_state.RESTING, "resting"), (phone_state.HELD, "held")):
        tables, _ = wheel_tables(p, name)
        m = phone_state_now == k
        if tables and m.any():
            out[m] = _relative(comb.apply(tables, spec[m], f["accel_f"], states.V_MOVING, frames.ACC_POOL_BINS))
    return out


def log_emissions(p: dict, f: dict, phone: np.ndarray, use=ALL, parts: dict | None = None) -> np.ndarray:
    """phone: [T] state per frame from features/phone_state.py; it decides which measurements count."""
    T = len(phone)
    lb = np.zeros((T, states.N))
    resting = phone == phone_state.RESTING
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
    order = [PRE, OPEN_CHIME, OPEN, CLOSE_CHIME, POST]
    for a, b in zip(order[:-1], order[1:]):
        A[states.idx(a), states.idx(b)] = dwell[a]
    A[states.idx(PRE)] += P_RESUME * launch
    A[states.idx(POST)] += dwell[POST] * launch
    A[states.idx(POST), states.idx(OPEN_CHIME)] = P_REOPEN
    for m in order:
        A[states.idx(m), states.idx(m)] = 1.0 - A[states.idx(m)].sum()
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
