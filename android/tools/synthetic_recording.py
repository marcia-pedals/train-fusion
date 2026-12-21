"""A made-up ride in the recorder's format (docs/recorder.md), for checking the Kotlin port
against phone-sensor-fusion (tools/check-port-synthetic): features, the filter, the
acceleration's tracker, stops, and the station layer with the timetable's stop patterns.
Nothing in it comes from a ride: a train runs south along the model's track from the first
station, stopping at the next five, with a hold at a signal on one leg, door chimes at each
stop, a motor tone and rumble that follow its speed, and a phone lying flat at an angle to
the track (accelerometer, gyro, and device motion pointing along the track's heading). The
audio's capture stops for 0.3 s once (a second run of buffers). It starts on a weekday
morning that gtfs.json has trains for. Needs numpy, scipy and ffmpeg.

    python synthetic_recording.py <model.json> <out dir>
"""
import gzip
import json
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy import signal

model = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(11)
tr = model["track"]
prof = tr["profiles"][tr["south"]]
step = prof["step"]
curv = np.array(prof["curvature"])
head = np.array(prof["heading_south"])
st_s = np.array(prof["station_s"])
decl = tr["declination"]
STOPS = [0, 1, 2, 3, 4, 5]
HOLD = (3, 0.45)  # a hold at a signal: after stop index 3, this far along the next leg
DT = 0.01
A, B, VMAX = 0.8, 0.7, 33.0
PHI = np.radians(30)


def on(a, s):
    return np.interp(s / step, np.arange(len(a)), a)


# --- motion on a 10 ms grid: position s (m on the southbound track), speed, acceleration
S, V = [], []
chimes = []  # (t, open?)


def stand(sec, s):
    for _ in range(int(round(sec / DT))):
        S.append(s); V.append(0.0)


def run(a_s, b_s):
    L = b_s - a_s
    x, v = 0.0, 0.0
    while x < L - 0.05:
        lim = min(VMAX, np.sqrt(2 * B * max(L - x, 0.0)))
        v = min(v + A * DT, lim) if v < lim else max(lim, v - B * DT * 1.5)
        v = max(v, 0.3)
        x += v * DT
        S.append(a_s + min(x, L)); V.append(v)
    S.append(b_s); V.append(0.0)


t_now = lambda: len(S) * DT
# at the first station: standing, the doors open and close
stand(8, st_s[STOPS[0]]); chimes.append((t_now(), True))
stand(30, st_s[STOPS[0]]); chimes.append((t_now(), False))
stand(10, st_s[STOPS[0]])
for i in range(1, len(STOPS)):
    a, b = st_s[STOPS[i - 1]], st_s[STOPS[i]]
    if HOLD[0] == i - 1:
        mid = a + HOLD[1] * (b - a)
        run(a, mid); stand(40, mid); run(mid, b)
    else:
        run(a, b)
    stand(3, b); chimes.append((t_now(), True))
    stand(25 if i < len(STOPS) - 1 else 40, b)
    if i < len(STOPS) - 1:
        chimes.append((t_now(), False)); stand(10, b)
S, V = np.array(S), np.array(V)
Acc = np.gradient(V, DT)
T = int(len(S) * DT)
S, V, Acc = S[: T * 100], V[: T * 100], Acc[: T * 100]
t0 = 5000.0
FS = 48000

# --- audio, a second at a time, into ffmpeg
OPEN, CLOSE = (2203.0, 4398.0, 6602.0), (3516.0, 5281.0, 7039.0, 1758.0)
ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "f32le", "-ar", str(FS), "-ac", "1", "-i", "-",
                       "-c:a", "aac", "-b:a", "96k", str(out / "audio_000.m4a")], stdin=subprocess.PIPE)
sos = signal.butter(2, [25, 70], "bandpass", fs=FS, output="sos")
zi = signal.sosfilt_zi(sos) * 0
phase = np.zeros(2)
for sec in range(T):
    t = sec + np.arange(FS) / FS
    v = np.interp(t, np.arange(len(V)) * DT, V)
    x = 0.01 * rng.standard_normal(FS)
    r, zi = signal.sosfilt(sos, rng.standard_normal(FS), zi=zi)
    x += 10 ** ((-40 + 12 * np.tanh(v.mean() / 15)) / 20) * r * 3
    ph = phase[:, None] + 2 * np.pi * np.cumsum(np.outer([26.41, 58.12], v) / FS, axis=1)
    phase = ph[:, -1] % (2 * np.pi)
    pull = np.clip(v / 3, 0, 1)
    x += pull * (0.004 * np.sin(ph[0]) + 0.0025 * np.sin(ph[1]))
    for tc, is_open in chimes:
        u = t - tc
        m = (u >= 0) & (u < 2.6)
        if m.any():
            ding = np.where(u[m] < 1.3, np.exp(-u[m] * 0.5), 0.8 * np.exp(-(u[m] - 1.3) * 0.5))
            y = sum(np.sin(2 * np.pi * p * u[m]) * (1 if k == 0 else 0.8) for k, p in enumerate(OPEN if is_open else CLOSE))
            x[m] += 0.03 * ding * y
    ff.stdin.write(x.astype(np.float32).tobytes())
ff.stdin.close()
ff.wait()

# audio timing: 0.1 s buffers; capture stopped for 0.3 s once (the file runs on: a new run)
audio_start = t0 + 0.04
gap_at = (T // 2) * FS
with gzip.open(out / "audio_timing.csv.gz", "wt") as f:
    f.write("segment,frame,frames,uptime_s\n")
    for k in range(0, T * FS, 4800):
        late = 0.3 if k >= gap_at else 0.0
        f.write(f"0,{k},4800,{audio_start + k / FS + late + 0.0002 * rng.standard_normal():.6f}\n")

# --- IMU at ~100 Hz: a phone lying flat, turned PHI from the track
n = T * 100
ts = t0 + np.arange(n) / 100 + rng.uniform(-0.0004, 0.0004, n)
k = np.minimum(np.round((ts - t0) / DT).astype(int), len(S) - 1)
s, v, a = S[k], V[k], Acc[k]
kap = on(curv, s)
fwd = np.array([np.cos(PHI), np.sin(PHI), 0.0])
left = np.array([-np.sin(PHI), np.cos(PHI), 0.0])
up = np.array([0.0, 0.0, 1.0])
vib = np.sqrt(10 ** ((-58 + 24 * np.tanh(v / 18)) / 10) / 0.7)
wph = 2 * np.pi * np.cumsum(np.outer(v, [0.2639, 0.3611, 0.7013, 1.0481]) / 100, axis=0)
bump = vib * rng.standard_normal(n) + (v > 1) * vib * (np.sin(wph) * [0.45, 0.25, 0.3, 0.25]).sum(axis=1)
force = a[:, None] * fwd + (0.3 * v * v * kap)[:, None] * left + 9.81 * up
acc = -force / 9.81 + np.c_[0.002 * rng.standard_normal(n), 0.002 * rng.standard_normal(n), bump]
turning = (v * kap)[:, None] * up + 0.0049 * rng.standard_normal((n, 3))
gyro = turning + [0.002, -0.001, 0.0015]
with gzip.open(out / "accel.csv.gz", "wt") as f:
    f.write("uptime_s,x_g,y_g,z_g\n")
    np.savetxt(f, np.c_[ts, acc], fmt="%.6f", delimiter=",")
with gzip.open(out / "gyro.csv.gz", "wt") as f:
    f.write("uptime_s,x_rad_s,y_rad_s,z_rad_s\n")
    np.savetxt(f, np.c_[ts, gyro], fmt="%.6f", delimiter=",")
h = np.radians(on(head, s) - decl) + PHI
q = np.c_[np.zeros(n), np.zeros(n), -np.sin(h / 2), np.cos(h / 2)]
z = np.zeros(n)
with gzip.open(out / "device_motion.csv.gz", "wt") as f:
    f.write("uptime_s,qx,qy,qz,qw,rot_x_rad_s,rot_y_rad_s,rot_z_rad_s,gravity_x_g,gravity_y_g,gravity_z_g,"
            "user_accel_x_g,user_accel_y_g,user_accel_z_g,mag_x_ut,mag_y_ut,mag_z_ut,mag_accuracy,heading_deg\n")
    np.savetxt(f, np.c_[ts, q, turning, z, z, -1 + z, z, z, z, z, z, z, 2 + z, z], fmt="%.6f", delimiter=",")

# when: 8:03 on a Wednesday in the middle of gtfs.json's weekday service (no exception that day)
gtfs = json.loads((Path(sys.argv[1]).parent / "gtfs.json").read_text())
service = next(c for c in gtfs["calendar"] if c["days"][2])
day = date.fromisoformat(service["start"]) + (date.fromisoformat(service["end"]) - date.fromisoformat(service["start"])) / 2
day += timedelta(days=(2 - day.weekday()) % 7)
while day.isoformat() in gtfs["calendar_dates"]:
    day += timedelta(days=7)
u0 = datetime(day.year, day.month, day.day, 8, 3, tzinfo=ZoneInfo("America/Los_Angeles")).timestamp()
(out / "clock.csv").write_text("uptime_s,unix_s,ntp_offset_s,ntp_round_trip_s\n"
                                + "".join(f"{t0 + k:.6f},{u0 + k:.6f},,\n" for k in range(0, T, 10))
                                + f"{t0 + 1:.6f},{u0 + 1:.6f},0.012,0.030\n")
meta = {
    "format_version": 1, "id": out.name, "complete": True,
    "started_uptime_s": t0, "started_unix_s": u0, "ended_uptime_s": t0 + T, "ended_unix_s": u0 + T,
    "device_model": "synthetic", "app_version": "test", "ntp_server": "time.apple.com",
    "audio": {"codec": "AAC-LC in MPEG-4 (.m4a)", "input_latency_s": 0.0,
              "segments": [{"file": "audio_000.m4a", "sample_rate": 48000, "channels": 1, "frames": T * FS,
                            "first_frame_uptime_s": audio_start}]},
    "motion": {}, "inferred": None, "ride": None,
}
(out / "meta.json").write_text(json.dumps(meta, indent=1))
print("wrote", out, f"({T} s)")
