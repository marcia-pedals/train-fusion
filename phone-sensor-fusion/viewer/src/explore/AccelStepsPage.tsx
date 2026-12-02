// Throwaway: exploration/accel_steps.py's results (data/phone-sensor-fusion/exploration/
// accel_steps.json). Can short-term changes in acceleration, after taking out the phone's
// rotation, stand in for the calibrated along-track acceleration? #/accel-steps
import {useEffect, useRef, useState, type ReactNode} from "react";
import {loadJson, useLoad} from "../lib/data";

type N = number | null;
interface SummaryRow {
  method: string; state: string; src: string; rides: string[]; n_change: number; n_quiet: number;
  quiet_median: number; quiet_p90: number; ratio_median: N; auc: N; hit_rate: N; false_per_min: number;
  false_on_curve: N; resid_mad_long: number; resid_mad_with_lat: number;
}
interface StandingRow { method: string; state: string; n: number; rides: string[]; median: number; p90: number; over_thresh: number }
interface EventCurve { method: string; kind: string; state: string; n: number; lag: number[]; median: N[]; p25: N[]; p75: N[] }
interface Leak { n: number; t: number[]; label: N[]; raw: N[]; ios: N[] }
interface Ride {
  name: string; T: number; has_ios: boolean; bias_mrad_s: number[]; bias_ios_mrad_s?: number[];
  events: {kind: string; t: number; state: number}[];
  series: {v: N[]; regime: number[]; usable: number[]; state: number[]; src: string[]; phone: number[];
    d_lab: N[]; d_lat: N[]; d_gyro: N[]; d_ios: N[]; d_ios_long: N[]};
}
interface LegFit { turn: number; yaw_err: number; tilt_drift: number; bias: number[] }
interface Leg {
  ride: string; leg: number; duration: number; est: boolean; share: number[]; swept_deg: number;
  JL: number; JB: number; vL: N; vB: N; turn: number; turn_map: number; yaw_err: number; tilt_drift: number;
  bias: number[]; fit: LegFit; pooled: LegFit;
}
interface Legs { TL: number; TB: number; legs: Leg[] }

const VARIANTS = [
  {key: "median", name: "this ride's median", color: "var(--muted)"},
  {key: "pooled", name: "other rides, resting", color: "var(--accent)"},
  {key: "fit", name: "fitted to gravity at stops", color: "var(--good)"},
] as const;
const errOf = (l: Leg, k: string) => (k === "median" ? l : k === "fit" ? l.fit : l.pooled);
const groupOf = (l: Leg) => (l.share[0] > 0.95 ? "resting" : l.share[1] > 0.8 ? "held" : "mixed");
const quant = (xs: number[], q: number) => {
  const a = [...xs].sort((x, y) => x - y);
  return a.length ? a[Math.min(a.length - 1, Math.floor(q * a.length))] : NaN;
};

/** |yaw error| per leg against how far the phone turned during it, one dot per bias variant. */
function LegScatter({legs, w}: {legs: Leg[]; w: number}) {
  const m = {l: 44, r: 10, t: 8, b: 34}, h = 300;
  const lx = (v: number) => Math.log10(Math.max(v, 20));
  const x = lin(lx(20), lx(20000), m.l, w - m.r), y = lin(0, 45, h - m.b, m.t);
  return <Axes w={w} h={h} x={(v) => x(lx(v))} y={y} xt={[30, 100, 300, 1000, 3000, 10000]} yt={ticks(0, 45, 10)}
    xl="phone rotation during the leg, degrees (log)" yl="|yaw error|, °" m={m}>
    {legs.flatMap((l, i) => VARIANTS.map((v) => {
      const e = Math.min(Math.abs(errOf(l, v.key).yaw_err), 45);
      const g = groupOf(l);
      return <circle key={`${i}${v.key}`} cx={x(lx(l.swept_deg))} cy={y(e)} r={g === "resting" ? 2.5 : 4}
        fill={g === "resting" ? "none" : v.color} stroke={v.color} opacity={0.8} />;
    }))}
  </Axes>;
}

function LegSection({w}: {w: number}) {
  const data = useLoad(() => loadJson<Legs>("/data/exploration/leg_heading.json"));
  if (data.status === "loading") return <p className="status">Loading…</p>;
  if (data.status === "error") return <div className="status error"><p>Run <code>python -m exploration.leg_heading</code>.</p><pre>{data.error}</pre></div>;
  const {legs, TL} = data.value;
  const groups = ["resting", "held", "mixed"];
  return <>
    <p className="muted">
      Per leg, in the gyro-integrated frame: the impulse over the first {TL} s after the wheels start points along
      travel, the one over the last {TL} s before they stop points against it (gravity from the standing seconds at each
      end). The turn from one to the other should equal the track's turn between the two stations (map): the difference
      is yaw drift. Tilt drift: the angle between gravity standing at the two ends, no map needed. Three gyro biases: this
      ride's median (resting if it rests, else everything), the median while resting on the <i>other</i> rides (same
      phone), and one fitted so that gravity agrees at the two ends of every leg (no map, so the yaw error stays an honest
      check). Groups: resting &gt; 95% of the leg, held &gt; 80%, mixed otherwise (mostly picking up or pocketing).
      <code> python -m exploration.leg_heading</code>.
    </p>
    <table className="as-table">
      <thead><tr><th>bias</th><th>legs</th><th></th><th></th><th>n</th><th>|yaw err| median</th><th>90%</th><th>tilt drift median</th><th>90%</th></tr></thead>
      <tbody>{VARIANTS.flatMap((v) => groups.map((g) => {
        const sel = legs.filter((l) => groupOf(l) === g);
        const e = sel.map((l) => Math.abs(errOf(l, v.key).yaw_err)), t = sel.map((l) => errOf(l, v.key).tilt_drift);
        return <tr key={v.key + g}><td style={{color: v.color}}>{v.name}</td><td>{g}</td><td></td><td></td><td>{sel.length}</td>
          <td>{fmt(quant(e, 0.5), 1)}°</td><td>{fmt(quant(e, 0.9), 1)}°</td><td>{fmt(quant(t, 0.5), 1)}°</td><td>{fmt(quant(t, 0.9), 1)}°</td></tr>;
      }))}</tbody>
    </table>
    <div className="as-legend">{VARIANTS.map((v) => <span key={v.key} className="key"><span className="sq" style={{background: v.color}} />{v.name}</span>)}
      <span className="muted">filled: held or mixed legs; rings: resting legs</span></div>
    <LegScatter legs={legs} w={Math.min(w, 900)} />
    <h3>Legs not resting throughout</h3>
    <table className="as-table">
      <thead><tr><th>ride</th><th>leg</th><th>group</th><th>wheel times</th><th>length s</th><th>rest / held / handled</th><th>rotation °</th>
        <th>launch m/s (label)</th><th>landing m/s (label)</th><th>map turn °</th>{VARIANTS.map((v) => <th key={v.key} style={{color: v.color}}>yaw err · tilt</th>)}</tr></thead>
      <tbody>{legs.filter((l) => groupOf(l) !== "resting").map((l) => <tr key={l.ride + l.leg}>
        <td>{l.ride}</td><td>{l.leg}</td><td>{groupOf(l)}</td><td>{l.est ? "from chimes" : "labelled"}</td><td>{Math.round(l.duration)}</td>
        <td>{l.share.map((x) => Math.round(100 * x)).join(" / ")}</td><td>{l.swept_deg}</td>
        <td>{fmt(l.JL, 1)} ({fmt(l.vL, 1)})</td><td>{fmt(l.JB, 1)} ({fmt(l.vB, 1)})</td><td>{fmt(l.turn_map, 1)}</td>
        {VARIANTS.map((v) => <td key={v.key}>{fmt(errOf(l, v.key).yaw_err, 1)} · {fmt(errOf(l, v.key).tilt_drift, 1)}</td>)}
      </tr>)}</tbody>
    </table>
  </>;
}

interface Data {
  params: {W: number; GAP: number; CHANGE: number; QUIET: number; THRESH: number; LAT_BIG: number};
  summary: SummaryRow[]; standing: StandingRow[]; events: EventCurve[]; leak: {accel?: Leak; brake?: Leak}; rides: Ride[];
}

const C = {gyro: "var(--accent)", ios: "var(--filt)", label: "var(--text)", raw: "var(--good)", lat: "var(--reg-3)"};
const REGIME_COLOR = ["var(--reg-0)", "var(--reg-1)", "var(--reg-3)", "var(--reg-2)", "var(--line-strong)"];
const REGIME_NAME = ["braking", "coasting", "accelerating, part", "accelerating, full", "standing"];
const PHONE_COLOR = ["var(--surface-2)", "var(--accent-soft)", "var(--warn-bg)"];
const PHONE_NAME = ["resting", "held", "handled"];

const lin = (d0: number, d1: number, r0: number, r1: number) => (x: number) => r0 + ((x - d0) / (d1 - d0)) * (r1 - r0);
function pathOf(xs: number[], ys: N[], x: (v: number) => number, y: (v: number) => number) {
  let out = "", pen = false;
  for (let i = 0; i < xs.length; i++) {
    const v = ys[i];
    if (v == null) { pen = false; continue; }
    out += `${pen ? "L" : "M"}${x(xs[i]).toFixed(1)},${y(v).toFixed(1)}`;
    pen = true;
  }
  return out;
}
function bandOf(xs: number[], lo: N[], hi: N[], x: (v: number) => number, y: (v: number) => number) {
  const i = xs.map((_, k) => k).filter((k) => lo[k] != null && hi[k] != null);
  if (!i.length) return "";
  return "M" + i.map((k) => `${x(xs[k]).toFixed(1)},${y(hi[k]!).toFixed(1)}`).join("L")
    + "L" + i.reverse().map((k) => `${x(xs[k]).toFixed(1)},${y(lo[k]!).toFixed(1)}`).join("L") + "Z";
}
const ticks = (lo: number, hi: number, step: number) => {
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(6));
  return out;
};
const fmt = (x: N | undefined, d = 2) => (x == null || Number.isNaN(x) ? "–" : x.toFixed(d));
const pct = (x: N | undefined) => (x == null ? "–" : `${Math.round(100 * x)}%`);

function useWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [w, setW] = useState(900);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setW(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}

interface AxesProps { w: number; h: number; x: (v: number) => number; y: (v: number) => number;
  xt: number[]; yt: number[]; xl: string; yl: string; children: ReactNode; m: {l: number; r: number; t: number; b: number} }
function Axes({w, h, x, y, xt, yt, xl, yl, children, m}: AxesProps) {
  return <svg width={w} height={h} className="as-svg">
    {yt.map((v) => <g key={`y${v}`}><line x1={m.l} x2={w - m.r} y1={y(v)} y2={y(v)} className={v === 0 ? "as-zero" : "as-grid"} />
      <text x={m.l - 6} y={y(v) + 4} textAnchor="end" className="as-tick">{v}</text></g>)}
    {xt.map((v) => <g key={`x${v}`}><line y1={m.t} y2={h - m.b} x1={x(v)} x2={x(v)} className={v === 0 ? "as-zero" : "as-grid"} />
      <text x={x(v)} y={h - m.b + 15} textAnchor="middle" className="as-tick">{v}</text></g>)}
    <text x={(m.l + w - m.r) / 2} y={h - 4} textAnchor="middle" className="as-label">{xl}</text>
    <text x={12} y={(m.t + h - m.b) / 2} textAnchor="middle" className="as-label" transform={`rotate(-90 12 ${(m.t + h - m.b) / 2})`}>{yl}</text>
    {children}
  </svg>;
}

function Key({color, children, dash}: {color: string; children: ReactNode; dash?: boolean}) {
  return <span className="key"><span className="ln" style={{borderTop: `2px ${dash ? "dashed" : "solid"} ${color}`}} />{children}</span>;
}

/** Median |d| around labelled (or chime-estimated) arrivals and departures. */
function EventPlot({curves, kind, state, w}: {curves: EventCurve[]; kind: string; state: string; w: number}) {
  const m = {l: 44, r: 10, t: 8, b: 34}, h = 210;
  const sel = curves.filter((c) => c.kind === kind && c.state === state);
  const x = lin(-20, 20, m.l, w - m.r), y = lin(0, 1.0, h - m.b, m.t);
  const n = sel.map((c) => `${c.method} ${c.n}`).join(", ");
  return <div className="as-cell">
    <h3>{kind === "depart" ? "Departures" : "Arrivals"}, phone {state} <span className="muted">({n || "none"})</span></h3>
    <Axes w={w} h={h} x={x} y={y} xt={ticks(-20, 20, 5)} yt={ticks(0, 1, 0.25)} xl="s from wheels starting / stopping" yl="|d|, m/s²" m={m}>
      {sel.map((c) => <g key={c.method}>
        <path d={bandOf(c.lag, c.p25, c.p75, x, y)} fill={C[c.method as "gyro"]} opacity={0.14} />
        <path d={pathOf(c.lag, c.median, x, y)} stroke={C[c.method as "gyro"]} fill="none" strokeWidth={2} />
      </g>)}
    </Axes>
  </div>;
}

function LeakPlot({leak, kind, w}: {leak?: Leak; kind: string; w: number}) {
  const m = {l: 44, r: 10, t: 8, b: 34}, h = 230;
  if (!leak) return <p className="muted">No {kind} events.</p>;
  const vals = [...leak.label, ...leak.raw, ...leak.ios].filter((v): v is number => v != null);
  const lo = Math.min(-0.3, ...vals), hi = Math.max(0.3, ...vals);
  const x = lin(leak.t[0], leak.t[leak.t.length - 1], m.l, w - m.r), y = lin(lo, hi, h - m.b, m.t);
  return <div className="as-cell">
    <h3>{kind === "accel" ? "Onset of a long acceleration (≥ 20 s)" : "Onset of a long braking (≥ 12 s)"} <span className="muted">({leak.n} events, resting phone)</span></h3>
    <Axes w={w} h={h} x={x} y={y} xt={ticks(leak.t[0], leak.t[leak.t.length - 1], 5)} yt={ticks(lo, hi, 0.25)} xl="s from onset" yl="acceleration, m/s²" m={m}>
      <path d={pathOf(leak.t, leak.label, x, y)} stroke={C.label} fill="none" strokeWidth={2} strokeDasharray="5 3" />
      <path d={pathOf(leak.t, leak.raw, x, y)} stroke={C.raw} fill="none" strokeWidth={2} />
      <path d={pathOf(leak.t, leak.ios, x, y)} stroke={C.ios} fill="none" strokeWidth={2} />
    </Axes>
  </div>;
}

/** |measured d| against |labelled d|, every usable second of the resting rides. */
function Scatter({rides, method, w, lat}: {rides: Ride[]; method: "d_gyro" | "d_ios"; w: number; lat: number}) {
  const m = {l: 44, r: 10, t: 8, b: 34}, h = Math.min(w, 420);
  const x = lin(0, 2, m.l, w - m.r), y = lin(0, 2, h - m.b, m.t);
  const pts: {x: number; y: number; curve: boolean}[] = [];
  let n = 0;
  for (const r of rides) {
    const s = r.series;
    for (let t = 0; t < r.T; t++) {
      if (!s.usable[t] || s.state[t] !== 0) continue;
      const a = s.d_lab[t], b = s[method][t];
      if (a == null || b == null) continue;
      n++;
      pts.push({x: Math.min(Math.abs(a), 2), y: Math.min(b, 2), curve: Math.abs(s.d_lat[t] ?? 0) > lat});
    }
  }
  return <div className="as-cell">
    <h3>{method === "d_gyro" ? "Gyro-integrated frame" : "iOS attitude"} <span className="muted">({n.toLocaleString()} s)</span></h3>
    <Axes w={w} h={h} x={x} y={y} xt={ticks(0, 2, 0.5)} yt={ticks(0, 2, 0.5)} xl="|labelled d|, m/s²" yl="|measured d|, m/s²" m={m}>
      <line x1={x(0)} y1={y(0)} x2={x(2)} y2={y(2)} stroke="var(--faint)" strokeDasharray="4 3" />
      {pts.filter((p) => !p.curve).map((p, i) => <circle key={`s${i}`} cx={x(p.x)} cy={y(p.y)} r={1.6} fill={C[method === "d_gyro" ? "gyro" : "ios"]} opacity={0.25} />)}
      {pts.filter((p) => p.curve).map((p, i) => <circle key={`c${i}`} cx={x(p.x)} cy={y(p.y)} r={2} fill={C.lat} opacity={0.6} />)}
    </Axes>
  </div>;
}

/** One ride, second by second, scrolling sideways. */
function Timeline({ride, p}: {ride: Ride; p: Data["params"]}) {
  const PX = 1.5, m = {l: 44, r: 10, t: 22, b: 30};
  const s = ride.series, w = Math.round(ride.T * PX) + m.l + m.r, h = 300;
  const xs = Array.from({length: ride.T}, (_, i) => i);
  const x = lin(0, ride.T, m.l, w - m.r), y = lin(0, 1.5, h - m.b, m.t + 26);
  const vy = lin(0, 40, h - m.b, m.t + 26);
  const absLab = s.d_lab.map((v) => (v == null ? null : Math.abs(v)));
  const absLat = s.d_lat.map((v) => (v == null ? null : Math.abs(v)));
  const clip = (a: N[]) => a.map((v) => (v == null ? null : Math.min(v, 1.5)));
  return <div className="as-scroll">
    <svg width={w} height={h} className="as-svg">
      {xs.map((t) => s.phone[t] >= 0 && <rect key={`p${t}`} x={x(t)} y={m.t} width={PX + 0.2} height={10} fill={PHONE_COLOR[s.phone[t]]} />)}
      {xs.map((t) => s.regime[t] >= 0 && <rect key={`r${t}`} x={x(t)} y={m.t + 12} width={PX + 0.2} height={10} fill={REGIME_COLOR[s.regime[t]]} />)}
      {ticks(0, 1.5, 0.5).map((v) => <g key={v}><line x1={m.l} x2={w - m.r} y1={y(v)} y2={y(v)} className={v === 0 ? "as-zero" : "as-grid"} />
        <text x={m.l - 6} y={y(v) + 4} textAnchor="end" className="as-tick">{v}</text></g>)}
      <line x1={m.l} x2={w - m.r} y1={y(p.THRESH)} y2={y(p.THRESH)} stroke="var(--bad)" strokeDasharray="2 3" opacity={0.6} />
      {ticks(0, ride.T, 60).map((t) => <text key={t} x={x(t)} y={h - m.b + 15} textAnchor="middle" className="as-tick">{Math.round(t / 60)}′</text>)}
      {ride.events.map((e, i) => <line key={i} x1={x(e.t)} x2={x(e.t)} y1={m.t + 24} y2={h - m.b} stroke={e.kind === "depart" ? "var(--good)" : "var(--bad)"} opacity={0.5} />)}
      <path d={pathOf(xs, s.v, x, vy)} stroke="var(--faint)" fill="none" strokeWidth={1} />
      <path d={pathOf(xs, clip(absLat), x, y)} stroke={C.lat} fill="none" strokeWidth={1.2} />
      <path d={pathOf(xs, clip(absLab), x, y)} stroke={C.label} fill="none" strokeWidth={1.4} strokeDasharray="4 2" />
      {ride.has_ios && <path d={pathOf(xs, clip(s.d_ios), x, y)} stroke={C.ios} fill="none" strokeWidth={1.2} />}
      <path d={pathOf(xs, clip(s.d_gyro), x, y)} stroke={C.gyro} fill="none" strokeWidth={1.4} />
    </svg>
  </div>;
}

export default function AccelStepsPage() {
  const data = useLoad(() => loadJson<Data>("/data/exploration/accel_steps.json"));
  if (data.status === "loading") return <p className="status">Loading…</p>;
  if (data.status === "error") return <div className="status error"><p>Run <code>python -m exploration.accel_steps</code> first.</p><pre>{data.error}</pre></div>;
  return <Page d={data.value} />;
}

function Page({d}: {d: Data}) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const [rideName, setRideName] = useState(d.rides[0]?.name ?? "");
  const ride = d.rides.find((r) => r.name === rideName);
  const p = d.params;
  const half = Math.max(280, Math.floor((w - 40 - 24) / 2));  // minus the page's padding and the gap
  const resting = d.rides.filter((r) => r.series.state.some((s) => s === 0));
  return (
    <div className="as-page" ref={ref}>
      <style>{CSS}</style>
      <h1>Acceleration steps instead of calibration</h1>
      <p className="as-lede">
        d(t) = mean acceleration over the {p.W} s starting {p.GAP} s after t, minus the {p.W} s ending {p.GAP} s before
        it, horizontal, in a frame that doesn't turn with the phone. No zero, axis or sign needed. Two frames:{" "}
        <b style={{color: C.gyro}}>gyro</b> (the gyroscope integrated by us; gravity cancels in the difference) and{" "}
        <b style={{color: C.ios}}>iOS</b> (iOS's fused attitude). The <b>label</b> is the same difference of the labelled
        speed's dv/dt. <code>python -m exploration.accel_steps</code> rebuilds this page's data.
      </p>
      <p className="as-caveat">
        On resting legs the speed label <i>is</i> the integrated accelerometer (labels/build_speed.py), so gyro vs
        label agreeing there is largely by construction. What the resting rides do test honestly: noise when
        nothing changes, curves, and iOS vs gyro. Hand-held rides have few confident speed labels (the motor tone is
        lost below ~9.5 m/s and under speech), so they're tested on standing noise and on arrivals and departures.
      </p>

      <section>
        <h2>1. iOS's attitude leaks sustained acceleration into "gravity"</h2>
        <p className="muted">Resting phone, acceleration along the stretch's principal axis: from the raw accelerometer
          (zero = the stretch's mean, can't leak) and from iOS's user acceleration (raw minus iOS's gravity), averaged over
          event onsets.</p>
        <div className="as-legend"><Key color={C.label} dash>labelled dv/dt</Key><Key color={C.raw}>raw accelerometer</Key><Key color={C.ios}>iOS user acceleration</Key></div>
        <div className="as-row">
          <LeakPlot leak={d.leak.accel} kind="accel" w={half} />
          <LeakPlot leak={d.leak.brake} kind="brake" w={half} />
        </div>
      </section>

      <section>
        <h2>2. Measured against labelled step size (resting rides)</h2>
        <div className="as-legend">
          <span className="key"><span className="sq" style={{background: C.gyro}} />gyro frame</span>
          <span className="key"><span className="sq" style={{background: C.ios}} />iOS frame</span>
          <span className="key"><span className="sq" style={{background: C.lat}} />sideways step on a curve over {p.LAT_BIG} m/s²</span>
          <span className="muted">dashed: measured = labelled</span>
        </div>
        <div className="as-row">
          <Scatter rides={resting} method="d_gyro" w={half} lat={p.LAT_BIG} />
          <Scatter rides={resting} method="d_ios" w={half} lat={p.LAT_BIG} />
        </div>
      </section>

      <section>
        <h2>3. Does it separate changes from quiet?</h2>
        <p className="muted">A change: |labelled d| ≥ {p.CHANGE}; quiet: below {p.QUIET} m/s² (standing included).
          Hits and false alarms at |measured d| &gt; {p.THRESH}. Ratio: measured over labelled at changes. Residual: median
          | |measured| − |labelled| | while moving, along-track alone and with the curve's sideways step added.</p>
        <table className="as-table">
          <thead><tr><th>frame</th><th>phone</th><th>label from</th><th>rides</th><th>changes</th><th>quiet s</th>
            <th>quiet median</th><th>quiet 90%</th><th>ratio</th><th>AUC</th><th>hits</th><th>false / min</th>
            <th>false on curves</th><th>residual</th><th>+ sideways</th></tr></thead>
          <tbody>{d.summary.map((r, i) => <tr key={i}>
            <td style={{color: C[r.method as "gyro"]}}>{r.method}</td><td>{r.state}</td><td>{r.src}</td><td>{r.rides.join(" ")}</td>
            <td>{r.n_change}</td><td>{r.n_quiet}</td><td>{fmt(r.quiet_median)}</td><td>{fmt(r.quiet_p90)}</td>
            <td>{fmt(r.ratio_median)}</td><td>{fmt(r.auc, 3)}</td><td>{pct(r.hit_rate)}</td><td>{fmt(r.false_per_min, 1)}</td>
            <td>{pct(r.false_on_curve)}</td><td>{fmt(r.resid_mad_long, 3)}</td><td>{fmt(r.resid_mad_with_lat, 3)}</td></tr>)}</tbody>
        </table>
      </section>

      <section>
        <h2>4. Noise while standing at a platform</h2>
        <p className="muted">The train's acceleration is exactly 0, so this is all phone (hand, body, rotation errors).</p>
        <table className="as-table">
          <thead><tr><th>frame</th><th>phone</th><th>rides</th><th>s</th><th>median |d|</th><th>90%</th><th>over {p.THRESH}</th></tr></thead>
          <tbody>{d.standing.map((r, i) => <tr key={i}><td style={{color: C[r.method as "gyro"]}}>{r.method}</td><td>{r.state}</td>
            <td>{r.rides.join(" ")}</td><td>{r.n}</td><td>{fmt(r.median, 3)}</td><td>{fmt(r.p90, 3)}</td><td>{pct(r.over_thresh)}</td></tr>)}</tbody>
        </table>
      </section>

      <section>
        <h2>5. Around arrivals and departures</h2>
        <p className="muted">Median and middle 50% of |measured d|. Where the wheel stop / start isn't labelled it is
          estimated from the chimes (stop 2.0 s before the open chime, ±0.6; start 5.1 s after the close chime ends, 4.8–10),
          which blurs the hand-held curves.</p>
        <div className="as-legend"><Key color={C.gyro}>gyro frame</Key><Key color={C.ios}>iOS frame</Key></div>
        <div className="as-row">
          <EventPlot curves={d.events} kind="depart" state="resting" w={half} />
          <EventPlot curves={d.events} kind="depart" state="in a hand" w={half} />
          <EventPlot curves={d.events} kind="arrive" state="resting" w={half} />
          <EventPlot curves={d.events} kind="arrive" state="in a hand" w={half} />
        </div>
      </section>

      <section>
        <h2>6. Does the gyro keep track over a whole leg?</h2>
        <LegSection w={w - 40} />
      </section>

      <section>
        <h2>7. One ride</h2>
        <div className="as-legend">
          <span className="segmented">{d.rides.map((r) => <button key={r.name} aria-pressed={r.name === rideName} onClick={() => setRideName(r.name)}>{r.name}</button>)}</span>
          <Key color={C.gyro}>|d| gyro</Key><Key color={C.ios}>|d| iOS</Key><Key color={C.label} dash>|d| label</Key>
          <Key color={C.lat}>|sideways d| (curves)</Key><Key color="var(--faint)">speed (0–40 m/s)</Key>
          <Key color="var(--bad)" dash>threshold</Key>
        </div>
        <div className="as-legend">
          <span className="muted">top bands: phone</span>{PHONE_NAME.map((n, i) => <span key={n} className="key"><span className="sq" style={{background: PHONE_COLOR[i], outline: "1px solid var(--line)"}} />{n}</span>)}
          <span className="muted">· regime</span>{REGIME_NAME.map((n, i) => <span key={n} className="key"><span className="sq" style={{background: REGIME_COLOR[i]}} />{n}</span>)}
          <span className="muted">· lines: wheels start (green), stop (red)</span>
        </div>
        {ride && <>
          <p className="muted">Gyro bias used: {ride.bias_mrad_s.join(", ")} mrad/s
            {ride.bias_ios_mrad_s && <> (iOS's own estimate: {ride.bias_ios_mrad_s.join(", ")})</>}. Minutes along the bottom.</p>
          <Timeline ride={ride} p={p} />
        </>}
      </section>
    </div>
  );
}

const CSS = `
.as-page { padding: 16px 20px 60px; max-width: 1400px; margin: 0 auto; }
.as-page h1 { font-size: 20px; margin: 4px 0 8px; }
.as-page h2 { font-size: 15px; margin: 28px 0 6px; }
.as-page h3 { font-size: 13px; font-weight: 600; margin: 4px 0; }
.as-lede { max-width: 900px; line-height: 1.5; }
.as-caveat { max-width: 900px; line-height: 1.5; background: var(--warn-bg); color: var(--text); padding: 8px 12px; border-radius: var(--radius); }
.as-row { display: flex; flex-wrap: wrap; gap: 24px; }
.as-legend { display: flex; flex-wrap: wrap; gap: 6px 14px; align-items: center; margin: 6px 0; }
.as-svg { display: block; overflow: visible; }
.as-grid { stroke: var(--line); }
.as-zero { stroke: var(--line-strong); }
.as-tick { fill: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
.as-label { fill: var(--muted); font-size: 11px; }
.as-scroll { overflow-x: auto; border: 1px solid var(--line); border-radius: var(--radius); background: var(--surface); }
.as-table { border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 12px; }
.as-table th, .as-table td { padding: 4px 8px; border-bottom: 1px solid var(--line); text-align: right; white-space: nowrap; }
.as-table th:nth-child(-n+4), .as-table td:nth-child(-n+4) { text-align: left; }
.as-table th { color: var(--muted); font-weight: 550; }
`;
