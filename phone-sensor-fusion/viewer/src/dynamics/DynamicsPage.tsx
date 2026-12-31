// The train dynamics a run learned (model/dynamics_view.py writes <run>/dynamics.json): per
// regime (braking / coasting / accelerating) and per speed, how the speed changes over the
// next second and how likely the regime is to change, against the labelled seconds they
// were fitted from. #/dynamics?run=<name>; the newest run by default.
import {useLayoutEffect, useMemo, useRef, useState, type ReactNode} from "react";
import Nav, {WithRuns} from "../components/Nav";
import {loadJson, useLoad} from "../lib/data";
import {useWidth} from "../lib/hooks";
import {runBase, useRunState, type RunMeta} from "../lib/runs";
import {cssVar} from "../ride/timeline";

interface Dynamics {
  dv: number;
  max_step: number;
  a_coast: number;
  regimes: string[];
  speeds: number[];
  p_step: number[][][];  // [regime][speed][step]
  p_regime: number[][][];  // [regime][speed][next regime]
  bandwidth: {step: number[][]; regime: number[][]};
  n: {steps: number; switches: number; of: number}[];
  points: {v: number[]; a: number[]; regime: number[]};
}

/** Each regime's colour, in model/states.py's order (braking, coasting, accelerating, ebrake). */
interface Style { color: string }
const STYLES: Style[] = ["var(--reg-0)", "var(--reg-1)", "var(--reg-2)", "var(--reg-3)"].map((color) => ({color}));

function Swatch({s}: {s: Style}) {
  return <span className="sq" style={{background: s.color}} />;
}
const V_MAX = 38;
const A_LIM = [-2.6, 1.6] as const;
const M = {l: 46, r: 158, t: 10, b: 30};  // plot margins; the right one holds the direct labels

const BAND = 0.5;  // the central share of each step table the bands cover
const HIST_BIN = 0.05;  // m/s² per bin in the hovered-speed acceleration histograms
const HIST_HALF = 52;  // bins -52..+52 centred on multiples of HIST_BIN (-2.6..+2.6 m/s²)
const HIST_N = 2 * HIST_HALF + 1;
const HIST_SMOOTH = 1.0;  // Gaussian smoothing sd across adjacent bins (in bins)
const HIST_KERNEL = (() => {
  const r = Math.ceil(3 * HIST_SMOOTH);
  const w = Array.from({length: 2 * r + 1}, (_, i) => Math.exp(-0.5 * ((i - r) / HIST_SMOOTH) ** 2));
  const s = w.reduce((a, b) => a + b, 0);
  return {r, w: w.map((v) => v / s)};
})();

/** Per regime and speed: mean and the central BAND of the acceleration over the next
 * second, each step of the table taken as spread evenly over its width. */
function summarise(d: Dynamics) {
  const steps = d.p_step[0][0].map((_, s) => (s - d.max_step) * d.dv);
  const quantile = (p: number[], q: number) => {
    let c = 0;
    for (let s = 0; s < p.length; s++) {
      if (c + p[s] >= q) return steps[s] - d.dv / 2 + (p[s] > 0 ? (q - c) / p[s] : 0.5) * d.dv;
      c += p[s];
    }
    return steps[steps.length - 1];
  };
  return d.p_step.map((rows) => rows.map((p) => {
    const tot = p.reduce((a, b) => a + b, 0);
    const pn = p.map((x) => x / tot);
    return {mean: pn.reduce((a, x, s) => a + x * steps[s], 0), lo: quantile(pn, (1 - BAND) / 2), hi: quantile(pn, (1 + BAND) / 2)};
  }));
}

const lin = (d0: number, d1: number, r0: number, r1: number) => (x: number) => r0 + ((x - d0) / (d1 - d0)) * (r1 - r0);
const ticks = (lo: number, hi: number, step: number) => {
  const out = [];
  for (let x = Math.ceil(lo / step) * step; x <= hi + 1e-9; x += step) out.push(+x.toFixed(6));
  return out;
};
const pathOf = (xs: number[], ys: number[]) => xs.map((x, i) => `${i ? "L" : "M"}${x.toFixed(1)},${ys[i].toFixed(1)}`).join("");

function nearestSpeedIdx(speeds: number[], v: number): number {
  let best = 0, bestDist = Math.abs(speeds[0] - v);
  for (let i = 1; i < speeds.length; i++) {
    const dist = Math.abs(speeds[i] - v);
    if (dist < bestDist) {
      best = i;
      bestDist = dist;
    }
  }
  return best;
}

function lowerBound(xs: Float64Array, target: number): number {
  let lo = 0, hi = xs.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (xs[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** Per regime, observation speeds and deviations from that regime's mean curve, sorted by
 * speed so each hover slice only scans observations within ±4 kernel sd. */
interface RegimeResiduals { v: Float64Array; e: Float64Array }

function prepareResiduals(d: Dynamics, sum: ReturnType<typeof summarise>): RegimeResiduals[] {
  const buckets: {v: number; e: number}[][] = d.regimes.map(() => []);
  const {v, a, regime} = d.points;
  const maxIdx = d.speeds.length - 1;
  for (let i = 0; i < v.length; i++) {
    const r = regime[i];
    if (r < 0 || r >= buckets.length) continue;
    const vi = v[i];
    const pos = Math.max(0, Math.min(maxIdx, vi / d.dv));
    const i0 = Math.floor(pos), i1 = Math.min(i0 + 1, maxIdx), f = pos - i0;
    const meanAtV = sum[r][i0].mean * (1 - f) + sum[r][i1].mean * f;
    buckets[r].push({v: vi, e: a[i] - meanAtV});
  }
  return buckets.map((pts) => {
    pts.sort((p, q) => p.v - q.v);
    const vs = new Float64Array(pts.length), es = new Float64Array(pts.length);
    for (let i = 0; i < pts.length; i++) {
      vs[i] = pts[i].v;
      es[i] = pts[i].e;
    }
    return {v: vs, e: es};
  });
}

/** Kernel-weighted acceleration histogram for one regime at speed `sp`,
 * centred around that speed's learned mean (mirroring model/fit.py's centred_steps). */
function regimeHistogram(pts: RegimeResiduals, sp: number, h: number, centre: number): number[] {
  const bins = new Array<number>(HIST_N).fill(0);
  const aLo = -(HIST_HALF + 0.5) * HIST_BIN;
  const inv2h2 = 0.5 / (h * h);
  const start = lowerBound(pts.v, sp - 4 * h);
  const end = lowerBound(pts.v, sp + 4 * h);
  let tot = 0;
  for (let i = start; i < end; i++) {
    const dv = pts.v[i] - sp;
    const w = Math.exp(-dv * dv * inv2h2);
    const b = Math.floor((centre + pts.e[i] - aLo) / HIST_BIN);
    if (b >= 0 && b < HIST_N) bins[b] += w;
    tot += w;
  }
  if (tot > 0) for (let b = 0; b < HIST_N; b++) bins[b] /= tot;
  const out = new Array<number>(HIST_N).fill(0);
  const {r, w} = HIST_KERNEL;
  for (let i = 0; i < HIST_N; i++) {
    let s = 0;
    for (let j = -r; j <= r; j++) {
      const k = i + j;
      if (k >= 0 && k < HIST_N) s += bins[k] * w[j + r];
    }
    out[i] = s;
  }
  return out;
}

/** Monotone cubic Hermite (Fritsch–Carlson) SVG path through `(xs, ys)`, staying within
 * each segment's y-range so probabilities never dip below 0 or overshoot peaks. */
function monotoneCubicPath(xs: number[], ys: number[], y0: number): string {
  const n = xs.length;
  if (n === 0) return "";
  if (n === 1) return `M${xs[0].toFixed(1)},${ys[0].toFixed(1)}`;
  const dx = new Array<number>(n - 1);
  const d = new Array<number>(n - 1);
  for (let i = 0; i < n - 1; i++) {
    dx[i] = xs[i + 1] - xs[i];
    d[i] = dx[i] !== 0 ? (ys[i + 1] - ys[i]) / dx[i] : 0;
  }
  const m = new Array<number>(n).fill(0);
  m[0] = ys[0] === y0 ? 0 : d[0];
  m[n - 1] = ys[n - 1] === y0 ? 0 : d[n - 2];
  for (let i = 1; i < n - 1; i++) {
    if (d[i - 1] * d[i] > 0) {
      const w1 = 2 * dx[i] + dx[i - 1], w2 = dx[i] + 2 * dx[i - 1];
      m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
    }
  }
  for (let i = 0; i < n - 1; i++) {
    if (d[i] === 0) {
      m[i] = 0;
      m[i + 1] = 0;
    } else {
      const a = m[i] / d[i], b = m[i + 1] / d[i], h = Math.hypot(a, b);
      if (h > 3) {
        const t = 3 / h;
        m[i] = t * a * d[i];
        m[i + 1] = t * b * d[i];
      }
    }
  }
  let path = `M${xs[0].toFixed(1)},${ys[0].toFixed(1)}`;
  for (let i = 0; i < n - 1; i++) {
    const h3 = dx[i] / 3;
    path += `C${(xs[i] + h3).toFixed(1)},${(ys[i] + m[i] * h3).toFixed(1)} `
      + `${(xs[i + 1] - h3).toFixed(1)},${(ys[i + 1] - m[i + 1] * h3).toFixed(1)} `
      + `${xs[i + 1].toFixed(1)},${ys[i + 1].toFixed(1)}`;
  }
  return path;
}

/** Smooth SVG paths for contiguous nonzero runs of a bin probability vector. */
function smoothHistogramPaths(p: number[], maxStep: number, dv: number, x: (a: number) => number, y: (prob: number) => number): string[] {
  const y0 = y(0);
  const out: string[] = [];
  let s = 0;
  while (s < p.length) {
    if (p[s] < 1e-4) {
      s++;
      continue;
    }
    const s0 = s;
    while (s < p.length && p[s] >= 1e-4) s++;
    const s1 = s - 1;
    const xs: number[] = [], ys: number[] = [];
    if (s0 > 0) {
      xs.push(x((s0 - 1 - maxStep) * dv));
      ys.push(y0);
    } else {
      xs.push(x((s0 - maxStep - 0.5) * dv));
      ys.push(y0);
    }
    for (let k = s0; k <= s1; k++) {
      xs.push(x((k - maxStep) * dv));
      ys.push(y(p[k]));
    }
    if (s1 + 1 < p.length) {
      xs.push(x((s1 + 1 - maxStep) * dv));
      ys.push(y0);
    } else {
      xs.push(x((s1 - maxStep + 0.5) * dv));
      ys.push(y0);
    }
    out.push(monotoneCubicPath(xs, ys, y0));
  }
  return out;
}

interface Frame { w: number; h: number; x: (v: number) => number; y: (a: number) => number }

/** An SVG plot with speed on x: axes, grid, the shared speed cursor, and mouse tracking. */
function Plot({width, height, y, yTicks, yFmt, yLabel, cursor, onCursor, children}: {
  width: number; height: number; y: [number, number]; yTicks: number[]; yFmt: (v: number) => string; yLabel: string;
  cursor: number | null; onCursor: (v: number | null) => void; children: (f: Frame) => ReactNode;
}) {
  const f: Frame = {w: width, h: height, x: lin(0, V_MAX, M.l, width - M.r), y: lin(y[0], y[1], height - M.b, M.t)};
  const move = (e: React.MouseEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const v = ((e.clientX - box.left - M.l) / (width - M.r - M.l)) * V_MAX;
    onCursor(v >= 0 && v <= V_MAX ? v : null);
  };
  return (
    <svg className="dyn-plot" style={{position: "relative"}} width={width} height={height} onMouseMove={move} onMouseLeave={() => onCursor(null)}>
      {yTicks.map((t) => <g key={t}>
        <line x1={M.l} x2={width - M.r} y1={f.y(t)} y2={f.y(t)} className={t === 0 ? "axis0" : "grid"} />
        <text x={M.l - 6} y={f.y(t)} className="tick" textAnchor="end" dominantBaseline="middle">{yFmt(t)}</text>
      </g>)}
      {ticks(0, V_MAX, 5).map((t) => <g key={t}>
        <line x1={f.x(t)} x2={f.x(t)} y1={M.t} y2={height - M.b} className="grid" />
        <text x={f.x(t)} y={height - M.b + 14} className="tick" textAnchor="middle">{t}</text>
      </g>)}
      <text x={width - M.r} y={height - 4} className="axis-label" textAnchor="end">speed (m/s)</text>
      <text x={10} y={M.t + 4} className="axis-label" transform={`rotate(-90 10 ${M.t + 4})`} textAnchor="end">{yLabel}</text>
      {children(f)}
      {cursor != null && <line x1={f.x(cursor)} x2={f.x(cursor)} y1={M.t} y2={height - M.b} className="cursor" />}
    </svg>
  );
}

/** Labels at the right end of curves, nudged apart so they don't overlap. */
function EndLabels({f, items}: {f: Frame; items: {y: number; text: string; style: Style}[]}) {
  const placed = [...items].sort((a, b) => a.y - b.y);
  for (let i = 1; i < placed.length; i++) placed[i] = {...placed[i], y: Math.max(placed[i].y, placed[i - 1].y + 13)};
  return <>{placed.map((it) => (
    <text key={it.text} x={f.w - M.r + 6} y={it.y} className="end-label" dominantBaseline="middle">
      <tspan style={{fill: it.style.color}}>■</tspan> {it.text}</text>
  ))}</>;
}

function AccelPlot({d, sum, width, cursor, onCursor}: {d: Dynamics; sum: ReturnType<typeof summarise>; width: number;
  cursor: number | null; onCursor: (v: number | null) => void}) {
  const height = 440;
  const yT = ticks(A_LIM[0], A_LIM[1], 0.5);
  const st = STYLES;
  // draw the ~16k observation dots on a canvas behind the SVG instead of 16k+ <circle> DOM nodes
  const dotsCanvas = useRef<HTMLCanvasElement>(null);
  useLayoutEffect(() => {
    const el = dotsCanvas.current;
    if (!el) return;
    const dpr = window.devicePixelRatio || 1;
    const bw = Math.round(width * dpr), bh = Math.round(height * dpr);
    if (el.width !== bw || el.height !== bh) {
      el.width = bw;
      el.height = bh;
    }
    const ctx = el.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const x = lin(0, V_MAX, M.l, width - M.r), y = lin(A_LIM[0], A_LIM[1], height - M.b, M.t);
    const cols = ["--reg-0", "--reg-1", "--reg-2", "--reg-3"].map(cssVar);
    const {v, a, regime} = d.points;
    ctx.globalAlpha = 0.22;
    for (let r = 0; r < cols.length; r++) {
      ctx.fillStyle = cols[r];
      ctx.beginPath();
      for (let i = 0; i < v.length; i++) {
        if (regime[i] !== r || a[i] < A_LIM[0] || a[i] > A_LIM[1]) continue;
        const px = x(v[i]), py = y(a[i]);
        ctx.moveTo(px + 1.6, py);
        ctx.arc(px, py, 1.6, 0, Math.PI * 2);
      }
      ctx.fill();
    }
  }, [d, width]);
  return (
    <div style={{position: "relative", width, height}}>
      <canvas ref={dotsCanvas} style={{position: "absolute", inset: 0, width, height, pointerEvents: "none"}} />
      <Plot width={width} height={height} y={[A_LIM[0], A_LIM[1]]} yTicks={yT} yFmt={(t) => t.toFixed(1)}
            yLabel="acceleration (m/s²)" cursor={cursor} onCursor={onCursor}>
        {(f) => {
          const xs = d.speeds.map(f.x);
          return <>
            {sum.map((rows, r) => <g key={r}>
              <path className="band" style={{fill: st[r].color}}
                    d={pathOf(xs, rows.map((q) => f.y(q.hi))) + pathOf([...xs].reverse(), [...rows].reverse().map((q) => f.y(q.lo))).replace(/^M/, "L") + "Z"} />
            </g>)}
            {sum.map((rows, r) => <path key={r} className="mean-halo" d={pathOf(xs, rows.map((q) => f.y(q.mean)))} />)}
            {sum.map((rows, r) => <path key={r} className="mean" style={{stroke: st[r].color}}
                                        d={pathOf(xs, rows.map((q) => f.y(q.mean)))} />)}
            <EndLabels f={f} items={sum.map((rows, r) => ({y: f.y(rows[rows.length - 1].mean), text: d.regimes[r], style: st[r]}))} />
          </>;
        }}
      </Plot>
    </div>
  );
}

function AccelHistPlot({d, sum, residuals, width, cursor}: {
  d: Dynamics; sum: ReturnType<typeof summarise>; residuals: RegimeResiduals[]; width: number; cursor: number | null;
}) {
  const height = 190;
  const aLo = A_LIM[0], aHi = A_LIM[1];
  const x = lin(aLo, aHi, M.l, width - M.r);
  const y = lin(0, 0.4, height - M.b, M.t);
  const xTicks = ticks(-2.5, 1.5, 0.5);
  const yTicks = [0, 0.1, 0.2, 0.3, 0.4];
  const si = cursor != null ? nearestSpeedIdx(d.speeds, cursor) : null;
  const speed = si != null ? d.speeds[si] : null;
  const segs = si != null && speed != null
    ? d.regimes.map((_, r) => {
      if (residuals[r].v.length === 0) {
        return smoothHistogramPaths(d.p_step[r][si], d.max_step, d.dv, x, y);
      }
      const hist = regimeHistogram(residuals[r], speed, d.bandwidth.step[r][si], sum[r][si].mean);
      return smoothHistogramPaths(hist, HIST_HALF, HIST_BIN, x, y);
    })
    : null;

  return (
    <div className="dyn-sub">
      <h3 className="dyn-hist-head">
        Acceleration histograms{speed != null ? ` at ${speed.toFixed(2)} m/s` : ""}
      </h3>
      <svg className="dyn-plot no-cursor" width={width} height={height}>
        {yTicks.map((t) => <g key={t}>
          <line x1={M.l} x2={width - M.r} y1={y(t)} y2={y(t)} className={t === 0 ? "axis0" : "grid"} />
          <text x={M.l - 6} y={y(t)} className="tick" textAnchor="end" dominantBaseline="middle">{t.toFixed(1)}</text>
        </g>)}
        {xTicks.map((t) => <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={M.t} y2={height - M.b} className={t === 0 ? "axis0" : "grid"} />
          <text x={x(t)} y={height - M.b + 14} className="tick" textAnchor="middle">{t.toFixed(1)}</text>
        </g>)}
        <text x={width - M.r} y={height - 4} className="axis-label" textAnchor="end">acceleration (m/s²)</text>
        <text x={10} y={M.t + 4} className="axis-label" transform={`rotate(-90 10 ${M.t + 4})`} textAnchor="end">probability</text>
        {segs && segs.map((paths, r) => (
          <g key={`fill-${r}`}>
            {paths.map((seg, i) => <path key={i} className="band" style={{fill: STYLES[r].color}} d={`${seg}Z`} />)}
          </g>
        ))}
        {segs && segs.map((paths, r) => (
          <g key={`stroke-${r}`}>
            {paths.map((seg, i) => <path key={i} className="mean" style={{stroke: STYLES[r].color}} d={seg} />)}
          </g>
        ))}
        {d.regimes.map((name, r) => (
          <text key={name} x={width - M.r + 6} y={M.t + 10 + r * 16} className="end-label" dominantBaseline="middle">
            <tspan style={{fill: STYLES[r].color}}>■</tspan> {name}
          </text>
        ))}
      </svg>
    </div>
  );
}

function SwitchPlot({d, r, width, cursor, onCursor}: {d: Dynamics; r: number; width: number;
  cursor: number | null; onCursor: (v: number | null) => void}) {
  const height = 190;
  const st = STYLES;
  const others = d.regimes.map((_, k) => k).filter((k) => k !== r);
  const log = (p: number) => Math.log10(Math.max(p, 1e-7));
  return (
    <Plot width={width} height={height} y={[-7, 0]} yTicks={[-6, -4, -2, 0]} yFmt={(t) => (t === 0 ? "1" : `1e${t}`)}
          yLabel="per second" cursor={cursor} onCursor={onCursor}>
      {(f) => <>
        {others.map((k) => <path key={k} className="mean" style={{stroke: st[k].color}}
                                 d={pathOf(d.speeds.map(f.x), d.p_regime[r].map((p) => f.y(log(p[k]))))} />)}
        <EndLabels f={f} items={others.map((k) => ({y: f.y(log(d.p_regime[r][d.speeds.length - 1][k])),
                                                    text: `to ${d.regimes[k]}`, style: st[k]}))} />
      </>}
    </Plot>
  );
}

function BandwidthPlot({d, width, cursor, onCursor}: {d: Dynamics; width: number; cursor: number | null; onCursor: (v: number | null) => void}) {
  const height = 210;
  const learned = d.regimes.map((name, r) => ({name, r})).filter(({r}) => (d.n[r]?.steps ?? 0) > 0);
  return (
    <Plot width={width} height={height} y={[0, 10.5]} yTicks={[0, 2, 4, 6, 8, 10]} yFmt={(t) => `${t}`}
          yLabel="kernel sd (m/s)" cursor={cursor} onCursor={onCursor}>
      {(f) => {
        const st = STYLES;
        return <>
          {learned.map(({r}) => <path key={r} className="mean" style={{stroke: st[r].color}}
                                      d={pathOf(d.speeds.map(f.x), d.bandwidth.step[r].map(f.y))} />)}
          <EndLabels f={f} items={learned.map(({name, r}) => ({y: f.y(d.bandwidth.step[r][d.speeds.length - 1]), text: name, style: st[r]}))} />
        </>;
      }}
    </Plot>
  );
}

function Section({title, children}: {title: string; children: ReactNode}) {
  return <section className="dyn-section"><h2>{title}</h2>{children}</section>;
}

export default function DynamicsPage() {
  return <WithRuns>{(runs) => <Dyn runs={runs} />}</WithRuns>;
}

function Dyn({runs}: {runs: RunMeta[]}) {
  const {run, setRun, vs} = useRunState(runs, "dynamics");
  const data = useLoad(() => loadJson<Dynamics>(`${runBase(run)}/dynamics.json`), [run]);
  const [cursor, setCursor] = useState<number | null>(null);
  const [ref, width] = useWidth<HTMLDivElement>();
  const d = data.status === "ok" && (data.value.regimes?.length ?? 0) >= 3 ? data.value : null;
  const sum = useMemo(() => d && summarise(d), [d]);
  const residuals = useMemo(() => (d && sum ? prepareResiduals(d, sum) : null), [d, sum]);
  const w = Math.max(600, width - 40);

  return (
    <div className="dyn-page has-nav" ref={ref}>
      <Nav current="dynamics" runs={runs} run={run} onRun={setRun} vs={vs} />
      {data.status === "loading" && <p className="status">Loading…</p>}
      {(data.status === "error" || (data.status === "ok" && !d)) && <div className="status error">
        <p>This run has no dynamics, or an older form of them: rerun the pipeline.</p>
        {data.status === "error" && <pre>{data.error}</pre>}</div>}
      {d && sum && residuals && <>
        <Section title="Acceleration against speed">
          <AccelPlot d={d} sum={sum} width={w} cursor={cursor} onCursor={setCursor} />
          <div className="dyn-legend">
            <span className="key"><span className="dot" />observation</span>
            <span className="key"><span className="ln" />mean</span>
            <span className="key"><span className="bd" />middle {Math.round(100 * BAND)}%</span>
          </div>
          <AccelHistPlot d={d} sum={sum} residuals={residuals} width={w} cursor={cursor} />
        </Section>
        <Section title="Switching regime">
          {d.regimes.map((name, r) => <div key={name} className="dyn-sub">
            <h3><Swatch s={STYLES[r]} />from {name}</h3>
            <SwitchPlot d={d} r={r} width={w} cursor={cursor} onCursor={setCursor} />
          </div>)}
        </Section>
        <Section title="How far each speed borrows from its neighbours">
          <BandwidthPlot d={d} width={w} cursor={cursor} onCursor={setCursor} />
        </Section>
      </>}
    </div>
  );
}
