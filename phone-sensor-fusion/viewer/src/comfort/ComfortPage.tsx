// Track ride comfort along the Caltrain line (written by `python -m comfort` to
// <run>/comfort.json).
//
// Full-width zoomable & pannable plot: x = distance along the selected track (SB or NB),
// left y = weighted acceleration (m/s^2, locked 0-1) for EN 12299 Continuous (5 s RMS) and
// ISO 2631-1 MTVV (1 s RMS max/bin), right y = EN 12299 Discrete Events P_DE (% dissatisfied,
// locked 0-20%).
//
// Zoom: pinch, ⌘/Ctrl + scroll, or + and −. Pan: drag, scroll sideways, or the overview
// strip. 0 resets to the whole line.
import {useCallback, useEffect, useMemo, useRef, useState} from "react";
import Nav, {WithRuns} from "../components/Nav";
import Segmented from "../components/Segmented";
import {loadJson, useLoad} from "../lib/data";
import {rideStart, TIME_ZONE} from "../lib/rides";
import {runBase, useRunState, type RunMeta} from "../lib/runs";
import {stationCode} from "../lib/stations";
import Canvas, {type Draw} from "../ride/Canvas";
import {cssVar} from "../ride/timeline";

type DirKey = "sb" | "nb";
type AxisKey = "x" | "y" | "z" | "xyz";
type AggKey = "inferred" | "p10" | "p50" | "p90" | "mean";
type PdeAggKey = "p10" | "p50" | "p90" | "mean";
type MetricKey = "continuous" | "mtvv" | "pde";
type MtvvRideKey = "mtvv_x" | "mtvv_y" | "mtvv_z" | "mtvv_xyz";

interface ComfortStation {
  name: string;
  s_m: number;
}

interface ComfortRide {
  id: string;
  from_station: string;
  to_station: string;
  phone: string;
  i0: number;
  gain?: Record<AxisKey, number>;
  mtvv_gain?: Record<AxisKey, number>;
  x: (number | null)[];
  y: (number | null)[];
  z: (number | null)[];
  xyz: (number | null)[];
  mtvv_x?: (number | null)[];
  mtvv_y?: (number | null)[];
  mtvv_z?: (number | null)[];
  mtvv_xyz?: (number | null)[];
  pde?: (number | null)[];
}

interface TrackComfort {
  length_m: number;
  n_bins: number;
  stations: ComfortStation[];
  n: number[];
  agg: Partial<Record<AggKey, Record<AxisKey, (number | null)[]>>>;
  mtvv_agg?: Partial<Record<AggKey, Record<AxisKey, (number | null)[]>>>;
  pde_agg?: Partial<Record<PdeAggKey, (number | null)[]>>;
  rides: ComfortRide[];
}

interface ComfortData {
  run: string;
  bin_m: number;
  win_s: number;
  mtvv_win_s?: number;
  pde_win_s?: number;
  min_speed_ms: number;
  resting_pad_s?: number;
  axes: AxisKey[];
  tracks: Record<DirKey, TrackComfort>;
}

interface DistView {
  s0: number;
  s1: number;
}

const AXES: {key: AxisKey; mtvvKey: MtvvRideKey; label: string; short: string; color: string; mtvvColor: string}[] = [
  {key: "x", mtvvKey: "mtvv_x", label: "X (long.)", short: "X", color: "#e0782f", mtvvColor: "#b44c0e"},
  {key: "y", mtvvKey: "mtvv_y", label: "Y (lat.)", short: "Y", color: "#257de0", mtvvColor: "#0284c7"},
  {key: "z", mtvvKey: "mtvv_z", label: "Z (vert.)", short: "Z", color: "#2e9e5b", mtvvColor: "#15803d"},
  {key: "xyz", mtvvKey: "mtvv_xyz", label: "XYZ (comb.)", short: "XYZ", color: "#8b5cf6", mtvvColor: "#c026d3"},
];

const AGGS: {key: AggKey; label: string; width: number; dash: number[]; alpha: number; halo?: boolean}[] = [
  {key: "inferred", label: "inferred", width: 2.5, dash: [], alpha: 1.0, halo: true},
  {key: "p10", label: "p10", width: 1.4, dash: [2, 3], alpha: 0.78},
  {key: "p50", label: "p50", width: 1.9, dash: [10, 3], alpha: 0.92},
  {key: "p90", label: "p90", width: 1.4, dash: [7, 3, 2, 3], alpha: 0.82},
  {key: "mean", label: "mean", width: 1.7, dash: [5, 4], alpha: 0.88},
];

const PDE_COLOR = "#dc2626";

// EN 12299 preliminary continuous comfort reference levels (m/s^2)
const EN_GUIDES = [
  {v: 0.2, label: "0.20 very comfortable"},
  {v: 0.3, label: "0.30 comfortable"},
  {v: 0.4, label: "0.40 medium"},
];

const Y_MAX = 1.0;
const Y_TICKS = [0, 0.2, 0.4, 0.6, 0.8, 1.0];
const PDE_MAX = 20.0;
const PDE_TICKS = [0, 5, 10, 15, 20];

const MIN_SPAN_M = 200;
const PAD_L = 52;
const PAD_R = 48;
const PAD_T = 12;
const PAD_B = 10;

const rideDateFmt = new Intl.DateTimeFormat("en-GB", {
  timeZone: TIME_ZONE, weekday: "short", day: "numeric", month: "short",
});

function formatRideLabel(r: ComfortRide): string {
  const t = rideStart(r.id);
  const date = t ? rideDateFmt.format(t).replace(",", "") : r.id;
  return `${date} · ${stationCode(r.from_station)}→${stationCode(r.to_station)}`;
}

function clampDistView(v: DistView, lengthM: number): DistView {
  const room = Math.max(200, 0.015 * lengthM);
  const maxSpan = lengthM + 2 * room;
  const span = Math.min(Math.max(v.s1 - v.s0, MIN_SPAN_M), maxSpan);
  const s0 = Math.min(Math.max(v.s0, -room), lengthM + room - span);
  return {s0, s1: s0 + span};
}

function zoomDistView(v: DistView, factor: number, around: number, lengthM: number): DistView {
  return clampDistView({s0: around - (around - v.s0) * factor, s1: around + (v.s1 - around) * factor}, lengthM);
}

function distTicks(v: DistView, width: number): number[] {
  const steps = [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000];
  const want = ((v.s1 - v.s0) / Math.max(width, 1)) * 100;
  const step = steps.find((s) => s >= want) ?? 20000;
  const out: number[] = [];
  for (let s = Math.ceil(v.s0 / step) * step; s <= v.s1; s += step) {
    if (s >= 0) out.push(s);
  }
  return out;
}

function fmtKm(m: number, spanM: number): string {
  if (spanM < 3000) return `${(m / 1000).toFixed(2)} km`;
  if (spanM < 15000) return `${(m / 1000).toFixed(1)} km`;
  return `${Math.round(m / 1000)} km`;
}

function arrValAt(arr: (number | null)[] | undefined, i0: number, bin: number): number | null {
  if (!arr) return null;
  const idx = bin - i0;
  if (idx < 0 || idx >= arr.length) return null;
  return arr[idx];
}

function drawBinnedLine(
  ctx: CanvasRenderingContext2D,
  vals: (number | null)[] | undefined,
  i0: number,
  binM: number,
  view: DistView,
  yMax: number,
  plotW: number,
  plotH: number,
  color: string,
  lineWidth: number,
  dash: number[],
  alpha: number,
  markNonzero = false,
  scale = 1.0,
  halo = false,
) {
  if (!vals || vals.length === 0) return;
  const kStart = Math.max(i0, Math.floor(view.s0 / binM) - 1);
  const kEnd = Math.min(i0 + vals.length - 1, Math.ceil(view.s1 / binM) + 1);
  if (kEnd < kStart) return;
  const xOf = (s: number) => PAD_L + ((s - view.s0) / (view.s1 - view.s0)) * plotW;
  const yOf = (v: number) => PAD_T + (1 - v / yMax) * plotH;

  ctx.save();
  ctx.beginPath();
  ctx.rect(PAD_L, PAD_T, plotW, plotH);
  ctx.clip();
  ctx.lineJoin = "round";
  ctx.lineCap = "round";

  const trace = () => {
    ctx.beginPath();
    let pen = false;
    for (let k = kStart; k <= kEnd; k++) {
      const raw = vals[k - i0];
      if (raw == null || !Number.isFinite(raw)) {
        pen = false;
        continue;
      }
      const x = xOf((k + 0.5) * binM);
      const y = yOf(raw * scale);
      if (!pen) {
        ctx.moveTo(x, y);
        pen = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
  };

  if (halo) {
    ctx.strokeStyle = cssVar("--surface");
    ctx.lineWidth = lineWidth + 2.4;
    ctx.globalAlpha = 0.85;
    ctx.setLineDash([]);
    trace();
    ctx.stroke();
  }

  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.globalAlpha = alpha;
  ctx.setLineDash(dash);
  trace();
  ctx.stroke();

  if (markNonzero) {
    ctx.setLineDash([]);
    for (let k = kStart; k <= kEnd; k++) {
      const raw = vals[k - i0];
      if (raw == null || !Number.isFinite(raw) || raw <= 0) continue;
      const x = xOf((k + 0.5) * binM);
      const y = yOf(raw * scale);
      ctx.beginPath();
      ctx.arc(x, y, 2.8, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.restore();
}

export default function ComfortPage() {
  return <WithRuns>{(runs) => <ComfortView runs={runs} />}</WithRuns>;
}

function ComfortView({runs}: {runs: RunMeta[]}) {
  const {run, setRun, vs} = useRunState(runs, "comfort");
  const data = useLoad(() => loadJson<ComfortData>(`${runBase(run)}/comfort.json`), [run]);

  return (
    <div className="has-nav comfort-page">
      <Nav current="comfort" runs={runs} run={run} onRun={setRun} vs={vs} />
      {data.status === "loading" && <p className="status">Loading comfort data…</p>}
      {data.status === "error" && (
        <div className="status error">
          <p>No comfort data for this run yet.</p>
          <pre>{data.error}</pre>
          <p>Run <code>just psf-comfort --run {run}</code> (or <code>python -m comfort --run {run}</code> in <code>phone-sensor-fusion/</code>).</p>
        </div>
      )}
      {data.status === "ok" && <ComfortPlot data={data.value} />}
    </div>
  );
}

function RidePicker({rides, selected, onChange}: {
  rides: ComfortRide[];
  selected: Set<string>;
  onChange: (next: Set<string>) => void;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const close = (e: Event) => {
      if (e instanceof KeyboardEvent ? e.key === "Escape" : !ref.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", close);
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("pointerdown", close);
      document.removeEventListener("keydown", close);
    };
  }, [open]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return rides;
    return rides.filter((r) => {
      const lbl = formatRideLabel(r).toLowerCase();
      return lbl.includes(q) || r.id.toLowerCase().includes(q) || r.phone.toLowerCase().includes(q)
        || r.from_station.toLowerCase().includes(q) || r.to_station.toLowerCase().includes(q);
    });
  }, [rides, query]);

  const toggle = (id: string, on: boolean) => {
    const next = new Set(selected);
    if (on) next.add(id); else next.delete(id);
    onChange(next);
  };

  const count = rides.filter((r) => selected.has(r.id)).length;

  return (
    <div className="column-picker" ref={ref}>
      <button className="picker-button" aria-expanded={open} onClick={() => setOpen(!open)}>
        Rides{count > 0 ? ` (${count}/${rides.length})` : ` (0/${rides.length})`} <span className="caret">▾</span>
      </button>
      {open && (
        <div className="picker-menu comfort-ride-menu">
          <input
            type="search"
            placeholder="Filter rides…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            autoFocus
          />
          <div className="comfort-ride-actions">
            <button type="button" className="picker-reset" onClick={() => onChange(new Set(rides.map((r) => r.id)))}>
              All
            </button>
            <button type="button" className="picker-reset"
                    onClick={() => onChange(new Set(rides.filter((r) => r.phone === "resting").map((r) => r.id)))}>
              Resting
            </button>
            <button type="button" className="picker-reset" disabled={count === 0} onClick={() => onChange(new Set())}>
              Clear
            </button>
          </div>
          <div className="comfort-ride-list">
            {filtered.map((r) => (
              <label key={r.id} className="comfort-ride-item">
                <input type="checkbox" checked={selected.has(r.id)} onChange={(e) => toggle(r.id, e.target.checked)} />
                <span className="comfort-ride-name">{formatRideLabel(r)}</span>
                {r.gain && (
                  <span className="comfort-gain-tag">
                    y {r.gain.y.toFixed(2)}× · z {r.gain.z.toFixed(2)}×
                  </span>
                )}
              </label>
            ))}
            {filtered.length === 0 && <div className="comfort-ride-empty">No matching rides</div>}
          </div>
        </div>
      )}
    </div>
  );
}

function ComfortPlot({data}: {data: ComfortData}) {
  const [dir, setDir] = useState<DirKey>(() => (data.tracks.sb.rides.length ? "sb" : "nb"));
  const track = data.tracks[dir];
  const lengthM = track.length_m;

  // Defaults: Continuous (5 s), inferred aggregate (falls back to p50 on older files), all axes
  const [metrics, setMetrics] = useState<Set<MetricKey>>(() => new Set<MetricKey>(["continuous"]));
  const [aggs, setAggs] = useState<Set<AggKey>>(
    () => new Set<AggKey>([track.agg.inferred ? "inferred" : "p50"]),
  );
  const [axes, setAxes] = useState<Set<AxisKey>>(() => new Set<AxisKey>(["x", "y", "z", "xyz"]));
  const [normRides, setNormRides] = useState(false);
  const [selectedByDir, setSelectedByDir] = useState<Record<DirKey, Set<string>>>(() => ({
    sb: new Set<string>(),
    nb: new Set<string>(),
  }));

  const [view, setView] = useState<DistView>(() => ({s0: 0, s1: lengthM}));
  const [hoverS, setHoverS] = useState<number | null>(null);
  const [plotHeight, setPlotHeight] = useState(() => Math.max(380, Math.min(640, window.innerHeight - 240)));

  const viewRef = useRef(view);
  viewRef.current = view;
  const lengthRef = useRef(lengthM);
  lengthRef.current = lengthM;

  useEffect(() => {
    setView((v) => clampDistView(v, lengthM));
  }, [lengthM]);

  useEffect(() => {
    const onResize = () => setPlotHeight(Math.max(380, Math.min(640, window.innerHeight - 240)));
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  const selectedIds = selectedByDir[dir];
  const setSelectedIds = useCallback((next: Set<string>) => {
    setSelectedByDir((prev) => ({...prev, [dir]: next}));
  }, [dir]);

  const activeRides = useMemo(
    () => track.rides.filter((r) => selectedIds.has(r.id)),
    [track.rides, selectedIds],
  );
  const activeAxes = useMemo(() => AXES.filter((a) => axes.has(a.key)), [axes]);
  const availableAggs = useMemo(() => AGGS.filter((a) => track.agg[a.key] != null), [track.agg]);
  const activeAggs = useMemo(() => availableAggs.filter((a) => aggs.has(a.key)), [availableAggs, aggs]);

  const showCont = metrics.has("continuous");
  const showMtvv = metrics.has("mtvv") && track.mtvv_agg != null;
  const showPde = metrics.has("pde") && track.pde_agg != null;
  const showLeftAxis = showCont || showMtvv;
  const bothMs2 = showCont && showMtvv;

  const toggleMetric = (key: MetricKey) => {
    setMetrics((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key); else next.add(key);
      return next;
    });
  };
  const toggleAgg = (key: AggKey) => {
    setAggs((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key); else next.add(key);
      return next;
    });
  };
  const toggleAxis = (key: AxisKey) => {
    setAxes((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key); else next.add(key);
      return next;
    });
  };

  // ---- zoom and pan (matching RidePage.tsx) ----
  const areaRef = useRef<HTMLDivElement>(null);
  const sOfClientX = (clientX: number) => {
    const rect = areaRef.current!.getBoundingClientRect();
    const x = clientX - rect.left - PAD_L;
    const pw = Math.max(rect.width - PAD_L - PAD_R, 100);
    const v = viewRef.current;
    return {x, pw, s: v.s0 + (x / pw) * (v.s1 - v.s0)};
  };

  useEffect(() => {
    const el = areaRef.current!;

    const wheel = (e: WheelEvent) => {
      const {x, pw, s} = sOfClientX(e.clientX);
      if (x < 0 || x > pw) return;
      const v = viewRef.current;
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        setView(zoomDistView(v, Math.exp(e.deltaY * 0.01), s, lengthRef.current));
      } else if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
        e.preventDefault();
        const ds = (e.deltaX / pw) * (v.s1 - v.s0);
        setView(clampDistView({s0: v.s0 + ds, s1: v.s1 + ds}, lengthRef.current));
      }
    };

    let scale0 = 1, view0 = viewRef.current, around = 0;
    const gstart = (e: any) => {
      e.preventDefault();
      scale0 = e.scale;
      view0 = viewRef.current;
      const {x, pw} = sOfClientX(e.clientX ?? 0);
      around = view0.s0 + (Math.max(0, Math.min(pw, x)) / pw) * (view0.s1 - view0.s0);
    };
    const gchange = (e: any) => {
      e.preventDefault();
      setView(zoomDistView(view0, scale0 / e.scale, around, lengthRef.current));
    };

    el.addEventListener("wheel", wheel, {passive: false});
    el.addEventListener("gesturestart", gstart as EventListener);
    el.addEventListener("gesturechange", gchange as EventListener);
    return () => {
      el.removeEventListener("wheel", wheel);
      el.removeEventListener("gesturestart", gstart as EventListener);
      el.removeEventListener("gesturechange", gchange as EventListener);
    };
  }, []);

  const drag = useRef<{x: number; view: DistView} | null>(null);
  const onPointerDown = (e: React.PointerEvent) => {
    if (e.button !== 0) return;
    const {x, pw} = sOfClientX(e.clientX);
    if (x < 0 || x > pw) return;
    drag.current = {x: e.clientX, view};
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
  };
  const onPointerMove = (e: React.PointerEvent) => {
    const {x, pw, s} = sOfClientX(e.clientX);
    setHoverS(x >= 0 && x <= pw ? s : null);
    const d = drag.current;
    if (!d) return;
    const ds = ((d.x - e.clientX) / pw) * (d.view.s1 - d.view.s0);
    setView(clampDistView({s0: d.view.s0 + ds, s1: d.view.s1 + ds}, lengthM));
  };
  const onPointerUp = () => { drag.current = null; };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLElement && ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
      const v = viewRef.current;
      const mid = (v.s0 + v.s1) / 2;
      if (e.key === "+" || e.key === "=") setView(zoomDistView(v, 0.5, mid, lengthRef.current));
      else if (e.key === "-") setView(zoomDistView(v, 2, mid, lengthRef.current));
      else if (e.key === "0") setView({s0: 0, s1: lengthRef.current});
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const ovDrag = useRef(false);
  const jumpOverview = (clientX: number, el: HTMLElement) => {
    const rect = el.getBoundingClientRect();
    const x = clientX - rect.left - PAD_L;
    const pw = Math.max(rect.width - PAD_L - PAD_R, 100);
    const s = (x / pw) * lengthM;
    const span = viewRef.current.s1 - viewRef.current.s0;
    setView(clampDistView({s0: s - span / 2, s1: s + span / 2}, lengthM));
  };

  // ---- Drawing callbacks ----
  const drawOverview = useCallback<Draw>((ctx, w, h) => {
    const pw = Math.max(w - PAD_L - PAD_R, 100);
    const xFull = (s: number) => PAD_L + (s / lengthM) * pw;

    const ovSeries = track.agg.inferred?.xyz ?? track.agg.p50?.xyz ?? [];
    let ovMax = 0.5;
    for (const v of ovSeries) if (v != null && v > ovMax) ovMax = v;
    ctx.save();
    ctx.strokeStyle = cssVar("--faint");
    ctx.lineWidth = 1;
    ctx.beginPath();
    let pen = false;
    for (let k = 0; k < ovSeries.length; k++) {
      const v = ovSeries[k];
      if (v == null) { pen = false; continue; }
      const x = xFull((k + 0.5) * data.bin_m);
      const y = h - 4 - (v / (ovMax * 1.1)) * (h - 10);
      if (!pen) { ctx.moveTo(x, y); pen = true; } else ctx.lineTo(x, y);
    }
    ctx.stroke();

    ctx.strokeStyle = cssVar("--line-strong");
    for (const st of track.stations) {
      const x = Math.round(xFull(st.s_m)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, h - 5);
      ctx.lineTo(x, h);
      ctx.stroke();
    }

    const vx0 = Math.max(PAD_L, xFull(Math.max(view.s0, 0)));
    const vx1 = Math.min(PAD_L + pw, xFull(Math.min(view.s1, lengthM)));
    ctx.fillStyle = cssVar("--accent");
    ctx.globalAlpha = 0.14;
    ctx.fillRect(vx0, 1, Math.max(vx1 - vx0, 2), h - 2);
    ctx.globalAlpha = 0.85;
    ctx.strokeStyle = cssVar("--accent");
    ctx.lineWidth = 1.5;
    ctx.strokeRect(vx0 + 0.5, 1.5, Math.max(vx1 - vx0 - 1, 2), h - 3);

    ctx.globalAlpha = 1;
    ctx.fillStyle = cssVar("--faint");
    ctx.font = `10px ${cssVar("--sans")}`;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText("LINE", PAD_L - 8, h / 2);
    ctx.restore();
  }, [track, lengthM, data.bin_m, view]);

  const drawAxis = useCallback<Draw>((ctx, w, h) => {
    const pw = Math.max(w - PAD_L - PAD_R, 100);
    const xOf = (s: number) => PAD_L + ((s - view.s0) / (view.s1 - view.s0)) * pw;
    const span = view.s1 - view.s0;

    ctx.save();
    ctx.font = `11px ${cssVar("--sans")}`;
    ctx.fillStyle = cssVar("--muted");
    ctx.strokeStyle = cssVar("--line-strong");
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const s of distTicks(view, pw)) {
      const x = Math.round(xOf(s)) + 0.5;
      if (x < PAD_L + 16 || x > PAD_L + pw - 16) continue;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, 4);
      ctx.stroke();
      ctx.fillText(fmtKm(s, span), x, 5);
    }

    ctx.font = `600 10.5px ${cssVar("--mono")}`;
    ctx.fillStyle = cssVar("--text");
    ctx.textBaseline = "bottom";
    let lastRight = -Infinity;
    for (const st of track.stations) {
      if (st.s_m < view.s0 || st.s_m > view.s1) continue;
      const x = xOf(st.s_m);
      const code = stationCode(st.name);
      const tw = ctx.measureText(code).width;
      const left = x - tw / 2;
      if (left < PAD_L || x + tw / 2 > PAD_L + pw) continue;
      if (left >= lastRight + 5) {
        ctx.fillText(code, x, h - 5);
        lastRight = x + tw / 2;
      }
      ctx.strokeStyle = cssVar("--line-strong");
      ctx.beginPath();
      ctx.moveTo(Math.round(x) + 0.5, h - 4);
      ctx.lineTo(Math.round(x) + 0.5, h);
      ctx.stroke();
    }

    if (showLeftAxis) {
      ctx.fillStyle = cssVar("--faint");
      ctx.font = `10px ${cssVar("--sans")}`;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText("m/s²", PAD_L - 8, h - 10);
    }
    if (showPde) {
      ctx.fillStyle = PDE_COLOR;
      ctx.font = `600 10px ${cssVar("--sans")}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText("P_DE %", PAD_L + pw + 6, h - 10);
    }
    ctx.restore();
  }, [track.stations, view, showLeftAxis, showPde]);

  const drawMain = useCallback<Draw>((ctx, w, h) => {
    const pw = Math.max(w - PAD_L - PAD_R, 100);
    const ph = Math.max(h - PAD_T - PAD_B, 40);
    const xOf = (s: number) => PAD_L + ((s - view.s0) / (view.s1 - view.s0)) * pw;
    const yOfMs2 = (v: number) => PAD_T + (1 - v / Y_MAX) * ph;
    const yOfPde = (v: number) => PAD_T + (1 - v / PDE_MAX) * ph;

    ctx.save();
    // Vertical station gridlines
    ctx.strokeStyle = cssVar("--line");
    ctx.lineWidth = 1;
    for (const st of track.stations) {
      if (st.s_m < view.s0 || st.s_m > view.s1) continue;
      const x = Math.round(xOf(st.s_m)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, PAD_T);
      ctx.lineTo(x, PAD_T + ph);
      ctx.stroke();
    }

    // Left Y-axis (m/s^2, locked 0..1)
    if (showLeftAxis) {
      ctx.font = `11px ${cssVar("--mono")}`;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (const yv of Y_TICKS) {
        const y = Math.round(yOfMs2(yv)) + 0.5;
        ctx.strokeStyle = yv === 0 ? cssVar("--line-strong") : cssVar("--line");
        ctx.beginPath();
        ctx.moveTo(PAD_L, y);
        ctx.lineTo(PAD_L + pw, y);
        ctx.stroke();
        ctx.fillStyle = cssVar("--muted");
        ctx.fillText(yv.toFixed(1), PAD_L - 8, y);
      }

      // Subtle EN 12299 preliminary comfort threshold guide lines
      ctx.font = `10px ${cssVar("--sans")}`;
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      for (const g of EN_GUIDES) {
        if (g.v >= Y_MAX) continue;
        const y = Math.round(yOfMs2(g.v)) + 0.5;
        ctx.strokeStyle = cssVar("--faint");
        ctx.globalAlpha = 0.35;
        ctx.setLineDash([3, 4]);
        ctx.beginPath();
        ctx.moveTo(PAD_L, y);
        ctx.lineTo(PAD_L + pw, y);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.globalAlpha = 0.7;
        ctx.fillStyle = cssVar("--faint");
        ctx.fillText(g.label, PAD_L + pw - 4, y - 2);
      }
      ctx.globalAlpha = 1;
    }

    // Right Y-axis (EN 12299 P_DE %, locked 0..20%)
    if (showPde) {
      ctx.font = `11px ${cssVar("--mono")}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      for (const pv of PDE_TICKS) {
        const y = Math.round(yOfPde(pv)) + 0.5;
        if (!showLeftAxis) {
          ctx.strokeStyle = pv === 0 ? cssVar("--line-strong") : cssVar("--line");
          ctx.beginPath();
          ctx.moveTo(PAD_L, y);
          ctx.lineTo(PAD_L + pw, y);
          ctx.stroke();
        } else {
          ctx.strokeStyle = PDE_COLOR;
          ctx.globalAlpha = 0.45;
          ctx.beginPath();
          ctx.moveTo(PAD_L + pw, y);
          ctx.lineTo(PAD_L + pw + 4, y);
          ctx.stroke();
          ctx.globalAlpha = 1;
        }
        ctx.fillStyle = PDE_COLOR;
        ctx.fillText(`${pv}%`, PAD_L + pw + 6, y);
      }
    }

    // 1. Individual selected rides (thinner, behind aggregates)
    for (const r of activeRides) {
      if (showCont) {
        for (const ax of activeAxes) {
          const g = normRides && r.gain?.[ax.key] ? r.gain[ax.key] : 1.0;
          drawBinnedLine(ctx, r[ax.key], r.i0, data.bin_m, view, Y_MAX, pw, ph, ax.color, 1.2, [], 0.55, false, 1 / g);
        }
      }
      if (showMtvv) {
        for (const ax of activeAxes) {
          const c = bothMs2 ? ax.mtvvColor : ax.color;
          const g = normRides && r.mtvv_gain?.[ax.key] ? r.mtvv_gain[ax.key] : 1.0;
          drawBinnedLine(ctx, r[ax.mtvvKey], r.i0, data.bin_m, view, Y_MAX, pw, ph, c, 1.0, [2, 2], 0.5, false, 1 / g);
        }
      }
      if (showPde) {
        drawBinnedLine(ctx, r.pde, r.i0, data.bin_m, view, PDE_MAX, pw, ph, PDE_COLOR, 1.2, [], 0.55, true);
      }
    }

    // 2. Selected aggregates across all rides
    for (const ag of activeAggs) {
      if (showCont) {
        const contAgg = track.agg[ag.key];
        if (contAgg) {
          for (const ax of activeAxes) {
            drawBinnedLine(
              ctx, contAgg[ax.key], 0, data.bin_m, view, Y_MAX, pw, ph,
              ax.color, ag.width, ag.dash, ag.alpha, false, 1.0, !!ag.halo,
            );
          }
        }
      }
      if (showMtvv && track.mtvv_agg) {
        const mtvvAgg = track.mtvv_agg[ag.key];
        if (mtvvAgg) {
          for (const ax of activeAxes) {
            const c = bothMs2 ? ax.mtvvColor : ax.color;
            const lw = bothMs2 ? Math.max(1.2, ag.width - 0.5) : ag.width;
            const dash = bothMs2 && ag.dash.length === 0 ? [3, 2] : ag.dash;
            drawBinnedLine(
              ctx, mtvvAgg[ax.key], 0, data.bin_m, view, Y_MAX, pw, ph,
              c, lw, dash, bothMs2 ? ag.alpha * 0.85 : ag.alpha, false, 1.0, !bothMs2 && !!ag.halo,
            );
          }
        }
      }
      if (showPde && track.pde_agg && ag.key !== "inferred") {
        drawBinnedLine(
          ctx, track.pde_agg[ag.key], 0, data.bin_m, view, PDE_MAX, pw, ph,
          PDE_COLOR, ag.width, ag.dash, ag.alpha, true,
        );
      }
    }

    // Axis frame (left, bottom, and right when P_DE is active)
    ctx.strokeStyle = cssVar("--line-strong");
    ctx.lineWidth = 1;
    ctx.beginPath();
    if (showLeftAxis) {
      ctx.moveTo(PAD_L + 0.5, PAD_T);
      ctx.lineTo(PAD_L + 0.5, PAD_T + ph + 0.5);
    } else {
      ctx.moveTo(PAD_L + 0.5, PAD_T + ph + 0.5);
    }
    ctx.lineTo(PAD_L + pw + 0.5, PAD_T + ph + 0.5);
    ctx.stroke();

    if (showPde) {
      ctx.strokeStyle = PDE_COLOR;
      ctx.globalAlpha = 0.5;
      ctx.beginPath();
      ctx.moveTo(PAD_L + pw + 0.5, PAD_T);
      ctx.lineTo(PAD_L + pw + 0.5, PAD_T + ph + 0.5);
      ctx.stroke();
      ctx.globalAlpha = 1;
    }

    // Hover crosshair
    if (hoverS != null && hoverS >= view.s0 && hoverS <= view.s1) {
      const x = Math.round(xOf(hoverS)) + 0.5;
      ctx.strokeStyle = cssVar("--text");
      ctx.globalAlpha = 0.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(x, PAD_T);
      ctx.lineTo(x, PAD_T + ph);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    }

    ctx.restore();
  }, [track, data.bin_m, view, activeRides, activeAxes, activeAggs, showCont, showMtvv, showPde, showLeftAxis, bothMs2, normRides, hoverS]);

  const hoverInfo = useMemo(() => {
    if (hoverS == null || hoverS < 0 || hoverS >= lengthM) return null;
    const bin = Math.max(0, Math.min(track.n_bins - 1, Math.floor(hoverS / data.bin_m)));
    let nearest = track.stations[0];
    let bestD = Infinity;
    for (const st of track.stations) {
      const d = Math.abs(hoverS - st.s_m);
      if (d < bestD) { bestD = d; nearest = st; }
    }
    const delta = hoverS - nearest.s_m;
    const sign = delta >= 0 ? "+" : "−";
    const loc = `${stationCode(nearest.name)} ${sign}${Math.round(Math.abs(delta))} m`;
    return {bin, s_m: hoverS, loc, n: track.n[bin]};
  }, [hoverS, lengthM, track, data.bin_m]);

  const span = view.s1 - view.s0;
  const hasLeftSeries = showLeftAxis && activeAxes.length > 0 && (activeAggs.length > 0 || activeRides.length > 0);
  const hasPdeSeries = showPde && (activeAggs.some((a) => a.key !== "inferred") || activeRides.length > 0);
  const nothingSelected = !hasLeftSeries && !hasPdeSeries;

  return (
    <>
      <div className="toolbar comfort-toolbar">
        <Segmented
          options={["SB", "NB"] as const}
          value={dir === "sb" ? "SB" : "NB"}
          onChange={(d) => setDir(d === "SB" ? "sb" : "nb")}
        />

        <RidePicker rides={track.rides} selected={selectedIds} onChange={setSelectedIds} />

        {activeRides.length > 0 && (
          <label className="check comfort-check">
            <input type="checkbox" checked={normRides} onChange={(e) => setNormRides(e.target.checked)} />
            ÷ gain
          </label>
        )}

        <div className="comfort-group">
          <span className="comfort-group-label">Metrics</span>
          <label className="check comfort-check">
            <input type="checkbox" checked={metrics.has("continuous")} onChange={() => toggleMetric("continuous")} />
            Continuous (5s)
          </label>
          {track.mtvv_agg && (
            <label className="check comfort-check">
              <input type="checkbox" checked={metrics.has("mtvv")} onChange={() => toggleMetric("mtvv")} />
              MTVV (1s)
            </label>
          )}
          {track.pde_agg && (
            <label className="check comfort-check">
              <input type="checkbox" checked={metrics.has("pde")} onChange={() => toggleMetric("pde")} />
              <span className="comfort-swatch" style={{background: PDE_COLOR}} />
              Discrete (P<sub>DE</sub> %)
            </label>
          )}
        </div>

        <div className="comfort-group">
          <span className="comfort-group-label">Aggregates</span>
          {availableAggs.map((ag) => (
            <label key={ag.key} className="check comfort-check">
              <input type="checkbox" checked={aggs.has(ag.key)} onChange={() => toggleAgg(ag.key)} />
              <span className={`comfort-dash comfort-dash-${ag.key}`} />
              {ag.label}
            </label>
          ))}
        </div>

        <div className="comfort-group">
          <span className="comfort-group-label">Axes</span>
          {AXES.map((ax) => (
            <label key={ax.key} className="check comfort-check">
              <input type="checkbox" checked={axes.has(ax.key)} onChange={() => toggleAxis(ax.key)} />
              <span className="comfort-swatch" style={{background: ax.color}} />
              {ax.label}
            </label>
          ))}
        </div>

        <div className="comfort-zoom">
          <div className="transport">
            <button type="button" onClick={() => setView((v) => zoomDistView(v, 2, (v.s0 + v.s1) / 2, lengthM))}
                    aria-label="Zoom out">−</button>
            <button type="button" onClick={() => setView((v) => zoomDistView(v, 0.5, (v.s0 + v.s1) / 2, lengthM))}
                    aria-label="Zoom in">+</button>
          </div>
          <button type="button" className="picker-reset" onClick={() => setView({s0: 0, s1: lengthM})}>
            Reset
          </button>
          <span className="comfort-span">
            {fmtKm(Math.max(0, view.s0), span)} – {fmtKm(Math.min(lengthM, view.s1), span)}
          </span>
        </div>
      </div>

      <div
        className="comfort-overview"
        onPointerDown={(e) => {
          ovDrag.current = true;
          (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
          jumpOverview(e.clientX, e.currentTarget as HTMLElement);
        }}
        onPointerMove={(e) => {
          if (ovDrag.current) jumpOverview(e.clientX, e.currentTarget as HTMLElement);
        }}
        onPointerUp={() => { ovDrag.current = false; }}
      >
        <Canvas draw={drawOverview} height={36} />
      </div>

      <div
        className="comfort-plot-area"
        ref={areaRef}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerLeave={() => { setHoverS(null); drag.current = null; }}
      >
        <div className="comfort-axis-row">
          <Canvas draw={drawAxis} height={36} />
        </div>
        <div className="comfort-main-wrap">
          <Canvas draw={drawMain} height={plotHeight} />
          {nothingSelected && (
            <div className="comfort-empty-overlay">
              Select at least one metric, axis, and aggregate or ride to plot.
            </div>
          )}
        </div>
      </div>

      <div className="comfort-readout">
        {hoverInfo ? (
          <>
            <div className="comfort-readout-head">
              <strong>{(hoverInfo.s_m / 1000).toFixed(2)} km</strong>
              <span className="comfort-muted">{hoverInfo.loc}</span>
              <span className="comfort-muted">n = {hoverInfo.n} ride{hoverInfo.n === 1 ? "" : "s"}</span>
            </div>
            <div className="comfort-readout-grid">
              {activeAggs.map((ag) => (
                <div key={ag.key} className="comfort-readout-row">
                  <span className="comfort-readout-name">
                    <span className={`comfort-dash comfort-dash-${ag.key}`} /> {ag.label}
                  </span>
                  {showCont && track.agg[ag.key] && activeAxes.map((ax) => {
                    const v = track.agg[ag.key]![ax.key][hoverInfo.bin];
                    return (
                      <span key={`c-${ax.key}`} className="comfort-readout-val">
                        <span className="comfort-swatch" style={{background: ax.color}} />
                        {bothMs2 ? `5s ${ax.short}` : ax.short}: <b>{v != null ? v.toFixed(3) : "—"}</b>
                      </span>
                    );
                  })}
                  {showMtvv && track.mtvv_agg?.[ag.key] && activeAxes.map((ax) => {
                    const v = track.mtvv_agg![ag.key]![ax.key][hoverInfo.bin];
                    return (
                      <span key={`m-${ax.key}`} className="comfort-readout-val">
                        <span className="comfort-swatch" style={{background: bothMs2 ? ax.mtvvColor : ax.color}} />
                        {bothMs2 ? `1s ${ax.short}` : ax.short}: <b>{v != null ? v.toFixed(3) : "—"}</b>
                      </span>
                    );
                  })}
                  {showPde && track.pde_agg && ag.key !== "inferred" && (
                    <span className="comfort-readout-val">
                      <span className="comfort-swatch" style={{background: PDE_COLOR}} />
                      P<sub>DE</sub>: <b>{track.pde_agg[ag.key]?.[hoverInfo.bin] != null ? `${track.pde_agg[ag.key]![hoverInfo.bin]!.toFixed(1)}%` : "—"}</b>
                    </span>
                  )}
                </div>
              ))}
              {activeRides.slice(0, 8).map((r) => (
                <div key={r.id} className="comfort-readout-row">
                  <span className="comfort-readout-name">{formatRideLabel(r)}{normRides ? " (÷g)" : ""}</span>
                  {showCont && activeAxes.map((ax) => {
                    const raw = arrValAt(r[ax.key], r.i0, hoverInfo.bin);
                    const g = normRides && r.gain?.[ax.key] ? r.gain[ax.key] : 1.0;
                    const v = raw != null ? raw / g : null;
                    return (
                      <span key={`c-${ax.key}`} className="comfort-readout-val">
                        <span className="comfort-swatch" style={{background: ax.color}} />
                        {bothMs2 ? `5s ${ax.short}` : ax.short}: <b>{v != null ? v.toFixed(3) : "—"}</b>
                      </span>
                    );
                  })}
                  {showMtvv && activeAxes.map((ax) => {
                    const raw = arrValAt(r[ax.mtvvKey], r.i0, hoverInfo.bin);
                    const g = normRides && r.mtvv_gain?.[ax.key] ? r.mtvv_gain[ax.key] : 1.0;
                    const v = raw != null ? raw / g : null;
                    return (
                      <span key={`m-${ax.key}`} className="comfort-readout-val">
                        <span className="comfort-swatch" style={{background: bothMs2 ? ax.mtvvColor : ax.color}} />
                        {bothMs2 ? `1s ${ax.short}` : ax.short}: <b>{v != null ? v.toFixed(3) : "—"}</b>
                      </span>
                    );
                  })}
                  {showPde && (
                    <span className="comfort-readout-val">
                      <span className="comfort-swatch" style={{background: PDE_COLOR}} />
                      P<sub>DE</sub>: <b>{arrValAt(r.pde, r.i0, hoverInfo.bin) != null ? `${arrValAt(r.pde, r.i0, hoverInfo.bin)!.toFixed(1)}%` : "—"}</b>
                    </span>
                  )}
                </div>
              ))}
              {activeRides.length > 8 && (
                <div className="comfort-muted">…and {activeRides.length - 8} more selected rides</div>
              )}
            </div>
          </>
        ) : (
          <div className="comfort-readout-hint">
            <span>
              Continuous: {data.win_s} s RMS · MTVV: {data.mtvv_win_s ?? 1} s RMS max/bin (W<sub>d</sub> on X/Y, W<sub>b</sub> on Z) · P<sub>DE</sub>: {data.pde_win_s ?? 2} s lateral discrete events (standing, %) · {data.bin_m} m bins, v ≥ {data.min_speed_ms} m/s, fully resting ±{data.resting_pad_s ?? 5} s
            </span>
            <span className="comfort-muted">
              Pinch or ⌘/Ctrl+scroll to zoom · drag or scroll sideways to pan · 0 to reset · hover plot to inspect values
            </span>
          </div>
        )}
      </div>
    </>
  );
}
