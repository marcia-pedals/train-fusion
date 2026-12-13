// All fitted spectral combs (model/comb_view.py writes <run>/combs.json): audio motor tone,
// resting accelerometer wheel & bogie, and held accelerometer wheel. Shows the full ratio
// spectra, detected & chosen peaks, 2-D joint wheel/wheelbase tables, per-band evidence,
// full LLR lookup tables, isotonic fits, and on-line vs detuned prominence distributions.
// #/combs?run=<name>[&vs=<baseline>]; the newest run by default.
import {useMemo, useState, type MouseEvent} from "react";
import Nav, {WithRuns} from "../components/Nav";
import {loadJson, useLoad} from "../lib/data";
import {useWidth} from "../lib/hooks";
import {runBase, useRunState, type RunMeta} from "../lib/runs";

interface DetectedPeak {
  ratio_peak: number;
  centroid: number;
  height_db: number;
  prominence_db: number;
  selected: boolean;
}

interface CombPartial {
  index: number;
  ratio: number;
  wavelength_m: number;
  height_db: number;
  prominence_db: number;
  n_frames: number;
  band_counts: number[];
  llr: number[][];
  raw_llr: number[][];
  p_on: number[][];
  p_off: number[][];
  mean_llr_on: number[];
  mean_llr_off: number[];
  mean_z_on: (number | null)[];
  mean_z_off: (number | null)[];
}

interface CombJoint {
  index: number;
  r1: number;
  r2: number;
  wavelength1_m: number;
  wavelength2_m: number;
  merged_ratio: number;
  r_2x_ref: number;
  loc_min_v: number;
  height1_db: number;
  height2_db: number;
  prominence_db: number;
  rs_hi: (number | null)[];
  z_edges: number[];
  n_frames: number;
  band_counts: number[];
  llr: number[][][];
  raw_llr: number[][][];
  p_on: number[][][];
  p_off: number[][][];
  mean_llr_on: number[];
  mean_llr_off: number[];
  mean_z1_on: (number | null)[];
  mean_z2_on: (number | null)[];
  mean_z1_off: (number | null)[];
  mean_z2_off: (number | null)[];
}

interface CombConfig {
  ratio_range: [number, number];
  ratio_step: number;
  peak_prominence_db: number;
  max_partials: number;
  joint_wheel_1x: boolean;
}

interface CombEntry {
  key: string;
  title: string;
  source: "audio" | "accel";
  phone: string;
  config: CombConfig;
  n_frames: number;
  n_fast_frames: number;
  ratios_grid: number[];
  ratio_spectrum: (number | null)[];
  detected_peaks: DetectedPeak[];
  partials: CombPartial[];
  joints?: CombJoint[];
}

interface CombsData {
  z_edges: number[];
  z2_edges?: number[];
  v_edges: number[];
  detune: number[];
  min_v: number;
  peak_min_v: number;
  smooth: number;
  smooth_2d?: number;
  llr_clip: [number, number];
  combs: CombEntry[];
}

type SelectedItem = {kind: "partial"; idx: number} | {kind: "joint"; idx: number};

interface UnifiedRow {
  sel: SelectedItem;
  sortRatio: number;
  color: string;
  label: string;
  shortLabel: string;
  wavelength: string;
  combine: string;
  isJoint: boolean;
  nFrames: number;
  bandCounts: number[];
  peakStr: string;
  promDb: number;
  minLlr: number;
  maxLlr: number;
  meanLlrOn: number[];
}

const SERIES_COLORS = [
  "#2f6fdf",
  "#e0782f",
  "#2e9e5b",
  "#c2362b",
  "#8b5cf6",
  "#0891b2",
  "#ca8a04",
  "#db2777",
];

const BAND_COLORS = [
  "#94a3b8",
  "#64748b",
  "#38bdf8",
  "#257de0",
  "#00b894",
  "#f2a600",
  "#ec4647",
];

const lin = (d0: number, d1: number, r0: number, r1: number) =>
  (x: number) => r0 + ((x - d0) / (d1 - d0)) * (r1 - r0);

function ticks(lo: number, hi: number, step: number): number[] {
  const out: number[] = [];
  for (let x = Math.ceil(lo / step) * step; x <= hi + 1e-9; x += step) {
    out.push(+x.toFixed(6));
  }
  return out;
}

function vBandLabels(edges: number[]): string[] {
  const out = [`<${edges[0]}`];
  for (let i = 0; i < edges.length - 1; i++) out.push(`${edges[i]}–${edges[i + 1]}`);
  out.push(`≥${edges[edges.length - 1]}`);
  return out;
}

function zBinLabels(edges: number[]): string[] {
  const out = [`<${edges[0]}`];
  for (let i = 0; i < edges.length - 1; i++) out.push(`${edges[i]}–${edges[i + 1]}`);
  out.push(`≥${edges[edges.length - 1]}`);
  return out;
}

function fmtRatio(r: number, source: "audio" | "accel"): string {
  return source === "audio" ? r.toFixed(2) : r.toFixed(4);
}

function fmtWavelength(wl: number, source: "audio" | "accel"): string {
  return source === "audio" ? `${(wl * 100).toFixed(2)} cm` : `${wl.toFixed(3)} m`;
}

function sameSel(a: SelectedItem, b: SelectedItem): boolean {
  return a.kind === b.kind && a.idx === b.idx;
}

/** Build ordered list of both 1-D partials and 2-D joint pairs for a comb. */
function buildUnifiedRows(comb: CombEntry): UnifiedRow[] {
  const rows: Omit<UnifiedRow, "color">[] = [];
  for (let i = 0; i < comb.partials.length; i++) {
    const p = comb.partials[i];
    const flat = p.llr.flat();
    rows.push({
      sel: {kind: "partial", idx: i},
      sortRatio: p.ratio,
      label: fmtRatio(p.ratio, comb.source),
      shortLabel: fmtRatio(p.ratio, comb.source),
      wavelength: fmtWavelength(p.wavelength_m, comb.source),
      combine: "1-D sum",
      isJoint: false,
      nFrames: p.n_frames,
      bandCounts: p.band_counts,
      peakStr: p.height_db.toFixed(2),
      promDb: p.prominence_db,
      minLlr: Math.min(...flat),
      maxLlr: Math.max(...flat),
      meanLlrOn: p.mean_llr_on,
    });
  }
  const joints = comb.joints ?? [];
  for (let i = 0; i < joints.length; i++) {
    const j = joints[i];
    const flat = j.llr.flat(2);
    const nBins = j.z_edges.length + 1;
    rows.push({
      sel: {kind: "joint", idx: i},
      sortRatio: j.r1,
      label: `${fmtRatio(j.r1, comb.source)} + ${fmtRatio(j.r2, comb.source)}`,
      shortLabel: `${j.r1.toFixed(3)}+${j.r2.toFixed(3)} (2-D)`,
      wavelength: `${j.wavelength1_m.toFixed(3)} / ${j.wavelength2_m.toFixed(3)} m`,
      combine: `joint 2-D (${nBins}×${nBins})`,
      isJoint: true,
      nFrames: j.n_frames,
      bandCounts: j.band_counts,
      peakStr: `${j.height1_db.toFixed(1)} / ${j.height2_db.toFixed(1)}`,
      promDb: j.prominence_db,
      minLlr: Math.min(...flat),
      maxLlr: Math.max(...flat),
      meanLlrOn: j.mean_llr_on,
    });
  }
  rows.sort((a, b) => a.sortRatio - b.sortRatio);
  return rows.map((r, i) => ({...r, color: SERIES_COLORS[i % SERIES_COLORS.length]}));
}

function llrCellBg(v: number, clip: [number, number]): string {
  if (Math.abs(v) < 0.005) return "transparent";
  if (v > 0) {
    const t = Math.min(1, v / Math.max(clip[1], 1));
    return `rgba(218, 86, 36, ${(0.08 + 0.64 * Math.pow(t, 0.78)).toFixed(3)})`;
  }
  const t = Math.min(1, -v / Math.max(-clip[0], 1));
  return `rgba(47, 111, 223, ${(0.08 + 0.52 * Math.pow(t, 0.8)).toFixed(3)})`;
}

function llrCellFg(v: number, clip: [number, number]): string | undefined {
  if (v > clip[1] * 0.55 || v < clip[0] * 0.7) return "#ffffff";
  return undefined;
}

function probCellBg(p: number, maxP: number, accent: boolean): string {
  const t = Math.min(1, p / Math.max(maxP, 1e-4));
  if (t < 0.01) return "transparent";
  return accent
    ? `rgba(47, 111, 223, ${(0.06 + 0.62 * Math.pow(t, 0.7)).toFixed(3)})`
    : `rgba(120, 120, 115, ${(0.06 + 0.55 * Math.pow(t, 0.7)).toFixed(3)})`;
}

function nullablePath(
  xs: number[],
  ys: (number | null)[],
  x: (v: number) => number,
  y: (v: number) => number,
  xMin: number,
  xMax: number,
): string {
  const parts: string[] = [];
  let pen = false;
  for (let i = 0; i < xs.length; i++) {
    const xv = xs[i];
    const yv = ys[i];
    if (xv < xMin || xv > xMax || yv == null || !isFinite(yv)) {
      pen = false;
      continue;
    }
    parts.push(`${pen ? "L" : "M"}${x(xv).toFixed(1)},${y(yv).toFixed(1)}`);
    pen = true;
  }
  return parts.join("");
}

/** Section 1: Summary table of the selected comb's fitted lines (1-D partials + 2-D joint pairs). */
function CombLinesTable({
  comb,
  rows,
  vEdges,
  vsComb,
  vsName,
  selected,
  onSelect,
}: {
  comb: CombEntry;
  rows: UnifiedRow[];
  vEdges: number[];
  vsComb: CombEntry | null;
  vsName: string | null;
  selected: SelectedItem;
  onSelect: (sel: SelectedItem) => void;
}) {
  const hiIdx = vEdges.findIndex((e) => e >= 10) + 1;

  return (
    <section className="dyn-section">
      <div className="comb-head">
        <h2>Fitted lines — {comb.title}</h2>
        <span className="comb-sub">Click any row to focus its LLR table and prominence distributions below</span>
      </div>
      <div className="comb-table-wrap">
        <table className="pair-table comb-summary">
          <thead>
            <tr>
              <th className="left">Ratio (Hz / m·s⁻¹)</th>
              <th>Wavelength (1/r)</th>
              <th className="left">Model</th>
              <th>Frames</th>
              <th>Active bands</th>
              <th>Peak (dB)</th>
              <th>Prom (dB)</th>
              <th>LLR range</th>
              <th>Mean E[LLR] ≥10 m/s</th>
              <th>Peak E[LLR]</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r, ri) => {
              const active = r.bandCounts.filter((n) => n >= 30).length;
              const hiVals = r.meanLlrOn.slice(hiIdx).filter((_, k) => r.bandCounts[hiIdx + k] >= 30);
              const meanHi = hiVals.length ? hiVals.reduce((a, b) => a + b, 0) / hiVals.length : 0;
              const peakE = Math.max(...r.meanLlrOn);
              const isSel = sameSel(r.sel, selected);
              return (
                <tr
                  key={ri}
                  className={isSel ? "comb-row-sel" : undefined}
                  onClick={() => onSelect(r.sel)}
                  style={{cursor: "pointer"}}
                >
                  <td className="left">
                    <span className="comb-dot" style={{background: r.color}} />
                    <strong>{r.label}</strong>
                  </td>
                  <td>{r.wavelength}</td>
                  <td className="left">
                    <span className={`comb-badge${r.isJoint ? " or" : ""}`}>{r.combine}</span>
                  </td>
                  <td>{r.nFrames.toLocaleString()}</td>
                  <td>{active} / {r.bandCounts.length}</td>
                  <td>{r.peakStr}</td>
                  <td>{r.promDb.toFixed(2)}</td>
                  <td>{r.minLlr.toFixed(2)} .. +{r.maxLlr.toFixed(2)}</td>
                  <td><strong>+{meanHi.toFixed(3)}</strong></td>
                  <td>+{peakE.toFixed(3)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {vsName && (
        <div className="comb-vs-box">
          {vsComb ? (
            <>
              <span className="comb-vs-title">Baseline ({vsName}):</span>
              <span className="comb-vs-item">
                {buildUnifiedRows(vsComb).map((r) => r.shortLabel).join(", ")}
              </span>
            </>
          ) : (
            <span className="comb-muted">
              Baseline <code>{vsName}</code> has no <code>combs.json</code> for <code>{comb.key}</code>.
            </span>
          )}
        </div>
      )}
    </section>
  );
}

/** Section 2: Ratio spectrum with detected/selected peaks and optional high-speed curve for 2-D joint pairs. */
function RatioSpectrumPlot({
  comb,
  rows,
  width,
  selected,
  onSelect,
  onReadout,
}: {
  comb: CombEntry;
  rows: UnifiedRow[];
  width: number;
  selected: SelectedItem;
  onSelect: (sel: SelectedItem) => void;
  onReadout: (msg: string) => void;
}) {
  const [zoomJoint, setZoomJoint] = useState(false);
  const [cursorR, setCursorR] = useState<number | null>(null);

  const M = {l: 50, r: 24, t: 28, b: 32};
  const height = 265;
  const plotW = width - M.l - M.r;
  const plotH = height - M.t - M.b;

  const firstJoint = comb.joints?.[0] ?? null;
  const useZoom = firstJoint != null && zoomJoint;
  const xMin = useZoom && firstJoint ? Math.max(comb.config.ratio_range[0], firstJoint.r1 * 0.65) : comb.config.ratio_range[0];
  const xMax = useZoom && firstJoint ? Math.min(comb.config.ratio_range[1], firstJoint.r1 * 1.65) : comb.config.ratio_range[1];

  const {yMin, yMax} = useMemo(() => {
    let mn = 0;
    let mx = 2;
    const scan = (arr: (number | null)[]) => {
      for (let i = 0; i < comb.ratios_grid.length; i++) {
        const r = comb.ratios_grid[i];
        const v = arr[i];
        if (r >= xMin && r <= xMax && v != null && isFinite(v)) {
          mn = Math.min(mn, v);
          mx = Math.max(mx, v);
        }
      }
    };
    scan(comb.ratio_spectrum);
    if (firstJoint) scan(firstJoint.rs_hi);
    const pad = Math.max((mx - mn) * 0.12, 0.3);
    return {yMin: Math.floor((mn - pad * 0.5) * 2) / 2, yMax: mx + pad};
  }, [comb, firstJoint, xMin, xMax]);

  const x = lin(xMin, xMax, M.l, width - M.r);
  const y = lin(yMin, yMax, height - M.b, M.t);
  const span = xMax - xMin;
  const xStep = span > 20 ? 5 : span > 5 ? 1 : span > 0.6 ? 0.1 : 0.05;
  const yStep = yMax - yMin > 8 ? 2 : 1;

  // Build marker list from unified rows (a joint row produces 2 markers linked to the same selection)
  const markers = useMemo(() => {
    const out: {r: number; h: number; color: string; sel: SelectedItem; tag: string}[] = [];
    for (const row of rows) {
      if (row.sel.kind === "partial") {
        const p = comb.partials[row.sel.idx];
        out.push({r: p.ratio, h: p.height_db, color: row.color, sel: row.sel, tag: fmtRatio(p.ratio, comb.source)});
      } else {
        const j = (comb.joints ?? [])[row.sel.idx];
        if (j) {
          out.push({r: j.r1, h: j.height1_db, color: row.color, sel: row.sel, tag: fmtRatio(j.r1, comb.source)});
          out.push({r: j.r2, h: j.height2_db, color: row.color, sel: row.sel, tag: fmtRatio(j.r2, comb.source)});
        }
      }
    }
    const vis = out
      .filter((m) => m.r >= xMin && m.r <= xMax)
      .map((m) => ({...m, px: x(m.r)}))
      .sort((a, b) => a.px - b.px);
    const lastX = [-1e9, -1e9];
    return vis.map((m) => {
      let rowIdx = 0;
      if (m.px - lastX[0] < 54) rowIdx = 1;
      lastX[rowIdx] = m.px;
      return {...m, rowIdx};
    });
  }, [rows, comb, x, xMin, xMax]);

  const move = (e: MouseEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const r = xMin + ((e.clientX - box.left - M.l) / plotW) * (xMax - xMin);
    if (r < xMin || r > xMax) {
      setCursorR(null);
      onReadout("");
      return;
    }
    setCursorR(r);
    const idx = Math.max(0, Math.min(comb.ratios_grid.length - 1, Math.round((r - comb.ratios_grid[0]) / comb.config.ratio_step)));
    const rr = comb.ratios_grid[idx];
    const vAll = comb.ratio_spectrum[idx];
    let msg = `ratio = ${fmtRatio(rr, comb.source)} Hz/(m/s) · λ = ${fmtWavelength(1 / rr, comb.source)}`;
    if (vAll != null) msg += ` · ≥8 m/s = ${vAll.toFixed(2)} dB`;
    if (firstJoint) {
      const vh = firstJoint.rs_hi[idx];
      if (vh != null) msg += ` · ≥${firstJoint.loc_min_v} m/s = ${vh.toFixed(2)} dB`;
    }
    onReadout(msg);
  };

  const unselectedPeaks = comb.detected_peaks.filter((pk) => !pk.selected && pk.centroid >= xMin && pk.centroid <= xMax);

  return (
    <section className="dyn-section">
      <div className="comb-head">
        <h2>Ratio spectrum — {comb.title}</h2>
        <span className="comb-sub">
          Mean line prominence at f = ratio × v ({comb.n_fast_frames.toLocaleString()} frames ≥ 8 m/s;
          prominence ≥ {comb.config.peak_prominence_db} dB, max {comb.config.max_partials} peaks)
        </span>
        {firstJoint && (
          <div className="segmented comb-zoom" role="group" aria-label="Ratio zoom">
            <button type="button" aria-pressed={!zoomJoint} onClick={() => setZoomJoint(false)}>
              Full ({comb.config.ratio_range[0]}–{comb.config.ratio_range[1]})
            </button>
            <button type="button" aria-pressed={zoomJoint} onClick={() => setZoomJoint(true)}>
              Zoom 1× pair
            </button>
          </div>
        )}
      </div>

      <svg
        className="dyn-plot"
        width={width}
        height={height}
        onMouseMove={move}
        onMouseLeave={() => {
          setCursorR(null);
          onReadout("");
        }}
      >
        <clipPath id="comb-rs-clip">
          <rect x={M.l} y={M.t} width={plotW} height={plotH} />
        </clipPath>

        {ticks(yMin, yMax, yStep).map((t) => (
          <g key={t}>
            <line x1={M.l} x2={width - M.r} y1={y(t)} y2={y(t)} className={t === 0 ? "axis0" : "grid"} />
            <text x={M.l - 6} y={y(t)} className="tick" textAnchor="end" dominantBaseline="middle">{t.toFixed(0)}</text>
          </g>
        ))}
        {ticks(xMin, xMax, xStep).map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={M.t} y2={height - M.b} className="grid" />
            <text x={x(t)} y={height - M.b + 14} className="tick" textAnchor="middle">
              {xStep >= 1 ? t.toFixed(0) : t.toFixed(2)}
            </text>
          </g>
        ))}
        <text x={width - M.r} y={height - 3} className="axis-label" textAnchor="end">ratio f / v (Hz per m/s)</text>
        <text x={12} y={M.t + plotH / 2} className="axis-label" textAnchor="middle" transform={`rotate(-90 12 ${M.t + plotH / 2})`}>
          mean prominence (dB)
        </text>

        <g clipPath="url(#comb-rs-clip)">
          {/* High-speed curve used to locate the wheelbase peak without splitting rides */}
          {firstJoint && (
            <>
              <path d={nullablePath(comb.ratios_grid, firstJoint.rs_hi, x, y, xMin, xMax)} className="comb-rs-split wb" />
              {firstJoint.merged_ratio >= xMin && firstJoint.merged_ratio <= xMax && (
                <line x1={x(firstJoint.merged_ratio)} x2={x(firstJoint.merged_ratio)} y1={M.t} y2={height - M.b} className="comb-merged-line" />
              )}
            </>
          )}

          <path d={nullablePath(comb.ratios_grid, comb.ratio_spectrum, x, y, xMin, xMax)} className="comb-rs-main" />

          {unselectedPeaks.map((pk, i) => (
            <circle key={i} cx={x(pk.centroid)} cy={y(pk.height_db)} r={3.5} className="comb-peak-unselected" />
          ))}

          {markers.map((m, i) => {
            const isSel = sameSel(m.sel, selected);
            return (
              <g key={i} style={{cursor: "pointer"}} onClick={() => onSelect(m.sel)}>
                <line x1={m.px} x2={m.px} y1={M.t} y2={height - M.b} style={{stroke: m.color}} className={`comb-pk-line${isSel ? " active" : ""}`} />
                <circle cx={m.px} cy={y(m.h)} r={isSel ? 5.5 : 4} style={{fill: m.color}} className="comb-pk-dot" />
              </g>
            );
          })}
        </g>

        {markers.map((m, i) => {
          const isSel = sameSel(m.sel, selected);
          return (
            <text
              key={i}
              x={m.px}
              y={11 + m.rowIdx * 12}
              textAnchor="middle"
              style={{fill: m.color, cursor: "pointer", fontWeight: isSel ? 700 : 550}}
              className="comb-pk-label"
              onClick={() => onSelect(m.sel)}
            >
              {m.tag}
            </text>
          );
        })}

        {cursorR != null && cursorR >= xMin && cursorR <= xMax && (
          <line x1={x(cursorR)} x2={x(cursorR)} y1={M.t} y2={height - M.b} className="cursor" />
        )}
      </svg>

      <div className="dyn-legend" style={{marginLeft: M.l}}>
        <span className="key"><span className="ln" style={{background: "var(--text)"}} />all {comb.phone} frames ≥ 8 m/s ({comb.n_fast_frames.toLocaleString()} f)</span>
        {firstJoint && (
          <>
            <span className="key">
              <span className="ln" style={{background: "var(--filt)"}} />
              high-speed ≥ {firstJoint.loc_min_v} m/s (locates wheelbase {firstJoint.r2.toFixed(4)} beside r₂ₓ/2 = {firstJoint.r1.toFixed(4)})
            </span>
            <span className="key">
              <span className="comb-dash-muted" />
              merged peak ({firstJoint.merged_ratio.toFixed(4)})
            </span>
          </>
        )}
        {unselectedPeaks.length > 0 && (
          <span className="key"><span className="comb-hollow-dot" />detected peak below top-{comb.config.max_partials}</span>
        )}
      </div>
    </section>
  );
}

/** Section 3: Expected LLR (information gain) by speed band for every line & joint pair. */
function EvidenceBySpeedPlot({
  rows,
  vLabels,
  width,
  selected,
  onSelect,
  selectedBand,
  onBand,
}: {
  rows: UnifiedRow[];
  vLabels: string[];
  width: number;
  selected: SelectedItem;
  onSelect: (sel: SelectedItem) => void;
  selectedBand: number;
  onBand: (b: number) => void;
}) {
  const M = {l: 50, r: 164, t: 14, b: 30};
  const height = 215;
  const plotW = width - M.l - M.r;
  const plotH = height - M.t - M.b;
  const nb = vLabels.length;
  const x = (b: number) => M.l + ((b + 0.5) / nb) * plotW;

  const yMax = Math.max(0.15, ...rows.flatMap((r) => r.meanLlrOn)) * 1.15;
  const y = lin(0, yMax, height - M.b, M.t);
  const yStep = yMax > 1.0 ? 0.5 : yMax > 0.4 ? 0.2 : 0.1;

  const endLabels = useMemo(() => {
    const items = rows.map((r, i) => ({
      i,
      sel: r.sel,
      y: y(r.meanLlrOn[nb - 1]),
      text: r.shortLabel,
      color: r.color,
    }));
    items.sort((a, b) => a.y - b.y);
    for (let k = 1; k < items.length; k++) {
      items[k] = {...items[k], y: Math.max(items[k].y, items[k - 1].y + 13)};
    }
    return items;
  }, [rows, nb, y]);

  return (
    <section className="dyn-section">
      <div className="comb-head">
        <h2>Evidence per speed band (E[LLR | line present], nats/frame)</h2>
        <span className="comb-sub">Click a band column or a line label to focus the deep-dive below</span>
      </div>
      <svg className="dyn-plot" width={width} height={height}>
        <rect x={M.l + (selectedBand / nb) * plotW} y={M.t} width={plotW / nb} height={plotH} className="comb-band-hi" />

        {vLabels.map((lbl, b) => (
          <g key={b} style={{cursor: "pointer"}} onClick={() => onBand(b)}>
            <rect x={M.l + (b / nb) * plotW} y={M.t} width={plotW / nb} height={plotH} fill="transparent" />
            <line x1={x(b)} x2={x(b)} y1={M.t} y2={height - M.b} className="grid" />
            <text x={x(b)} y={height - M.b + 15} className={`tick${b === selectedBand ? " comb-tick-hi" : ""}`} textAnchor="middle">
              {lbl}
            </text>
          </g>
        ))}

        {ticks(0, yMax, yStep).map((t) => (
          <g key={t}>
            <line x1={M.l} x2={width - M.r} y1={y(t)} y2={y(t)} className={t === 0 ? "axis0" : "grid"} />
            <text x={M.l - 6} y={y(t)} className="tick" textAnchor="end" dominantBaseline="middle">
              {t.toFixed(yStep < 0.2 ? 2 : 1)}
            </text>
          </g>
        ))}
        <text x={width - M.r} y={height - 2} className="axis-label" textAnchor="end">speed band (m/s)</text>
        <text x={12} y={M.t + plotH / 2} className="axis-label" textAnchor="middle" transform={`rotate(-90 12 ${M.t + plotH / 2})`}>
          nats / frame
        </text>

        {rows.map((r, i) => {
          const isSel = sameSel(r.sel, selected);
          const d = r.meanLlrOn.map((v, b) => `${b ? "L" : "M"}${x(b).toFixed(1)},${y(v).toFixed(1)}`).join("");
          return (
            <g key={i} style={{cursor: "pointer"}} onClick={() => onSelect(r.sel)}>
              <path d={d} style={{stroke: r.color, strokeWidth: isSel ? 2.8 : 1.6, opacity: isSel ? 1 : 0.72}} className="mean" />
              {r.meanLlrOn.map((v, b) => (
                <circle
                  key={b}
                  cx={x(b)}
                  cy={y(v)}
                  r={isSel ? 3.5 : 2.3}
                  style={{fill: r.bandCounts[b] < 30 ? "var(--surface)" : r.color, stroke: r.color, strokeWidth: 1.4}}
                />
              ))}
            </g>
          );
        })}

        {endLabels.map((it) => (
          <text
            key={it.i}
            x={width - M.r + 8}
            y={it.y}
            className="end-label"
            dominantBaseline="middle"
            style={{cursor: "pointer", fontWeight: sameSel(it.sel, selected) ? 700 : 450}}
            onClick={() => onSelect(it.sel)}
          >
            <tspan style={{fill: it.color}}>■</tspan> {it.text}
          </text>
        ))}
      </svg>
    </section>
  );
}

/** Section 4: Small-multiples overview cards of all LLR lookup tables (1-D partials + 2-D joint preview). */
function LlrHeatmapGrid({
  comb,
  rows,
  vLabels,
  zLabels,
  clip,
  selected,
  band,
  onSelect,
  onBand,
  onReadout,
}: {
  comb: CombEntry;
  rows: UnifiedRow[];
  vLabels: string[];
  zLabels: string[];
  clip: [number, number];
  selected: SelectedItem;
  band: number;
  onSelect: (sel: SelectedItem) => void;
  onBand: (b: number) => void;
  onReadout: (msg: string) => void;
}) {
  return (
    <section className="dyn-section">
      <div className="comb-head">
        <h2>LLR lookup tables — all {rows.length} entries</h2>
        <span className="comb-sub">
          1-D cards: speed band × prominence z (dB). 2-D joint card: z_wheel × z_wb at the selected speed band ({vLabels[band]} m/s). Click any card to inspect below
        </span>
      </div>

      <div className="comb-card-grid">
        {rows.map((row, ri) => {
          const isSel = sameSel(row.sel, selected);
          if (row.sel.kind === "joint") {
            const j = (comb.joints ?? [])[row.sel.idx];
            if (!j) return null;
            const z2Labels = zBinLabels(j.z_edges);
            const low = j.band_counts[band] < 30;
            return (
              <div key={ri} className={`comb-mini-card${isSel ? " active" : ""}`} onClick={() => onSelect(row.sel)}>
                <div className="comb-mini-head">
                  <span className="comb-dot" style={{background: row.color}} />
                  <strong>{row.label}</strong>
                  <span className="comb-badge or">2-D · {vLabels[band]} m/s</span>
                  <span className="comb-mini-n">{j.band_counts[band]} f</span>
                </div>
                <div className="comb-mini-grid" onMouseLeave={() => onReadout("")}>
                  {z2Labels.map((zl1, r1) => (
                    <div
                      key={r1}
                      className={`comb-mini-row comb-mini-2d${low ? " low" : ""}`}
                      style={{gridTemplateColumns: `38px repeat(${z2Labels.length}, 1fr)`}}
                    >
                      <span className="comb-mini-ylbl">{zl1}</span>
                      {j.llr[band][r1].map((val, r2) => (
                        <span
                          key={r2}
                          className="comb-mini-cell"
                          style={{background: low ? "var(--surface-2)" : llrCellBg(val, clip)}}
                          onMouseEnter={() => {
                            const raw = j.raw_llr[band][r1][r2];
                            onReadout(
                              `joint (${j.r1.toFixed(4)}, ${j.r2.toFixed(4)}) · ${vLabels[band]} m/s · ` +
                                `z_w ${zl1}, z_wb ${z2Labels[r2]} dB · LLR = ${val >= 0 ? "+" : ""}${val.toFixed(3)} ` +
                                `(raw ${raw >= 0 ? "+" : ""}${raw.toFixed(2)}) · p_on=${(j.p_on[band][r1][r2] * 100).toFixed(2)}% vs p_off=${(j.p_off[band][r1][r2] * 100).toFixed(2)}%`,
                            );
                          }}
                        />
                      ))}
                    </div>
                  ))}
                  <div className="comb-mini-axis">
                    <span className="comb-mini-ylbl">w \ wb</span>
                    {z2Labels.map((z, k) => <span key={k}>{z}</span>)}
                  </div>
                </div>
              </div>
            );
          }

          const p = comb.partials[row.sel.idx];
          return (
            <div key={ri} className={`comb-mini-card${isSel ? " active" : ""}`} onClick={() => onSelect(row.sel)}>
              <div className="comb-mini-head">
                <span className="comb-dot" style={{background: row.color}} />
                <strong>{row.label}</strong>
                <span className="comb-muted">({row.wavelength})</span>
                <span className="comb-mini-n">{p.n_frames.toLocaleString()} f</span>
              </div>

              <div className="comb-mini-grid" onMouseLeave={() => onReadout("")}>
                {vLabels.map((vl, b) => {
                  const low = p.band_counts[b] < 30;
                  return (
                    <div key={b} className={`comb-mini-row${low ? " low" : ""}`}>
                      <span className="comb-mini-ylbl">{vl}</span>
                      {p.llr[b].map((val, zi) => (
                        <span
                          key={zi}
                          className="comb-mini-cell"
                          style={{background: low ? "var(--surface-2)" : llrCellBg(val, clip)}}
                          onMouseEnter={() => {
                            const raw = p.raw_llr[b][zi];
                            onReadout(
                              `${fmtRatio(p.ratio, comb.source)} · ${vl} m/s · z ${zLabels[zi]} dB · ` +
                                `LLR = ${val >= 0 ? "+" : ""}${val.toFixed(3)} (raw ${raw >= 0 ? "+" : ""}${raw.toFixed(2)}) · ` +
                                `p_on=${(p.p_on[b][zi] * 100).toFixed(1)}% vs p_off=${(p.p_off[b][zi] * 100).toFixed(1)}% · n=${p.band_counts[b]}`,
                            );
                          }}
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelect(row.sel);
                            onBand(b);
                          }}
                        />
                      ))}
                    </div>
                  );
                })}
                <div className="comb-mini-axis">
                  <span className="comb-mini-ylbl" />
                  <span>&lt;0</span>
                  <span>8</span>
                  <span>16</span>
                  <span>≥24 dB</span>
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}

/** Section 5A: Deep dive for a 2-D joint wheel/wheelbase pair across all 7 speed bands. */
function JointDeepDive({
  joint,
  vLabels,
  clip,
  band,
  onBand,
  onReadout,
}: {
  joint: CombJoint;
  vLabels: string[];
  clip: [number, number];
  band: number;
  onBand: (b: number) => void;
  onReadout: (msg: string) => void;
}) {
  const [rightView, setRightView] = useState<"raw" | "p_on" | "p_off">("raw");
  const z2Labels = useMemo(() => zBinLabels(joint.z_edges), [joint.z_edges]);
  const low = joint.band_counts[band] < 30;
  const maxPon = Math.max(...joint.p_on[band].flat(), 1e-4);
  const maxPoff = Math.max(...joint.p_off[band].flat(), 1e-4);

  return (
    <section className="dyn-section">
      <div className="comb-head">
        <h2>
          Joint 2-D table: wheel {joint.r1.toFixed(4)} ({joint.wavelength1_m.toFixed(3)} m) × wheelbase {joint.r2.toFixed(4)} ({joint.wavelength2_m.toFixed(3)} m)
        </h2>
        <span className="comb-sub">
          Fitted on all {joint.n_frames.toLocaleString()} moving frames without splitting rides — diagonal overlap at low speed avoids double-counting; top-right rewards both peaks together at high speed
        </span>
      </div>

      <div className="comb-band-bar">
        <span className="comb-muted">Speed band (m/s):</span>
        <div className="segmented" role="group" aria-label="Speed band">
          {vLabels.map((lbl, b) => (
            <button key={b} type="button" aria-pressed={band === b} onClick={() => onBand(b)}>
              {lbl}
              <span className="comb-pill-n"> ({joint.band_counts[b]})</span>
            </button>
          ))}
        </div>
        <span className="comb-muted">
          E_on = +{joint.mean_llr_on[band].toFixed(3)} · E_off = {joint.mean_llr_off[band].toFixed(3)} nats ·
          mean z_w = {joint.mean_z1_on[band]?.toFixed(1) ?? "—"} dB · mean z_wb = {joint.mean_z2_on[band]?.toFixed(1) ?? "—"} dB
        </span>
      </div>

      {/* All 7 speed bands small-multiples strip */}
      <h3 className="comb-chart-title">Evolution across speed bands (click any band to inspect below)</h3>
      <div className="comb-band-strip">
        {vLabels.map((vl, b) => {
          const bLow = joint.band_counts[b] < 30;
          return (
            <div
              key={b}
              className={`comb-strip-card${b === band ? " active" : ""}${bLow ? " low" : ""}`}
              onClick={() => onBand(b)}
            >
              <div className="comb-strip-head">
                <strong>{vl}</strong>
                <span>+{joint.mean_llr_on[b].toFixed(2)}</span>
              </div>
              <div className="comb-strip-grid" style={{gridTemplateColumns: `repeat(${z2Labels.length}, 1fr)`}}>
                {joint.llr[b].flat().map((v, k) => (
                  <span key={k} className="comb-strip-cell" style={{background: bLow ? "var(--surface-2)" : llrCellBg(v, clip)}} />
                ))}
              </div>
            </div>
          );
        })}
      </div>

      {/* Side-by-side exact 6x6 tables for the selected speed band */}
      <div className="comb-2d-tables">
        <div>
          <h3 className="comb-chart-title">
            Fitted 2-D isotonic LLR (nats) — {vLabels[band]} m/s
            {low && <span className="comb-badge warn">zeroed (&lt; 30 frames)</span>}
          </h3>
          <div className="comb-table-wrap">
            <table className="pair-table comb-num-table" onMouseLeave={() => onReadout("")}>
              <thead>
                <tr>
                  <th className="left">z_wheel \ z_wb (dB)</th>
                  {z2Labels.map((zl, c) => <th key={c}>{zl}</th>)}
                </tr>
              </thead>
              <tbody>
                {z2Labels.map((zl, r) => (
                  <tr key={r} className={low ? "comb-row-low" : undefined}>
                    <td className="left"><strong>{zl}</strong></td>
                    {joint.llr[band][r].map((val, c) => (
                      <td
                        key={c}
                        style={{
                          background: low ? undefined : llrCellBg(val, clip),
                          color: low ? undefined : llrCellFg(val, clip),
                        }}
                        onMouseEnter={() =>
                          onReadout(
                            `${vLabels[band]} m/s · z_wheel ${zl}, z_wb ${z2Labels[c]} dB · ` +
                              `LLR = ${val >= 0 ? "+" : ""}${val.toFixed(3)} · raw = ${joint.raw_llr[band][r][c] >= 0 ? "+" : ""}${joint.raw_llr[band][r][c].toFixed(2)} · ` +
                              `p_on = ${(joint.p_on[band][r][c] * 100).toFixed(2)}% vs p_off = ${(joint.p_off[band][r][c] * 100).toFixed(2)}%`,
                          )
                        }
                      >
                        {val === 0 ? "0" : (val > 0 ? `+${val.toFixed(2)}` : val.toFixed(2))}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div>
          <div className="comb-2d-right-head">
            <h3 className="comb-chart-title">
              {rightView === "raw"
                ? `Raw log(p_on / p_off) — ${vLabels[band]} m/s`
                : rightView === "p_on"
                  ? `On-line joint p_on(z_w, z_wb) (%) — ${vLabels[band]} m/s`
                  : `Detuned null p_off(z_w, z_wb) (%) — ${vLabels[band]} m/s`}
            </h3>
            <div className="segmented" role="group" aria-label="2-D comparison view">
              <button type="button" aria-pressed={rightView === "raw"} onClick={() => setRightView("raw")}>Raw LLR</button>
              <button type="button" aria-pressed={rightView === "p_on"} onClick={() => setRightView("p_on")}>p_on (%)</button>
              <button type="button" aria-pressed={rightView === "p_off"} onClick={() => setRightView("p_off")}>p_off (%)</button>
            </div>
          </div>
          <div className="comb-table-wrap">
            <table className="pair-table comb-num-table">
              <thead>
                <tr>
                  <th className="left">z_wheel \ z_wb (dB)</th>
                  {z2Labels.map((zl, c) => <th key={c}>{zl}</th>)}
                </tr>
              </thead>
              <tbody>
                {z2Labels.map((zl, r) => (
                  <tr key={r}>
                    <td className="left"><strong>{zl}</strong></td>
                    {z2Labels.map((_, c) => {
                      if (rightView === "raw") {
                        const rv = joint.raw_llr[band][r][c];
                        return (
                          <td key={c} style={{background: llrCellBg(rv, clip), color: llrCellFg(rv, clip)}}>
                            {rv >= 0 ? `+${rv.toFixed(2)}` : rv.toFixed(2)}
                          </td>
                        );
                      }
                      const pv = rightView === "p_on" ? joint.p_on[band][r][c] : joint.p_off[band][r][c];
                      const mx = rightView === "p_on" ? maxPon : maxPoff;
                      return (
                        <td key={c} style={{background: probCellBg(pv, mx, rightView === "p_on")}}>
                          {(pv * 100).toFixed(1)}%
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
}

/** Section 5B: Deep dive for a 1-D partial — isotonic LLR fit, p_on vs p_off histograms, and numeric table. */
function PartialDeepDive({
  comb,
  partial,
  vLabels,
  zLabels,
  clip,
  width,
  band,
  onBand,
}: {
  comb: CombEntry;
  partial: CombPartial;
  vLabels: string[];
  zLabels: string[];
  clip: [number, number];
  width: number;
  band: number;
  onBand: (b: number) => void;
}) {
  const [showAllBands, setShowAllBands] = useState(false);

  const twoCol = width >= 980;
  const chartW = twoCol ? Math.floor((width - 20) / 2) : width;
  const chartH = 225;
  const M = {l: 48, r: showAllBands ? 72 : 20, t: 14, b: 30};
  const plotW = chartW - M.l - M.r;
  const plotH = chartH - M.t - M.b;

  const nz = zLabels.length;
  const xZ = (i: number) => M.l + ((i + 0.5) / nz) * plotW;

  const llrVals = showAllBands ? partial.llr.flat() : [...partial.llr[band], ...partial.raw_llr[band]];
  const yMin = Math.min(clip[0] - 0.3, ...llrVals.filter(isFinite));
  const yMax = Math.max(clip[1] + 0.3, ...llrVals.filter(isFinite));
  const yLlr = lin(Math.max(yMin, -4.5), Math.min(yMax, 6.5), chartH - M.b, M.t);

  const M2 = {l: 48, r: 16, t: 14, b: 30};
  const plotW2 = chartW - M2.l - M2.r;
  const plotH2 = chartH - M2.t - M2.b;
  const xB = (i: number) => M2.l + ((i + 0.5) / nz) * plotW2;
  const pMax = Math.max(0.15, ...partial.p_on[band], ...partial.p_off[band]) * 1.15;
  const yP = lin(0, pMax, chartH - M2.b, M2.t);
  const barW = Math.max(3, (plotW2 / nz) * 0.4);

  const bandLow = partial.band_counts[band] < 30;
  const zOn = partial.mean_z_on[band];
  const zOff = partial.mean_z_off[band];

  return (
    <section className="dyn-section">
      <div className="comb-head">
        <h2>
          Partial detail: {fmtRatio(partial.ratio, comb.source)} Hz/(m/s) ({fmtWavelength(partial.wavelength_m, comb.source)})
        </h2>
        <span className="comb-sub">
          1-D standalone partial · {partial.n_frames.toLocaleString()} moving frames
        </span>
      </div>

      <div className="comb-band-bar">
        <span className="comb-muted">Speed band (m/s):</span>
        <div className="segmented" role="group" aria-label="Speed band">
          {vLabels.map((lbl, b) => (
            <button key={b} type="button" aria-pressed={band === b} onClick={() => onBand(b)}>
              {lbl}
              <span className="comb-pill-n"> ({partial.band_counts[b]})</span>
            </button>
          ))}
        </div>
        <label className="check">
          <input type="checkbox" checked={showAllBands} onChange={(e) => setShowAllBands(e.target.checked)} />
          Show all 7 speed bands on LLR plot
        </label>
      </div>

      <div className="comb-deep-grid" style={{gridTemplateColumns: twoCol ? "1fr 1fr" : "1fr"}}>
        <div>
          <h3 className="comb-chart-title">
            {showAllBands ? "Fitted LLR across all speed bands" : `Raw vs isotonic LLR — ${vLabels[band]} m/s`}
            {!showAllBands && bandLow && <span className="comb-badge warn">zeroed (&lt; 30 frames)</span>}
          </h3>
          <svg className="dyn-plot" width={chartW} height={chartH}>
            {[-4, -2, 0, 2, 4, 5].filter((t) => t >= Math.max(yMin, -4.5) && t <= Math.min(yMax, 6.5)).map((t) => (
              <g key={t}>
                <line
                  x1={M.l}
                  x2={chartW - M.r}
                  y1={yLlr(t)}
                  y2={yLlr(t)}
                  className={t === 0 ? "axis0" : t === clip[0] || t === clip[1] ? "comb-clip-rail" : "grid"}
                />
                <text x={M.l - 6} y={yLlr(t)} className="tick" textAnchor="end" dominantBaseline="middle">
                  {t > 0 ? `+${t}` : `${t}`}
                </text>
              </g>
            ))}
            {zLabels.map((zl, i) =>
              i % 2 === 0 ? (
                <text key={i} x={xZ(i)} y={chartH - M.b + 14} className="tick" textAnchor="middle">
                  {zl.replace("–", "-")}
                </text>
              ) : null,
            )}
            <text x={chartW - M.r} y={chartH - 2} className="axis-label" textAnchor="end">prominence z (dB)</text>
            <text x={12} y={M.t + plotH / 2} className="axis-label" textAnchor="middle" transform={`rotate(-90 12 ${M.t + plotH / 2})`}>
              LLR (nats)
            </text>

            {showAllBands ? (
              <>
                {partial.llr.map((row, b) => {
                  const col = BAND_COLORS[b % BAND_COLORS.length];
                  const d = row.map((v, i) => `${i ? "L" : "M"}${xZ(i).toFixed(1)},${yLlr(v).toFixed(1)}`).join("");
                  return (
                    <g key={b}>
                      <path d={d} className="mean" style={{stroke: col, strokeWidth: b === band ? 2.6 : 1.5, opacity: partial.band_counts[b] < 30 ? 0.3 : 0.9}} />
                      <text x={chartW - M.r + 6} y={yLlr(row[nz - 1])} className="end-label" dominantBaseline="middle">
                        <tspan style={{fill: col}}>■</tspan> {vLabels[b]}
                      </text>
                    </g>
                  );
                })}
              </>
            ) : (
              <>
                <path
                  d={partial.raw_llr[band]
                    .map((v, i) => `${i ? "L" : "M"}${xZ(i).toFixed(1)},${yLlr(Math.max(-4.5, Math.min(6.5, v))).toFixed(1)}`)
                    .join("")}
                  className="comb-raw-llr"
                />
                {partial.raw_llr[band].map((v, i) => (
                  <circle key={i} cx={xZ(i)} cy={yLlr(Math.max(-4.5, Math.min(6.5, v)))} r={2.4} className="comb-raw-dot" />
                ))}
                <path
                  d={partial.llr[band].map((v, i) => `${i ? "L" : "M"}${xZ(i).toFixed(1)},${yLlr(v).toFixed(1)}`).join("")}
                  className="mean"
                  style={{stroke: "var(--accent)", strokeWidth: 2.5}}
                />
                {partial.llr[band].map((v, i) => (
                  <circle key={i} cx={xZ(i)} cy={yLlr(v)} r={3} style={{fill: "var(--accent)"}} />
                ))}
              </>
            )}
          </svg>
          {!showAllBands && (
            <div className="dyn-legend" style={{marginLeft: M.l}}>
              <span className="key"><span className="ln" style={{background: "var(--accent)"}} />fitted isotonic + shifted LLR</span>
              <span className="key"><span className="comb-dash-muted" />raw log(p_on / p_off)</span>
              <span className="key"><span className="comb-clip-swatch" />clip [{clip[0]}, +{clip[1]}]</span>
            </div>
          )}
        </div>

        <div>
          <h3 className="comb-chart-title">
            On-line vs detuned prominence — {vLabels[band]} m/s
            <span className="comb-muted" style={{fontWeight: 400}}>
              {" "}
              (n = {partial.band_counts[band].toLocaleString()}, mean z: {zOn != null ? `${zOn.toFixed(1)}` : "—"} vs {zOff != null ? `${zOff.toFixed(1)}` : "—"} dB,
              E_on = +{partial.mean_llr_on[band].toFixed(3)}, E_off = {partial.mean_llr_off[band].toFixed(3)} nats)
            </span>
          </h3>
          <svg className="dyn-plot" width={chartW} height={chartH}>
            {ticks(0, pMax, pMax > 0.4 ? 0.1 : 0.05).map((t) => (
              <g key={t}>
                <line x1={M2.l} x2={chartW - M2.r} y1={yP(t)} y2={yP(t)} className={t === 0 ? "axis0" : "grid"} />
                <text x={M2.l - 6} y={yP(t)} className="tick" textAnchor="end" dominantBaseline="middle">
                  {(t * 100).toFixed(0)}%
                </text>
              </g>
            ))}
            {zLabels.map((zl, i) =>
              i % 2 === 0 ? (
                <text key={i} x={xB(i)} y={chartH - M2.b + 14} className="tick" textAnchor="middle">
                  {zl.replace("–", "-")}
                </text>
              ) : null,
            )}
            <text x={chartW - M2.r} y={chartH - 2} className="axis-label" textAnchor="end">prominence z (dB)</text>
            <text x={12} y={M2.t + plotH2 / 2} className="axis-label" textAnchor="middle" transform={`rotate(-90 12 ${M2.t + plotH2 / 2})`}>
              share of frames
            </text>

            {partial.p_off[band].map((pOff, i) => {
              const pOn = partial.p_on[band][i];
              const cx = xB(i);
              const hOff = yP(0) - yP(pOff);
              const hOn = yP(0) - yP(pOn);
              return (
                <g key={i}>
                  <rect x={cx - barW} y={yP(pOff)} width={barW} height={Math.max(0, hOff)} className="comb-bar-off" />
                  <rect x={cx} y={yP(pOn)} width={barW} height={Math.max(0, hOn)} className="comb-bar-on" />
                </g>
              );
            })}
          </svg>
          <div className="dyn-legend" style={{marginLeft: M2.l}}>
            <span className="key"><span className="sq" style={{background: "var(--accent)"}} />on-line p_on(z) at f = r·v</span>
            <span className="key"><span className="sq" style={{background: "var(--faint)"}} />detuned p_off(z) at r·v·DETUNE</span>
          </div>
        </div>
      </div>

      <h3 className="comb-chart-title" style={{marginTop: 14}}>Exact LLR table (nats) — click a speed band row to switch above</h3>
      <div className="comb-table-wrap">
        <table className="pair-table comb-num-table">
          <thead>
            <tr>
              <th className="left">v (m/s)</th>
              {zLabels.map((zl, i) => <th key={i}>{zl}</th>)}
              <th>n</th>
              <th>E_on</th>
              <th>E_off</th>
            </tr>
          </thead>
          <tbody>
            {vLabels.map((vl, b) => {
              const low = partial.band_counts[b] < 30;
              return (
                <tr
                  key={b}
                  className={`${b === band ? "comb-row-sel" : ""}${low ? " comb-row-low" : ""}`}
                  onClick={() => onBand(b)}
                  style={{cursor: "pointer"}}
                >
                  <td className="left"><strong>{vl}</strong></td>
                  {partial.llr[b].map((val, zi) => (
                    <td
                      key={zi}
                      style={{
                        background: low ? undefined : llrCellBg(val, clip),
                        color: low ? undefined : llrCellFg(val, clip),
                      }}
                    >
                      {val === 0 ? "0" : (val > 0 ? `+${val.toFixed(2)}` : val.toFixed(2))}
                    </td>
                  ))}
                  <td>{partial.band_counts[b]}</td>
                  <td>+{partial.mean_llr_on[b].toFixed(3)}</td>
                  <td>{partial.mean_llr_off[b].toFixed(3)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export default function CombsPage() {
  return <WithRuns>{(runs) => <Combs runs={runs} />}</WithRuns>;
}

function Combs({runs}: {runs: RunMeta[]}) {
  const {run, setRun, vs, setVs} = useRunState(runs, "combs");
  const data = useLoad(() => loadJson<CombsData>(`${runBase(run)}/combs.json`), [run]);
  const vsLoad = useLoad(
    () => (vs ? loadJson<CombsData>(`${runBase(vs)}/combs.json`) : Promise.resolve(null)),
    [vs],
  );
  const [ref, width] = useWidth<HTMLDivElement>();

  const [combKey, setCombKey] = useState<string>("wheel/resting");
  const [selected, setSelected] = useState<SelectedItem>({kind: "joint", idx: 0});
  const [band, setBand] = useState<number>(6); // >=30 m/s default
  const [readout, setReadout] = useState<string>("");

  const d = data.status === "ok" && data.value.combs?.length > 0 ? data.value : null;
  const vsData = vsLoad.status === "ok" ? vsLoad.value : null;
  const w = Math.max(660, width - 40);

  const activeComb = useMemo(() => {
    if (!d) return null;
    return d.combs.find((c) => c.key === combKey) ?? d.combs[0];
  }, [d, combKey]);

  const rows = useMemo(() => (activeComb ? buildUnifiedRows(activeComb) : []), [activeComb]);

  const safeSel: SelectedItem = useMemo(() => {
    if (!activeComb) return {kind: "partial", idx: 0};
    if (selected.kind === "joint" && (activeComb.joints?.length ?? 0) > selected.idx) return selected;
    if (selected.kind === "partial" && activeComb.partials.length > selected.idx) return selected;
    if ((activeComb.joints?.length ?? 0) > 0) return {kind: "joint", idx: 0};
    return {kind: "partial", idx: 0};
  }, [activeComb, selected]);

  const vLabels = useMemo(() => (d ? vBandLabels(d.v_edges) : []), [d]);
  const zLabels = useMemo(() => (d ? zBinLabels(d.z_edges) : []), [d]);
  const vsComb = useMemo(
    () => (vsData && activeComb ? vsData.combs.find((c) => c.key === activeComb.key) ?? null : null),
    [vsData, activeComb],
  );

  return (
    <div className="comb-page has-nav" ref={ref}>
      <Nav current="combs" runs={runs} run={run} onRun={setRun} vs={vs} onVs={setVs} />

      <div className="toolbar">
        {d && (
          <div className="segmented" role="group" aria-label="Comb">
            {d.combs.map((c) => {
              const nEntries = c.partials.length + (c.joints?.length ?? 0);
              return (
                <button
                  key={c.key}
                  type="button"
                  aria-pressed={activeComb?.key === c.key}
                  onClick={() => {
                    setCombKey(c.key);
                    setSelected((c.joints?.length ?? 0) > 0 ? {kind: "joint", idx: 0} : {kind: "partial", idx: 0});
                  }}
                >
                  {c.key} ({nEntries})
                </button>
              );
            })}
          </div>
        )}
        <span className="count comb-readout">
          {readout || (activeComb ? `${activeComb.title} · ${activeComb.n_frames.toLocaleString()} moving frames` : "")}
        </span>
      </div>

      {data.status === "loading" && <p className="status">Loading…</p>}
      {(data.status === "error" || (data.status === "ok" && !d)) && (
        <div className="status error">
          <p>This run has no <code>combs.json</code> yet. Run <code>python -m model.comb_view {run}</code> in <code>phone-sensor-fusion/</code> (or rerun the pipeline).</p>
          {data.status === "error" && <pre>{data.error}</pre>}
        </div>
      )}

      {d && activeComb && rows.length > 0 && (
        <>
          <CombLinesTable
            comb={activeComb}
            rows={rows}
            vEdges={d.v_edges}
            vsComb={vsComb}
            vsName={vs}
            selected={safeSel}
            onSelect={setSelected}
          />

          <RatioSpectrumPlot
            comb={activeComb}
            rows={rows}
            width={w}
            selected={safeSel}
            onSelect={setSelected}
            onReadout={setReadout}
          />

          <EvidenceBySpeedPlot
            rows={rows}
            vLabels={vLabels}
            width={w}
            selected={safeSel}
            onSelect={setSelected}
            selectedBand={band}
            onBand={setBand}
          />

          <LlrHeatmapGrid
            comb={activeComb}
            rows={rows}
            vLabels={vLabels}
            zLabels={zLabels}
            clip={d.llr_clip}
            selected={safeSel}
            band={band}
            onSelect={setSelected}
            onBand={setBand}
            onReadout={setReadout}
          />

          {safeSel.kind === "joint" && activeComb.joints?.[safeSel.idx] ? (
            <JointDeepDive
              joint={activeComb.joints[safeSel.idx]}
              vLabels={vLabels}
              clip={d.llr_clip}
              band={band}
              onBand={setBand}
              onReadout={setReadout}
            />
          ) : (
            activeComb.partials[safeSel.idx] && (
              <PartialDeepDive
                comb={activeComb}
                partial={activeComb.partials[safeSel.idx]}
                vLabels={vLabels}
                zLabels={zLabels}
                clip={d.llr_clip}
                width={w}
                band={band}
                onBand={setBand}
              />
            )
          )}

          <section className="dyn-section comb-footer">
            <h2>Fit constants ({activeComb.key})</h2>
            <div className="comb-kv">
              <span><strong>ratio_range</strong> {activeComb.config.ratio_range[0]}–{activeComb.config.ratio_range[1]} (step {activeComb.config.ratio_step})</span>
              <span><strong>peak_prominence</strong> {activeComb.config.peak_prominence_db} dB</span>
              <span><strong>max_partials</strong> {activeComb.config.max_partials}</span>
              <span><strong>joint_wheel_1x</strong> {String(activeComb.config.joint_wheel_1x)}</span>
              <span><strong>min_v</strong> {d.min_v} m/s</span>
              <span><strong>peak_min_v</strong> {d.peak_min_v} m/s</span>
              <span><strong>smooth</strong> {d.smooth} (1-D){d.smooth_2d != null ? ` / ${d.smooth_2d} (2-D)` : ""}</span>
              <span><strong>llr_clip</strong> [{d.llr_clip[0]}, +{d.llr_clip[1]}] nats</span>
              <span><strong>detune</strong> [{d.detune.join(", ")}]</span>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
