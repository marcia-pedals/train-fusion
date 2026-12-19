// All fitted spectral combs (model/comb_view.py writes <run>/combs.json): audio motor tone,
// resting accelerometer wheel, and held accelerometer wheel. Shows the full ratio spectra,
// detected & chosen peaks, per-band evidence, full LLR lookup tables, isotonic fits, and
// on-line vs detuned prominence distributions. #/combs?run=<name>[&vs=<baseline>].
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

interface CombConfig {
  ratio_range: [number, number];
  ratio_step: number;
  peak_prominence_db: number;
  max_partials: number;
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
}

interface CombsData {
  z_edges: number[];
  v_edges: number[];
  detune: number[];
  min_v: number;
  peak_min_v: number;
  smooth: number;
  llr_clip: [number, number];
  combs: CombEntry[];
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

/** Section 1: Summary table of the selected comb's fitted partials. */
function CombLinesTable({
  comb,
  vEdges,
  vsComb,
  vsName,
  selected,
  onSelect,
}: {
  comb: CombEntry;
  vEdges: number[];
  vsComb: CombEntry | null;
  vsName: string | null;
  selected: number;
  onSelect: (idx: number) => void;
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
            {comb.partials.map((p, i) => {
              const color = SERIES_COLORS[i % SERIES_COLORS.length];
              const flat = p.llr.flat();
              const active = p.band_counts.filter((n) => n >= 30).length;
              const hiVals = p.mean_llr_on.slice(hiIdx).filter((_, k) => p.band_counts[hiIdx + k] >= 30);
              const meanHi = hiVals.length ? hiVals.reduce((a, b) => a + b, 0) / hiVals.length : 0;
              const peakE = Math.max(...p.mean_llr_on);
              return (
                <tr
                  key={i}
                  className={i === selected ? "comb-row-sel" : undefined}
                  onClick={() => onSelect(i)}
                  style={{cursor: "pointer"}}
                >
                  <td className="left">
                    <span className="comb-dot" style={{background: color}} />
                    <strong>{fmtRatio(p.ratio, comb.source)}</strong>
                  </td>
                  <td>{fmtWavelength(p.wavelength_m, comb.source)}</td>
                  <td>{p.n_frames.toLocaleString()}</td>
                  <td>{active} / {p.band_counts.length}</td>
                  <td>{p.height_db.toFixed(2)}</td>
                  <td>{p.prominence_db.toFixed(2)}</td>
                  <td>{Math.min(...flat).toFixed(2)} .. +{Math.max(...flat).toFixed(2)}</td>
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
                {vsComb.partials.map((p) => fmtRatio(p.ratio, vsComb.source)).join(", ")}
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

/** Section 2: Ratio spectrum with detected and selected peaks. */
function RatioSpectrumPlot({
  comb,
  width,
  selected,
  onSelect,
  onReadout,
}: {
  comb: CombEntry;
  width: number;
  selected: number;
  onSelect: (idx: number) => void;
  onReadout: (msg: string) => void;
}) {
  const [cursorR, setCursorR] = useState<number | null>(null);

  const M = {l: 50, r: 24, t: 28, b: 32};
  const height = 265;
  const plotW = width - M.l - M.r;
  const plotH = height - M.t - M.b;

  const [xMin, xMax] = comb.config.ratio_range;

  const {yMin, yMax} = useMemo(() => {
    let mn = 0;
    let mx = 2;
    for (let i = 0; i < comb.ratios_grid.length; i++) {
      const r = comb.ratios_grid[i];
      const v = comb.ratio_spectrum[i];
      if (r >= xMin && r <= xMax && v != null && isFinite(v)) {
        mn = Math.min(mn, v);
        mx = Math.max(mx, v);
      }
    }
    const pad = Math.max((mx - mn) * 0.12, 0.3);
    return {yMin: Math.floor((mn - pad * 0.5) * 2) / 2, yMax: mx + pad};
  }, [comb, xMin, xMax]);

  const x = lin(xMin, xMax, M.l, width - M.r);
  const y = lin(yMin, yMax, height - M.b, M.t);
  const span = xMax - xMin;
  const xStep = span > 20 ? 5 : span > 5 ? 1 : span > 0.6 ? 0.1 : 0.05;
  const yStep = yMax - yMin > 8 ? 2 : 1;

  const markers = useMemo(() => {
    const vis = comb.partials
      .map((p, idx) => ({
        idx,
        r: p.ratio,
        h: p.height_db,
        color: SERIES_COLORS[idx % SERIES_COLORS.length],
        tag: fmtRatio(p.ratio, comb.source),
        px: x(p.ratio),
      }))
      .filter((m) => m.r >= xMin && m.r <= xMax)
      .sort((a, b) => a.px - b.px);
    const lastX = [-1e9, -1e9];
    return vis.map((m) => {
      const rowIdx = m.px - lastX[0] < 54 ? 1 : 0;
      lastX[rowIdx] = m.px;
      return {...m, rowIdx};
    });
  }, [comb, x, xMin, xMax]);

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
          <path d={nullablePath(comb.ratios_grid, comb.ratio_spectrum, x, y, xMin, xMax)} className="comb-rs-main" />

          {unselectedPeaks.map((pk, i) => (
            <circle key={i} cx={x(pk.centroid)} cy={y(pk.height_db)} r={3.5} className="comb-peak-unselected" />
          ))}

          {markers.map((m) => {
            const isSel = m.idx === selected;
            return (
              <g key={m.idx} style={{cursor: "pointer"}} onClick={() => onSelect(m.idx)}>
                <line x1={m.px} x2={m.px} y1={M.t} y2={height - M.b} style={{stroke: m.color}} className={`comb-pk-line${isSel ? " active" : ""}`} />
                <circle cx={m.px} cy={y(m.h)} r={isSel ? 5.5 : 4} style={{fill: m.color}} className="comb-pk-dot" />
              </g>
            );
          })}
        </g>

        {markers.map((m) => {
          const isSel = m.idx === selected;
          return (
            <text
              key={m.idx}
              x={m.px}
              y={11 + m.rowIdx * 12}
              textAnchor="middle"
              style={{fill: m.color, cursor: "pointer", fontWeight: isSel ? 700 : 550}}
              className="comb-pk-label"
              onClick={() => onSelect(m.idx)}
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
        {unselectedPeaks.length > 0 && (
          <span className="key"><span className="comb-hollow-dot" />detected peak below top-{comb.config.max_partials}</span>
        )}
      </div>
    </section>
  );
}

/** Section 3: Expected LLR (information gain) by speed band for every partial. */
function EvidenceBySpeedPlot({
  comb,
  vLabels,
  width,
  selected,
  onSelect,
  selectedBand,
  onBand,
}: {
  comb: CombEntry;
  vLabels: string[];
  width: number;
  selected: number;
  onSelect: (idx: number) => void;
  selectedBand: number;
  onBand: (b: number) => void;
}) {
  const M = {l: 50, r: 120, t: 14, b: 30};
  const height = 215;
  const plotW = width - M.l - M.r;
  const plotH = height - M.t - M.b;
  const nb = vLabels.length;
  const x = (b: number) => M.l + ((b + 0.5) / nb) * plotW;

  const yMax = Math.max(0.15, ...comb.partials.flatMap((p) => p.mean_llr_on)) * 1.15;
  const y = lin(0, yMax, height - M.b, M.t);
  const yStep = yMax > 1.0 ? 0.5 : yMax > 0.4 ? 0.2 : 0.1;

  const endLabels = useMemo(() => {
    const items = comb.partials.map((p, i) => ({
      i,
      y: y(p.mean_llr_on[nb - 1]),
      text: fmtRatio(p.ratio, comb.source),
      color: SERIES_COLORS[i % SERIES_COLORS.length],
    }));
    items.sort((a, b) => a.y - b.y);
    for (let k = 1; k < items.length; k++) {
      items[k] = {...items[k], y: Math.max(items[k].y, items[k - 1].y + 13)};
    }
    return items;
  }, [comb, nb, y]);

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

        {comb.partials.map((p, i) => {
          const color = SERIES_COLORS[i % SERIES_COLORS.length];
          const isSel = i === selected;
          const d = p.mean_llr_on.map((v, b) => `${b ? "L" : "M"}${x(b).toFixed(1)},${y(v).toFixed(1)}`).join("");
          return (
            <g key={i} style={{cursor: "pointer"}} onClick={() => onSelect(i)}>
              <path d={d} style={{stroke: color, strokeWidth: isSel ? 2.8 : 1.6, opacity: isSel ? 1 : 0.72}} className="mean" />
              {p.mean_llr_on.map((v, b) => (
                <circle
                  key={b}
                  cx={x(b)}
                  cy={y(v)}
                  r={isSel ? 3.5 : 2.3}
                  style={{fill: p.band_counts[b] < 30 ? "var(--surface)" : color, stroke: color, strokeWidth: 1.4}}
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
            style={{cursor: "pointer", fontWeight: it.i === selected ? 700 : 450}}
            onClick={() => onSelect(it.i)}
          >
            <tspan style={{fill: it.color}}>■</tspan> {it.text}
          </text>
        ))}
      </svg>
    </section>
  );
}

/** Section 4: Small-multiples overview cards of all LLR lookup tables. */
function LlrHeatmapGrid({
  comb,
  vLabels,
  zLabels,
  clip,
  selected,
  onSelect,
  onBand,
  onReadout,
}: {
  comb: CombEntry;
  vLabels: string[];
  zLabels: string[];
  clip: [number, number];
  selected: number;
  onSelect: (idx: number) => void;
  onBand: (b: number) => void;
  onReadout: (msg: string) => void;
}) {
  return (
    <section className="dyn-section">
      <div className="comb-head">
        <h2>LLR lookup tables — all {comb.partials.length} partials</h2>
        <span className="comb-sub">Speed band × prominence z (dB). Click any card to inspect below</span>
      </div>

      <div className="comb-card-grid">
        {comb.partials.map((p, i) => {
          const color = SERIES_COLORS[i % SERIES_COLORS.length];
          return (
            <div key={i} className={`comb-mini-card${i === selected ? " active" : ""}`} onClick={() => onSelect(i)}>
              <div className="comb-mini-head">
                <span className="comb-dot" style={{background: color}} />
                <strong>{fmtRatio(p.ratio, comb.source)}</strong>
                <span className="comb-muted">({fmtWavelength(p.wavelength_m, comb.source)})</span>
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
                            onSelect(i);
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

/** Section 5: Deep dive for one partial — isotonic LLR fit, p_on vs p_off histograms, and numeric table. */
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
        <span className="comb-sub">{partial.n_frames.toLocaleString()} moving frames</span>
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
  const [selected, setSelected] = useState<number>(0);
  const [band, setBand] = useState<number>(6); // >=30 m/s default
  const [readout, setReadout] = useState<string>("");

  const d = data.status === "ok" && data.value.combs?.length > 0 ? data.value : null;
  const vsData = vsLoad.status === "ok" ? vsLoad.value : null;
  const w = Math.max(660, width - 40);

  const activeComb = useMemo(() => {
    if (!d) return null;
    return d.combs.find((c) => c.key === combKey) ?? d.combs[0];
  }, [d, combKey]);

  const safeSel = activeComb && selected < activeComb.partials.length ? selected : 0;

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
            {d.combs.map((c) => (
              <button
                key={c.key}
                type="button"
                aria-pressed={activeComb?.key === c.key}
                onClick={() => {
                  setCombKey(c.key);
                  setSelected(0);
                }}
              >
                {c.key} ({c.partials.length})
              </button>
            ))}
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

      {d && activeComb && activeComb.partials.length > 0 && (
        <>
          <CombLinesTable
            comb={activeComb}
            vEdges={d.v_edges}
            vsComb={vsComb}
            vsName={vs}
            selected={safeSel}
            onSelect={setSelected}
          />

          <RatioSpectrumPlot
            comb={activeComb}
            width={w}
            selected={safeSel}
            onSelect={setSelected}
            onReadout={setReadout}
          />

          <EvidenceBySpeedPlot
            comb={activeComb}
            vLabels={vLabels}
            width={w}
            selected={safeSel}
            onSelect={setSelected}
            selectedBand={band}
            onBand={setBand}
          />

          <LlrHeatmapGrid
            comb={activeComb}
            vLabels={vLabels}
            zLabels={zLabels}
            clip={d.llr_clip}
            selected={safeSel}
            onSelect={setSelected}
            onBand={setBand}
            onReadout={setReadout}
          />

          {activeComb.partials[safeSel] && (
            <PartialDeepDive
              comb={activeComb}
              partial={activeComb.partials[safeSel]}
              vLabels={vLabels}
              zLabels={zLabels}
              clip={d.llr_clip}
              width={w}
              band={band}
              onBand={setBand}
            />
          )}

          <section className="dyn-section comb-footer">
            <h2>Fit constants ({activeComb.key})</h2>
            <div className="comb-kv">
              <span><strong>ratio_range</strong> {activeComb.config.ratio_range[0]}–{activeComb.config.ratio_range[1]} (step {activeComb.config.ratio_step})</span>
              <span><strong>peak_prominence</strong> {activeComb.config.peak_prominence_db} dB</span>
              <span><strong>max_partials</strong> {activeComb.config.max_partials}</span>
              <span><strong>min_v</strong> {d.min_v} m/s</span>
              <span><strong>peak_min_v</strong> {d.peak_min_v} m/s</span>
              <span><strong>smooth</strong> {d.smooth}</span>
              <span><strong>llr_clip</strong> [{d.llr_clip[0]}, +{d.llr_clip[1]}] nats</span>
              <span><strong>detune</strong> [{d.detune.join(", ")}]</span>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
