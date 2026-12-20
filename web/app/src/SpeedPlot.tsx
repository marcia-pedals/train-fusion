import {useEffect, useRef, useState} from "react";
import type {StopInfo, TrajectoryInfo} from "./api";
import {stopLabel} from "./rides";

export type SpeedUnit = "mph" | "km/h";

const MPH_PER_MPS = 2.23693629;
const KMH_PER_MPS = 3.6;

export interface StopMarker {
  index: number;
  label: string;
  notAStation: boolean;
  muted: boolean;
  atUnixS: number;
  bandStartUnixS: number;
  bandEndUnixS: number;
}

export function convertSpeed(mps: number, unit: SpeedUnit): number {
  return mps * (unit === "mph" ? MPH_PER_MPS : KMH_PER_MPS);
}

/** Converts stops into vertical-line markers on the speed-vs-time axis. */
export function buildStopMarkers(
  stops: StopInfo[],
  stationConfidence: number | null,
  endedUnixS: number | null,
): StopMarker[] {
  const markers: StopMarker[] = [];
  for (let i = 0; i < stops.length; i++) {
    const s = stops[i];
    const start =
      s.first_stationary_unix_s ??
      s.doors_opened_unix_s ??
      s.doors_closed_unix_s ??
      s.last_stationary_unix_s ??
      null;
    if (start === null) continue;
    const end =
      s.last_stationary_unix_s ??
      s.doors_closed_unix_s ??
      (i === stops.length - 1 ? endedUnixS : null) ??
      start;
    const bandStartUnixS = Math.min(start, end ?? start);
    const bandEndUnixS = Math.max(start, end ?? start);
    const {label, muted, notAStation} = stopLabel(s, i + 1, stationConfidence);
    markers.push({
      index: i + 1,
      label,
      notAStation,
      muted,
      atUnixS: (bandStartUnixS + bandEndUnixS) / 2,
      bandStartUnixS,
      bandEndUnixS,
    });
  }
  markers.sort((a, b) => a.atUnixS - b.atUnixS || a.index - b.index);
  return markers;
}

/** Picks nice y-axis ticks starting at 0 for speed values. */
export function niceSpeedAxis(maxSpeed: number, unit: SpeedUnit): {yMax: number; ticks: number[]} {
  const minCeiling = unit === "mph" ? 20 : 30;
  const target = Math.max(maxSpeed * 1.06, minCeiling);
  const steps = [5, 10, 20, 25, 50];
  let step = 50;
  for (const candidate of steps) {
    if (Math.ceil(target / candidate) <= 6) {
      step = candidate;
      break;
    }
  }
  const yMax = Math.max(step, Math.ceil(target / step) * step);
  const ticks: number[] = [];
  for (let v = 0; v <= yMax + 1e-9; v += step) {
    ticks.push(v);
  }
  return {yMax, ticks};
}

/** Picks wall-clock aligned x-axis ticks across [tMin, tMax]. */
export function niceTimeTicks(
  tMin: number,
  tMax: number,
  maxTicks: number,
): {ticks: number[]; showSeconds: boolean} {
  const span = Math.max(tMax - tMin, 1);
  const candidates = [15, 30, 60, 120, 300, 600, 900, 1200, 1800, 3600];
  let step = candidates[candidates.length - 1];
  for (const c of candidates) {
    if (span / c <= Math.max(2, maxTicks)) {
      step = c;
      break;
    }
  }
  const first = Math.ceil(tMin / step) * step;
  const ticks: number[] = [];
  for (let t = first; t <= tMax + 1e-6; t += step) {
    ticks.push(t);
  }
  if (ticks.length === 0) {
    ticks.push(tMin, tMax);
  }
  return {ticks, showSeconds: step < 60};
}

/**
 * Computes non-overlapping horizontal label positions for stop vertical lines.
 * Preserves order, stays within [minX, maxX], and separates neighbors by at least minGap
 * (unless the total width cannot accommodate all labels, in which case they pack evenly).
 */
export function layoutStopLabels(
  xs: number[],
  minX: number,
  maxX: number,
  minGap: number,
): number[] {
  const n = xs.length;
  if (n === 0) return [];
  if (n === 1) return [Math.min(Math.max(xs[0], minX), maxX)];

  const available = Math.max(0, maxX - minX);
  const gap = Math.min(minGap, available / (n - 1));
  const out = xs.map((x) => Math.min(Math.max(x, minX), maxX));

  for (let i = 1; i < n; i++) {
    if (out[i] < out[i - 1] + gap) {
      out[i] = out[i - 1] + gap;
    }
  }
  if (out[n - 1] > maxX) {
    out[n - 1] = maxX;
    for (let i = n - 2; i >= 0; i--) {
      if (out[i] > out[i + 1] - gap) {
        out[i] = out[i + 1] - gap;
      }
    }
  }
  if (out[0] < minX) {
    out[0] = minX;
    for (let i = 1; i < n; i++) {
      if (out[i] < out[i - 1] + gap) {
        out[i] = out[i - 1] + gap;
      }
    }
  }
  return out;
}

function formatAxisTime(unixS: number, showSeconds: boolean): string {
  return new Intl.DateTimeFormat(undefined, {
    hour: "numeric",
    minute: "2-digit",
    ...(showSeconds ? {second: "2-digit"} : {}),
  }).format(new Date(unixS * 1000));
}

interface SpeedPlotProps {
  trajectory: TrajectoryInfo | null;
  stops: StopInfo[];
  stationConfidence: number | null;
  endedUnixS: number | null;
}

export function SpeedPlot({trajectory, stops, stationConfidence, endedUnixS}: SpeedPlotProps) {
  const [unit, setUnit] = useState<SpeedUnit>("mph");
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [width, setWidth] = useState(820);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const update = () => {
      const next = Math.floor(el.clientWidth);
      if (next > 0) setWidth(next);
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const hasTrajectory = trajectory !== null && trajectory.speed_mps.length > 0;

  if (!hasTrajectory) {
    return (
      <section className="detail-section">
        <div className="section-bar">
          <h2>SPEED</h2>
        </div>
        <div className="empty-box">
          <p className="muted">No speed trajectory was recorded for this ride.</p>
        </div>
      </section>
    );
  }

  const speeds = trajectory.speed_mps.map((v) =>
    Number.isFinite(v) ? Math.max(0, convertSpeed(v, unit)) : 0,
  );
  const trStart = trajectory.started_unix_s;
  const trEnd = trStart + Math.max(speeds.length - 1, 0) * trajectory.step_s;
  const markers = buildStopMarkers(stops, stationConfidence, endedUnixS);

  let tMin = trStart;
  let tMax = trEnd;
  for (const m of markers) {
    if (m.bandStartUnixS < tMin) tMin = m.bandStartUnixS;
    if (m.bandEndUnixS > tMax) tMax = m.bandEndUnixS;
  }
  if (tMax <= tMin) tMax = tMin + 60;

  const maxSpeed = speeds.reduce((a, b) => (b > a ? b : a), 0);
  const {yMax, ticks: yTicks} = niceSpeedAxis(maxSpeed, unit);

  const marginLeft = 46;
  const marginRight = markers.length > 0 ? 92 : 18;
  const marginTop = markers.length > 0 ? 106 : 16;
  const marginBottom = 32;
  const plotHeight = 220;
  const svgWidth = Math.max(320, width);
  const plotWidth = Math.max(120, svgWidth - marginLeft - marginRight);
  const svgHeight = marginTop + plotHeight + marginBottom;

  const xOf = (unixS: number) => marginLeft + ((unixS - tMin) / (tMax - tMin)) * plotWidth;
  const yOf = (speed: number) => marginTop + plotHeight - (speed / yMax) * plotHeight;

  const {ticks: xTicks, showSeconds} = niceTimeTicks(
    tMin,
    tMax,
    Math.max(3, Math.min(10, Math.floor(plotWidth / 85))),
  );

  const linePoints: string[] = [];
  for (let i = 0; i < speeds.length; i++) {
    const x = xOf(trStart + i * trajectory.step_s);
    const y = yOf(speeds[i]);
    linePoints.push(`${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`);
  }
  const linePath = linePoints.join(" ");
  const baselineY = marginTop + plotHeight;
  const firstX = xOf(trStart);
  const lastX = xOf(trEnd);
  const areaPath =
    speeds.length > 1
      ? `${linePath} L${lastX.toFixed(1)},${baselineY.toFixed(1)} L${firstX.toFixed(1)},${baselineY.toFixed(1)} Z`
      : "";

  const markerXs = markers.map((m) => xOf(m.atUnixS));
  const labelXs = layoutStopLabels(markerXs, marginLeft, marginLeft + plotWidth, 16);

  return (
    <section className="detail-section">
      <div className="section-bar">
        <h2>SPEED</h2>
        <div className="unit-toggle" role="group" aria-label="Speed units">
          <button
            type="button"
            className={unit === "mph" ? "unit-btn unit-btn-active" : "unit-btn"}
            aria-pressed={unit === "mph"}
            onClick={() => setUnit("mph")}
          >
            mph
          </button>
          <button
            type="button"
            className={unit === "km/h" ? "unit-btn unit-btn-active" : "unit-btn"}
            aria-pressed={unit === "km/h"}
            onClick={() => setUnit("km/h")}
          >
            km/h
          </button>
        </div>
      </div>

      <div className="plot-box" ref={wrapRef}>
        <svg
          className="speed-svg"
          width={svgWidth}
          height={svgHeight}
          viewBox={`0 0 ${svgWidth} ${svgHeight}`}
          role="img"
          aria-label={`Speed versus time in ${unit}, peak ${Math.round(maxSpeed)} ${unit}, with ${markers.length} stop markers`}
        >
          {/* Plot area frame background */}
          <rect
            x={marginLeft}
            y={marginTop}
            width={plotWidth}
            height={plotHeight}
            className="plot-bg"
          />

          {/* Horizontal Y-axis gridlines & labels */}
          {yTicks.map((v) => {
            const y = yOf(v);
            return (
              <g key={v}>
                <line
                  x1={marginLeft}
                  x2={marginLeft + plotWidth}
                  y1={y}
                  y2={y}
                  className={v === 0 ? "plot-axis-line" : "plot-grid-line"}
                />
                <text
                  x={marginLeft - 7}
                  y={y + 3.5}
                  textAnchor="end"
                  className="plot-tick-label"
                >
                  {v}
                </text>
              </g>
            );
          })}

          {/* Y-axis unit label */}
          <text
            x={marginLeft - 7}
            y={marginTop - 10}
            textAnchor="end"
            className="plot-unit-label"
          >
            {unit}
          </text>

          {/* Stop dwell bands & vertical lines */}
          {markers.map((m, idx) => {
            const x = markerXs[idx];
            const bx0 = xOf(m.bandStartUnixS);
            const bx1 = xOf(m.bandEndUnixS);
            const bandW = Math.max(0, bx1 - bx0);
            const lx = labelXs[idx];
            return (
              <g key={m.index}>
                {bandW >= 1 && (
                  <rect
                    x={bx0}
                    y={marginTop}
                    width={bandW}
                    height={plotHeight}
                    className={m.notAStation ? "plot-stop-band-other" : "plot-stop-band"}
                  />
                )}
                <line
                  x1={x}
                  x2={x}
                  y1={marginTop}
                  y2={baselineY}
                  className={m.notAStation ? "plot-stop-line-other" : "plot-stop-line"}
                />
                <line
                  x1={x}
                  x2={lx}
                  y1={marginTop}
                  y2={marginTop - 7}
                  className={m.notAStation ? "plot-stop-leader-other" : "plot-stop-leader"}
                />
                <text
                  x={lx}
                  y={marginTop - 10}
                  transform={`rotate(-45 ${lx.toFixed(1)} ${(marginTop - 10).toFixed(1)})`}
                  textAnchor="start"
                  className={
                    m.notAStation || m.muted
                      ? "plot-stop-label plot-stop-label-muted"
                      : "plot-stop-label"
                  }
                >
                  {m.label}
                </text>
              </g>
            );
          })}

          {/* Speed area and curve */}
          {areaPath && <path d={areaPath} className="plot-area" />}
          {speeds.length > 1 ? (
            <path d={linePath} className="plot-line" />
          ) : (
            <circle cx={firstX} cy={yOf(speeds[0])} r={3} className="plot-dot" />
          )}

          {/* Plot border */}
          <rect
            x={marginLeft}
            y={marginTop}
            width={plotWidth}
            height={plotHeight}
            className="plot-frame"
          />

          {/* X-axis ticks & time labels */}
          {xTicks.map((t) => {
            const x = xOf(t);
            return (
              <g key={t}>
                <line
                  x1={x}
                  x2={x}
                  y1={baselineY}
                  y2={baselineY + 5}
                  className="plot-axis-line"
                />
                <text
                  x={x}
                  y={baselineY + 19}
                  textAnchor="middle"
                  className="plot-tick-label"
                >
                  {formatAxisTime(t, showSeconds)}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </section>
  );
}
