import {useEffect, useRef, useState} from "react";
import type {SpeedUnit, StopInfo, TrajectoryInfo} from "./api";
import {stopLabel} from "./rides";

const MPH_PER_MPS = 2.23693629;
const KMH_PER_MPS = 3.6;

export function speedUnitLabel(unit: SpeedUnit): string {
  return unit === "kmh" ? "km/h" : "mph";
}

export interface StopMarker {
  index: number;
  label: string;
  notAStation: boolean;
  muted: boolean;
  doorsOpenedUnixS: number | null;
  doorsClosedUnixS: number | null;
  /** Fallback line time when neither door chime was detected on this stop. */
  fallbackUnixS: number | null;
  labelAnchorUnixS: number;
  bandStartUnixS: number | null;
  bandEndUnixS: number | null;
}

export interface SpeedPoint {
  t: number;
  speed: number;
}

export function convertSpeed(mps: number, unit: SpeedUnit): number {
  return mps * (unit === "mph" ? MPH_PER_MPS : KMH_PER_MPS);
}

/** Earliest detected door-opening or door-closing chime across all stops, or null if none. */
export function firstDoorChimeUnixS(stops: StopInfo[]): number | null {
  let first: number | null = null;
  for (const s of stops) {
    for (const t of [s.doors_opened_unix_s, s.doors_closed_unix_s]) {
      if (t != null && Number.isFinite(t) && (first === null || t < first)) {
        first = t;
      }
    }
  }
  return first;
}

/**
 * Extracts speed samples from `tMin` onward, linearly interpolating the starting value
 * when `tMin` falls between two trajectory samples.
 */
export function sliceTrajectoryFrom(
  trajectory: TrajectoryInfo,
  unit: SpeedUnit,
  tMin: number,
): SpeedPoint[] {
  const speeds = trajectory.speed_mps;
  if (speeds.length === 0) return [];
  const step = trajectory.step_s;
  const start = trajectory.started_unix_s;
  const speedAt = (idx: number) => {
    const v = speeds[idx];
    return Number.isFinite(v) ? Math.max(0, convertSpeed(v, unit)) : 0;
  };

  const points: SpeedPoint[] = [];
  if (tMin <= start) {
    for (let i = 0; i < speeds.length; i++) {
      points.push({t: start + i * step, speed: speedAt(i)});
    }
    return points;
  }

  const lastT = start + (speeds.length - 1) * step;
  if (tMin > lastT) return [];

  const exactIdx = (tMin - start) / step;
  const lo = Math.floor(exactIdx);
  const frac = exactIdx - lo;
  if (frac > 1e-6 && lo + 1 < speeds.length) {
    const v0 = speedAt(lo);
    const v1 = speedAt(lo + 1);
    points.push({t: tMin, speed: v0 + (v1 - v0) * frac});
    for (let i = lo + 1; i < speeds.length; i++) {
      points.push({t: start + i * step, speed: speedAt(i)});
    }
  } else {
    for (let i = Math.min(lo, speeds.length - 1); i < speeds.length; i++) {
      points.push({t: start + i * step, speed: speedAt(i)});
    }
  }
  return points;
}

/**
 * Converts stops into plot markers with vertical lines at doors-opening and doors-closing
 * chimes (falling back to stationary times when no door chimes were heard on a stop).
 */
export function buildStopMarkers(
  stops: StopInfo[],
  stationConfidence: number | null,
  endedUnixS: number | null,
): StopMarker[] {
  const markers: StopMarker[] = [];
  for (let i = 0; i < stops.length; i++) {
    const s = stops[i];
    const opened = s.doors_opened_unix_s ?? null;
    const closed = s.doors_closed_unix_s ?? null;
    const {label, muted, notAStation} = stopLabel(s, i + 1, stationConfidence);

    if (opened !== null || closed !== null) {
      let labelAnchorUnixS: number;
      let bandStartUnixS: number | null = null;
      let bandEndUnixS: number | null = null;
      if (opened !== null && closed !== null) {
        bandStartUnixS = Math.min(opened, closed);
        bandEndUnixS = Math.max(opened, closed);
        labelAnchorUnixS = (bandStartUnixS + bandEndUnixS) / 2;
      } else {
        labelAnchorUnixS = (opened ?? closed)!;
      }
      markers.push({
        index: i + 1,
        label,
        notAStation,
        muted,
        doorsOpenedUnixS: opened,
        doorsClosedUnixS: closed,
        fallbackUnixS: null,
        labelAnchorUnixS,
        bandStartUnixS,
        bandEndUnixS,
      });
      continue;
    }

    const start = s.first_stationary_unix_s ?? s.last_stationary_unix_s ?? null;
    if (start === null) continue;
    const end = s.last_stationary_unix_s ?? (i === stops.length - 1 ? endedUnixS : null) ?? start;
    const bandStartUnixS = Math.min(start, end ?? start);
    const bandEndUnixS = Math.max(start, end ?? start);
    const mid = (bandStartUnixS + bandEndUnixS) / 2;
    markers.push({
      index: i + 1,
      label,
      notAStation,
      muted,
      doorsOpenedUnixS: null,
      doorsClosedUnixS: null,
      fallbackUnixS: mid,
      labelAnchorUnixS: mid,
      bandStartUnixS,
      bandEndUnixS,
    });
  }
  markers.sort((a, b) => a.labelAnchorUnixS - b.labelAnchorUnixS || a.index - b.index);
  return markers;
}

/** Picks nice y-axis ticks starting at 0 for speed values. */
export function niceSpeedAxis(maxSpeed: number, unit: SpeedUnit): {yMax: number; ticks: number[]} {
  const minCeiling = unit === "mph" ? 20 : 30;
  const safeMax = Number.isFinite(maxSpeed) && maxSpeed > 0 ? maxSpeed : 0;
  const target = Math.max(safeMax * 1.06, minCeiling);

  const rawStep = target / 6;
  const magnitude = Math.pow(10, Math.floor(Math.log10(Math.max(rawStep, 1))));
  const mantissa = rawStep / magnitude;
  let nice = 10;
  for (const candidate of [1, 2, 2.5, 5, 10]) {
    if (mantissa <= candidate) {
      nice = candidate;
      break;
    }
  }
  const step = Math.max(5, nice * magnitude);
  const yMax = Math.max(step, Math.ceil(target / step) * step);
  if (!Number.isFinite(step) || !Number.isFinite(yMax) || step <= 0) {
    return {yMax: minCeiling, ticks: [0, minCeiling]};
  }
  const ticks: number[] = [];
  for (let v = 0; v <= yMax + step * 1e-9 && ticks.length < 16; v += step) {
    ticks.push(v);
    if (v + step <= v) break;
  }
  return {yMax, ticks};
}

/** Picks wall-clock aligned x-axis ticks across [tMin, tMax]. */
export function niceTimeTicks(
  tMin: number,
  tMax: number,
  maxTicks: number,
): {ticks: number[]; showSeconds: boolean} {
  if (!Number.isFinite(tMin) || !Number.isFinite(tMax)) {
    return {ticks: [], showSeconds: false};
  }
  const limit = Math.max(2, Math.min(20, Math.floor(maxTicks)));
  const span = Math.max(tMax - tMin, 1);
  const candidates = [15, 30, 60, 120, 300, 600, 900, 1200, 1800, 3600, 7200, 10800, 21600, 43200, 86400];
  let step: number | null = null;
  for (const c of candidates) {
    if (span / c <= limit) {
      step = c;
      break;
    }
  }
  if (step === null) {
    const rawStep = span / limit;
    const days = Math.ceil(rawStep / 86400);
    step = Math.max(rawStep, days * 86400);
  }
  const first = Math.ceil(tMin / step) * step;
  const ticks: number[] = [];
  for (let t = first; t <= tMax + step * 1e-6 && ticks.length < limit + 4; t += step) {
    ticks.push(t);
    if (t + step <= t) break;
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
  const date = new Date(unixS * 1000);
  if (Number.isNaN(date.getTime())) return "—";
  return new Intl.DateTimeFormat(undefined, {
    hour: "numeric",
    minute: "2-digit",
    ...(showSeconds ? {second: "2-digit"} : {}),
  }).format(date);
}

interface SpeedPlotProps {
  trajectory: TrajectoryInfo | null;
  stops: StopInfo[];
  stationConfidence: number | null;
  endedUnixS: number | null;
  speedUnit: SpeedUnit;
}

export function SpeedPlot({
  trajectory,
  stops,
  stationConfidence,
  endedUnixS,
  speedUnit: unit,
}: SpeedPlotProps) {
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
        <p className="muted">No speed trajectory was recorded for this ride.</p>
      </section>
    );
  }

  const trStart = trajectory.started_unix_s;
  const trEnd = trStart + Math.max(trajectory.speed_mps.length - 1, 0) * trajectory.step_s;
  const allMarkers = buildStopMarkers(stops, stationConfidence, endedUnixS);
  const firstChime = firstDoorChimeUnixS(stops);

  let tMin = firstChime ?? trStart;
  let tMax = trEnd;
  for (const m of allMarkers) {
    const times = [
      m.doorsOpenedUnixS,
      m.doorsClosedUnixS,
      m.fallbackUnixS,
      m.bandStartUnixS,
      m.bandEndUnixS,
    ].filter((t): t is number => t !== null);
    for (const t of times) {
      if (firstChime === null && t < tMin) tMin = t;
      if (t > tMax) tMax = t;
    }
  }
  if (tMax <= tMin) tMax = tMin + 60;

  const markers = allMarkers.filter((m) => {
    const latest = Math.max(
      m.doorsOpenedUnixS ?? -Infinity,
      m.doorsClosedUnixS ?? -Infinity,
      m.fallbackUnixS ?? -Infinity,
      m.bandEndUnixS ?? -Infinity,
    );
    return latest >= tMin - 1e-6;
  });

  const points = sliceTrajectoryFrom(trajectory, unit, tMin);
  const maxSpeed = points.reduce((a, p) => (p.speed > a ? p.speed : a), 0);
  const {yMax, ticks: yTicks} = niceSpeedAxis(maxSpeed, unit);

  const marginLeft = 40;
  const marginRight = markers.length > 0 ? 92 : 14;
  const marginTop = markers.length > 0 ? 104 : 18;
  const marginBottom = 28;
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
  for (let i = 0; i < points.length; i++) {
    const x = xOf(points[i].t);
    const y = yOf(points[i].speed);
    linePoints.push(`${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`);
  }
  const linePath = linePoints.join(" ");
  const baselineY = marginTop + plotHeight;
  const areaPath =
    points.length > 1
      ? `${linePath} L${xOf(points[points.length - 1].t).toFixed(1)},${baselineY.toFixed(1)} L${xOf(points[0].t).toFixed(1)},${baselineY.toFixed(1)} Z`
      : "";

  const markerAnchorXs = markers.map((m) => xOf(Math.max(m.labelAnchorUnixS, tMin)));
  const labelXs = layoutStopLabels(markerAnchorXs, marginLeft, marginLeft + plotWidth, 16);

  const hasDoorOpen = markers.some((m) => m.doorsOpenedUnixS !== null && m.doorsOpenedUnixS >= tMin - 1e-6);
  const hasDoorClose = markers.some((m) => m.doorsClosedUnixS !== null && m.doorsClosedUnixS >= tMin - 1e-6);
  const unitLabel = speedUnitLabel(unit);

  return (
    <section className="detail-section">
      {(hasDoorOpen || hasDoorClose) && (
        <div className="plot-toolbar">
          <div className="plot-legend" aria-label="Plot legend">
            {hasDoorOpen && (
              <span className="legend-item">
                <span className="legend-swatch legend-swatch-open" aria-hidden="true" />
                Doors opening
              </span>
            )}
            {hasDoorClose && (
              <span className="legend-item">
                <span className="legend-swatch legend-swatch-close" aria-hidden="true" />
                Doors closing
              </span>
            )}
          </div>
        </div>
      )}

      <div className="plot-wrap" ref={wrapRef}>
        <svg
          className="speed-svg"
          width={svgWidth}
          height={svgHeight}
          viewBox={`0 0 ${svgWidth} ${svgHeight}`}
          role="img"
          aria-label={`Speed versus time in ${unitLabel}, peak ${Math.round(maxSpeed)} ${unitLabel}, with ${markers.length} stop markers`}
        >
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
            {unitLabel}
          </text>

          {/* Stop bands, door-open / door-close vertical lines, and station labels */}
          {markers.map((m, idx) => {
            const anchorX = markerAnchorXs[idx];
            const lx = labelXs[idx];
            const bx0 = m.bandStartUnixS !== null ? xOf(Math.max(m.bandStartUnixS, tMin)) : null;
            const bx1 = m.bandEndUnixS !== null ? xOf(Math.max(m.bandEndUnixS, tMin)) : null;
            const bandW = bx0 !== null && bx1 !== null ? Math.max(0, bx1 - bx0) : 0;
            const openX =
              m.doorsOpenedUnixS !== null && m.doorsOpenedUnixS >= tMin - 1e-6
                ? xOf(m.doorsOpenedUnixS)
                : null;
            const closeX =
              m.doorsClosedUnixS !== null && m.doorsClosedUnixS >= tMin - 1e-6
                ? xOf(m.doorsClosedUnixS)
                : null;
            const fallbackX =
              m.fallbackUnixS !== null && m.fallbackUnixS >= tMin - 1e-6
                ? xOf(m.fallbackUnixS)
                : null;
            const leaderClass =
              openX !== null && closeX === null
                ? "plot-stop-leader-open"
                : closeX !== null && openX === null
                  ? "plot-stop-leader-close"
                  : m.notAStation || m.muted
                    ? "plot-stop-leader-other"
                    : "plot-stop-leader";

            return (
              <g key={m.index}>
                {bx0 !== null && bandW >= 1 && (
                  <rect
                    x={bx0}
                    y={marginTop}
                    width={bandW}
                    height={plotHeight}
                    className={m.notAStation || m.muted ? "plot-stop-band-other" : "plot-stop-band"}
                  />
                )}
                {openX !== null && (
                  <line
                    x1={openX}
                    x2={openX}
                    y1={marginTop}
                    y2={baselineY}
                    className="plot-door-open-line"
                  />
                )}
                {closeX !== null && (
                  <line
                    x1={closeX}
                    x2={closeX}
                    y1={marginTop}
                    y2={baselineY}
                    className="plot-door-close-line"
                  />
                )}
                {fallbackX !== null && (
                  <line
                    x1={fallbackX}
                    x2={fallbackX}
                    y1={marginTop}
                    y2={baselineY}
                    className="plot-stop-line-other"
                  />
                )}
                <line
                  x1={anchorX}
                  x2={lx}
                  y1={marginTop}
                  y2={marginTop - 7}
                  className={leaderClass}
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
          {points.length > 1 ? (
            <path d={linePath} className="plot-line" />
          ) : points.length === 1 ? (
            <circle cx={xOf(points[0].t)} cy={yOf(points[0].speed)} r={3} className="plot-dot" />
          ) : null}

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
