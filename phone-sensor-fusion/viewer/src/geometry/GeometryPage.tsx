// Spatial-lag transforms (whitened autocorrelation & spatial cepstrum) of resting vertical
// acceleration resampled onto track distance s = integral(v dt), aligned 1:1 with a scale
// side-view diagram of a Caltrain Stadler KISS car.
// Data comes from exploration/spatial_geometry.py -> data/phone-sensor-fusion/exploration/spatial_geometry.json.
import {useLayoutEffect, useMemo, useRef, useState, type MouseEvent} from "react";
import Nav, {WithRuns} from "../components/Nav";
import {loadJson, useLoad} from "../lib/data";
import {useWidth} from "../lib/hooks";
import {useRunState, type RunMeta} from "../lib/runs";

interface RideSpatial {
  id: string;
  label: string;
  car: string;
  pos: string;
  dir: string;
  n_blocks: number;
  cep: number[];
  ac: number[];
}

interface SpatialGeometry {
  ds_m: number;
  block_m: number;
  k_band: [number, number];
  n_blocks: number;
  lags_m: number[];
  cep_mean: number[];
  ac_mean: number[];
  k_axis: number[];
  p_db_mean: number[];
  speed_edges: number[];
  speed_counts: number[];
  speed_cep: number[][];
  speed_ac: number[][];
  freq_bands: [number, number][];
  freq_ac: number[][];
  rides: RideSpatial[];
}

type Transform = "ac" | "cep";
type RangeKey = "full" | "bogie" | "body";
type OverlayKind = "speed" | "freq" | "rides";
type GainKey = "1" | "4" | "10";

const RANGES: Record<RangeKey, {label: string; min: number; max: number; tick: number}> = {
  full: {label: "Full car (0–30 m)", min: 0.35, max: 30, tick: 2},
  bogie: {label: "Bogie & wheel (0–7 m)", min: 0.35, max: 7, tick: 0.5},
  body: {label: "Bogie spacing & car (12–30 m)", min: 12, max: 30, tick: 2},
};

const M = {l: 122, r: 24, t: 24, b: 28};

const lin = (d0: number, d1: number, r0: number, r1: number) =>
  (x: number) => r0 + ((x - d0) / (d1 - d0)) * (r1 - r0);

function ticks(lo: number, hi: number, step: number): number[] {
  const out: number[] = [];
  for (let x = Math.ceil(lo / step) * step; x <= hi + 1e-9; x += step) {
    out.push(+x.toFixed(6));
  }
  return out;
}

function isDarkMode(): boolean {
  return typeof window !== "undefined" && window.matchMedia?.("(prefers-color-scheme: dark)").matches;
}

/** Diverging blue (negative) -> neutral surface (0) -> amber -> crimson (positive). */
function divergingRgb(val: number, scale: number, gain: number, dark: boolean): [number, number, number] {
  const u = Math.tanh((val / Math.max(scale, 1e-6)) * gain);
  const bg: [number, number, number] = dark ? [27, 27, 27] : [252, 251, 249];
  if (u >= 0) {
    // 0 -> 0.45 warm amber, 0.45 -> 1.0 deep crimson-orange
    const mid: [number, number, number] = dark ? [228, 152, 46] : [245, 178, 66];
    const hi: [number, number, number] = dark ? [255, 86, 54] : [198, 42, 24];
    if (u < 0.45) {
      const t = u / 0.45;
      return [
        Math.round(bg[0] + (mid[0] - bg[0]) * t),
        Math.round(bg[1] + (mid[1] - bg[1]) * t),
        Math.round(bg[2] + (mid[2] - bg[2]) * t),
      ];
    }
    const t = (u - 0.45) / 0.55;
    return [
      Math.round(mid[0] + (hi[0] - mid[0]) * t),
      Math.round(mid[1] + (hi[1] - mid[1]) * t),
      Math.round(mid[2] + (hi[2] - mid[2]) * t),
    ];
  } else {
    const t = -u;
    const lo: [number, number, number] = dark ? [72, 146, 240] : [35, 92, 168];
    return [
      Math.round(bg[0] + (lo[0] - bg[0]) * t),
      Math.round(bg[1] + (lo[1] - bg[1]) * t),
      Math.round(bg[2] + (lo[2] - bg[2]) * t),
    ];
  }
}

/** Robust positive scale (98th percentile of |v| inside [sMin, sMax]) for heatmap normalization. */
function matrixScale(rows: number[][], lags: number[], sMin: number, sMax: number): number {
  const vals: number[] = [];
  for (let r = 0; r < rows.length; r++) {
    const row = rows[r];
    for (let c = 0; c < row.length; c++) {
      const s = lags[c];
      if (s >= sMin && s <= sMax) vals.push(Math.abs(row[c]));
    }
  }
  if (!vals.length) return 1;
  vals.sort((a, b) => a - b);
  return Math.max(vals[Math.floor(vals.length * 0.985)] ?? 1e-4, 1e-4);
}

interface Guide {
  s: number;
  label: string;
  kind: "axle" | "pair" | "wheel" | "tie";
}

function buildGuides(
  wb: number,
  bogieSep: number,
  carLen: number,
  wheelDiam: number,
  showAxles: boolean,
  showWheels: boolean,
  showTies: boolean,
): Guide[] {
  const out: Guide[] = [];
  if (showTies) {
    out.push({s: 0.61, label: "tie 0.61 m", kind: "tie"});
  }
  if (showAxles) {
    out.push({s: wb, label: `wheelbase ${wb.toFixed(2)} m`, kind: "axle"});
    const acrossInner = carLen - bogieSep - wb;
    const acrossPivot = carLen - bogieSep;
    if (acrossInner > 0.5) out.push({s: acrossInner, label: `coupler inner ${acrossInner.toFixed(2)} m`, kind: "pair"});
    if (acrossPivot > 0.5) out.push({s: acrossPivot, label: `coupler bogies ${acrossPivot.toFixed(2)} m`, kind: "pair"});
    out.push({s: bogieSep - wb, label: `inner axles ${(bogieSep - wb).toFixed(2)} m`, kind: "pair"});
    out.push({s: bogieSep, label: `bogie centers ${bogieSep.toFixed(2)} m`, kind: "axle"});
    out.push({s: bogieSep + wb, label: `outer axles ${(bogieSep + wb).toFixed(2)} m`, kind: "pair"});
    out.push({s: carLen, label: `next car ${carLen.toFixed(2)} m`, kind: "axle"});
    out.push({s: carLen + wb, label: `next car axle 2 ${(carLen + wb).toFixed(2)} m`, kind: "axle"});
  }
  if (showWheels) {
    const circ = Math.PI * wheelDiam;
    for (let n = 1; n <= 5; n++) {
      out.push({s: n * circ, label: `${n}× wheel ${(n * circ).toFixed(2)} m`, kind: "wheel"});
    }
  }
  return out;
}

/** Paint a 2-D [row][lag] heatmap onto a canvas positioned over the plot area. */
function HeatmapCanvas({
  rows,
  lags,
  sMin,
  sMax,
  plotW,
  plotH,
  left,
  top,
  gain,
  opacity = 1,
  flipY = false,
}: {
  rows: number[][];
  lags: number[];
  sMin: number;
  sMax: number;
  plotW: number;
  plotH: number;
  left: number;
  top: number;
  gain: number;
  opacity?: number;
  flipY?: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const scale = useMemo(() => matrixScale(rows, lags, sMin, sMax), [rows, lags, sMin, sMax]);

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el || plotW <= 0 || plotH <= 0 || !rows.length) return;
    const bw = Math.max(1, Math.round(plotW));
    const bh = Math.max(1, Math.round(plotH));
    if (el.width !== bw || el.height !== bh) {
      el.width = bw;
      el.height = bh;
    }
    const ctx = el.getContext("2d")!;
    const img = ctx.createImageData(bw, bh);
    const data = img.data;
    const dark = isDarkMode();
    const nRows = rows.length;
    const ds = lags.length > 1 ? lags[1] - lags[0] : 0.05;
    const lag0 = lags[0] ?? 0;

    // Precompute lag index & interpolation weights for each x pixel
    const idxLo = new Int32Array(bw);
    const idxHi = new Int32Array(bw);
    const frac = new Float32Array(bw);
    for (let px = 0; px < bw; px++) {
      const s = sMin + ((px + 0.5) / bw) * (sMax - sMin);
      const fi = (s - lag0) / ds;
      const i0 = Math.max(0, Math.min(lags.length - 1, Math.floor(fi)));
      const i1 = Math.max(0, Math.min(lags.length - 1, i0 + 1));
      idxLo[px] = i0;
      idxHi[px] = i1;
      frac[px] = Math.max(0, Math.min(1, fi - i0));
    }

    for (let py = 0; py < bh; py++) {
      const rFrac = (py + 0.5) / bh;
      const rIdx = Math.min(nRows - 1, Math.max(0, Math.floor((flipY ? 1 - rFrac : rFrac) * nRows)));
      const row = rows[rIdx];
      let off = py * bw * 4;
      for (let px = 0; px < bw; px++) {
        const v = row[idxLo[px]] * (1 - frac[px]) + row[idxHi[px]] * frac[px];
        const [r, g, b] = divergingRgb(v, scale, gain, dark);
        data[off] = r;
        data[off + 1] = g;
        data[off + 2] = b;
        data[off + 3] = 255;
        off += 4;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [rows, lags, sMin, sMax, plotW, plotH, scale, gain, flipY]);

  return (
    <canvas
      ref={ref}
      style={{
        position: "absolute",
        left,
        top,
        width: plotW,
        height: plotH,
        opacity,
        pointerEvents: "none",
      }}
    />
  );
}

/**
 * Scale architectural side-view of a Caltrain Stadler KISS double-deck EMU car (plus the
 * coupler and leading bogie of the following car), anchored with Axle 1 of Car 1 at s = 0.00 m.
 * Drawn directly in metre coordinates mapped through `x(s)` so every axle aligns 1:1 with the
 * spatial-lag axis underneath.
 */
function KissDiagramSvg({
  x,
  plotH,
  top,
  wb,
  bogieSep,
  carLen,
  wheelDiam,
}: {
  x: (s: number) => number;
  plotH: number;
  top: number;
  wb: number;
  bogieSep: number;
  carLen: number;
  wheelDiam: number;
}) {
  // True vertical scale matching horizontal px/m when full-car; capped so zooming into 0–7 m
  // keeps the wheels and lower body crisp inside the panel height.
  const pxPerM = x(1) - x(0);
  const railY = top + plotH - 12;
  const carHeightM = 4.86; // Stadler KISS bi-level height above top of rail
  const vScale = Math.min(pxPerM, (plotH - 22) / carHeightM);
  const yM = (h: number) => railY - h * vScale;

  const overhang = (carLen - bogieSep) / 2; // bogie pivot to car end (~3.8 m)
  const b1Center = wb / 2;
  const b2Center = wb / 2 + bogieSep;
  const car1Start = b1Center - overhang;
  const car1End = b2Center + overhang;
  const car2Start = car1End + 0.35; // flexible gangway gap
  const car2End = car2Start + carLen;

  const wheelR = (wheelDiam / 2) * vScale;
  const wheelRx = (wheelDiam / 2) * pxPerM;
  const wheelCy = yM(wheelDiam / 2);

  const drawBogie = (ax1: number, key: string) => {
    const ax2 = ax1 + wb;
    const cx1 = x(ax1);
    const cx2 = x(ax2);
    const fLeft = x(ax1 - 0.52);
    const fRight = x(ax2 + 0.52);
    const frameTop = yM(wheelDiam + 0.22);
    const frameBot = yM(wheelDiam * 0.42);
    return (
      <g key={key} className="kiss-bogie">
        {/* Bogie side frame */}
        <rect x={fLeft} y={frameTop} width={fRight - fLeft} height={frameBot - frameTop} rx={3} className="kiss-frame" />
        {/* Secondary air-spring bolster in bogie center */}
        <rect
          x={x(ax1 + wb / 2 - 0.38)}
          y={yM(wheelDiam + 0.46)}
          width={x(ax1 + wb / 2 + 0.38) - x(ax1 + wb / 2 - 0.38)}
          height={yM(wheelDiam + 0.16) - yM(wheelDiam + 0.46)}
          rx={2}
          className="kiss-frame"
        />
        {/* Wheels */}
        {[cx1, cx2].map((cx, i) => (
          <g key={i}>
            <ellipse cx={cx} cy={wheelCy} rx={wheelRx} ry={wheelR} className="kiss-wheel" />
            <circle cx={cx} cy={wheelCy} r={Math.max(2, Math.min(4, wheelR * 0.24))} className="kiss-axle" />
          </g>
        ))}
      </g>
    );
  };

  const drawCarBody = (cStart: number, cEnd: number, key: string) => {
    const x0 = x(cStart);
    const x1 = x(cEnd);
    const len = cEnd - cStart;
    const roofY = yM(4.62);
    const hvacY = yM(4.84);
    const waistY = yM(2.42);
    const skirtHiY = yM(1.18); // over bogies
    const skirtLoY = yM(0.52); // low-floor belly between bogies
    const bellyStart = cStart + overhang + wb / 2 + 1.1;
    const bellyEnd = cEnd - overhang - wb / 2 - 1.1;

    // Outer carbody silhouette with low-floor center well between bogies
    const bodyPath = [
      `M ${x0} ${skirtHiY}`,
      `L ${x(bellyStart)} ${skirtHiY}`,
      `L ${x(bellyStart + 0.35)} ${skirtLoY}`,
      `L ${x(bellyEnd - 0.35)} ${skirtLoY}`,
      `L ${x(bellyEnd)} ${skirtHiY}`,
      `L ${x1} ${skirtHiY}`,
      `L ${x1} ${yM(4.25)}`,
      `Q ${x1} ${roofY} ${x(cEnd - 0.5)} ${roofY}`,
      `L ${x(cStart + 0.5)} ${roofY}`,
      `Q ${x0} ${roofY} ${x0} ${yM(4.25)}`,
      "Z",
    ].join(" ");

    // Bi-level windows: upper deck along car, lower deck in belly well
    const upperWinStart = cStart + 1.4;
    const upperWinEnd = cEnd - 1.4;
    const nUpper = Math.max(4, Math.floor((upperWinEnd - upperWinStart) / 1.85));
    const uStep = (upperWinEnd - upperWinStart) / nUpper;
    const lowerWinStart = bellyStart + 2.3;
    const lowerWinEnd = bellyEnd - 2.3;
    const nLower = Math.max(2, Math.floor((lowerWinEnd - lowerWinStart) / 1.85));
    const lStep = nLower > 0 ? (lowerWinEnd - lowerWinStart) / nLower : 0;

    // Two wide double-leaf passenger doors near each end of the low-floor well
    const door1 = bellyStart + 0.55;
    const door2 = bellyEnd - 1.95;

    return (
      <g key={key} className="kiss-car">
        {/* Roof HVAC fairing */}
        <rect
          x={x(cStart + len * 0.2)}
          y={hvacY}
          width={x(cEnd - len * 0.2) - x(cStart + len * 0.2)}
          height={roofY - hvacY}
          rx={2}
          className="kiss-outline"
        />
        {/* Main bi-level carbody */}
        <path d={bodyPath} className="kiss-body" />
        {/* Deck divider line */}
        <line x1={x0} x2={x1} y1={waistY} y2={waistY} className="kiss-detail" />
        {/* Upper deck windows */}
        {Array.from({length: nUpper}, (_, i) => {
          const wx0 = upperWinStart + i * uStep + 0.2;
          const wx1 = upperWinStart + (i + 1) * uStep - 0.2;
          return (
            <rect
              key={`u${i}`}
              x={x(wx0)}
              y={yM(3.85)}
              width={Math.max(1, x(wx1) - x(wx0))}
              height={Math.max(1, yM(2.92) - yM(3.85))}
              rx={2}
              className="kiss-window"
            />
          );
        })}
        {/* Lower deck windows */}
        {lowerWinEnd > lowerWinStart + 1 &&
          Array.from({length: nLower}, (_, i) => {
            const wx0 = lowerWinStart + i * lStep + 0.2;
            const wx1 = lowerWinStart + (i + 1) * lStep - 0.2;
            return (
              <rect
                key={`l${i}`}
                x={x(wx0)}
                y={yM(1.98)}
                width={Math.max(1, x(wx1) - x(wx0))}
                height={Math.max(1, yM(1.06) - yM(1.98))}
                rx={2}
                className="kiss-window"
              />
            );
          })}
        {/* Passenger doors */}
        {[door1, door2].map((ds, i) => (
          <rect
            key={`d${i}`}
            x={x(ds)}
            y={yM(2.3)}
            width={Math.max(1, x(ds + 1.4) - x(ds))}
            height={Math.max(1, yM(0.58) - yM(2.3))}
            rx={1.5}
            className="kiss-door"
          />
        ))}
      </g>
    );
  };

  // Concrete ties at 0.61 m spacing along the rail
  const tieXs: number[] = [];
  for (let s = 0; s <= 30.5; s += 0.61) tieXs.push(s);

  return (
    <g className="kiss-diagram" style={{pointerEvents: "none"}}>
      {/* Track rail & concrete sleepers */}
      <line x1={x(-5)} x2={x(35)} y1={railY} y2={railY} className="kiss-rail" />
      {tieXs.map((s, i) => (
        <rect key={i} x={x(s) - 1.5} y={railY + 1} width={3} height={5} className="kiss-tie" />
      ))}

      {/* Car 1 (anchored with Bogie 1 Axle 1 at s = 0 m) */}
      {drawCarBody(car1Start, car1End, "car1")}
      {drawBogie(0, "c1b1")}
      {drawBogie(bogieSep, "c1b2")}

      {/* Inter-car gangway diaphragm */}
      <rect
        x={x(car1End)}
        y={yM(3.75)}
        width={Math.max(2, x(car2Start) - x(car1End))}
        height={Math.max(2, yM(1.15) - yM(3.75))}
        className="kiss-gangway"
      />

      {/* Following Car 2 (leading bogie at s = L, L + W) */}
      {drawCarBody(car2Start, car2End, "car2")}
      {drawBogie(carLen, "c2b1")}
    </g>
  );
}

/** Shared vertical reference guide lines (axles, bogie pairs, wheel circumference multiples, ties). */
function GuideLines({
  guides,
  x,
  sMin,
  sMax,
  yTop,
  yBot,
  showLabels,
}: {
  guides: Guide[];
  x: (s: number) => number;
  sMin: number;
  sMax: number;
  yTop: number;
  yBot: number;
  showLabels: boolean;
}) {
  const visible = guides.filter((g) => g.s >= sMin && g.s <= sMax);
  // Stagger top labels onto 2 rows when close horizontally so text never overlaps
  const placed: {g: Guide; px: number; row: number}[] = [];
  const sorted = [...visible].sort((a, b) => a.s - b.s);
  const lastX = [-1e9, -1e9];
  for (const g of sorted) {
    const px = x(g.s);
    let row = 0;
    if (px - lastX[0] < 78) row = 1;
    if (row === 1 && px - lastX[1] < 78) row = -1; // skip label if both rows crowded
    if (row >= 0) lastX[row] = px;
    placed.push({g, px, row});
  }
  return (
    <g style={{pointerEvents: "none"}}>
      {placed.map(({g, px, row}, i) => (
        <g key={`${g.kind}-${i}`}>
          <line x1={px} x2={px} y1={yTop} y2={yBot} className={`geo-guide ${g.kind}`} />
          {showLabels && row >= 0 && (
            <text x={px + 3} y={yTop + 10 + row * 11} className={`geo-guide-label ${g.kind}`}>
              {g.label}
            </text>
          )}
        </g>
      ))}
    </g>
  );
}

/** Fixed-Hz structural resonance curves (Delta s = v / f) drawn on the speed heatmap. */
function ResonanceCurves({
  x,
  ySpeed,
  vMin,
  vMax,
  sMin,
  sMax,
}: {
  x: (s: number) => number;
  ySpeed: (v: number) => number;
  vMin: number;
  vMax: number;
  sMin: number;
  sMax: number;
}) {
  const freqs = [
    {f: 11.0, label: "11.0 Hz"},
    {f: 12.5, label: "12.5 Hz"},
  ];
  return (
    <g style={{pointerEvents: "none"}}>
      {freqs.map(({f, label}) => {
        const pts: string[] = [];
        let labelPt: [number, number] | null = null;
        for (let v = vMin; v <= vMax + 0.01; v += 0.5) {
          const s = v / f;
          if (s >= sMin && s <= sMax) {
            const px = x(s);
            const py = ySpeed(v);
            pts.push(`${pts.length ? "L" : "M"}${px.toFixed(1)},${py.toFixed(1)}`);
            labelPt = [px, py];
          }
        }
        if (pts.length < 2) return null;
        return (
          <g key={f}>
            <path d={pts.join("")} className="geo-res-curve" />
            {labelPt && (
              <text x={labelPt[0] + 4} y={labelPt[1] + 10} className="geo-res-label">
                {label}
              </text>
            )}
          </g>
        );
      })}
    </g>
  );
}

/** 1-D fleet mean spatial lag curve (+ optional selected ride comparison curve). */
function FleetProfile({
  lags,
  fleet,
  selectedRide,
  selectedCurve,
  sMin,
  sMax,
  tickStep,
  width,
  guides,
  cursor,
  onCursor,
}: {
  lags: number[];
  fleet: number[];
  selectedRide: RideSpatial | null;
  selectedCurve: number[] | null;
  sMin: number;
  sMax: number;
  tickStep: number;
  width: number;
  guides: Guide[];
  cursor: number | null;
  onCursor: (s: number | null) => void;
}) {
  const height = 168;
  const plotW = width - M.l - M.r;
  const plotH = height - M.t - M.b;
  const x = lin(sMin, sMax, M.l, width - M.r);

  const {lo, hi, idxs} = useMemo(() => {
    const ids: number[] = [];
    let mn = 0;
    let mx = 0;
    for (let i = 0; i < lags.length; i++) {
      if (lags[i] >= sMin && lags[i] <= sMax) {
        ids.push(i);
        mn = Math.min(mn, fleet[i]);
        mx = Math.max(mx, fleet[i]);
        if (selectedCurve) {
          mn = Math.min(mn, selectedCurve[i]);
          mx = Math.max(mx, selectedCurve[i]);
        }
      }
    }
    const pad = Math.max((mx - mn) * 0.14, 1e-4);
    return {lo: mn - pad, hi: mx + pad, idxs: ids};
  }, [lags, fleet, selectedCurve, sMin, sMax]);

  const y = lin(lo, hi, height - M.b, M.t);
  const y0 = y(0);

  const pathOf = (arr: number[]) =>
    idxs.map((i, k) => `${k ? "L" : "M"}${x(lags[i]).toFixed(1)},${y(arr[i]).toFixed(1)}`).join("");

  const posFill = useMemo(() => {
    if (!idxs.length) return "";
    const top = idxs.map((i, k) => `${k ? "L" : "M"}${x(lags[i]).toFixed(1)},${y(Math.max(0, fleet[i])).toFixed(1)}`).join("");
    const xEnd = x(lags[idxs[idxs.length - 1]]).toFixed(1);
    const xStart = x(lags[idxs[0]]).toFixed(1);
    return `${top}L${xEnd},${y0.toFixed(1)}L${xStart},${y0.toFixed(1)}Z`;
  }, [idxs, lags, fleet, x, y, y0]);

  // Pick top local maxima in the visible range to label directly on the curve
  const peaks = useMemo(() => {
    const cands: {s: number; v: number}[] = [];
    for (let k = 2; k < idxs.length - 2; k++) {
      const i = idxs[k];
      const v = fleet[i];
      if (v > hi * 0.08 && v >= fleet[i - 1] && v >= fleet[i + 1] && v >= fleet[i - 2] && v >= fleet[i + 2]) {
        cands.push({s: lags[i], v});
      }
    }
    cands.sort((a, b) => b.v - a.v);
    const chosen: {s: number; v: number}[] = [];
    for (const c of cands) {
      if (chosen.every((p) => Math.abs(x(p.s) - x(c.s)) > 46)) chosen.push(c);
      if (chosen.length >= 8) break;
    }
    return chosen;
  }, [idxs, lags, fleet, hi, x]);

  const move = (e: MouseEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const s = sMin + ((e.clientX - box.left - M.l) / plotW) * (sMax - sMin);
    onCursor(s >= sMin && s <= sMax ? s : null);
  };

  return (
    <svg className="dyn-plot geo-svg" width={width} height={height} onMouseMove={move} onMouseLeave={() => onCursor(null)}>
      <clipPath id="geo-profile-clip">
        <rect x={M.l} y={M.t} width={plotW} height={plotH} />
      </clipPath>
      {/* Y axis ticks */}
      {[hi * 0.85, 0, lo * 0.85].map((t, idx) => (
        <g key={idx}>
          <line x1={M.l} x2={width - M.r} y1={y(t)} y2={y(t)} className={t === 0 ? "axis0" : "grid"} />
          <text x={M.l - 6} y={y(t)} className="tick" textAnchor="end" dominantBaseline="middle">
            {t === 0 ? "0" : t.toFixed(Math.abs(hi) < 0.05 ? 3 : 2)}
          </text>
        </g>
      ))}
      {/* X ticks */}
      {ticks(sMin, sMax, tickStep).map((t) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={M.t} y2={height - M.b} className="grid" />
          <text x={x(t)} y={height - M.b + 14} className="tick" textAnchor="middle">
            {t % 1 === 0 ? `${t} m` : `${t.toFixed(1)} m`}
          </text>
        </g>
      ))}
      <text x={14} y={M.t + plotH / 2} className="axis-label" textAnchor="middle" transform={`rotate(-90 14 ${M.t + plotH / 2})`}>
        fleet mean
      </text>

      <g clipPath="url(#geo-profile-clip)">
        <GuideLines guides={guides} x={x} sMin={sMin} sMax={sMax} yTop={M.t} yBot={height - M.b} showLabels={false} />
        <path d={posFill} className="geo-pos-fill" />
        <path d={pathOf(fleet)} className="geo-fleet-line" />
        {selectedCurve && <path d={pathOf(selectedCurve)} className="geo-ride-line" />}
      </g>

      {/* Peak value tags */}
      {peaks.map((p, idx) => (
        <g key={idx} style={{pointerEvents: "none"}}>
          <circle cx={x(p.s)} cy={y(p.v)} r={2.5} className="geo-peak-dot" />
          <text x={x(p.s)} y={Math.max(M.t + 10, y(p.v) - 6)} className="geo-peak-label" textAnchor="middle">
            {p.s.toFixed(2)}m
          </text>
        </g>
      ))}

      {selectedRide && (
        <text x={width - M.r - 4} y={M.t + 11} className="geo-selected-tag" textAnchor="end">
          overlay: {selectedRide.car ? `car ${selectedRide.car}` : "unnumbered"} ({selectedRide.label})
        </text>
      )}

      {cursor != null && cursor >= sMin && cursor <= sMax && (
        <line x1={x(cursor)} x2={x(cursor)} y1={M.t} y2={height - M.b} className="cursor" />
      )}
    </svg>
  );
}

/** Generic reusable 2-D spatial-lag heatmap section with Y-axis labels, guide lines, and cursor. */
function HeatmapSection({
  title,
  subtitle,
  rows,
  rowLabels,
  lags,
  sMin,
  sMax,
  tickStep,
  width,
  rowHeight,
  gain,
  guides,
  cursor,
  onCursor,
  flipY = false,
  selectedRow = -1,
  onRowClick,
  extraSvg,
}: {
  title: string;
  subtitle: string;
  rows: number[][];
  rowLabels: string[];
  lags: number[];
  sMin: number;
  sMax: number;
  tickStep: number;
  width: number;
  rowHeight: number;
  gain: number;
  guides: Guide[];
  cursor: number | null;
  onCursor: (s: number | null, rowIdx: number | null) => void;
  flipY?: boolean;
  selectedRow?: number;
  onRowClick?: (rowIdx: number) => void;
  extraSvg?: (x: (s: number) => number, plotH: number) => React.ReactNode;
}) {
  const plotW = width - M.l - M.r;
  const plotH = Math.max(120, rows.length * rowHeight);
  const height = plotH + M.t + M.b;
  const x = lin(sMin, sMax, M.l, width - M.r);

  const rowAt = (clientY: number, topRect: number): number | null => {
    const py = clientY - topRect - M.t;
    if (py < 0 || py > plotH) return null;
    const rFrac = py / plotH;
    const idx = Math.floor((flipY ? 1 - rFrac : rFrac) * rows.length);
    return idx >= 0 && idx < rows.length ? idx : null;
  };

  const move = (e: MouseEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const s = sMin + ((e.clientX - box.left - M.l) / plotW) * (sMax - sMin);
    const rIdx = rowAt(e.clientY, box.top);
    onCursor(s >= sMin && s <= sMax ? s : null, rIdx);
  };

  const click = (e: MouseEvent<SVGSVGElement>) => {
    if (!onRowClick) return;
    const box = e.currentTarget.getBoundingClientRect();
    const rIdx = rowAt(e.clientY, box.top);
    if (rIdx != null) onRowClick(rIdx);
  };

  return (
    <section className="dyn-section">
      <div className="geo-head">
        <h2>{title}</h2>
        <span className="geo-sub">{subtitle}</span>
      </div>
      <div style={{position: "relative", width, height}}>
        <HeatmapCanvas
          rows={rows}
          lags={lags}
          sMin={sMin}
          sMax={sMax}
          plotW={plotW}
          plotH={plotH}
          left={M.l}
          top={M.t}
          gain={gain}
          flipY={flipY}
        />
        <svg
          className="dyn-plot geo-svg"
          style={{position: "relative", cursor: onRowClick ? "pointer" : "crosshair"}}
          width={width}
          height={height}
          onMouseMove={move}
          onMouseLeave={() => onCursor(null, null)}
          onClick={click}
        >
          <rect x={M.l} y={M.t} width={plotW} height={plotH} className="geo-frame" />
          {/* Row labels */}
          {rowLabels.map((lbl, i) => {
            const disp = flipY ? rows.length - 1 - i : i;
            const cy = M.t + ((disp + 0.5) / rows.length) * plotH;
            const isSel = i === selectedRow;
            return (
              <g key={i}>
                {isSel && (
                  <rect
                    x={M.l}
                    y={M.t + (disp / rows.length) * plotH}
                    width={plotW}
                    height={plotH / rows.length}
                    className="geo-row-sel"
                  />
                )}
                <text
                  x={M.l - 6}
                  y={cy}
                  className={`tick${isSel ? " geo-tick-sel" : ""}`}
                  textAnchor="end"
                  dominantBaseline="middle"
                >
                  {lbl}
                </text>
              </g>
            );
          })}
          {/* X ticks */}
          {ticks(sMin, sMax, tickStep).map((t) => (
            <g key={t}>
              <line x1={x(t)} x2={x(t)} y1={height - M.b} y2={height - M.b + 4} className="axis0" />
              <text x={x(t)} y={height - M.b + 15} className="tick" textAnchor="middle">
                {t % 1 === 0 ? `${t} m` : `${t.toFixed(1)} m`}
              </text>
            </g>
          ))}
          <GuideLines guides={guides} x={x} sMin={sMin} sMax={sMax} yTop={M.t} yBot={M.t + plotH} showLabels={false} />
          {extraSvg && extraSvg(x, plotH)}
          {cursor != null && cursor >= sMin && cursor <= sMax && (
            <line x1={x(cursor)} x2={x(cursor)} y1={M.t} y2={M.t + plotH} className="cursor" />
          )}
        </svg>
      </div>
    </section>
  );
}

/** Spatial-frequency (k in cycles/m) power spectrum for bridging back to Hz/(m/s). */
function SpatialSpectrum({d, width}: {d: SpatialGeometry; width: number}) {
  const height = 148;
  const plotH = height - M.t - M.b;
  const kMin = d.k_axis[0] ?? 0.15;
  const kMax = d.k_axis[d.k_axis.length - 1] ?? 2.0;
  const x = lin(kMin, kMax, M.l, width - M.r);
  const lo = Math.min(-2, ...d.p_db_mean) - 0.5;
  const hi = Math.max(4, ...d.p_db_mean) + 0.8;
  const y = lin(lo, hi, height - M.b, M.t);
  const path = d.k_axis.map((k, i) => `${i ? "L" : "M"}${x(k).toFixed(1)},${y(d.p_db_mean[i]).toFixed(1)}`).join("");
  const refs = [
    {k: 0.350, label: "1× wheel (0.35)"},
    {k: 0.369, label: "0.37"},
    {k: 0.400, label: "2.5m (0.40)"},
    {k: 0.700, label: "2× wheel"},
    {k: 1.050, label: "3× wheel"},
    {k: 1.640, label: "ties (1.64)"},
  ];
  return (
    <section className="dyn-section">
      <div className="geo-head">
        <h2>Spatial frequency spectrum (k = f / v, cycles/m)</h2>
        <span className="geo-sub">Envelope-subtracted log power whose inverse FFT produces the spatial-lag profiles above</span>
      </div>
      <svg className="dyn-plot geo-svg" width={width} height={height}>
        {[0, 3, 6].filter((t) => t >= lo && t <= hi).map((t) => (
          <g key={t}>
            <line x1={M.l} x2={width - M.r} y1={y(t)} y2={y(t)} className={t === 0 ? "axis0" : "grid"} />
            <text x={M.l - 6} y={y(t)} className="tick" textAnchor="end" dominantBaseline="middle">
              {t > 0 ? `+${t}` : `${t}`} dB
            </text>
          </g>
        ))}
        {ticks(0.2, kMax, 0.2).map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={M.t} y2={height - M.b} className="grid" />
            <text x={x(t)} y={height - M.b + 14} className="tick" textAnchor="middle">
              {t.toFixed(1)}
            </text>
          </g>
        ))}
        {refs.filter((r) => r.k >= kMin && r.k <= kMax).map((r) => (
          <g key={r.k}>
            <line x1={x(r.k)} x2={x(r.k)} y1={M.t} y2={height - M.b} className="geo-guide wheel" />
            <text x={x(r.k) + 3} y={M.t + 10} className="geo-guide-label wheel">{r.label}</text>
          </g>
        ))}
        <path d={path} className="geo-fleet-line" />
        <text x={width - M.r} y={height - 3} className="axis-label" textAnchor="end">cycles/m (= Hz per m/s)</text>
        <text x={14} y={M.t + plotH / 2} className="axis-label" textAnchor="middle" transform={`rotate(-90 14 ${M.t + plotH / 2})`}>
          dB above env
        </text>
      </svg>
    </section>
  );
}

export default function GeometryPage() {
  return <WithRuns>{(runs) => <Geo runs={runs} />}</WithRuns>;
}

function Geo({runs}: {runs: RunMeta[]}) {
  const {run, setRun, vs} = useRunState(runs, "geometry");
  const data = useLoad(() => loadJson<SpatialGeometry>("/data/exploration/spatial_geometry.json"), []);
  const [ref, width] = useWidth<HTMLDivElement>();

  const [transform, setTransform] = useState<Transform>("ac");
  const [rangeKey, setRangeKey] = useState<RangeKey>("full");
  const [overlayKind, setOverlayKind] = useState<OverlayKind>("speed");
  const [gainKey, setGainKey] = useState<GainKey>("4");
  const [overlayAlpha, setOverlayAlpha] = useState<number>(0.85);

  // Adjustable Stadler KISS geometry parameters (public fleet dimensions)
  const [wheelbase, setWheelbase] = useState<number>(2.5);
  const [bogieSep, setBogieSep] = useState<number>(18.6);
  const [carLen, setCarLen] = useState<number>(26.2);
  const [wheelDiam, setWheelDiam] = useState<number>(0.91);

  const [showAxles, setShowAxles] = useState<boolean>(true);
  const [showWheels, setShowWheels] = useState<boolean>(true);
  const [showTies, setShowTies] = useState<boolean>(false);
  const [showRes, setShowRes] = useState<boolean>(true);

  const [cursor, setCursor] = useState<number | null>(null);
  const [hoverCtx, setHoverCtx] = useState<string>("");
  const [selectedRideIdx, setSelectedRideIdx] = useState<number>(-1);

  const d = data.status === "ok" ? data.value : null;
  const w = Math.max(680, width - 40);
  const range = RANGES[rangeKey];
  const gain = Number(gainKey);

  const guides = useMemo(
    () => buildGuides(wheelbase, bogieSep, carLen, wheelDiam, showAxles, showWheels, showTies),
    [wheelbase, bogieSep, carLen, wheelDiam, showAxles, showWheels, showTies],
  );

  // Derived matrices for the chosen transform
  const fleet = d ? (transform === "ac" ? d.ac_mean : d.cep_mean) : [];
  const speedRows = d ? (transform === "ac" ? d.speed_ac : d.speed_cep) : [];
  const speedLabels = useMemo(
    () => (d ? d.speed_counts.map((_, i) => `${d.speed_edges[i]}–${d.speed_edges[i + 1]} m/s`) : []),
    [d],
  );
  const freqLabels = useMemo(
    () => (d ? d.freq_bands.map(([a, b]) => `${a}–${b} Hz`) : []),
    [d],
  );
  const rideRows = useMemo(
    () => (d ? d.rides.map((r) => (transform === "ac" ? r.ac : r.cep)) : []),
    [d, transform],
  );
  const rideLabels = useMemo(
    () =>
      d
        ? d.rides.map((r) => {
            const c = r.car ? `car ${r.car}` : "no car";
            const p = r.pos ? ` · ${r.pos.slice(0, 3)}` : "";
            return `${c}${p} (${r.n_blocks})`;
          })
        : [],
    [d],
  );

  // Hero overlay matrix + labels
  const heroOverlay = useMemo(() => {
    if (!d) return {rows: [] as number[][], labels: [] as string[], flipY: false, yTitle: ""};
    if (overlayKind === "speed") return {rows: speedRows, labels: speedLabels, flipY: true, yTitle: "speed"};
    if (overlayKind === "freq") return {rows: d.freq_ac, labels: freqLabels, flipY: true, yTitle: "freq band"};
    return {rows: rideRows, labels: rideLabels, flipY: false, yTitle: "rides"};
  }, [d, overlayKind, speedRows, speedLabels, freqLabels, rideRows, rideLabels]);

  const selectedRide = d && selectedRideIdx >= 0 && selectedRideIdx < d.rides.length ? d.rides[selectedRideIdx] : null;
  const selectedCurve = selectedRide ? (transform === "ac" ? selectedRide.ac : selectedRide.cep) : null;

  // Live cursor readout
  const cursorReadout = useMemo(() => {
    if (!d || cursor == null) return "";
    const idx = Math.max(0, Math.min(d.lags_m.length - 1, Math.round((cursor - d.lags_m[0]) / d.ds_m)));
    const val = fleet[idx];
    const k = cursor > 0.05 ? 1 / cursor : 0;
    const base = `Δs = ${cursor.toFixed(2)} m · 1/Δs = ${k.toFixed(3)} cyc/m · fleet = ${val >= 0 ? "+" : ""}${val.toFixed(4)}`;
    return hoverCtx ? `${base} · ${hoverCtx}` : base;
  }, [d, cursor, fleet, hoverCtx]);

  // Hero geometry
  const heroPlotW = w - M.l - M.r;
  const heroPlotH = 220;
  const heroH = heroPlotH + M.t + M.b;
  const heroX = lin(range.min, range.max, M.l, w - M.r);
  const vMin = d ? d.speed_edges[0] : 10;
  const vMax = d ? d.speed_edges[d.speed_edges.length - 1] : 36;
  const heroYSpeed = lin(vMin, vMax, M.t + heroPlotH, M.t);

  const onHeroMove = (e: MouseEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const s = range.min + ((e.clientX - box.left - M.l) / heroPlotW) * (range.max - range.min);
    if (s < range.min || s > range.max) {
      setCursor(null);
      setHoverCtx("");
      return;
    }
    setCursor(s);
    const py = e.clientY - box.top - M.t;
    if (py >= 0 && py <= heroPlotH && heroOverlay.rows.length) {
      const rFrac = py / heroPlotH;
      const rIdx = Math.min(
        heroOverlay.rows.length - 1,
        Math.max(0, Math.floor((heroOverlay.flipY ? 1 - rFrac : rFrac) * heroOverlay.rows.length)),
      );
      if (d) {
        const cIdx = Math.max(0, Math.min(d.lags_m.length - 1, Math.round((s - d.lags_m[0]) / d.ds_m)));
        const rv = heroOverlay.rows[rIdx][cIdx];
        setHoverCtx(`${heroOverlay.labels[rIdx]}: ${rv >= 0 ? "+" : ""}${rv.toFixed(4)}`);
      }
    } else {
      setHoverCtx("");
    }
  };

  return (
    <div className="geo-page has-nav" ref={ref}>
      <Nav current="geometry" runs={runs} run={run} onRun={setRun} vs={vs} />

      <div className="toolbar">
        <div className="segmented" role="group" aria-label="Transform">
          <button type="button" aria-pressed={transform === "ac"} onClick={() => setTransform("ac")}>
            Whitened autocorr
          </button>
          <button type="button" aria-pressed={transform === "cep"} onClick={() => setTransform("cep")}>
            Spatial cepstrum
          </button>
        </div>

        <div className="segmented" role="group" aria-label="Lag range">
          {(["full", "bogie", "body"] as RangeKey[]).map((k) => (
            <button key={k} type="button" aria-pressed={rangeKey === k} onClick={() => setRangeKey(k)}>
              {RANGES[k].label}
            </button>
          ))}
        </div>

        <div className="segmented" role="group" aria-label="Heatmap gain">
          {(["1", "4", "10"] as GainKey[]).map((g) => (
            <button key={g} type="button" aria-pressed={gainKey === g} onClick={() => setGainKey(g)}>
              {g === "1" ? "Linear" : `Boost ×${g}`}
            </button>
          ))}
        </div>

        <div className="segmented" role="group" aria-label="Diagram overlay">
          <button type="button" aria-pressed={overlayKind === "speed"} onClick={() => setOverlayKind("speed")}>
            Speed overlay
          </button>
          <button type="button" aria-pressed={overlayKind === "freq"} onClick={() => setOverlayKind("freq")}>
            Hz band overlay
          </button>
          <button type="button" aria-pressed={overlayKind === "rides"} onClick={() => setOverlayKind("rides")}>
            Rides overlay
          </button>
        </div>

        <label className="field">
          Heatmap opacity
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={overlayAlpha}
            onChange={(e) => setOverlayAlpha(Number(e.target.value))}
            style={{width: 72}}
          />
        </label>

        <span className="count geo-readout">
          {cursorReadout || (d ? `${d.n_blocks.toLocaleString()} blocks · ${d.rides.length} rides · ${d.ds_m * 100} cm grid` : "")}
        </span>
      </div>

      {/* Stadler KISS blueprint controls */}
      <div className="geo-specbar">
        <span className="geo-spec-title">Stadler KISS scale diagram</span>
        <label className="field">
          Wheelbase {wheelbase.toFixed(2)} m
          <input type="range" min={2.2} max={2.9} step={0.05} value={wheelbase} onChange={(e) => setWheelbase(Number(e.target.value))} />
          <button type="button" className="geo-chip" onClick={() => setWheelbase(2.5)}>2.50</button>
          <button type="button" className="geo-chip" onClick={() => setWheelbase(2.7)}>2.70</button>
        </label>
        <label className="field">
          Bogie centers {bogieSep.toFixed(1)} m
          <input type="range" min={15} max={21} step={0.1} value={bogieSep} onChange={(e) => setBogieSep(Number(e.target.value))} />
        </label>
        <label className="field">
          Car length {carLen.toFixed(1)} m
          <input type="range" min={24} max={28} step={0.1} value={carLen} onChange={(e) => setCarLen(Number(e.target.value))} />
        </label>
        <label className="field">
          Wheel Ø {(wheelDiam * 1000).toFixed(0)} mm ({(Math.PI * wheelDiam).toFixed(2)} m)
          <input type="range" min={0.85} max={0.94} step={0.005} value={wheelDiam} onChange={(e) => setWheelDiam(Number(e.target.value))} />
        </label>
        <label className="check">
          <input type="checkbox" checked={showAxles} onChange={(e) => setShowAxles(e.target.checked)} />
          Axle pairs
        </label>
        <label className="check">
          <input type="checkbox" checked={showWheels} onChange={(e) => setShowWheels(e.target.checked)} />
          Wheel 1×–5×
        </label>
        <label className="check">
          <input type="checkbox" checked={showTies} onChange={(e) => setShowTies(e.target.checked)} />
          Ties (0.61 m)
        </label>
        <label className="check">
          <input type="checkbox" checked={showRes} onChange={(e) => setShowRes(e.target.checked)} />
          11 / 12.5 Hz curves
        </label>
      </div>

      {data.status === "loading" && <p className="status">Loading spatial geometry…</p>}
      {data.status === "error" && (
        <div className="status error">
          <p>Spatial geometry data has not been generated yet.</p>
          <pre>{data.error}</pre>
          <p>Run <code>python -m exploration.spatial_geometry</code> in <code>phone-sensor-fusion/</code>.</p>
        </div>
      )}

      {d && (
        <>
          {/* Hero: Scale KISS diagram superimposed on selected 2-D spatial heatmap + 1-D fleet profile */}
          <section className="dyn-section">
            <div className="geo-head">
              <h2>Scale Stadler KISS overlay ({overlayKind === "speed" ? "lag × speed" : overlayKind === "freq" ? "lag × frequency band" : "lag × ride"})</h2>
              <span className="geo-sub">
                Axle 1 anchored at 0 m — vertical stripes are rigid train/track geometry; diagonal curves on speed are fixed-Hz resonances.
                Warm = positive echo, blue = anti-correlated.
              </span>
            </div>

            <div style={{position: "relative", width: w, height: heroH}}>
              <HeatmapCanvas
                rows={heroOverlay.rows}
                lags={d.lags_m}
                sMin={range.min}
                sMax={range.max}
                plotW={heroPlotW}
                plotH={heroPlotH}
                left={M.l}
                top={M.t}
                gain={gain}
                opacity={overlayAlpha}
                flipY={heroOverlay.flipY}
              />
              <svg
                className="dyn-plot geo-svg"
                style={{position: "relative"}}
                width={w}
                height={heroH}
                onMouseMove={onHeroMove}
                onMouseLeave={() => {
                  setCursor(null);
                  setHoverCtx("");
                }}
              >
                <clipPath id="geo-hero-clip">
                  <rect x={M.l} y={M.t} width={heroPlotW} height={heroPlotH} />
                </clipPath>
                <rect x={M.l} y={M.t} width={heroPlotW} height={heroPlotH} className="geo-frame" />

                {/* Y-axis ticks for the superimposed heatmap */}
                {heroOverlay.labels.map((lbl, i) => {
                  if (heroOverlay.labels.length > 12 && i % 2 === 1) return null;
                  const disp = heroOverlay.flipY ? heroOverlay.labels.length - 1 - i : i;
                  const cy = M.t + ((disp + 0.5) / heroOverlay.labels.length) * heroPlotH;
                  return (
                    <text key={i} x={M.l - 6} y={cy} className="tick" textAnchor="end" dominantBaseline="middle">
                      {lbl}
                    </text>
                  );
                })}

                {/* X-axis ticks */}
                {ticks(range.min, range.max, range.tick).map((t) => (
                  <g key={t}>
                    <line x1={heroX(t)} x2={heroX(t)} y1={M.t + heroPlotH} y2={M.t + heroPlotH + 4} className="axis0" />
                    <text x={heroX(t)} y={M.t + heroPlotH + 15} className="tick" textAnchor="middle">
                      {t % 1 === 0 ? `${t} m` : `${t.toFixed(1)} m`}
                    </text>
                  </g>
                ))}

                <g clipPath="url(#geo-hero-clip)">
                  <GuideLines
                    guides={guides}
                    x={heroX}
                    sMin={range.min}
                    sMax={range.max}
                    yTop={M.t}
                    yBot={M.t + heroPlotH}
                    showLabels={true}
                  />
                  {overlayKind === "speed" && showRes && (
                    <ResonanceCurves
                      x={heroX}
                      ySpeed={heroYSpeed}
                      vMin={vMin}
                      vMax={vMax}
                      sMin={range.min}
                      sMax={range.max}
                    />
                  )}
                  <KissDiagramSvg
                    x={heroX}
                    plotH={heroPlotH}
                    top={M.t}
                    wb={wheelbase}
                    bogieSep={bogieSep}
                    carLen={carLen}
                    wheelDiam={wheelDiam}
                  />
                </g>

                {cursor != null && cursor >= range.min && cursor <= range.max && (
                  <line x1={heroX(cursor)} x2={heroX(cursor)} y1={M.t} y2={M.t + heroPlotH} className="cursor" />
                )}
              </svg>
            </div>

            {/* 1-D fleet mean curve directly docked beneath the scale KISS diagram */}
            <FleetProfile
              lags={d.lags_m}
              fleet={fleet}
              selectedRide={selectedRide}
              selectedCurve={selectedCurve}
              sMin={range.min}
              sMax={range.max}
              tickStep={range.tick}
              width={w}
              guides={guides}
              cursor={cursor}
              onCursor={(s) => {
                setCursor(s);
                setHoverCtx("");
              }}
            />

            <div className="dyn-legend geo-legend">
              <span className="key"><span className="geo-ramp" />anti-correlated → 0 → positive echo</span>
              <span className="key"><span className="geo-dash axle" />axle &amp; bogie center</span>
              <span className="key"><span className="geo-dash pair" />inner / outer / coupler axle pairs</span>
              <span className="key"><span className="geo-dash wheel" />wheel circumference 1×–5×</span>
              {selectedRide && (
                <button type="button" className="geo-chip" onClick={() => setSelectedRideIdx(-1)}>
                  clear ride overlay
                </button>
              )}
            </div>
          </section>

          {/* Per-ride / Car heatmap */}
          <HeatmapSection
            title="By ride & car (sorted by car count)"
            subtitle="Click any row to overlay that ride's 1-D curve on the fleet mean above (3-digit = end car, 4-digit = intermediate car)"
            rows={rideRows}
            rowLabels={rideLabels}
            lags={d.lags_m}
            sMin={range.min}
            sMax={range.max}
            tickStep={range.tick}
            width={w}
            rowHeight={18}
            gain={gain}
            guides={guides}
            cursor={cursor}
            selectedRow={selectedRideIdx}
            onRowClick={(i) => setSelectedRideIdx((prev) => (prev === i ? -1 : i))}
            onCursor={(s, rIdx) => {
              setCursor(s);
              if (s != null && rIdx != null) {
                const cIdx = Math.max(0, Math.min(d.lags_m.length - 1, Math.round((s - d.lags_m[0]) / d.ds_m)));
                const rv = rideRows[rIdx][cIdx];
                const r = d.rides[rIdx];
                setHoverCtx(`${r.car ? `car ${r.car}` : "no car"} (${r.label}): ${rv >= 0 ? "+" : ""}${rv.toFixed(4)}`);
              } else {
                setHoverCtx("");
              }
            }}
          />

          {/* Speed heatmap (when not already shown as hero, still handy unobstructed) */}
          <HeatmapSection
            title="Spatial lag × speed (10–36 m/s)"
            subtitle="Vertical bands = rigid physical spacing (wheel circumference, wheelbase, bogie centers); slanted curves = fixed-Hz resonances"
            rows={speedRows}
            rowLabels={speedLabels}
            lags={d.lags_m}
            sMin={range.min}
            sMax={range.max}
            tickStep={range.tick}
            width={w}
            rowHeight={17}
            gain={gain}
            guides={guides}
            cursor={cursor}
            flipY={true}
            onCursor={(s, rIdx) => {
              setCursor(s);
              if (s != null && rIdx != null) {
                const cIdx = Math.max(0, Math.min(d.lags_m.length - 1, Math.round((s - d.lags_m[0]) / d.ds_m)));
                const rv = speedRows[rIdx][cIdx];
                setHoverCtx(`${speedLabels[rIdx]} (n=${d.speed_counts[rIdx]}): ${rv >= 0 ? "+" : ""}${rv.toFixed(4)}`);
              } else {
                setHoverCtx("");
              }
            }}
            extraSvg={
              showRes
                ? (x, plotH) => (
                    <ResonanceCurves
                      x={x}
                      ySpeed={lin(vMin, vMax, M.t + plotH, M.t)}
                      vMin={vMin}
                      vMax={vMax}
                      sMin={range.min}
                      sMax={range.max}
                    />
                  )
                : undefined
            }
          />

          {/* Frequency band heatmap */}
          <HeatmapSection
            title="Spatial lag × temporal frequency band (2–45 Hz)"
            subtitle="Low Hz (2–8 Hz) isolates 18.6 m carbody/bogie bounce & 7.6 m inter-car coupling; higher Hz isolates wheel harmonics"
            rows={d.freq_ac}
            rowLabels={freqLabels}
            lags={d.lags_m}
            sMin={range.min}
            sMax={range.max}
            tickStep={range.tick}
            width={w}
            rowHeight={18}
            gain={gain}
            guides={guides}
            cursor={cursor}
            flipY={true}
            onCursor={(s, rIdx) => {
              setCursor(s);
              if (s != null && rIdx != null) {
                const cIdx = Math.max(0, Math.min(d.lags_m.length - 1, Math.round((s - d.lags_m[0]) / d.ds_m)));
                const rv = d.freq_ac[rIdx][cIdx];
                setHoverCtx(`${freqLabels[rIdx]}: ${rv >= 0 ? "+" : ""}${rv.toFixed(4)}`);
              } else {
                setHoverCtx("");
              }
            }}
          />

          {/* Spatial frequency spectrum */}
          <SpatialSpectrum d={d} width={w} />
        </>
      )}
    </div>
  );
}
