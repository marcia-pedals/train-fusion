// Track definitions for the ride page: spectrograms, line-spectrum evidence, door chimes,
// level curves, speed/mode/regime beliefs, stop markers, and live localiser probabilities.
import {useMemo, type ReactNode} from "react";
import {stationCode} from "../lib/stations";
import {
  DOOR_CLOSE, DOOR_OPEN, HOLD_COLOR, MODE_SHORT, WHEEL_MANUAL, drawBand, drawCrosses,
  drawDetectedStopEvents, drawEvents, drawGrid, drawLabelRegions, drawLine, drawLoading,
  drawStopInstances, drawStrip, drawTiles, drawWheelAndHoldEvents, makeStackTiles, type Tiles,
} from "./draw";
import {BLUES, BLUES_DARK, DIVERGING, DIVERGING_DARK, MAGMA, MODE_COLORS, cssVar, xOf} from "./timeline";
import type {DetectedStopEventKind, LevelCurve, Ride, View} from "./types";

export type StopEventFreq = "1hz" | "10hz";
export type StopEventLag = "filt" | "lag1s" | "lag2s" | "lag3s" | "smooth";

export interface StopEventControls {
  freq: StopEventFreq;
  setFreq: (f: StopEventFreq) => void;
  lag: StopEventLag;
  setLag: (l: StopEventLag) => void;
}

export interface Track {
  key: string;
  name: string;
  short: string;  // on its switch in the track bar
  group: GroupKey;  // tracks of a group sit together; a gap between groups
  height: number;
  draw: (ctx: CanvasRenderingContext2D, width: number, height: number, view: View) => void;
  value?: (i: number, t?: number) => ReactNode;  // at second i (exact time t when hovering/cursor)
  // in the gutter, under the name; `sharedLegend`: the group's legend, shown on the first of
  // its tracks that is on
  legend?: ReactNode;
  sharedLegend?: boolean;
  // a row of its own under the track; `sharedBelow`: under the last of the group's tracks that is on
  below?: ReactNode;
  sharedBelow?: boolean;
  // optional DOM overlay aligned over the track's canvas (e.g. clickable row labels)
  overlay?: ReactNode;
}

export const GROUPS = {
  spectra: "Spectra",
  labels: "Labels",
  evidence: "Evidence",
  levels: "Levels",
  belief: "Speed",
  mode: "Mode",
  regime: "Regime",
  locin: "Localiser input",
  loc: "Localiser",
} as const;
export type GroupKey = keyof typeof GROUPS;

/** Track sets to switch to in one click: the tracks they show (null: all). */
export const PRESETS: {name: string; on: string[] | null}[] = [
  {name: "All", on: null},
  {name: "Speed", on: ["labels", "comb-tone", "comb-wheel", "rumble", "rumble-ar", "rumble-offset", "vib", "sway", "speed-smooth"]},
  {name: "Stops", on: ["audio", "labels", "stop-events", "stop-instances", "mode-label", "mode-filt", "mode-smooth", "mode-path"]},
];

const GUESS_H = 24;  // px: the localiser's best-guess row, under its probabilities
const PATTERN_ROW_H = 18;  // px: one row per stop pattern in the live pattern posterior heatmap

/** The rasters as tiles; the spectrograms' only once they have loaded. */
export interface RideTiles {
  spec?: Tiles;
  accel?: Tiles;
  speedFilt: Tiles;
  speedSmooth: Tiles;
  combTone: Tiles;
  combWheel: Tiles;
}

/** The tracks, top to bottom, built once per ride (independent of pan/zoom `view`). */
export function useTracks(ride: Ride, tiles: RideTiles,
                          combLabel: boolean, setCombLabel: (on: boolean) => void,
                          expandedPatterns: Set<string>, togglePattern: (key: string) => void,
                          seCtrl?: StopEventControls): Track[] {
  const {meta} = ride;
  const s = meta.series;
  const T = meta.T;
  const vMax = useMemo(() => {
    let m = 10;
    for (let i = 0; i < T; i++) m = Math.max(m, (s.v_smooth[i] ?? 0) + (s.v_smooth_sd[i] ?? 0), s.v_label[i] ?? 0, s.v_filt[i] ?? 0);
    return Math.ceil(m / 5) * 5;
  }, [s, T]);
  const speedBins = Math.round(vMax / meta.speed_post.dv) + 1;
  const argmax = (ps: number[]) => ps.reduce((b, p, k) => (p > ps[b] ? k : b), 0);
  const modeShort = ["moving", "stopped", "open chime", "open", "close chime", "closed"];

  return useMemo(() => {
    const colors = {smooth: cssVar("--accent"), filt: cssVar("--filt"), label: cssVar("--muted"), grid: cssVar("--line"),
      text: cssVar("--faint"), bad: cssVar("--bad"), good: cssVar("--good")};
    const yp = (h: number) => (x: number) => h - 2 - x * (h - 4);
    // frequency gridlines over a spectrogram (0 Hz at the bottom, fmax at the top), light on its dark colours
    const freqAxis = (ctx: CanvasRenderingContext2D, w: number, h: number, fmax: number, fs: number[], label: (f: number) => string) =>
      drawGrid(ctx, w, fs, (f) => h - (f / fmax) * h, label, "rgba(255,255,255,0.18)", "rgba(255,255,255,0.75)");
    // axis labels are plain numbers, with the unit on the top one only
    const unitOnTop = (values: number[], unit: string, scale = 1) => (v: number) =>
      v === Math.max(...values) ? `${v / scale} ${unit}` : `${v / scale}`;
    // speed grid rows: bin 0 standing at the bottom, bin k = k x dv m/s
    const beliefBins = Math.min(speedBins, meta.speed_post.bins);
    const beliefAxis = (ctx: CanvasRenderingContext2D, w: number, h: number) => {
      const y = (x: number) => h - (x / meta.speed_post.dv + 0.5) * (h / beliefBins);
      // 0 is the bottom row (standing); no line too close to the top edge to label
      const vs = Array.from({length: Math.floor(vMax / 10) + 1}, (_, k) => k * 10).filter((v) => y(v) >= 8);
      drawGrid(ctx, w, vs, y, unitOnTop(vs, "m/s"), colors.grid + "99", colors.text);
    };
    // speed lanes drawn as lines: 0 at the bottom, vMax at the top
    const ySpeed = (h: number) => (x: number) => h - 2 - (x / vMax) * (h - 4);
    const speedAxis = (ctx: CanvasRenderingContext2D, w: number, h: number) => {
      const vs = Array.from({length: Math.floor(vMax / 10) + 1}, (_, k) => k * 10).filter((v) => ySpeed(h)(v) >= 8);
      drawGrid(ctx, w, vs, ySpeed(h), unitOnTop(vs, "m/s"), colors.grid + "99", colors.text);
    };
    const vY = (h: number) => (x: number) => h - (x / meta.speed_post.dv + 0.5) * (h / beliefBins);

    // ---- what each line spectrum says about speed: the log-likelihood the HMM gets ----
    const llMax = meta.comb.ll_max, nb = meta.speed_post.bins;
    const llAt = (data: Uint8Array, i: number, k: number) => ((data[i * nb + k] - 128) / 127) * llMax;
    const combTrack = (key: string, name: string, short: string, data: Uint8Array, t: Tiles): Track => ({
      key, name, short, group: "evidence", height: 120, sharedLegend: true,
      legend: <>
        <span className="key"><i className="ramp" style={{background: rampCss()}} />−{llMax} … +{llMax} nats</span>
        <label className="check">
          <input type="checkbox" checked={combLabel} onChange={(e) => setCombLabel(e.target.checked)} />
          <Key color={colors.label}>labelled speed</Key>
        </label>
      </>,
      value: (i) => {
        if (i >= T) return null;
        let best = 1;
        for (let k = 2; k < nb; k++) if (data[i * nb + k] > data[i * nb + best]) best = k;
        const at = s.v_label[i];
        const fmt = (x: number) => `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(1)}`;
        return <>
          <span>
            peak {(best * meta.speed_post.dv).toFixed(1)} m/s {fmt(llAt(data, i, best))}</span>
          {at != null && at > 0 &&
            <span className="muted">
              at label {fmt(llAt(data, i, Math.min(Math.round(at / meta.speed_post.dv), nb - 1)))}</span>}
        </>;
      },
      draw: (ctx, w, h, view) => {
        drawTiles(ctx, w, h, view, t, beliefBins);
        beliefAxis(ctx, w, h);
        if (combLabel) drawLine(ctx, w, view, s.v_label, vY(h), {color: colors.label, width: 1.25});
      },
    });

    // ---- door chimes: the fraction of each second their partials are heard ----
    const chimeTrack = (open: number[], close: number[]): Track => {
      const edges = meta.chime_edges ?? [];
      const yy = (h: number) => (x: number) => h - 3 - x * (h - 6);
      return {
        key: "chimes", name: "Door tones", short: "Tones", group: "evidence", height: 70,
        legend: <>
          <Key color={DOOR_OPEN}>open chime</Key><Key color={DOOR_CLOSE}>close chime</Key>
          {edges.length > 0 && <span className="key muted">lines: the model's category edges</span>}
        </>,
        value: (i) => i >= T ? null : <>
          <span>open <b>{open[i].toFixed(2)}</b></span><span>close <b>{close[i].toFixed(2)}</b></span>
        </>,
        draw: (ctx, w, h, view) => {
          drawGrid(ctx, w, [0, ...edges, 1], yy(h), (v) => `${v}`, colors.grid, colors.text);
          drawLine(ctx, w, view, close, yy(h), {color: DOOR_CLOSE, width: 1.25});
          drawLine(ctx, w, view, open, yy(h), {color: DOOR_OPEN, width: 1.25});
        },
      };
    };

    // ---- levels against the curve the model expects them on ----
    const levelTrack = (key: string, name: string, short: string, x: (number | null)[],
                        curveAt: (i: number) => LevelCurve | null): Track => {
      const modelMode = (i: number) => s.mode_path?.[i] ?? argmax(s.mode_smooth[i]);
      const exp = (i: number, v: number | null, mode?: number) => {
        const c = curveAt(i);
        return c && v != null ? levelMean(c, v, mode) : null;
      };
      const expSmooth = s.v_smooth.map((v, i) => exp(i, v, modelMode(i)));
      const expLo = Array.from({length: T}, (_, i) => { const e = exp(i, s.v_label[i], s.mode_label[i]); return e == null ? null : e - curveAt(i)!.sd; });
      const expHi = Array.from({length: T}, (_, i) => { const e = exp(i, s.v_label[i], s.mode_label[i]); return e == null ? null : e + curveAt(i)!.sd; });
      const lo = robustRange(x, (i) => exp(i, s.v_label[i], s.mode_label[i]), curveAt, T);
      const y = (h: number) => (val: number) => h - 3 - ((val - lo[0]) / (lo[1] - lo[0])) * (h - 6);
      return {
        key, name, short, group: "levels", height: 90, sharedLegend: true,
        legend: <>
          <Key color={colors.smooth}>measured</Key>
          <Key color={colors.label + "55"} square>expected: label ± sd</Key>
          <Key color={colors.filt} dashed>expected: model</Key>
        </>,
        value: (i) => {
          if (x[i] == null) return "–";
          const c = curveAt(i), e = exp(i, s.v_label[i], s.mode_label[i]);
          return <>
            <span>{x[i]!.toFixed(1)} dB</span>
            {c == null ? <span className="muted">not used</span>
              : e != null && <span className="muted">
                z {((x[i]! - e) / c.sd >= 0 ? "+" : "−") + Math.abs((x[i]! - e) / c.sd).toFixed(1)}</span>}
          </>;
        },
        draw: (ctx, w, h, view) => {
          const yy = y(h);
          const step = niceStep(lo[1] - lo[0]);
          const vals: number[] = [];
          for (let v = Math.ceil(lo[0] / step) * step; v <= lo[1]; v += step) vals.push(v);
          drawGrid(ctx, w, vals, yy, (v) => (v === vals[vals.length - 1] ? `${v} dB` : `${v}`), colors.grid, colors.text);
          drawBand(ctx, w, view, (i) => expLo[i], (i) => expHi[i], T, yy, colors.label + "38");
          drawLine(ctx, w, view, expSmooth, yy, {color: colors.filt, width: 1.25, dash: [4, 3]});
          drawLine(ctx, w, view, x, yy, {color: colors.smooth + "55", width: 1});  // faint where it doesn't count
          drawLine(ctx, w, view, x, yy, {color: colors.smooth, width: 1.25, where: (i) => curveAt(i) != null});
        },
      };
    };

    // ---- AR(1) rumble innovation: (x_t - off) - phi * (x_{t-1} - off) vs mu_t - phi * mu_{t-1} ----
    const rumbleArTrack = (x: (number | null)[], c: LevelCurve, off: number): Track => {
      const phi = c.ar_phi!;
      const sd = c.ar_sd ?? c.sd;
      const modelMode = (i: number) => s.mode_path?.[i] ?? argmax(s.mode_smooth[i]);
      const muLab = Array.from({length: T}, (_, i) => s.v_label[i] != null ? levelMean(c, s.v_label[i]!, s.mode_label[i]) - off : null);
      const muMod = Array.from({length: T}, (_, i) => s.v_smooth[i] != null ? levelMean(c, s.v_smooth[i]!, modelMode(i)) - off : null);
      const meas: (number | null)[] = Array.from({length: T}, (_, i) =>
        i > 0 && x[i] != null && x[i - 1] != null ? (x[i]! - off) - phi * (x[i - 1]! - off) : null);
      // 5 s centred moving average cancels the negative lag-1 jitter (rho[1] ~ -0.2) so trends
      // and departure/braking steps stand out when zoomed out; raw 1 s stays faint behind it
      const smooth5 = (arr: (number | null)[]): (number | null)[] =>
        Array.from({length: T}, (_, i) => {
          let sum = 0, n = 0;
          for (let j = Math.max(0, i - 2); j <= Math.min(T - 1, i + 2); j++) {
            if (arr[j] != null) { sum += arr[j]!; n++; }
          }
          return n >= 3 ? sum / n : null;
        });
      const meas5 = smooth5(meas);
      const expLab: (number | null)[] = Array.from({length: T}, (_, i) =>
        i > 0 && muLab[i] != null && muLab[i - 1] != null ? muLab[i]! - phi * muLab[i - 1]! : null);
      const expMod: (number | null)[] = Array.from({length: T}, (_, i) =>
        i > 0 && muMod[i] != null && muMod[i - 1] != null ? muMod[i]! - phi * muMod[i - 1]! : null);
      const expLo = expLab.map((e) => (e == null ? null : e - sd));
      const expHi = expLab.map((e) => (e == null ? null : e + sd));
      const arCurve: LevelCurve = {...c, sd};
      const lo = robustRange(meas5, (i) => expLab[i], () => arCurve, T);
      const y = (h: number) => (val: number) => h - 3 - ((val - lo[0]) / (lo[1] - lo[0])) * (h - 6);
      const fmtSigned = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(1)}`;
      return {
        key: "rumble-ar", name: "Rumble AR(1) step", short: "Rmb AR", group: "levels", height: 90,
        legend: <>
          <Key color={colors.smooth}>5 s avg</Key>
          <Key color={colors.smooth + "45"}>1 s raw</Key>
          <Key color={colors.label + "55"} square>label ± {sd.toFixed(1)} dB</Key>
          <Key color={colors.filt} dashed>model</Key>
          <span className="key muted">φ {phi.toFixed(2)}{c.ar_weight != null ? ` · w ${c.ar_weight.toFixed(2)}` : ""}</span>
        </>,
        value: (i) => {
          if (meas[i] == null) return "–";
          const e = expLab[i];
          return <>
            <span>{fmtSigned(meas[i]!)} dB</span>
            {meas5[i] != null && <span className="muted">5s {fmtSigned(meas5[i]!)}</span>}
            {e != null && <span className="muted">z {fmtSigned((meas[i]! - e) / sd)}</span>}
          </>;
        },
        draw: (ctx, w, h, view) => {
          const yy = y(h);
          const step = niceStep(lo[1] - lo[0]);
          const vals: number[] = [];
          for (let v = Math.ceil(lo[0] / step) * step; v <= lo[1]; v += step) vals.push(v);
          drawGrid(ctx, w, vals, yy, (v) => (v === vals[vals.length - 1] ? `${v} dB` : `${v}`), colors.grid, colors.text);
          drawLine(ctx, w, view, meas, yy, {color: colors.smooth + "30", width: 0.75});
          drawBand(ctx, w, view, (i) => expLo[i], (i) => expHi[i], T, yy, colors.label + "40");
          drawLine(ctx, w, view, meas5, yy, {color: colors.smooth, width: 1.5});
          drawLine(ctx, w, view, expMod, yy, {color: colors.filt, width: 1.5, dash: [4, 3]});
        },
      };
    };

    // ---- rumble gain offset: causal live tracker vs whole-recording smoothed offset ----
    const rumbleOffsetTrack = (liveOff: (number | null)[] | undefined, smoothOff: number | null | undefined): Track => {
      const vals: number[] = [];
      if (smoothOff != null) vals.push(smoothOff);
      if (liveOff) for (const v of liveOff) if (v != null) vals.push(v);
      let lo = vals.length ? Math.min(...vals) : -60;
      let hi = vals.length ? Math.max(...vals) : -40;
      const pad = Math.max(2, (hi - lo) * 0.15);
      lo -= pad;
      hi += pad;
      const y = (h: number) => (val: number) => h - 3 - ((val - lo) / (hi - lo)) * (h - 6);
      const smoothLine = smoothOff != null ? Array.from({length: T}, () => smoothOff) : null;
      return {
        key: "rumble-offset", name: "Rumble offset", short: "Rmb off", group: "levels", height: 64,
        legend: <>
          {liveOff && <Key color={colors.filt}>live (causal)</Key>}
          {smoothOff != null && <Key color={colors.smooth} dashed>smoothed</Key>}
        </>,
        value: (i) => <>
          {liveOff && (liveOff[i] != null
            ? <span>live <b>{liveOff[i]!.toFixed(1)} dB</b></span>
            : <span className="muted">live not locked</span>)}
          {smoothOff != null && <span className="muted">smoothed {smoothOff.toFixed(1)} dB</span>}
        </>,
        draw: (ctx, w, h, view) => {
          const yy = y(h);
          const step = niceStep(hi - lo);
          const ticks: number[] = [];
          for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) ticks.push(v);
          drawGrid(ctx, w, ticks, yy, (v) => (v === ticks[ticks.length - 1] ? `${v} dB` : `${v}`), colors.grid, colors.text);
          if (smoothLine) drawLine(ctx, w, view, smoothLine, yy, {color: colors.smooth, width: 1.25, dash: [4, 3]});
          if (liveOff) drawLine(ctx, w, view, liveOff, yy, {color: colors.filt, width: 1.5});
        },
      };
    };

    const doorLegend = <>
      <Key color={DOOR_OPEN}>opening starts</Key><Key color={DOOR_OPEN} dashed>opening ends</Key>
      <Key color={DOOR_CLOSE}>closing starts</Key><Key color={DOOR_CLOSE} dashed>closing ends</Key>
    </>;
    const guessColors = {wrong: cssVar("--loc-wrong"), confident: cssVar("--bad") + "66"};
    const guessText = (g: {station: string; dir: string}) => `${stationCode(g.station)} ${g.dir === "south" ? "SB" : "NB"}`;
    const guessLegend = <span className="legend-row">
      <Key color={cssVar("--surface-2")} square>right</Key>
      <Key color={guessColors.wrong} square>wrong</Key>
      <Key color={guessColors.confident} square>confidently wrong</Key>
    </span>;
    const modeLegend = <span className="legend-row">{MODE_SHORT.map((name, k) => <Key key={name} color={MODE_COLORS[k]} square>{name}</Key>)}</span>;
    const modeFiltTiles = makeStackTiles(s.mode_filt, MODE_COLORS, 44);
    const modeSmoothTiles = makeStackTiles(s.mode_smooth, MODE_COLORS, 44);
    // standing, then the regimes in model/states.py's order, coloured as on the dynamics page
    const regimeShort = ["standing", ...(meta.regime_names ?? [])];
    const regimeColors = [cssVar("--line-strong"), cssVar("--reg-0"), cssVar("--reg-1"), cssVar("--reg-2"), cssVar("--reg-3")];
    const regimeLegend = <span className="legend-row">{regimeShort.map((name, k) => <Key key={name} color={regimeColors[k]} square>{name}</Key>)}</span>;
    const regimeStack = (key: string, name: string, short: string, ps: number[][]): Track => {
      const stackTiles = makeStackTiles(ps, regimeColors, 44);
      return {
        key, name, short, group: "regime", height: 44, below: regimeLegend, sharedBelow: true,
        value: (i) => { const k = argmax(ps[i]); return `${regimeShort[k]} ${ps[i][k].toFixed(2)}`; },
        draw: (ctx, w, h, view) => drawTiles(ctx, w, h, view, stackTiles),
      };
    };
    // stops, an x at each, and the distance between each two in a row (`m[k]`:
    // between k and k + 1); the value: which stop, or which two the mouse is between
    const km = (m: number | null | undefined) => (m == null ? null : `${(m / 1000).toFixed(2)} km`);
    const stopsTrack = (key: string, name: string, short: string, ts: number[], m: (number | null)[] | undefined,
                        color: string): Track => ({
      key, name, short, group: "locin", height: 28,
      value: (i) => {
        const k = ts.filter((t) => Math.floor(t) <= i).length;  // stops up to second i
        if (k > 0 && Math.floor(ts[k - 1]) === i) return <>stop <b>{k}</b> of {ts.length}</>;
        if (k === 0 || k === ts.length) return <>{k} of {ts.length} so far</>;
        return <>{k} → {k + 1}{m && m[k - 1] != null && <>: <b>{km(m[k - 1])}</b></>}</>;
      },
      draw: (ctx, w, h, view) => drawCrosses(ctx, w, h, view, ts, color, m?.map(km), colors.text)});
    const truth = meta.true_stops;
    const locStops = meta.loc_stops ?? meta.loc_openings ?? [];
    const holds = meta.holds ?? [];
    const hasManual = meta.stops.some((st) => st.t_arrive_manual != null || st.t_depart_manual != null);
    const labelColor = cssVar("--text");
    const labelsLegend = <span className="legend-row">
      <Key color={labelColor}>speed</Key>
      <Key color={labelColor + "55"} dashed>unconfident</Key>
      <Key color={colors.smooth + "33"} square>station stop</Key>
      <Key color={HOLD_COLOR + "44"} square>hold</Key>
      <Key color={DOOR_OPEN}>open start</Key>
      <Key color={DOOR_OPEN} dashed>open end</Key>
      <Key color={DOOR_CLOSE}>close start</Key>
      <Key color={DOOR_CLOSE} dashed>close end</Key>
      <Key color={colors.smooth}>wheel stop</Key>
      <Key color={colors.smooth} dashed>wheel start</Key>
      {hasManual && <>
        <Key color={WHEEL_MANUAL}>manual stop</Key>
        <Key color={WHEEL_MANUAL} dashed>manual start</Key>
      </>}
    </span>;
    const tracksOut: Track[] = [
      {key: "audio", name: "Audio", short: "Audio", group: "spectra", height: 150, legend: doorLegend, sharedLegend: true,
        draw: (ctx, w, h, view) => {
          if (tiles.spec) drawTiles(ctx, w, h, view, tiles.spec); else drawLoading(ctx, w, h, MAGMA);
          freqAxis(ctx, w, h, meta.spec.fmax, [0, 1000, 2000, 3000, 4000], unitOnTop([0, 1000, 2000, 3000, 4000], "kHz", 1000));
          drawEvents(ctx, w, h, view, meta.events);
        }},
      {key: "accel", name: "Accelerometer", short: "Accel", group: "spectra", height: 110, legend: doorLegend, sharedLegend: true,
        draw: (ctx, w, h, view) => {
          if (tiles.accel) drawTiles(ctx, w, h, view, tiles.accel); else drawLoading(ctx, w, h, MAGMA);
          freqAxis(ctx, w, h, meta.accel.fmax, [0, 10, 20, 30, 40], unitOnTop([0, 10, 20, 30, 40], "Hz"));
          drawEvents(ctx, w, h, view, meta.events);
        }},
      {key: "labels", name: "Labels", short: "Labels", group: "labels", height: 120, below: labelsLegend, sharedBelow: true,
        value: (i) => {
          if (i >= T) return null;
          const v = s.v_label[i];
          const conf = s.v_label_confident[i] > 0;
          const src = s.v_label_source?.[i];
          const mode = s.mode_label[i];
          return <>
            <span>
              {v != null ? <><b>{v.toFixed(1)}</b> m/s</> : "–"}
              {src ? <span className="muted"> · {src}</span> : null}
              {v != null && !conf ? <span className="muted"> (unconf)</span> : null}
            </span>
            {mode >= 0 && <span className="muted">{modeShort[mode]}</span>}
          </>;
        },
        draw: (ctx, w, h, view) => {
          drawLabelRegions(ctx, w, h, view, meta.stops, holds);
          speedAxis(ctx, w, h);
          drawEvents(ctx, w, h, view, meta.events);
          drawWheelAndHoldEvents(ctx, w, h, view, meta.stops, holds);
          const yy = ySpeed(h);
          drawLine(ctx, w, view, s.v_label, yy, {color: labelColor + "55", width: 1.25, dash: [3, 3]});
          drawLine(ctx, w, view, s.v_label, yy, {color: labelColor, width: 1.75, where: (i) => s.v_label_confident[i] > 0});
        }},
      ...(meta.stop_events && seCtrl ? [(() => {
        const seMap = meta.stop_events!;
        const freq = seCtrl.freq;
        const effLag: StopEventLag = freq === "1hz" && seCtrl.lag !== "smooth" ? "filt" : seCtrl.lag;
        const methodKey = `${freq}_${effLag}`;
        const detected = seMap[methodKey] ?? seMap["10hz_smooth"] ?? seMap["1hz_smooth"] ?? [];
        const lagOptions: {id: StopEventLag; label: string}[] = [
          {id: "filt", label: "0 s (filt)"},
          {id: "lag1s", label: "1 s"},
          {id: "lag2s", label: "2 s"},
          {id: "lag3s", label: "3 s"},
          {id: "smooth", label: "Smooth"},
        ];
        const kindLabel: Record<DetectedStopEventKind, string> = {
          wheel_stop: "wheel stop",
          open_start: "open start",
          open_end: "open end",
          close_start: "close start",
          close_end: "close end",
          wheel_start: "wheel start",
        };
        const refTimes: Record<DetectedStopEventKind, number[]> = {
          wheel_stop: [], open_start: [], open_end: [], close_start: [], close_end: [], wheel_start: [],
        };
        for (const st of meta.stops) {
          if (st.t_arrive != null) refTimes.wheel_stop.push(st.t_arrive);
          if (st.t_open != null) refTimes.open_start.push(st.t_open);
          if (st.t_open_end != null) refTimes.open_end.push(st.t_open_end);
          if (st.t_close != null) refTimes.close_start.push(st.t_close);
          if (st.t_close_end != null) refTimes.close_end.push(st.t_close_end);
          if (st.t_depart != null) refTimes.wheel_start.push(st.t_depart);
        }
        for (const hd of holds) {
          refTimes.wheel_stop.push(hd.t_start);
          refTimes.wheel_start.push(hd.t_end);
        }
        for (const ev of meta.events) {
          const mapK: Record<string, DetectedStopEventKind> = {
            open: "open_start", open_end: "open_end", close: "close_start", close_end: "close_end",
          };
          const k = mapK[ev.kind];
          if (k && !refTimes[k].some((x) => Math.abs(x - ev.t) < 0.5)) refTimes[k].push(ev.t);
        }
        const activeLabel = `${freq === "10hz" ? "10 Hz" : "1 Hz"} · ${
          effLag === "smooth" ? "smooth" : effLag === "filt" ? "filter" : `lag ${effLag.slice(3)}`
        }`;
        const stopEventsBar = (
          <div className="stop-events-bar" onPointerDown={(e) => e.stopPropagation()}>
            <span className="se-label">Rate</span>
            <div className="segmented" role="group" aria-label="Stop-event rate">
              {(["1hz", "10hz"] as StopEventFreq[]).map((f) => (
                <button key={f} aria-pressed={freq === f} onClick={() => seCtrl.setFreq(f)}>
                  {f === "10hz" ? "10 Hz" : "1 Hz"}
                </button>
              ))}
            </div>
            <span className="se-label">Lag</span>
            <div className="segmented" role="group" aria-label="Stop-event lag">
              {lagOptions.map((opt) => {
                const key = `${freq}_${opt.id}`;
                const available = key in seMap;
                return (
                  <button key={opt.id} disabled={!available} aria-pressed={effLag === opt.id}
                          onClick={() => seCtrl.setLag(opt.id)}>
                    {opt.label}
                  </button>
                );
              })}
            </div>
          </div>
        );
        const stopEventsBelow = meta.stop_instances
          ? stopEventsBar
          : <div className="stop-events-below">{stopEventsBar}{labelsLegend}</div>;
        return {
          key: "stop-events", name: "Stop events", short: "Events", group: "labels", height: 56,
          legend: <span className="muted">{activeLabel} ({detected.length})</span>,
          below: stopEventsBelow, sharedBelow: !meta.stop_instances,
          value: (i: number, tExact?: number) => {
            const tNow = tExact ?? (i + 0.5);
            let best: (typeof detected)[number] | null = null;
            let bestD = 1.5;
            for (const e of detected) {
              const d = Math.abs(e.t - tNow);
              if (d < bestD) { bestD = d; best = e; }
            }
            if (!best) return <span className="muted">–</span>;
            let errStr: string | null = null;
            let nearD = 5.0;
            for (const rt of refTimes[best.k]) {
              const d = Math.abs(best.t - rt);
              if (d < nearD) {
                nearD = d;
                const diff = best.t - rt;
                errStr = `${diff >= 0 ? "+" : "−"}${Math.abs(diff).toFixed(2)} s`;
              }
            }
            const lat = best.td - best.t;
            return <>
              <span><b>{kindLabel[best.k]}</b>{errStr != null && <span className="muted"> ({errStr})</span>}</span>
              {lat > 0.05 && <span className="muted">detect +{lat.toFixed(2)} s</span>}
            </>;
          },
          draw: (ctx, w, h, view) => drawDetectedStopEvents(ctx, w, h, view, detected),
        } satisfies Track;
      })()] : []),
      ...(meta.stop_instances ? [(() => {
        const insts = meta.stop_instances!;
        const nSt = insts.filter((x) => x.status !== "outside" && x.kind === "station").length;
        const nHd = insts.filter((x) => x.status !== "outside" && x.kind === "hold").length;
        const nFp = insts.filter((x) => x.status === "fp").length;
        const fmtErr = (x: number | null) => (x == null ? null : `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(2)} s`);
        return {
          key: "stop-instances", name: "Stop instances", short: "Instances", group: "labels", height: 48,
          legend: <span className="muted">{nSt} st · {nHd} hold{nFp > 0 ? ` · ${nFp} FP` : ""}</span>,
          below: labelsLegend, sharedBelow: true,
          value: (i: number, tExact?: number) => {
            const tNow = tExact ?? (i + 0.5);
            const hit = insts.find((x) => x.lo != null && x.hi != null && tNow >= x.lo - 1.0 && tNow <= x.hi + 1.0);
            if (!hit) return <span className="muted">–</span>;
            const sErr = fmtErr(hit.start_err_settled);
            const eErr = fmtErr(hit.end_err_settled);
            return <>
              <span>
                <b>{hit.kind}</b>
                {hit.status === "fp" && <span style={{color: colors.bad}}> · FP</span>}
                {hit.status === "outside" && <span className="muted"> · outside</span>}
                {hit.place ? <span className="muted"> · {stationCode(hit.place)}</span> : null}
              </span>
              <span className="muted">
                {sErr != null ? `start ${sErr}` : ""}
                {sErr != null && eErr != null ? " · " : ""}
                {eErr != null ? `end ${eErr}` : ""}
                {sErr == null && eErr == null && hit.dist_m != null ? `${Math.round(hit.dist_m)} m` : ""}
                {hit.merges > 0 ? ` · ${hit.merges}m` : ""}
              </span>
            </>;
          },
          draw: (ctx, w, h, view) => drawStopInstances(ctx, w, h, view, insts),
        } satisfies Track;
      })()] : []),
      combTrack("comb-tone", "Motor tone says", "Tone", ride.combTone, tiles.combTone),
      combTrack("comb-wheel", "Wheel lines say", "Wheel", ride.combWheel, tiles.combWheel),
      ...(s.open_chime && s.close_chime ? [chimeTrack(s.open_chime, s.close_chime)] : []),
      levelTrack("rumble", "Rumble level", "Rumble", meta.levels.rumble.x, () => meta.levels.rumble.curve),
      ...(meta.levels.rumble.curve?.ar_phi && meta.levels.rumble.offset != null
        ? [rumbleArTrack(meta.levels.rumble.x, meta.levels.rumble.curve, meta.levels.rumble.offset)] : []),
      ...(meta.levels.rumble.offset != null || meta.levels.rumble.offset_live
        ? [rumbleOffsetTrack(meta.levels.rumble.offset_live, meta.levels.rumble.offset)] : []),
      ...(meta.levels.vib ? [levelTrack("vib", "Vibration 2–10 Hz", "Vib", meta.levels.vib.x,
        (i) => (s.phone[i] === 0 ? meta.levels.vib!.curve : null))] : []),
      ...(meta.levels.sway ? [levelTrack("sway", "Sway 0.5–1.5 Hz", "Sway", meta.levels.sway.x,
        (i) => (s.phone[i] === 0 ? meta.levels.sway!.curve
          : s.phone[i] === 1 ? (meta.levels.sway!.curve_held ?? null) : null))] : []),
      {key: "speed-filt", name: "Speed belief, filtered", short: "Filt", group: "belief", height: 120,
        value: (i) => <Interval mean={s.v_filt[i]} lo={s.v_filt_lo[i]} hi={s.v_filt_hi[i]} />,
        draw: (ctx, w, h, view) => { drawTiles(ctx, w, h, view, tiles.speedFilt, beliefBins); beliefAxis(ctx, w, h); }},
      {key: "speed-smooth", name: "Speed belief, smoothed", short: "Smooth", group: "belief", height: 120,
        value: (i) => <Interval mean={s.v_smooth[i]} lo={s.v_smooth_lo[i]} hi={s.v_smooth_hi[i]} />,
        draw: (ctx, w, h, view) => { drawTiles(ctx, w, h, view, tiles.speedSmooth, beliefBins); beliefAxis(ctx, w, h); }},
      ...(s.v_path ? [{key: "speed-path", name: "Speed, most likely path", short: "Path", group: "belief", height: 90,
        value: (i: number) => <>{s.v_path![i].toFixed(1)} m/s</>,
        draw: (ctx: CanvasRenderingContext2D, w: number, h: number, view: View) => {
          speedAxis(ctx, w, h);
          drawLine(ctx, w, view, s.v_path!, ySpeed(h), {color: colors.smooth, width: 1.5});
        }} satisfies Track] : []),
      {key: "mode-label", name: "Mode, labelled", short: "Label", group: "mode", height: 36, below: modeLegend, sharedBelow: true,
        value: (i) => (s.mode_label[i] >= 0 ? modeShort[s.mode_label[i]] : "–"),
        draw: (ctx, w, h, view) => drawStrip(ctx, w, h, view, s.mode_label, MODE_COLORS)},
      {key: "mode-filt", name: "Mode, filtered", short: "Filt", group: "mode", height: 44, below: modeLegend, sharedBelow: true,
        value: (i) => { const k = argmax(s.mode_filt[i]); return `${modeShort[k]} ${s.mode_filt[i][k].toFixed(2)}`; },
        draw: (ctx, w, h, view) => drawTiles(ctx, w, h, view, modeFiltTiles)},
      {key: "mode-smooth", name: "Mode, smoothed", short: "Smooth", group: "mode", height: 44, below: modeLegend, sharedBelow: true,
        value: (i) => { const k = argmax(s.mode_smooth[i]); return `${modeShort[k]} ${s.mode_smooth[i][k].toFixed(2)}`; },
        draw: (ctx, w, h, view) => drawTiles(ctx, w, h, view, modeSmoothTiles)},
      ...(s.mode_path ? [{key: "mode-path", name: "Mode, most likely path", short: "Path", group: "mode", height: 36,
        value: (i: number) => modeShort[s.mode_path![i]],
        below: modeLegend, sharedBelow: true,
        draw: (ctx: CanvasRenderingContext2D, w: number, h: number, view: View) => drawStrip(ctx, w, h, view, s.mode_path!, MODE_COLORS)} satisfies Track] : []),
      ...(s.regime_filt && s.regime_smooth && s.regime_path ? [
        regimeStack("regime-filt", "Regime, filtered", "Filt", s.regime_filt),
        regimeStack("regime-smooth", "Regime, smoothed", "Smooth", s.regime_smooth),
        {key: "regime-path", name: "Regime, most likely path", short: "Path", group: "regime", height: 36,
          value: (i: number) => regimeShort[s.regime_path![i]], below: regimeLegend, sharedBelow: true,
          draw: (ctx: CanvasRenderingContext2D, w: number, h: number, view: View) => drawStrip(ctx, w, h, view, s.regime_path!, regimeColors)} satisfies Track,
      ] : []),
      ...(truth ? [stopsTrack("loc-in-truth", "Stops, labelled", "Truth", truth.map((o) => o.t),
        truth.slice(1).map((o) => o.m), colors.label)] : []),
      stopsTrack("loc-in-live", "Stops, live", "Live", locStops, meta.loc_stops_m, colors.text),
      ...(meta.loc_stops_hindsight ? [stopsTrack("loc-in-hindsight", "Stops, hindsight", "Hindsight", meta.loc_stops_hindsight,
        meta.loc_stops_hindsight_m, colors.text)] : []),
      {key: "loc", name: "Localiser, live", short: "Localiser", group: "loc", height: meta.loc_guesses ? 80 + GUESS_H : 80,
        below: meta.loc_guesses ? guessLegend : undefined,
        value: (i) => {
          const g = meta.loc_guesses?.find((g) => i >= g.t0 && i < g.t1);
          return <>
            <Key color={colors.good}>P(truth) <span className="v">{s.loc_p_true[i].toFixed(2)}</span></Key>
            {s.loc_p_wrong
              ? <Key color={colors.bad}>P(top wrong guess) <span className="v">{s.loc_p_wrong[i].toFixed(2)}</span></Key>
              : <Key color={colors.label}>P(best guess) <span className="v">{s.loc_p_best[i].toFixed(2)}</span></Key>}
            {g && <span className="key">best guess: <b>{guessText(g)}</b>&nbsp;{g.status === "confident" ? "confidently wrong" : g.status}</span>}
          </>;
        },
        draw: (ctx, w, h, view) => {
          // the probabilities, and under them (if the run has it) the best guess as a row of
          // blocks, one per stretch of one guess and status
          const hp = meta.loc_guesses ? h - GUESS_H : h;
          const y = yp(hp);
          drawGrid(ctx, w, [0, 0.5, 1], y, (x) => `${x}`, colors.grid, colors.text);
          ctx.save(); ctx.setLineDash([4, 3]); ctx.strokeStyle = colors.text;
          ctx.beginPath(); ctx.moveTo(0, y(0.9)); ctx.lineTo(w, y(0.9)); ctx.stroke(); ctx.restore();
          ctx.fillStyle = colors.text;
          for (const t of locStops) if (t >= view.t0 && t <= view.t1) ctx.fillRect(xOf(t, view, w) - 0.5, 0, 1.5, 6);
          drawLine(ctx, w, view, s.loc_p_wrong ?? s.loc_p_best, y, {color: s.loc_p_wrong ? colors.bad : colors.label, width: 1.25});
          drawLine(ctx, w, view, s.loc_p_true, y, {color: colors.good, width: 1.75});
          if (!meta.loc_guesses) return;
          // each block named where it starts (or at the view's edge); a name that doesn't fit
          // before the next block is left out
          const fill = {right: cssVar("--surface-2"), wrong: guessColors.wrong, confident: guessColors.confident};
          ctx.fillStyle = colors.grid;
          ctx.fillRect(0, hp, w, 1);
          ctx.font = "600 11px " + cssVar("--sans");
          ctx.textBaseline = "middle";
          const shown = meta.loc_guesses.filter((g) => g.t1 > view.t0 && g.t0 < view.t1);
          for (const [k, g] of shown.entries()) {
            const x0 = Math.max(xOf(g.t0, view, w), 0), x1 = Math.min(xOf(g.t1, view, w), w);
            ctx.fillStyle = fill[g.status];
            ctx.fillRect(x0, hp + 1, Math.max(x1 - x0, 0.5), GUESS_H - 1);
            ctx.fillStyle = colors.grid;
            ctx.fillRect(x0, hp + 1, 1, GUESS_H - 1);
            const text = guessText(g), next = k + 1 < shown.length ? Math.max(xOf(shown[k + 1].t0, view, w), 0) : w;
            if (x0 + 4 + ctx.measureText(text).width <= next - 2) {
              ctx.fillStyle = g.status === "right" ? colors.text : cssVar("--text");
              ctx.fillText(text, x0 + 4, hp + 1 + (GUESS_H - 1) / 2);
            }
          }
        }},
      ...(meta.loc_patterns && meta.loc_patterns.names.length ? [(() => {
        const lp = meta.loc_patterns!;
        const M = lp.names.length;
        // Group patterns sharing (name, unknown); order NB first then SB, alphabetical within each direction, Unknown last
        const isNB = (name: string) => name.endsWith(" NB");
        interface PatGroup { key: string; name: string; unknown: boolean; members: number[]; p: number[] }
        const byKey = new Map<string, {name: string; unknown: boolean; members: number[]}>();
        for (let m = 0; m < M; m++) {
          const key = `${lp.unknown[m] ? "u" : "k"}:${lp.names[m]}`;
          let g = byKey.get(key);
          if (!g) { g = {name: lp.names[m], unknown: lp.unknown[m], members: []}; byKey.set(key, g); }
          g.members.push(m);
        }
        const groups: PatGroup[] = [...byKey.entries()]
          .sort(([, a], [, b]) => {
            const da = isNB(a.name) ? 0 : 1, db = isNB(b.name) ? 0 : 1;
            if (da !== db) return da - db;
            const ua = a.unknown ? 1 : 0, ub = b.unknown ? 1 : 0;
            if (ua !== ub) return ua - ub;
            return a.name.localeCompare(b.name);
          })
          .map(([key, g]) => ({
            key, ...g,
            p: lp.p.map((row) => g.members.reduce((sum, m) => sum + row[m], 0)),
          }));
        const subLabel = (m: number, idx: number): string => {
          const ex = lp.extra?.[m];
          if (ex && ex.length > 0) {
            return "+ " + ex.map((st) => (ex.length <= 2 ? st : stationCode(st))).join(", ");
          }
          const end = lp.ends?.[m];
          if (end) return `${stationCode(end[0])}→${stationCode(end[1])}`;
          return `#${idx + 1}`;
        };
        interface DisplayRow {
          id: string;
          label: string;
          unknown: boolean;
          sub: boolean;
          toggleKey?: string;
          expanded?: boolean;
          p: number[];  // [K] posterior at each step lp.t[k]
        }
        const rows: DisplayRow[] = [];
        for (const g of groups) {
          const multi = g.members.length > 1;
          const open = multi && expandedPatterns.has(g.key);
          rows.push({
            id: g.key,
            label: multi ? `${g.name} (${g.members.length})` : g.name,
            unknown: g.unknown,
            sub: false,
            toggleKey: multi ? g.key : undefined,
            expanded: open,
            p: g.p,
          });
          if (open) {
            // Order sub-patterns by fewest extra stops first, then alphabetically
            const ordered = [...g.members].sort((a, b) => {
              const la = lp.extra?.[a]?.length ?? 0, lb = lp.extra?.[b]?.length ?? 0;
              if (la !== lb) return la - lb;
              return subLabel(a, 0).localeCompare(subLabel(b, 0));
            });
            ordered.forEach((m, idx) => {
              rows.push({
                id: `${g.key}:${m}`,
                label: subLabel(m, idx),
                unknown: g.unknown,
                sub: true,
                p: lp.p.map((row) => row[m]),
              });
            });
          }
        }
        const R = rows.length;
        const stepAt = (t: number) => {
          let k = 0;
          while (k + 1 < lp.t.length && lp.t[k + 1] <= t) k++;
          return k;
        };
        return {
          key: "loc-patterns", name: "Stop patterns, live", short: "Patterns", group: "loc",
          height: R * PATTERN_ROW_H,
          legend: <span className="key"><i className="ramp" style={{background: bluesCss()}} />0 … 1</span>,
          value: (i: number) => {
            const k = stepAt(i);
            const order = groups.map((g) => [g.p[k], g] as const).sort((a, b) => b[0] - a[0]);
            const top = order.filter(([p], idx) => idx === 0 || (idx < 3 && p >= 0.02));
            return <>{top.map(([p, g]) => <span key={g.key}>{g.name} <b>{p.toFixed(2)}</b></span>)}</>;
          },
          overlay: (
            <div className="pat-labels">
              {rows.map((r) => (
                <div className="pat-row" style={{height: PATTERN_ROW_H}} key={r.id}>
                  {r.toggleKey ? (
                    <button
                      type="button"
                      className={r.unknown ? "pat-pill pat-toggle pat-unk" : "pat-pill pat-toggle"}
                      aria-expanded={r.expanded}
                      onPointerDown={(e) => e.stopPropagation()}
                      onClick={(e) => { e.stopPropagation(); togglePattern(r.toggleKey!); }}
                    >
                      {r.label}
                    </button>
                  ) : (
                    <span className={`pat-pill${r.sub ? " pat-sub" : ""}${r.unknown ? " pat-unk" : ""}`}>
                      {r.label}
                    </span>
                  )}
                </div>
              ))}
            </div>
          ),
          draw: (ctx: CanvasRenderingContext2D, w: number, h: number, view: View) => {
            const dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
            const lut = dark ? BLUES_DARK : BLUES;
            const rowH = h / R;
            for (let k = 0; k < lp.t.length; k++) {
              const t0 = lp.t[k], t1 = k + 1 < lp.t.length ? lp.t[k + 1] : T;
              if (t1 <= view.t0 || t0 >= view.t1) continue;
              const x0 = Math.max(xOf(t0, view, w), 0), x1 = Math.min(xOf(t1, view, w), w);
              const bw = Math.max(x1 - x0, 0.5) + 0.3;
              for (let r = 0; r < R; r++) {
                ctx.fillStyle = lutRgb(lut, rows[r].p[k]);
                ctx.fillRect(x0, r * rowH, bw, rowH);
              }
            }
            // vertical update marks at each live stop
            ctx.fillStyle = colors.grid + "99";
            for (let k = 1; k < lp.t.length; k++) {
              const t = lp.t[k];
              if (t >= view.t0 && t <= view.t1) ctx.fillRect(Math.round(xOf(t, view, w)), 0, 1, h);
            }
            // horizontal row dividers
            ctx.fillStyle = colors.grid + "80";
            for (let r = 1; r < R; r++) ctx.fillRect(0, Math.round(r * rowH), w, 1);
          },
        } satisfies Track;
      })()] : []),
    ];
    return tracksOut;
  }, [ride, meta, tiles, vMax, speedBins, s, T, combLabel, setCombLabel, expandedPatterns, togglePattern,
      seCtrl?.freq, seCtrl?.lag, seCtrl?.setFreq, seCtrl?.setLag]);
}

/** A level curve's mean at speed v (0: standing, optional mode 1..5 for stopped_mean),
 *  as model/emissions.py _level_ll has it. */
function levelMean(c: LevelCurve, v: number, mode?: number): number {
  if (v <= 0) {
    if (c.stopped_mean && mode != null && mode >= 1 && mode <= c.stopped_mean.length) return c.stopped_mean[mode - 1];
    return c.mean[0];
  }
  const ks = c.knots, ms = c.mean;
  if (v <= ks[1]) return ms[1];
  for (let j = 2; j < ks.length; j++) if (v <= ks[j]) return ms[j - 1] + ((v - ks[j - 1]) / (ks[j] - ks[j - 1])) * (ms[j] - ms[j - 1]);
  return ms[ms.length - 1];
}

/** A y range covering the 1st–99th percentile of the measurement and the expected band. */
function robustRange(x: (number | null)[], exp: (i: number) => number | null, curveAt: (i: number) => LevelCurve | null,
                     T: number): [number, number] {
  const vals: number[] = [];
  for (let i = 0; i < T; i++) {
    if (x[i] != null) vals.push(x[i]!);
    const e = exp(i), c = curveAt(i);
    if (e != null && c) vals.push(e - c.sd, e + c.sd);
  }
  if (!vals.length) return [0, 1];
  vals.sort((a, b) => a - b);
  const a = vals[Math.floor(0.01 * (vals.length - 1))], b = vals[Math.ceil(0.99 * (vals.length - 1))];
  const pad = 0.05 * (b - a || 1);
  return [a - pad, b + pad];
}

function niceStep(span: number): number {
  return [1, 2, 5, 10, 20, 50].find((s) => span / s <= 5) ?? 100;
}

/** The comb tracks' colour scale, for the legend. */
function rampCss(): string {
  const lut = window.matchMedia("(prefers-color-scheme: dark)").matches ? DIVERGING_DARK : DIVERGING;
  const stops = [0, 64, 128, 192, 255].map((k) => `rgb(${lut[4 * k]},${lut[4 * k + 1]},${lut[4 * k + 2]})`);
  return `linear-gradient(to right, ${stops.join(",")})`;
}

/** The belief probability colour scale (0..1), for the stop-patterns legend. */
function bluesCss(): string {
  const lut = window.matchMedia("(prefers-color-scheme: dark)").matches ? BLUES_DARK : BLUES;
  const stops = [0, 64, 128, 192, 255].map((k) => `rgb(${lut[4 * k]},${lut[4 * k + 1]},${lut[4 * k + 2]})`);
  return `linear-gradient(to right, ${stops.join(",")})`;
}

/** RGB string from a 256-entry RGBA lookup table for a value in [0, 1]. */
function lutRgb(lut: Uint8ClampedArray, x: number): string {
  const k = Math.round(Math.min(Math.max(x, 0), 1) * 255) * 4;
  return `rgb(${lut[k]},${lut[k + 1]},${lut[k + 2]})`;
}

/** A speed belief at one second: its mean and central 95 %, m/s. */
function Interval({mean, lo, hi}: {mean: number | null; lo: number | undefined; hi: number | undefined}) {
  if (mean == null) return <>–</>;
  return <>
    <span data-tip="Mean of the belief">{mean.toFixed(1)} m/s</span>
    {lo != null && hi != null &&
      <span className="muted" data-tip="The speeds that hold the central 95 % of the belief">95%: [{lo.toFixed(1)}, {hi.toFixed(1)}]</span>}
  </>;
}

/** One entry of a legend: a line (solid, dashed, or dotted) or a square of colour, then the text. */
function Key({color, dashed, dotted, square, children}: {color: string; dashed?: boolean; dotted?: boolean; square?: boolean; children: ReactNode}) {
  const style = dotted ? "dotted" : dashed ? "dashed" : "solid";
  return (
    <span className="key">
      {square ? <i className="sq" style={{background: color}} />
        : <i className="ln" style={{borderTop: `2px ${style} ${color}`}} />}
      {children}
    </span>
  );
}
