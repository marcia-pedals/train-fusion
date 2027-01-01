// Drawing the ride page's tracks on a canvas, for a view of recording time.
import type {DetectedStopEvent, DetectedStopEventKind, DoorEvent, LabelHold, LabelStop, StopInstanceView, View} from "./types";
import {cssVar, xOf} from "./timeline";

type Ctx = CanvasRenderingContext2D;

/** A raster ([frame][bin], uint8) cut into canvases of at most TILE frames (browsers limit
 *  canvas widths), coloured through a lookup table, low bins at the bottom. */
export interface Tiles { fps: number; bins: number; tiles: {start: number; canvas: HTMLCanvasElement}[] }

const TILE = 4096;

export function makeTiles(data: Uint8Array, frames: number, bins: number, fps: number, lut: Uint8ClampedArray): Tiles {
  const tiles = [];
  for (let start = 0; start < frames; start += TILE) {
    const n = Math.min(TILE, frames - start);
    const canvas = document.createElement("canvas");
    canvas.width = n;
    canvas.height = bins;
    const ctx = canvas.getContext("2d")!;
    const img = ctx.createImageData(n, bins);
    const px = img.data;
    for (let i = 0; i < n; i++) {
      const row = (start + i) * bins;
      for (let b = 0; b < bins; b++) {
        const v = data[row + b] * 4;
        const o = ((bins - 1 - b) * n + i) * 4;
        px[o] = lut[v]; px[o + 1] = lut[v + 1]; px[o + 2] = lut[v + 2]; px[o + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    tiles.push({start, canvas});
  }
  return {fps, bins, tiles};
}

/** Pre-render stacked per-second probabilities ([frame][category]) into tiled canvases
 *  (1 px wide per second) so pan/zoom draws with a single drawImage instead of O(T) fillRects. */
export function makeStackTiles(ps: number[][], colors: string[], height: number): Tiles {
  const frames = ps.length;
  const h = height * 2;  // 2x vertical resolution for sharp edges on HiDPI screens
  const tiles = [];
  for (let start = 0; start < frames; start += TILE) {
    const n = Math.min(TILE, frames - start);
    const canvas = document.createElement("canvas");
    canvas.width = n;
    canvas.height = h;
    const ctx = canvas.getContext("2d")!;
    for (let i = 0; i < n; i++) {
      let y = h;
      const row = ps[start + i];
      for (let k = 0; k < row.length; k++) {
        const dh = row[k] * h;
        if (dh <= 0) continue;
        ctx.fillStyle = colors[k];
        ctx.fillRect(i, y - dh, 1, dh);
        y -= dh;
      }
    }
    tiles.push({start, canvas});
  }
  return {fps: 1, bins: h, tiles};
}

/** A raster's track while it loads: filled with the colour `lut` gives a typical value (the
 *  spectrograms' median is about 30), so that drawing it isn't a flash from light to dark,
 *  and "Loading…" in the middle. */
export function drawLoading(ctx: Ctx, w: number, h: number, lut: Uint8ClampedArray, typical = 30) {
  ctx.save();
  ctx.fillStyle = `rgb(${lut[typical * 4]}, ${lut[typical * 4 + 1]}, ${lut[typical * 4 + 2]})`;
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "rgba(255, 255, 255, 0.55)";
  ctx.font = "11px " + cssVar("--sans");
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("Loading…", w / 2, h / 2);
  ctx.restore();
}

/** The part of a raster in view. `binsShown`: draw only the lowest this many bins. */
export function drawTiles(ctx: Ctx, w: number, h: number, v: View, r: Tiles, binsShown = r.bins) {
  const f0 = Math.floor(v.t0 * r.fps), f1 = Math.ceil(v.t1 * r.fps);
  ctx.imageSmoothingEnabled = (v.t1 - v.t0) * r.fps > w;  // smooth when shrinking, crisp when enlarging
  for (const {start, canvas} of r.tiles) {
    const s = Math.max(start, f0), e = Math.min(start + canvas.width, f1);
    if (e <= s) continue;
    const x0 = xOf(s / r.fps, v, w), x1 = xOf(e / r.fps, v, w);
    ctx.drawImage(canvas, s - start, r.bins - binsShown, e - s, binsShown, x0, 0, x1 - x0, h);
  }
}

export const DOOR_OPEN = "#3ddc84", DOOR_CLOSE = "#ff5a5f";
export const WHEEL_MANUAL = "#a855f7", HOLD_COLOR = "#f59e0b";
export const MODE_SHORT = ["moving", "stopped, doors not open yet", "door-open chime", "doors open", "door-close chime", "stopped, doors closed"];

/** Labelled door chimes as vertical lines: green opening, red closing; solid where the
 *  chime starts, dashed where it ends. */
export function drawEvents(ctx: Ctx, w: number, h: number, v: View, events: DoorEvent[]) {
  ctx.save();
  ctx.lineWidth = 1.25;
  for (const e of events) {
    if (e.t < v.t0 || e.t > v.t1) continue;
    const x = Math.round(xOf(e.t, v, w)) + 0.5;
    ctx.strokeStyle = e.kind.startsWith("open") ? DOOR_OPEN : DOOR_CLOSE;
    ctx.setLineDash(e.kind.endsWith("_end") ? [4, 3] : []);
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
  }
  ctx.restore();
}

/** Shaded station stops and non-station holds, drawn behind gridlines and speed lines. */
export function drawLabelRegions(ctx: Ctx, w: number, h: number, v: View, stops: LabelStop[], holds: LabelHold[]) {
  ctx.save();
  const stopFill = cssVar("--accent") + "1a";
  const holdFill = HOLD_COLOR + "2b";
  for (const st of stops) {
    const t0 = st.t_arrive ?? st.t_open ?? st.t_close;
    const t1 = st.t_depart ?? st.t_close_end ?? st.t_close ?? st.t_open_end ?? st.t_open;
    if (t0 == null || t1 == null || t1 < v.t0 || t0 > v.t1) continue;
    const x0 = Math.max(xOf(t0, v, w), 0), x1 = Math.min(xOf(t1, v, w), w);
    ctx.fillStyle = stopFill;
    ctx.fillRect(x0, 0, Math.max(x1 - x0, 1), h);
  }
  for (const hd of holds) {
    if (hd.t_end < v.t0 || hd.t_start > v.t1) continue;
    const x0 = Math.max(xOf(hd.t_start, v, w), 0), x1 = Math.min(xOf(hd.t_end, v, w), w);
    ctx.fillStyle = holdFill;
    ctx.fillRect(x0, 0, Math.max(x1 - x0, 1), h);
  }
  ctx.restore();
}

/** Vertical lines for wheel stop/start (accel & manual) and hold start/end boundaries. */
export function drawWheelAndHoldEvents(ctx: Ctx, w: number, h: number, v: View, stops: LabelStop[], holds: LabelHold[]) {
  ctx.save();
  const vline = (t: number | null | undefined, color: string, dash: number[], width = 1.25) => {
    if (t == null || t < v.t0 || t > v.t1) return null;
    const x = Math.round(xOf(t, v, w)) + 0.5;
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
    return x;
  };
  const wheelColor = cssVar("--accent");
  for (const st of stops) {
    vline(st.t_arrive, wheelColor, [], 1.35);
    vline(st.t_depart, wheelColor, [4, 3], 1.35);
    vline(st.t_arrive_manual, WHEEL_MANUAL, [], 1.35);
    vline(st.t_depart_manual, WHEEL_MANUAL, [4, 3], 1.35);
  }
  for (const hd of holds) {
    vline(hd.t_start, wheelColor, [], 1.35);
    vline(hd.t_end, wheelColor, [4, 3], 1.35);
  }
  ctx.restore();
}

/** Detected stop events (wheel stop/start, open/close chime start/end) matching the Labels
 *  track's colour and dash conventions, plus a subtle bottom bar from t_est to t_detect for
 *  causal methods. */
export function drawDetectedStopEvents(ctx: Ctx, w: number, h: number, v: View, events: DetectedStopEvent[]) {
  ctx.save();
  const wheelColor = cssVar("--accent");
  // Shade detected stop intervals between wheel_stop and the next wheel_start
  ctx.fillStyle = wheelColor + "1a";
  let stopStart: number | null = null;
  for (const e of events) {
    if (e.k === "wheel_stop" && stopStart == null) {
      stopStart = e.t;
    } else if (e.k === "wheel_start" && stopStart != null) {
      if (e.t >= v.t0 && stopStart <= v.t1) {
        const x0 = Math.max(xOf(stopStart, v, w), 0);
        const x1 = Math.min(xOf(e.t, v, w), w);
        ctx.fillRect(x0, 0, Math.max(x1 - x0, 1), h);
      }
      stopStart = null;
    }
  }
  if (stopStart != null && stopStart <= v.t1) {
    const x0 = Math.max(xOf(stopStart, v, w), 0);
    ctx.fillRect(x0, 0, Math.max(w - x0, 1), h);
  }

  const styleOf = (k: DetectedStopEventKind): [string, number[], number] => {
    if (k === "wheel_stop") return [wheelColor, [], 1.5];
    if (k === "wheel_start") return [wheelColor, [4, 3], 1.5];
    if (k === "open_start") return [DOOR_OPEN, [], 1.35];
    if (k === "open_end") return [DOOR_OPEN, [4, 3], 1.35];
    if (k === "close_start") return [DOOR_CLOSE, [], 1.35];
    return [DOOR_CLOSE, [4, 3], 1.35];
  };

  for (const e of events) {
    const tMax = Math.max(e.t, e.td);
    if (tMax < v.t0 || e.t > v.t1) continue;
    const [color, dash, width] = styleOf(e.k);
    if (e.t >= v.t0 && e.t <= v.t1) {
      const x = Math.round(xOf(e.t, v, w)) + 0.5;
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
    // Subtle bottom latency indicator from t_est to t_detect when causal detection lags t_est
    if (e.td > e.t + 0.05) {
      const x0 = Math.max(xOf(e.t, v, w), 0);
      const x1 = Math.min(xOf(e.td, v, w), w);
      if (x1 > x0 + 1) {
        ctx.setLineDash([]);
        ctx.fillStyle = color + "55";
        ctx.fillRect(x0, h - 4, x1 - x0, 4);
        if (e.td <= v.t1) {
          const xd = Math.round(xOf(e.td, v, w)) + 0.5;
          ctx.strokeStyle = color;
          ctx.lineWidth = 1.25;
          ctx.beginPath();
          ctx.moveTo(xd, h - 6);
          ctx.lineTo(xd, h);
          ctx.stroke();
        }
      }
    }
  }
  ctx.restore();
}

/** Real-time inferred stop-timeline widget instances (model/stop_timeline.py): shaded
 *  station (accent) or hold (amber) blocks with solid start / dashed end edges, inner
 *  door-chime ticks, subtle top red stripe on unpaired FP instances, and bottom latency
 *  indicators for 0 s detection. */
export function drawStopInstances(ctx: Ctx, w: number, h: number, v: View, instances: StopInstanceView[]) {
  ctx.save();
  const accent = cssVar("--accent");
  const bad = cssVar("--bad");
  const muted = cssVar("--muted");

  for (const inst of instances) {
    const t0 = inst.lo;
    const t1 = inst.hi;
    if (t0 == null || t1 == null || t1 < v.t0 || t0 > v.t1) continue;
    const x0 = Math.max(xOf(t0, v, w), 0);
    const x1 = Math.min(xOf(t1, v, w), w);
    const bw = Math.max(x1 - x0, 2);

    const baseColor = inst.status === "outside" ? muted : (inst.kind === "hold" ? HOLD_COLOR : accent);
    ctx.fillStyle = baseColor + (inst.status === "outside" ? "20" : inst.kind === "hold" ? "33" : "24");
    ctx.fillRect(x0, 0, bw, h);

    // Highlight unpaired FP instances with a subtle top red stripe
    if (inst.status === "fp") {
      ctx.fillStyle = bad;
      ctx.fillRect(x0, 0, bw, 3);
    }

    // Inner door-chime lines
    for (const e of inst.events) {
      if (e.k === "wheel_stop" || e.k === "wheel_start") continue;
      if (e.t < v.t0 || e.t > v.t1) continue;
      const x = Math.round(xOf(e.t, v, w)) + 0.5;
      ctx.strokeStyle = e.k.startsWith("open") ? DOOR_OPEN : DOOR_CLOSE;
      ctx.lineWidth = 1.2;
      ctx.setLineDash(e.k.endsWith("_end") ? [4, 3] : []);
      ctx.beginPath();
      ctx.moveTo(x, 3);
      ctx.lineTo(x, h - 4);
      ctx.stroke();
    }

    // Settled start (solid) and end (dashed) boundaries
    const drawEdge = (t: number | null, td: number | null, dashed: boolean) => {
      if (t != null && t >= v.t0 && t <= v.t1) {
        const x = Math.round(xOf(t, v, w)) + 0.5;
        ctx.strokeStyle = baseColor;
        ctx.lineWidth = 1.6;
        ctx.setLineDash(dashed ? [4, 3] : []);
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.stroke();
      }
      if (t != null && td != null && td > t + 0.05 && td >= v.t0 && t <= v.t1) {
        const lx0 = Math.max(xOf(t, v, w), 0);
        const lx1 = Math.min(xOf(td, v, w), w);
        if (lx1 > lx0 + 1) {
          ctx.setLineDash([]);
          ctx.fillStyle = baseColor + "66";
          ctx.fillRect(lx0, h - 4, lx1 - lx0, 4);
        }
      }
    };
    drawEdge(inst.t_start_settled ?? t0, inst.t_start_detect, false);
    if (inst.t_end_settled != null) drawEdge(inst.t_end_settled, inst.t_end_detect, true);

    // Compact label inside wide blocks
    if (bw >= 34) {
      ctx.setLineDash([]);
      ctx.font = "10px " + cssVar("--sans");
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillStyle = inst.status === "fp" ? bad : cssVar("--text");
      const tag = inst.status === "fp" ? `FP ${inst.kind}` : inst.kind;
      ctx.fillText(tag, x0 + 4, inst.status === "fp" ? 5 : 4, bw - 8);
    }
  }
  ctx.restore();
}

/** An x at each of `ts` (frames: at the start of the frame), across the middle of the track,
 *  and `between[k]`, if given, centred between ts[k] and ts[k + 1]: as is, or without its
 *  unit (after the last space) if that doesn't fit, or not at all. */
export function drawCrosses(ctx: Ctx, w: number, h: number, v: View, ts: number[], color: string,
                            between?: (string | null)[], textColor = color) {
  const r = Math.min(5, h / 2 - 2), y = h / 2;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.75;
  ctx.beginPath();
  for (const t of ts) {
    if (t < v.t0 || t > v.t1) continue;
    const x = xOf(t, v, w);
    ctx.moveTo(x - r, y - r); ctx.lineTo(x + r, y + r);
    ctx.moveTo(x - r, y + r); ctx.lineTo(x + r, y - r);
  }
  ctx.stroke();
  if (between) {
    ctx.fillStyle = textColor;
    ctx.font = "11px " + cssVar("--sans");
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (let k = 0; k + 1 < ts.length; k++) {
      const text = between[k];
      if (text == null || ts[k + 1] < v.t0 || ts[k] > v.t1) continue;
      const x0 = xOf(ts[k], v, w), x1 = xOf(ts[k + 1], v, w), room = x1 - x0 - 2 * r - 6;
      const short = text.includes(" ") ? text.slice(0, text.lastIndexOf(" ")) : text;
      const fit = [text, short].find((s) => ctx.measureText(s).width <= room);
      if (fit) ctx.fillText(fit, (x0 + x1) / 2, y);
    }
  }
  ctx.restore();
}

/** The frames [i0, i1) of per-second series that are in view (frame n covers [n, n + 1)). */
export function framesInView(v: View, T: number): [number, number] {
  return [Math.max(Math.floor(v.t0) - 1, 0), Math.min(Math.ceil(v.t1) + 1, T)];
}

/** A per-second series as a line through each second's middle; nulls break it. */
export function drawLine(ctx: Ctx, w: number, v: View, ys: (number | null)[], y: (val: number) => number,
                         style: {color: string; width?: number; dash?: number[]; where?: (i: number) => boolean}) {
  const [i0, i1] = framesInView(v, ys.length);
  ctx.save();
  ctx.strokeStyle = style.color;
  ctx.lineWidth = style.width ?? 1.5;
  ctx.setLineDash(style.dash ?? []);
  ctx.lineJoin = "round";
  ctx.beginPath();
  let pen = false;
  for (let i = i0; i < i1; i++) {
    const val = ys[i];
    if (val == null || (style.where && !style.where(i))) { pen = false; continue; }
    const x = xOf(i + 0.5, v, w), yy = y(val);
    if (pen) ctx.lineTo(x, yy); else ctx.moveTo(x, yy);
    pen = true;
  }
  ctx.stroke();
  ctx.restore();
}

/** A band between lo[i] and hi[i] (e.g. mean ± sd). */
export function drawBand(ctx: Ctx, w: number, v: View, lo: (i: number) => number | null, hi: (i: number) => number | null,
                         T: number, y: (val: number) => number, color: string) {
  const [i0, i1] = framesInView(v, T);
  ctx.save();
  ctx.fillStyle = color;
  let run: number[] = [];
  const flush = () => {
    if (run.length > 1) {
      ctx.beginPath();
      run.forEach((i, k) => (k ? ctx.lineTo : ctx.moveTo).call(ctx, xOf(i + 0.5, v, w), y(hi(i)!)));
      for (let k = run.length - 1; k >= 0; k--) ctx.lineTo(xOf(run[k] + 0.5, v, w), y(lo(run[k])!));
      ctx.closePath();
      ctx.fill();
    }
    run = [];
  };
  for (let i = i0; i < i1; i++) {
    if (lo(i) == null || hi(i) == null) flush(); else run.push(i);
  }
  flush();
  ctx.restore();
}

/** One category per second as a colour (none for -1: unlabelled), merging consecutive runs. */
export function drawStrip(ctx: Ctx, w: number, h: number, v: View, cats: number[], colors: string[]) {
  const [i0, i1] = framesInView(v, cats.length);
  let i = i0;
  while (i < i1) {
    const c = cats[i];
    let j = i + 1;
    while (j < i1 && cats[j] === c) j++;
    if (c >= 0) {
      const x0 = xOf(i, v, w), x1 = xOf(j, v, w);
      ctx.fillStyle = colors[c];
      ctx.fillRect(x0, 0, Math.max(x1 - x0, 0.5) + 0.3, h);
    }
    i = j;
  }
}

/** Faint horizontal grid lines with their values at the left edge. */
export function drawGrid(ctx: Ctx, w: number, values: number[], y: (val: number) => number, label: (val: number) => string,
                         color: string, text: string) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = text;
  ctx.font = "10px ui-sans-serif, -apple-system, sans-serif";
  ctx.textBaseline = "middle";
  for (const val of values) {
    const yy = Math.round(y(val)) + 0.5;
    if (yy < 8) continue;  // too close to the top edge to label
    ctx.beginPath();
    ctx.moveTo(0, yy);
    ctx.lineTo(w, yy);
    ctx.stroke();
    ctx.fillText(label(val), 3, yy > 10 ? yy - 6 : yy + 7);
  }
  ctx.restore();
}
