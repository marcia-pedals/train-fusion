// One ride in detail: the audio and accelerometer spectrograms with the labelled door
// chimes; what the features say about speed (each line spectrum's log-likelihood over
// speed, and each level against the curve the model expects it on); and under them, on
// the same time axis, the model's filtered and smoothed beliefs. Zoom and pan; click to put the cursor anywhere and play the audio from there.
//
// Zoom: pinch, or ⌘/ctrl + scroll, or + and −. Pan: drag, or scroll sideways. Space plays
// and pauses; ← → move the cursor 10 s (shift: 1 s); 0 shows the whole ride.
import {useCallback, useEffect, useMemo, useRef, useState} from "react";
import {loadBytes, loadJson, useLoad} from "../lib/data";
import {readHash, replaceHash} from "../lib/hash";
import {loadRuns, runBase} from "../lib/runs";
import {rideStart, TIME_ZONE} from "../lib/rides";
import {stationCode} from "../lib/stations";
import Canvas, {type Draw} from "./Canvas";
import {drawLine, drawStrip, makeTiles} from "./draw";
import {
  BLUES, BLUES_DARK, DIVERGING, DIVERGING_DARK, MAGMA, clampView, clock, cssVar, tOf, ticks, xOf, zoomView,
} from "./timeline";
import {
  GROUPS, PRESETS, useTracks,
  type GroupKey, type RideTiles, type StopEventFreq, type StopEventLag, type Track,
} from "./tracks";
import type {Ride, RideMeta, View} from "./types";

const GUTTER = 168;  // px: the track names and their values at the cursor
const RATES = [1, 2, 4, 8];
const HIDE_KEY = "psf-ride-hide-identifying";

/** A ride as one run's inference saw it (by default the newest run's): what the model says,
 * from the run's folder (model/ride_view.py). Not the spectrograms, which take longest: the
 * page loads those once it is up (useSpectra). */
async function loadRide(id: string, run: string | null): Promise<Ride> {
  if (!run) {
    const runs = await loadRuns();
    if (!runs.length) throw new Error("no evaluation runs yet");
    run = runs[0].name;
  }
  const base = `${runBase(run)}/rides/${encodeURIComponent(id)}`;
  const meta = await loadJson<RideMeta>(`${base}/meta.json`);
  const [speedFilt, speedSmooth, combTone, combWheel] = await Promise.all(
    [meta.speed_post.filt, meta.speed_post.smooth, meta.comb.tone, meta.comb.wheel].map((f) => loadBytes(`${base}/${f}`)));
  return {meta, speedFilt, speedSmooth, combTone, combWheel, run};
}

/** The two spectrograms (from the ride's folder shared by every run), each once it has loaded. */
function useSpectra(meta: RideMeta): {spec?: Uint8Array; accel?: Uint8Array} {
  const [got, setGot] = useState<{spec?: Uint8Array; accel?: Uint8Array}>({});
  useEffect(() => {
    let live = true;
    for (const k of ["spec", "accel"] as const) {
      loadBytes(`/data/rides/${encodeURIComponent(meta.id)}/${meta[k].file}`)
        .then((data) => live && setGot((g) => ({...g, [k]: data})), (e) => console.warn(`the ${k} spectrogram: ${e}`));
    }
    return () => { live = false; };
  }, [meta]);
  return got;
}

export default function RidePage({id}: {id: string}) {
  const ride = useLoad(() => loadRide(id, readHash().params.get("run")), [id]);
  if (ride.status === "loading") return <p className="status">Loading the ride…</p>;
  if (ride.status === "error") {
    return <div className="status error"><p>Couldn't load this ride.</p><pre>{ride.error}</pre>
      <p>Run <code>python -m pipeline</code> in <code>phone-sensor-fusion/</code> first. <a href="#/rides">Back to the results</a></p></div>;
  }
  return <RideView key={ride.value.meta.id} ride={ride.value} />;  // a fresh view (and audio element) per ride
}

const OFF_KEY = "psf-ride-tracks-off";
const COMB_LABEL_KEY = "psf-ride-comb-label";
const SE_FREQ_KEY = "psf-ride-se-freq";
const SE_LAG_KEY = "psf-ride-se-lag";

/** The tracks switched off: from the address if it says, else as last time. */
function initialOff(): Set<string> {
  const p = readHash().params;
  const raw = p.has("off") ? p.get("off")! : localStorage.getItem(OFF_KEY) ?? "";
  return new Set(raw.split(",").filter(Boolean));
}

function RideView({ride}: {ride: Ride}) {
  const {meta} = ride;
  const T = meta.T;

  // where we are: from the address, else the whole ride
  const [view, setView] = useState<View>(() => {
    const p = readHash().params;
    const t0 = Number(p.get("t0")), t1 = Number(p.get("t1"));
    return clampView(p.has("t0") && p.has("t1") && t1 > t0 ? {t0, t1} : {t0: 0, t1: T}, T);
  });
  // the playback cursor; null: none (playing starts at the left edge of the view)
  const [cursor, setCursor] = useState<number | null>(() => {
    const t = Number(readHash().params.get("t"));
    return Number.isFinite(t) && readHash().params.has("t") ? t : null;
  });
  const [hover, setHover] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState(1);
  // "hide identifying info": show nothing about the ride beyond the section in view (no date,
  // no endpoints, no whole-ride strip, times counted from the view's left edge); remembered
  const [hide, setHide] = useState(() => localStorage.getItem(HIDE_KEY) === "1");
  useEffect(() => localStorage.setItem(HIDE_KEY, hide ? "1" : "0"), [hide]);
  // a time as shown: since the recording started, or (hiding) since the view's left edge
  const fmtT = (t: number) => {
    const r = hide ? t - view.t0 : t;
    return r < 0 ? `−${clock(-r, 2)}` : clock(r, 2);
  };
  const [off, setOff] = useState(initialOff);
  useEffect(() => localStorage.setItem(OFF_KEY, [...off].join(",")), [off]);
  // the labelled speed over the line-spectrum tracks; remembered
  const [combLabel, setCombLabel] = useState(() => localStorage.getItem(COMB_LABEL_KEY) !== "0");
  useEffect(() => localStorage.setItem(COMB_LABEL_KEY, combLabel ? "1" : "0"), [combLabel]);
  const [seFreq, setSeFreq] = useState<StopEventFreq>(() =>
    localStorage.getItem(SE_FREQ_KEY) === "1hz" ? "1hz" : "10hz");
  useEffect(() => localStorage.setItem(SE_FREQ_KEY, seFreq), [seFreq]);
  const [seLag, setSeLag] = useState<StopEventLag>(() => {
    const raw = localStorage.getItem(SE_LAG_KEY);
    return raw === "filt" || raw === "lag1s" || raw === "lag2s" || raw === "lag3s" || raw === "smooth" ? raw : "smooth";
  });
  useEffect(() => localStorage.setItem(SE_LAG_KEY, seLag), [seLag]);
  const [expandedPatterns, setExpandedPatterns] = useState<Set<string>>(() => new Set());
  const togglePattern = useCallback((key: string) => {
    setExpandedPatterns((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key); else next.add(key);
      return next;
    });
  }, []);
  const [plotW, setPlotW] = useState(800);
  const viewRef = useRef(view);
  viewRef.current = view;

  // keep the address in step (no history entries)
  useEffect(() => {
    const id = setTimeout(() => replaceHash(["ride", meta.id],
      {run: ride.run, t0: view.t0.toFixed(2), t1: view.t1.toFixed(2), ...(cursor != null ? {t: cursor.toFixed(2)} : {}),
        ...(off.size ? {off: [...off].join(",")} : {})}), 300);
    return () => clearTimeout(id);
  }, [view, cursor, meta.id, ride.run, off]);

  // the spectrograms and beliefs over speed as coloured tiles, once
  const dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  const spectra = useSpectra(meta);
  const specTiles = useMemo(() => spectra.spec && makeTiles(spectra.spec, meta.spec.frames, meta.spec.bins, meta.spec.fps, MAGMA),
    [spectra.spec, meta]);
  const accelTiles = useMemo(() => spectra.accel && makeTiles(spectra.accel, meta.accel.frames, meta.accel.bins, meta.accel.fps, MAGMA),
    [spectra.accel, meta]);
  const beliefTiles = useMemo(() => ({
    speedFilt: makeTiles(ride.speedFilt, T, meta.speed_post.bins, 1, dark ? BLUES_DARK : BLUES),
    speedSmooth: makeTiles(ride.speedSmooth, T, meta.speed_post.bins, 1, dark ? BLUES_DARK : BLUES),
    combTone: makeTiles(ride.combTone, T, meta.speed_post.bins, 1, dark ? DIVERGING_DARK : DIVERGING),
    combWheel: makeTiles(ride.combWheel, T, meta.speed_post.bins, 1, dark ? DIVERGING_DARK : DIVERGING),
  }), [ride, meta, T, dark]);
  const tiles = useMemo((): RideTiles => ({spec: specTiles, accel: accelTiles, ...beliefTiles}), [specTiles, accelTiles, beliefTiles]);

  const allTracks = useTracks(
    ride, tiles, combLabel, setCombLabel, expandedPatterns, togglePattern,
    {freq: seFreq, setFreq: setSeFreq, lag: seLag, setLag: setSeLag},
  );
  const tracks = allTracks.filter((t) => !off.has(t.key));
  const axis = useAxis(meta, view, hide, cursor, hover);

  // ---- audio ----
  // The audio element gets its file only when first played: loading it on opening the page
  // makes the system hand the audio output (headphones) to the page.
  const audio = useRef<HTMLAudioElement>(null);
  const audioUrl = `/audio/${encodeURIComponent(meta.id)}/${encodeURIComponent(meta.audio.file)}`;
  const seek = useCallback((t: number) => {
    setCursor(t);
    const a = audio.current;
    if (a && !a.paused) a.currentTime = Math.max(t - meta.audio.t0, 0);
  }, [meta.audio.t0]);
  const toggle = useCallback(() => {
    const a = audio.current;
    if (!a) return;
    if (a.paused) {
      const from = cursor ?? Math.max(viewRef.current.t0, 0);
      setCursor(from);
      const start = () => {
        a.currentTime = Math.max(from - meta.audio.t0, 0);
        a.playbackRate = rate;
        a.play().catch(() => setPlaying(false));
      };
      if (a.getAttribute("src")) start();
      else {
        a.addEventListener("loadedmetadata", start, {once: true});
        a.src = audioUrl;
      }
    } else a.pause();
  }, [cursor, rate, meta.audio.t0, audioUrl]);
  useEffect(() => { if (audio.current) audio.current.playbackRate = rate; }, [rate]);
  const clearCursor = () => { audio.current?.pause(); setCursor(null); };
  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    const step = () => {
      const a = audio.current;
      // once paused (the pause event comes a little later), leave the cursor alone: the stop
      // button has just removed it
      if (a && !a.paused) {
        const t = a.currentTime + meta.audio.t0;
        setCursor(t);
        const v = viewRef.current, span = v.t1 - v.t0;
        if (t > v.t1 - 0.02 * span || t < v.t0) setView(clampView({t0: t - 0.1 * span, t1: t + 0.9 * span}, T));
      }
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [playing, meta.audio.t0, T]);

  // ---- zoom and pan ----
  const area = useRef<HTMLDivElement>(null);
  const plotX = (clientX: number) => clientX - area.current!.getBoundingClientRect().left - GUTTER;
  useEffect(() => {
    const el = area.current!;
    const ro = new ResizeObserver(() => setPlotW(Math.max(el.clientWidth - GUTTER, 100)));
    ro.observe(el);
    const wheel = (e: WheelEvent) => {
      const x = plotX(e.clientX);
      if (x < 0) return;
      const v = viewRef.current;
      if (e.ctrlKey || e.metaKey) {  // pinch (Chrome, Firefox) or ⌘/ctrl + scroll
        e.preventDefault();
        setView(zoomView(v, Math.exp(e.deltaY * 0.01), tOf(x, v, el.clientWidth - GUTTER), T));
      } else if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) {  // sideways: pan
        e.preventDefault();
        const dt = (e.deltaX / (el.clientWidth - GUTTER)) * (v.t1 - v.t0);
        setView(clampView({t0: v.t0 + dt, t1: v.t1 + dt}, T));
      }
    };
    // Safari's pinch: gesture events rather than ctrl + wheel
    let scale0 = 1, view0 = viewRef.current, around = 0;
    const gstart = (e: any) => {
      e.preventDefault();
      scale0 = e.scale; view0 = viewRef.current;
      around = tOf(Math.max(plotX(e.clientX ?? 0), 0), view0, el.clientWidth - GUTTER);
    };
    const gchange = (e: any) => { e.preventDefault(); setView(zoomView(view0, scale0 / e.scale, around, T)); };
    el.addEventListener("wheel", wheel, {passive: false});
    el.addEventListener("gesturestart", gstart as EventListener);
    el.addEventListener("gesturechange", gchange as EventListener);
    return () => {
      ro.disconnect();
      el.removeEventListener("wheel", wheel);
      el.removeEventListener("gesturestart", gstart as EventListener);
      el.removeEventListener("gesturechange", gchange as EventListener);
    };
  }, [T]);

  const drag = useRef<{x: number; view: View; moved: boolean} | null>(null);
  const onPointerDown = (e: React.PointerEvent) => {
    if (e.button !== 0 || plotX(e.clientX) < 0) return;
    drag.current = {x: e.clientX, view, moved: false};
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
  };
  const onPointerMove = (e: React.PointerEvent) => {
    const x = plotX(e.clientX);
    setHover(x >= 0 && x <= plotW ? tOf(x, view, plotW) : null);
    const d = drag.current;
    if (!d) return;
    if (Math.abs(e.clientX - d.x) > 3) d.moved = true;
    if (d.moved) {
      const dt = ((d.x - e.clientX) / plotW) * (d.view.t1 - d.view.t0);
      setView(clampView({t0: d.view.t0 + dt, t1: d.view.t1 + dt}, T));
    }
  };
  const onPointerUp = (e: React.PointerEvent) => {
    const d = drag.current;
    drag.current = null;
    if (d && !d.moved) seek(Math.min(Math.max(tOf(plotX(e.clientX), view, plotW), 0), T));
  };

  // ---- keys ----
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest("input, select, textarea")) return;
      const v = viewRef.current, mid = (v.t0 + v.t1) / 2;
      if (e.key === " ") { e.preventDefault(); toggle(); }
      else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        const t = Math.min(Math.max((cursor ?? v.t0) + (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 1 : 10), 0), T);
        seek(t);
        if (t < v.t0 || t > v.t1) setView(clampView({t0: t - (v.t1 - v.t0) / 2, t1: t + (v.t1 - v.t0) / 2}, T));
      } else if (e.key === "+" || e.key === "=") setView(zoomView(v, 1 / 1.5, cursor != null && cursor >= v.t0 && cursor <= v.t1 ? cursor : mid, T));
      else if (e.key === "-" || e.key === "_") setView(zoomView(v, 1.5, mid, T));
      else if (e.key === "0") setView(clampView({t0: 0, t1: T}, T));
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [toggle, seek, cursor, T]);

  const atT = hover ?? cursor;  // the values are for the second under the mouse, else at the cursor
  const at = atT == null ? null : Math.min(Math.max(Math.floor(atT), 0), T - 1);
  const first = meta.stops[0]?.station, last = meta.stops[meta.stops.length - 1]?.station;
  const start = rideStart(meta.id);

  return (
    <div className="ride-page">
      {/* three columns: the controls, the ride (centred), the privacy toggle */}
      <div className="toolbar ride-bar">
        <div className="side">
          <a className="back" href={`#/rides?run=${encodeURIComponent(ride.run)}`}>← Results</a>
          <div className="transport" role="group">
            <button onClick={toggle} aria-label={playing ? "Pause" : "Play"}>
              {playing
                ? <svg viewBox="0 0 12 12" aria-hidden><rect x="2" y="1.5" width="3" height="9" rx=".6" /><rect x="7" y="1.5" width="3" height="9" rx=".6" /></svg>
                : <svg viewBox="0 0 12 12" aria-hidden><path d="M3 1.6v8.8a.6.6 0 0 0 .9.5l7-4.4a.6.6 0 0 0 0-1L3.9 1.1a.6.6 0 0 0-.9.5z" /></svg>}
            </button>
            <button onClick={clearCursor} disabled={cursor == null} aria-label="Clear cursor">
              <svg viewBox="0 0 12 12" aria-hidden><rect x="2.25" y="2.25" width="7.5" height="7.5" rx="1" /></svg>
            </button>
          </div>
          <div className="segmented" role="group" aria-label="Playback speed">
            {RATES.map((r) => <button key={r} aria-pressed={r === rate} onClick={() => setRate(r)}>{r}×</button>)}
          </div>
          <span className="times muted">{(() => {
            const dec = view.t1 - view.t0 < 10 ? 1 : 0;
            return hide ? `${clock(0, dec)}–${clock(view.t1 - view.t0, dec)}` : `${clock(view.t0, dec)}–${clock(view.t1, dec)}`;
          })()}</span>
          <div className="segmented" role="group">
            <button onClick={() => setView(zoomView(view, 1 / 1.5, (view.t0 + view.t1) / 2, T))} aria-label="Zoom in">+</button>
            <button onClick={() => setView(zoomView(view, 1.5, (view.t0 + view.t1) / 2, T))} aria-label="Zoom out">−</button>
            <button onClick={() => setView(clampView({t0: 0, t1: T}, T))}>Whole ride</button>
          </div>
        </div>
        {/* hidden but keeping its place */}
        <span className="ride-title" style={hide ? {visibility: "hidden"} : undefined} aria-hidden={hide}>
          {start ? new Intl.DateTimeFormat("en-GB", {timeZone: TIME_ZONE, weekday: "short", day: "numeric", month: "short"}).format(start).replace(",", "") : meta.id}
          {first && last ? ` · ${stationCode(first)}→${stationCode(last)}` : ""}
        </span>
        <div className="side end">
          <button className="hide-toggle" aria-pressed={hide} aria-label="Hide identifying info" onClick={() => setHide(!hide)}>
            {hide
              ? <svg viewBox="0 0 16 16" aria-hidden><path d="M2 8s2.2-4.5 6-4.5S14 8 14 8s-2.2 4.5-6 4.5S2 8 2 8z" /><circle cx="8" cy="8" r="2" /><path d="M2.5 2.5l11 11" /></svg>
              : <svg viewBox="0 0 16 16" aria-hidden><path d="M2 8s2.2-4.5 6-4.5S14 8 14 8s-2.2 4.5-6 4.5S2 8 2 8z" /><circle cx="8" cy="8" r="2" /></svg>}
          </button>
        </div>
        <TrackBar tracks={allTracks} off={off} setOff={setOff} />
        <Overview meta={meta} view={view} hidden={hide} onMove={(t) => setView(clampView({t0: t - (view.t1 - view.t0) / 2, t1: t + (view.t1 - view.t0) / 2}, T))} />
        <div className="track axis">
          <div className="gutter"><span className="value">
            {hover != null ? fmtT(hover) : cursor != null ? fmtT(cursor) : ""}
          </span></div>
          <Canvas height={30} draw={axis} />
        </div>
      </div>
      <audio ref={audio} preload="none"
             onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)} />


      <div className="tracks" ref={area} onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={onPointerUp}
           onPointerLeave={() => setHover(null)}>
        {tracks.map((t, k) => {
          const prev = tracks[k - 1];
          const legend = t.legend && (!t.sharedLegend || !tracks.slice(0, k).some((u) => u.group === t.group && u.sharedLegend));
          const below = t.below && (!t.sharedBelow || !tracks.slice(k + 1).some((u) => u.group === t.group && u.sharedBelow));
          return (
            <div className={prev && prev.group !== t.group ? "track new-group" : "track"} key={t.key}>
              <div className={t.height < 30 ? "gutter compact" : "gutter"}>
                <span className="name">{t.name}</span>
                {t.value && at != null && <span className="value">{t.value(at, atT!)}</span>}
                {legend && <span className="legend-in">{t.legend}</span>}
              </div>
              {t.overlay ? (
                <div className="track-plot">
                  <TrackCanvas height={t.height} draw={t.draw} view={view} />
                  {t.overlay}
                </div>
              ) : (
                <TrackCanvas height={t.height} draw={t.draw} view={view} />
              )}
              {below && <><div className="gutter" /><div className="below">{t.below}</div></>}
            </div>
          );
        })}
        {!tracks.length && <p className="status">Every track is switched off: switch some on above.</p>}
        {cursor != null && cursor >= view.t0 && cursor <= view.t1 &&
          <div className="cursor-line" style={{left: GUTTER + xOf(cursor, view, plotW)}} />}
        {hover != null && <div className="hover-line" style={{left: GUTTER + xOf(hover, view, plotW)}} />}
      </div>
    </div>
  );
}

function TrackCanvas({height, draw, view}: {height: number; draw: Track["draw"]; view: View}) {
  const bound = useCallback<Draw>((ctx, w, h) => draw(ctx, w, h, view), [draw, view]);
  return <Canvas height={height} draw={bound} />;
}

/** Time ticks, and each labelled stop's station at its door opening. */
/** `hide`: times counted from the view's left edge rather than the recording's start.
 *  It sits in the toolbar, away from the tracks, so it draws the cursor and the mouse's time itself. */
function useAxis(meta: RideMeta, view: View, hide: boolean, cursor: number | null, hover: number | null): Draw {
  return useCallback((ctx, w, h) => {
    const text = cssVar("--faint"), strong = cssVar("--text"), line = cssVar("--line-strong");
    ctx.font = "11px ui-sans-serif, -apple-system, sans-serif";
    ctx.fillStyle = text;
    ctx.strokeStyle = line;
    ctx.textBaseline = "bottom";
    const origin = hide ? view.t0 : 0;
    const {step, values} = ticks({t0: view.t0 - origin, t1: view.t1 - origin}, w);
    const dec = step < 1 ? 1 : 0;
    for (const r of values) {
      const x = Math.round(xOf(r + origin, view, w)) + 0.5;
      ctx.beginPath(); ctx.moveTo(x, h - 5); ctx.lineTo(x, h); ctx.stroke();
      ctx.fillText(r < 0 ? `−${clock(-r, dec)}` : clock(r, dec), x + 3, h - 1);
    }
    ctx.fillStyle = strong;
    ctx.font = "600 11px ui-sans-serif, -apple-system, sans-serif";
    ctx.textBaseline = "top";
    for (const st of meta.stops) {
      const t = st.t_open ?? st.t_arrive ?? st.t_close;
      if (t == null || t < view.t0 || t > view.t1) continue;
      ctx.fillText(stationCode(st.station), xOf(t, view, w) + 2, 2);
    }
    if (hover != null && hover >= view.t0 && hover <= view.t1) {
      const x = Math.round(xOf(hover, view, w)) + 0.5;
      ctx.save(); ctx.strokeStyle = text; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); ctx.restore();
    }
    if (cursor != null && cursor >= view.t0 && cursor <= view.t1) {
      ctx.fillStyle = strong;
      ctx.fillRect(xOf(cursor, view, w) - 1, 0, 2, h);
    }
  }, [meta, view, hide, cursor, hover]);
}

/** Switches for the tracks, by group: click a track to switch it, ⌥-click to show it alone;
 *  click a group's name to switch the whole group (⌥-click: that group alone); or a preset. */
function TrackBar({tracks, off, setOff}: {tracks: Track[]; off: Set<string>; setOff: (s: Set<string>) => void}) {
  const groups = (Object.keys(GROUPS) as GroupKey[]).map((g) => ({g, ts: tracks.filter((t) => t.group === g)})).filter((x) => x.ts.length);
  const only = (keys: string[]) => new Set(tracks.map((t) => t.key).filter((k) => !keys.includes(k)));
  const flip = (keys: string[], on: boolean) => {
    const next = new Set(off);
    for (const k of keys) if (on) next.delete(k); else next.add(k);
    setOff(next);
  };
  const same = (a: Set<string>, b: Set<string>) => a.size === b.size && [...a].every((k) => b.has(k));
  return (
    <div className="track-bar">
      {groups.map(({g, ts}) => {
        const keys = ts.map((t) => t.key), allOn = keys.every((k) => !off.has(k));
        return (
          <div className="track-group" key={g}>
            {ts.length > 1 &&
              <button className="group-name" onClick={(e) => (e.altKey ? setOff(only(keys)) : flip(keys, !allOn))}>{GROUPS[g]}</button>}
            <div className="chips" role="group" aria-label={GROUPS[g]}>
              {ts.map((t) => (
                <button key={t.key} aria-pressed={!off.has(t.key)} aria-label={t.name}
                        onClick={(e) => (e.altKey ? setOff(only([t.key])) : flip([t.key], off.has(t.key)))}>
                  {t.short}
                </button>
              ))}
            </div>
          </div>
        );
      })}
      <div className="segmented presets" role="group" aria-label="Track presets">
        {PRESETS.map((p) => {
          const target = p.on ? only(p.on) : new Set<string>();
          return <button key={p.name} aria-pressed={same(off, target)} onClick={() => setOff(target)}>{p.name}</button>;
        })}
      </div>
    </div>
  );
}

/** The whole ride, small, with the part in view: click or drag to move there. */
function Overview({meta, view, onMove, hidden}: {meta: RideMeta; view: View; onMove: (t: number) => void; hidden: boolean}) {
  const whole = useMemo(() => ({t0: 0, t1: meta.T}), [meta.T]);
  const {standing, maxV} = useMemo(() => {
    const s = meta.series;
    let m = 10;
    for (const v of s.v_smooth) m = Math.max(m, v ?? 0);
    return {standing: s.mode_smooth.map((ps) => (ps[0] < 0.5 ? 1 : -1)), maxV: m};
  }, [meta.series]);
  const draw = useCallback<Draw>((ctx, w, h) => {
    if (hidden) return;  // blank, but keeping its place: nothing below jumps
    drawStrip(ctx, w, h, whole, standing, ["", cssVar("--surface-2")]);
    drawLine(ctx, w, whole, meta.series.v_smooth, (x) => h - 2 - (x / maxV) * (h - 4), {color: cssVar("--accent"), width: 1});
    ctx.fillStyle = cssVar("--accent") + "22";
    ctx.strokeStyle = cssVar("--accent");
    const x0 = xOf(view.t0, whole, w), x1 = xOf(view.t1, whole, w);
    ctx.fillRect(x0, 0, x1 - x0, h);
    ctx.strokeRect(x0 + 0.5, 0.5, Math.max(x1 - x0 - 1, 1), h - 1);
  }, [meta.series.v_smooth, standing, maxV, view, whole, hidden]);
  const ref = useRef<HTMLDivElement>(null);
  const move = (e: React.PointerEvent) => {
    if (hidden) return;
    const r = ref.current!.getBoundingClientRect();
    onMove(((e.clientX - r.left) / r.width) * meta.T);
  };
  return (
    <div className="track overview">
      <div className="gutter"><span className="name" style={hidden ? {visibility: "hidden"} : undefined}>Whole ride</span></div>
      <div ref={ref} onPointerDown={(e) => { (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId); move(e); }}
           onPointerMove={(e) => e.buttons & 1 && move(e)}>
        <Canvas height={28} draw={draw} />
      </div>
    </div>
  );
}
