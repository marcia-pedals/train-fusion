// How well the gyro and the barometer fit the map if the phone were further north or south
// than where the labels put the train (model/offset_view.py writes <run>/offsets.json): per
// ride and per leg, the localiser's own log-likelihood terms against that offset.
// #/offsets?run=<name>&ride=<id>&sensor=both|yaw|baro
import {useEffect, useMemo, useState} from "react";
import {loadJson, useLoad} from "../lib/data";
import {readHash, replaceHash} from "../lib/hash";
import {lin, pathOf, ticks, useWidth} from "../lib/plot";
import {rideInfo, type RideInfo} from "../lib/rides";
import {loadRuns, runBase, runLabel, type RunMeta} from "../lib/runs";
import {stationCode} from "../lib/stations";

interface Leg {
  from: string; to: string; direction: "SB" | "NB"; length_m: number; speed_labelled: number;
  n_yaw: number; n_baro: number; yaw: number[] | null; baro: number[] | null;
}
interface Ride { ride: string; ride_name: string; direction: "SB" | "NB" | ""; legs: Leg[] }
interface Offsets { offsets: number[]; rides: Ride[] }

type Sensor = "both" | "yaw" | "baro";
const SENSORS: {key: Sensor; label: string}[] = [
  {key: "both", label: "gyro + baro"}, {key: "yaw", label: "gyro"}, {key: "baro", label: "baro"}];

const Y_MIN = -50;  // the plots stop here: below it an offset is ruled out anyway
const NEAR = 2;  // the range given with a best offset: offsets within this much of the best
const M = {l: 46, r: 20, t: 14, b: 30};
const LABEL_ROW = 13;

/** A leg's (or a sum of legs') curve for a sensor; null when no leg has the term. */
function curve(legs: Leg[], sensor: Sensor, n: number): number[] | null {
  const parts = legs.flatMap((l) => (sensor === "both" ? [l.yaw, l.baro] : [l[sensor]])).filter((c): c is number[] => c != null);
  if (!parts.length) return null;
  return Array.from({length: n}, (_, i) => parts.reduce((a, c) => a + c[i], 0));
}

interface Best { at: number; lo: number; hi: number; atZero: number }

/** The best offset, the range within NEAR of it, and how far below the best offset 0 is. */
function best(c: number[] | null, offsets: number[]): Best | null {
  if (!c) return null;
  const top = Math.max(...c);
  const near = offsets.filter((_, i) => c[i] >= top - NEAR);
  const z = offsets.indexOf(0);
  return {at: offsets[c.indexOf(top)], lo: Math.min(...near), hi: Math.max(...near), atZero: c[z] - top};
}

const signed = (m: number) => (m > 0 ? `+${m}` : m < 0 ? `−${-m}` : "0");
const fmtBest = (b: Best | null) => (b ? `${signed(b.at)} m (${signed(b.lo)} … ${signed(b.hi)})` : "–");
const fmtLl = (x: number) => (x > -0.05 ? "0" : `−${(-x).toFixed(1)}`);

const COLOR: Record<string, string> = {SB: "var(--accent)", NB: "var(--filt)", "": "var(--muted)"};

interface Line { key: string; label: string; color: string; values: number[]; strong: boolean; faint: boolean }

/** Curves against offset, each shown relative to its own best, with its label at its peak. */
function OffsetPlot({offsets, lines, width, cursor, onCursor, labelPeaks}: {
  offsets: number[]; lines: Line[]; width: number; cursor: number | null; onCursor: (o: number | null) => void; labelPeaks: boolean;
}) {
  const o0 = offsets[0], o1 = offsets[offsets.length - 1];
  const rel = lines.map((l) => {
    const top = Math.max(...l.values);
    return {...l, rel: l.values.map((v) => Math.max(v - top, Y_MIN)), peak: offsets[l.values.indexOf(top)]};
  });
  // peak labels in rows above the plot, a row up wherever they would overlap
  const x0 = lin(o0, o1, M.l, width - M.r);
  const rows: number[][] = [];
  const placed = labelPeaks ? [...rel].sort((a, b) => a.peak - b.peak).map((l) => {
    const x = x0(l.peak);
    let r = 0;
    while (rows[r]?.some((px) => Math.abs(px - x) < 16)) r++;
    (rows[r] ??= []).push(x);
    return {l, x, r};
  }) : [];
  const top = M.t + rows.length * LABEL_ROW;
  const height = top + 300;
  const y = lin(Y_MIN, 0, height - M.b, top);
  const move = (e: React.MouseEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const o = o0 + ((e.clientX - box.left - M.l) / (width - M.r - M.l)) * (o1 - o0);
    onCursor(o >= o0 && o <= o1 ? Math.round(o / 10) * 10 : null);
  };
  const xs = offsets.map(x0);
  return (
    <svg className="dyn-plot" width={width} height={height} onMouseMove={move} onMouseLeave={() => onCursor(null)}>
      {ticks(Y_MIN, 0, 10).map((t) => <g key={t}>
        <line x1={M.l} x2={width - M.r} y1={y(t)} y2={y(t)} className="grid" />
        <text x={M.l - 6} y={y(t)} className="tick" textAnchor="end" dominantBaseline="middle">{t === 0 ? "best" : fmtLl(t)}</text>
      </g>)}
      {ticks(o0, o1, 50).map((t) => <g key={t}>
        <line x1={x0(t)} x2={x0(t)} y1={top} y2={height - M.b} className={t === 0 ? "axis0" : "grid"} />
        <text x={x0(t)} y={height - M.b + 14} className="tick" textAnchor="middle">{t % 100 === 0 ? signed(t) : ""}</text>
      </g>)}
      <text x={M.l} y={height - 4} className="axis-label">← south</text>
      <text x={width - M.r} y={height - 4} className="axis-label" textAnchor="end">north → (m)</text>
      {rel.filter((l) => !l.strong).map((l) => <path key={l.key} className="mean" opacity={l.faint ? 0.25 : 0.85}
                                                     style={{stroke: l.color, strokeWidth: 1.5}} d={pathOf(xs, l.rel.map(y))} />)}
      {rel.filter((l) => l.strong).map((l) => <g key={l.key}>
        <path className="mean-halo" d={pathOf(xs, l.rel.map(y))} />
        <path className="mean" style={{stroke: l.color, strokeWidth: 3}} d={pathOf(xs, l.rel.map(y))} />
      </g>)}
      {placed.map(({l, x, r}) => <g key={l.key} opacity={l.faint ? 0.35 : 1}>
        <line x1={x} x2={x} y1={M.t + r * LABEL_ROW + 4} y2={y(0)} className="grid" />
        <circle cx={x} cy={y(0)} r={4} style={{fill: l.color, stroke: "var(--surface)", strokeWidth: 2}} />
        <text x={x} y={M.t + r * LABEL_ROW} className="end-label" textAnchor="middle" dominantBaseline="middle"
              fontWeight={l.strong ? 650 : 400}>{l.label}</text>
      </g>)}
      {cursor != null && <line x1={x0(cursor)} x2={x0(cursor)} y1={top} y2={height - M.b} className="cursor" />}
    </svg>
  );
}

const rideTitle = (r: Ride, info?: RideInfo) => `${r.ride_name || r.ride}${info ? ` · ${info.date} ${info.endpoints}` : ""}`;

export default function OffsetsPage() {
  const runs = useLoad(loadRuns);
  if (runs.status === "loading") return <p className="status">Loading…</p>;
  if (runs.status === "error" || runs.value.length === 0) {
    return <div className="status error"><p>No evaluation runs yet.</p>
      {runs.status === "error" && <pre>{runs.error}</pre>}</div>;
  }
  return <Page runs={runs.value} />;
}

function Page({runs}: {runs: RunMeta[]}) {
  const params = readHash().params;
  const known = (name: string | null) => (name && runs.some((r) => r.name === name) ? name : null);
  const [run, setRun] = useState(() => known(params.get("run")) ?? runs[0].name);
  const [sensor, setSensor] = useState<Sensor>(() => (SENSORS.find((s) => s.key === params.get("sensor"))?.key ?? "both"));
  const [ride, setRide] = useState<string | null>(() => params.get("ride"));
  const [cursor, setCursor] = useState<number | null>(null);
  const [legHover, setLegHover] = useState<number | null>(null);
  useEffect(() => replaceHash(["offsets"], {run, sensor, ...(ride ? {ride} : {})}), [run, sensor, ride]);
  const data = useLoad(() => loadJson<Offsets>(`${runBase(run)}/offsets.json`), [run]);
  const [ref, width] = useWidth<HTMLDivElement>();
  const w = Math.max(600, width - 40);

  const d = data.status === "ok" ? data.value : null;
  const info = useMemo(() => d ? rideInfo(d.rides.flatMap((r) => r.legs.map((l) => ({ride: r.ride, from_station: l.from, to_station: l.to}))))
                                : new Map<string, RideInfo>(), [d]);
  const n = d?.offsets.length ?? 0;
  const rides = useMemo(() => d ? d.rides.map((r) => ({
    r, curves: {both: curve(r.legs, "both", n), yaw: curve(r.legs, "yaw", n), baro: curve(r.legs, "baro", n)},
  })) : [], [d, n]);
  const sel = rides.find((x) => x.r.ride === ride) ?? null;
  const at = (c: number[] | null) => (c && cursor != null && d ? c[d.offsets.indexOf(cursor)] - Math.max(...c) : null);

  return (
    <div className="dyn-page" ref={ref}>
      <div className="toolbar">
        <a className="back" href={`#/results?run=${encodeURIComponent(run)}`}>← Results</a>
        <label className="field">Run <select value={run} onChange={(e) => setRun(e.target.value)}>
          {runs.map((r) => <option key={r.name} value={r.name}>{runLabel(r)}</option>)}</select></label>
        <div className="segmented">{SENSORS.map((s) => <button key={s.key} aria-pressed={sensor === s.key}
                                                               onClick={() => setSensor(s.key)}>{s.label}</button>)}</div>
        <span className="key"><span className="sq" style={{background: COLOR.SB}} />southbound</span>
        <span className="key"><span className="sq" style={{background: COLOR.NB}} />northbound</span>
      </div>
      {data.status === "loading" && <p className="status">Loading…</p>}
      {data.status === "error" && <div className="status error">
        <p>This run has no offsets: run <code>python -m model.offset_view {run}</code> from phone-sensor-fusion/, or rerun the pipeline.</p>
        <pre>{data.error}</pre></div>}
      {d && <>
        <p className="off-intro">
          How well the gyro (yaw rate against the track's curvature) and the barometer (against the track's elevation)
          fit the map along each labelled leg if the phone were that far north (+) or south (−) of where the labelled
          speed puts the train. Scored with the localiser's own terms: log-likelihood, each curve relative to its best
          offset, cut off at {Y_MIN}. Ranges are the offsets within {NEAR} of the best.
        </p>
        <div className="dyn-sticky"><div className="dyn-readout">
          {cursor == null ? <span className="muted">Point at a plot to read every curve at that offset.</span> : <>
            <b>{signed(cursor)} m</b>
            {(sel ? sel.r.legs.map((l, i) => ({k: `${i}`, label: `${stationCode(l.from)}→${stationCode(l.to)}`, v: at(curve([l], sensor, n))}))
                  : rides.map((x) => ({k: x.r.ride, label: x.r.ride_name || x.r.ride, v: at(x.curves[sensor])})))
              .filter((x) => x.v != null).map((x) => <span key={x.k}>{x.label} {fmtLl(x.v!)}</span>)}
          </>}
        </div></div>
        <section className="dyn-section">
          <h2>Every ride</h2>
          <OffsetPlot offsets={d.offsets} width={w} cursor={cursor} onCursor={setCursor} labelPeaks
                      lines={rides.filter((x) => x.curves[sensor]).map((x) => ({
                        key: x.r.ride, label: x.r.ride_name || x.r.ride, color: COLOR[x.r.direction], values: x.curves[sensor]!,
                        strong: x.r.ride === ride, faint: ride != null && x.r.ride !== ride}))} />
          <table className="results off-table">
            <thead><tr className="heads">
              <th className="left">ride</th><th className="left">direction</th><th>legs</th><th>gyro s</th><th>baro s</th>
              <th>best, gyro</th><th>best, baro</th><th>best, gyro + baro</th><th>0 m against the best ({SENSORS.find((s) => s.key === sensor)!.label})</th>
            </tr></thead>
            <tbody>{rides.map((x) => {
              const b = best(x.curves[sensor], d.offsets);
              return <tr key={x.r.ride} className={x.r.ride === ride ? "selected" : ""}
                         onClick={() => setRide(x.r.ride === ride ? null : x.r.ride)}>
                <td className="left">{rideTitle(x.r, info.get(x.r.ride))}</td>
                <td className="left">{x.r.direction || "both"}</td>
                <td>{x.r.legs.length}</td>
                <td>{x.r.legs.reduce((a, l) => a + l.n_yaw, 0)}</td>
                <td>{x.r.legs.reduce((a, l) => a + l.n_baro, 0)}</td>
                <td>{fmtBest(best(x.curves.yaw, d.offsets))}</td>
                <td>{fmtBest(best(x.curves.baro, d.offsets))}</td>
                <td>{fmtBest(best(x.curves.both, d.offsets))}</td>
                <td className={b ? "" : "null"}>{b ? fmtLl(b.atZero) : "–"}</td>
              </tr>;
            })}</tbody>
          </table>
          <p className="off-note">Click a ride for its legs. Gyro seconds are the moving seconds the phone was labelled resting;
            a ride with none (phone in a hand) or without a barometer has no curve for it.</p>
        </section>
        {sel && <section className="dyn-section">
          <h2>{rideTitle(sel.r, info.get(sel.r.ride))}: its legs</h2>
          <OffsetPlot offsets={d.offsets} width={w} cursor={cursor} onCursor={setCursor} labelPeaks={false}
                      lines={[...sel.r.legs.flatMap((l, i) => {
                        const c = curve([l], sensor, n);
                        return c ? [{key: `${i}`, label: "", color: COLOR[l.direction], values: c, strong: legHover === i,
                                     faint: legHover != null && legHover !== i}] : [];
                      }), ...(sel.curves[sensor] && legHover == null ? [{key: "all", label: "", color: "var(--text)",
                                                                           values: sel.curves[sensor]!, strong: true, faint: false}] : [])]} />
          <div className="dyn-legend"><span className="key"><span className="ln" style={{background: "var(--text)"}} />the whole ride</span>
            <span className="key"><span className="ln" style={{background: COLOR[sel.r.direction]}} />one leg (point at its row to pick it out)</span></div>
          <table className="results off-table">
            <thead><tr className="heads">
              <th className="left">leg</th><th>length</th><th>speed labelled</th><th>gyro s</th><th>baro s</th>
              <th>best, gyro</th><th>best, baro</th><th>best, gyro + baro</th><th>0 m against the best ({SENSORS.find((s) => s.key === sensor)!.label})</th>
            </tr></thead>
            <tbody>{sel.r.legs.map((l, i) => {
              const b = best(curve([l], sensor, n), d.offsets);
              return <tr key={i} className={legHover === i ? "selected" : ""}
                         onMouseEnter={() => setLegHover(i)} onMouseLeave={() => setLegHover(null)}>
                <td className="left">{stationCode(l.from)}→{stationCode(l.to)}</td>
                <td>{(l.length_m / 1000).toFixed(1)} km</td>
                <td>{Math.round(100 * l.speed_labelled)}%</td>
                <td>{l.n_yaw}</td><td>{l.n_baro}</td>
                <td>{fmtBest(best(l.yaw, d.offsets))}</td>
                <td>{fmtBest(best(l.baro, d.offsets))}</td>
                <td>{fmtBest(best(curve([l], "both", n), d.offsets))}</td>
                <td className={b ? "" : "null"}>{b ? fmtLl(b.atZero) : "–"}</td>
              </tr>;
            })}</tbody>
          </table>
        </section>}
      </>}
    </div>
  );
}
