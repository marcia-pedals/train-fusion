// How the legs' distance errors are spread: a histogram of each leg's error, relative
// (legs.parquet's filt_dist_err or smooth_dist_err) or in metres (filt_dist_m or smooth_dist_m
// less map_m), of one run's first variant. The chosen number of equal bins cover the chosen
// percentile range, widened a little so that a bin is centred on 0; unless the range is all of
// it, one bin on either side collects everything outside. #/leg-errors?run=<name>; the newest
// run by default. Over the bars, the fitted Gaussian core plus Laplace outliers (fit.ts), with
// its parameters. Under it, a table of the legs by station pair, each direction apart or both
// together: how many there are, and their median errors.
import {useEffect, useMemo, useRef, useState} from "react";
import Nav from "../components/Nav";
import Segmented from "../components/Segmented";
import type {Legs} from "../generated/tables";
import {loadParquet, useLoad} from "../lib/data";
import {readHash, replaceHash} from "../lib/hash";
import {loadRuns, runBase, runLabel, type RunMeta} from "../lib/runs";
import {STATION_CODES} from "../lib/stations";
import {fitCoreOutliers} from "./fit";

const H = 320;
const M = {l: 32, r: 20, t: 10, b: 24};
const GAP = 10;  // between the range's bins and those collecting what's outside it [px]
/** The percentile ranges to choose from, by their label. */
const RANGES: Record<string, [number, number]> = {"all": [0, 100], "1% – 99%": [1, 99], "5% – 95%": [5, 95], "10% – 90%": [10, 90]};
const BINS = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100];

type Speeds = "smoothed" | "filtered";
type Kind = "relative" | "absolute";

const signed = (s: string, v: number) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${s}`;
/** Per kind of error: a leg's error, the x axis's tick steps (the first that gives at
 * most 8 ticks is used) and how a value is shown, on the axis and, finer, on hover. */
const KINDS = {
  relative: {
    err: (l: Legs, s: Speeds) => (s === "filtered" ? l.filt_dist_err : l.smooth_dist_err),
    steps: [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1],
    fmt: (v: number) => signed(`${Math.abs(Math.round(v * 100))}%`, v),
    fine: (v: number) => signed(`${Math.abs(v * 100).toFixed(1)}%`, v),
  },
  absolute: {
    err: (l: Legs, s: Speeds) => (s === "filtered" ? l.filt_dist_m : l.smooth_dist_m) - l.map_m,
    steps: [10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    fmt: (v: number) => signed(`${Math.abs(Math.round(v))} m`, v),
    fine: (v: number) => signed(`${Math.abs(Math.round(v))} m`, v),
  },
};
type Scale = (typeof KINDS)[Kind];

export default function LegErrorsPage() {
  const runs = useLoad(loadRuns);
  if (runs.status === "loading") return <p className="status">Loading…</p>;
  if (runs.status === "error" || runs.value.length === 0) {
    return <div className="status error"><p>No evaluation runs yet.</p>
      {runs.status === "error" && <pre>{runs.error}</pre>}</div>;
  }
  return <LegErrors runs={runs.value} />;
}

function LegErrors({runs}: {runs: RunMeta[]}) {
  const known = (name: string | null) => (name && runs.some((r) => r.name === name) ? name : null);
  const [run, setRun] = useState(() => known(readHash().params.get("run")) ?? runs[0].name);
  // the results pages' baseline: not used here, only kept for going back to them
  const vs = known(readHash().params.get("vs"));
  useEffect(() => replaceHash(["leg-errors"], {run, ...(vs ? {vs} : {})}), [run, vs]);
  const data = useLoad(() => loadParquet<Legs>(`${runBase(run)}/legs.parquet`), [run]);
  const [speeds, setSpeeds] = useState<Speeds>("smoothed");
  const [kind, setKind] = useState<Kind>("relative");
  const scale = KINDS[kind];
  const [rangeName, setRangeName] = useState("5% – 95%");
  const [pLo, pHi] = RANGES[rangeName];
  const [bins, setBins] = useState(50);
  const [ref, width] = useWidth<HTMLDivElement>();

  const legs = useMemo(() => (data.status === "ok" ? data.value.filter((l) => l.variant === data.value[0]?.variant) : null), [data]);
  const errs = useMemo(() => legs && legs.map((l) => scale.err(l, speeds)).filter((x) => x != null && isFinite(x)).sort((a, b) => a - b),
    [legs, speeds, scale]);
  const range = errs && errs.length > 0 ? [quantile(errs, pLo / 100), quantile(errs, pHi / 100)] as const : null;

  return (
    <div className="hist-page has-nav" ref={ref}>
      <Nav current="leg-errors" params={{run, ...(vs ? {vs} : {})}}>
        <select aria-label="Run" value={run} onChange={(e) => setRun(e.target.value)}>
          {runs.map((r) => <option key={r.name} value={r.name}>{runLabel(r)}</option>)}</select>
        <select aria-label="Baseline" value={vs ?? ""} disabled>
          <option value="">no baseline</option>
          {runs.map((r) => <option key={r.name} value={r.name}>{runLabel(r)}</option>)}</select>
      </Nav>
      <div className="toolbar">
        <Segmented options={["smoothed", "filtered"] as const} value={speeds} onChange={setSpeeds} />
        <Segmented options={["relative", "absolute"] as const} value={kind} onChange={setKind} />
        <span className="field">
          Range
          <select aria-label="Range" value={rangeName} onChange={(e) => setRangeName(e.target.value)}>
            {Object.keys(RANGES).map((k) => <option key={k}>{k}</option>)}</select>
        </span>
        <span className="field">
          Bins
          <select aria-label="Bins" value={bins} onChange={(e) => setBins(Number(e.target.value))}>
            {BINS.map((b) => <option key={b}>{b}</option>)}</select>
        </span>
      </div>
      {data.status === "loading" && <p className="status">Loading…</p>}
      {data.status === "error" && <div className="status error"><p>Couldn't load the run.</p><pre>{data.error}</pre></div>}
      {errs && <section className="hist-section">
        {errs.length === 0 ? <p className="status">No legs.</p>
          : range && <Histogram xs={errs} range={range} ends={pLo > 0 || pHi < 100} n={bins} scale={scale} width={Math.max(500, width - 40)} />}
      </section>}
      {legs && legs.length > 0 && <section className="hist-section"><PairTable legs={legs} speeds={speeds} /></section>}
    </div>
  );
}

/** One row per station pair (in one direction, or both): its map distance and its legs' count and median errors. */
interface Pair { key: string; from: string; to: string; map: number; count: number; abs: number; rel: number }
type PairColumn = Exclude<keyof Pair, "key">;
const PAIR_COLUMNS: {key: PairColumn; header: string; text: boolean; fmt: (p: Pair) => string}[] = [
  {key: "from", header: "From", text: true, fmt: (p) => p.from},
  {key: "to", header: "To", text: true, fmt: (p) => p.to},
  {key: "map", header: "Map", text: false, fmt: (p) => `${Math.round(p.map).toLocaleString()} m`},
  {key: "count", header: "Count", text: false, fmt: (p) => String(p.count)},
  {key: "abs", header: "Median absolute error", text: false, fmt: (p) => KINDS.absolute.fine(p.abs)},
  {key: "rel", header: "Median relative error", text: false, fmt: (p) => KINDS.relative.fine(p.rel)},
];

/** Stations in their order down the line, north first (STATION_CODES is in that order). */
const LINE_ORDER = new Map(Object.keys(STATION_CODES).map((name, i) => [name, i]));
const northFirst = (a: string, b: string) => ((LINE_ORDER.get(a) ?? 0) <= (LINE_ORDER.get(b) ?? 0) ? [a, b] : [b, a]);

const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

type Directions = "separate" | "combine";

function PairTable({legs, speeds}: {legs: Legs[]; speeds: Speeds}) {
  const [sort, setSort] = useState<{key: PairColumn; desc: boolean}>({key: "count", desc: true});
  const [directions, setDirections] = useState<Directions>("separate");
  const pairs = useMemo(() => {
    const by = new Map<string, {key: string; from: string; to: string; legs: Legs[]}>();
    for (const l of legs) {
      // combined, a pair is named north station first
      const [from, to] = directions === "combine" ? northFirst(l.from_station, l.to_station) : [l.from_station, l.to_station];
      const key = `${from}|${to}`;
      if (!by.has(key)) by.set(key, {key, from, to, legs: []});
      by.get(key)!.legs.push(l);
    }
    return [...by.values()].map(({key, from, to, legs: ls}): Pair => ({
      key, from, to, map: median(ls.map((l) => l.map_m)), count: ls.length,
      abs: median(ls.map((l) => KINDS.absolute.err(l, speeds))), rel: median(ls.map((l) => KINDS.relative.err(l, speeds))),
    }));
  }, [legs, speeds, directions]);
  const sorted = useMemo(() => [...pairs].sort((a, b) => {
    const [x, y] = [a[sort.key], b[sort.key]];
    const c = typeof x === "string" ? x.localeCompare(y as string) : (x as number) - (y as number);
    return sort.desc ? -c : c;
  }), [pairs, sort]);
  // text sorts A to Z first, numbers largest first
  const click = (key: PairColumn, text: boolean) =>
    setSort((s) => (s.key === key ? {key, desc: !s.desc} : {key, desc: !text}));

  return (<div className="pair-layout">
    <table className="pair-table">
      <thead><tr>{PAIR_COLUMNS.map((c) => (
        <th key={c.key} className={c.text ? "left" : undefined} onClick={() => click(c.key, c.text)}
            aria-sort={sort.key === c.key ? (sort.desc ? "descending" : "ascending") : "none"}>
          {c.header}<span className="sort">{sort.key === c.key ? (sort.desc ? "▼" : "▲") : ""}</span></th>
      ))}</tr></thead>
      <tbody>{sorted.map((p) => (
        <tr key={p.key}>{PAIR_COLUMNS.map((c) => <td key={c.key} className={c.text ? "left" : undefined}>{c.fmt(p)}</td>)}</tr>
      ))}</tbody>
    </table>
    <div className="options-card">
      <div className="option">
        <span className="option-label">Directions</span>
        <Segmented options={["separate", "combine"] as const} value={directions} onChange={setDirections} />
      </div>
    </div>
  </div>);
}

/** The q quantile of sorted xs, interpolating between neighbours. */
function quantile(xs: number[], q: number) {
  const i = q * (xs.length - 1);
  const a = Math.floor(i);
  return a + 1 < xs.length ? xs[a] + (i - a) * (xs[a + 1] - xs[a]) : xs[a];
}

/** The edges and width of n equal bins, one of them centred on 0, that cover the range: the
 * narrowest such bins, found by widening them from range / n until they reach. Bins of
 * range / (n - 1) always do, so that's at most a few hundred steps. */
function zeroCentredBins([lo, hi]: readonly [number, number], n: number): [number, number, number] {
  if (!(hi > lo)) return [lo, hi, 0];
  for (let w = (hi - lo) / n; ; w *= 1.0005) {
    const k = Math.floor(lo / w + 0.5);  // the bin lo is in: bin k is centred on k w
    if ((k + n - 0.5) * w >= hi) return [(k - 0.5) * w, (k + n - 0.5) * w, w];
  }
}

function Histogram({xs, range, ends, n, scale, width}: {
  xs: number[]; range: readonly [number, number]; ends: boolean; n: number; scale: Scale; width: number;
}) {
  // n equal bins covering the range, one centred on 0 (the last one closed), and with `ends`
  // one bin each side for what's outside them
  const [lo, hi, w] = zeroCentredBins(range, n);
  const counts = new Array(n).fill(0);
  let below = 0, above = 0;
  for (const v of xs) {
    if (v < lo) below++;
    else if (v > hi) above++;
    else counts[w > 0 ? Math.min(n - 1, Math.floor((v - lo) / w)) : 0]++;
  }
  // the core + outliers fit to every value, as legs per bin: N w pdf(v); it peaks at 0
  const f = useMemo(() => fitCoreOutliers(xs), [xs]);
  const fit = (v: number) => (f ? xs.length * w * f.pdf(v) : 0);
  const fitPeak = lo <= 0 && hi >= 0 ? fit(0) : Math.max(fit(lo), fit(hi));
  const yMax = Math.max(1, below, above, fitPeak, ...counts);

  const barW = (width - M.l - M.r - (ends ? 2 * GAP : 0)) / (n + (ends ? 2 : 0));
  const x0 = M.l + (ends ? barW + GAP : 0);  // where the range's bins start
  const x = (v: number) => x0 + (w > 0 ? (v - lo) / w : 0) * barW;
  const y = (k: number) => H - M.b - (k / yMax) * (H - M.t - M.b);
  const yStep = Math.max(1, Math.ceil(yMax / 5));
  const yTicks = Array.from({length: Math.floor(yMax / yStep) + 1}, (_, i) => i * yStep);
  const xStep = scale.steps.find((st) => (hi - lo) / st <= 8) ?? scale.steps[scale.steps.length - 1];
  const xTicks = [];
  if (w > 0) for (let t = Math.ceil(lo / xStep - 1e-9) * xStep; t <= hi + 1e-9; t += xStep) xTicks.push(+t.toFixed(6));
  // each bin's bar, under a hit area the plot's full height that shows what the bin holds on hover
  const size = (v: number) => scale.fine(v).replace(/^\+/, "");
  const legs = (k: number) => `${k} leg${k === 1 ? "" : "s"}`;
  // the fit's expected legs between two values
  const expected = (a: number, b: number) => (f ? xs.length * (f.cdf(b) - f.cdf(a)) : null);
  const bar = (left: number, k: number, cls: string, key: string | number, what: string, e: number | null) =>
    <g key={key} className="bin" data-tip={`${what}\n${legs(k)}${e == null ? "" : `\nfit: ${e.toFixed(1)}`}`}>
    <rect className="hit" x={left} width={barW} y={M.t} height={H - M.b - M.t} />
    {k > 0 && <rect className={cls} x={left + 0.5} width={Math.max(1, barW - 1)} y={y(k)} height={y(0) - y(k)} />}
  </g>;
  const xEnd = x0 + n * barW;
  const curve = w > 0 && f ? Array.from({length: 201}, (_, i) => lo + (i / 200) * (hi - lo))
    .map((v, i) => `${i ? "L" : "M"}${x(v).toFixed(1)},${y(fit(v)).toFixed(1)}`).join("") : null;
  const outX = [M.l + barW / 2, xEnd + GAP + barW / 2];

  return (
    <svg className="hist-plot" width={width} height={H}>
      {yTicks.map((t) => <g key={t}>
        <line x1={M.l} x2={width - M.r} y1={y(t)} y2={y(t)} className="grid" />
        <text x={M.l - 6} y={y(t)} className="tick" textAnchor="end" dominantBaseline="middle">{t}</text>
      </g>)}
      {ends && bar(M.l, below, "bar out", "below", `below ${scale.fine(lo)}`, expected(-Infinity, lo))}
      {counts.map((k, i) => bar(x0 + i * barW, k, "bar", i, scale.fine(lo + (i + 0.5) * w), expected(lo + i * w, lo + (i + 1) * w)))}
      {ends && bar(xEnd + GAP, above, "bar out", "above", `above ${scale.fine(hi)}`, expected(hi, Infinity))}
      {w > 0 && lo <= 0 && hi >= 0 && <line x1={x(0)} x2={x(0)} y1={M.t} y2={H - M.b} className="zero" />}
      {curve && <path d={curve} className="fit" />}
      {f && <text x={width - M.r} y={M.t + 10} className="fit-params" textAnchor="end">
        core {Math.round(f.pi * 100)}%: σ = {size(f.sigma)} · outliers {Math.round((1 - f.pi) * 100)}%: b = {size(f.b)}</text>}
      {xTicks.map((t) => <text key={t} x={x(t)} y={H - M.b + 16} className="tick" textAnchor="middle">{scale.fmt(t)}</text>)}
      {ends && <>
        <text x={outX[0]} y={H - M.b + 16} className="tick" textAnchor="middle">&lt;</text>
        <text x={outX[1]} y={H - M.b + 16} className="tick" textAnchor="middle">&gt;</text>
        {below > 0 && <text x={outX[0]} y={y(below) - 4} className="tick" textAnchor="middle">{below}</text>}
        {above > 0 && <text x={outX[1]} y={y(above) - 4} className="tick" textAnchor="middle">{above}</text>}
      </>}
    </svg>
  );
}

function useWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [w, setW] = useState(900);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setW(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}
