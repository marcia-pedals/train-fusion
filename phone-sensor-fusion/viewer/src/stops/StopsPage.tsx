// Stops & holds table (#/stops): lists every labelled station stop, labelled signal hold,
// and inferred stop-timeline instance inside each ride's heard-chime window, with start/end
// timing errors (n/a for unpaired FN/FP rows), all / paired / unpaired and station / hold
// filters, and click-through to the ride detail page zoomed around the stop.
import {useEffect, useMemo, useRef, useState} from "react";
import type {SortingState} from "@tanstack/react-table";
import Nav, {WithRuns} from "../components/Nav";
import Segmented from "../components/Segmented";
import type {Legs} from "../generated/tables";
import {loadJson, loadParquet, useLoad} from "../lib/data";
import * as f from "../lib/format";
import {rideHref} from "../lib/hash";
import {rideInfo} from "../lib/rides";
import {runBase, useRunState, type RunMeta} from "../lib/runs";
import {stationCode} from "../lib/stations";
import type {Column, Tone, WithRide} from "../results/columns";
import ResultsTable from "../results/ResultsTable";

interface RawStopRow {
  row_id: string;
  ride: string;
  kind: "station" | "hold";
  status: "paired" | "fn" | "fp";
  place: string;
  t0: number | null;
  t1: number | null;
  duration_s: number | null;
  dist_m: number | null;
  has_chime: boolean | null;
  merges: number | null;
  start_source: string | null;
  end_source: string | null;
  start_err_filt: number | null;
  start_err_settled: number | null;
  start_lat: number | null;
  end_err_filt: number | null;
  end_err_settled: number | null;
  end_lat: number | null;
}

type StopRow = WithRide<RawStopRow>;
type MatchFilter = "all" | "paired" | "unpaired";
type KindFilter = "all" | "station" | "hold";

const fmtErr = (s: number) => `${s >= 0 ? "+" : "−"}${Math.abs(s).toFixed(2)} s`;
const fmtDist = (m: number) => (m >= 1000 ? `${(m / 1000).toFixed(2)} km` : `${Math.round(m)} m`);
const fmtStatus = (st: RawStopRow["status"]) => (st === "paired" ? "paired" : st.toUpperCase());
const fmtPlace = (p: string) => {
  if (!p) return "–";
  for (const sep of ["→", "->", ">"]) {
    if (p.includes(sep)) return p.split(sep).map((s) => stationCode(s.trim())).join("→");
  }
  return stationCode(p);
};

const stopErrTone = (x: number | null): Tone =>
  x == null ? undefined : Math.abs(x) > 1.0 ? "bad" : Math.abs(x) > 0.25 ? "warn" : undefined;
const statusTone = (st: string | null): Tone => (st === "fn" || st === "fp" ? "bad" : undefined);
const absKey = (k: keyof StopRow) => (r: StopRow) => {
  const v = r[k];
  return typeof v === "number" ? Math.abs(v) : null;
};

const STOP_COLUMNS: Column<StopRow>[] = [
  {key: "ride_date", header: "Date", group: "Ride", align: "left", sortBy: (r) => `${r.ride}|${String(Math.round((r.t0 ?? 0) * 10)).padStart(6, "0")}`},
  {key: "ride_endpoints", header: "Endpoints", group: "Ride", align: "left"},
  {key: "kind", header: "Type", group: "Stop", align: "left"},
  {key: "place", header: "Place", group: "Stop", align: "left", format: fmtPlace, nullText: "–"},
  {key: "status", header: "Status", group: "Stop", align: "left", format: fmtStatus, tone: statusTone},
  {key: "duration_s", header: "Duration", group: "Stop", format: f.duration, nullText: "n/a"},
  {key: "start_err_filt", header: "0 s", group: "Start err", format: fmtErr, nullText: "n/a", tone: stopErrTone, summary: "abs", sortBy: absKey("start_err_filt")},
  {key: "start_err_settled", header: "2 s", group: "Start err", format: fmtErr, nullText: "n/a", tone: stopErrTone, summary: "abs", sortBy: absKey("start_err_settled")},
  {key: "start_lat", header: "Lat", group: "Start err", format: fmtErr, nullText: "n/a", summary: "value"},
  {key: "end_err_filt", header: "0 s", group: "End err", format: fmtErr, nullText: "n/a", tone: stopErrTone, summary: "abs", sortBy: absKey("end_err_filt")},
  {key: "end_err_settled", header: "2 s", group: "End err", format: fmtErr, nullText: "n/a", tone: stopErrTone, summary: "abs", sortBy: absKey("end_err_settled")},
  {key: "end_lat", header: "Lat", group: "End err", format: fmtErr, nullText: "n/a", summary: "value"},
  {key: "dist_m", header: "Dist", group: "Instance", format: fmtDist, nullText: "n/a"},
  {key: "merges", header: "Merges", group: "Instance", format: f.count, nullText: "n/a"},
];

const EMPTY_DESCRIBE: Record<string, string> = {};
const DEFAULT_SORTING: SortingState = [{id: "ride_date", desc: true}];
const rowKey = (r: StopRow) => r.row_id;

function stopRowHref(r: StopRow): string {
  if (r.t0 == null || r.t1 == null) return rideHref(r.ride, r.run_name);
  const span = Math.max(r.t1 - r.t0, 0);
  const pad = Math.max(15, 0.25 * span);
  return rideHref(r.ride, r.run_name, Math.max(0, r.t0 - pad), r.t1 + pad);
}

function matches(r: StopRow, q: string): boolean {
  if (!q) return true;
  const hay = [r.ride_date, r.ride_endpoints, r.kind, r.status, r.place, fmtPlace(r.place), r.ride]
    .join(" ")
    .toLowerCase();
  return q.toLowerCase().split(/\s+/).every((w) => hay.includes(w));
}

function useToolbarHeight() {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => document.documentElement.style.setProperty("--toolbar-h", `${el.offsetHeight}px`));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return ref;
}

async function loadStops(run: string): Promise<StopRow[]> {
  const base = runBase(run);
  const [rows, legs] = await Promise.all([
    loadJson<RawStopRow[]>(`${base}/stops.json`),
    loadParquet<Legs>(`${base}/legs.parquet`),
  ]);
  const info = rideInfo(legs.filter((l) => l.variant === legs[0]?.variant));
  return rows.map((r) => {
    const i = info.get(r.ride);
    return {...r, run_name: run, ride_date: i?.date ?? r.ride, ride_endpoints: i?.endpoints ?? ""};
  });
}

export default function StopsPage() {
  return <WithRuns>{(runs) => <StopsView runs={runs} />}</WithRuns>;
}

function StopsView({runs}: {runs: RunMeta[]}) {
  const toolbar = useToolbarHeight();
  const {run, setRun, vs} = useRunState(runs, "stops");
  const [matchFilter, setMatchFilter] = useState<MatchFilter>("all");
  const [kindFilter, setKindFilter] = useState<KindFilter>("all");
  const [query, setQuery] = useState("");

  const data = useLoad(() => loadStops(run), [run]);
  const allRows = data.status === "ok" ? data.value : null;

  const shown = useMemo(() => {
    if (!allRows) return [];
    return allRows.filter((r) => {
      if (matchFilter === "paired" && r.status !== "paired") return false;
      if (matchFilter === "unpaired" && r.status === "paired") return false;
      if (kindFilter !== "all" && r.kind !== kindFilter) return false;
      return matches(r, query);
    });
  }, [allRows, matchFilter, kindFilter, query]);

  const counts = useMemo(() => {
    let paired = 0, fn = 0, fp = 0;
    for (const r of shown) {
      if (r.status === "paired") paired++;
      else if (r.status === "fn") fn++;
      else fp++;
    }
    return {paired, fn, fp};
  }, [shown]);

  return (
    <div className="results-page has-nav">
      <Nav current="stops" runs={runs} run={run} onRun={setRun} vs={vs} />
      <div className="toolbar" ref={toolbar}>
        <span className="field">
          Show <Segmented options={["all", "paired", "unpaired"] as const} value={matchFilter} onChange={setMatchFilter} />
        </span>
        <span className="field">
          Type <Segmented options={["all", "station", "hold"] as const} value={kindFilter} onChange={setKindFilter} />
        </span>
        <input type="search" placeholder="Search" value={query} onChange={(e) => setQuery(e.target.value)} />
        {allRows && (
          <span className="count">
            {shown.length} / {allRows.length} · {counts.paired} paired · {counts.fn} FN · {counts.fp} FP
          </span>
        )}
      </div>

      {data.status === "loading" && <p className="status">Loading…</p>}
      {data.status === "error" && (
        <div className="status error">
          <p>Couldn't load stops for this run.</p>
          <pre>{data.error}</pre>
          <p>Older runs predate <code>stops.json</code>; run <code>python -m pipeline</code> to generate it.</p>
        </div>
      )}
      {allRows && (
        <ResultsTable
          rows={shown}
          columns={STOP_COLUMNS}
          describe={EMPTY_DESCRIBE}
          rowKey={rowKey}
          rowHref={stopRowHref}
          initialSorting={DEFAULT_SORTING}
        />
      )}
    </div>
  );
}
