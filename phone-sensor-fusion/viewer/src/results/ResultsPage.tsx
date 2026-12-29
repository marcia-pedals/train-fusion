// The evaluation's two tables (model/evaluate.py), each its own page: one row per test ride
// (#/rides), or per leg (#/legs); of one run (pipeline.py keeps every run), the newest unless
// the address names one (?run=<name>), and optionally against a baseline run (&vs=<name>).
// Going between the two keeps the search and the other settings.
import {useEffect, useMemo, useRef, useState} from "react";
import type {SortingState} from "@tanstack/react-table";
import {TABLES, type Legs, type Rides} from "../generated/tables";
import {loadParquet, useLoad} from "../lib/data";
import {rideInfo} from "../lib/rides";
import {runBase, runLabel, useRunState, type RunMeta} from "../lib/runs";
import {stationCode} from "../lib/stations";
import Nav, {WithRuns} from "../components/Nav";
import Segmented from "../components/Segmented";
import ColumnPicker, {useHiddenColumns} from "./ColumnPicker";
import {EXTRA_DESCRIPTIONS, LEG_COLUMNS, RIDE_COLUMNS, legRowHref, rideRowHref, type Column, type LegRow, type RideRow} from "./columns";
import ResultsTable from "./ResultsTable";
import {changed} from "./diff";

const describe = (table: keyof typeof TABLES) => ({...EXTRA_DESCRIPTIONS, ...Object.fromEntries(TABLES[table].columns.map((c) =>
  [c.name, c.unit ? `${c.desc} [${c.unit}]` : c.desc]))});

/** Every word of the query appears in the row's text (its strings, station codes included). */
function matches(r: object, q: string) {
  if (!q) return true;
  const strings = Object.values(r).filter((v): v is string => typeof v === "string");
  const hay = [...strings, ...strings.map(stationCode)].join(" ").toLowerCase();
  return q.toLowerCase().split(/\s+/).every((w) => hay.includes(w));
}

/** Keeps --toolbar-h at the sticky toolbar's height, for the table header to stick under it. */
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

export type View = "rides" | "legs";
type Tables = {rides: RideRow[]; legs: LegRow[]};

/** A run's two tables, each row with how to name its ride and the run's name. */
async function loadTables(run: string): Promise<Tables> {
  const base = runBase(run);
  const [rides, legs] = await Promise.all([loadParquet<Rides>(`${base}/rides.parquet`), loadParquet<Legs>(`${base}/legs.parquet`)]);
  const info = rideInfo(legs.filter((l) => l.variant === legs[0]?.variant));
  const add = <R extends {ride: string}>(r: R) => {
    const i = info.get(r.ride);
    return {...r, run_name: run, ride_date: i?.date ?? r.ride, ride_endpoints: i?.endpoints ?? ""};
  };
  return {rides: rides.map(add) as RideRow[], legs: legs.map(add) as LegRow[]};
}

const rideKey = (r: RideRow) => `${r.ride}|${r.variant}`;
const legKey = (r: LegRow) => `${r.ride}|${r.variant}|${r.leg}`;
const DEFAULT_SORTING: SortingState = [{id: "ride_date", desc: true}];

export default function ResultsPage({view}: {view: View}) {
  return <WithRuns>{(runs) => <Results runs={runs} view={view} />}</WithRuns>;
}

function Results({runs, view}: {runs: RunMeta[]; view: View}) {
  const toolbar = useToolbarHeight();
  const {run, setRun, vs, setVs} = useRunState(runs, view);
  const [variant, setVariant] = useState("all measurements");
  const [query, setQuery] = useState("");
  const [changedOnly, setChangedOnly] = useState(false);
  const [byChange, setByChange] = useState(false);
  const [hidden, setHidden] = useHiddenColumns();
  const visible = <R,>(cols: Column<R>[]) => cols.filter((c) => !hidden[view]?.includes(c.key));
  const baseline = vs;

  const data = useLoad(() => Promise.all([loadTables(run), baseline ? loadTables(baseline) : Promise.resolve(null)]),
    [run, baseline]);
  const [tables, baseTables] = data.status === "ok" ? data.value : [null, null];

  const variants = useMemo(() => [...new Set((tables?.rides ?? []).map((r) => r.variant))], [tables]);
  const shownVariant = variants.includes(variant) ? variant : variants[0];
  const base = useMemo(() => baseTables && {
    rides: new Map(baseTables.rides.map((r) => [rideKey(r), r])),
    legs: new Map(baseTables.legs.map((r) => [legKey(r), r])),
  }, [baseTables]);
  const pickRows = <R extends {variant: string}>(rs: R[], key: (r: R) => string, cols: Column<R>[], b?: Map<string, R>) => {
    const ofVariant = rs.filter((r) => r.variant === shownVariant);
    const shown = ofVariant.filter((r) => matches(r, query) && (!changedOnly || !b || changed(cols, r, b.get(key(r)))));
    return {shown, total: ofVariant.length};
  };
  const rides = useMemo(() => pickRows(tables?.rides ?? [], rideKey, RIDE_COLUMNS, base?.rides), [tables, base, shownVariant, query, changedOnly]);
  const legs = useMemo(() => pickRows(tables?.legs ?? [], legKey, LEG_COLUMNS, base?.legs), [tables, base, shownVariant, query, changedOnly]);
  const counts = view === "rides" ? rides : legs;

  const baseMeta = baseline ? runs.find((r) => r.name === baseline) : undefined;

  return (
    <div className="results-page has-nav">
      <Nav current={view} runs={runs} run={run} onRun={setRun} vs={baseline} onVs={setVs} />
      <div className="toolbar" ref={toolbar}>
        {baseline && <>
          <label className="check">
            <input type="checkbox" checked={changedOnly} onChange={(e) => setChangedOnly(e.target.checked)} /> Changed only</label>
          <span className="field">
            Sort by <Segmented options={["value", "change"] as const} value={byChange ? "change" : "value"}
                               onChange={(v) => setByChange(v === "change")} /></span>
        </>}
        {variants.length > 1 && (
          <select value={shownVariant} onChange={(e) => setVariant(e.target.value)}>
            {variants.map((v) => <option key={v}>{v}</option>)}
          </select>
        )}
        <input type="search" placeholder="Search" value={query} onChange={(e) => setQuery(e.target.value)}
               />
        <ColumnPicker key={view} columns={view === "rides" ? RIDE_COLUMNS : LEG_COLUMNS}
                      hidden={hidden[view] ?? []} onChange={(keys) => setHidden(view, keys)} />
        {tables && <span className="count">{counts.shown.length} / {counts.total}</span>}
      </div>

      {data.status === "loading" && <p className="status">Loading…</p>}
      {data.status === "error" && <div className="status error"><p>Couldn't load the run.</p><pre>{data.error}</pre></div>}
      {tables && (view === "rides" ? (
        <ResultsTable rows={rides.shown} columns={visible(RIDE_COLUMNS)} describe={describe("rides")} rowKey={rideKey} rowHref={rideRowHref}
                      base={base?.rides} baseName={baseMeta && runLabel(baseMeta)} byChange={!!baseline && byChange}
                      initialSorting={DEFAULT_SORTING} />
      ) : (
        <ResultsTable rows={legs.shown} columns={visible(LEG_COLUMNS)} describe={describe("legs")} rowKey={legKey} rowHref={legRowHref}
                      base={base?.legs} baseName={baseMeta && runLabel(baseMeta)} byChange={!!baseline && byChange}
                      initialSorting={DEFAULT_SORTING} />
      ))}
    </div>
  );
}
