// The viewer's pages that stand on their own (a ride's page needs a ride, so the tables link
// to those), in a panel fixed down the left edge; a page that shows it takes the class
// "has-nav", which keeps its content clear of it. Above the links sit the run and baseline
// pickers (pages that don't compare against a baseline leave `onVs` unset, keeping the
// baseline carried in the links); the links carry both across pages.
import type {ReactNode} from "react";
import {useLoad} from "../lib/data";
import {loadRuns, runLabel, type RunMeta} from "../lib/runs";

const PAGES = [
  {page: "rides", label: "Rides"},
  {page: "legs", label: "Legs"},
  {page: "leg-errors", label: "Leg errors"},
  {page: "dynamics", label: "Train dynamics"},
  {page: "combs", label: "Fit combs"},
  {page: "comfort", label: "Track comfort"},
] as const;

export type Page = (typeof PAGES)[number]["page"];

export default function Nav({current, runs, run, onRun, vs, onVs}: {
  current: Page;
  runs: RunMeta[];
  run: string;
  onRun: (run: string) => void;
  vs: string | null;
  onVs?: (vs: string | null) => void;
}) {
  const q = new URLSearchParams({run, ...(vs ? {vs} : {})}).toString();
  return (
    <nav className="side-nav">
      <div className="side-nav-controls">
        <select aria-label="Run" value={run} onChange={(e) => onRun(e.target.value)}>
          {runs.map((r) => <option key={r.name} value={r.name}>{runLabel(r)}</option>)}
        </select>
        <select aria-label="Baseline" value={vs ?? ""} disabled={!onVs}
                onChange={onVs ? (e) => onVs(e.target.value || null) : undefined}>
          <option value="">no baseline</option>
          {runs.map((r) => <option key={r.name} value={r.name}>{runLabel(r)}</option>)}
        </select>
      </div>
      {PAGES.map(({page, label}) => (
        <a key={page} href={`#/${page}${q ? `?${q}` : ""}`}
           aria-current={page === current ? "page" : undefined}>{label}</a>
      ))}
    </nav>
  );
}

/** Loads the run list and renders `children` once at least one run exists. */
export function WithRuns({children}: {children: (runs: RunMeta[]) => ReactNode}) {
  const runs = useLoad(loadRuns);
  if (runs.status === "loading") return <p className="status">Loading…</p>;
  if (runs.status === "error" || runs.value.length === 0) {
    return <div className="status error"><p>No evaluation runs yet.</p>
      {runs.status === "error" && <pre>{runs.error}</pre>}
      <p>Run <code>python -m pipeline</code> in <code>phone-sensor-fusion/</code> first.</p></div>;
  }
  return <>{children(runs.value)}</>;
}
