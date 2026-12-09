// The evaluation runs the pipeline kept (pipeline.py), listed by the dev server (vite.config.ts).
import {useEffect, useState} from "react";
import {loadJson} from "./data";
import {readHash, replaceHash} from "./hash";

export interface RunMeta {
  name: string;
  named: boolean;  // given with --name (else the name is the start time)
  written: string;  // ISO time
  ablate: boolean;
}

export const loadRuns = () => loadJson<RunMeta[]>("/runs.json");

/** A run's folder as served. */
export const runBase = (name: string) => `/data/eval/runs/${encodeURIComponent(name)}`;

/** "my-change · <day month time>", or just the time for an unnamed run, for a run picker. */
export function runLabel(r: RunMeta) {
  const when = new Date(r.written).toLocaleString(undefined, {day: "numeric", month: "short", hour: "2-digit", minute: "2-digit"});
  return (r.named ? `${r.name} · ${when}` : when) + (!r.named && r.ablate ? " · ablate" : "");
}

/** Run and optional baseline from the URL hash (defaulting to the newest run), kept in sync with the hash. */
export function useRunState(runs: RunMeta[], page: string) {
  const known = (name: string | null) => (name && runs.some((r) => r.name === name) ? name : null);
  const [run, setRun] = useState(() => known(readHash().params.get("run")) ?? runs[0].name);
  const [vs, setVs] = useState(() => known(readHash().params.get("vs")));
  useEffect(() => replaceHash([page], {run, ...(vs ? {vs} : {})}), [run, vs, page]);
  return {run, setRun, vs, setVs};
}
