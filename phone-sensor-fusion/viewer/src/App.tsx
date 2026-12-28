// The pages, chosen by the address: #/rides and #/legs (the evaluation's tables; #/results,
// from before they were two pages, is #/rides, or #/legs with view=legs),
// #/ride/<id>?t0=&t1=&t= (one ride in detail, zoomed to [t0, t1], cursor at t) and
// #/dynamics (the train dynamics a run learned) and #/leg-errors (a histogram of the legs'
// distance errors).
import {useHash} from "./lib/hash";
import CombsPage from "./combs/CombsPage";
import ComfortPage from "./comfort/ComfortPage";
import DynamicsPage from "./dynamics/DynamicsPage";
import LegErrorsPage from "./legerrors/LegErrorsPage";
import ResultsPage from "./results/ResultsPage";
import RidePage from "./ride/RidePage";

export default function App() {
  const {path, params} = useHash();
  if (path[0] === "ride" && path[1]) return <RidePage key={path[1]} id={path[1]} />;
  if (path[0] === "dynamics") return <DynamicsPage />;
  if (path[0] === "combs") return <CombsPage />;
  if (path[0] === "comfort") return <ComfortPage />;
  if (path[0] === "leg-errors") return <LegErrorsPage />;
  const legs = path[0] === "legs" || (path[0] === "results" && params.get("view") === "legs");
  return <ResultsPage view={legs ? "legs" : "rides"} />;
}
