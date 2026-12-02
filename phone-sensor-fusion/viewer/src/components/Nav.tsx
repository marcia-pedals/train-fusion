// The viewer's pages that stand on their own (a ride's page needs a ride, so the tables link
// to those), in a panel fixed down the left edge; a page that shows it takes the class
// "has-nav", which keeps its content clear of it. The links carry the page's run (and
// baseline), which the other pages take up or ignore. Above the links, the page's own
// controls for which run it shows (`children`).
import type {ReactNode} from "react";

const PAGES = [
  {page: "rides", label: "Rides"},
  {page: "legs", label: "Legs"},
  {page: "leg-errors", label: "Leg errors"},
  {page: "dynamics", label: "Train dynamics"},
] as const;

export default function Nav({current, params, children}: {
  current: (typeof PAGES)[number]["page"]; params: Record<string, string>; children?: ReactNode;
}) {
  const q = new URLSearchParams(params).toString();
  return (
    <nav className="side-nav">
      {children && <div className="side-nav-controls">{children}</div>}
      {PAGES.map(({page, label}) => (
        <a key={page} href={`#/${page}${q ? `?${q}` : ""}`}
           aria-current={page === current ? "page" : undefined}>{label}</a>
      ))}
    </nav>
  );
}
