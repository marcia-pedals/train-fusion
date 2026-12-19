import type {User} from "firebase/auth";
import {type FormEvent, useCallback, useEffect, useMemo, useState} from "react";
import {ApiError, listMeasurements, listUploads, registerAccount} from "./api";
import {
  authConfigured,
  completeEmailLink,
  isEmailLinkUrl,
  providerLabel,
  readPendingEmail,
  sendEmailLink,
  signInWithApple,
  signInWithGoogle,
  signOut,
  subscribeAuth,
} from "./auth";
import {
  type DirectionFilter,
  type RideItem,
  type SharedFilter,
  filterRides,
  formatDate,
  formatDirection,
  formatDuration,
  formatTime,
  formatTrain,
  mergeRides,
  rideTitle,
} from "./rides";

function clearUrlQuery(): void {
  if (window.location.pathname !== "/" || window.location.search || window.location.hash) {
    window.history.replaceState(null, "", "/");
  }
}

async function withFreshToken<T>(user: User, run: (token: string) => Promise<T>): Promise<T> {
  const token = await user.getIdToken();
  try {
    return await run(token);
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) {
      const fresh = await user.getIdToken(true);
      return await run(fresh);
    }
    throw err;
  }
}

export function App() {
  const [user, setUser] = useState<User | null>(null);
  const [authReady, setAuthReady] = useState(!authConfigured);
  const [signInOpen, setSignInOpen] = useState(false);
  const [authBusy, setAuthBusy] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);
  const [authNotice, setAuthNotice] = useState<string | null>(null);

  const [emailInput, setEmailInput] = useState("");
  const [emailLinkUrl, setEmailLinkUrl] = useState<string | null>(null);
  const [confirmEmailInput, setConfirmEmailInput] = useState("");

  const [rides, setRides] = useState<RideItem[] | null>(null);
  const [ridesLoading, setRidesLoading] = useState(false);
  const [ridesError, setRidesError] = useState<string | null>(null);

  const [query, setQuery] = useState("");
  const [sharedFilter, setSharedFilter] = useState<SharedFilter>("all");
  const [directionFilter, setDirectionFilter] = useState<DirectionFilter>("all");

  useEffect(() => {
    return subscribeAuth((nextUser) => {
      setUser(nextUser);
      setAuthReady(true);
      if (nextUser) {
        setSignInOpen(false);
      } else {
        setRides(null);
        setRidesError(null);
        setQuery("");
        setSharedFilter("all");
        setDirectionFilter("all");
      }
    });
  }, []);

  useEffect(() => {
    const href = window.location.href;
    if (!isEmailLinkUrl(href)) return;
    const saved = readPendingEmail();
    if (!saved) {
      setEmailLinkUrl(href);
      setSignInOpen(true);
      return;
    }
    let cancelled = false;
    setAuthBusy(true);
    setAuthError(null);
    completeEmailLink(saved, href)
      .then(() => {
        if (!cancelled) clearUrlQuery();
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          clearUrlQuery();
          setAuthError(err instanceof Error ? err.message : "Couldn't complete email sign-in.");
          setSignInOpen(true);
        }
      })
      .finally(() => {
        if (!cancelled) setAuthBusy(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!signInOpen) return;
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") setSignInOpen(false);
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [signInOpen]);

  const loadAccountAndRides = useCallback(async (currentUser: User) => {
    setRidesLoading(true);
    setRidesError(null);
    try {
      await withFreshToken(currentUser, (token) => registerAccount(token));
    } catch (err) {
      if (err instanceof ApiError && (err.status === 403 || err.status === 429 || err.status === 401)) {
        setAuthError(err.message);
        setSignInOpen(true);
        await signOut();
        setRidesLoading(false);
        return;
      }
      setRidesError(err instanceof Error ? err.message : "Couldn't reach the server.");
      setRidesLoading(false);
      return;
    }

    try {
      const [measurements, uploads] = await withFreshToken(currentUser, (token) =>
        Promise.all([listMeasurements(token), listUploads(token)]),
      );
      setRides(mergeRides(measurements, uploads));
    } catch (err) {
      if (err instanceof ApiError && (err.status === 403 || err.status === 401)) {
        setAuthError(err.message);
        setSignInOpen(true);
        await signOut();
        return;
      }
      setRidesError(err instanceof Error ? err.message : "Couldn't load your rides.");
    } finally {
      setRidesLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!user) return;
    void loadAccountAndRides(user);
  }, [user, loadAccountAndRides]);

  const counts = useMemo(() => {
    const list = rides ?? [];
    let measurements = 0;
    let recordings = 0;
    let southbound = 0;
    let northbound = 0;
    let stops = 0;
    for (const r of list) {
      if (r.hasMeasurements) measurements++;
      if (r.recordingStatus === "complete") recordings++;
      const dir = (r.direction ?? "").toLowerCase();
      if (dir === "southbound") southbound++;
      if (dir === "northbound") northbound++;
      stops += r.stops.length;
    }
    return {total: list.length, measurements, recordings, southbound, northbound, stops};
  }, [rides]);

  const visibleRides = useMemo(() => {
    if (!rides) return null;
    return filterRides(rides, {query, shared: sharedFilter, direction: directionFilter});
  }, [rides, query, sharedFilter, directionFilter]);

  const hasActiveFilter = query.trim().length > 0 || sharedFilter !== "all" || directionFilter !== "all";

  function clearFilters() {
    setQuery("");
    setSharedFilter("all");
    setDirectionFilter("all");
  }

  async function runSignIn(action: () => Promise<unknown>) {
    setAuthBusy(true);
    setAuthError(null);
    setAuthNotice(null);
    try {
      await action();
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Sign-in failed.");
    } finally {
      setAuthBusy(false);
    }
  }

  function handleEmailSubmit(e: FormEvent) {
    e.preventDefault();
    void runSignIn(async () => {
      const sentTo = await sendEmailLink(emailInput);
      setEmailInput("");
      setAuthNotice(`Sign-in link emailed to ${sentTo}. Open it to finish signing in.`);
    });
  }

  function handleConfirmEmailSubmit(e: FormEvent) {
    e.preventDefault();
    if (!emailLinkUrl) return;
    void runSignIn(async () => {
      await completeEmailLink(confirmEmailInput, emailLinkUrl);
      setEmailLinkUrl(null);
      setConfirmEmailInput("");
      clearUrlQuery();
    });
  }

  function handleCancelEmailLink() {
    setEmailLinkUrl(null);
    setConfirmEmailInput("");
    setAuthError(null);
    clearUrlQuery();
  }

  function openSignIn() {
    setAuthError(null);
    setAuthNotice(null);
    setSignInOpen(true);
  }

  function closeSignIn() {
    if (emailLinkUrl) {
      handleCancelEmailLink();
    }
    setSignInOpen(false);
  }

  async function handleSignOut() {
    setAuthError(null);
    setAuthNotice(null);
    await signOut();
  }

  return (
    <div className="page">
      <header className="masthead">
        <div className="masthead-inner">
          <a className="brand" href="/">
            <img src="/icon-192.png" alt="" width={22} height={22} />
            <span className="brand-name">TRAIN FUSION</span>
          </a>

          {user && (
            <div className="search-wrap">
              <label className="sr-only" htmlFor="ride-filter">Filter rides</label>
              <input
                id="ride-filter"
                type="search"
                className="search-input"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filter by station, trip, car, or ID"
              />
              {query && (
                <button type="button" className="search-clear" onClick={() => setQuery("")}>
                  Clear
                </button>
              )}
            </div>
          )}

          <nav className="utility-nav" aria-label="Account">
            {user ? (
              <>
                <span className="utility-who">
                  {user.email ?? `Signed in with ${providerLabel(user)}`}
                </span>
                <span className="utility-sep" aria-hidden="true">|</span>
                <button type="button" className="utility-link" onClick={handleSignOut}>
                  Sign Out
                </button>
                <span className="utility-sep" aria-hidden="true">|</span>
              </>
            ) : (
              <>
                <button type="button" className="btn btn-default btn-sm" onClick={openSignIn}>
                  Sign In
                </button>
                <span className="utility-sep" aria-hidden="true">|</span>
              </>
            )}
            <a className="utility-link" href="/privacy">Privacy Policy</a>
          </nav>
        </div>
      </header>

      <main className="workspace">
        {!user ? (
          <div className="home">
            <p className="home-text">Hear and feel trains.</p>
          </div>
        ) : (
          <div className="catalog-layout">
            <aside className="rail" aria-label="Ride summary and filters">
              <div className="rail-block">
                <div className="rail-head">SUMMARY</div>
                <dl className="spec-kv">
                  <div>
                    <dt>Total Rides</dt>
                    <dd>{counts.total}</dd>
                  </div>
                  <div>
                    <dt>Measurements</dt>
                    <dd>{counts.measurements}</dd>
                  </div>
                  <div>
                    <dt>Full Recordings</dt>
                    <dd>{counts.recordings}</dd>
                  </div>
                  <div>
                    <dt>Stops Recorded</dt>
                    <dd>{counts.stops}</dd>
                  </div>
                </dl>
              </div>

              <div className="rail-block">
                <div className="rail-head">SHARED DATA</div>
                <ul className="facet-list">
                  <FacetButton
                    label="All"
                    count={counts.total}
                    active={sharedFilter === "all"}
                    onClick={() => setSharedFilter("all")}
                  />
                  <FacetButton
                    label="Measurements"
                    count={counts.measurements}
                    active={sharedFilter === "measurements"}
                    onClick={() => setSharedFilter("measurements")}
                  />
                  <FacetButton
                    label="Full Recording"
                    count={counts.recordings}
                    active={sharedFilter === "recording"}
                    onClick={() => setSharedFilter("recording")}
                  />
                </ul>
              </div>

              <div className="rail-block">
                <div className="rail-head">DIRECTION</div>
                <ul className="facet-list">
                  <FacetButton
                    label="All"
                    count={counts.total}
                    active={directionFilter === "all"}
                    onClick={() => setDirectionFilter("all")}
                  />
                  <FacetButton
                    label="Southbound"
                    count={counts.southbound}
                    active={directionFilter === "southbound"}
                    onClick={() => setDirectionFilter("southbound")}
                  />
                  <FacetButton
                    label="Northbound"
                    count={counts.northbound}
                    active={directionFilter === "northbound"}
                    onClick={() => setDirectionFilter("northbound")}
                  />
                </ul>
              </div>

              {hasActiveFilter && (
                <div className="rail-block">
                  <button type="button" className="clear-link" onClick={clearFilters}>
                    Clear All Filters
                  </button>
                </div>
              )}
            </aside>

            <section className="catalog">
              <div className="catalog-bar">
                <div className="catalog-heading">
                  <h1>YOUR RIDES</h1>
                  {visibleRides !== null && (
                    <span className="catalog-count">
                      {hasActiveFilter
                        ? `Showing ${visibleRides.length} of ${counts.total}`
                        : `${counts.total} ${counts.total === 1 ? "ride" : "rides"}`}
                    </span>
                  )}
                </div>
                <button
                  type="button"
                  className="btn btn-default btn-sm"
                  disabled={ridesLoading}
                  onClick={() => void loadAccountAndRides(user)}
                >
                  {ridesLoading ? "Refreshing…" : "Refresh"}
                </button>
              </div>

              {ridesError && (
                <div className="notice notice-error" role="alert">{ridesError}</div>
              )}

              {ridesLoading && visibleRides === null ? (
                <p className="status-msg">Loading rides…</p>
              ) : visibleRides !== null && counts.total === 0 ? (
                <div className="empty-box">
                  <strong>No rides linked to this account yet.</strong>
                  <p>
                    Rides whose Train Measurements or Full Recording you share while signed in to
                    the Train Fusion app will appear here.
                  </p>
                </div>
              ) : visibleRides !== null && visibleRides.length === 0 ? (
                <div className="empty-box">
                  <strong>No rides match the current filter.</strong>
                  <p>
                    <button type="button" className="clear-link" onClick={clearFilters}>
                      Reset filters
                    </button>
                  </p>
                </div>
              ) : visibleRides !== null ? (
                <div className="table-wrap">
                  <table className="spec-table">
                    <thead>
                      <tr>
                        <th scope="col">Date</th>
                        <th scope="col">Time</th>
                        <th scope="col">Dir</th>
                        <th scope="col">Route</th>
                        <th scope="col" className="num">Duration</th>
                        <th scope="col" className="num">Stops</th>
                        <th scope="col">Train</th>
                        <th scope="col">Shared</th>
                      </tr>
                    </thead>
                    <tbody>
                      {visibleRides.map((ride) => (
                        <RideRow key={ride.id} ride={ride} />
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : null}
            </section>
          </div>
        )}
      </main>

      {signInOpen && !user && (
        <div
          className="modal-backdrop"
          onClick={(e) => {
            if (e.target === e.currentTarget) closeSignIn();
          }}
        >
          <div className="modal" role="dialog" aria-modal="true" aria-label="Sign in">
            <div className="modal-close-row">
              <button
                type="button"
                className="modal-close"
                aria-label="Close"
                onClick={closeSignIn}
              >
                ×
              </button>
            </div>
            <div className="modal-body">
              {!authConfigured ? (
                <p className="muted">
                  This build is missing <code>VITE_FIREBASE_API_KEY</code>. Run{" "}
                  <code>just web-config</code> and restart or rebuild.
                </p>
              ) : !authReady ? (
                <p className="muted">Checking account session…</p>
              ) : emailLinkUrl ? (
                <>
                  <p className="panel-lead">
                    Enter the email address you requested this sign-in link for.
                  </p>
                  {authError && <div className="notice notice-error" role="alert">{authError}</div>}
                  <form className="form-stack" onSubmit={handleConfirmEmailSubmit}>
                    <label className="field">
                      <span className="field-label">EMAIL ADDRESS</span>
                      <input
                        type="email"
                        autoComplete="email"
                        required
                        value={confirmEmailInput}
                        onChange={(e) => setConfirmEmailInput(e.target.value)}
                        disabled={authBusy}
                        placeholder="you@example.com"
                      />
                    </label>
                    <div className="btn-row">
                      <button type="submit" className="btn btn-default" disabled={authBusy}>
                        {authBusy ? "Signing in…" : "Sign In"}
                      </button>
                      <button
                        type="button"
                        className="btn btn-default"
                        onClick={closeSignIn}
                        disabled={authBusy}
                      >
                        Cancel
                      </button>
                    </div>
                  </form>
                </>
              ) : (
                <>
                  {authError && <div className="notice notice-error" role="alert">{authError}</div>}
                  {authNotice && <div className="notice notice-info" role="status">{authNotice}</div>}

                  <div className="provider-stack">
                    <button
                      type="button"
                      className="btn btn-default"
                      disabled={authBusy}
                      onClick={() => void runSignIn(signInWithApple)}
                    >
                      Continue with Apple
                    </button>
                    <button
                      type="button"
                      className="btn btn-default"
                      disabled={authBusy}
                      onClick={() => void runSignIn(signInWithGoogle)}
                    >
                      Continue with Google
                    </button>
                  </div>

                  <div className="rule-label">
                    <span>EMAILED SIGN-IN LINK</span>
                  </div>

                  <form className="email-row" onSubmit={handleEmailSubmit}>
                    <label className="sr-only" htmlFor="signin-email">Email address</label>
                    <input
                      id="signin-email"
                      type="email"
                      autoComplete="email"
                      required
                      value={emailInput}
                      onChange={(e) => setEmailInput(e.target.value)}
                      disabled={authBusy}
                      placeholder="you@example.com"
                    />
                    <button type="submit" className="btn btn-default" disabled={authBusy}>
                      {authBusy ? "Sending…" : "Send Link"}
                    </button>
                  </form>
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function FacetButton({
  label,
  count,
  active,
  onClick,
}: {
  label: string;
  count: number;
  active: boolean;
  onClick: () => void;
}) {
  return (
    <li>
      <button
        type="button"
        className={active ? "facet facet-active" : "facet"}
        aria-pressed={active}
        onClick={onClick}
      >
        <span>{label}</span>
        <span className="facet-count">{count}</span>
      </button>
    </li>
  );
}

function RideRow({ride}: {ride: RideItem}) {
  const duration = formatDuration(ride.startedUnixS, ride.endedUnixS);
  const train = formatTrain(ride.train);
  const stops = ride.hasMeasurements ? String(ride.stops.length) : "—";
  const dir = formatDirection(ride.direction);

  return (
    <tr>
      <td className="nowrap mono">{formatDate(ride.startedUnixS, ride.id)}</td>
      <td className="nowrap mono">{formatTime(ride.startedUnixS)}</td>
      <td className="nowrap mono dir-cell">{dir}</td>
      <td className="route-cell">{rideTitle(ride)}</td>
      <td className="num mono">{duration ?? "—"}</td>
      <td className="num mono">{stops}</td>
      <td className="nowrap train-cell">{train ?? "—"}</td>
      <td className="nowrap">
        <span className="tag-group">
          {ride.hasMeasurements && <span className="tag tag-meas">Measurements</span>}
          {ride.recordingStatus === "complete" && <span className="tag tag-rec">Recording</span>}
          {ride.recordingStatus === "pending" && <span className="tag tag-pend">Uploading</span>}
        </span>
      </td>
    </tr>
  );
}
