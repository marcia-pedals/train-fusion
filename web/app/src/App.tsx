import type {User} from "firebase/auth";
import {type FormEvent, useCallback, useEffect, useState} from "react";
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
  type RideItem,
  formatDate,
  formatDirection,
  formatDuration,
  formatTime,
  formatTrain,
  mergeRides,
  rideTitle,
} from "./rides";

type BusyProvider = "google" | "apple" | "email" | "confirm-email" | null;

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
  const [busyProvider, setBusyProvider] = useState<BusyProvider>(null);
  const [authError, setAuthError] = useState<string | null>(null);
  const [authNotice, setAuthNotice] = useState<string | null>(null);

  const [emailInput, setEmailInput] = useState("");
  const [emailLinkUrl, setEmailLinkUrl] = useState<string | null>(null);
  const [confirmEmailInput, setConfirmEmailInput] = useState("");

  const [rides, setRides] = useState<RideItem[] | null>(null);
  const [ridesLoading, setRidesLoading] = useState(false);
  const [ridesError, setRidesError] = useState<string | null>(null);

  const authBusy = busyProvider !== null;

  useEffect(() => {
    return subscribeAuth((nextUser) => {
      setUser(nextUser);
      setAuthReady(true);
      if (nextUser) {
        setSignInOpen(false);
      } else {
        setRides(null);
        setRidesError(null);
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
    setBusyProvider("confirm-email");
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
        if (!cancelled) setBusyProvider(null);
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

  async function runSignIn(provider: Exclude<BusyProvider, null>, action: () => Promise<unknown>) {
    setBusyProvider(provider);
    setAuthError(null);
    setAuthNotice(null);
    try {
      await action();
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Sign-in failed.");
    } finally {
      setBusyProvider(null);
    }
  }

  function handleEmailSubmit(e: FormEvent) {
    e.preventDefault();
    void runSignIn("email", async () => {
      const sentTo = await sendEmailLink(emailInput);
      setEmailInput("");
      setAuthNotice(`Sign-in link emailed to ${sentTo}. Open it to finish signing in.`);
    });
  }

  function handleConfirmEmailSubmit(e: FormEvent) {
    e.preventDefault();
    if (!emailLinkUrl) return;
    void runSignIn("confirm-email", async () => {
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
            <span className="brand-name">TRAIN FUSION</span>
          </a>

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
              </>
            ) : (
              <button type="button" className="utility-link" onClick={openSignIn}>
                Sign In
              </button>
            )}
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
            <nav className="rail" aria-label="Navigation">
              <ul className="nav-list">
                <li>
                  <a className="nav-item nav-item-active" href="/" aria-current="page">
                    Your Rides
                  </a>
                </li>
              </ul>
            </nav>

            <section className="catalog">
              <div className="catalog-bar">
                <div className="catalog-heading">
                  <h1>YOUR RIDES</h1>
                  {rides !== null && (
                    <span className="catalog-count">
                      {rides.length} {rides.length === 1 ? "ride" : "rides"}
                    </span>
                  )}
                </div>
              </div>

              {ridesError && (
                <div className="notice notice-error" role="alert">{ridesError}</div>
              )}

              {ridesLoading && rides === null ? (
                <p className="status-msg">Loading rides…</p>
              ) : rides !== null && rides.length === 0 ? (
                <div className="empty-box">
                  <strong>No rides linked to this account yet.</strong>
                  <p>
                    Rides whose Train Measurements or Full Recording you share while signed in to
                    the Train Fusion app will appear here.
                  </p>
                </div>
              ) : rides !== null ? (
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
                      </tr>
                    </thead>
                    <tbody>
                      {rides.map((ride) => (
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

      <footer className="foot">
        <a href="/privacy">Privacy Policy</a>
      </footer>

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
                        {busyProvider === "confirm-email" ? "Signing in…" : "Sign In"}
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
                      onClick={() => void runSignIn("google", signInWithGoogle)}
                    >
                      Continue with Google
                    </button>
                    <button
                      type="button"
                      className="btn btn-default"
                      disabled={authBusy}
                      onClick={() => void runSignIn("apple", signInWithApple)}
                    >
                      Continue with Apple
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
                      {busyProvider === "email" ? "Sending…" : "Send Link"}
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
    </tr>
  );
}
