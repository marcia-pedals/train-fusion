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
  formatDateTime,
  formatDuration,
  formatSharing,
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
  const [authBusy, setAuthBusy] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);
  const [authNotice, setAuthNotice] = useState<string | null>(null);

  const [emailInput, setEmailInput] = useState("");
  const [emailLinkUrl, setEmailLinkUrl] = useState<string | null>(null);
  const [confirmEmailInput, setConfirmEmailInput] = useState("");

  const [rides, setRides] = useState<RideItem[] | null>(null);
  const [ridesLoading, setRidesLoading] = useState(false);
  const [ridesError, setRidesError] = useState<string | null>(null);

  // Subscribe to Firebase Auth state.
  useEffect(() => {
    return subscribeAuth((nextUser) => {
      setUser(nextUser);
      setAuthReady(true);
      if (!nextUser) {
        setRides(null);
        setRidesError(null);
      }
    });
  }, []);

  // Handle landing on an emailed sign-in link (/auth/email-link?oobCode=...).
  useEffect(() => {
    const href = window.location.href;
    if (!isEmailLinkUrl(href)) return;
    const saved = readPendingEmail();
    if (!saved) {
      setEmailLinkUrl(href);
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
        }
      })
      .finally(() => {
        if (!cancelled) setAuthBusy(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const loadAccountAndRides = useCallback(async (currentUser: User) => {
    setRidesLoading(true);
    setRidesError(null);
    try {
      await withFreshToken(currentUser, (token) => registerAccount(token));
    } catch (err) {
      if (err instanceof ApiError && (err.status === 403 || err.status === 429 || err.status === 401)) {
        setAuthError(err.message);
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
      setAuthNotice(`We've emailed a sign-in link to ${sentTo}. Open it to finish signing in.`);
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

  async function handleSignOut() {
    setAuthError(null);
    setAuthNotice(null);
    await signOut();
  }

  return (
    <div className="shell">
      <header className="topbar">
        <a className="brand" href="/">
          <img src="/icon-192.png" alt="" width={28} height={28} />
          <span>Train Fusion</span>
        </a>
        {user && (
          <div className="account-bar">
            <span className="account-who">
              {user.email ?? `Signed in with ${providerLabel(user)}`}
            </span>
            <button type="button" className="btn btn-secondary" onClick={handleSignOut}>
              Sign out
            </button>
          </div>
        )}
      </header>

      <main className="main">
        {!authConfigured ? (
          <section className="card">
            <h1>Sign-in not configured</h1>
            <p className="muted">
              This build doesn't have an Identity Platform API key. Run <code>just web-config</code>{" "}
              and restart or rebuild.
            </p>
          </section>
        ) : !authReady ? (
          <p className="muted status-line">Checking sign-in…</p>
        ) : emailLinkUrl && !user ? (
          <section className="card">
            <h1>Finish signing in</h1>
            <p className="muted">
              Enter the email address you requested this sign-in link for.
            </p>
            {authError && <p className="banner banner-error" role="alert">{authError}</p>}
            <form className="stack" onSubmit={handleConfirmEmailSubmit}>
              <label className="field">
                <span>Email address</span>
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
              <div className="row-actions">
                <button type="submit" className="btn btn-primary" disabled={authBusy}>
                  {authBusy ? "Signing in…" : "Sign in"}
                </button>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={handleCancelEmailLink}
                  disabled={authBusy}
                >
                  Cancel
                </button>
              </div>
            </form>
          </section>
        ) : !user ? (
          <section className="card">
            <h1>Your rides</h1>
            <p className="muted">
              Sign in with the same account you use in the Train Fusion app to see the rides linked
              to it.
            </p>

            {authError && <p className="banner banner-error" role="alert">{authError}</p>}
            {authNotice && <p className="banner banner-notice" role="status">{authNotice}</p>}

            <div className="stack">
              <button
                type="button"
                className="btn btn-apple"
                disabled={authBusy}
                onClick={() => void runSignIn(signInWithApple)}
              >
                Continue with Apple
              </button>
              <button
                type="button"
                className="btn btn-google"
                disabled={authBusy}
                onClick={() => void runSignIn(signInWithGoogle)}
              >
                Continue with Google
              </button>
            </div>

            <div className="divider">
              <span>or sign in with an emailed link</span>
            </div>

            <form className="email-form" onSubmit={handleEmailSubmit}>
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
              <button type="submit" className="btn btn-primary" disabled={authBusy}>
                {authBusy ? "Sending…" : "Send link"}
              </button>
            </form>
          </section>
        ) : (
          <section className="rides-section">
            <div className="section-header">
              <div className="section-title">
                <h1>Your rides</h1>
                {rides !== null && <span className="count">{rides.length}</span>}
              </div>
              <button
                type="button"
                className="btn btn-secondary"
                disabled={ridesLoading}
                onClick={() => void loadAccountAndRides(user)}
              >
                {ridesLoading ? "Refreshing…" : "Refresh"}
              </button>
            </div>

            {ridesError && (
              <div className="banner banner-error" role="alert">
                <span>{ridesError}</span>
              </div>
            )}

            {ridesLoading && rides === null ? (
              <p className="muted status-line">Loading your rides…</p>
            ) : rides !== null && rides.length === 0 ? (
              <div className="empty">
                <p>No rides yet.</p>
                <p className="muted">
                  Rides whose Train Measurements or Full Recording you share while signed in to the
                  Train Fusion app will appear here.
                </p>
              </div>
            ) : rides !== null ? (
              <ul className="ride-list">
                {rides.map((ride) => (
                  <RideRow key={ride.id} ride={ride} />
                ))}
              </ul>
            ) : null}
          </section>
        )}
      </main>

      <footer className="footer">
        <a href="/privacy">Privacy policy</a>
      </footer>
    </div>
  );
}

function RideRow({ride}: {ride: RideItem}) {
  const dateText = formatDateTime(ride.startedUnixS, ride.id);
  const duration = formatDuration(ride.startedUnixS, ride.endedUnixS);
  const train = formatTrain(ride.train);
  const stopsCount = ride.hasMeasurements && ride.stops.length > 0
    ? `${ride.stops.length} ${ride.stops.length === 1 ? "stop" : "stops"}`
    : null;
  const metaParts = [dateText, duration, stopsCount, train].filter(
    (part): part is string => part !== null,
  );
  const sharing = formatSharing(ride);

  return (
    <li className="ride-row">
      <div className="ride-title">{rideTitle(ride)}</div>
      <div className="ride-meta">{metaParts.join(" · ")}</div>
      {sharing && <div className="ride-sharing">{sharing}</div>}
    </li>
  );
}
