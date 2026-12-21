import type {User} from "firebase/auth";
import {type FormEvent, type MouseEvent, useCallback, useEffect, useRef, useState} from "react";
import {
  type AccountRole,
  type RegisterResult,
  type SpeedUnit,
  ApiError,
  getRide,
  listAdminRides,
  listMeasurements,
  listUploads,
  registerAccount,
  updateAccount,
} from "./api";
import {RideDetailView} from "./RideDetailView";
import {SettingsView} from "./SettingsView";
import {
  type SessionHint,
  authConfigured,
  clearSessionHint,
  completeEmailLink,
  isEmailLinkUrl,
  readPendingEmail,
  readSessionHint,
  sendEmailLink,
  signInWithApple,
  signInWithGoogle,
  signOut,
  subscribeAuth,
  userLabel,
  writeSessionHint,
} from "./auth";
import {
  type AdminRideItem,
  type AppRoute,
  type RideDetail,
  type RideItem,
  buildRideDetail,
  formatDate,
  formatDuration,
  formatOwner,
  formatTime,
  formatTrain,
  mergeAdminRides,
  mergeRides,
  parseRoute,
  rideHref,
  rideTitle,
} from "./rides";

type BusyProvider = "google" | "apple" | "email" | "confirm-email" | null;
type ListSection = "rides" | "admin";

function sectionFromHistoryState(): ListSection {
  const state = window.history.state as {from?: unknown} | null;
  return state?.from === "admin" ? "admin" : "rides";
}

interface DetailState {
  ride: RideDetail | null;
  loading: boolean;
  error: string | null;
  notFound: boolean;
}

const EMPTY_DETAIL: DetailState = {
  ride: null,
  loading: false,
  error: null,
  notFound: false,
};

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
  const [sessionHint, setSessionHint] = useState<SessionHint | null>(() =>
    authConfigured ? readSessionHint() : null,
  );
  const [confirmedRole, setConfirmedRole] = useState<AccountRole | null>(null);
  const [confirmedSpeedUnit, setConfirmedSpeedUnit] = useState<SpeedUnit | null>(null);
  const [savingSettings, setSavingSettings] = useState(false);
  const [settingsError, setSettingsError] = useState<string | null>(null);
  const [route, setRoute] = useState<AppRoute>(() => parseRoute(window.location.pathname));
  const [rideOrigin, setRideOrigin] = useState<ListSection>(() => sectionFromHistoryState());
  const [authReady, setAuthReady] = useState(!authConfigured);
  const [signInOpen, setSignInOpen] = useState(false);
  const [busyProvider, setBusyProvider] = useState<BusyProvider>(null);
  const [authError, setAuthError] = useState<string | null>(null);
  const [authNotice, setAuthNotice] = useState<string | null>(null);

  const [emailInput, setEmailInput] = useState("");
  const [emailLinkUrl, setEmailLinkUrl] = useState<string | null>(null);
  const [confirmEmailInput, setConfirmEmailInput] = useState("");

  const [rides, setRides] = useState<RideItem[] | null>(null);
  const [ridesError, setRidesError] = useState<string | null>(null);

  const [adminRides, setAdminRides] = useState<AdminRideItem[] | null>(null);
  const [adminError, setAdminError] = useState<string | null>(null);

  const [detailState, setDetailState] = useState<DetailState>(EMPTY_DETAIL);

  const accountPromiseRef = useRef<{uid: string; promise: Promise<RegisterResult>} | null>(null);
  const contentScrollRef = useRef<HTMLDivElement | null>(null);

  const authBusy = busyProvider !== null;
  const signedIn = user !== null || (!authReady && sessionHint !== null);
  const accountLabel = user ? userLabel(user) : (sessionHint?.label ?? "");
  const displayRole: AccountRole = confirmedRole ?? sessionHint?.role ?? "member";
  const displaySpeedUnit: SpeedUnit = confirmedSpeedUnit ?? sessionHint?.speedUnit ?? "mph";
  const activeRoute: AppRoute =
    route.kind === "admin" && displayRole !== "admin" ? {kind: "rides"} : route;
  const fromAdmin = displayRole === "admin" && rideOrigin === "admin";
  const activeSection: "rides" | "admin" | "settings" =
    activeRoute.kind === "settings"
      ? "settings"
      : activeRoute.kind === "admin" || (activeRoute.kind === "ride" && fromAdmin)
        ? "admin"
        : "rides";

  useEffect(() => {
    function onPopState() {
      setRoute(parseRoute(window.location.pathname));
      setRideOrigin(sectionFromHistoryState());
    }
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  useEffect(() => {
    return subscribeAuth((nextUser) => {
      setUser(nextUser);
      setAuthReady(true);
      if (nextUser) {
        setSignInOpen(false);
        const prev = readSessionHint();
        const nextHint: SessionHint = {
          uid: nextUser.uid,
          label: userLabel(nextUser),
          role: prev?.uid === nextUser.uid ? prev.role : "member",
          speedUnit: prev?.uid === nextUser.uid ? prev.speedUnit : undefined,
        };
        writeSessionHint(nextHint);
        setSessionHint(nextHint);
      } else {
        accountPromiseRef.current = null;
        clearSessionHint();
        setSessionHint(null);
        setConfirmedRole(null);
        setConfirmedSpeedUnit(null);
        setSettingsError(null);
        setRides(null);
        setRidesError(null);
        setAdminRides(null);
        setAdminError(null);
        setDetailState(EMPTY_DETAIL);
      }
    });
  }, []);

  useEffect(() => {
    const href = window.location.href;
    if (!isEmailLinkUrl(href)) return;
    // Scrub oobCode from the address bar and history immediately after capturing it.
    clearUrlQuery();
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
      .catch((err: unknown) => {
        if (!cancelled) {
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

  const rejectSession = useCallback(async (message: string) => {
    setAuthError(message);
    setSignInOpen(true);
    setSessionHint(null);
    setConfirmedRole(null);
    setConfirmedSpeedUnit(null);
    await signOut();
  }, []);

  useEffect(() => {
    if (!user) return;
    let cancelled = false;
    const promise = withFreshToken(user, (token) => registerAccount(token));
    accountPromiseRef.current = {uid: user.uid, promise};
    promise
      .then((account) => {
        if (cancelled) return;
        setConfirmedRole(account.role);
        setConfirmedSpeedUnit(account.speed_unit);
        const nextHint: SessionHint = {
          uid: user.uid,
          label: userLabel(user),
          role: account.role,
          speedUnit: account.speed_unit,
        };
        writeSessionHint(nextHint);
        setSessionHint(nextHint);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        if (err instanceof ApiError && (err.status === 403 || err.status === 429 || err.status === 401)) {
          void rejectSession(err.message);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [user, rejectSession]);

  const loadRides = useCallback(async (currentUser: User, isCancelled: () => boolean) => {
    setRidesError(null);
    const fetchRides = () =>
      withFreshToken(currentUser, (token) =>
        Promise.all([listMeasurements(token, {summary: true}), listUploads(token)]),
      );

    let measurements;
    let uploads;
    try {
      [measurements, uploads] = await fetchRides();
    } catch (err) {
      if (isCancelled()) return;
      if (
        err instanceof ApiError &&
        err.status === 403 &&
        err.code === "not_registered" &&
        accountPromiseRef.current?.uid === currentUser.uid
      ) {
        try {
          await accountPromiseRef.current.promise;
        } catch (accountErr) {
          if (isCancelled()) return;
          if (
            accountErr instanceof ApiError &&
            (accountErr.status === 403 || accountErr.status === 429 || accountErr.status === 401)
          ) {
            return;
          }
          setRidesError(accountErr instanceof Error ? accountErr.message : "Couldn't reach the server.");
          return;
        }
        if (isCancelled()) return;
        try {
          [measurements, uploads] = await fetchRides();
        } catch (retryErr) {
          if (isCancelled()) return;
          if (retryErr instanceof ApiError && (retryErr.status === 403 || retryErr.status === 401)) {
            await rejectSession(retryErr.message);
            return;
          }
          setRidesError(retryErr instanceof Error ? retryErr.message : "Couldn't load your rides.");
          return;
        }
      } else if (err instanceof ApiError && (err.status === 403 || err.status === 401)) {
        await rejectSession(err.message);
        return;
      } else {
        setRidesError(err instanceof Error ? err.message : "Couldn't load your rides.");
        return;
      }
    }

    if (isCancelled()) return;
    setRides(mergeRides(measurements, uploads));
  }, [rejectSession]);

  useEffect(() => {
    if (!user || activeRoute.kind !== "rides") return;
    let cancelled = false;
    void loadRides(user, () => cancelled);
    return () => {
      cancelled = true;
    };
  }, [user, activeRoute.kind, loadRides]);

  const loadAdminRides = useCallback(async (currentUser: User, isCancelled: () => boolean) => {
    setAdminError(null);
    const fetchAdmin = () =>
      withFreshToken(currentUser, (token) => listAdminRides(token, {summary: true}));

    let data;
    try {
      data = await fetchAdmin();
    } catch (err) {
      if (isCancelled()) return;
      if (
        err instanceof ApiError &&
        err.status === 403 &&
        (err.code === "forbidden" || err.code === "not_registered") &&
        accountPromiseRef.current?.uid === currentUser.uid
      ) {
        let account: RegisterResult;
        try {
          account = await accountPromiseRef.current.promise;
        } catch (accountErr) {
          if (isCancelled()) return;
          if (
            accountErr instanceof ApiError &&
            (accountErr.status === 403 || accountErr.status === 429 || accountErr.status === 401)
          ) {
            return;
          }
          setAdminError(accountErr instanceof Error ? accountErr.message : "Couldn't reach the server.");
          return;
        }
        if (isCancelled() || account.role !== "admin") return;
        if (err.code === "not_registered") {
          try {
            data = await fetchAdmin();
          } catch (retryErr) {
            if (isCancelled()) return;
            setAdminError(retryErr instanceof Error ? retryErr.message : "Couldn't load all rides.");
            return;
          }
        } else {
          setAdminError(err.message);
          return;
        }
      } else if (err instanceof ApiError && (err.status === 403 || err.status === 401)) {
        await rejectSession(err.message);
        return;
      } else {
        setAdminError(err instanceof Error ? err.message : "Couldn't load all rides.");
        return;
      }
    }

    if (isCancelled()) return;
    setAdminRides(mergeAdminRides(data.measurements, data.uploads));
  }, [rejectSession]);

  useEffect(() => {
    if (!user || activeRoute.kind !== "admin") return;
    let cancelled = false;
    void loadAdminRides(user, () => cancelled);
    return () => {
      cancelled = true;
    };
  }, [user, activeRoute.kind, loadAdminRides]);

  const loadRideDetail = useCallback(
    async (currentUser: User, rideId: string, isCancelled: () => boolean) => {
      setDetailState({ride: null, loading: true, error: null, notFound: false});
      const fetchDetail = () => withFreshToken(currentUser, (token) => getRide(token, rideId));

      let data;
      try {
        data = await fetchDetail();
      } catch (err) {
        if (isCancelled()) return;
        if (err instanceof ApiError && err.status === 404) {
          setDetailState({ride: null, loading: false, error: null, notFound: true});
          return;
        }
        if (
          err instanceof ApiError &&
          err.status === 403 &&
          err.code === "not_registered" &&
          accountPromiseRef.current?.uid === currentUser.uid
        ) {
          try {
            await accountPromiseRef.current.promise;
          } catch (accountErr) {
            if (isCancelled()) return;
            if (
              accountErr instanceof ApiError &&
              (accountErr.status === 403 || accountErr.status === 429 || accountErr.status === 401)
            ) {
              return;
            }
            setDetailState({
              ride: null,
              loading: false,
              error: accountErr instanceof Error ? accountErr.message : "Couldn't reach the server.",
              notFound: false,
            });
            return;
          }
          if (isCancelled()) return;
          try {
            data = await fetchDetail();
          } catch (retryErr) {
            if (isCancelled()) return;
            if (retryErr instanceof ApiError && retryErr.status === 404) {
              setDetailState({ride: null, loading: false, error: null, notFound: true});
              return;
            }
            if (retryErr instanceof ApiError && (retryErr.status === 403 || retryErr.status === 401)) {
              await rejectSession(retryErr.message);
              return;
            }
            setDetailState({
              ride: null,
              loading: false,
              error: retryErr instanceof Error ? retryErr.message : "Couldn't load ride.",
              notFound: false,
            });
            return;
          }
        } else if (err instanceof ApiError && (err.status === 403 || err.status === 401)) {
          await rejectSession(err.message);
          return;
        } else {
          setDetailState({
            ride: null,
            loading: false,
            error: err instanceof Error ? err.message : "Couldn't load ride.",
            notFound: false,
          });
          return;
        }
      }

      if (isCancelled()) return;
      const detail = buildRideDetail(rideId, data.measurements, data.uploads);
      if (!detail) {
        setDetailState({ride: null, loading: false, error: null, notFound: true});
        return;
      }
      setDetailState({ride: detail, loading: false, error: null, notFound: false});
    },
    [rejectSession],
  );

  const detailRideId = activeRoute.kind === "ride" ? activeRoute.rideId : null;

  useEffect(() => {
    if (!user || !detailRideId) return;
    let cancelled = false;
    void loadRideDetail(user, detailRideId, () => cancelled);
    return () => {
      cancelled = true;
    };
  }, [user, detailRideId, loadRideDetail]);

  function navigateToPath(path: string, e: MouseEvent<HTMLAnchorElement>, from?: ListSection) {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
    e.preventDefault();
    const state = from ? {from} : null;
    if (window.location.pathname !== path) {
      window.history.pushState(state, "", path);
    }
    if (from) setRideOrigin(from);
    setRoute(parseRoute(path));
    contentScrollRef.current?.scrollTo({top: 0});
  }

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

  async function handleChangeSpeedUnit(nextUnit: SpeedUnit) {
    if (!user || nextUnit === displaySpeedUnit || savingSettings) return;
    const prevUnit = confirmedSpeedUnit;
    setSavingSettings(true);
    setSettingsError(null);
    setConfirmedSpeedUnit(nextUnit);

    const runUpdate = () =>
      withFreshToken(user, (token) => updateAccount(token, {speed_unit: nextUnit}));

    try {
      let profile;
      try {
        profile = await runUpdate();
      } catch (err) {
        if (
          err instanceof ApiError &&
          err.status === 403 &&
          err.code === "not_registered" &&
          accountPromiseRef.current?.uid === user.uid
        ) {
          await accountPromiseRef.current.promise;
          profile = await runUpdate();
        } else {
          throw err;
        }
      }
      setConfirmedSpeedUnit(profile.speed_unit);
      const nextHint: SessionHint = {
        uid: user.uid,
        label: userLabel(user),
        role: profile.role,
        speedUnit: profile.speed_unit,
      };
      writeSessionHint(nextHint);
      setSessionHint(nextHint);
    } catch (err) {
      setConfirmedSpeedUnit(prevUnit);
      if (err instanceof ApiError && (err.status === 403 || err.status === 401)) {
        await rejectSession(err.message);
        return;
      }
      setSettingsError(err instanceof Error ? err.message : "Couldn't save your settings.");
    } finally {
      setSavingSettings(false);
    }
  }

  async function handleSignOut() {
    setAuthError(null);
    setAuthNotice(null);
    clearSessionHint();
    setSessionHint(null);
    setConfirmedRole(null);
    setConfirmedSpeedUnit(null);
    if (window.location.pathname !== "/") {
      window.history.replaceState(null, "", "/");
    }
    setRoute({kind: "rides"});
    await signOut();
  }

  return (
    <div className="page">
      <header className="masthead">
        <div className="masthead-inner">
          <a
            className="brand"
            href="/"
            onClick={(e) => {
              if (signedIn) navigateToPath("/", e);
            }}
          >
            <span className="brand-name">TRAIN FUSION</span>
          </a>

          <nav className="utility-nav" aria-label="Account">
            {signedIn ? (
              <>
                <span className="utility-who">{accountLabel}</span>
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

      <div className="workspace">
        <nav className="rail" aria-label="Navigation">
          <ul className="nav-list nav-list-main">
            {!signedIn ? (
              <li>
                <a className="nav-item nav-item-active" href="/" aria-current="page">
                  Introduction
                </a>
              </li>
            ) : (
              <>
                <li>
                  <a
                    className={activeSection === "rides" ? "nav-item nav-item-active" : "nav-item"}
                    href="/"
                    aria-current={activeRoute.kind === "rides" ? "page" : undefined}
                    onClick={(e) => navigateToPath("/", e)}
                  >
                    Your Rides
                  </a>
                </li>
                {displayRole === "admin" && (
                  <li>
                    <a
                      className={activeSection === "admin" ? "nav-item nav-item-active" : "nav-item"}
                      href="/admin"
                      aria-current={activeRoute.kind === "admin" ? "page" : undefined}
                      onClick={(e) => navigateToPath("/admin", e)}
                    >
                      Admin
                    </a>
                  </li>
                )}
              </>
            )}
          </ul>
          {signedIn && (
            <ul className="nav-list nav-list-bottom">
              <li>
                <a
                  className={activeSection === "settings" ? "nav-item nav-item-active" : "nav-item"}
                  href="/settings"
                  aria-current={activeRoute.kind === "settings" ? "page" : undefined}
                  onClick={(e) => navigateToPath("/settings", e)}
                >
                  Settings
                </a>
              </li>
            </ul>
          )}
        </nav>

        <div className="content-scroll" ref={contentScrollRef}>
          <main className="content-main">
            {!signedIn ? (
              <section className="home">
                <p className="home-text">Feel the train.</p>
              </section>
            ) : activeRoute.kind === "settings" ? (
              <SettingsView
                speedUnit={displaySpeedUnit}
                saving={savingSettings}
                error={settingsError}
                onChangeSpeedUnit={(unit) => void handleChangeSpeedUnit(unit)}
              />
            ) : activeRoute.kind === "ride" ? (
              <RideDetailView
                ride={detailState.ride}
                loading={detailState.loading}
                error={detailState.error}
                notFound={detailState.notFound}
                speedUnit={displaySpeedUnit}
                backHref={fromAdmin ? "/admin" : "/"}
                backLabel={fromAdmin ? "All Rides" : "Your Rides"}
                onNavigateBack={(e) => navigateToPath(fromAdmin ? "/admin" : "/", e)}
              />
            ) : activeRoute.kind === "admin" ? (
              <section className="catalog">
                <div className="catalog-bar">
                  <div className="catalog-heading">
                    <h1>ALL RIDES</h1>
                    {adminRides !== null && (
                      <span className="catalog-count">
                        {adminRides.length} {adminRides.length === 1 ? "ride" : "rides"}
                      </span>
                    )}
                  </div>
                </div>

                {adminError && (
                  <div className="notice notice-error" role="alert">{adminError}</div>
                )}

                {adminRides === null && !adminError ? (
                  <p className="status-msg">Loading rides…</p>
                ) : adminRides !== null && adminRides.length === 0 ? (
                  <div className="empty-box">
                    <strong>No rides in the system yet.</strong>
                  </div>
                ) : adminRides !== null ? (
                  <div className="table-wrap">
                    <table className="spec-table spec-table-links">
                      <thead>
                        <tr>
                          <th scope="col">Date</th>
                          <th scope="col">Time</th>
                          <th scope="col">Route</th>
                          <th scope="col" className="num">Duration</th>
                          <th scope="col">Train</th>
                          <th scope="col">ID</th>
                        </tr>
                      </thead>
                      <tbody>
                        {adminRides.map((ride) => (
                          <AdminRideRow
                            key={ride.rideId}
                            ride={ride}
                            onNavigate={navigateToPath}
                          />
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : null}
              </section>
            ) : (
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

                {rides === null && !ridesError ? (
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
                    <table className="spec-table spec-table-links">
                      <thead>
                        <tr>
                          <th scope="col">Date</th>
                          <th scope="col">Time</th>
                          <th scope="col">Route</th>
                          <th scope="col" className="num">Duration</th>
                          <th scope="col">Train</th>
                        </tr>
                      </thead>
                      <tbody>
                        {rides.map((ride) => (
                          <RideRow
                            key={ride.rideId}
                            ride={ride}
                            onNavigate={navigateToPath}
                          />
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : null}
              </section>
            )}
          </main>

          <footer className="foot">
            <a href="/privacy">Privacy Policy</a>
          </footer>
        </div>
      </div>

      {signInOpen && !signedIn && (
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

type RowNavigate = (
  path: string,
  e: MouseEvent<HTMLAnchorElement>,
  from?: ListSection,
) => void;

function RideRow({ride, onNavigate}: {ride: RideItem; onNavigate: RowNavigate}) {
  const href = rideHref(ride.rideId);
  const duration = formatDuration(ride.startedUnixS, ride.endedUnixS);
  const train = formatTrain(ride.train);
  const onClick = (e: MouseEvent<HTMLAnchorElement>) => onNavigate(href, e, "rides");

  return (
    <tr>
      <td className="nowrap mono">
        <a className="row-link" href={href} onClick={onClick} tabIndex={-1}>
          {formatDate(ride.startedUnixS, ride.id)}
        </a>
      </td>
      <td className="nowrap mono">
        <a className="row-link" href={href} onClick={onClick} tabIndex={-1}>
          {formatTime(ride.startedUnixS)}
        </a>
      </td>
      <td className="route-cell">
        <a className="row-link row-link-primary" href={href} onClick={onClick}>
          {rideTitle(ride)}
        </a>
      </td>
      <td className="num mono">
        <a className="row-link row-link-num" href={href} onClick={onClick} tabIndex={-1}>
          {duration ?? "—"}
        </a>
      </td>
      <td className="nowrap train-cell">
        <a className="row-link" href={href} onClick={onClick} tabIndex={-1}>
          {train ?? "—"}
        </a>
      </td>
    </tr>
  );
}

function AdminRideRow({ride, onNavigate}: {ride: AdminRideItem; onNavigate: RowNavigate}) {
  const href = rideHref(ride.rideId);
  const duration = formatDuration(ride.startedUnixS, ride.endedUnixS);
  const train = formatTrain(ride.train);
  const owner = formatOwner(ride);
  const onClick = (e: MouseEvent<HTMLAnchorElement>) => onNavigate(href, e, "admin");

  return (
    <tr>
      <td className="nowrap mono">
        <a className="row-link" href={href} onClick={onClick} tabIndex={-1}>
          {formatDate(ride.startedUnixS, ride.id)}
        </a>
      </td>
      <td className="nowrap mono">
        <a className="row-link" href={href} onClick={onClick} tabIndex={-1}>
          {formatTime(ride.startedUnixS)}
        </a>
      </td>
      <td className="route-cell">
        <a className="row-link row-link-primary" href={href} onClick={onClick}>
          {rideTitle(ride)}
        </a>
      </td>
      <td className="num mono">
        <a className="row-link row-link-num" href={href} onClick={onClick} tabIndex={-1}>
          {duration ?? "—"}
        </a>
      </td>
      <td className="nowrap train-cell">
        <a className="row-link" href={href} onClick={onClick} tabIndex={-1}>
          {train ?? "—"}
        </a>
      </td>
      <td className="nowrap">
        <a className="row-link" href={href} onClick={onClick} tabIndex={-1}>
          <span className="id-wrap">
            <span className="id-code">{owner.id}</span>
            {owner.detail && <span className="id-detail">{owner.detail}</span>}
          </span>
        </a>
      </td>
    </tr>
  );
}
