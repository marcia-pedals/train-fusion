import type {MouseEvent} from "react";
import {SpeedPlot} from "./SpeedPlot";
import {
  type RideDetail,
  buildTripRows,
  formatClockSeconds,
  formatDate,
  formatDirection,
  formatDuration,
  formatDwell,
  formatOwner,
  formatTime,
  formatTrain,
  rideTitle,
} from "./rides";

interface RideDetailViewProps {
  ride: RideDetail | null;
  loading: boolean;
  error: string | null;
  notFound: boolean;
  backHref: string;
  backLabel: string;
  onNavigateBack: (e: MouseEvent<HTMLAnchorElement>) => void;
}

export function RideDetailView({
  ride,
  loading,
  error,
  notFound,
  backHref,
  backLabel,
  onNavigateBack,
}: RideDetailViewProps) {
  return (
    <section className="catalog ride-detail">
      <div className="detail-crumb">
        <a className="back-link" href={backHref} onClick={onNavigateBack}>
          ← {backLabel}
        </a>
      </div>

      {error && (
        <div className="notice notice-error" role="alert">
          {error}
        </div>
      )}

      {loading && !ride && !error && !notFound ? (
        <p className="status-msg">Loading ride…</p>
      ) : notFound ? (
        <div className="empty-box">
          <strong>Ride not found.</strong>
          <p>This ride may have been removed or is not accessible from this account.</p>
        </div>
      ) : ride ? (
        <>
          <div className="catalog-bar">
            <div className="catalog-heading">
              <h1>{rideTitle(ride)}</h1>
            </div>
          </div>

          <dl className="spec-strip">
            <div className="spec-item">
              <dt>Date</dt>
              <dd className="mono">{formatDate(ride.startedUnixS, ride.id)}</dd>
            </div>
            <div className="spec-item">
              <dt>Start</dt>
              <dd className="mono">{formatTime(ride.startedUnixS)}</dd>
            </div>
            {formatDuration(ride.startedUnixS, ride.endedUnixS) && (
              <div className="spec-item">
                <dt>Duration</dt>
                <dd className="mono">{formatDuration(ride.startedUnixS, ride.endedUnixS)}</dd>
              </div>
            )}
            {ride.direction && (
              <div className="spec-item">
                <dt>Dir</dt>
                <dd className="mono">{formatDirection(ride.direction)}</dd>
              </div>
            )}
            {formatTrain(ride.train) && (
              <div className="spec-item">
                <dt>Train</dt>
                <dd className="mono">{formatTrain(ride.train)}</dd>
              </div>
            )}
            {ride.hasOwnerInfo && (
              <div className="spec-item">
                <dt>ID</dt>
                <dd>
                  <OwnerBadge ride={ride} />
                </dd>
              </div>
            )}
          </dl>

          {!ride.hasMeasurements ? (
            <div className="empty-box">
              <strong>Uploaded recording only.</strong>
              <p>
                No Train Measurements (stops or speed trajectory) were shared for this ride.
              </p>
            </div>
          ) : (
            <>
              <SpeedPlot
                trajectory={ride.trajectory}
                stops={ride.stops}
                stationConfidence={ride.stationConfidence}
                endedUnixS={ride.endedUnixS}
              />

              <TripTable ride={ride} />
            </>
          )}
        </>
      ) : null}
    </section>
  );
}

function OwnerBadge({ride}: {ride: RideDetail}) {
  const owner = formatOwner(ride);
  return (
    <span className="id-wrap">
      <span className="id-code">{owner.id}</span>
      {owner.detail && <span className="id-detail">{owner.detail}</span>}
    </span>
  );
}

function TripTable({ride}: {ride: RideDetail}) {
  const rows = buildTripRows(ride.stops, ride.stationConfidence, ride.endedUnixS);
  const tripHeader =
    ride.train?.trip_number != null ? `Trip ${ride.train.trip_number}` : "Trip –";

  return (
    <section className="detail-section">
      <div className="section-bar">
        <h2>TRIP</h2>
      </div>

      {rows.length === 0 ? (
        <div className="empty-box">
          <p className="muted">No stops recorded for this ride.</p>
        </div>
      ) : (
        <div className="table-wrap trip-table-wrap">
          <table className="spec-table trip-table">
            <thead>
              <tr>
                <th scope="col" className="trip-header-col">
                  {tripHeader}
                </th>
                <th scope="col" className="num">
                  Departure
                  <span className="guess-mark guess-mark-hidden" aria-hidden="true">
                    ?
                  </span>
                </th>
                <th scope="col" className="num">
                  Dwell
                  <span className="guess-mark guess-mark-hidden" aria-hidden="true">
                    ?
                  </span>
                </th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.index}>
                  <td
                    className={
                      row.notAStation
                        ? "trip-stop-other"
                        : row.muted
                          ? "trip-stop-station trip-stop-muted"
                          : "trip-stop-station"
                    }
                  >
                    {row.label}
                  </td>
                  <td className="num mono nowrap">
                    {row.departureUnixS !== null ? (
                      <>
                        {formatClockSeconds(row.departureUnixS)}
                        <span
                          className={
                            row.departureGuess ? "guess-mark" : "guess-mark guess-mark-hidden"
                          }
                          aria-hidden={!row.departureGuess}
                        >
                          ?
                        </span>
                      </>
                    ) : (
                      <span className="muted">
                        –
                        <span className="guess-mark guess-mark-hidden" aria-hidden="true">
                          ?
                        </span>
                      </span>
                    )}
                  </td>
                  <td className="num mono nowrap trip-dwell-cell">
                    {row.dwellS !== null ? (
                      <>
                        {formatDwell(row.dwellS)}
                        <span
                          className={row.dwellGuess ? "guess-mark" : "guess-mark guess-mark-hidden"}
                          aria-hidden={!row.dwellGuess}
                        >
                          ?
                        </span>
                      </>
                    ) : (
                      <>
                        –
                        <span className="guess-mark guess-mark-hidden" aria-hidden="true">
                          ?
                        </span>
                      </>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
