import type {
  AdminMeasurementRecord,
  AdminUploadRecord,
  MeasurementRecord,
  StopInfo,
  TrainInfo,
  TrajectoryInfo,
  UploadRecord,
} from "./api";

export type AppRoute =
  | {kind: "rides"}
  | {kind: "admin"}
  | {kind: "settings"}
  | {kind: "ride"; rideId: string};

const SHORT_STATIONS: Record<string, string> = {
  "San Francisco 4th & King Street": "San Francisco",
  "South San Francisco": "South SF",
  "California Avenue": "California Ave",
  "San Jose Diridon": "San Jose",
};

function safeDecode(segment: string): string {
  try {
    return decodeURIComponent(segment);
  } catch {
    return segment;
  }
}

export function parseRoute(pathname: string): AppRoute {
  const clean = pathname.replace(/\/+$/, "") || "/";
  if (clean === "/admin") return {kind: "admin"};
  if (clean === "/settings") return {kind: "settings"};
  const ride = /^\/rides\/([^/]+)$/.exec(clean);
  if (ride) {
    return {kind: "ride", rideId: safeDecode(ride[1])};
  }
  return {kind: "rides"};
}

export function rideHref(rideId: string): string {
  return `/rides/${encodeURIComponent(rideId)}`;
}

export function stationShortName(name: string): string {
  return SHORT_STATIONS[name] ?? name;
}

export function computeRoute(stops: StopInfo[] | undefined | null): string | null {
  if (!stops || stops.length === 0) return null;
  const named = stops
    .map((s) => s.station)
    .filter((s): s is string => typeof s === "string" && s.length > 0);
  if (named.length === 0) return null;
  const origin = stationShortName(named[0]);
  if (named.length === 1) return origin;
  return `${origin} → ${stationShortName(named[named.length - 1])}`;
}

export interface RideItem {
  /** Opaque ride id from the backend, used in /rides/:rideId and GET /v1/rides/:rideId. */
  rideId: string;
  /** Recording id timestamp (e.g. 20261115T181502Z), used as date fallback. */
  id: string;
  startedUnixS: number | null;
  endedUnixS: number | null;
  train: TrainInfo | null;
  direction: string | null;
  stationConfidence: number | null;
  route: string | null;
  hasMeasurements: boolean;
  recordingStatus: "complete" | "pending" | null;
}

export interface AdminRideItem extends RideItem {
  uid: string | null;
  email: string | null;
  deviceId: string | null;
}

export interface RideDetail extends RideItem {
  stops: StopInfo[];
  trajectory: TrajectoryInfo | null;
  appVersion: string | null;
  hasOwnerInfo: boolean;
  uid: string | null;
  email: string | null;
  deviceId: string | null;
}

export interface TripRow {
  index: number;
  label: string;
  muted: boolean;
  notAStation: boolean;
  departureUnixS: number | null;
  departureGuess: boolean;
  dwellS: number | null;
  dwellGuess: boolean;
}

/** Parses a UTC recording id like "20261115T181502Z" into unix seconds. */
export function parseRecordingIdUnixS(id: string): number | null {
  const m = /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z/.exec(id);
  if (!m) return null;
  const ms = Date.UTC(
    Number(m[1]),
    Number(m[2]) - 1,
    Number(m[3]),
    Number(m[4]),
    Number(m[5]),
    Number(m[6]),
  );
  return Number.isFinite(ms) ? ms / 1000 : null;
}

/**
 * Merges an account's shared Train Measurements and Full Recording uploads by opaque
 * `ride_id`, newest first. Items marked for deletion count as not shared (matching the
 * iOS app).
 */
export function mergeRides(
  measurements: MeasurementRecord[],
  uploads: UploadRecord[],
): RideItem[] {
  const bestMeasurement = new Map<string, MeasurementRecord>();
  for (const m of measurements) {
    if (m.deletion_requested) continue;
    const prev = bestMeasurement.get(m.ride_id);
    if (!prev || (m.shared_at_unix_s ?? 0) > (prev.shared_at_unix_s ?? 0)) {
      bestMeasurement.set(m.ride_id, m);
    }
  }

  const bestUpload = new Map<string, UploadRecord>();
  for (const u of uploads) {
    if (u.deletion_requested) continue;
    const prev = bestUpload.get(u.ride_id);
    if (!prev || (u.status === "complete" && prev.status !== "complete")) {
      bestUpload.set(u.ride_id, u);
    }
  }

  const rideIds = new Set<string>([...bestMeasurement.keys(), ...bestUpload.keys()]);
  const rides: RideItem[] = [];
  for (const rideId of rideIds) {
    const m = bestMeasurement.get(rideId);
    const u = bestUpload.get(rideId);
    const id = m?.id ?? u!.recording_id;
    rides.push({
      rideId,
      id,
      startedUnixS: m?.started_unix_s ?? parseRecordingIdUnixS(id),
      endedUnixS: m?.ended_unix_s ?? null,
      train: m?.train ?? null,
      direction: m?.direction ?? null,
      stationConfidence: m?.station_confidence ?? null,
      route: m?.route ?? computeRoute(m?.stops),
      hasMeasurements: m !== undefined,
      recordingStatus: u?.status ?? null,
    });
  }

  rides.sort((a, b) => {
    const diff = (b.startedUnixS ?? 0) - (a.startedUnixS ?? 0);
    if (diff !== 0) return diff;
    return b.rideId.localeCompare(a.rideId);
  });
  return rides;
}

/**
 * Merges all measurements and uploads across every account and device by opaque `ride_id`.
 */
export function mergeAdminRides(
  measurements: AdminMeasurementRecord[],
  uploads: AdminUploadRecord[],
): AdminRideItem[] {
  const bestMeasurement = new Map<string, AdminMeasurementRecord>();
  for (const m of measurements) {
    if (m.deletion_requested) continue;
    const prev = bestMeasurement.get(m.ride_id);
    if (!prev || (m.shared_at_unix_s ?? 0) > (prev.shared_at_unix_s ?? 0)) {
      bestMeasurement.set(m.ride_id, m);
    }
  }

  const bestUpload = new Map<string, AdminUploadRecord>();
  for (const u of uploads) {
    if (u.deletion_requested) continue;
    const prev = bestUpload.get(u.ride_id);
    if (!prev || (u.status === "complete" && prev.status !== "complete")) {
      bestUpload.set(u.ride_id, u);
    }
  }

  const rideIds = new Set<string>([...bestMeasurement.keys(), ...bestUpload.keys()]);
  const rides: AdminRideItem[] = [];
  for (const rideId of rideIds) {
    const m = bestMeasurement.get(rideId);
    const u = bestUpload.get(rideId);
    const id = m?.id ?? u!.recording_id;
    rides.push({
      rideId,
      id,
      startedUnixS: m?.started_unix_s ?? parseRecordingIdUnixS(id),
      endedUnixS: m?.ended_unix_s ?? null,
      train: m?.train ?? null,
      direction: m?.direction ?? null,
      stationConfidence: m?.station_confidence ?? null,
      route: m?.route ?? computeRoute(m?.stops),
      hasMeasurements: m !== undefined,
      recordingStatus: u?.status ?? null,
      uid: m?.uid ?? u?.uid ?? null,
      email: m?.email ?? u?.email ?? null,
      deviceId: m?.device_id ?? u?.device_id ?? null,
    });
  }

  rides.sort((a, b) => {
    const diff = (b.startedUnixS ?? 0) - (a.startedUnixS ?? 0);
    if (diff !== 0) return diff;
    return b.rideId.localeCompare(a.rideId);
  });
  return rides;
}

export function buildRideDetail(
  rideId: string,
  measurements: (MeasurementRecord | AdminMeasurementRecord)[],
  uploads: (UploadRecord | AdminUploadRecord)[],
): RideDetail | null {
  let bestM: (MeasurementRecord | AdminMeasurementRecord) | null = null;
  for (const m of measurements) {
    if (m.deletion_requested) continue;
    if (!bestM || (m.shared_at_unix_s ?? 0) > (bestM.shared_at_unix_s ?? 0)) {
      bestM = m;
    }
  }

  let bestU: (UploadRecord | AdminUploadRecord) | null = null;
  for (const u of uploads) {
    if (u.deletion_requested) continue;
    if (!bestU || (u.status === "complete" && bestU.status !== "complete")) {
      bestU = u;
    }
  }

  if (!bestM && !bestU) return null;

  const hasOwnerInfo =
    (bestM !== null && "uid" in bestM) || (bestU !== null && "uid" in bestU);
  const adminM = bestM as Partial<AdminMeasurementRecord> | null;
  const adminU = bestU as Partial<AdminUploadRecord> | null;
  const stops = bestM?.stops ?? [];
  const id = bestM?.id ?? bestU!.recording_id;

  return {
    rideId: bestM?.ride_id ?? bestU?.ride_id ?? rideId,
    id,
    startedUnixS: bestM?.started_unix_s ?? parseRecordingIdUnixS(id),
    endedUnixS: bestM?.ended_unix_s ?? null,
    train: bestM?.train ?? null,
    direction: bestM?.direction ?? null,
    stationConfidence: bestM?.station_confidence ?? null,
    route: bestM?.route ?? computeRoute(stops),
    hasMeasurements: bestM !== null,
    recordingStatus: bestU?.status ?? null,
    stops,
    trajectory: bestM?.trajectory ?? null,
    appVersion: bestM?.app_version ?? null,
    hasOwnerInfo,
    uid: adminM?.uid ?? adminU?.uid ?? null,
    email: adminM?.email ?? adminU?.email ?? null,
    deviceId: adminM?.device_id ?? adminU?.device_id ?? null,
  };
}

/** Label for a stop matching the iOS app's StopsCard naming rules. */
export function stopLabel(
  stop: StopInfo,
  oneBasedIndex: number,
  stationConfidence: number | null,
): {label: string; muted: boolean; notAStation: boolean} {
  const conf = stationConfidence ?? 0;
  const named = conf > 0.6;
  const mark = conf > 0.9 ? "" : "?";
  const heard = stop.doors_opened_unix_s != null || stop.doors_closed_unix_s != null;

  if (!named) {
    return {label: `Stop ${oneBasedIndex}`, muted: false, notAStation: false};
  }
  if (stop.station) {
    return {label: stationShortName(stop.station) + mark, muted: !heard, notAStation: false};
  }
  return {label: `Not a station${mark}`, muted: true, notAStation: true};
}

/**
 * Builds trip-table rows matching the iOS app's StopsCard (HistoryScreen + BeliefView):
 * departure clock time, dwell duration, and `?` flags when estimated from motion rather
 * than door chimes.
 */
export function buildTripRows(
  stops: StopInfo[],
  stationConfidence: number | null,
  endedUnixS: number | null,
): TripRow[] {
  return stops.map((stop, idx) => {
    const {label, muted, notAStation} = stopLabel(stop, idx + 1, stationConfidence);
    const stood =
      stop.first_stationary_unix_s ??
      stop.doors_opened_unix_s ??
      stop.doors_closed_unix_s ??
      null;

    if (stood === null) {
      return {
        index: idx + 1,
        label,
        muted,
        notAStation,
        departureUnixS: null,
        departureGuess: false,
        dwellS: null,
        dwellGuess: false,
      };
    }

    const dwellStart = stop.doors_opened_unix_s ?? stood;

    if (stop.doors_closed_unix_s != null) {
      return {
        index: idx + 1,
        label,
        muted,
        notAStation,
        departureUnixS: stop.doors_closed_unix_s,
        departureGuess: false,
        dwellS: Math.max(0, Math.round(stop.doors_closed_unix_s - dwellStart)),
        dwellGuess: stop.doors_opened_unix_s == null,
      };
    }

    if (stop.last_stationary_unix_s != null) {
      return {
        index: idx + 1,
        label,
        muted,
        notAStation,
        departureUnixS: stop.last_stationary_unix_s,
        departureGuess: true,
        dwellS: Math.max(0, Math.round(stop.last_stationary_unix_s - dwellStart)),
        dwellGuess: true,
      };
    }

    if (idx === stops.length - 1) {
      const endUnix = Math.max(endedUnixS ?? stood, stood);
      return {
        index: idx + 1,
        label,
        muted,
        notAStation,
        departureUnixS: endUnix,
        departureGuess: false,
        dwellS: Math.max(0, Math.round(endUnix - dwellStart)),
        dwellGuess: stop.doors_opened_unix_s == null,
      };
    }

    return {
      index: idx + 1,
      label,
      muted,
      notAStation,
      departureUnixS: null,
      departureGuess: false,
      dwellS: null,
      dwellGuess: false,
    };
  });
}

export function formatClockSeconds(unixS: number): string {
  const date = new Date(unixS * 1000);
  if (Number.isNaN(date.getTime())) return "—";
  return new Intl.DateTimeFormat(undefined, {
    hour: "numeric",
    minute: "2-digit",
    second: "2-digit",
  }).format(date);
}

export function formatDwell(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  const minutes = Math.floor(s / 60);
  const rem = s % 60;
  return `${minutes}:${String(rem).padStart(2, "0")}`;
}

export function formatCarEnd(carEnd: TrainInfo["car_end"]): string | null {
  if (!carEnd || carEnd === "unspecified") return null;
  if (carEnd === "north") return "northern side";
  if (carEnd === "middle") return "middle";
  if (carEnd === "south") return "southern side";
  return null;
}

export function formatOwner(ride: Pick<AdminRideItem, "uid" | "email" | "deviceId">): {
  id: string;
  detail: string | null;
} {
  if (ride.uid) {
    return {id: ride.uid, detail: ride.email};
  }
  if (ride.deviceId) {
    return {id: `device:${ride.deviceId.slice(0, 12)}`, detail: null};
  }
  return {id: "—", detail: null};
}

/** Route label for the table (matches Ride.title in the iOS app). */
export function rideTitle(ride: RideItem): string {
  if (ride.route) {
    const sure = (ride.stationConfidence ?? 0) > 0.9;
    return ride.route + (sure ? "" : " (unsure)");
  }
  if (!ride.hasMeasurements) {
    return "Uploaded recording";
  }
  if (ride.direction) {
    return `${ride.direction[0].toUpperCase()}${ride.direction.slice(1)} ride`;
  }
  return "Unknown ride";
}

/** Detail page heading: "date · time · route". */
export function rideDetailTitle(ride: RideItem): string {
  const parts: string[] = [formatDate(ride.startedUnixS, ride.id)];
  if (ride.startedUnixS !== null) {
    parts.push(formatTime(ride.startedUnixS));
  }
  parts.push(rideTitle(ride));
  return parts.join(" · ");
}

export function formatDuration(startedUnixS: number | null, endedUnixS: number | null): string | null {
  if (startedUnixS === null || endedUnixS === null || endedUnixS < startedUnixS) return null;
  const total = Math.round(endedUnixS - startedUnixS);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const seconds = total % 60;
  const pad = (n: number) => String(n).padStart(2, "0");
  return hours > 0 ? `${hours}:${pad(minutes)}:${pad(seconds)}` : `${minutes}:${pad(seconds)}`;
}

export function formatTrain(train: TrainInfo | null): string | null {
  if (!train) return null;
  const parts: string[] = [];
  if (train.trip_number !== null) parts.push(`Trip ${train.trip_number}`);
  if (train.car_number !== null) parts.push(`Car ${train.car_number}`);
  if (train.car_position && train.car_position !== "unspecified") parts.push(train.car_position);
  const end = formatCarEnd(train.car_end);
  if (end) parts.push(end);
  return parts.length > 0 ? parts.join(" · ") : null;
}

export function formatDate(unixS: number | null, fallbackId: string): string {
  if (unixS === null) return fallbackId;
  const date = new Date(unixS * 1000);
  if (Number.isNaN(date.getTime())) return fallbackId;
  return new Intl.DateTimeFormat(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
  }).format(date);
}

export function formatTime(unixS: number | null): string {
  if (unixS === null) return "—";
  const date = new Date(unixS * 1000);
  if (Number.isNaN(date.getTime())) return "—";
  return new Intl.DateTimeFormat(undefined, {
    hour: "numeric",
    minute: "2-digit",
  }).format(date);
}

export function formatDirection(direction: string | null): string {
  if (!direction) return "—";
  const lower = direction.toLowerCase();
  if (lower === "southbound") return "SB";
  if (lower === "northbound") return "NB";
  return direction;
}
