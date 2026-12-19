import type {
  AdminMeasurementRecord,
  AdminUploadRecord,
  MeasurementRecord,
  StopInfo,
  TrainInfo,
  UploadRecord,
} from "./api";

export interface RideItem {
  id: string;
  startedUnixS: number | null;
  endedUnixS: number | null;
  train: TrainInfo | null;
  direction: string | null;
  stationConfidence: number | null;
  stops: StopInfo[];
  hasMeasurements: boolean;
  recordingStatus: "complete" | "pending" | null;
}

export interface AdminRideItem extends RideItem {
  key: string;
  uid: string | null;
  email: string | null;
  deviceId: string | null;
}

const SHORT_STATIONS: Record<string, string> = {
  "San Francisco 4th & King Street": "San Francisco",
  "South San Francisco": "South SF",
  "California Avenue": "California Ave",
  "San Jose Diridon": "San Jose",
};

export function stationShortName(name: string): string {
  return SHORT_STATIONS[name] ?? name;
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
 * Merges an account's shared Train Measurements and Full Recording uploads by ride id,
 * newest first. Items marked for deletion count as not shared (matching the iOS app).
 */
export function mergeRides(
  measurements: MeasurementRecord[],
  uploads: UploadRecord[],
): RideItem[] {
  const bestMeasurement = new Map<string, MeasurementRecord>();
  for (const m of measurements) {
    if (m.deletion_requested) continue;
    const prev = bestMeasurement.get(m.id);
    if (!prev || (m.shared_at_unix_s ?? 0) > (prev.shared_at_unix_s ?? 0)) {
      bestMeasurement.set(m.id, m);
    }
  }

  const uploadStatus = new Map<string, "complete" | "pending">();
  for (const u of uploads) {
    if (u.deletion_requested) continue;
    const prev = uploadStatus.get(u.recording_id);
    if (u.status === "complete" || prev === undefined) {
      uploadStatus.set(u.recording_id, u.status);
    }
  }

  const ids = new Set<string>([...bestMeasurement.keys(), ...uploadStatus.keys()]);
  const rides: RideItem[] = [];
  for (const id of ids) {
    const m = bestMeasurement.get(id);
    const recordingStatus = uploadStatus.get(id) ?? null;
    rides.push({
      id,
      startedUnixS: m?.started_unix_s ?? parseRecordingIdUnixS(id),
      endedUnixS: m?.ended_unix_s ?? null,
      train: m?.train ?? null,
      direction: m?.direction ?? null,
      stationConfidence: m?.station_confidence ?? null,
      stops: m?.stops ?? [],
      hasMeasurements: m !== undefined,
      recordingStatus,
    });
  }

  rides.sort((a, b) => {
    const diff = (b.startedUnixS ?? 0) - (a.startedUnixS ?? 0);
    if (diff !== 0) return diff;
    return b.id.localeCompare(a.id);
  });
  return rides;
}

/**
 * Merges all measurements and uploads across every account and device, keying by
 * (ride id, device id) so simultaneous recordings from different phones stay separate.
 */
export function mergeAdminRides(
  measurements: AdminMeasurementRecord[],
  uploads: AdminUploadRecord[],
): AdminRideItem[] {
  const keyOf = (rideId: string, deviceId: string | null, uid: string | null) =>
    `${rideId}:${deviceId ?? uid ?? ""}`;

  const bestMeasurement = new Map<string, AdminMeasurementRecord>();
  for (const m of measurements) {
    if (m.deletion_requested) continue;
    const key = keyOf(m.id, m.device_id, m.uid);
    const prev = bestMeasurement.get(key);
    if (!prev || (m.shared_at_unix_s ?? 0) > (prev.shared_at_unix_s ?? 0)) {
      bestMeasurement.set(key, m);
    }
  }

  const bestUpload = new Map<string, AdminUploadRecord>();
  for (const u of uploads) {
    if (u.deletion_requested) continue;
    const key = keyOf(u.recording_id, u.device_id, u.uid);
    const prev = bestUpload.get(key);
    if (!prev || (u.status === "complete" && prev.status !== "complete")) {
      bestUpload.set(key, u);
    }
  }

  const keys = new Set<string>([...bestMeasurement.keys(), ...bestUpload.keys()]);
  const rides: AdminRideItem[] = [];
  for (const key of keys) {
    const m = bestMeasurement.get(key);
    const u = bestUpload.get(key);
    const id = m?.id ?? u!.recording_id;
    rides.push({
      key,
      id,
      startedUnixS: m?.started_unix_s ?? parseRecordingIdUnixS(id),
      endedUnixS: m?.ended_unix_s ?? null,
      train: m?.train ?? null,
      direction: m?.direction ?? null,
      stationConfidence: m?.station_confidence ?? null,
      stops: m?.stops ?? [],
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
    return b.key.localeCompare(a.key);
  });
  return rides;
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

/** Where the localizer heard the ride start and end (matches Ride.title in the iOS app). */
export function rideTitle(ride: RideItem): string {
  const named = ride.stops
    .map((s) => s.station)
    .filter((s): s is string => typeof s === "string" && s.length > 0);
  if (named.length > 0) {
    const origin = stationShortName(named[0]);
    const dest = named.length > 1 ? stationShortName(named[named.length - 1]) : null;
    const sure = (ride.stationConfidence ?? 0) > 0.9;
    return origin + (dest ? ` → ${dest}` : "") + (sure ? "" : " (unsure)");
  }
  if (!ride.hasMeasurements) {
    return "Uploaded recording";
  }
  if (ride.direction) {
    return `${ride.direction[0].toUpperCase()}${ride.direction.slice(1)} ride`;
  }
  return "Unknown ride";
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
  return parts.length > 0 ? parts.join(" · ") : null;
}

export function formatDate(unixS: number | null, fallbackId: string): string {
  if (unixS === null) return fallbackId;
  return new Intl.DateTimeFormat(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
  }).format(new Date(unixS * 1000));
}

export function formatTime(unixS: number | null): string {
  if (unixS === null) return "—";
  return new Intl.DateTimeFormat(undefined, {
    hour: "numeric",
    minute: "2-digit",
  }).format(new Date(unixS * 1000));
}

export function formatDirection(direction: string | null): string {
  if (!direction) return "—";
  const lower = direction.toLowerCase();
  if (lower === "southbound") return "SB";
  if (lower === "northbound") return "NB";
  return direction;
}
