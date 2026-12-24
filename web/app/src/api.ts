// Backend API client (docs/api.md). Calls go same-origin to /v1/... (rewritten to Cloud Run
// by firebase.json in production and proxied by vite.config.ts in local dev).

export type AccountRole = "member" | "admin";
export type SpeedUnit = "mph" | "kmh";

export interface RegisterResult {
  created: boolean;
  role: AccountRole;
  speed_unit: SpeedUnit;
}

export interface AccountProfile {
  uid: string;
  email: string | null;
  role: AccountRole;
  speed_unit: SpeedUnit;
}

export interface TrainInfo {
  trip_number: number | null;
  car_number: number | null;
  car_position: "unspecified" | "upper" | "lower" | "vestibule";
  car_end?: "unspecified" | "north" | "middle" | "south";
}

export interface StopInfo {
  station: string | null;
  first_stationary_unix_s?: number | null;
  last_stationary_unix_s?: number | null;
  doors_opened_unix_s?: number | null;
  doors_closed_unix_s?: number | null;
  scheduled_departure_unix_s?: number | null;
}

export interface TrajectoryInfo {
  started_unix_s: number;
  step_s: number;
  speed_mps: number[];
  position_m: (number | null)[] | null;
}

export interface MeasurementRecord {
  id: string;
  ride_id: string;
  started_unix_s: number;
  ended_unix_s: number | null;
  app_version?: string;
  model_hash?: string | null;
  train: TrainInfo | null;
  direction: string | null;
  station_confidence: number | null;
  route?: string | null;
  stops?: StopInfo[];
  trajectory?: TrajectoryInfo | null;
  /** When the rider marked the wheels starting or stopping, to the millisecond. */
  wheel_start_stop_unix_s?: number[];
  posterior_blob?: string | null;
  posterior_bytes?: number | null;
  linked: boolean;
  shared_at_unix_s: number | null;
  deletion_requested: boolean;
}

export interface UploadRecord {
  upload_id: string;
  recording_id: string;
  ride_id: string;
  status: "pending" | "complete";
  linked: boolean;
  created_unix_s: number;
  deletion_requested: boolean;
}

export interface OwnerFields {
  uid: string | null;
  email: string | null;
  device_id: string | null;
}

export type AdminMeasurementRecord = MeasurementRecord & OwnerFields;
export type AdminUploadRecord = UploadRecord & OwnerFields;

export interface RideDetailResponse {
  measurements: (MeasurementRecord | AdminMeasurementRecord)[];
  uploads: (UploadRecord | AdminUploadRecord)[];
}

export interface AdminRidesResponse {
  measurements: AdminMeasurementRecord[];
  uploads: AdminUploadRecord[];
}

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

async function apiFetch<T>(path: string, token: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, {
      ...init,
      headers: {
        Authorization: `Bearer ${token}`,
        Accept: "application/json",
        ...init?.headers,
      },
    });
  } catch {
    throw new ApiError(0, "network", "Couldn't reach the server. Check your connection and try again.");
  }

  let body: Record<string, unknown> | null = null;
  try {
    body = (await response.json()) as Record<string, unknown>;
  } catch {
    body = null;
  }

  if (!response.ok) {
    const code = typeof body?.error === "string" ? body.error : "http_error";
    const message =
      typeof body?.message === "string"
        ? body.message
        : `Request failed (HTTP ${response.status}).`;
    throw new ApiError(response.status, code, message);
  }

  return body as T;
}

export async function registerAccount(token: string): Promise<RegisterResult> {
  const data = await apiFetch<{created: boolean; role?: string; speed_unit?: string}>(
    "/v1/account",
    token,
    {method: "POST"},
  );
  return {
    created: Boolean(data.created),
    role: data.role === "admin" ? "admin" : "member",
    speed_unit: data.speed_unit === "kmh" ? "kmh" : "mph",
  };
}

export async function updateAccount(
  token: string,
  updates: {speed_unit: SpeedUnit},
): Promise<AccountProfile> {
  const data = await apiFetch<{
    uid: string;
    email: string | null;
    role?: string;
    speed_unit?: string;
  }>("/v1/account", token, {
    method: "PATCH",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(updates),
  });
  return {
    uid: data.uid,
    email: data.email ?? null,
    role: data.role === "admin" ? "admin" : "member",
    speed_unit: data.speed_unit === "kmh" ? "kmh" : "mph",
  };
}

export async function listMeasurements(
  token: string,
  options?: {summary?: boolean},
): Promise<MeasurementRecord[]> {
  const path = options?.summary ? "/v1/measurements?summary=true" : "/v1/measurements";
  const data = await apiFetch<{measurements: MeasurementRecord[]}>(path, token);
  return data.measurements;
}

export async function listUploads(token: string): Promise<UploadRecord[]> {
  const data = await apiFetch<{uploads: UploadRecord[]}>("/v1/uploads", token);
  return data.uploads;
}

export function getRide(token: string, rideId: string): Promise<RideDetailResponse> {
  return apiFetch<RideDetailResponse>(`/v1/rides/${encodeURIComponent(rideId)}`, token);
}

export function listAdminRides(
  token: string,
  options?: {summary?: boolean},
): Promise<AdminRidesResponse> {
  const path = options?.summary ? "/v1/admin/rides?summary=true" : "/v1/admin/rides";
  return apiFetch<AdminRidesResponse>(path, token);
}
