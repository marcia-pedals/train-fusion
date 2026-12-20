"""The HTTP API (docs/api.md). `create_app()` with no arguments runs against GCP; tests pass
in-memory fakes (ports.py).

Endpoints are plain `def`s (FastAPI runs them in a thread pool), since Firestore and GCS
calls block. JSON bodies are read by an async dependency with a size cap and parsed here,
so every bad body is a `400 bad_request` in the API's error format.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
import secrets
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Literal, Sequence, TypeVar

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import pages
from .config import Settings
from .ports import Blobs, Docs, Identity, InvalidToken

log = logging.getLogger("api")

RECORDING_ID = r"^[0-9]{8}T[0-9]{6}Z$"
OPAQUE_RIDE_ID = re.compile(r"^([0-9]{8}T[0-9]{6}Z)-([0-9a-f]{16})$")
UPLOAD_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}")
FILE_NAME = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$"
CONTENT_TYPE = r"^[A-Za-z0-9][A-Za-z0-9!#$&^_.+-]{0,63}/[A-Za-z0-9][A-Za-z0-9!#$&^_.+-]{0,63}$"
DEVICE_SECRET = re.compile(r"[A-Za-z0-9_-]{32,128}")
URL_LIFETIME = timedelta(hours=12)
MAX_MEASUREMENT_BODY = 256 * 1024
MAX_UPLOAD_BODY = 64 * 1024
MAX_POSTERIOR_META_BODY = 4 * 1024
MAX_ACCOUNT_BODY = 4 * 1024
ROLES = ("member", "admin")
SPEED_UNITS = ("mph", "kmh")
SHORT_STATIONS = {
    "San Francisco 4th & King Street": "San Francisco",
    "South San Francisco": "South SF",
    "California Avenue": "California Ave",
    "San Jose Diridon": "San Jose",
}

# Firestore field projections for list/summary views (skips large blobs like trajectory and upload files).
# `stops` is projected only to compute `route` in summary responses and is omitted from the response.
MEASUREMENT_SUMMARY_FIELDS = (
    "ride_id",
    "started_unix_s",
    "ended_unix_s",
    "train",
    "direction",
    "station_confidence",
    "stops",
    "uid",
    "device_hash",
    "shared_at",
    "deletion_requested_at",
)
UPLOAD_LIST_FIELDS = ("recording_id", "status", "uid", "device_hash", "created_at", "deletion_requested_at")


def role_of(user: dict | None) -> Literal["member", "admin"]:
    role = (user or {}).get("role")
    return role if role in ROLES else "member"


def speed_unit_of(user: dict | None) -> Literal["mph", "kmh"]:
    unit = (user or {}).get("speed_unit")
    return unit if unit in SPEED_UNITS else "mph"


def station_short_name(name: str) -> str:
    return SHORT_STATIONS.get(name, name)


def compute_route(stops: Sequence[dict] | None) -> str | None:
    """Short origin → destination string from a measurement's stops, or None if none are named."""
    named = [s["station"] for s in (stops or []) if isinstance(s.get("station"), str) and s["station"]]
    if not named:
        return None
    origin = station_short_name(named[0])
    if len(named) == 1:
        return origin
    return f"{origin} → {station_short_name(named[-1])}"


@dataclass
class Deps:
    settings: Settings
    docs: Docs
    blobs: Blobs
    identity: Identity
    now: Callable[[], datetime] = field(default=lambda: datetime.now(timezone.utc))


def real_deps(settings: Settings) -> Deps:
    from .gcp import FirestoreDocs, GcsBlobs, IdentityPlatform

    return Deps(
        settings=settings,
        docs=FirestoreDocs(settings.project),
        blobs=GcsBlobs(settings.project, settings.recordings_bucket),
        identity=IdentityPlatform(settings.project),
    )


# ------------------------------------------------------------------ errors

class ApiError(Exception):
    def __init__(self, status: int, error: str, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.status, self.error, self.message, self.extra = status, error, message, extra


def unauthenticated(message: str = "Sign in again.") -> ApiError:
    return ApiError(401, "unauthenticated", message)


def bad_request(message: str) -> ApiError:
    return ApiError(400, "bad_request", message)


def not_found() -> ApiError:
    return ApiError(404, "not_found", "There's no such upload.")


def ride_not_found() -> ApiError:
    return ApiError(404, "not_found", "There's no such ride.")


def error_response(status: int, error: str, message: str, **extra: Any) -> JSONResponse:
    headers = {}
    if "retry_after_s" in extra:
        headers["Retry-After"] = str(extra["retry_after_s"])
    return JSONResponse({"error": error, "message": message, **extra}, status_code=status, headers=headers)


# ------------------------------------------------------------------ bodies

class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Train(Strict):
    trip_number: int | None = None
    car_number: int | None = None
    car_position: Literal["unspecified", "upper", "lower", "vestibule"] = "unspecified"
    car_end: Literal["unspecified", "north", "middle", "south"] = "unspecified"


class Stop(Strict):
    station: str | None = Field(default=None, max_length=100)
    first_stationary_unix_s: float | None = None
    last_stationary_unix_s: float | None = None
    doors_opened_unix_s: float | None = None
    doors_closed_unix_s: float | None = None
    scheduled_departure_unix_s: float | None = None


class Trajectory(Strict):
    started_unix_s: float
    step_s: float = Field(gt=0, le=60)
    speed_mps: list[float] = Field(max_length=10000)
    position_m: list[float | None] | None = Field(default=None, max_length=10000)


class Measurement(Strict):
    started_unix_s: float
    ended_unix_s: float | None = None
    app_version: str = Field(max_length=64)
    model_hash: str | None = Field(default=None, max_length=128)
    train: Train | None = None
    direction: str | None = Field(default=None, max_length=32)
    station_confidence: float | None = None
    stops: list[Stop] = Field(max_length=200)
    trajectory: Trajectory | None = None


class PosteriorStart(Strict):
    size: int = Field(ge=1)
    content_type: str = Field(default="application/gzip", pattern=CONTENT_TYPE)


class PosteriorComplete(Strict):
    blob: str = Field(min_length=1, max_length=256)


class AccountUpdate(Strict):
    speed_unit: Literal["mph", "kmh"] | None = None


class FileSpec(Strict):
    name: str = Field(pattern=FILE_NAME)
    size: int = Field(ge=0)
    content_type: str = Field(pattern=CONTENT_TYPE)


class UploadStart(Strict):
    recording_id: str = Field(pattern=RECORDING_ID)
    files: list[FileSpec] = Field(min_length=1, max_length=50)


M = TypeVar("M", bound=BaseModel)


def parse(model: type[M], raw: bytes) -> M:
    try:
        return model.model_validate_json(raw)
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(str(p) for p in first["loc"]) or "body"
        raise bad_request(f"Bad request body ({where}: {first['msg']}).") from None


def body_reader(limit: int):
    async def read(request: Request) -> bytes:
        chunks, n = [], 0
        async for chunk in request.stream():
            n += len(chunk)
            if n > limit:
                raise bad_request(f"The request body is over {limit} bytes.")
            chunks.append(chunk)
        return b"".join(chunks)

    return read


# ------------------------------------------------------------------ helpers

def unix(t: datetime | None) -> float | None:
    return t.timestamp() if t is not None else None


def day(now: datetime) -> str:
    return now.astimezone(timezone.utc).strftime("%Y-%m-%d")


def seconds_to_midnight(now: datetime) -> int:
    now = now.astimezone(timezone.utc)
    midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1, math.ceil((midnight - now).total_seconds()))


def counted(deps: Deps, counter: str, limit: int, then: Callable[[Any], None] = lambda tx: None) -> bool:
    """Increments counters/<counter> if it's under `limit`, and does `then` in the same
    transaction. False (and nothing written) if the limit was reached."""

    def run(tx) -> bool:
        c = tx.get(f"counters/{counter}")
        n = c["count"] if c else 0
        if n >= limit:
            return False
        then(tx)
        tx.set(f"counters/{counter}", {"count": n + 1})
        return True

    return deps.docs.run_transaction(run)


# ------------------------------------------------------------------ the app

def create_app(deps: Deps | None = None) -> FastAPI:
    if deps is None:
        logging.basicConfig(level=logging.INFO)
        deps = real_deps(Settings.from_env())
    s = deps.settings
    docs = deps.docs
    app = FastAPI(title="train-fusion recorder API", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.deps = deps

    @app.exception_handler(ApiError)
    async def _api_error(request: Request, e: ApiError):
        return error_response(e.status, e.error, e.message, **e.extra)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, e: RequestValidationError):
        return error_response(400, "bad_request", "Bad request.")

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, e: StarletteHTTPException):
        if e.status_code == 404:
            return error_response(404, "not_found", "There's nothing here.")
        if e.status_code == 405:
            return error_response(405, "method_not_allowed", "That method isn't allowed here.")
        return error_response(e.status_code, "error", str(e.detail))

    @app.exception_handler(Exception)
    async def _internal_error(request: Request, e: Exception):
        log.exception("unhandled error")
        return error_response(500, "internal", "Something went wrong on the server. Try again later.")

    # -------------------------------------------------------------- auth

    def claims_of(request: Request) -> dict | None:
        h = request.headers.get("authorization")
        if h is None:
            return None
        scheme, _, token = h.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise unauthenticated()
        try:
            return deps.identity.verify(token.strip())
        except InvalidToken:
            raise unauthenticated() from None

    def registered_user(claims: dict) -> tuple[str, dict]:
        uid = claims["sub"]
        user = docs.get(f"users/{uid}")
        if user is None:
            raise ApiError(403, "not_registered", "This account isn't registered. Sign in again.")
        if user.get("blocked"):
            raise ApiError(403, "blocked", "This account has been blocked.")
        return uid, user

    def registered(claims: dict) -> str:
        return registered_user(claims)[0]

    def token_claims(request: Request) -> dict:
        claims = claims_of(request)
        if claims is None:
            raise unauthenticated("Sign in first.")
        return claims

    def account(request: Request) -> str:
        return registered(token_claims(request))

    def admin_account(claims: dict = Depends(token_claims)) -> str:
        uid, user = registered_user(claims)
        if role_of(user) != "admin":
            raise ApiError(403, "forbidden", "Admin access is required.")
        return uid

    def optional_account_user(request: Request) -> tuple[str | None, dict | None]:
        claims = claims_of(request)
        if claims is None:
            return None, None
        return registered_user(claims)

    def optional_account(request: Request) -> str | None:
        return optional_account_user(request)[0]

    def optional_device(request: Request) -> str | None:
        secret = request.headers.get("x-device-secret")
        if secret is None:
            return None
        if not DEVICE_SECRET.fullmatch(secret):
            raise ApiError(400, "bad_device_secret", "The device secret is malformed.")
        return hashlib.sha256(secret.encode()).hexdigest()

    def device(device_hash: str | None = Depends(optional_device)) -> str:
        if device_hash is None:
            raise ApiError(400, "bad_device_secret", "The X-Device-Secret header is missing.")
        return device_hash

    def device_or_account(device_hash: str | None = Depends(optional_device),
                          uid: str | None = Depends(optional_account)) -> tuple[str | None, str | None]:
        if device_hash is None and uid is None:
            raise unauthenticated("Send a device secret or sign in.")
        return device_hash, uid

    # -------------------------------------------------------------- account

    def format_account(uid: str, user: dict) -> dict:
        return {
            "uid": uid,
            "email": user.get("email"),
            "role": role_of(user),
            "speed_unit": speed_unit_of(user),
        }

    @app.get("/v1/account")
    def get_account(claims: dict = Depends(token_claims)):
        uid, user = registered_user(claims)
        return format_account(uid, user)

    @app.patch("/v1/account")
    def update_account(claims: dict = Depends(token_claims),
                       raw: bytes = Depends(body_reader(MAX_ACCOUNT_BODY))):
        uid, user = registered_user(claims)
        req = parse(AccountUpdate, raw)
        updates: dict[str, Any] = {}
        if req.speed_unit is not None:
            updates["speed_unit"] = req.speed_unit
        if updates:
            docs.update(f"users/{uid}", updates)
            user = {**user, **updates}
        return format_account(uid, user)

    @app.post("/v1/account")
    def register(claims: dict = Depends(token_claims)):
        uid = claims["sub"]
        existing = docs.get(f"users/{uid}")
        if existing is not None:
            if existing.get("blocked"):
                raise ApiError(403, "blocked", "This account has been blocked.")
            return JSONResponse(
                {"created": False, "role": role_of(existing), "speed_unit": speed_unit_of(existing)},
                status_code=200,
            )

        now = deps.now()

        def run(tx) -> tuple[str, str, str]:
            user = tx.get(f"users/{uid}")
            if user is not None:
                if user.get("blocked"):
                    return "blocked", role_of(user), speed_unit_of(user)
                return "exists", role_of(user), speed_unit_of(user)
            counter = f"signups-{day(now)}"
            c = tx.get(f"counters/{counter}")
            n = c["count"] if c else 0
            if n >= s.signups_per_day:
                return "full", "member", "mph"
            tx.set(f"users/{uid}", {
                "created_at": now,
                "email": claims.get("email"),
                "blocked": False,
                "role": "member",
                "speed_unit": "mph",
            })
            tx.set(f"counters/{counter}", {"count": n + 1})
            return "created", "member", "mph"

        outcome, role, speed_unit = docs.run_transaction(run)
        if outcome == "blocked":
            raise ApiError(403, "blocked", "This account has been blocked.")
        if outcome == "exists":
            return JSONResponse({"created": False, "role": role, "speed_unit": speed_unit}, status_code=200)
        if outcome == "created":
            log.info("registered a new account")
            return JSONResponse({"created": True, "role": role, "speed_unit": speed_unit}, status_code=201)
        # full: undo the sign-in, which created the Identity Platform user
        try:
            deps.identity.delete_user(uid)
        except Exception:
            log.exception("couldn't delete the identity user of a refused signup")
        raise ApiError(429, "signups_full",
                       "Too many new accounts today; try again tomorrow. "
                       "You can still record and upload without an account.",
                       retry_after_s=seconds_to_midnight(now))

    @app.delete("/v1/account")
    def delete_account(uid: str = Depends(account)):
        measurements = unmarked(docs.query("measurements", "uid", uid, select=("deletion_requested_at",)))
        uploads = unmarked(docs.query("uploads", "uid", uid, select=("deletion_requested_at",)))
        request_deletion(uploads, measurements, "account_deleted", uid=uid, device_hash=None)
        deps.identity.delete_user(uid)
        docs.delete(f"users/{uid}")
        log.info("deleted an account (%d measurements, %d uploads to delete)", len(measurements), len(uploads))
        return {"measurements_pending_deletion": len(measurements), "uploads_pending_deletion": len(uploads)}

    @app.post("/v1/claim")
    def claim(uid: str = Depends(account), device_hash: str = Depends(device)):
        """Links what this device shared before signing in (uploads and measurements) to the
        account."""
        counts = {}
        for collection in ("uploads", "measurements"):
            n = 0
            for doc_id, d in docs.query(collection, "device_hash", device_hash):
                if d.get("uid") is None:
                    docs.update(f"{collection}/{doc_id}", {"uid": uid})
                    n += 1
            counts[collection] = n
        return counts

    # -------------------------------------------------------------- measurements

    def measurement_path(ride_id: str, device_hash: str) -> str:
        if not re.fullmatch(RECORDING_ID[1:-1], ride_id):
            raise bad_request("A ride id is a recording id, like 20000101T000000Z.")
        # one per ride per device: two phones may start a ride in the same second
        return f"measurements/{ride_id}-{device_hash[:16]}"

    @app.put("/v1/measurements/{ride_id}")
    def put_measurement(ride_id: str, device_hash: str = Depends(device),
                        uid: str | None = Depends(optional_account),
                        raw: bytes = Depends(body_reader(MAX_MEASUREMENT_BODY)),
                        undo_deletion: bool = False):
        path = measurement_path(ride_id, device_hash)
        m = parse(Measurement, raw)
        if m.trajectory is not None and m.trajectory.position_m is not None:
            if len(m.trajectory.position_m) != len(m.trajectory.speed_mps):
                raise bad_request("trajectory.position_m must have the same length as trajectory.speed_mps.")
        now = deps.now()
        existing = docs.get(path)
        linked_to = (existing or {}).get("uid") or uid
        if existing is not None and existing.get("deletion_requested_at") is not None:
            # Only a person sharing this ride again asks to undo: never an automatic share.
            if not undo_deletion:
                raise ApiError(409, "deletion_pending",
                               "These measurements are waiting to be deleted, so they can't be shared again.")
            # Shared afresh: linked to whoever shares it now (the old account may be deleted).
            # The deletion request still lists it; deleting skips what's no longer marked.
            linked_to = uid
        doc = {
            **m.model_dump(),
            "ride_id": ride_id,
            "device_hash": device_hash,
            "uid": linked_to,
            "shared_at": now,
            "deletion_requested_at": None,
            "posterior_blob": (existing or {}).get("posterior_blob"),
            "posterior_bytes": (existing or {}).get("posterior_bytes"),
            "pending_posterior_blob": (existing or {}).get("pending_posterior_blob"),
            "pending_posterior_bytes": (existing or {}).get("pending_posterior_bytes"),
        }
        if existing is not None:
            docs.set(path, doc)
            return {"id": ride_id}
        if uid is not None:
            counter, limit = f"user-measurements-{uid}-{day(now)}", s.user_measurements_per_day
        else:
            counter, limit = f"anon-measurements-{day(now)}", s.anon_measurements_per_day
        if not counted(deps, counter, limit, lambda tx: tx.set(path, doc)):
            raise ApiError(429, "rate_limited", "Too many measurements shared today; they'll be shared tomorrow.",
                           retry_after_s=seconds_to_midnight(now))
        return JSONResponse({"id": ride_id}, status_code=201)

    @app.post("/v1/measurements/{ride_id}/posterior")
    def start_posterior_upload(ride_id: str, device_hash: str = Depends(device),
                               uid: str | None = Depends(optional_account),
                               raw: bytes = Depends(body_reader(MAX_POSTERIOR_META_BODY))):
        path = measurement_path(ride_id, device_hash)
        req = parse(PosteriorStart, raw)
        if req.size > s.max_posterior_bytes:
            raise ApiError(413, "too_large",
                           f"The sufficient-stats blob is too large (over {s.max_posterior_bytes // 1_000_000} MB).")
        existing = docs.get(path)
        if existing is None:
            raise ApiError(404, "not_found", "Upload the ride's measurements before its sufficient stats.")
        if existing.get("deletion_requested_at") is not None:
            raise ApiError(409, "deletion_pending",
                           "These measurements are waiting to be deleted, so sufficient stats can't be attached.")
        now = deps.now()
        blob = f"measurements/{ride_id}-{device_hash[:16]}-{secrets.token_hex(4)}.psf1.gz"
        headers = {
            "Content-Type": req.content_type,
            "x-goog-content-length-range": f"{req.size},{req.size}",
            "x-goog-if-generation-match": "0",
        }
        url = deps.blobs.signed_put_url(blob, headers, URL_LIFETIME)
        updates: dict[str, Any] = {"pending_posterior_blob": blob, "pending_posterior_bytes": req.size}
        if uid is not None and existing.get("uid") is None:
            updates["uid"] = uid
        docs.update(path, updates)
        return {
            "blob": blob,
            "expires_unix_s": int((now + URL_LIFETIME).timestamp()),
            "url": url,
            "method": "PUT",
            "headers": headers,
        }

    @app.post("/v1/measurements/{ride_id}/posterior/complete")
    def complete_posterior_upload(ride_id: str, device_hash: str = Depends(device),
                                  _uid: str | None = Depends(optional_account),
                                  raw: bytes = Depends(body_reader(MAX_POSTERIOR_META_BODY))):
        path = measurement_path(ride_id, device_hash)
        req = parse(PosteriorComplete, raw)
        existing = docs.get(path)
        if existing is None:
            raise ApiError(404, "not_found", "There's no such measurement.")
        uri = f"gs://{s.recordings_bucket}/{req.blob}"
        if existing.get("posterior_blob") == uri:
            return {"posterior_blob": uri, "posterior_bytes": existing.get("posterior_bytes")}
        if existing.get("pending_posterior_blob") != req.blob:
            raise ApiError(404, "not_found", "There's no pending sufficient-stats upload for that blob.")
        expected = existing.get("pending_posterior_bytes")
        sizes = deps.blobs.sizes(req.blob)
        if sizes.get(req.blob) != expected:
            raise ApiError(409, "incomplete", "The sufficient-stats blob hasn't arrived (or arrived at the wrong size).")
        docs.update(path, {
            "posterior_blob": uri,
            "posterior_bytes": expected,
            "pending_posterior_blob": None,
            "pending_posterior_bytes": None,
        })
        return {"posterior_blob": uri, "posterior_bytes": expected}

    def my_measurements(device_hash: str | None, uid: str | None,
                        select: Sequence[str] | None = None) -> dict[str, dict]:
        found: dict[str, dict] = {}
        if device_hash is not None:
            found.update(docs.query("measurements", "device_hash", device_hash, select=select))
        if uid is not None:
            found.update(docs.query("measurements", "uid", uid, select=select))
        return found

    def opaque_ride_id(recording_id: str, device_hash: str | None) -> str:
        return f"{recording_id}-{device_hash[:16]}" if device_hash else recording_id

    def format_measurement(raw_doc: dict, *, summary: bool) -> dict:
        recording_id = raw_doc["ride_id"]
        ride_id = opaque_ride_id(recording_id, raw_doc.get("device_hash"))
        if summary:
            return {
                "id": recording_id,
                "ride_id": ride_id,
                "started_unix_s": raw_doc.get("started_unix_s"),
                "ended_unix_s": raw_doc.get("ended_unix_s"),
                "train": raw_doc.get("train"),
                "direction": raw_doc.get("direction"),
                "station_confidence": raw_doc.get("station_confidence"),
                "route": compute_route(raw_doc.get("stops")),
                "linked": raw_doc.get("uid") is not None,
                "shared_at_unix_s": unix(raw_doc.get("shared_at")),
                "deletion_requested": raw_doc.get("deletion_requested_at") is not None,
            }
        d = dict(raw_doc)
        d.pop("device_hash", None)
        d.pop("pending_posterior_blob", None)
        d.pop("pending_posterior_bytes", None)
        linked = d.pop("uid", None) is not None
        shared = d.pop("shared_at", None)
        deletion_requested = d.pop("deletion_requested_at", None) is not None
        d.pop("ride_id", None)
        return {"id": recording_id, "ride_id": ride_id, **d, "linked": linked,
                "shared_at_unix_s": unix(shared), "deletion_requested": deletion_requested}

    @app.get("/v1/measurements")
    def list_measurements(who: tuple = Depends(device_or_account), summary: bool = False):
        fields = MEASUREMENT_SUMMARY_FIELDS if summary else None
        out = [format_measurement(raw_doc, summary=summary)
               for _, raw_doc in my_measurements(*who, select=fields).items()]
        out.sort(key=lambda r: (r.get("started_unix_s") or 0, r["id"]), reverse=True)
        return {"measurements": out}

    @app.post("/v1/measurements/deletion-request")
    def ask_measurement_deletion(who: tuple = Depends(device_or_account), ride_id: str | None = None):
        device_hash, uid = who
        found = my_measurements(device_hash, uid, select=("ride_id", "deletion_requested_at")).items()
        if ride_id is not None:  # just this ride's
            found = [(i, d) for i, d in found if d.get("ride_id") == ride_id]
        ids = unmarked(found)
        request_deletion([], ids, "requested", uid=uid, device_hash=device_hash)
        return {"requested": len(ids)}

    # -------------------------------------------------------------- uploads

    def upload_response(upload_id: str, files: list[dict], now: datetime) -> dict:
        out = []
        for f in files:
            headers = {
                "Content-Type": f["content_type"],
                "x-goog-content-length-range": f"{f['size']},{f['size']}",
                "x-goog-if-generation-match": "0",
            }
            url = deps.blobs.signed_put_url(f"raw/{upload_id}/{f['name']}", headers, URL_LIFETIME)
            out.append({"name": f["name"], "url": url, "method": "PUT", "headers": headers})
        return {"upload_id": upload_id, "expires_unix_s": int((now + URL_LIFETIME).timestamp()), "files": out}

    def file_key(files: list[dict]) -> list[tuple]:
        return sorted((f["name"], f["size"], f["content_type"]) for f in files)

    @app.post("/v1/uploads")
    def start_upload(device_hash: str = Depends(device), uid: str | None = Depends(optional_account),
                     raw: bytes = Depends(body_reader(MAX_UPLOAD_BODY))):
        req = parse(UploadStart, raw)
        names = [f.name for f in req.files]
        if len(set(names)) != len(names):
            raise bad_request("File names must be distinct.")
        if "meta.json" not in names:
            raise bad_request("An upload must include meta.json.")
        files = [f.model_dump() for f in req.files]
        total = sum(f["size"] for f in files)
        if total > s.max_upload_bytes:
            raise ApiError(413, "too_large",
                           f"This recording is too large to upload (over {s.max_upload_bytes // 1_000_000} MB).")
        now = deps.now()

        # an unfinished attempt at the same upload from this device: reuse it, uncounted
        for upload_id, u in docs.query("uploads", "device_hash", device_hash):
            if (u["recording_id"] == req.recording_id and u["status"] == "pending"
                    and u.get("deletion_requested_at") is None
                    and file_key(u["files"]) == file_key(files)
                    and (uid is None or u.get("uid") in (None, uid))):
                if uid is not None and u.get("uid") is None:
                    docs.update(f"uploads/{upload_id}", {"uid": uid})
                return JSONResponse(upload_response(upload_id, u["files"], now), status_code=200)

        upload_id = f"{req.recording_id}-{secrets.token_hex(4)}"
        doc = {
            "recording_id": req.recording_id, "uid": uid, "device_hash": device_hash, "files": files,
            "total_bytes": total, "status": "pending", "created_at": now, "completed_at": None,
            "deletion_requested_at": None,
        }
        if uid is not None:
            counter, limit = f"user-uploads-{uid}-{day(now)}", s.user_uploads_per_day
        else:
            counter, limit = f"anon-uploads-{day(now)}", s.anon_uploads_per_day
        if not counted(deps, counter, limit, lambda tx: tx.set(f"uploads/{upload_id}", doc)):
            raise ApiError(429, "rate_limited", "Upload limit reached for today; it will be retried tomorrow.",
                           retry_after_s=seconds_to_midnight(now))
        return JSONResponse(upload_response(upload_id, files, now), status_code=201)

    def owned_upload(upload_id: str, device_hash: str | None, uid: str | None) -> dict:
        if not UPLOAD_ID.fullmatch(upload_id):
            raise not_found()
        u = docs.get(f"uploads/{upload_id}")
        if u is None or not ((device_hash is not None and u.get("device_hash") == device_hash)
                             or (uid is not None and u.get("uid") == uid)):
            raise not_found()
        return u

    @app.post("/v1/uploads/deletion-request")
    def ask_deletion(who: tuple = Depends(device_or_account), recording_id: str | None = None):
        device_hash, uid = who
        found = mine(device_hash, uid, select=("recording_id", "deletion_requested_at")).items()
        if recording_id is not None:  # just this recording's (every upload of it)
            found = [(i, u) for i, u in found if u.get("recording_id") == recording_id]
        ids = unmarked(found)
        request_deletion(ids, [], "requested", uid=uid, device_hash=device_hash)
        return {"requested": len(ids)}

    @app.post("/v1/uploads/{upload_id}/complete")
    def complete(upload_id: str, who: tuple = Depends(device_or_account)):
        u = owned_upload(upload_id, *who)
        if u["status"] == "complete":
            return {"status": "complete"}
        prefix = f"raw/{upload_id}/"
        sizes = deps.blobs.sizes(prefix)
        missing = [f["name"] for f in u["files"] if sizes.get(prefix + f["name"]) != f["size"]]
        if missing:
            raise ApiError(409, "incomplete", "Some files haven't arrived (or arrived at the wrong size).",
                           missing=missing)
        docs.update(f"uploads/{upload_id}", {"status": "complete", "completed_at": deps.now()})
        return {"status": "complete"}

    def format_upload(upload_id: str, u: dict) -> dict:
        recording_id = u["recording_id"]
        return {
            "upload_id": upload_id,
            "recording_id": recording_id,
            "ride_id": opaque_ride_id(recording_id, u.get("device_hash")),
            "status": u["status"],
            "linked": u.get("uid") is not None,
            "created_unix_s": unix(u["created_at"]),
            "deletion_requested": u.get("deletion_requested_at") is not None,
        }

    def owns_doc(doc: dict, device_hash: str | None, uid: str | None) -> bool:
        return ((device_hash is not None and doc.get("device_hash") == device_hash)
                or (uid is not None and doc.get("uid") == uid))

    @app.get("/v1/uploads")
    def list_uploads(who: tuple = Depends(device_or_account)):
        found = mine(*who, select=UPLOAD_LIST_FIELDS)
        out = [format_upload(i, u) for i, u in found.items()]
        out.sort(key=lambda r: (r["created_unix_s"], r["upload_id"]), reverse=True)
        return {"uploads": out}

    @app.get("/v1/rides/{ride_id}")
    def get_ride(ride_id: str,
                 device_hash: str | None = Depends(optional_device),
                 acct: tuple[str | None, dict | None] = Depends(optional_account_user)):
        uid, user = acct
        if device_hash is None and uid is None:
            raise unauthenticated("Send a device secret or sign in.")
        m = OPAQUE_RIDE_ID.fullmatch(ride_id)
        if not m:
            raise ride_not_found()
        recording_id, device_id = m.group(1), m.group(2)
        is_admin = role_of(user) == "admin"

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_measurement = pool.submit(docs.get, f"measurements/{recording_id}-{device_id}")
            f_uploads = pool.submit(docs.query, "uploads", "recording_id", recording_id, select=UPLOAD_LIST_FIELDS)
            doc = f_measurement.result()
            raw_uploads = [
                (i, u) for i, u in f_uploads.result()
                if (u.get("device_hash") or "")[:16] == device_id
            ]

        raw_measurements = [(f"{recording_id}-{device_id}", doc)] if doc is not None else []
        if not is_admin:
            raw_measurements = [(i, d) for i, d in raw_measurements if owns_doc(d, device_hash, uid)]
            raw_uploads = [(i, u) for i, u in raw_uploads if owns_doc(u, device_hash, uid)]

        if not raw_measurements and not raw_uploads:
            raise ride_not_found()

        if is_admin:
            uids = {d.get("uid") for _, d in raw_measurements if d.get("uid")} | {
                u.get("uid") for _, u in raw_uploads if u.get("uid")
            }
            emails: dict[str, str | None] = {}
            for owner_uid in uids:
                owner = docs.get(f"users/{owner_uid}")
                emails[owner_uid] = owner.get("email") if owner else None
            return format_admin_rides(raw_measurements, raw_uploads, emails, summary=False)

        measurements = [format_measurement(d, summary=False) for _, d in raw_measurements]
        uploads = [format_upload(i, u) for i, u in raw_uploads]
        uploads.sort(key=lambda r: (r["created_unix_s"], r["upload_id"]), reverse=True)
        return {"measurements": measurements, "uploads": uploads}

    def mine(device_hash: str | None, uid: str | None,
             select: Sequence[str] | None = None) -> dict[str, dict]:
        found: dict[str, dict] = {}
        if device_hash is not None:
            found.update(docs.query("uploads", "device_hash", device_hash, select=select))
        if uid is not None:
            found.update(docs.query("uploads", "uid", uid, select=select))
        return found

    def unmarked(found) -> list[str]:
        """The ids of these (id, doc) pairs that aren't already marked for deletion."""
        return [i for i, d in found if d.get("deletion_requested_at") is None]

    def request_deletion(upload_ids: list[str], measurement_ids: list[str], reason: str,
                         uid: str | None, device_hash: str | None) -> None:
        """Records a deletion request for the developer (`just deletions`), then marks what it
        covers (in that order: a failure in between leaves the request on record). Nothing is
        deleted here: the developer deletes by hand, within 30 days."""
        if not upload_ids and not measurement_ids:
            return
        now = deps.now()
        docs.add("deletion_requests", {
            "requested_at": now, "reason": reason, "uid": uid, "device_hash": device_hash,
            "upload_ids": sorted(upload_ids), "measurement_ids": sorted(measurement_ids), "done_at": None,
        })
        for upload_id in upload_ids:
            docs.update(f"uploads/{upload_id}", {"deletion_requested_at": now})
        for measurement_id in measurement_ids:
            docs.update(f"measurements/{measurement_id}", {"deletion_requested_at": now})
        log.info("deletion request (%s) for %d uploads, %d measurements", reason, len(upload_ids), len(measurement_ids))

    # -------------------------------------------------------------- admin

    def format_admin_rides(raw_measurements: list[tuple[str, dict]], raw_uploads: list[tuple[str, dict]],
                           emails: dict[str, str | None], *, summary: bool) -> dict:
        measurements = []
        for _, raw_doc in raw_measurements:
            device_hash = raw_doc.get("device_hash")
            uid = raw_doc.get("uid")
            measurements.append({
                **format_measurement(raw_doc, summary=summary),
                "uid": uid,
                "email": emails.get(uid) if uid else None,
                "device_id": device_hash[:16] if device_hash else None,
            })
        measurements.sort(key=lambda r: (r.get("started_unix_s") or 0, r["id"]), reverse=True)

        uploads = []
        for upload_id, u in raw_uploads:
            device_hash = u.get("device_hash")
            uid = u.get("uid")
            uploads.append({
                **format_upload(upload_id, u),
                "uid": uid,
                "email": emails.get(uid) if uid else None,
                "device_id": device_hash[:16] if device_hash else None,
            })
        uploads.sort(key=lambda r: (r["created_unix_s"], r["upload_id"]), reverse=True)

        return {"measurements": measurements, "uploads": uploads}

    @app.get("/v1/admin/rides")
    def admin_list_rides(_admin_uid: str = Depends(admin_account), summary: bool = False):
        measurement_fields = MEASUREMENT_SUMMARY_FIELDS if summary else None
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_users = pool.submit(docs.query, "users", select=("email",))
            f_measurements = pool.submit(docs.query, "measurements", select=measurement_fields)
            f_uploads = pool.submit(docs.query, "uploads", select=UPLOAD_LIST_FIELDS)
            raw_users = f_users.result()
            raw_measurements = f_measurements.result()
            raw_uploads = f_uploads.result()

        emails = {uid: u.get("email") for uid, u in raw_users}
        return format_admin_rides(raw_measurements, raw_uploads, emails, summary=summary)

    # -------------------------------------------------------------- pages

    pages.add_routes(app, s)
    return app
