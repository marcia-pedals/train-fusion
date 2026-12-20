import hashlib
import json
from datetime import timedelta

from conftest import DEVICE, OTHER_DEVICE

DEVICE_ID = hashlib.sha256(DEVICE.encode()).hexdigest()[:16]
OTHER_DEVICE_ID = hashlib.sha256(OTHER_DEVICE.encode()).hexdigest()[:16]

REC = "20300101T120000Z"
REC2 = "20300101T130000Z"


def files(audio=100, meta=10):
    return [{"name": "audio_000.m4a", "size": audio, "content_type": "audio/mp4"},
            {"name": "meta.json", "size": meta, "content_type": "application/json"}]


def start(env, uid=None, device=DEVICE, rec=REC, fs=None):
    return env.client.post("/v1/uploads", headers=env.headers(uid, device),
                           json={"recording_id": rec, "files": fs if fs is not None else files()})


def put_objects(env, upload_id, fs=None):
    for f in fs if fs is not None else files():
        env.deps.blobs.objects[f"raw/{upload_id}/{f['name']}"] = f["size"]


MEASUREMENT = {
    "started_unix_s": 1763230502.12,
    "ended_unix_s": 1763233000.5,
    "app_version": "0.2 (3)",
    "train": {"trip_number": 123, "car_number": 312, "car_position": "upper", "car_end": "north"},
    "direction": "southbound",
    "station_confidence": 0.97,
    "stops": [{"station": "Example", "doors_opened_unix_s": 1763230600.0, "doors_closed_unix_s": 1763230640.0}],
}


# ------------------------------------------------------------------ auth

def test_no_token_is_401(env):
    for method, path in [("post", "/v1/claim"), ("delete", "/v1/account"), ("post", "/v1/account")]:
        r = env.client.request(method, path)
        assert r.status_code == 401
        assert r.json()["error"] == "unauthenticated"
        assert r.json()["message"]


def test_bad_token_is_401(env):
    for auth in ["Bearer nonsense", "Basic token:u1", "Bearer "]:
        r = env.client.delete("/v1/account", headers={"Authorization": auth})
        assert r.status_code == 401, auth
        assert r.json()["error"] == "unauthenticated"


def test_bad_token_on_optional_account_is_401(env):
    r = env.client.post("/v1/uploads", headers={"X-Device-Secret": DEVICE, "Authorization": "Bearer x"},
                        json={"recording_id": REC, "files": files()})
    assert r.status_code == 401


def test_not_registered_is_403(env):
    r = env.client.delete("/v1/account", headers=env.headers("u1"))
    assert r.status_code == 403
    assert r.json()["error"] == "not_registered"
    # also where the account is optional: a token that's sent must be registered
    r = start(env, uid="u1")
    assert r.status_code == 403
    assert r.json()["error"] == "not_registered"


def test_blocked_is_403(env):
    env.register("u1")
    env.docs.update("users/u1", {"blocked": True})
    r = env.client.delete("/v1/account", headers=env.headers("u1"))
    assert r.status_code == 403
    assert r.json()["error"] == "blocked"
    r = env.client.post("/v1/account", headers=env.headers("u1"))
    assert r.status_code == 403
    assert r.json()["error"] == "blocked"


def test_bad_device_secret(env):
    for secret in ["short", "x" * 129, "a" * 31, "a" * 40 + "!"]:
        r = env.client.post("/v1/uploads", headers={"X-Device-Secret": secret},
                            json={"recording_id": REC, "files": files()})
        assert r.status_code == 400, secret
        assert r.json()["error"] == "bad_device_secret"
    # required for starting an upload
    r = env.client.post("/v1/uploads", json={"recording_id": REC, "files": files()})
    assert r.status_code == 400
    assert r.json()["error"] == "bad_device_secret"
    # boundaries are fine
    for secret in ["a" * 32, "Az09_-" * 21 + "ab"]:
        assert start(env, device=secret).status_code == 201


def test_neither_device_nor_account_is_401(env):
    for method, path in [("get", "/v1/uploads"), ("post", "/v1/uploads/deletion-request")]:
        r = env.client.request(method, path)
        assert r.status_code == 401
        assert r.json()["error"] == "unauthenticated"


# ------------------------------------------------------------------ account

def test_register_is_idempotent(env):
    r = env.client.post("/v1/account", headers=env.headers("u1"))
    assert r.status_code == 201 and r.json() == {"created": True, "role": "member", "speed_unit": "mph"}
    r = env.client.post("/v1/account", headers=env.headers("u1"))
    assert r.status_code == 200 and r.json() == {"created": False, "role": "member", "speed_unit": "mph"}
    user = env.docs.get("users/u1")
    assert user["email"] == "u1@example.com" and user["blocked"] is False and user["role"] == "member"
    assert user["speed_unit"] == "mph"
    assert env.docs.get("counters/signups-2030-01-02") == {"count": 1}


def test_account_roles(env):
    env.register("u1")
    r = env.client.get("/v1/account", headers=env.headers("u1"))
    assert r.status_code == 200 and r.json() == {
        "uid": "u1", "email": "u1@example.com", "role": "member", "speed_unit": "mph",
    }

    env.docs.update("users/u1", {"role": "admin"})
    assert env.client.post("/v1/account", headers=env.headers("u1")).json() == {
        "created": False, "role": "admin", "speed_unit": "mph",
    }
    assert env.client.get("/v1/account", headers=env.headers("u1")).json()["role"] == "admin"

    # legacy user document without role or speed_unit defaults to member / mph
    env.docs.set("users/u2", {"created_at": env.clock(), "email": "u2@example.com", "blocked": False})
    assert env.client.post("/v1/account", headers=env.headers("u2")).json() == {
        "created": False, "role": "member", "speed_unit": "mph",
    }
    assert env.client.get("/v1/account", headers=env.headers("u2")).json()["role"] == "member"
    assert env.client.get("/v1/account", headers=env.headers("u2")).json()["speed_unit"] == "mph"


def test_update_account_profile(env):
    env.register("u1")
    assert env.client.patch("/v1/account", json={"speed_unit": "kmh"}).status_code == 401
    assert env.client.patch("/v1/account", headers=env.headers("u1"), json={"speed_unit": "knots"}).status_code == 400
    assert env.client.patch("/v1/account", headers=env.headers("u1"), json={"unknown": 1}).status_code == 400

    r = env.client.patch("/v1/account", headers=env.headers("u1"), json={"speed_unit": "kmh"})
    assert r.status_code == 200
    assert r.json() == {"uid": "u1", "email": "u1@example.com", "role": "member", "speed_unit": "kmh"}
    assert env.client.get("/v1/account", headers=env.headers("u1")).json()["speed_unit"] == "kmh"
    assert env.client.post("/v1/account", headers=env.headers("u1")).json()["speed_unit"] == "kmh"

    r = env.client.patch("/v1/account", headers=env.headers("u1"), json={"speed_unit": "mph"})
    assert r.status_code == 200 and r.json()["speed_unit"] == "mph"


def test_admin_rides(env):
    env.register("u1")
    env.register("u2")
    env.docs.update("users/u1", {"role": "admin"})

    # unauthenticated or non-admin is refused
    assert env.client.get("/v1/admin/rides").status_code == 401
    r = env.client.get("/v1/admin/rides", headers=env.headers("u2"))
    assert r.status_code == 403 and r.json()["error"] == "forbidden"

    # share one linked ride (u2) and one anonymous ride (OTHER_DEVICE)
    assert put(env, uid="u2", device=DEVICE, rec=REC).status_code == 201
    assert start(env, uid="u2", device=DEVICE, rec=REC).status_code == 201
    assert put(env, uid=None, device=OTHER_DEVICE, rec=REC2).status_code == 201

    r = env.client.get("/v1/admin/rides", headers=env.headers("u1"))
    assert r.status_code == 200
    body = r.json()
    assert len(body["measurements"]) == 2
    assert len(body["uploads"]) == 1

    by_id = {m["id"]: m for m in body["measurements"]}
    assert by_id[REC]["uid"] == "u2"
    assert by_id[REC]["email"] == "u2@example.com"
    assert len(by_id[REC]["device_id"]) == 16
    assert by_id[REC2]["uid"] is None
    assert by_id[REC2]["email"] is None
    assert len(by_id[REC2]["device_id"]) == 16
    assert by_id[REC]["device_id"] != by_id[REC2]["device_id"]

    u = body["uploads"][0]
    assert u["recording_id"] == REC
    assert u["uid"] == "u2"
    assert u["email"] == "u2@example.com"
    assert u["device_id"] == by_id[REC]["device_id"]


def test_measurement_extended_metadata_and_posterior_blob(env):
    env.register("u1")
    body = {
        **MEASUREMENT,
        "model_hash": "a" * 64,
        "stops": [
            {
                "station": "Example",
                "first_stationary_unix_s": 1763230595.0,
                "last_stationary_unix_s": 1763230645.0,
                "doors_opened_unix_s": None,
                "doors_closed_unix_s": None,
                "scheduled_departure_unix_s": 1763230620.0,
            },
        ],
        "trajectory": {
            "started_unix_s": 1763230502.12,
            "step_s": 10.0,
            "speed_mps": [0.0, 12.5, 0.0],
            "position_m": [0.0, 85.0, 140.0],
        },
    }
    # posterior before metadata fails with 404
    r = env.client.post(f"/v1/measurements/{REC}/posterior", headers=env.headers("u1", DEVICE),
                        json={"size": 1234})
    assert r.status_code == 404

    # mismatched trajectory lengths rejected
    bad = {**body, "trajectory": {**body["trajectory"], "position_m": [0.0]}}
    assert put(env, uid="u1", device=DEVICE, rec=REC, body=bad).status_code == 400

    # upload metadata first
    assert put(env, uid="u1", device=DEVICE, rec=REC, body=body).status_code == 201

    # over-limit posterior rejected
    r = env.client.post(f"/v1/measurements/{REC}/posterior", headers=env.headers("u1", DEVICE),
                        json={"size": 30_000_000})
    assert r.status_code == 413

    # start posterior upload
    r = env.client.post(f"/v1/measurements/{REC}/posterior", headers=env.headers("u1", DEVICE),
                        json={"size": 1234, "content_type": "application/gzip"})
    assert r.status_code == 200
    start_body = r.json()
    blob = start_body["blob"]
    assert blob.startswith(f"measurements/{REC}-") and blob.endswith(".psf1.gz")
    assert start_body["headers"]["x-goog-content-length-range"] == "1234,1234"
    assert start_body["headers"]["x-goog-if-generation-match"] == "0"

    # complete before blob arrives -> 409
    r = env.client.post(f"/v1/measurements/{REC}/posterior/complete", headers=env.headers("u1", DEVICE),
                        json={"blob": blob})
    assert r.status_code == 409

    # put blob in fake GCS, then complete (idempotent)
    env.deps.blobs.objects[blob] = 1234
    r = env.client.post(f"/v1/measurements/{REC}/posterior/complete", headers=env.headers("u1", DEVICE),
                        json={"blob": blob})
    assert r.status_code == 200
    uri = f"gs://test-bucket/{blob}"
    assert r.json() == {"posterior_blob": uri, "posterior_bytes": 1234}
    assert env.client.post(f"/v1/measurements/{REC}/posterior/complete", headers=env.headers("u1", DEVICE),
                           json={"blob": blob}).status_code == 200

    # re-putting metadata preserves the posterior pointer
    assert put(env, uid="u1", device=DEVICE, rec=REC, body=body).status_code == 200

    listed = env.client.get("/v1/measurements", headers=env.headers("u1", DEVICE)).json()["measurements"]
    assert len(listed) == 1
    m = listed[0]
    assert m["model_hash"] == "a" * 64
    assert m["stops"][0]["first_stationary_unix_s"] == 1763230595.0
    assert m["stops"][0]["last_stationary_unix_s"] == 1763230645.0
    assert m["stops"][0]["doors_opened_unix_s"] is None
    assert m["stops"][0]["scheduled_departure_unix_s"] == 1763230620.0
    assert m["trajectory"]["step_s"] == 10.0
    assert m["trajectory"]["speed_mps"] == [0.0, 12.5, 0.0]
    assert m["posterior_blob"] == uri
    assert m["posterior_bytes"] == 1234
    assert "pending_posterior_blob" not in m

    # summary=true projects only table metadata (computes route and omits stops, trajectory, posterior, model_hash)
    selects: list[tuple[str, object]] = []
    orig_query = env.docs.query

    def spy_query(collection, field=None, value=None, select=None):
        selects.append((collection, tuple(select) if select is not None else None))
        return orig_query(collection, field, value, select=select)

    env.docs.query = spy_query
    try:
        [summary] = env.client.get(
            "/v1/measurements?summary=true", headers=env.headers("u1", DEVICE)
        ).json()["measurements"]
    finally:
        env.docs.query = orig_query

    assert summary == {
        "id": REC,
        "ride_id": f"{REC}-{DEVICE_ID}",
        "started_unix_s": body["started_unix_s"],
        "ended_unix_s": body["ended_unix_s"],
        "train": body["train"],
        "direction": body["direction"],
        "station_confidence": body["station_confidence"],
        "route": "Example",
        "linked": True,
        "shared_at_unix_s": env.clock().timestamp(),
        "deletion_requested": False,
    }
    assert "stops" not in summary
    assert selects and all(
        col == "measurements" and fields is not None and "trajectory" not in fields
        for col, fields in selects
    )


def test_measurement_summary_route_formatting(env):
    cases = [
        (
            "20300101T120000Z",
            [
                {"station": None},
                {"station": "San Francisco 4th & King Street"},
                {"station": "South San Francisco"},
                {"station": "San Jose Diridon"},
                {"station": None},
            ],
            "San Francisco → San Jose",
        ),
        (
            "20300101T130000Z",
            [
                {"station": "South San Francisco"},
                {"station": "California Avenue"},
            ],
            "South SF → California Ave",
        ),
        (
            "20300101T140000Z",
            [{"station": "San Francisco 4th & King Street"}],
            "San Francisco",
        ),
        (
            "20300101T150000Z",
            [{"station": None}, {"station": ""}],
            None,
        ),
    ]
    for rec, stops, _ in cases:
        assert put(env, device=DEVICE, rec=rec, body={**MEASUREMENT, "stops": stops}).status_code == 201

    listed = env.client.get(
        "/v1/measurements?summary=true", headers=env.headers(device=DEVICE)
    ).json()["measurements"]
    by_id = {m["id"]: m for m in listed}
    for rec, _, expected_route in cases:
        assert by_id[rec]["route"] == expected_route
        assert "stops" not in by_id[rec]


def test_admin_rides_summary_projects_fields(env):
    env.register("u1")
    env.register("u2")
    env.docs.update("users/u1", {"role": "admin"})

    rich = {
        **MEASUREMENT,
        "model_hash": "b" * 64,
        "stops": [
            {
                "station": "Example",
                "first_stationary_unix_s": 1763230595.0,
                "last_stationary_unix_s": 1763230645.0,
                "doors_opened_unix_s": 1763230600.0,
                "doors_closed_unix_s": 1763230640.0,
            },
        ],
        "trajectory": {
            "started_unix_s": 1763230502.12,
            "step_s": 10.0,
            "speed_mps": [0.0, 10.0],
            "position_m": [0.0, 50.0],
        },
    }
    assert put(env, uid="u2", device=DEVICE, rec=REC, body=rich).status_code == 201
    assert start(env, uid="u2", device=DEVICE, rec=REC).status_code == 201

    selects: dict[str, tuple[str, ...] | None] = {}
    orig_query = env.docs.query

    def spy_query(collection, field=None, value=None, select=None):
        selects[collection] = tuple(select) if select is not None else None
        return orig_query(collection, field, value, select=select)

    env.docs.query = spy_query
    try:
        r = env.client.get("/v1/admin/rides?summary=true", headers=env.headers("u1"))
    finally:
        env.docs.query = orig_query

    assert r.status_code == 200
    body = r.json()
    assert len(body["measurements"]) == 1
    m = body["measurements"][0]
    assert m["id"] == REC
    assert m["uid"] == "u2"
    assert m["email"] == "u2@example.com"
    assert len(m["device_id"]) == 16
    assert m["route"] == "Example"
    for omitted in ("stops", "trajectory", "app_version", "model_hash", "posterior_blob", "posterior_bytes"):
        assert omitted not in m

    assert selects["users"] == ("email",)
    assert selects["measurements"] is not None and "trajectory" not in selects["measurements"]
    assert selects["uploads"] is not None and "files" not in selects["uploads"]


def test_signup_limit(small_env):
    env = small_env
    env.register("u1")
    env.register("u2")
    r = env.client.post("/v1/account", headers=env.headers("u3"))
    assert r.status_code == 429
    body = r.json()
    assert body["error"] == "signups_full"
    assert body["retry_after_s"] == 3600  # the clock is at 23:00 UTC
    assert r.headers["Retry-After"] == "3600"
    assert env.deps.identity.deleted == ["u3"]
    assert env.docs.get("users/u3") is None
    # existing accounts still register fine
    assert env.client.post("/v1/account", headers=env.headers("u1")).json() == {
        "created": False, "role": "member", "speed_unit": "mph",
    }
    # the next UTC day
    env.clock.t += timedelta(hours=2)
    assert env.client.post("/v1/account", headers=env.headers("u3")).status_code == 201


def put(env, uid=None, device=DEVICE, rec=REC, body=None):
    return env.client.put(f"/v1/measurements/{rec}", headers=env.headers(uid, device),
                          json=body if body is not None else MEASUREMENT)


def test_delete_account(env):
    env.register("u1")
    env.register("u2")
    for rid in [REC, REC2]:
        assert put(env, uid="u1", rec=rid).status_code == 201
    put(env, uid="u2", device=OTHER_DEVICE)
    put(env, device=OTHER_DEVICE, rec=REC2)  # not linked: stays
    linked = start(env, uid="u1").json()["upload_id"]
    anon = start(env, rec=REC2).json()["upload_id"]  # same device, not linked: not deleted

    r = env.client.delete("/v1/account", headers=env.headers("u1"))
    assert r.status_code == 200
    assert r.json() == {"measurements_pending_deletion": 2, "uploads_pending_deletion": 1}
    assert env.docs.get("users/u1") is None
    # nothing is deleted: the account's measurements and uploads are marked, by hand later
    marked = {d["uid"]: [] for _, d in env.docs.query("measurements")}
    for i, d in env.docs.query("measurements"):
        marked[d["uid"]].append(d["deletion_requested_at"] is not None)
    assert marked == {"u1": [True, True], "u2": [False], None: [False]}
    assert env.deps.identity.deleted == ["u1"]
    assert env.docs.get(f"uploads/{linked}")["deletion_requested_at"] is not None
    assert env.docs.get(f"uploads/{anon}")["deletion_requested_at"] is None
    [(_, req)] = env.docs.query("deletion_requests")
    assert req["reason"] == "account_deleted" and req["upload_ids"] == [linked]
    assert req["measurement_ids"] == sorted(i for i, d in env.docs.query("measurements") if d["uid"] == "u1")
    assert req["uid"] == "u1" and req["done_at"] is None
    # the account is gone
    assert env.client.delete("/v1/account", headers=env.headers("u1")).json()["error"] == "not_registered"


def test_delete_account_without_uploads_makes_no_request(env):
    env.register("u1")
    r = env.client.delete("/v1/account", headers=env.headers("u1"))
    assert r.json() == {"measurements_pending_deletion": 0, "uploads_pending_deletion": 0}
    assert env.docs.query("deletion_requests") == []


# ------------------------------------------------------------------ measurements

def test_measurements_without_an_account(env):
    r = put(env)
    assert r.status_code == 201 and r.json() == {"id": REC}
    later = {**MEASUREMENT, "started_unix_s": MEASUREMENT["started_unix_s"] + 3600, "train": None,
             "ended_unix_s": None, "direction": None, "station_confidence": None,
             "stops": [{"station": None, "doors_opened_unix_s": 1.0, "doors_closed_unix_s": None}]}
    assert put(env, rec=REC2, body=later).status_code == 201

    found = env.client.get("/v1/measurements", headers=env.headers(device=DEVICE)).json()["measurements"]
    assert [x["id"] for x in found] == [REC2, REC]  # newest first
    expected = {
        **MEASUREMENT,
        "model_hash": None,
        "trajectory": None,
        "posterior_blob": None,
        "posterior_bytes": None,
        "stops": [{**MEASUREMENT["stops"][0], "first_stationary_unix_s": None, "last_stationary_unix_s": None,
                   "scheduled_departure_unix_s": None}],
    }
    assert {k: v for k, v in found[1].items() if k not in ("id", "ride_id", "linked", "shared_at_unix_s", "deletion_requested")} == expected
    assert found[1]["ride_id"] == f"{REC}-{DEVICE_ID}"
    assert found[1]["linked"] is False and found[1]["shared_at_unix_s"] == env.clock.t.timestamp()

    # replacing: 200, not counted
    assert put(env, body={**MEASUREMENT, "app_version": "0.3 (4)"}).status_code == 200
    found = env.client.get("/v1/measurements", headers=env.headers(device=DEVICE)).json()["measurements"]
    assert len(found) == 2 and found[1]["app_version"] == "0.3 (4)"
    assert env.docs.get(f"counters/anon-measurements-{env.clock.t:%Y-%m-%d}")["count"] == 2

    # the same ride id from another phone is another measurement; neither sees the other's
    assert put(env, device=OTHER_DEVICE).status_code == 201
    assert len(env.client.get("/v1/measurements", headers=env.headers(device=OTHER_DEVICE)).json()["measurements"]) == 1

    # asking for deletion marks this phone's (and records a request); nothing is deleted
    r = env.client.post("/v1/measurements/deletion-request", headers=env.headers(device=DEVICE))
    assert r.json() == {"requested": 2}
    found = env.client.get("/v1/measurements", headers=env.headers(device=DEVICE)).json()["measurements"]
    assert [m["deletion_requested"] for m in found] == [True, True]
    assert len(env.docs.query("measurements")) == 3
    [(_, req)] = env.docs.query("deletion_requests")
    assert req["reason"] == "requested" and len(req["measurement_ids"]) == 2 and req["upload_ids"] == []
    # asking again finds nothing new
    assert env.client.post("/v1/measurements/deletion-request", headers=env.headers(device=DEVICE)).json() == {"requested": 0}
    assert len(env.docs.query("deletion_requests")) == 1
    # just one ride's
    assert put(env, rec="20300101T140000Z").status_code == 201
    assert put(env, rec="20300101T150000Z").status_code == 201
    r = env.client.post("/v1/measurements/deletion-request?ride_id=20300101T140000Z", headers=env.headers(device=DEVICE))
    assert r.json() == {"requested": 1}
    found = {m["id"]: m["deletion_requested"] for m in
             env.client.get("/v1/measurements", headers=env.headers(device=DEVICE)).json()["measurements"]}
    assert found["20300101T140000Z"] and not found["20300101T150000Z"]
    assert len(env.docs.query("deletion_requests")) == 2
    # a marked one can't be shared again (it's waiting to be deleted)
    r = put(env)
    assert r.status_code == 409 and r.json()["error"] == "deletion_pending"
    # the other phone's is untouched
    other = env.client.get("/v1/measurements", headers=env.headers(device=OTHER_DEVICE)).json()["measurements"]
    assert [m["deletion_requested"] for m in other] == [False]


def test_sharing_again_undoes_a_deletion_request(env):
    env.register("u1")
    assert put(env, uid="u1").status_code == 201
    assert put(env, uid="u1", rec=REC2).status_code == 201
    env.client.delete("/v1/account", headers=env.headers("u1"))  # marks both
    [(_, req)] = env.docs.query("deletion_requests")
    # asked for explicitly, signed out: unmarked, no longer linked to the deleted account, not counted
    r = env.client.put(f"/v1/measurements/{REC}?undo_deletion=true", headers=env.headers(device=DEVICE),
                       json=MEASUREMENT)
    assert r.status_code == 200
    found = {m["id"]: m for m in env.client.get("/v1/measurements", headers=env.headers(device=DEVICE)).json()["measurements"]}
    assert found[REC]["deletion_requested"] is False and found[REC]["linked"] is False
    assert found[REC2]["deletion_requested"] is True
    assert env.docs.get(f"counters/anon-measurements-{env.clock.t:%Y-%m-%d}") is None
    # the request still lists it (deleting skips what's no longer marked)
    [(_, again)] = env.docs.query("deletion_requests")
    assert again["measurement_ids"] == req["measurement_ids"]
    # without asking, a marked one is still refused
    assert put(env, rec=REC2).status_code == 409
    # undo on one that isn't marked is an ordinary share
    env.register("u2")
    r = env.client.put(f"/v1/measurements/{REC}?undo_deletion=true", headers=env.headers("u2", DEVICE),
                       json=MEASUREMENT)
    assert r.status_code == 200
    assert env.client.get("/v1/measurements", headers=env.headers("u2")).json()["measurements"][0]["linked"] is True


def test_measurements_with_an_account(env):
    env.register("u1")
    assert put(env, uid="u1").status_code == 201
    assert put(env, uid="u1", device=OTHER_DEVICE, rec=REC2).status_code == 201
    # the account sees both, from either phone; a phone alone sees its own
    found = env.client.get("/v1/measurements", headers=env.headers("u1")).json()["measurements"]
    assert [x["id"] for x in found] == [REC2, REC] and all(x["linked"] for x in found)
    assert len(env.client.get("/v1/measurements", headers=env.headers(device=DEVICE)).json()["measurements"]) == 1
    # shared again signed out: stays linked
    assert put(env).status_code == 200
    assert env.docs.query("measurements", "device_hash", env.docs.query("measurements")[0][1]["device_hash"])[0][1]["uid"] == "u1"
    # asking signed in covers the account's and this phone's
    put(env, device=DEVICE, rec="20300101T140000Z")  # this phone, not linked
    r = env.client.post("/v1/measurements/deletion-request", headers=env.headers("u1", DEVICE))
    assert r.json() == {"requested": 3}
    assert all(d["deletion_requested_at"] is not None for _, d in env.docs.query("measurements"))


def test_measurement_limits(small_env):
    env = small_env
    assert put(env, rec=REC).status_code == 201
    assert put(env, rec=REC2).status_code == 201
    r = put(env, rec="20300101T140000Z")
    assert r.status_code == 429 and r.json()["error"] == "rate_limited" and r.json()["retry_after_s"] > 0
    assert put(env, rec=REC).status_code == 200  # updating one already there isn't refused
    env.register("u1")
    assert put(env, uid="u1", rec="20300101T140000Z").status_code == 201  # accounts count on their own
    assert put(env, uid="u1", rec="20300101T150000Z").status_code == 201
    assert put(env, uid="u1", rec="20300101T160000Z").status_code == 429
    env.clock.t += timedelta(hours=2)  # the next UTC day
    assert put(env, rec="20300101T170000Z").status_code == 201


def test_measurement_optional_fields_may_be_left_out(env):
    minimal = {"started_unix_s": 1.0, "app_version": "1", "stops": []}
    assert put(env, body=minimal).status_code == 201
    [m] = env.client.get("/v1/measurements", headers=env.headers(device=DEVICE)).json()["measurements"]
    assert m["train"] is None and m["direction"] is None


def test_bad_measurements(env):
    h = env.headers(device=DEVICE)
    bad_bodies = [
        {**MEASUREMENT, "stops": [MEASUREMENT["stops"][0]] * 201},
        {**MEASUREMENT, "train": {**MEASUREMENT["train"], "car_position": "roof"}},
        {**MEASUREMENT, "started_unix_s": "soon"},
        {**MEASUREMENT, "unknown": 1},
        {k: v for k, v in MEASUREMENT.items() if k != "started_unix_s"},
        {**MEASUREMENT, "stops": [{"station": "X", "first_stationary_unix_s": "soon"}]},
        {**MEASUREMENT, "trajectory": {"started_unix_s": 1.0, "step_s": 0, "speed_mps": [1.0]}},
    ]
    for body in bad_bodies:
        r = put(env, body=body)
        assert r.status_code == 400, body
        assert r.json()["error"] == "bad_request"
    url = f"/v1/measurements/{REC}"
    r = env.client.put(url, headers={**h, "Content-Type": "application/json"}, content=b"{nope")
    assert r.status_code == 400
    big = json.dumps(MEASUREMENT).encode() + b" " * 256 * 1024
    r = env.client.put(url, headers={**h, "Content-Type": "application/json"}, content=big)
    assert r.status_code == 400  # over 256 KB
    assert env.client.put("/v1/measurements/not-an-id", headers=h, json=MEASUREMENT).status_code == 400
    # a device secret is needed (an account alone isn't enough to put)
    env.register("u1")
    assert env.client.put(url, headers=env.headers("u1"), json=MEASUREMENT).status_code == 400
    assert env.client.get("/v1/measurements").status_code == 401
    assert env.client.get("/v1/measurements", headers=h).json() == {"measurements": []}


# ------------------------------------------------------------------ uploads

def test_start_upload(env):
    r = start(env)
    assert r.status_code == 201
    body = r.json()
    upload_id = body["upload_id"]
    assert upload_id.startswith(REC + "-") and len(upload_id) == len(REC) + 9
    assert body["expires_unix_s"] == int((env.clock.t + timedelta(hours=12)).timestamp())
    assert [f["name"] for f in body["files"]] == ["audio_000.m4a", "meta.json"]
    f = body["files"][0]
    assert f["method"] == "PUT"
    assert f["headers"] == {"Content-Type": "audio/mp4", "x-goog-content-length-range": "100,100",
                            "x-goog-if-generation-match": "0"}
    name, headers, expiration = env.deps.blobs.signed[0]
    assert name == f"raw/{upload_id}/audio_000.m4a" and headers == f["headers"]
    assert expiration == timedelta(hours=12)
    doc = env.docs.get(f"uploads/{upload_id}")
    assert doc["uid"] is None and doc["status"] == "pending" and doc["total_bytes"] == 110
    assert len(doc["device_hash"]) == 64 and DEVICE not in str(doc)  # only the hash is kept
    assert env.docs.get("counters/anon-uploads-2030-01-02") == {"count": 1}


def test_bad_upload_requests(env):
    bad = [
        {"recording_id": "2030-01-01", "files": files()},
        {"recording_id": REC, "files": []},
        {"recording_id": REC, "files": [files()[0]]},  # no meta.json
        {"recording_id": REC, "files": files() + [files()[1]]},  # repeated name
        {"recording_id": REC, "files": [{"name": "../x", "size": 1, "content_type": "a/b"}] + files()},
        {"recording_id": REC, "files": [{"name": ".hidden", "size": 1, "content_type": "a/b"}] + files()},
        {"recording_id": REC, "files": files(audio=-1)},
        {"recording_id": REC, "files": [{"name": f"f{i}", "size": 1, "content_type": "a/b"} for i in range(50)]
         + [files()[1]]},
        {"recording_id": REC},
    ]
    for body in bad:
        r = env.client.post("/v1/uploads", headers=env.headers(device=DEVICE), json=body)
        assert r.status_code == 400, body
        assert r.json()["error"] == "bad_request"
    assert env.docs.query("uploads") == []


def test_size_limit(small_env):
    env = small_env
    r = start(env, fs=files(audio=991, meta=10))
    assert r.status_code == 413 and r.json()["error"] == "too_large"
    assert start(env, fs=files(audio=990, meta=10)).status_code == 201


def test_anonymous_limit_is_global(small_env):
    env = small_env
    assert start(env, device=DEVICE, rec=REC).status_code == 201
    assert start(env, device=OTHER_DEVICE, rec=REC2).status_code == 201
    r = start(env, device="f" * 40, rec=REC)
    assert r.status_code == 429
    assert r.json()["error"] == "rate_limited" and r.json()["retry_after_s"] == 3600
    assert len(env.docs.query("uploads")) == 2
    # signed-in uploads count separately
    env.register("u1")
    assert start(env, uid="u1", device="f" * 40, rec=REC).status_code == 201
    # a new day
    env.clock.t += timedelta(hours=1)
    assert start(env, device="f" * 40, rec="20300101T140000Z").status_code == 201


def test_per_user_limit(small_env):
    env = small_env
    env.register("u1")
    env.register("u2")
    assert start(env, uid="u1", rec=REC).status_code == 201
    assert start(env, uid="u1", rec=REC2, device=OTHER_DEVICE).status_code == 201
    r = start(env, uid="u1", rec="20300101T140000Z")
    assert r.status_code == 429 and r.json()["error"] == "rate_limited"
    assert start(env, uid="u2", rec=REC).status_code == 201
    assert env.docs.get("counters/user-uploads-u1-2030-01-02") == {"count": 2}


def test_pending_upload_is_reused_and_not_counted(small_env):
    env = small_env
    first = start(env).json()
    start(env, device=OTHER_DEVICE, rec=REC2)  # the anonymous limit (2) is now reached
    r = start(env)
    assert r.status_code == 200
    assert r.json()["upload_id"] == first["upload_id"]
    assert env.docs.get("counters/anon-uploads-2030-01-02") == {"count": 2}
    # different sizes: a different upload, which is counted (and over the limit)
    assert start(env, fs=files(audio=101)).status_code == 429
    # another device's pending upload of the same recording isn't reused
    assert start(env, device="f" * 40).status_code == 429


def test_reused_upload_gets_linked_when_signed_in(env):
    upload_id = start(env).json()["upload_id"]
    env.register("u1")
    r = start(env, uid="u1")
    assert r.status_code == 200 and r.json()["upload_id"] == upload_id
    assert env.docs.get(f"uploads/{upload_id}")["uid"] == "u1"
    assert env.docs.get("counters/user-uploads-u1-2030-01-02") is None  # not counted


def test_completed_upload_is_not_reused(env):
    upload_id = start(env).json()["upload_id"]
    put_objects(env, upload_id)
    env.client.post(f"/v1/uploads/{upload_id}/complete", headers=env.headers(device=DEVICE))
    r = start(env)
    assert r.status_code == 201 and r.json()["upload_id"] != upload_id


def test_upload_marked_for_deletion_is_not_reused(env):
    upload_id = start(env).json()["upload_id"]
    env.client.post("/v1/uploads/deletion-request", headers=env.headers(device=DEVICE))
    r = start(env)
    assert r.status_code == 201 and r.json()["upload_id"] != upload_id


def test_complete(env):
    upload_id = start(env).json()["upload_id"]
    url = f"/v1/uploads/{upload_id}/complete"
    h = env.headers(device=DEVICE)
    r = env.client.post(url, headers=h)
    assert r.status_code == 409
    assert r.json()["error"] == "incomplete" and r.json()["missing"] == ["audio_000.m4a", "meta.json"]
    env.deps.blobs.objects[f"raw/{upload_id}/audio_000.m4a"] = 100
    env.deps.blobs.objects[f"raw/{upload_id}/meta.json"] = 9  # wrong size
    r = env.client.post(url, headers=h)
    assert r.status_code == 409 and r.json()["missing"] == ["meta.json"]
    assert env.docs.get(f"uploads/{upload_id}")["status"] == "pending"
    put_objects(env, upload_id)
    r = env.client.post(url, headers=h)
    assert r.status_code == 200 and r.json() == {"status": "complete"}
    doc = env.docs.get(f"uploads/{upload_id}")
    assert doc["status"] == "complete" and doc["completed_at"] == env.clock.t
    # again: still fine, even if the objects went away
    env.deps.blobs.objects.clear()
    assert env.client.post(url, headers=h).json() == {"status": "complete"}


def test_complete_ownership(env):
    upload_id = start(env).json()["upload_id"]
    put_objects(env, upload_id)
    url = f"/v1/uploads/{upload_id}/complete"
    for h in [env.headers(device=OTHER_DEVICE)]:
        r = env.client.post(url, headers=h)
        assert r.status_code == 404 and r.json()["error"] == "not_found"
    env.register("u1")
    assert env.client.post(url, headers=env.headers("u1")).status_code == 404  # not linked to u1
    r = env.client.post("/v1/uploads/20300101T120000Z-00000000/complete", headers=env.headers(device=DEVICE))
    assert r.status_code == 404
    assert env.client.post("/v1/uploads/nonsense/complete", headers=env.headers(device=DEVICE)).status_code == 404
    # linked to u1: the account may complete it from another device
    env.client.post("/v1/claim", headers=env.headers("u1", DEVICE))
    assert env.client.post(url, headers=env.headers("u1", OTHER_DEVICE)).status_code == 200


def test_list_uploads(env):
    env.register("u1")
    a = start(env).json()["upload_id"]
    env.clock.t += timedelta(minutes=1)
    b = start(env, uid="u1", device=OTHER_DEVICE, rec=REC2).json()["upload_id"]
    env.clock.t += timedelta(minutes=1)
    c = start(env, device="f" * 40, rec=REC2).json()["upload_id"]  # someone else's

    r = env.client.get("/v1/uploads", headers=env.headers(device=DEVICE))
    assert [u["upload_id"] for u in r.json()["uploads"]] == [a]
    r = env.client.get("/v1/uploads", headers=env.headers("u1", DEVICE))
    uploads = r.json()["uploads"]
    assert [u["upload_id"] for u in uploads] == [b, a]  # newest first
    assert uploads[0] == {"upload_id": b, "recording_id": REC2, "ride_id": f"{REC2}-{OTHER_DEVICE_ID}",
                          "status": "pending", "linked": True,
                          "created_unix_s": (env.clock.t - timedelta(minutes=1)).timestamp(),
                          "deletion_requested": False}
    assert uploads[1]["linked"] is False
    r = env.client.get("/v1/uploads", headers=env.headers("u1"))
    assert [u["upload_id"] for u in r.json()["uploads"]] == [b]
    assert c


def test_claim(env):
    env.register("u1")
    env.register("u2")
    a = start(env).json()["upload_id"]
    b = start(env, rec=REC2).json()["upload_id"]
    other = start(env, device=OTHER_DEVICE).json()["upload_id"]
    linked = start(env, uid="u2", rec="20300101T140000Z").json()["upload_id"]
    put(env)
    put(env, device=OTHER_DEVICE)
    r = env.client.post("/v1/claim", headers=env.headers("u1", DEVICE))
    assert r.status_code == 200 and r.json() == {"uploads": 2, "measurements": 1}
    assert env.docs.get(f"uploads/{a}")["uid"] == "u1" and env.docs.get(f"uploads/{b}")["uid"] == "u1"
    assert env.docs.get(f"uploads/{other}")["uid"] is None
    assert env.docs.get(f"uploads/{linked}")["uid"] == "u2"  # already linked: left alone
    assert sorted(str(d["uid"]) for _, d in env.docs.query("measurements")) == ["None", "u1"]
    assert env.client.post("/v1/claim", headers=env.headers("u1", DEVICE)).json() == {"uploads": 0, "measurements": 0}
    # needs both
    assert env.client.post("/v1/claim", headers=env.headers("u1")).status_code == 400
    assert env.client.post("/v1/claim", headers=env.headers(device=DEVICE)).status_code == 401


def test_deletion_request(env):
    env.register("u1")
    a = start(env).json()["upload_id"]
    b = start(env, uid="u1", device=OTHER_DEVICE, rec=REC2).json()["upload_id"]
    c = start(env, device="f" * 40, rec=REC2).json()["upload_id"]

    r = env.client.post("/v1/uploads/deletion-request", headers=env.headers("u1", DEVICE))
    assert r.status_code == 200 and r.json() == {"requested": 2}
    [(_, req)] = env.docs.query("deletion_requests")
    assert req["reason"] == "requested" and sorted(req["upload_ids"]) == sorted([a, b])
    assert req["uid"] == "u1" and len(req["device_hash"]) == 64 and req["done_at"] is None
    assert env.docs.get(f"uploads/{c}")["deletion_requested_at"] is None
    listed = env.client.get("/v1/uploads", headers=env.headers("u1", DEVICE)).json()["uploads"]
    assert all(u["deletion_requested"] for u in listed)

    # again: nothing new, no new request
    r = env.client.post("/v1/uploads/deletion-request", headers=env.headers(device=DEVICE))
    assert r.json() == {"requested": 0}
    assert len(env.docs.query("deletion_requests")) == 1
    # by device alone
    r = env.client.post("/v1/uploads/deletion-request", headers=env.headers(device="f" * 40))
    assert r.json() == {"requested": 1}


def test_deletion_request_for_one_recording(env):
    a = start(env).json()["upload_id"]
    put_objects(env, a)
    env.client.post(f"/v1/uploads/{a}/complete", headers=env.headers(device=DEVICE))
    again = start(env).json()["upload_id"]  # complete ones aren't reused: a second upload
    other = start(env, rec=REC2).json()["upload_id"]
    r = env.client.post(f"/v1/uploads/deletion-request?recording_id={REC}", headers=env.headers(device=DEVICE))
    assert r.json() == {"requested": 2}
    [(_, req)] = env.docs.query("deletion_requests")
    assert sorted(req["upload_ids"]) == sorted([a, again])
    assert env.docs.get(f"uploads/{other}")["deletion_requested_at"] is None
    # someone else's recording, or one there isn't: nothing
    assert env.client.post(f"/v1/uploads/deletion-request?recording_id={REC2}",
                           headers=env.headers(device=OTHER_DEVICE)).json() == {"requested": 0}


def test_get_ride(env):
    env.register("u1")
    env.register("u2")
    env.register("admin1")
    env.docs.update("users/admin1", {"role": "admin"})

    rich = {
        **MEASUREMENT,
        "trajectory": {
            "started_unix_s": 1763230502.12,
            "step_s": 10.0,
            "speed_mps": [0.0, 15.0, 0.0],
            "position_m": [0.0, 90.0, 180.0],
        },
    }
    # two phones record the same ride_id simultaneously: u1 on DEVICE, anonymous on OTHER_DEVICE
    assert put(env, uid="u1", device=DEVICE, rec=REC, body=rich).status_code == 201
    assert start(env, uid="u1", device=DEVICE, rec=REC).status_code == 201
    assert put(env, uid=None, device=OTHER_DEVICE, rec=REC).status_code == 201
    assert start(env, uid="u1", device=DEVICE, rec=REC2).status_code == 201  # upload-only

    # obtain opaque ride_ids directly from the listing APIs (as the client does)
    listed_m = env.client.get("/v1/measurements?summary=true", headers=env.headers("u1")).json()["measurements"]
    listed_u = env.client.get("/v1/uploads", headers=env.headers("u1")).json()["uploads"]
    admin_list = env.client.get("/v1/admin/rides?summary=true", headers=env.headers("admin1")).json()["measurements"]

    u1_ride_id = listed_m[0]["ride_id"]
    upload_only_ride_id = next(u["ride_id"] for u in listed_u if u["recording_id"] == REC2)
    anon_ride_id = next(m["ride_id"] for m in admin_list if m["uid"] is None)

    # unauthenticated or malformed id
    assert env.client.get(f"/v1/rides/{u1_ride_id}").status_code == 401
    assert env.client.get(f"/v1/rides/{REC}", headers=env.headers("u1")).status_code == 404
    assert env.client.get("/v1/rides/not-a-ride", headers=env.headers("u1")).status_code == 404
    assert env.client.get(f"/v1/rides/{REC2}-{OTHER_DEVICE_ID}", headers=env.headers("admin1")).status_code == 404

    # another non-admin account cannot read u1's ride (or the anonymous ride)
    assert env.client.get(f"/v1/rides/{u1_ride_id}", headers=env.headers("u2")).status_code == 404
    assert env.client.get(f"/v1/rides/{anon_ride_id}", headers=env.headers("u1")).status_code == 404

    # owner gets full measurement (including stops and trajectory) + upload, without admin-only fields
    r = env.client.get(f"/v1/rides/{u1_ride_id}", headers=env.headers("u1"))
    assert r.status_code == 200
    body = r.json()
    assert len(body["measurements"]) == 1
    assert body["measurements"][0]["id"] == REC
    assert body["measurements"][0]["ride_id"] == u1_ride_id
    assert "email" not in body["measurements"][0]
    assert "device_id" not in body["measurements"][0]
    assert body["measurements"][0]["stops"][0]["station"] == "Example"
    assert body["measurements"][0]["trajectory"]["speed_mps"] == [0.0, 15.0, 0.0]
    assert len(body["uploads"]) == 1 and body["uploads"][0]["ride_id"] == u1_ride_id

    # upload-only ride succeeds with empty measurements
    r = env.client.get(f"/v1/rides/{upload_only_ride_id}", headers=env.headers("u1"))
    assert r.status_code == 200
    assert r.json()["measurements"] == []
    assert len(r.json()["uploads"]) == 1 and r.json()["uploads"][0]["ride_id"] == upload_only_ride_id

    # admin can read any ride via the exact same endpoint and receives uid + email + device_id
    r = env.client.get(f"/v1/rides/{u1_ride_id}", headers=env.headers("admin1"))
    assert r.status_code == 200
    adm = r.json()
    assert len(adm["measurements"]) == 1
    assert adm["measurements"][0]["uid"] == "u1"
    assert adm["measurements"][0]["email"] == "u1@example.com"
    assert adm["measurements"][0]["device_id"] == DEVICE_ID
    assert adm["measurements"][0]["trajectory"]["speed_mps"] == [0.0, 15.0, 0.0]
    assert len(adm["uploads"]) == 1 and adm["uploads"][0]["email"] == "u1@example.com"

    # and admin can read the simultaneous anonymous ride separately by its opaque ride_id
    r = env.client.get(f"/v1/rides/{anon_ride_id}", headers=env.headers("admin1"))
    assert r.status_code == 200
    anon = r.json()
    assert len(anon["measurements"]) == 1
    assert anon["measurements"][0]["uid"] is None
    assert anon["measurements"][0]["email"] is None
    assert anon["measurements"][0]["device_id"] == OTHER_DEVICE_ID
    assert anon["uploads"] == []


# ------------------------------------------------------------------ pages

def test_pages(env):
    r = env.client.get("/auth/email-link?apiKey=k&mode=signIn&oobCode=a%26b<c&lang=en")
    assert r.status_code == 200
    assert 'href="trainfusion://auth/email-link?mode=signIn&amp;oobCode=a%26b%3Cc"' in r.text
    r = env.client.get("/auth/email-link")
    assert r.status_code == 200 and "trainfusion://" not in r.text and "new one" in r.text
    r = env.client.get("/.well-known/apple-app-site-association")
    assert r.status_code == 404
    r = env.client.get("/privacy")
    assert r.status_code == 200 and "contact@example.com" in r.text and "30 days" in r.text
    for name, kind in [("favicon.ico", "image/x-icon"), ("icon-192.png", "image/png"), ("apple-touch-icon.png", "image/png")]:
        r = env.client.get(f"/{name}")
        assert r.status_code == 200 and r.headers["content-type"] == kind and len(r.content) > 1000
    assert '<link rel=icon href="/favicon.ico"' in env.client.get("/privacy").text
    for path in ["/healthz", "/health"]:
        r = env.client.get(path)
        assert r.status_code == 200 and r.text == "ok"
    r = env.client.get("/nowhere")
    assert r.status_code == 404 and r.json()["error"] == "not_found"
