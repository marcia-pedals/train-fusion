"""The API on this machine, without GCP: for trying the app against it (in the simulator).

    python backend/dev.py [--port 8090] [--dir data/backend-dev] [--fail-puts N]      # or: just api-dev

The service is create_app() with the in-memory fakes of api/ports.py (Firestore, Identity
Platform), and in place of GCS a local bucket: signed PUT URLs point back at this server,
which checks the headers a V4 signed URL would require (Content-Type, the exact size from
x-goog-content-length-range, create-only from x-goog-if-generation-match: 0) and writes the
object under --dir. Everything is lost when it stops, except the objects written.

For looking at what arrived:

    GET /_dev/state             every document, and every object's size
    GET /_dev/gcs/<object>      an object's bytes

Sign-in uses MemoryIdentity's tokens ("token:<uid>"); the app's own sign-in can't reach it.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

import uvicorn
from fastapi import Request
from fastapi.responses import FileResponse, JSONResponse, Response

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api.app import Deps, create_app  # noqa: E402
from api.config import Settings  # noqa: E402
from api.ports import MemoryBlobs, MemoryDocs, MemoryIdentity  # noqa: E402


class LocalBlobs(MemoryBlobs):
    """MemoryBlobs whose signed URLs are PUTs to this server, kept in a folder."""

    def __init__(self, base_url: str, folder: Path) -> None:
        super().__init__()
        self.base_url, self.folder = base_url.rstrip("/"), folder
        self.required: dict[str, dict[str, str]] = {}  # object -> headers its URL requires

    def signed_put_url(self, name: str, headers: dict[str, str], expiration: timedelta) -> str:
        super().signed_put_url(name, headers, expiration)
        self.required[name] = dict(headers)
        return f"{self.base_url}/_dev/gcs/{quote(name)}?X-Goog-Signature=dev"

    def path(self, name: str) -> Path:
        p = (self.folder / name).resolve()
        if self.folder.resolve() not in p.parents:
            raise ValueError(name)
        return p


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    return x


def make_app(base_url: str, folder: Path, fail_puts: int = 0):
    folder.mkdir(parents=True, exist_ok=True)
    docs, blobs = MemoryDocs(), LocalBlobs(base_url, folder)
    app = create_app(Deps(settings=Settings(), docs=docs, blobs=blobs, identity=MemoryIdentity()))

    @app.middleware("http")
    async def log_errors(request: Request, call_next):
        # what the app was told, for anything that went wrong (uvicorn logs only the status)
        response = await call_next(request)
        if response.status_code >= 400:
            body = b"".join([chunk async for chunk in response.body_iterator])
            secret = request.headers.get("x-device-secret")
            device = hashlib.sha256(secret.encode()).hexdigest()[:16] if secret else "none"
            print(f"  {request.method} {request.url.path} (device {device}) -> {response.status_code} "
                  f"{body.decode(errors='replace')[:300]}", flush=True)
            return Response(body, status_code=response.status_code, headers=dict(response.headers))
        return response

    @app.put("/_dev/gcs/{name:path}")
    async def put_object(name: str, request: Request):
        nonlocal fail_puts
        if fail_puts > 0:  # (--fail-puts: for trying the app's retries)
            fail_puts -= 1
            return Response("failing on purpose (--fail-puts)", status_code=503)
        need = blobs.required.get(name)
        if need is None:
            return Response("no signed URL was handed out for this object", status_code=403)
        for header, value in need.items():
            if header.lower() == "x-goog-content-length-range":
                continue
            if request.headers.get(header) != value:
                return Response(f"header {header} must be {value!r}, got {request.headers.get(header)!r}", status_code=403)
        body = await request.body()
        if "x-goog-content-length-range" in {h.lower() for h in need}:
            lo, hi = (int(v) for v in next(v for h, v in need.items() if h.lower() == "x-goog-content-length-range").split(","))
            if not lo <= len(body) <= hi:
                return Response(f"size {len(body)} outside {lo}..{hi}", status_code=400)
        if name in blobs.objects and need.get("x-goog-if-generation-match") == "0":
            return Response("the object exists", status_code=412)
        p = blobs.path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body)
        blobs.objects[name] = len(body)
        return Response(status_code=200)

    @app.get("/_dev/gcs/{name:path}")
    def get_object(name: str):
        if name not in blobs.objects:
            return Response(status_code=404)
        return FileResponse(blobs.path(name))

    @app.get("/_dev/state")
    def state():
        return JSONResponse(_jsonable({"docs": docs.data, "objects": blobs.objects}))

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--dir", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "backend-dev",
                    help="where the local bucket's objects are written")
    ap.add_argument("--fail-puts", type=int, default=0, help="refuse this many object PUTs first (503)")
    a = ap.parse_args()
    app = make_app(f"http://{a.host}:{a.port}", a.dir, a.fail_puts)
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
