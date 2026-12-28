"""Survey Signal FastAPI backend.

Session state (imagery metadata, detections, ingest jobs, and the review audit
log) lives in a SQLite file inside the session directory, so review work survives
a restart. Detection runs in one background worker thread that takes queued
jobs from that file. Set ``MINEMARK_SESSION`` to keep separate surveys in separate
directories.
"""
from __future__ import annotations

import hashlib
import io
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from . import __version__, detector, exports, georef, imageio
from .store import STATUSES, Store


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Jobs that were running when the server stopped left nothing stored: run them again.
    STORE.requeue_interrupted_jobs()
    _start_worker()
    yield


app = FastAPI(title="Survey Signal", version=__version__, lifespan=lifespan)

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
FRONTEND = FRONTEND_DIR / "index.html"
app.mount("/vendor", StaticFiles(directory=FRONTEND_DIR / "vendor"), name="vendor")

DATA_DIR: Path
IMG_DIR: Path
PREVIEW_DIR: Path
STORE: Store


def configure(session_dir: str | Path) -> None:
    """Point the app at a session directory, creating it if needed."""
    global DATA_DIR, IMG_DIR, PREVIEW_DIR, STORE
    DATA_DIR = Path(session_dir)
    IMG_DIR = DATA_DIR / "images"
    PREVIEW_DIR = DATA_DIR / "previews"
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    STORE = Store(DATA_DIR / "session.sqlite3")


configure(os.environ.get("MINEMARK_SESSION", "minemark_session"))


@app.get("/", response_class=HTMLResponse)
def index():
    return FRONTEND.read_text(encoding="utf-8")


@app.get("/api/config")
def config():
    """Runtime options for the review UI. The basemap is off unless an operator opts in."""
    second = detector.second_model_identity() or {}
    return {
        "model": detector.MODEL_PATH,
        "model_sha256": detector.model_identity()["sha256"],
        "second_model": second.get("path"),
        "second_model_sha256": second.get("sha256"),
        "conf": detector.DEFAULT_CONF,
        "second_conf": (detector.DEFAULT_CONF if detector.SECOND_CONF is None
                        else detector.SECOND_CONF) if second else None,
        "basemap_url": os.environ.get("MINEMARK_BASEMAP_URL") or None,
        "basemap_attribution": os.environ.get("MINEMARK_BASEMAP_ATTRIBUTION", ""),
    }


SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
PROGRESS_INTERVAL_S = 0.5


@app.post("/api/upload", status_code=202)
def upload(files: list[UploadFile] = File(...)):  # noqa: B008 - FastAPI idiom
    """Store supported imagery and queue it for detection; returns the queued jobs.

    Detection runs in the background (``GET /api/jobs`` reports progress), so a
    large orthomosaic never holds the request open.
    """
    if not files:
        raise HTTPException(status_code=400, detail="Select at least one image.")
    # ``UploadFile.filename`` is user-controlled; keep uploads inside IMG_DIR.
    names = [Path(f.filename or "upload").name for f in files]
    for name in names:
        if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported image type: {name}. Use JPEG, PNG, or GeoTIFF.",
            )
    try:
        detector.get_model()
        detector.get_second_model()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    jobs = []
    for f, name in zip(files, names, strict=True):
        image_id = uuid.uuid4().hex[:8]
        dest = IMG_DIR / f"{image_id}_{name}"
        digest = hashlib.sha256()
        with dest.open("wb") as out:
            while chunk := f.file.read(1 << 20):
                digest.update(chunk)
                out.write(chunk)
        jobs.append(STORE.add_job(image_id, dest.name, digest.hexdigest(),
                                  georef.height_settings()))
    _start_worker()
    return {"jobs": jobs}


@app.get("/api/jobs")
def jobs():
    """Every ingest job with its tile progress; failed jobs carry the reason."""
    return {"jobs": STORE.jobs()}


def _process(store: Store, job: dict) -> None:
    """Georeference and detect one uploaded image, then store it with its proposals."""
    path = store.path.parent / "images" / job["file"]  # the job's own session directory
    geo = georef.extract_geo(str(path), job["settings"])
    last_write = 0.0

    def progress(done: int, total: int, skipped: int) -> None:
        nonlocal last_write
        if done == total or time.monotonic() - last_write >= PROGRESS_INTERVAL_S:
            store.job_progress(job["id"], done, total, skipped)
            last_write = time.monotonic()

    rows = []
    for d in detector.detect_image(str(path), progress=progress):
        d.id = uuid.uuid4().hex[:8]
        if geo:
            d.lon, d.lat = geo.pixel_to_lonlat(d.cx, d.cy) or (None, None)
            # Longer side on the ground; None when the scale rests on an assumption.
            d.extra["size_m"] = geo.size_m(d.x1, d.y1, d.x2, d.y2)
        rows.append({**asdict(d), "image": job["file"], "image_id": job["id"],
                     "position_quality": geo.quality if geo else None})
    model, second = detector.model_identity(), detector.second_model_identity() or {}
    store.add_image({
        "id": job["id"], "file": job["file"], "sha256": job["sha256"],
        "model": model["path"], "model_sha256": model["sha256"],
        "second_model": second.get("path"), "second_model_sha256": second.get("sha256"),
        "lat": geo.lat if geo else None, "lon": geo.lon if geo else None,
        "gsd_m": geo.gsd_m if geo else None,
        "geo": geo.describe() if geo else None,
        "bounds": georef.footprint_bounds(geo) if geo else None,
    }, rows)


_worker_lock = threading.Lock()
_worker_wake = threading.Event()
_worker: threading.Thread | None = None


def _run_jobs() -> None:
    """Run queued jobs one at a time, oldest first, for the life of the process."""
    while True:
        store = STORE  # the session in force when the job is claimed
        job = store.claim_next_job()
        if job is None:
            _worker_wake.wait(timeout=5)
            _worker_wake.clear()
            continue
        try:
            _process(store, job)
        except Exception as exc:  # noqa: BLE001 - any failure must reach the analyst
            store.finish_job(job["id"], "failed", f"{type(exc).__name__}: {exc}")
        else:
            store.finish_job(job["id"], "done")


def _start_worker() -> None:
    global _worker
    with _worker_lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_run_jobs, name="minemark-ingest", daemon=True)
            _worker.start()
    _worker_wake.set()


@app.get("/api/images")
def images():
    return {"images": STORE.images()}


@app.get("/api/detections")
def detections():
    return {"detections": STORE.detections(), "model": detector.MODEL_PATH}


@app.post("/api/detections/{det_id}/status/{status}")
def set_status(det_id: str, status: str, analyst: str = "unspecified"):
    if status not in STATUSES:
        return JSONResponse({"error": "bad status"}, status_code=400)
    updated = STORE.set_status(det_id, status, analyst)
    if updated is None:
        return JSONResponse({"error": "not found"}, status_code=404)
    return updated


@app.get("/api/audit")
def audit():
    """Every review decision in the order it was made."""
    return {"review_log": STORE.review_log()}


@app.get("/api/crop/{det_id}")
def crop(det_id: str, pad: int = 64):
    d = STORE.detection(det_id)
    if not d:
        return JSONResponse({"error": "not found"}, status_code=404)
    x1, y1 = max(0, int(d["x1"]) - pad), max(0, int(d["y1"]) - pad)
    x2, y2 = int(d["x2"]) + pad, int(d["y2"]) + pad
    with imageio.open_tile_reader(str(IMG_DIR / d["image"])) as image:
        pixels = image.read_rgb(x1, y1, x2 - x1, y2 - y1)
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="JPEG", quality=90)
    return Response(buf.getvalue(), media_type="image/jpeg")


@app.get("/api/export/geojson")
def export_geojson(include_unsure: bool = False):
    statuses = ("confirmed", "unsure") if include_unsure else ("confirmed",)
    gj = exports.to_geojson(STORE.detections(), statuses, STORE.images())
    return Response(exports.dumps(gj), media_type="application/geo+json",
                    headers={"Content-Disposition": "attachment; filename=minemark_hazards.geojson"})


@app.get("/api/export/kml")
def export_kml(include_unsure: bool = False):
    statuses = ("confirmed", "unsure") if include_unsure else ("confirmed",)
    kml = exports.to_kml(STORE.detections(), statuses, STORE.images())
    return Response(kml, media_type="application/vnd.google-earth.kml+xml",
                    headers={"Content-Disposition": "attachment; filename=minemark_hazards.kml"})


@app.get("/api/export/report")
def export_report(analyst: str = "unspecified"):
    images = STORE.images()
    html = exports.to_report_html(STORE.detections(), detector.MODEL_PATH, len(images),
                                  analyst, images=images)
    return HTMLResponse(html)


@app.get("/api/image/{image_id}")
def image(image_id: str):
    meta = STORE.image(image_id)
    if not meta:
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(IMG_DIR / meta["file"])


@app.get("/api/image/{image_id}/preview")
def image_preview(image_id: str):
    """North-up overview of an image, drawn under the markers in place of a web basemap."""
    meta = STORE.image(image_id)
    if not meta:
        return JSONResponse({"error": "not found"}, status_code=404)
    cached = PREVIEW_DIR / f"{image_id}.png"
    if not cached.exists():
        geo = meta["geo"] or {}
        preview = imageio.render_preview(str(IMG_DIR / meta["file"]), outline=geo.get("outline"),
                                         rotate_cw_deg=geo.get("yaw_deg") or 0.0)
        partial = cached.with_suffix(".partial")
        preview.save(partial, format="PNG")
        partial.replace(cached)
    return FileResponse(cached, media_type="image/png")
