"""Smoke tests: pipeline math that must not silently break."""
import math

import numpy as np
import pytest

from backend import detector
from backend.detector import Detection, _iou, _nms
from backend.exports import to_geojson
from backend.georef import ImageGeo
from backend.imageio import open_tile_reader


def test_nms_merges_tile_seam_duplicates():
    a = Detection(100, 100, 140, 140, conf=0.9, label="ordnance")
    b = Detection(102, 101, 141, 142, conf=0.7, label="ordnance")  # same object, next tile
    c = Detection(500, 500, 540, 540, conf=0.6, label="ordnance")
    kept = _nms([a, b, c])
    assert len(kept) == 2 and kept[0].conf == 0.9


def test_iou_disjoint_is_zero():
    a = Detection(0, 0, 10, 10, conf=1, label="x")
    b = Detection(100, 100, 110, 110, conf=1, label="x")
    assert _iou(a, b) == 0.0


def test_pixel_to_lonlat_center_and_offset():
    geo = ImageGeo(lat=13.5, lon=104.9, altitude_m=60, width_px=4000, height_px=3000, gsd_m=0.02)
    lon, lat = geo.pixel_to_lonlat(2000, 1500)  # center pixel -> image GPS
    assert math.isclose(lon, 104.9) and math.isclose(lat, 13.5)
    # 1000 px east = 20 m east -> lon increases, lat unchanged
    lon2, lat2 = geo.pixel_to_lonlat(3000, 1500)
    assert lon2 > lon and math.isclose(lat2, lat)


def test_geojson_exports_only_confirmed_by_default():
    dets = [
        {"id": "a", "label": "ordnance", "conf": 0.9, "status": "confirmed",
         "lon": 104.9, "lat": 13.5, "image": "x.jpg"},
        {"id": "b", "label": "ordnance", "conf": 0.8, "status": "rejected",
         "lon": 104.9, "lat": 13.5, "image": "x.jpg"},
    ]
    gj = to_geojson(dets)
    assert len(gj["features"]) == 1 and gj["features"][0]["properties"]["id"] == "a"
    assert "disclaimer" in gj["properties"]


def test_detector_does_not_download_an_unconfigured_model(monkeypatch):
    monkeypatch.setattr(detector, "MODEL_PATH", None)
    monkeypatch.setattr(detector, "_model", None)
    try:
        detector.get_model()
    except RuntimeError as exc:
        assert "No local detector" in str(exc)
    else:
        raise AssertionError("an unconfigured detector must not trigger a download")


def test_geotiff_reader_reads_a_bounded_window(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    source = tmp_path / "tiny.tif"
    pixels = np.zeros((4, 4, 4), dtype=np.uint8)
    pixels[:, :, 0] = 12
    with rasterio.open(
        source, "w", driver="GTiff", width=4, height=4, count=4, dtype="uint8",
        crs="EPSG:4326", transform=from_origin(1, 2, 0.01, 0.01),
    ) as dst:
        dst.write(np.moveaxis(pixels, -1, 0))

    with open_tile_reader(str(source)) as reader:
        tile = reader.read_rgb(1, 1, 2, 2)
    assert tile.shape == (2, 2, 3)
    assert tile[0, 0, 0] == 12


# --- EXIF footprint georeferencing -------------------------------------------

def _gps_jpeg(path, *, gps_alt_m=1500, focal_35=24, xmp=None, size=(400, 300)):
    """Write a JPEG with EXIF GPS (13.5 N, 104.9 E) and an optional DJI-style XMP packet."""
    import piexif
    from PIL import Image

    exif = {
        "GPS": {
            piexif.GPSIFD.GPSLatitudeRef: b"N",
            piexif.GPSIFD.GPSLatitude: ((13, 1), (30, 1), (0, 1)),
            piexif.GPSIFD.GPSLongitudeRef: b"E",
            piexif.GPSIFD.GPSLongitude: ((104, 1), (54, 1), (0, 1)),
            piexif.GPSIFD.GPSAltitude: (gps_alt_m * 10, 10),
        },
        "Exif": {piexif.ExifIFD.FocalLength: (88, 10)},
    }
    if focal_35:
        exif["Exif"][piexif.ExifIFD.FocalLengthIn35mmFilm] = focal_35
    Image.new("RGB", size, (90, 120, 60)).save(path, format="JPEG", exif=piexif.dump(exif))
    if xmp:
        attrs = " ".join(f'drone-dji:{k}="{v}"' for k, v in xmp.items())
        packet = (b"http://ns.adobe.com/xap/1.0/\x00<x:xmpmeta><rdf:Description "
                  + attrs.encode() + b"/></x:xmpmeta>")
        raw = path.read_bytes()
        segment = b"\xff\xe1" + (len(packet) + 2).to_bytes(2, "big") + packet
        end_of_exif = 4 + int.from_bytes(raw[4:6], "big")  # SOI + first APP1 (EXIF)
        path.write_bytes(raw[:end_of_exif] + segment + raw[end_of_exif:])
    return path


def test_yaw_rotates_pixel_offsets():
    # 100 px above centre at 0.1 m/px is 10 m along the camera heading.
    def offset(yaw):
        geo = ImageGeo(lat=0.0, lon=0.0, altitude_m=50, width_px=1000, height_px=1000,
                       gsd_m=0.1, yaw_deg=yaw)
        lon, lat = geo.pixel_to_lonlat(500, 400)
        metres_per_degree = math.pi * 6_378_137.0 / 180
        return lon * metres_per_degree, lat * metres_per_degree  # east, north

    for yaw, (east, north) in {0: (0, 10), 90: (10, 0), 180: (0, -10), -90: (-10, 0)}.items():
        got_east, got_north = offset(yaw)
        assert math.isclose(got_east, east, abs_tol=1e-6), yaw
        assert math.isclose(got_north, north, abs_tol=1e-6), yaw


def test_relative_altitude_and_yaw_come_from_xmp(tmp_path, monkeypatch):
    from backend import georef

    monkeypatch.delenv("MINEMARK_AGL_M", raising=False)
    path = _gps_jpeg(tmp_path / "dji.jpg", gps_alt_m=1500, xmp={
        "RelativeAltitude": "+40.00", "GimbalYawDegree": "-90.00", "GimbalPitchDegree": "-90.00"})
    geo = georef.extract_geo(str(path))
    assert geo.altitude_m == 40 and geo.altitude_source == "xmp_relative_altitude"
    assert geo.yaw_deg == -90 and geo.yaw_source == "xmp_gimbal_yaw"
    assert geo.warnings == [] and geo.quality == "approximate"
    # 24 mm equivalent at 40 m: the frame diagonal covers 40 * 43.2666 / 24 m of ground.
    assert math.isclose(geo.gsd_m * math.hypot(400, 300), 40 * 43.2666 / 24, rel_tol=1e-9)


def test_sea_level_gps_altitude_is_flagged_not_trusted(tmp_path, monkeypatch):
    from backend import georef

    monkeypatch.delenv("MINEMARK_AGL_M", raising=False)
    path = _gps_jpeg(tmp_path / "plain.jpg", gps_alt_m=1500)
    geo = georef.extract_geo(str(path))
    assert geo.altitude_source == "exif_gps_altitude_above_sea_level"
    assert geo.yaw_source == "assumed_north_up"
    assert geo.quality == "unverified" and len(geo.warnings) == 2

    monkeypatch.setenv("MINEMARK_AGL_M", "35")
    geo = georef.extract_geo(str(path))
    assert geo.altitude_m == 35 and geo.altitude_source == "operator_override"


def test_oblique_gimbal_pitch_is_flagged(tmp_path, monkeypatch):
    from backend import georef

    monkeypatch.delenv("MINEMARK_AGL_M", raising=False)
    path = _gps_jpeg(tmp_path / "oblique.jpg", xmp={
        "RelativeAltitude": "+40.00", "GimbalYawDegree": "10.0", "GimbalPitchDegree": "-45.00"})
    geo = georef.extract_geo(str(path))
    assert geo.quality == "unverified" and "straight down" in geo.warnings[0]


def test_footprint_bounds_enclose_a_rotated_frame():
    from backend.georef import footprint_bounds

    geo = ImageGeo(lat=10.0, lon=20.0, altitude_m=50, width_px=4000, height_px=3000,
                   gsd_m=0.02, yaw_deg=90)
    (south, west), (north, east) = footprint_bounds(geo)
    metres_per_degree = math.pi * 6_378_137.0 / 180
    # Heading east, the 80 m frame width runs north-south and the 60 m height east-west.
    assert math.isclose((north - south) * metres_per_degree, 80, rel_tol=1e-6)
    assert math.isclose((east - west) * metres_per_degree * math.cos(math.radians(10)), 60,
                        rel_tol=1e-6)


# --- persistence and audit trail ----------------------------------------------

def _row(det_id, **over):
    return {"id": det_id, "image_id": "img1", "image": "img1_a.jpg", "x1": 1, "y1": 2, "x2": 3,
            "y2": 4, "conf": 0.5, "label": "object", "status": "pending", "lon": 104.9,
            "lat": 13.5, "position_quality": "approximate", "extra": {}, **over}


def test_store_survives_restart_and_logs_every_decision(tmp_path):
    from backend.store import Store

    db = tmp_path / "session.sqlite3"
    store = Store(db)
    store.add_image({"id": "img1", "file": "img1_a.jpg", "sha256": "ab" * 32, "model": "m",
                     "geo": {"quality": "approximate", "warnings": []},
                     "bounds": [[13.4, 104.8], [13.6, 105.0]]}, [_row("d1"), _row("d2")])
    store.set_status("d1", "confirmed", "analyst-7")
    store.set_status("d1", "rejected", "  ")
    assert store.set_status("missing", "confirmed", "x") is None
    with pytest.raises(ValueError):
        store.set_status("d1", "cleared", "x")

    reopened = Store(db)  # a new process sees the same session
    assert reopened.detection("d1")["status"] == "rejected"
    assert reopened.detection("d2")["status"] == "pending"
    assert reopened.image("img1")["bounds"] == [[13.4, 104.8], [13.6, 105.0]]
    log = reopened.review_log()
    assert [(e["from_status"], e["to_status"], e["analyst"]) for e in log] == [
        ("pending", "confirmed", "analyst-7"), ("confirmed", "rejected", "unspecified")]


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend import app as app_module

    monkeypatch.delenv("MINEMARK_AGL_M", raising=False)
    monkeypatch.delenv("MINEMARK_BASEMAP_URL", raising=False)
    monkeypatch.setattr(detector, "get_model", lambda: None)
    monkeypatch.setattr(detector, "detect_image", lambda path, progress=None: [
        Detection(190, 140, 210, 160, conf=0.9, label="object"),
        Detection(10, 10, 30, 30, conf=0.4, label="object")])
    original = app_module.DATA_DIR
    app_module.configure(tmp_path / "session")
    yield TestClient(app_module.app)
    app_module.configure(original)


def upload_and_wait(client, path, timeout: float = 10.0) -> dict:
    """Upload one image, wait for its background job, and return the finished job."""
    import time

    with path.open("rb") as handle:
        response = client.post("/api/upload", files={"files": (path.name, handle, "image/jpeg")})
    assert response.status_code == 202, response.text
    job_id = response.json()["jobs"][0]["id"]
    deadline = time.monotonic() + timeout
    while True:
        job = next(j for j in client.get("/api/jobs").json()["jobs"] if j["id"] == job_id)
        if job["status"] in ("done", "failed"):
            return job
        assert time.monotonic() < deadline, f"job still {job['status']}"
        time.sleep(0.02)


def _image(client, image_id: str) -> dict:
    return next(i for i in client.get("/api/images").json()["images"] if i["id"] == image_id)


def test_review_workflow_persists_and_exports(client, tmp_path):
    from backend import app as app_module

    jpeg = _gps_jpeg(tmp_path / "frame.jpg", xmp={
        "RelativeAltitude": "+40.00", "GimbalYawDegree": "90.00", "GimbalPitchDegree": "-90.00"})
    job = upload_and_wait(client, jpeg)
    assert job["status"] == "done" and job["error"] is None
    image = _image(client, job["id"])
    assert image["geo"]["quality"] == "approximate" and len(image["sha256"]) == 64

    dets = client.get("/api/detections").json()["detections"]
    centre = next(d for d in dets if d["conf"] == 0.9)
    assert math.isclose(centre["lat"], 13.5, abs_tol=1e-9)  # image-centre detection = GPS fix
    assert client.post(f"/api/detections/{centre['id']}/status/confirmed",
                       params={"analyst": "analyst-7"}).status_code == 200

    app_module.configure(app_module.DATA_DIR)  # simulate a server restart
    features = client.get("/api/export/geojson").json()["features"]
    assert [f["properties"]["id"] for f in features] == [centre["id"]]
    assert features[0]["properties"]["reviewed_by"] == "analyst-7"
    assert len(client.get("/api/audit").json()["review_log"]) == 1

    report = client.get("/api/export/report", params={"analyst": "<b>x</b>"}).text
    assert "analyst-7" in report and "<b>x</b>" not in report and "SURVEY-ASSIST OUTPUT ONLY" in report

    # A frame heading east is turned north-up for the map: 400x300 becomes 300x400.
    from PIL import Image
    preview = client.get(f"/api/image/{image['id']}/preview")
    assert preview.headers["content-type"] == "image/png"
    import io
    assert Image.open(io.BytesIO(preview.content)).size == (300, 400)


def test_unverified_positions_are_labelled_in_exports(client, tmp_path):
    jpeg = _gps_jpeg(tmp_path / "plain.jpg", gps_alt_m=1500)
    upload_and_wait(client, jpeg)
    det = client.get("/api/detections").json()["detections"][0]
    client.post(f"/api/detections/{det['id']}/status/confirmed")
    feature = client.get("/api/export/geojson").json()["features"][0]
    assert feature["properties"]["position_quality"] == "unverified"
    assert "sea level" in client.get("/api/export/report").text


def test_review_ui_makes_no_external_requests(client):
    import re

    page = client.get("/").text
    assert not re.search(r"""(?:src|href)\s*=\s*["'](?:https?:)?//""", page)
    assert "tile.openstreetmap.org" not in page and "cdnjs" not in page
    assert client.get("/vendor/leaflet/leaflet.js").status_code == 200
    assert client.get("/vendor/leaflet/leaflet.css").status_code == 200
    assert client.get("/api/config").json()["basemap_url"] is None


def test_geotiff_preview_is_decimated_and_masked(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    from backend.imageio import render_preview

    source = tmp_path / "ortho.tif"
    pixels = np.full((4, 600, 400), 200, dtype=np.uint8)
    pixels[3] = 255
    pixels[3, :300, :] = 0  # top half transparent, as in a clipped orthomosaic
    with rasterio.open(source, "w", driver="GTiff", width=400, height=600, count=4,
                       dtype="uint8", crs="EPSG:4326", photometric="RGB", alpha="YES",
                       transform=from_origin(1, 2, 0.0001, 0.0001)) as dst:
        dst.write(pixels)
    preview = render_preview(str(source), max_px=300)
    assert preview.size == (200, 300) and preview.mode == "RGBA"
    assert preview.getpixel((100, 10))[3] == 0 and preview.getpixel((100, 290))[3] == 255


def test_exports_announce_confirmed_candidates_without_a_position():
    from backend.exports import to_kml, to_report_html

    dets = [
        {"id": "a", "label": "ordnance", "conf": 0.9, "status": "confirmed",
         "lon": 104.9, "lat": 13.5, "image": "x.jpg"},
        {"id": "b", "label": "ordnance", "conf": 0.8, "status": "confirmed",
         "lon": None, "lat": None, "image": "nogps.jpg"},
        {"id": "c", "label": "ordnance", "conf": 0.7, "status": "rejected",
         "lon": None, "lat": None, "image": "nogps.jpg"},
        {"id": "d", "label": "ordnance", "conf": 0.6, "status": "unsure",
         "lon": None, "lat": None, "image": "nogps.jpg"},
    ]
    gj = to_geojson(dets)
    assert [f["properties"]["id"] for f in gj["features"]] == ["a"]
    assert [m["id"] for m in gj["properties"]["unlocated_candidates"]] == ["b"]
    assert "b (nogps.jpg)" in gj["properties"]["warning"]
    with_unsure = to_geojson(dets, ("confirmed", "unsure"))["properties"]
    assert [m["id"] for m in with_unsure["unlocated_candidates"]] == ["b", "d"]

    kml = to_kml(dets)
    assert "WARNING: 1 reviewed candidate(s) have no map position" in kml and "b (nogps.jpg)" in kml
    assert "2 of these have no map position" in to_report_html(dets, "m", 2)


def test_exports_without_unlocated_candidates_carry_no_warning():
    dets = [{"id": "a", "label": "o", "conf": 0.9, "status": "confirmed",
             "lon": 104.9, "lat": 13.5, "image": "x.jpg"}]
    props = to_geojson(dets)["properties"]
    assert props["unlocated_candidates"] == [] and "warning" not in props


def test_confirmed_detection_from_an_image_without_gps_is_listed_in_geojson(client, tmp_path):
    from PIL import Image

    path = tmp_path / "nogps.jpg"
    Image.new("RGB", (400, 300), (90, 120, 60)).save(path, format="JPEG")
    upload_and_wait(client, path)
    det = client.get("/api/detections").json()["detections"][0]
    assert det["lat"] is None
    client.post(f"/api/detections/{det['id']}/status/confirmed")
    exported = client.get("/api/export/geojson").json()
    assert exported["features"] == []
    assert [m["id"] for m in exported["properties"]["unlocated_candidates"]] == [det["id"]]
    assert det["id"] in client.get("/api/export/kml").text


def test_model_identity_hashes_the_weights_file(tmp_path, monkeypatch):
    import hashlib

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.safetensors").write_bytes(b"weights-v1")
    monkeypatch.setattr(detector, "MODEL_PATH", str(model_dir))
    monkeypatch.setattr(detector, "_identity", None)
    identity = detector.model_identity()
    assert identity == {"path": str(model_dir), "weights_file": "model.safetensors",
                        "sha256": hashlib.sha256(b"weights-v1").hexdigest()}

    monkeypatch.setattr(detector, "MODEL_PATH", str(tmp_path / "empty"))
    assert detector.model_identity()["sha256"] is None  # re-resolved for a new path


def test_version_1_session_gains_model_checksum_column(tmp_path):
    import sqlite3

    from backend.store import Store

    db = tmp_path / "session.sqlite3"
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE images (id TEXT PRIMARY KEY, file TEXT NOT NULL, sha256 TEXT NOT NULL,
            model TEXT, uploaded_utc TEXT NOT NULL, n_detections INTEGER NOT NULL,
            lat REAL, lon REAL, gsd_m REAL, geo TEXT, bounds TEXT);
        INSERT INTO images VALUES ('old', 'old.jpg', 'ab', 'm', '2026-07-18', 0,
            NULL, NULL, NULL, NULL, NULL);
        PRAGMA user_version = 1;""")
    conn.close()

    store = Store(db)
    assert store.image("old")["model_sha256"] is None
    store.add_image({"id": "new", "file": "new.jpg", "sha256": "cd", "model": "m",
                     "model_sha256": "ef" * 32}, [])
    assert store.image("new")["model_sha256"] == "ef" * 32
    assert Store(db).image("new")["model_sha256"] == "ef" * 32  # reopening is a no-op


def test_exports_name_the_model_checksum(client, tmp_path, monkeypatch):
    sha = "ab" * 32
    monkeypatch.setattr(detector, "model_identity",
                        lambda: {"path": "models/test", "weights_file": "x", "sha256": sha})
    jpeg = _gps_jpeg(tmp_path / "frame.jpg", xmp={"RelativeAltitude": "+40.00"})
    image = _image(client, upload_and_wait(client, jpeg)["id"])
    assert image["model_sha256"] == sha
    det = client.get("/api/detections").json()["detections"][0]
    client.post(f"/api/detections/{det['id']}/status/confirmed")

    gj = client.get("/api/export/geojson").json()
    assert gj["features"][0]["properties"]["model_sha256"] == sha
    assert gj["properties"]["models"] == [{"path": "models/test", "sha256": sha}]
    assert f"model_sha256={sha}" in client.get("/api/export/kml").text
    assert sha in client.get("/api/export/report").text
    assert client.get("/api/config").json()["model_sha256"] == sha


def test_jobs_run_oldest_first_and_restart_requeues_running_ones(tmp_path):
    from backend.store import Store

    db = tmp_path / "session.sqlite3"
    store = Store(db)
    store.add_job("j1", "j1_a.tif", "aa")
    store.add_job("j2", "j2_b.tif", "bb")
    assert store.claim_next_job()["id"] == "j1"
    store.job_progress("j1", 5, 40, 2)
    assert (store.job("j1")["status"], store.job("j1")["tiles_done"]) == ("running", 5)

    restarted = Store(db)  # the server died mid-job: nothing of j1 was stored
    assert restarted.requeue_interrupted_jobs() == 1
    assert (restarted.job("j1")["status"], restarted.job("j1")["tiles_done"]) == ("queued", 0)
    assert restarted.claim_next_job()["id"] == "j1"
    restarted.finish_job("j1", "done")
    assert restarted.claim_next_job()["id"] == "j2"
    restarted.finish_job("j2", "failed", "RuntimeError: boom")
    assert restarted.claim_next_job() is None
    assert [(j["id"], j["status"], j["error"]) for j in restarted.jobs()] == [
        ("j1", "done", None), ("j2", "failed", "RuntimeError: boom")]
    with pytest.raises(ValueError):
        restarted.finish_job("j1", "running")


class _Inputs(dict):
    def to(self, device):
        return self


class _NoBoxesProcessor:
    """Stand-in RT-DETR processor: no preprocessing, and the model never finds anything."""

    def __call__(self, images, return_tensors):
        return _Inputs()

    def post_process_object_detection(self, outputs, target_sizes, threshold):
        import torch

        return [{"boxes": torch.zeros((0, 4)), "scores": torch.zeros(0),
                 "labels": torch.zeros(0)}]


class _CountingModel:
    """Stand-in RT-DETR model that counts the tiles it is given."""

    config = type("Config", (), {"id2label": {0: "object"}})()

    def __init__(self):
        self.calls = 0

    def parameters(self):
        import torch

        yield torch.zeros(1)

    def __call__(self, **inputs):
        self.calls += 1


def test_tiles_without_image_data_are_not_sent_to_the_model(tmp_path, monkeypatch):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    width, height = 3000, 1000  # 4 x 1 tiles at 1024 px with 128 px overlap
    pixels = np.full((4, height, width), 120, dtype=np.uint8)
    pixels[3] = 0
    pixels[3, :, :800] = 255  # only the first tile (x 0-1023; the next starts at 896)
    source = tmp_path / "ortho.tif"
    with rasterio.open(source, "w", driver="GTiff", width=width, height=height, count=4,
                       dtype="uint8", crs="EPSG:32648", photometric="RGB", alpha="YES",
                       transform=from_origin(500000, 1500000, 0.05, 0.05)) as dst:
        dst.write(pixels)

    import torch

    model = _CountingModel()
    monkeypatch.setattr(detector, "get_model", lambda: (_NoBoxesProcessor(), model, torch))
    reports = []
    detector.detect_image(str(source), progress=lambda *p: reports.append(p))
    assert model.calls == 1
    assert reports == [(1, 4, 0), (2, 4, 1), (3, 4, 2), (4, 4, 3)]


def test_failed_detection_is_reported_on_the_job_and_stores_nothing(client, tmp_path,
                                                                     monkeypatch):
    def broken(path, progress=None):
        raise RuntimeError("GeoTIFF support requires the optional dependency")

    monkeypatch.setattr(detector, "detect_image", broken)
    job = upload_and_wait(client, _gps_jpeg(tmp_path / "frame.jpg"))
    assert job["status"] == "failed"
    assert job["error"] == "RuntimeError: GeoTIFF support requires the optional dependency"
    assert client.get("/api/images").json()["images"] == []


def test_unsupported_file_in_a_batch_rejects_the_whole_batch_before_saving(client, tmp_path):
    from backend import app as app_module

    jpeg = _gps_jpeg(tmp_path / "frame.jpg")
    with jpeg.open("rb") as handle:
        response = client.post("/api/upload", files=[
            ("files", ("frame.jpg", handle, "image/jpeg")),
            ("files", ("notes.txt", b"not imagery", "text/plain"))])
    assert response.status_code == 415
    assert list(app_module.IMG_DIR.iterdir()) == [] and client.get("/api/jobs").json()["jobs"] == []
