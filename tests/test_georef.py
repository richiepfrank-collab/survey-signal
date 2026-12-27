"""Photo positions: camera tags, tilt, roll, and what counts as measured."""
import json
import math
import sqlite3

import numpy as np
import piexif
import pytest
from PIL import Image
from test_pipeline import _gps_jpeg, _image, client, upload_and_wait  # noqa: F401

from backend.georef import EARTH_RADIUS_M, ImageGeo, extract_geo, footprint_bounds
from backend.imageio import render_preview

LEVEL = {"RelativeAltitude": "+40.00", "GimbalYawDegree": "+30.00", "GimbalPitchDegree": "-90.00"}


@pytest.fixture(autouse=True)
def _flight_settings(monkeypatch):
    monkeypatch.delenv("MINEMARK_AGL_M", raising=False)
    monkeypatch.setenv("MINEMARK_LEVEL_GROUND", "1")


def _east_north(geo: ImageGeo, px: float, py: float) -> tuple[float, float]:
    lon, lat = geo.pixel_to_lonlat(px, py)
    per_degree = math.pi * EARTH_RADIUS_M / 180
    return ((lon - geo.lon) * per_degree * math.cos(math.radians(geo.lat)),
            (lat - geo.lat) * per_degree)


def _ray_trace(geo: ImageGeo, px, py, yaw, pitch, roll) -> tuple[float, float]:
    """Where the pixel's ray meets the ground, from the full yaw-pitch-roll rotation."""
    y, p, r = (math.radians(v) for v in (yaw, pitch, roll))
    turn = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    nod = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    lean = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    # Camera axes: x along the view, y to the image's right, z down the image.
    ray = np.array([geo.altitude_m / geo.gsd_m, px - geo.width_px / 2, py - geo.height_px / 2])
    north, east, down = turn @ nod @ lean @ ray
    return east / down * geo.altitude_m, north / down * geo.altitude_m


@pytest.mark.parametrize("prefix", ["drone-dji", "drone"])  # DJI, Autel
def test_flight_tags_are_read_from_dji_and_autel(tmp_path, prefix):
    geo = extract_geo(str(_gps_jpeg(tmp_path / "a.jpg", gps_alt_m=513, xmp=LEVEL, prefix=prefix)))
    assert (geo.altitude_m, geo.yaw_deg, geo.quality) == (40, 30, "approximate")


@pytest.mark.parametrize(("yaw", "pitch", "roll"), [
    (30, -90, 0), (30, -80, 0), (-120, -97, 0), (200, -50, 0),
    (30, -84, 3), (30, -90, 177), (30, -85, -90), (-90.2, -90, 180), (-1.3, -89.9, 180), (50, -80, 180), (50, -80, -180)])
def test_positions_match_a_full_ray_trace(tmp_path, yaw, pitch, roll):
    geo = extract_geo(str(_gps_jpeg(tmp_path / "a.jpg", xmp={
        "RelativeAltitude": "40", "GimbalYawDegree": yaw, "GimbalPitchDegree": pitch,
        "GimbalRollDegree": roll})))
    for px, py in ((200, 150), (0, 0), (390, 20), (120, 290)):
        assert _east_north(geo, px, py) == pytest.approx(
            _ray_trace(geo, px, py, yaw, pitch, roll), abs=1e-3), (px, py)


def test_half_turn_roll_from_a_mapping_flight_is_not_mirrored(tmp_path):
    # Two consecutive frames of one real Mavic 3E flight line, one tagged each way. Matching the
    # ground between them shows that both images have their top edge to the east.
    plain, rolled = (extract_geo(str(_gps_jpeg(tmp_path / f"{yaw}.jpg", xmp={
        "RelativeAltitude": "40", "GimbalYawDegree": yaw, "GimbalPitchDegree": "-90.00",
        "GimbalRollDegree": roll}))) for yaw, roll in (("+89.80", "+0.00"), ("-90.20", "+180.00")))
    assert rolled.yaw_deg == pytest.approx(89.8) and rolled.quality == "approximate"
    assert rolled.pixel_to_lonlat(10, 20) == pytest.approx(plain.pixel_to_lonlat(10, 20), abs=1e-9)


def test_small_tilt_moves_the_centre_and_stretches_sizes(tmp_path):
    geo = extract_geo(str(_gps_jpeg(tmp_path / "a.jpg", xmp={**LEVEL, "GimbalYawDegree": "0",
                                                             "GimbalPitchDegree": "-81"})))
    assert geo.quality == "approximate"
    assert _east_north(geo, 200, 150) == pytest.approx((0, 40 * math.tan(math.radians(9))), abs=1e-3)
    near, far = geo.size_m(200, 280, 204, 284), geo.size_m(200, 10, 204, 14)
    assert near < 4 * geo.gsd_m < far


def test_height_above_take_off_is_flagged_until_the_ground_is_confirmed_level(tmp_path, monkeypatch):
    path = str(_gps_jpeg(tmp_path / "a.jpg", xmp=LEVEL))
    monkeypatch.delenv("MINEMARK_LEVEL_GROUND")
    geo = extract_geo(path)
    assert geo.quality == "unverified" and len(geo.warnings) == 1
    assert "take-off point" in geo.warnings[0] and geo.size_m(0, 0, 9, 9) is None
    assert geo.altitude_source == "xmp_relative_altitude"
    monkeypatch.setenv("MINEMARK_AGL_M", "25")
    assert extract_geo(path).quality == "approximate" and extract_geo(path).altitude_m == 25
    monkeypatch.delenv("MINEMARK_AGL_M")
    monkeypatch.setenv("MINEMARK_LEVEL_GROUND", "yes")
    with pytest.raises(RuntimeError, match="MINEMARK_LEVEL_GROUND"):
        extract_geo(path)


@pytest.mark.parametrize(("change", "says"), [
    ({"GimbalPitchDegree": None}, "tilt is unknown"),
    ({"GimbalRollDegree": "-90.00"}, "has not been checked"),
    ({"GimbalYawDegree": None, "FlightYawDegree": "30", "GimbalRollDegree": "180"},
     "has not been checked"),
    ({"GimbalPitchDegree": "-60.00"}, "tilted 30"),
])
def test_unproven_camera_angles_are_flagged(tmp_path, change, says):
    tags = {k: v for k, v in {**LEVEL, **change}.items() if v is not None}
    geo = extract_geo(str(_gps_jpeg(tmp_path / "a.jpg", xmp=tags)))
    assert geo.quality == "unverified" and any(says in w for w in geo.warnings)


@pytest.mark.parametrize(("tag", "value"), [
    ("PixelXDimension", 800), ("DigitalZoomRatio", (2, 1))])
def test_cropped_or_zoomed_photos_are_flagged_and_have_no_size(tmp_path, tag, value):
    path = _gps_jpeg(tmp_path / "a.jpg", xmp=LEVEL)
    exif = piexif.load(str(path))
    exif["Exif"].update({piexif.ExifIFD.PixelXDimension: 400, piexif.ExifIFD.PixelYDimension: 300,
                         piexif.ExifIFD.DigitalZoomRatio: (0, 0)})  # what DJI writes, unzoomed
    piexif.insert(piexif.dump(exif), str(path))
    assert extract_geo(str(path)).quality == "approximate"
    exif["Exif"][getattr(piexif.ExifIFD, tag)] = value
    piexif.insert(piexif.dump(exif), str(path))
    geo = extract_geo(str(path))
    assert geo.quality == "unverified" and "original photo" in geo.warnings[0]
    assert geo.size_m(0, 0, 9, 9) is None


@pytest.mark.parametrize(("yaw", "pitch", "roll"), [
    (0, -90, 0), (90, -90, 0), (30, -81, 0), (-150, -65, 0), (-90, -84, 180)])
def test_the_photo_on_the_map_lines_up_with_its_markers(tmp_path, yaw, pitch, roll):
    path = _gps_jpeg(tmp_path / "a.jpg", xmp={
        "RelativeAltitude": "40", "GimbalYawDegree": yaw, "GimbalPitchDegree": pitch,
        "GimbalRollDegree": roll})
    geo = extract_geo(str(path))
    (south, west), (north, east) = footprint_bounds(geo)
    for px, py in ((60, 50), (340, 60), (200, 150), (320, 250)):
        picture = np.zeros((300, 400, 3), np.uint8)
        picture[py - 4:py + 5, px - 4:px + 5] = (255, 0, 0)
        Image.fromarray(picture).save(tmp_path / "dot.png")
        drawn = np.array(render_preview(str(tmp_path / "dot.png"), outline=geo.outline()))
        ys, xs = np.nonzero((drawn[..., 0] > 100) & (drawn[..., 3] > 0))
        lon, lat = geo.pixel_to_lonlat(px + 0.5, py + 0.5)
        height, width = drawn.shape[:2]
        assert xs.mean() + 0.5 == pytest.approx((lon - west) / (east - west) * width, abs=1.0)
        assert ys.mean() + 0.5 == pytest.approx((north - lat) / (north - south) * height, abs=1.0)
        assert max(width, height) < 3000


def test_height_settings_are_those_in_force_at_upload(client, tmp_path, monkeypatch):  # noqa: F811
    from backend import app as app_module

    monkeypatch.delenv("MINEMARK_LEVEL_GROUND")
    path = _gps_jpeg(tmp_path / "slope.jpg", xmp=LEVEL)
    with monkeypatch.context() as held:  # the server stops before the photo is processed
        held.setattr(app_module, "_start_worker", lambda: None)
        with path.open("rb") as handle:
            job = client.post("/api/upload", files={"files": ("slope.jpg", handle)}).json()["jobs"][0]
    monkeypatch.setenv("MINEMARK_LEVEL_GROUND", "1")  # for the next site
    level = upload_and_wait(client, path)
    assert _image(client, job["id"])["geo"]["quality"] == "unverified"
    assert _image(client, level["id"])["geo"]["quality"] == "approximate"


def test_the_report_states_the_camera_pitch(client, tmp_path):  # noqa: F811
    path = _gps_jpeg(tmp_path / "a.jpg", xmp={**LEVEL, "GimbalPitchDegree": "-84.50"})
    upload_and_wait(client, path)
    assert "camera pitch -84.5°" in client.get("/api/export/report").text


def test_candidates_near_the_horizon_get_no_position_and_are_reported(client, tmp_path):  # noqa: F811
    path = _gps_jpeg(tmp_path / "far.jpg", xmp={**LEVEL, "GimbalPitchDegree": "-20.00"})
    geo = extract_geo(str(path))
    assert geo.pixel_to_lonlat(200, 0) is None and footprint_bounds(geo) is None
    assert geo.pixel_to_lonlat(200, 300) is not None
    image = _image(client, upload_and_wait(client, path)["id"])
    assert image["bounds"] is None
    top = next(d for d in client.get("/api/detections").json()["detections"] if d["y1"] == 10)
    assert top["lat"] is None and top["extra"]["size_m"] is None
    client.post(f"/api/detections/{top['id']}/status/confirmed")
    exported = client.get("/api/export/geojson").json()
    assert not exported["features"]
    assert exported["properties"]["unlocated_candidates"][0]["id"] == top["id"]
    assert "no map position" in client.get("/api/export/kml").text


@pytest.mark.parametrize("version", [3, 4])
def test_positions_from_an_older_session_are_marked_unverified(tmp_path, version):
    from backend.store import Store

    db = tmp_path / "session.sqlite3"
    store = Store(db)
    for name, method, quality in (("photo", "exif_footprint", "approximate"),
                                  ("ortho", "geotiff_transform", "georeferenced")):
        store.add_image({"id": name, "file": name, "sha256": "ab", "geo": {
            "method": method, "quality": quality, "warnings": [], "scale_measured": True}},
            [{"id": f"d-{name}", "image_id": name, "image": name, "x1": 0, "y1": 0, "x2": 1, "y2": 1,
              "conf": 0.5, "label": "x", "lon": 1.0, "lat": 2.0, "position_quality": quality,
              "extra": {"size_m": 0.12, "found_by": ["main"]}}])
    conn = sqlite3.connect(db)
    conn.execute("ALTER TABLE jobs DROP COLUMN settings")
    if version == 3:
        conn.execute("ALTER TABLE images DROP COLUMN second_model")
        conn.execute("ALTER TABLE images DROP COLUMN second_model_sha256")
    conn.execute("INSERT INTO jobs (id, file, sha256, status, created_utc, updated_utc) "
                 "VALUES ('j', 'a.jpg', 'ab', 'queued', '', '')")
    conn.execute(f"PRAGMA user_version = {version}")
    conn.commit()
    conn.close()

    for _ in range(2):  # opening it again changes nothing more
        store = Store(db)
        assert store.job("j")["settings"] == {}  # a photo left in the queue: height unconfirmed
        photo, ortho = store.image("photo")["geo"], store.image("ortho")["geo"]
        assert photo["quality"] == "unverified" and len(photo["warnings"]) == 1
        assert "older version" in photo["warnings"][0] and photo["scale_measured"] is False
        assert ortho["quality"] == "georeferenced" and ortho["warnings"] == []
        rows = {r[0]: r[1:] for r in sqlite3.connect(db).execute(
            "SELECT id, position_quality, lon, extra FROM detections")}
        assert rows["d-photo"][:2] == ("unverified", 1.0)  # the reviewed position is kept
        assert json.loads(rows["d-photo"][2]) == {"size_m": None, "found_by": ["main"]}
        assert rows["d-ortho"][0] == "georeferenced"
        assert json.loads(rows["d-ortho"][2])["size_m"] == 0.12
