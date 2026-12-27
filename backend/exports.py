"""Exports: GeoJSON, KML, and an HTML survey-assist report."""
from __future__ import annotations

import datetime as _dt
import json
from xml.sax.saxutils import escape

from jinja2 import Template

from . import __version__
from .detector import MAIN, SECOND

DISCLAIMER = (
    "SURVEY-ASSIST OUTPUT ONLY. This map marks AI-flagged, human-reviewed candidate surface "
    "objects. It is NOT a clearance document, does NOT indicate that unmarked areas are safe, "
    "and must only be used by accredited mine action operators as an input to IMAS-compliant "
    "survey. Detects surface-laid objects only; buried hazards are not represented."
)


DETECTOR_NAMES = {MAIN: "main detector", SECOND: "second detector (experimental)"}


def found_by(d: dict) -> list[dict]:
    """What each detector that proposed this candidate said; the first supplied its box.

    Candidates stored before the second detector existed came from the main one.
    """
    return (d.get("extra") or {}).get("found_by") or [
        {"detector": MAIN, "label": d["label"], "conf": d["conf"]}]


def second_detector_note(images: list[dict] | None) -> str:
    """What a reader must know when the second detector ran on any image, else ''."""
    missed = [i["file"] for i in images or [] if not i.get("second_model")]
    covered = len(images or []) - len(missed)
    if not covered:
        return ""
    where = f" (not on {', '.join(missed)})" if missed else ""
    return (f"A second, experimental detector ran on {covered} of {len(images)} image(s){where}. Its "
            "results have not been confirmed on imagery from an independent source, and the "
            "confidence values of the two detectors are not comparable.")


def _source(d: dict, by_id: dict[str, dict]) -> list[dict]:
    """``found_by`` for export: each detector named in words, with its model's checksum."""
    image = by_id.get(d.get("image_id"), {})
    column = {MAIN: "model_sha256", SECOND: "second_model_sha256"}
    return [{"detector": DETECTOR_NAMES[e["detector"]], "label": e["label"],
             "confidence": round(e["conf"], 3), "model_sha256": image.get(column[e["detector"]])}
            for e in found_by(d)]


def _source_text(d: dict, by_id: dict[str, dict], checksums: bool = False) -> str:
    text = "; ".join(
        f"{s['detector']}: {s['label']} {s['confidence']:.2f}"
        + (f" (model SHA-256 {s['model_sha256'] or 'unknown'})" if checksums else "")
        for s in _source(d, by_id))
    # Silence from a detector that never ran must not read as "it found nothing here".
    ran = by_id.get(d.get("image_id"), {}).get("second_model")
    if not ran and any(i.get("second_model") for i in by_id.values()):
        text += "; second detector (experimental) was not run on this image"
    return text


def unlocated(detections: list[dict], statuses=("confirmed",),
              images: list[dict] | None = None) -> list[dict]:
    """Exported-status candidates with no map position, which cannot be map features.

    They come from imagery without GPS or a CRS. A reviewed hazard must never drop out
    of an export unannounced, so every export lists them.
    """
    by_id = {i["id"]: i for i in images or []}
    return [{"id": d["id"], "label": d["label"], "status": d["status"],
             "source_image": d.get("image", ""), "found_by": _source(d, by_id),
             "found_by_text": _source_text(d, by_id)}
            for d in detections if d["status"] in statuses and d.get("lon") is None]


def _unlocated_warning(missing: list[dict]) -> str:
    return (f"{len(missing)} reviewed candidate(s) have no map position and are not included "
            "as map features: " + ", ".join(f"{m['id']} ({m['source_image']})"
                                                     f" [{m['found_by_text']}]" for m in missing)
            + ". Locate them from their source images.")


def models_used(images: list[dict] | None) -> list[dict]:
    """Each distinct model (path + weights SHA-256) that produced the session's detections."""
    seen: dict[tuple, dict] = {}
    for i in images or []:
        key = (i.get("model"), i.get("model_sha256"), MAIN)
        seen.setdefault(key, {"path": key[0], "sha256": key[1]})
    for i in images or []:
        if i.get("second_model"):
            key = (i["second_model"], i.get("second_model_sha256"), SECOND)
            seen.setdefault(key, {"path": key[0], "sha256": key[1],
                                  "role": DETECTOR_NAMES[SECOND]})
    return list(seen.values())


def to_geojson(detections: list[dict], statuses=("confirmed",),
               images: list[dict] | None = None) -> dict:
    by_id = {i["id"]: i for i in images or []}
    feats = []
    for d in detections:
        if d["status"] not in statuses or d.get("lon") is None:
            continue
        feats.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [d["lon"], d["lat"]]},
            "properties": {
                "id": d["id"], "label": d["label"], "confidence": round(d["conf"], 3),
                "status": d["status"], "source_image": d.get("image", ""),
                "position_quality": d.get("position_quality"),
                "size_m": (d.get("extra") or {}).get("size_m"),
                "model_sha256": _source(d, by_id)[0]["model_sha256"],  # the box's own model
                "found_by": _source(d, by_id), "found_by_text": _source_text(d, by_id),
                "reviewed_by": d.get("reviewed_by"), "reviewed_utc": d.get("reviewed_utc"),
            },
        })
    missing = unlocated(detections, statuses, images)
    properties = {"generator": f"Survey Signal v{__version__}", "disclaimer": DISCLAIMER,
                  "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                  "models": models_used(images), "unlocated_candidates": missing,
                  "images": [{"source_image": i["file"], "model_sha256": i.get("model_sha256"),
                              "second_detector_ran": bool(i.get("second_model")),
                              "second_model_sha256": i.get("second_model_sha256")}
                             for i in images or []]}
    if note := second_detector_note(images):
        properties["second_detector_note"] = note
    if missing:
        properties["warning"] = _unlocated_warning(missing)
    return {"type": "FeatureCollection", "features": feats, "properties": properties}


def to_kml(detections: list[dict], statuses=("confirmed",),
           images: list[dict] | None = None) -> str:
    by_id = {i["id"]: i for i in images or []}
    placemarks = []
    for d in detections:
        if d["status"] not in statuses or d.get("lon") is None:
            continue
        placemarks.append(
            f"<Placemark><name>{escape(d['label'])} ({d['conf']:.2f})</name>"
            f"<description>id={escape(d['id'])} status={d['status']} "
            f"position={escape(d.get('position_quality') or 'unknown')} "
            f"image={escape(d.get('image', ''))} "
            f"model_sha256={_source(d, by_id)[0]['model_sha256'] or 'unknown'} "
            f"found_by={escape(_source_text(d, by_id, checksums=True))}</description>"
            f"<Point><coordinates>{d['lon']},{d['lat']},0</coordinates></Point></Placemark>"
        )
    missing = unlocated(detections, statuses, images)
    description = DISCLAIMER + (" WARNING: " + _unlocated_warning(missing) if missing else "")
    if models := models_used(images):
        description += " Models: " + "; ".join(
            f"{m['path']} (SHA-256 {m['sha256'] or 'unknown'})"
            + (f", {m['role']}" if "role" in m else "") for m in models) + "."
    if note := second_detector_note(images):
        description += " " + note

    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
        f"<name>Survey Signal hazard candidates</name><description>{escape(description)}</description>"
        + "".join(placemarks) + "</Document></kml>"
    )


_REPORT = Template("""<!doctype html><html><head><meta charset="utf-8">
<title>Survey Signal survey-assist report</title>
<style>body{font-family:system-ui;margin:2rem;max-width:52rem}
.warn{background:#fff3cd;border:2px solid #d9a400;padding:1rem;border-radius:8px}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:.4rem .6rem;text-align:left}
</style></head><body>
<h1>Survey Signal survey-assist report</h1>
<p class="warn"><strong>⚠ {{ disclaimer }}</strong></p>
<table>
<tr><th>Generated (UTC)</th><td>{{ generated }}</td></tr>
<tr><th>Analyst</th><td>{{ analyst }}</td></tr>
<tr><th>Model</th><td>{% for m in models %}{{ m.path }}{% if m.role %} — {{ m.role }}{% endif %}<br>SHA-256 <code>{{ m.sha256 or "not recorded" }}</code><br>
{% else %}{{ model }} (no images processed){% endfor %}</td></tr>
<tr><th>Images processed</th><td>{{ n_images }}</td></tr>
<tr><th>Candidates flagged</th><td>{{ n_total }}</td></tr>
<tr><th>Confirmed / Rejected / Unsure / Pending</th><td>{{ n_confirmed }} / {{ n_rejected }} / {{ n_unsure }} / {{ n_pending }}</td></tr>
</table>
{% if second_note %}<p class="warn">⚠ {{ second_note }}</p>{% endif %}
<h2>Confirmed &amp; unsure candidates</h2>
{% if n_unlocated %}<p class="warn">⚠ {{ n_unlocated }} of these have no map position (Lat/Lon "—")
and are not features in the GeoJSON or KML exports. Locate them from their source images.</p>{% endif %}
<table><tr><th>ID</th><th>Label</th><th>Conf</th><th>Status</th><th>Lat</th><th>Lon</th>
<th>Position</th><th>Found by</th><th>Reviewed by</th><th>Reviewed (UTC)</th><th>Image</th></tr>
{% for d in rows %}<tr><td>{{ d.id }}</td><td>{{ d.label }}</td><td>{{ "%.2f"|format(d.conf) }}</td>
<td>{{ d.status }}</td><td>{{ "%.6f"|format(d.lat) if d.lat is not none else "—" }}</td>
<td>{{ "%.6f"|format(d.lon) if d.lon is not none else "—" }}</td>
<td>{{ d.position_quality or "—" }}</td><td>{{ source_text(d) }}</td><td>{{ d.reviewed_by or "—" }}</td>
<td>{{ d.reviewed_utc or "—" }}</td><td>{{ d.image }}</td></tr>{% endfor %}
</table>
<h2>Imagery and georeferencing</h2>
<p>Position quality: <em>georeferenced</em> = GeoTIFF transform; <em>approximate</em> = camera
footprint from flight data that was measured or confirmed by the operator (metres-level); <em>unverified</em> = one or more footprint
inputs were assumed, the camera was well off straight down, or a GeoTIFF's coordinates do not fit its coordinate system, as listed below. Verify unverified positions against the source image.</p>
<table><tr><th>Image</th><th>SHA-256</th><th>Detectors run</th><th>Position quality</th><th>Georeferencing notes</th></tr>
{% for i in images %}<tr><td>{{ i.file }}</td><td><code>{{ i.sha256[:16] }}…</code></td>
<td>main <code>{{ (i.model_sha256 or "not recorded")[:12] }}</code>
{%- if i.second_model %}<br>second (experimental) <code>{{ (i.second_model_sha256 or "not recorded")[:12] }}</code>
{%- elif second_note %}<br>second: not run{% endif %}</td>
<td>{{ i.geo.quality if i.geo else "no position" }}</td>
<td>{% if i.geo %}{% for w in i.geo.warnings %}⚠ {{ w }}<br>{% endfor %}
{% if i.geo.method == "exif_footprint" %}height {{ i.geo.altitude_agl_m }} m ({{ i.geo.altitude_source }});
heading {{ i.geo.yaw_deg }}° ({{ i.geo.yaw_source }});
{%- if i.geo.pitch_deg is defined %} camera pitch {{ i.geo.pitch_deg }}° (-90 is straight down);{% endif %} scale from {{ i.geo.gsd_source }}{% else %}GeoTIFF affine transform{% endif %}
{% else %}No GPS or CRS: detections from this image are not exported.{% endif %}</td></tr>{% endfor %}
</table></body></html>""", autoescape=True)


def to_report_html(detections: list[dict], model_name: str, n_images: int,
                   analyst: str = "unspecified", images: list[dict] | None = None) -> str:
    def by(status: str) -> list[dict]:
        return [d for d in detections if d["status"] == status]

    by_id = {i["id"]: i for i in images or []}
    rows = [d for d in detections if d["status"] in ("confirmed", "unsure")]
    return _REPORT.render(
        disclaimer=DISCLAIMER,
        generated=_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        analyst=analyst, model=model_name, n_images=n_images, n_total=len(detections),
        n_confirmed=len(by("confirmed")), n_rejected=len(by("rejected")),
        n_unsure=len(by("unsure")), n_pending=len(by("pending")), rows=rows,
        n_unlocated=len(unlocated(detections, ("confirmed", "unsure"))),
        images=images or [], models=models_used(images), second_note=second_detector_note(images),
        source_text=lambda d: _source_text(d, by_id),
    )


def dumps(obj) -> str:
    return json.dumps(obj, indent=2)
