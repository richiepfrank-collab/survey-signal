"""SQLite-backed session store: imagery, detections, ingest jobs, and an append-only review log.

One file per session directory. Review decisions are written before the API
responds, so a restart or crash loses nothing, and every status change is kept
in ``review_log`` with who made it and when.
"""
from __future__ import annotations

import datetime as _dt
import json
import sqlite3
from contextlib import closing
from pathlib import Path

SCHEMA_VERSION = 6
STATUSES = ("pending", "confirmed", "rejected", "unsure")
JOB_STATUSES = ("queued", "running", "done", "failed")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id TEXT PRIMARY KEY,
    file TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    model TEXT,
    model_sha256 TEXT,  -- SHA-256 of the model weights that produced the detections
    second_model TEXT,  -- experimental second detector; NULL when it was off
    second_model_sha256 TEXT,
    uploaded_utc TEXT NOT NULL,
    n_detections INTEGER NOT NULL,
    lat REAL, lon REAL, gsd_m REAL,
    geo TEXT,       -- JSON: georeferencing method, input sources, warnings
    bounds TEXT     -- JSON: [[south, west], [north, east]]
);
CREATE TABLE IF NOT EXISTS detections (
    id TEXT PRIMARY KEY,
    image_id TEXT NOT NULL REFERENCES images(id),
    image TEXT NOT NULL,
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
    conf REAL NOT NULL,
    label TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    lon REAL, lat REAL,
    position_quality TEXT,
    reviewed_by TEXT,
    reviewed_utc TEXT,
    extra TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS review_log (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    detection_id TEXT NOT NULL REFERENCES detections(id),
    from_status TEXT NOT NULL,
    to_status TEXT NOT NULL,
    analyst TEXT NOT NULL,
    at_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS detections_image ON detections(image_id);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,      -- becomes the image id when the job finishes
    file TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    status TEXT NOT NULL,     -- queued, running, done, failed
    tiles_total INTEGER,
    tiles_done INTEGER NOT NULL DEFAULT 0,
    tiles_skipped INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL,
    settings TEXT NOT NULL DEFAULT '{}'  -- JSON: the operator's height settings at upload
);
"""

_DETECTION_COLUMNS = ("id", "image_id", "image", "x1", "y1", "x2", "y2", "conf", "label",
                      "status", "lon", "lat", "position_quality", "extra")


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


_OLD_POSITION_WARNING = (
    "Positioned by an older version of Survey Signal, which could put markers metres off, or on "
    "the wrong side of the photo. Check them against the photo, or process it again in a new session.")


def _flag_old_photo_positions(conn: sqlite3.Connection) -> None:
    """Mark photo positions from before schema 6 as unverified, and their sizes as unknown.

    That code ignored lens bend and, before schema 5, camera tilt and roll. The stored
    positions are kept, because reviewers have seen them, but nothing may call them measured.
    """
    for row in conn.execute("SELECT id, geo FROM images WHERE geo IS NOT NULL").fetchall():
        geo = json.loads(row["geo"])
        if not geo or geo.get("method") != "exif_footprint":
            continue
        if not any(w.startswith("Positioned by an older version") for w in geo.get("warnings", [])):
            geo["warnings"] = [_OLD_POSITION_WARNING, *geo.get("warnings", [])]
        geo.update(quality="unverified", scale_measured=False)
        conn.execute("UPDATE images SET geo = ? WHERE id = ?", (json.dumps(geo), row["id"]))
        for d in conn.execute("SELECT id, extra FROM detections WHERE image_id = ?",
                              (row["id"],)).fetchall():
            extra = {**json.loads(d["extra"]), "size_m": None}
            conn.execute("UPDATE detections SET position_quality = "
                         "CASE WHEN lon IS NULL THEN position_quality ELSE 'unverified' END, "
                         "extra = ? WHERE id = ?", (json.dumps(extra), d["id"]))


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            # One transaction, so an interrupted upgrade leaves the session as it was.
            conn.execute("BEGIN IMMEDIATE")
            found = conn.execute("PRAGMA user_version").fetchone()[0]
            if found > SCHEMA_VERSION:
                raise RuntimeError(
                    f"{self.path} was written by a newer Survey Signal (schema {found})."
                )
            if found == 1:  # v1 sessions predate model checksums; their images keep NULL
                conn.execute("ALTER TABLE images ADD COLUMN model_sha256 TEXT")
            if 1 <= found <= 3:  # sessions from before the second detector: it was off
                conn.execute("ALTER TABLE images ADD COLUMN second_model TEXT")
                conn.execute("ALTER TABLE images ADD COLUMN second_model_sha256 TEXT")
            if 1 <= found <= 5:
                _flag_old_photo_positions(conn)
            for statement in _SCHEMA.split(";\n"):  # executescript would commit first
                conn.execute(statement)
            if "settings" not in {c["name"] for c in conn.execute("PRAGMA table_info(jobs)")}:
                conn.execute("ALTER TABLE jobs ADD COLUMN settings TEXT NOT NULL DEFAULT '{}'")
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    # --- writes --------------------------------------------------------------
    def add_image(self, image: dict, detections: list[dict]) -> dict:
        """Record one processed image and its proposals in a single transaction."""
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO images (id, file, sha256, model, model_sha256, second_model, "
                "second_model_sha256, uploaded_utc, n_detections, lat, lon, gsd_m, geo, bounds) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (image["id"], image["file"], image["sha256"], image.get("model"),
                 image.get("model_sha256"), image.get("second_model"),
                 image.get("second_model_sha256"), _now(),
                 len(detections), image.get("lat"), image.get("lon"), image.get("gsd_m"),
                 json.dumps(image.get("geo")), json.dumps(image.get("bounds"))),
            )
            conn.executemany(
                f"INSERT INTO detections ({', '.join(_DETECTION_COLUMNS)}) "
                f"VALUES ({', '.join('?' * len(_DETECTION_COLUMNS))})",
                [tuple(json.dumps(d.get("extra") or {}) if c == "extra"
                       else d.get(c, "pending") if c == "status" else d.get(c)
                       for c in _DETECTION_COLUMNS) for d in detections],
            )
        return self.image(image["id"])

    def set_status(self, detection_id: str, status: str, analyst: str) -> dict | None:
        """Change a review decision and append it to the audit log."""
        if status not in STATUSES:
            raise ValueError(f"bad status: {status}")
        analyst = (analyst or "").strip() or "unspecified"
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT status FROM detections WHERE id = ?",
                               (detection_id,)).fetchone()
            if row is None:
                return None
            now = _now()
            conn.execute(
                "UPDATE detections SET status = ?, reviewed_by = ?, reviewed_utc = ? WHERE id = ?",
                (status, analyst, now, detection_id),
            )
            conn.execute(
                "INSERT INTO review_log (detection_id, from_status, to_status, analyst, at_utc) "
                "VALUES (?, ?, ?, ?, ?)", (detection_id, row["status"], status, analyst, now),
            )
        return self.detection(detection_id)

    # --- ingest jobs ---------------------------------------------------------
    def add_job(self, job_id: str, file: str, sha256: str,
                settings: dict[str, str] | None = None) -> dict:
        now = _now()
        with closing(self._connect()) as conn, conn:
            conn.execute("INSERT INTO jobs (id, file, sha256, status, created_utc, updated_utc, "
                         "settings) VALUES (?, ?, ?, 'queued', ?, ?, ?)",
                         (job_id, file, sha256, now, now, json.dumps(settings or {})))
        return self.job(job_id)

    def claim_next_job(self) -> dict | None:
        """Mark the oldest queued job running and return it, or None if the queue is empty."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT id FROM jobs WHERE status = 'queued' "
                               "ORDER BY created_utc, rowid LIMIT 1").fetchone()
            if row is None:
                return None
            conn.execute("UPDATE jobs SET status = 'running', updated_utc = ? WHERE id = ?",
                         (_now(), row["id"]))
        return self.job(row["id"])

    def job_progress(self, job_id: str, done: int, total: int, skipped: int) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("UPDATE jobs SET tiles_done = ?, tiles_total = ?, tiles_skipped = ?, "
                         "updated_utc = ? WHERE id = ?", (done, total, skipped, _now(), job_id))

    def finish_job(self, job_id: str, status: str, error: str | None = None) -> None:
        if status not in ("done", "failed"):
            raise ValueError(f"bad final job status: {status}")
        with closing(self._connect()) as conn, conn:
            conn.execute("UPDATE jobs SET status = ?, error = ?, updated_utc = ? WHERE id = ?",
                         (status, error, _now(), job_id))

    def requeue_interrupted_jobs(self) -> int:
        """After a restart, run again any job that was running: nothing of it was stored."""
        with closing(self._connect()) as conn, conn:
            return conn.execute(
                "UPDATE jobs SET status = 'queued', tiles_done = 0, tiles_skipped = 0, "
                "updated_utc = ? WHERE status = 'running'", (_now(),)).rowcount

    def job(self, job_id: str) -> dict | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._job_row(row) if row else None

    def jobs(self) -> list[dict]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY created_utc, rowid").fetchall()
        return [self._job_row(r) for r in rows]

    @staticmethod
    def _job_row(row: sqlite3.Row) -> dict:
        return {**dict(row), "settings": json.loads(row["settings"])}

    # --- reads ---------------------------------------------------------------
    @staticmethod
    def _image_row(row: sqlite3.Row) -> dict:
        out = dict(row)
        out["geo"] = json.loads(out["geo"]) if out["geo"] else None
        out["bounds"] = json.loads(out["bounds"]) if out["bounds"] else None
        return out

    @staticmethod
    def _detection_row(row: sqlite3.Row) -> dict:
        out = dict(row)
        out["extra"] = json.loads(out["extra"])
        return out

    def images(self) -> list[dict]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM images ORDER BY uploaded_utc, id").fetchall()
        return [self._image_row(r) for r in rows]

    def image(self, image_id: str) -> dict | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
        return self._image_row(row) if row else None

    def detections(self) -> list[dict]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM detections ORDER BY conf DESC, id").fetchall()
        return [self._detection_row(r) for r in rows]

    def detection(self, detection_id: str) -> dict | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM detections WHERE id = ?",
                               (detection_id,)).fetchone()
        return self._detection_row(row) if row else None

    def review_log(self) -> list[dict]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM review_log ORDER BY seq").fetchall()
        return [dict(r) for r in rows]
