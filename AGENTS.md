# AGENTS.md — engineering brief for coding agents

Survey Signal is an open-source aerial threat-signal triage tool for humanitarian mine action: drone RGB imagery → tiled local RT-DETR proposals → human confirm/reject review → georeferenced hazard exports (GeoJSON/KML/HTML report). Built for OpenAI Build Week (July 2026) and developed further since. Current plan and status: `tasks/todo.md`; project lessons: `tasks/lessons.md`. `BUILD_PLAN.md` is the original Build Week plan, kept for history; `../SESSION_HISTORY.md` has older context if present.

## Project governance

Before any project work, read and follow [`GovernanceFile.md`](GovernanceFile.md). Its workflow, task-tracking, verification, and lesson-capture rules govern all future repository actions, unless they conflict with higher-priority instructions.

## Commands

```bash
pip install -e ".[dev,geotiff]"  # install (torch is large); GeoTIFF tests skip without geotiff
minemark serve               # run at http://localhost:8000
pytest -q                    # tests must stay green
ruff check backend scripts tests
```

## Architecture

- `backend/app.py` — FastAPI routes. Frontend served at `/`, vendored assets at `/vendor`. `POST /api/upload` only stores files and queues jobs (202); one background worker thread runs detection, and `GET /api/jobs` reports tile progress.
- `backend/store.py` — SQLite session store (`MINEMARK_SESSION`, default `minemark_session/`): images, detections, ingest `jobs`, append-only `review_log`. All state goes through it; do not add in-memory state.
- `backend/detector.py` — tiled inference (TILE=1024, OVERLAP=128), cross-seam NMS; tiles with no image data (GeoTIFF mask) are skipped, and an optional `progress` callback reports each tile. Model selected by `MINEMARK_MODEL`, which must be a fully staged local RT-DETR model directory; no runtime downloads. `MINEMARK_SECOND_MODEL` (off by default) adds an experimental second detector on every tile; `extra["found_by"]` records what each one said, every export repeats it, and a second model that cannot load is an error, never skipped. `scripts/evaluate.py` always scores one model.
- `backend/georef.py` — EXIF GPS → per-pixel WGS84 on flat ground using height above ground (`MINEMARK_AGL_M`, or DJI/Autel XMP `RelativeAltitude`, which is above take-off and so counts as assumed unless `MINEMARK_LEVEL_GROUND=1`), camera yaw, pitch and half-turn roll, and focal length. Lens bend is undone with DJI's `DewarpData` when `DewarpFlag` is 0; a photo with no usable record is flagged and gives no size beyond half the way to its corners. Any assumed input adds a warning and marks positions `unverified`; never silently fall back. GeoTIFFs use their affine transform. `size_m` gives a box's longer side on the ground, or `None` when the scale was assumed; the UI's 4 to 80 cm filter must never hide candidates of unknown size, and must count what it hides.
- `backend/exports.py` — GeoJSON/KML (KML is hand-rolled XML; do not re-add simplekml) + Jinja2 HTML report. `DISCLAIMER` constant goes into every export.
- `frontend/index.html` — single file, no build step; Leaflet is vendored under `frontend/vendor/leaflet/`. No external URLs in `src`/`href` (a test enforces this). The backdrop is the uploaded imagery via `/api/image/{id}/preview`; a tile basemap is opt-in through `MINEMARK_BASEMAP_URL`.
- `scripts/prepare_labels.py` — dataset-label adapters (COCO done; add loaders only after inspecting released annotation artifacts).
- `scripts/train.py` — RT-DETR fine-tuning on YOLO-format splits (tile-sized windows, half of them mosaics of shrunken frames to imitate survey altitude; best checkpoint by mean validation AP50 over both sizes). Refuses `data-ood` splits; keep it that way.
- `scripts/evaluate.py` — scores a model with the app's own tiled detector (`backend.detector.detect_image`); AP and operating-point metrics are implemented in-repo and unit-tested. `--labels`/`--image` scores one hand-labelled survey image (`data/drc/`), including items found within the top N proposals: compare models and tile sizes that way, not at one confidence.
- `scripts/build_drone_set.py` — builds the drone-view training set from Binghamton Datasets 8 and 9 and open background imagery; holds out the gravel flight and one garden for choosing checkpoints. Refuses DRC and `data-ood` input; keep it that way.
- `scripts/yolo_data.py` — YOLO split loader and training-window sampler shared by both.

## Hard constraints (safety-critical domain)

1. **Never weaken the disclaimer.** Every export and the UI header must state: survey-assist only, surface objects only, never declares land safe. A missing marker means nothing.
2. Exports default to **confirmed-only** detections (`include_unsure` opt-in). Never export pending/rejected as hazards.
3. **Offline-capable at runtime**: no network calls in the detection/review/export path, including the frontend.
4. **Honest metrics**: held-out evaluation must come from a different flight/site than training; report failure cases alongside successes.

## Priorities (updated 2026-12-26; `tasks/todo.md` holds the detailed plan and status)

1. **Get a detector that beats the generic one on real drone imagery.** Fine-tuning on SULAND_v2 with the default recipe was done on 2026-12-25 and **failed**: 34.5% recall on the held-out site against 88.7% for the generic model, none of the 28 PFM-1 in the two DRC images, even at a 0.002 cut-off, and none of 108 in the Binghamton lawn and dry-grass tiles, where the generic model finds 88 (`models/README.md`). Keep the generic model. A drone-view set now exists (`scripts/build_drone_set.py`), and two short CPU trials on it find more PFM-1 in DRC image 3-1 for the same review effort (9 and 15 of 18 against 1 in the best 1,000) but fewer other items, with no gain on dry grass, so a trained version would run beside the generic model. Three longer GPU runs did no better. **All models trained before 2026-12-26, the SULAND_v2 one included, had a loss fault in transformers** that taught the final layer "no object"; `score_real_queries_only` in `scripts/train.py` fixes it, so their failures say little about the data. Dropping the spoiled last layer recovers the three GPU models: useful for PFM-1 beside the generic model, but short of the pass mark on dry grass (`models/README.md`). After any run, check confidence on training images first. **Three short CPU runs with the fix are the best so far:** 12 to 16 of 18 PFM-1 in 3-1 at 0.15 against 2, 8 or 9 of 10 in 19-1 against 4, but fewer other items, so only as a second detector beside the generic model: seed 1 runs in the app through `MINEMARK_SECOND_MODEL` (weights not published). On resized phone photos of PFM-1 from other sources it failed both planned main tests, but in a later size check it led where mines were 20 to 43 px long and trailed where they were over about 60 px; on dark PFM-1 part hidden by autumn leaves (MineInsight, ground robot) both detectors found almost none; on ten dry mosaics without mines it adds a median of 2.3 candidates per tile, over the limit set beforehand, and a higher cut-off for it loses the gain on unrelated photos; a drone survey with PFM-1 from another source is still needed (`models/README.md`, `data/README.md`). Before a paid run: choose checkpoints with `--select-class PFM-1` on the held-out gravel flight (never `data-ood` or DRC), and compare at equal review effort. Do not test on the Binghamton sand tiles: their mines are pasted copies of the training ones. SULAND_v2 is handheld, ground-level footage with large objects, not survey-drone imagery, so its scores alone do not show survey-altitude performance; say so wherever they are reported.
2. **Validate EXIF georeferencing on real frames.** First done on 2026-12-26 (`tasks/todo.md`): 35 surveyed targets in Autel RTK photos, median error 0.7 m, and 10 sightings of 5 targets in DJI photos with ordinary GPS, about 3 m. On 2026-12-27, 58 EuroSDR targets on a hilly site: 6.8 m with level ground wrongly confirmed, 2.6 m with the true height, and lens distortion found (up to 15 m at the corners). With it corrected: 4.5 m and 1.5 m. Sources: `data/README.md`. The tests use synthetic EXIF/XMP only.
3. **More training/evaluation data:** the DRC seeded-field orthomosaics (also the Baur et al. 2026 benchmark) are real 12 m drone imagery, and the 2023 field-design paper publishes every item's grid cell and depth. Evaluation only, never training (`data/DRC_PROVENANCE.md`). Images 19-1 (31 items) and 3-1 (131 items) are labelled in `data/drc/` and scored for the generic model (`models/README.md`), which finds only 2 of 18 PFM-1 in 3-1. The boxes were drawn by AI annotators; a human spot check is still worthwhile. For other sources, inspect the released annotations before adding a loader to `scripts/prepare_labels.py`.
4. **Release:** `v0.1.0` (2026-12-25) and `v0.1.1` (2026-12-27) are published. The fine-tuned model is not a reason for a new version; tag the next one when there is something to ship. Only the user publishes, with the "Release" workflow on the Actions tab (`.github/workflows/release.yml`): it runs the tests, then takes the version from `backend/__init__.py` and the notes from `docs/release-vX.Y.Z.md`. Keep "(draft)" in the notes' first line until the user has approved them; the workflow then refuses to publish.

Done, kept here so they are not redone: GeoTIFF ingest, canonical Apache-2.0 `LICENSE`, SULAND_v2 YOLO loader, confidence slider with hidden-pending counts and `p` next-pending, review selection by detection id, unlocated-hazard warnings and model SHA-256 in every export, background ingest jobs with tile progress and empty-tile skipping.

## Conventions

Python 3.10+, ruff (line length 100), type hints on new code, tests for any geometry/export math. UI behaviour that affects review decisions gets a browser test in `tests/test_review_ui.py`; those tests skip without Playwright (`pip install playwright`) and CI runs them; set `CHROMIUM_PATH` to use an already-installed Chromium.

Record each work session's plan, verification, and review in `tasks/todo.md` (see `GovernanceFile.md`). Log Codex sessions in `docs/codex-log.md` as well: it is the dated record of what Codex built, including the Build Week evidence, so keep entries factual and never rewrite past ones.
