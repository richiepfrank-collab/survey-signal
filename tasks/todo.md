# Survey Signal — Build Week delivery plan

Status: **in progress**

## Goal

Deliver a credible, offline-first Build Week submission: a working local demo,
an Apache-compatible detector path, reproducible evidence, and complete public
submission materials. Survey Signal remains a survey-assist tool only; no step may
weaken its safety disclaimer or imply land clearance.

## Plan

- [x] **1. Establish reproducible data provenance.** Download the smallest DRC
  CC-BY 4.0 RGB GeoTIFF suitable for a demo, record source URL/DOI, license,
  file checksum, and attribution in `data/`. Inspect the released ground-truth
  material before assuming a training-label format.
- [x] **1a. Make large GeoTIFF ingest safe.** The approved DRC pre-burial
  orthomosaic is 312.6 megapixels, exceeding Pillow's decompression-bomb
  threshold. Replace full-image Pillow reads with bounded-window raster reads
  for GeoTIFF detection/cropping, retaining the existing JPEG path and safety
  checks.
- [x] **2. Replace the Ultralytics dependency.** Migrate the detector adapter
  to locally staged Apache-2.0 RT-DETR weights; preserve tiled inference,
  detection schema, seam NMS, and the no-runtime-download guarantee. Update
  dependencies, CLI/startup validation, tests, README, and model provenance.
- [ ] **3. Build the dataset adapter and evaluation protocol.** Implement the
  exact DRC annotation converter after inspection. Create a site-separated
  train/validation/test split and record metrics plus qualitative failure
  cases. Do not publish a detection-rate claim without this held-out evidence.
- [x] **4. Validate the genuine end-to-end workflow.** Run a real GeoTIFF
  through upload, tiled inference, review, and confirmed-only GeoJSON/KML/HTML
  exports. Add regression tests for observed georeferencing, export, and UI
  behavior.
- [ ] **5. Package the submission.** Add polished screenshots, finalize the
  README and `SUBMISSION_DRAFT.md`, record the sub-three-minute demo, and run
  a release-readiness audit (license, reproducibility, safety wording, tests,
  and public-repo hygiene).

## Proposed Build Week rules-compliance plan

Status: **in progress — repository requirements applied; external submission actions pending**

- [x] Add a README Build Week section documenting how Codex and GPT-5.6 were
  used, with links to `docs/codex-log.md` and the implementation evidence.
- [x] Add a submission checklist covering the required English project
  description, public or reviewer-shared repository, track selection, public
  YouTube demo under three minutes with audio, `/feedback` Codex Session ID,
  third-party attribution, and final deadline.
- [x] Update the demo script to explicitly show the local RT-DETR workflow,
  the Codex/GPT-5.6 collaboration evidence, and the safety limitation without
  using unlicensed music, footage, or trademarks.
- [x] Add concise judge setup/testing instructions and the exact DRC/model
  provenance references, while keeping all model and data binaries out of Git.

### Rules findings — 2026-07-18

The official rules require a project built with Codex and GPT-5.6, a category,
an English description, a public YouTube demo with audio shorter than three
minutes, a code-repository URL, and a `/feedback` Codex Session ID. The
repository may be public with relevant licensing or private if shared with
`testing@devpost.com` and `build-week-event@openai.com`. The README must
describe collaboration with Codex and GPT-5.6. Third-party data, models, SDKs,
and media require authorization and license compliance. The submission deadline
is July 21, 2026 at 5:00 pm PDT.

## Decision gates

1. Confirm the DRC release contains usable, legally reusable target labels or
   coordinate ground truth. If it does not, use it for the demo/evaluation
   baseline only and obtain a separately licensed annotation source before
   fine-tuning.
2. Use RT-DETR-R18 only after the adapter and its local model artifact can be
   pinned by version and checksum. Do not retain Ultralytics YOLO in an
   Apache-2.0 distribution without an appropriate commercial license.
3. Stop before any claim of operational detection quality unless a
   different-site held-out evaluation supports that exact claim.

## Expected verification

- Automated tests and Ruff pass.
- The application rejects missing/non-local model files without network access.
- A real DRC GeoTIFF produces correctly positioned reviewed export features.
- All distributed data/model artifacts have a recorded license and provenance.

## Review

### 2026-07-18 — re-plan trigger

The downloaded DRC Field 1 pre-burial RGB GeoTIFF is complete (SHA-256
`9deb1da62bd68df49c81fe125bf6b89eb6a936e051a71966dfcd90be7c2df14a`) and is
312,610,430 pixels. The current `PIL.Image.open` path rejects it under
Pillow's decompression-bomb protection. Large-GeoTIFF bounded-window ingest is
therefore a prerequisite to the planned end-to-end validation, not a stretch
goal.

### 2026-07-18 — provenance and ingest verification

The selected DRC pre-burial asset is recorded in `data/DRC_PROVENANCE.md` with
its source, CC BY 4.0 license, checksum, collection metadata, and raster
properties. Bounded Rasterio reads successfully loaded an interior 1024 × 1024
RGB window and WGS84 center coordinate from the 312.6 MP source. The release
does not contain a ready-to-use object-detection label artifact, so the
fine-tuning/evaluation task remains blocked on released or author-provided
ground-truth coordinates.

### 2026-07-18 — local RT-DETR migration verification

The runtime now uses the staged Apache-2.0 PekingU RT-DETR-R18 directory with
`local_files_only=True`; it produced proposals in a direct CPU inference pass.
The model checksum and staging instructions are recorded in `models/README.md`.
The former Ultralytics dependency and runnable YOLO training script were
removed to avoid an Apache/AGPL licensing mismatch. Fine-tuning is an explicit
gate, not a broken command.

### 2026-07-18 — real API workflow verification

A 1024 × 1024 georeferenced center window from the downloaded DRC Field 1
orthomosaic was uploaded through the FastAPI API using the staged local RT-DETR
model. The run produced four proposals, all with WGS84 coordinates; confirming
one candidate yielded a valid crop response and a confirmed-only GeoJSON export
with exactly one feature. These are generic COCO proposals, not validated
ordnance detections.

### Current blocker

The remaining training/evaluation work requires a released or author-provided,
legally reusable object-level coordinate artifact for the DRC field. This is an
external data-access decision, not a software defect. Submission packaging may
continue with the generic-baseline limitation stated prominently.

## Proposed naming-alignment plan — pending approval

Goal: adopt **Survey Signal** as the reader-facing project name, using
**SurveySignal** only where a compact display form is needed, while preserving
the existing `minemark` package, CLI, environment variables, filenames, and
export identifiers for compatibility.

- [x] Update reader-facing project documents: `README.md`, `DISCLAIMER.md`,
  `SUBMISSION_DRAFT.md`, `SUBMISSION_CHECKLIST.md`, `BUILD_PLAN.md`,
  `AGENTS.md`, and `models/README.md`.
- [x] Update the visible application title and header in `frontend/index.html`
  plus human-readable report/export labels; do not rename the Python package,
  `minemark` CLI, `MINEMARK_*` variables, session directory, or filenames.
- [ ] Update the current Devpost draft name, pitch, and public project story
  only after a separate action-time confirmation to save those external form
  changes.
- [x] Verify no reader-facing `MineMark` references remain, verify the
  application still passes its tests, and record the naming decision in this
  review section.

### 2026-07-18 — Survey Signal naming review

Reader-facing documentation, the browser title/header, FastAPI title, GeoJSON
metadata, KML document name, and HTML report title now use **Survey Signal**.
The compact form **SurveySignal** is reserved for locations that later require
a no-space display identifier; none were needed in the current repository.
The `minemark` package, CLI, `MINEMARK_*` configuration, session directory,
and export filenames deliberately remain stable. `rg` found no remaining
reader-facing `MineMark` references. `pytest -q` passed (6 tests), and
`ruff check backend scripts tests` passed.

## Proposed terminology-alignment plan — pending approval

- [x] Replace the reader-facing phrase **aerial ordnance triage** with
  **aerial threat-signal triage** in `README.md`, `SUBMISSION_DRAFT.md`, and
  `BUILD_PLAN.md`.
- [x] Align the package description in `pyproject.toml` with the same wording;
  leave the stable `minemark` package and CLI identifiers unchanged.
- [x] Verify the obsolete reader-facing phrase is absent, run the existing
  automated checks, and record the result below.

### 2026-07-18 — Terminology-alignment review

`README.md`, `SUBMISSION_DRAFT.md`, `BUILD_PLAN.md`, and `pyproject.toml` now
use **aerial threat-signal triage**. `rg` found no remaining implementation or
reader-facing use of the obsolete phrase outside this completed plan record.
`pytest -q` passed (6 tests), and `ruff check backend scripts tests` passed.

## Post-Build-Week hardening plan — approved by owner 2026-11-17

Goal: fix the three defects that made exported positions and review records
untrustworthy, without touching the detector or the disclaimer.

- [x] **Georeferencing.** Stop treating EXIF GPS altitude (above sea level) as
  height above ground; read XMP relative altitude and yaw; derive GSD from the
  35 mm-equivalent focal length; flag every assumed input.
- [x] **Persistence and audit.** Replace in-memory `STATE` with a SQLite session
  store and an append-only review log (analyst + UTC timestamp).
- [x] **Offline map.** Vendor Leaflet, remove the CDN and OpenStreetMap tile
  requests, and draw the uploaded imagery as the map backdrop.

### 2026-11-17 — review

- `backend/georef.py`: altitude source order is `MINEMARK_AGL_M` → XMP
  `RelativeAltitude` → EXIF GPS altitude (flagged) → 60 m default (flagged).
  Yaw rotates pixel offsets. Each image stores its input sources and warnings;
  detections carry `position_quality`, which appears in the UI and all exports.
- `backend/store.py`: `session.sqlite3` in the session directory; uploads are
  hashed (SHA-256) and recorded with the model path used.
- `frontend/`: Leaflet 1.9.4 vendored; north-up imagery previews served from
  `/api/image/{id}/preview`; tile basemap is opt-in only.
- The HTML report template now autoescapes, because analyst names and file
  names are user-supplied.
- Verification: `pytest -q` 16 passed (rasterio installed). A headless-Chrome
  run against a stand-in detector uploaded a yawed frame, reviewed two
  candidates, and made 15 requests, all to localhost; decisions and reviewer
  names were intact after a server restart.
- Not verified: real DJI imagery (tests use synthetic EXIF/XMP), and preview
  render time on the 312 MP DRC orthomosaic, which has no stored overviews.
- Known limits: flat-ground nadir model; `RelativeAltitude` is relative to the
  take-off point; previews of rotated or projected GeoTIFFs are placed by
  bounding box.

## Fine-tuning pipeline — approved by owner 2026-12-06

- [x] Replace the `scripts/train.py` gate with RT-DETR fine-tuning on SULAND_v2.
- [x] Add `scripts/evaluate.py`: other-site scoring through the app's own detector.
- [x] Document the GPU recipe in `docs/TRAINING.md`.
- [x] Run it on a GPU and record the result in `models/README.md` (done 2026-12-25; see below).

### 2026-12-06 — review

- Training samples are tile-sized windows so training matches the app's 1024-px
  tiled inference; `backend/detector.py` now follows the model's device so the
  same code path evaluates on a GPU.
- Verification: `pytest -q` 25 passed, including a one-epoch train → resume →
  evaluate run with a tiny random model. A separate CPU run on synthetic
  rectangles took validation AP50 from 0 to 0.43 in 320 steps, which shows the
  box and label plumbing trains.
- Not verified: anything on SULAND_v2 itself or on a GPU. The archive layout is
  taken from the dataset card; the pretrained checkpoint, `--amp`, real training
  time, and achievable accuracy are all untested here.

## Project evaluation and next-steps plan — 2026-12-20, pending owner approval

Baseline: `main` at 3e7205e, CI green, `pytest -q` 25 passed and
`ruff check backend scripts tests` clean in a fresh Python 3.13 venv. The repo is
public; no release tag exists.

### Findings

- **Review can record a decision against the wrong candidate.** The frontend keeps
  the selected candidate as an index into the filtered list. Every `refresh()`
  rebuilds that list but keeps the index and the old crop. *Corrected on
  2026-12-21 after reproduction:* the slider alone cannot shift the list (it is
  sorted by confidence, so filtering only removes items from the end). Instead it
  leaves a hidden candidate on screen while `y`/`n`/`u` fail silently. A wrong-
  candidate decision needs new detections in the session (for example from another
  tab) followed by a refresh; a browser test reproduced exactly that.
- **Confirmed candidates without a position vanish from GeoJSON/KML.** Detections
  from images with no GPS/CRS are skipped silently by `to_geojson`/`to_kml`; only
  the HTML report mentions it. A confirmed hazard must never drop out of an export
  unannounced.
- **Slider hides work.** Counts and navigation cover only candidates above the
  threshold, so pending candidates below it are invisible during review.
- **Model provenance is a path, not an identity.** Images and the report record
  `MINEMARK_MODEL` as a string; no checksum or training-run reference is stored.
- **Large orthomosaics are slow and give no feedback.** One synchronous upload
  request runs every tile (~400 tiles for the 312 MP DRC field), including
  fully transparent no-data tiles, with no progress indication.
- **The fine-tuned model has never been trained.** The SULAND_v2 pipeline is unit-
  tested on synthetic data only; `models/README.md` still says "not yet trained".
- **Docs are stale.** `AGENTS.md` priorities still list a LICENSE stub (the file
  is already full Apache-2.0 text) and label converters that SULAND_v2 (YOLO
  format) no longer needs; `docs/codex-log.md` repeats the 2026-07-18 migration
  entry; `tasks/lessons.md` does not exist yet.

### Plan

- [x] **1. Key the review selection by detection id** and re-select (or clear)
  after every refresh, so a decision can only apply to the candidate on screen.
  Add a headless-browser regression test that moves the slider and then confirms.
- [x] **2. Make missing positions loud in exports:** add the count and ids of
  confirmed/unsure candidates without coordinates to the GeoJSON `properties` and
  the KML description; warn in the UI before export. Unit-test both.
- [x] **3. Show hidden work:** display "N pending below threshold" and add a
  "next pending" key so the queue can be worked to zero.
- [x] **4. Record model identity:** store the model's `model.safetensors` SHA-256
  (and `training_run.json` if present) per image and print it in every export.
- [x] **5. Run the SULAND_v2 fine-tune (owner, GPU).** Done 2026-12-25; the model was worse. First a smoke run
  (`--limit 200 --epochs 1`) to confirm the archive layout and `--amp`, then the
  full run; record the `data-ood/val` result, SHA-256, and worst-image failure
  cases in `models/README.md`. Quote only the other-site numbers.
- [x] **6. Large-ortho ingest:** skip tiles whose GeoTIFF mask is empty, and move
  detection to a background job with a progress endpoint polled by the UI.
- [ ] **7. Validate georeferencing on real DJI frames** (with surveyed points if
  available); until then keep "not verified" in the README.
- [ ] **8. Housekeeping (release tag left):** ~~refresh `AGENTS.md` priorities~~ (done 2026-12-21), ~~dedupe
  the codex log~~ (done 2026-12-21), ~~create `tasks/lessons.md`~~ (done 2026-12-21), then tag a release
  once 1–4 land.

Order rationale: 1–2 are safety defects in the human-review path and are small;
5 is the largest open value but is owner/GPU-gated and can run in parallel.

### 2026-12-21 — review of items 1 and 2 (approved by owner)

- `frontend/index.html`: selection is `selectedId`, never a list index. After each
  refresh the panel re-selects that id or, if the threshold hides it, clears and
  says so; `mark()` records against the id captured before the request and updates
  state by id. Marker clicks look up by id.
- `backend/exports.py`: `unlocated()` lists exported-status candidates with no
  coordinates. GeoJSON carries `properties.unlocated_candidates` (always present)
  and a `warning` when non-empty; the KML description and HTML report carry the
  same warning. They stay out of the features (KML cannot hold them, and null
  geometries confuse common GIS tools); the UI header warns before export.
- Verification: `tests/test_review_ui.py` (headless Chromium) failed on the old
  frontend (the 0.95 candidate was confirmed while the 0.90 one was on screen; a
  hidden candidate stayed in the panel) and passes now. `pytest -q` 30 passed,
  `ruff` clean. CI now installs Playwright + Chromium so the browser tests run
  there instead of being skipped. The header warning was checked by hand.

### 2026-12-21 — review of items 3 and 4 (approved by owner)

- `frontend/index.html`: status counts now cover every candidate; an amber note says
  how many pending candidates the slider hides. `p` / "Next pending" jumps to the
  next visible pending candidate (wrapping) and says when only hidden ones remain.
- `backend/detector.py`: `model_identity()` hashes `model.safetensors` (or
  `pytorch_model.bin`) once per process; the hash matches `training_run.json` and
  `models/README.md`. `training_run.json` itself is not stored, since the weights
  hash already links to it.
- `backend/store.py`: schema v2 adds `images.model_sha256`; v1 sessions are migrated
  in place and their older images keep NULL ("not recorded" in the report).
- Exports: each GeoJSON feature and KML placemark carries `model_sha256`; the GeoJSON
  collection lists `models`, the KML description names them, the report's Model row
  shows path and hash. `/api/config` returns the hash.
- Verification: `pytest -q` 34 passed (new: browser test for counts/`p`, hash,
  v1→v2 migration, export/API checksum), `ruff` clean, header layout checked in a
  screenshot. Not verified: hashing the real RT-DETR weights (not staged in this
  environment; Hugging Face is unreachable here).

### 2026-12-21 — real-model and dataset checks (Hugging Face access granted)

The owner approved a personal `survey-signal` cloud environment that adds
`huggingface.co` and its download hosts (`us.aws.cdn.hf.co` is where weights
redirect). Nothing was committed from these downloads.

- **Staged weights match the record.** `scripts/stage_model.py` staged
  `PekingU/rtdetr_r18vd`; `model.safetensors` SHA-256 is
  `fe87a5a30f5daf298d10794c7682a63b6107986f97d6a770ba948d89e4340093`, as in
  `models/README.md`.
- **Real-model end-to-end through the API.** A GPS-tagged street photo
  (Hugging Face documentation image, 612 × 415) went through upload → RT-DETR →
  confirm → crop → GeoJSON/KML/report: 11 COCO proposals (cars), one confirmed
  feature exported, and the real weights hash on the image, the feature, the
  collection `models`, the KML, and the report. The upload took 43.6 s on CPU,
  mostly one-off model loading (not separately timed).
- **SULAND_v2 annotations match the training code.** The 7 MB annotation archive
  has the `data-iid/{train,val,test}` + `data-ood/val` layout `train.py` expects;
  `read_class_names` reads `{0: butterfly, 1: starfish}` from `ITA.yaml`/`USA.yaml`.
  Every label line has 5 in-range values. Images/boxes: train 22,756/6,711,
  val 2,836/804, test 3,743/1,056, ood val 4,436/3,856 — 33,771 images and 12,427
  boxes (the card says 12,433). 73% of training images are negatives.
- Still not verified: training or evaluation on real SULAND images (16.7 GB
  archive; no GPU here). The repo also has a separate `ood.zip` (2.75 GB) that
  would allow a CPU baseline score of the generic model on the held-out site.

## Item 6 — orthomosaic ingest with progress (owner asked to start, 2026-12-21)

Goal: a 300 MP orthomosaic must not block the browser in one silent request, and
tiles with no image data must not be sent to the model.

- [x] **Skip empty tiles.** `TileReader.has_data(x, y, w, h)`; GeoTIFFs answer from
  `dataset_mask` for the window (no-data or alpha = 0 everywhere → skip), other
  formats always have data. `detector.detect_image(..., progress=None)` reports
  `(done, total, skipped)` after each tile; `evaluate.py` is unaffected.
- [x] **Jobs in the store (schema v3).** `jobs` table: id (= image id), file,
  sha256, status `queued → running → done | failed`, tiles_total/done/skipped,
  error, timestamps. No in-memory state: a restart re-queues `running` jobs, which
  is safe because an image and its detections are written in one transaction
  only when the job finishes.
- [x] **One background worker thread** runs jobs oldest first (CPU-bound; one at a
  time). Progress writes are throttled to one every 0.5 s.
- [x] **API.** `POST /api/upload` validates every filename and the model first
  (415/503 as now, before anything is saved), stores the files, queues one job
  each, and returns `202 {"jobs": [...]}`. `GET /api/jobs` lists jobs. Georef or
  detection errors mark the job `failed` with the message.
- [x] **UI.** Upload returns at once, so review can continue. The panel shows a
  progress bar per queued/running job ("37/416 tiles, 120 empty skipped") and the
  error for failed ones; polling runs only while jobs are active, and detections
  refresh as each job finishes. A reload picks up running jobs.
- [x] **Tests.** Store job lifecycle + restart re-queue + v2→v3 migration;
  empty-tile skipping with a stand-in model (counts model calls); API async upload,
  failure path; browser test that a held job shows progress and its candidates
  appear when it finishes. Existing upload tests wait for their job.

### 2026-12-21 — review of item 6

- Implemented as planned: `TileReader.has_data` + `detect_image(progress=...)`
  (loop refactored so progress is reported in one place), schema v3 `jobs` table,
  one worker thread, `202` upload + `GET /api/jobs`, per-job progress bars that poll
  only while jobs are active. The upload handler is now synchronous (`def`):
  detection used to run inside the `async` handler and blocked every other
  request for its whole duration.
- A whole batch is now validated before any file is saved (previously an
  unsupported file mid-batch left the earlier ones processed but unreported).
- Verification: `pytest -q` 41 passed, `ruff` clean. New tests: job order and
  restart re-queue, empty tiles never reach the model (counted calls), failed job
  reports its error and stores nothing, mixed batch rejected before saving, and a
  browser test that holds a job mid-way to check the progress bar, then sees its
  candidate arrive. Real model: a 4096 × 4096 GeoTIFF holding one SULAND frame
  ran as a job with live progress; 17 of 25 tiles were skipped as empty, 7
  proposals stored with the real weights hash. Failed-job display checked in a
  screenshot.
- Not verified: speed on the 312 MP DRC orthomosaic (not downloadable here).
  Skipping helps only where the raster has a mask or alpha band.

### 2026-12-21 — generic baseline on the held-out site (owner approved)

`ood.zip` (2.75 GB) is a 2023 v1-era layout (`USA.yolo/val/...`) with the original
labels; its 4,436 images were paired one-to-one with the corrected v2 labels from
the annotation archive. `scripts/evaluate.py` gained `--class-agnostic` (COCO ids
are meaningless here; the app shows every proposal) and `--sample` (evenly spaced
across sequences); both unit-tested. Full-split CPU run, recorded in
`models/README.md`: AP50 50.6, AP50-95 30.9; at confidence 0.15 recall 88.7%
(434 missed), precision 7.0%, 849/850 mine-free frames with a false alarm. Worst
misses are in US2, oblique near-ground footage (inspected: frame US2/00095 misses
a clearly visible 164 px starfish and two ~60 px distant butterflies).

### 2026-12-21 — layout, environment setup, per-sequence scoring (owner: "do all")

- **Review layout.** The main area had a fixed `calc(100vh - 62px)` height, but
  the header wraps to two or three rows below ~1600 px, so the map bottom and its
  scale bar were off-screen (map ended at 737 px / 785 px in a 700 px window at
  1400 / 900 px wide). The page is now a flex column; the crop image is hidden
  until a candidate is selected instead of showing a broken-image icon. Browser
  test at both widths failed before and passes now; screenshots checked.
- **Cloud environment setup script** (owner approved, saved on the personal
  `survey-signal` environment with `CHROMIUM_PATH=/opt/pw-browsers/chromium`):
  installs `.[dev,geotiff]` + `playwright` and stages RT-DETR-R18 if missing.
  Both branches ran here from the checkout's parent directory (install 2 min 47 s;
  staging 11 s, checksum matches); `pytest -q` then passed (44) on the system
  Python. Without `CHROMIUM_PATH` the browser tests error, because the
  preinstalled Chromium is older than the pip Playwright expects. Unproven until a
  fresh session starts on that environment.
- **No straight-down drone subset exists in the SULAND_v2 held-out site.**
  Inspected three frames from each of the 10 USA sequences: all are close-range
  handheld/ground-level footage (a shadow of the operator in US6, a shoe in US10);
  US1–US3 are oblique with the horizon in view, US4–US10 point roughly downward
  from about walking height. Objects are large: median box 13.5% of the frame
  (Italy training site: 6.6%, ~125 px), whereas a PFM-1 seen from a survey drone
  at typical altitude would be roughly 10–20 px. So SULAND scores, before or after
  fine-tuning, say little about detection in survey-altitude drone imagery.
  `evaluate.py` now reports operating-point results per sequence instead, so the
  oblique and downward-looking sequences can be read separately.

### 2026-12-21 — simulated altitude, DRC ground truth, request draft (owner: "do all")

- **`evaluate.py --scale`.** Shrinks each held-out frame by the given factor
  (LANCZOS) and packs the results per sequence into TILE-sized mosaics, so objects
  reach the app's tiled detector at survey-altitude pixel sizes. A stand-in only:
  resampling a handheld photo is not real aerial optics (no change in viewing
  angle, blur or atmosphere). Unit test covers packing and box shifting; ruff and
  `tests/test_training.py` pass. Generic baseline, class-agnostic, confidence
  0.15: recall 88.7% at full size, 67.8% at 0.146 (29.9 px median object), 36.2%
  at 0.075 (15.4 px). US2 is worst at every scale. Precision and AP are not
  comparable across scales (mosaics shrink clutter too); recorded with caveats in
  `models/README.md`.
- **Finding, not fixed yet:** the RT-DETR processor resizes every 1024 px tile
  to 640 × 640, so a 15 px object reaches the model at ~9 px, and partial edge
  tiles are stretched. Fix candidates: 640 px tiles, or keep the aspect ratio and
  pad. Needs a measured comparison before changing the detector. (Measured on 2026-12-22; see below.)
- **Baur et al. 2026 benchmark = DRC Zenodo record 19100554** (same data; the
  paper's Data Availability names that record and the de-mine.com web map).
  Neither 19100554 (27 files: orthomosaics, LiDAR, SAR, EMI, one metal-detector
  spreadsheet) nor the 2023 orthomosaic record 8323244 releases target positions
  or object labels. Item count differs: 143 in the paper, 150 in record 8323244.
  So no loader is written (AGENTS.md: inspect released annotations first), and
  `data/DRC_PROVENANCE.md` keeps its "not approved" gate. A request for the
  positions was drafted for the owner to send (kept outside the repo).
- **Per-sequence baseline.** The full per-sequence run hit the 2 h background
  limit on a shared CPU and wrote nothing; rerun on 1,500 evenly spread frames
  (AP50 51.1, recall 89.2%, matching the full run's 50.6 / 88.7%). Recall at 0.15:
  oblique US1–US3 78.9% (79 of 375 missed), downward-looking US4–US10 93.3% (62 of
  930). All 288 mine-free frames raised a false alarm. Recorded in
  `models/README.md`; AGENTS.md priority 1 now asks for a `--scale` score and
  the camera-height caveat, and priority 3 reflects the DRC check.

### 2026-12-22 — merge, DRC draft, tile-size comparison (owner: "do 1, draft 2, start 3")

- **PR #3 merged** by the owner's exact approval (merge commit `ff2dfe1`). The
  `v0.1.0` release could not be created: the release API is refused for this
  session type, and pushing the tag was cut off every time. A local tag exists.
  The owner pushes the tag.
- **DRC request** saved as a Gmail draft. The recipient is left blank because the
  corresponding author's address is not on the paper page. The owner found the
  address and sent the request on 2026-12-22. Awaiting a reply; if positions arrive,
  inspect their format and terms before writing any loader.
- **`evaluate.py --tile/--overlap`** changes the detector tiling for one run and
  restores it. Tested; `--scale` mosaics stay 1024 px so both tilings score the
  same images.
- **640 px vs 1024 px tiles** (generic model, class-agnostic, 0.15). Recall:
  36.2% → 60.0% at ~15 px, 67.8% → 76.8% at ~30 px, 89.2% → 88.9% at full size.
  On full-size frames precision falls from 7.0% to 2.7% (28.9 proposals per frame
  instead of 11.0), and inference is about 3.5 times slower on CPU. The app default
  is not changed. Next: score the fine-tuned model at both tilings (added to
  AGENTS.md priority 1), and decide using real survey imagery.

### 2026-12-25 — survey-sized training and DRC placement tables (owner: "Yes")

Plan:

- [x] `scripts/yolo_data.py`: a tile-sized mosaic of frames shrunk by one factor,
      chosen so one object spans a random 10–60 px.
- [x] `scripts/train.py`: `--small-prob` / `--small-size` mix those mosaics into
      training. Checkpoint choice then also scores a shrunken copy of the
      validation sample, otherwise it would still favour large objects.
- [x] Unit tests for scale, box placement and determinism; end-to-end test runs
      with the option on.
- [x] `docs/TRAINING.md`: recipe and small-object scoring steps.
- [x] Correct the repo notes that say the DRC field has no published positions.

Review:

- **An independent review changed the design before commit.** The first version
  filled mosaics with random frames, objects included. On the real training labels,
  about 96% of all objects would then have sat in mosaics, a third of them under 10 px, and
  RT-DETR averages its loss over the objects in a batch, so full-size mines would
  have barely counted. Filler frames are now object-free, and object-free frames get
  their own mosaics. Measured on 110 real frames: 0.31 objects per mosaic against
  0.26 per plain window; lengths 12 / 25 / 57 px (5th / 50th / 95th percentile).
- **Not verified:** that this improves a trained model. That needs the GPU run.
- **DRC placement tables found and checked** (`data/DRC_PROVENANCE.md`): the published
  grid fits image 19-1 and all 31 depth-0 items are visible where the table says.
- **Preliminary look, not a score:** generic model on 19-1 (Mavic 3E, 12 m) at
  confidence 0.15, counting an item as found when a box no longer than 170 px covers
  its centre; centres placed by eye. 1024 px tiles: 22 of 31 items, 4 of 10 PFM-1, 510
  boxes. 640 px tiles: 26 of 31, 9 of 10 PFM-1, 1,328 boxes. Bare ground was covered
  2% and 7% of the time. One image; the app default stays at 1024 px.
- **Next:** draw boxes for the visible items, write the DRC evaluation loader, and
  score both tilings properly. (Done below.)

## 2026-12-25 — Score real drone imagery, DRC 19-1 (owner: "Yes")

Plan:

- [x] Draw boxes for the 31 depth-0 items without looking at detections; check their
      sizes against Table 4 and view the overlay.
- [x] `scripts/evaluate.py --labels --image`: tied to the image's checksum, always
      class-agnostic, lists found and missed items. Not readable by `train.py`.
- [x] Score the generic model at 1024 and 640 px tiles; cross-check with a separate script.
- [x] Record results, limits and the scoring step in the docs.
- [x] Open a pull request for the branch.

Review:

- **Result:** at confidence 0.15, 16 of 31 items (4 of 10 PFM-1) in 510 proposals with
  the app's tiles; 21 of 31 (8 of 10) in 1,328 with 640 px tiles.
- **Correction to the preliminary look above:** the counts there were too generous
  (a loose hit rule), and the 640 px advantage was mostly extra proposals. At equal
  review effort neither tiling clearly wins, so the app default stays.
- **Limits:** one image, one annotator, 31 items. A second annotator and more flights
  (3-1, 34-1) come next.

## 2026-12-25 — Label a second DRC image, 3-1, and check the first (owner: "Yes")

Image 3-1: Site 1, Autel EVO II Dual, before burial, so all 131 items lie on the surface.

Plan:

- [x] Fit the grid, confirm every item against Tables 2 and 4.
- [x] Two independent annotators box every item without seeing model output; a second
      annotator boxes 19-1 again. Report agreement and settle disagreements by eye.
- [x] Commit `data/drc/3-1.json`; score the generic model on it at 1024 and 640 px tiles.
- [x] Update `data/DRC_PROVENANCE.md`, `models/README.md`, `docs/TRAINING.md` (including
      signing in to clone the now-private repository) and `AGENTS.md`.

Review:

- **PR #4 merged** (0ed05bd) and `v0.1.0` checked: the tag points at ff2dfe1.
- **Labels:** all 131 items are visible where the tables say. Two independent annotators
  agree at median IoU 0.97 (3-1); a second annotator agrees with 19-1 at 0.93.
- **Result:** 87 of 131 items at confidence 0.15 in 1,325 proposals, but 2 of 18 PFM-1.
  At equal review effort 1024 px tiles find more items than 640 px tiles.
- **CI on `main` did not run** after the merge: GitHub reported failed account payments or
  a spending limit while the repository was briefly private. The merged tree is identical
  to the commit that passed on the PR. All 62 tests pass locally. The owner made the
  repository public again the same day, so the training guide needs no sign-in step.

## 2026-12-25 — Check the GPU guide before the owner rents a machine

- [x] `docs/TRAINING.md` installed `.[train]` only, so step 6 (GeoTIFF scoring) would have
      stopped after the training run. Reproduced with rasterio hidden; the guide now installs
      `.[train,geotiff]`, checks the GPU, and rehearses 50 steps before the full run.
- [x] Listed both dataset archives remotely: folder layout and image counts match
      `train.py` (22,756 train, 2,836 validation, 3,743 test, 4,436 held out).
- [x] Rehearsed `train.py` on 32 real SULAND_v2 images (CPU). The first losses were about
      1,500: with two classes, transformers starts the class heads at a 1-in-3 prior.
      Setting RT-DETR's usual 0.01 prior brings that to about 22; a test checks it is set.
- [x] Scored the rehearsal model on image 19-1 through the GeoTIFF path: it runs.

Review: 62 tests pass and `ruff` is clean. Not covered here: CUDA itself, speed, and memory
use, which the guide's 50-step rehearsal checks on the rented machine. The smaller starting
loss should help early training; whether it changes the final score has not been measured.

## 2026-12-25 — Fine-tune on a rented GPU (owner: "yes, start the full training run")

- [x] Connect Runpod; 40 GB network volume and one GPU in EU-RO-1, with an automatic stop.
- [x] Rehearse on an RTX 4090: 33,771 images in place, 50 steps and both kinds of
      validation run, first loss about 20, GeoTIFF scoring works.
- [x] Full run of `docs/TRAINING.md` steps 3 to 6 (20 epochs, default settings).
- [x] Compare with the generic baseline, look at the failure cases, and record the results
      and SHA-256 in `models/README.md`.
- [x] Copy the model off the machine (owner has it), then delete the machines and the volume.

### Review

- **Negative result.** Same-site test AP50 72.4, but on the held-out site 34.5% recall against
  88.7% for the generic model (class-agnostic), and 0 of 28 PFM-1 in the two DRC drone images.
  The generic model stays the default; nothing in the app changed.
- Checked that the confidence cut-off is not the cause: rescored both models down to 0.002. The
  same script reproduced the generic model's recorded 16 of 31 and 87 of 131.
- Not done: retraining with other settings, a second seed, or proof of the suspected cause (one
  site, near-duplicate frames, validation on that same site).

## 2026-12-25 — Find drone-view training images (owner: "search for drone-view training images")

- [x] Search dataset hosts, papers, organisations and ingredients for a self-built set.
- [x] Check each promising source: licence, camera view, labels, sites, overlap with the DRC images.
- [x] Record the shortlist in `data/README.md`.
- [x] Check the Binghamton licence: all 24 records are CC BY 4.0, but the March 2020 and April
      2021 flights in the GitHub copy are not among them.
- [x] Get Datasets 8 and 9 (labelled grass and rubble) through a browser (owner; human check).
- [x] Score the generic model on the Binghamton tiles (CPU, no GPU cost): 88 of 108 real PFM-1, or
      80 at the app's scale (first recorded as 113 of 159, with pasted sand mines); the fine-tuned model finds none (`models/README.md`).
- [x] Build a small training set, holding out one real background for choosing checkpoints
      (next section).

### Review

- No ready-made multi-site set exists among the sources reached; about a dozen hosts were blocked.
- Checked directly: all 1,278 Binghamton label files were counted and labelled tiles from all six
  flights viewed. The licences come from the dataset pages, except where the table says unclear.

## 2026-12-26 — Labelled lawn, rubble and gravel photos, and a drone-view training set

- [x] Read Datasets 8 and 9 from the owner's Drive; pair photos with labels; view boxes per flight.
- [x] Score the generic model per ground, with the items centred and moved to random places.
- [x] Look for unlabelled mines among the strongest false alarms.
- [x] `scripts/build_drone_set.py` with tests: shifted real photos, pasted items, empty ground;
      gravel flight and one garden held out for choosing checkpoints.
- [x] Short free trial on the CPU, scored beside the generic model on the gravel flight, the
      Binghamton dry-grass tiles, and both DRC images (the sand tiles turned out not to count).
- [x] Independent review of the builder, the comparison and the text; fix what it found.
- [x] Second free trial on the corrected set with another seed, choosing on PFM-1 alone.
- [ ] Size filter in the app, from the ground sample distance, with a count of what it hides.
- [ ] Decide on a paid run from that result (owner; cost shown first).

### Review

- Trial against the generic model within 1,000 proposals on DRC 3-1: PFM-1 9 of 18 against 1, other
  items 52 of 113 against 80. No clear gain on dry grass. Details and limits: `models/README.md`.
- **Corrected:** the sand tiles hold pasted copies of the training mines. The trial's 47 of 51 there is
  void, and the generic model's Binghamton result is 88 of 108, not 113 of 159.
- The review also found, now fixed with tests: five unlabelled items at photo edges, black lines
  in shrunken training mosaics that mostly marked photos with a mine, and four casings carrying
  half the checkpoint score (`train.py --select-class`).
- A 4 to 80 cm size filter cuts the generic model's proposals by about a third on 3-1 without hiding
  a labelled item.
- Second trial: PFM-1 in 3-1 within 1,000 proposals 15 of 18 against 1, other items 70 of 113
  against 80; still no gain on dry grass. Detections viewed by eye this time before reporting.
- Not done: a check on mines from another source.

## 2026-12-26 — Three longer runs on the drone-view set (rented GPU, approved: up to 3 hours, under $3)

Fixed before any result was seen:

- Three runs that differ only in the seed (1, 2, 3): 50 epochs, `--select-class PFM-1`, other settings
  default. Checkpoints are chosen on the gravel flight and empty garden only.
- Main result: the chosen checkpoint of each run, all three reported, never just the best one.
  Second: the final epoch of each run, because the choice rests on 14 mines and is noisy.
- Compared with the generic model at equal review effort (best 500, 1,000 and 2,000) on DRC 3-1 and
  19-1, on dry grass per tile, and at the app's 0.15 cut-off. Not on the lawn or sand tiles.
- Worth shipping beside the generic model only if all three runs find more PFM-1 in 3-1 within
  1,000 proposals and are no worse on 19-1 and dry grass.

- [x] Rent, train, score, download, delete the machine, remove its address from the allowed hosts
- [x] Find out why confidence fell during training: a fault in the library's loss, now fixed in
      `scripts/train.py` with a test
- [ ] Free trial with the fix and otherwise the settings of the second trial

### Review

- Fails the pass mark: PFM-1 in 3-1 within 1,000 proposals 9, 5 and 7 against 2, but worse than the generic
  model on dry grass in two of three runs, and fewer other items. The tables are in `models/README.md`.
- Confidence fell even on the training photos, which ruled out memorising, my first explanation.
- Cost $1.78 for about two hours, including 54 idle minutes after the session restarted.

## 2026-12-26 — Rescoring the paid models without their spoiled layer

Only the last decoder layer carries the loss fault: in run 1 the layer before it gives a median
confidence of 0.94 on training items and 0.89 on the gravel flight, against 0.03 and 0.02. Dropping
the last layer gives an ordinary two-layer RT-DETR that the app can load.

Fixed before any DRC or dry-grass result was seen:

- Per run, keep the saved epoch (first choice or final) with the higher PFM-1 AP50 on the gravel flight
  and garden, full size and shrunken averaged. Report all three runs.
- Same comparison and same pass mark as above. This is a second look at the same test images, so a
  pass needs confirming on imagery not used so far.

- [x] Choose, score, view the detections by eye
- [x] Finish the free trial with the fixed training (next section)
- [x] Do the same rescoring for the SULAND_v2 model: still 0 PFM-1 at 0.15, so its training photos, not
      the fault, are the main reason it fails on survey imagery

### Review

- The final epoch won in all three runs. At 0.15 the models now find 4 to 7 of 18 PFM-1 in 3-1 (generic: 2) and
  7 of 10 in 19-1 (generic: 4), with far fewer proposals, but little other ordnance.
- Fails the pass mark on dry grass in run 2, so nothing is added to the app.
- The upstream fault was already reported and fixed (transformers 5.18.0), so no report was sent. I had
  told the owner the newest release still had it, after reading only part of the file.

## 2026-12-26 — Short trials with the fixed training (free, CPU)

Trial 3 repeats trial 2 exactly (600 steps, seed 1) with the loss fault fixed. At 0.15 it finds 16 of 18
PFM-1 in DRC 3-1 (generic: 2), 9 of 10 in 19-1 (4) and 46 of 57 on dry grass (44), for a similar or smaller
number of proposals, and 53 of 113 other items in 3-1 (85). It meets the pass mark set above.

One short run proves little: earlier ones differed by 9 and 15 PFM-1. Fixed before running them:

- Two more runs with only the seed changed (2 and 3). All three are reported.
- Same pass mark, for all three: more PFM-1 than the generic model in 3-1 within 1,000 proposals, and no
  worse on 19-1 and at 0.5, 1, 2 and 5 proposals per tile on dry grass.

- [x] Run and score seeds 2 and 3
- [x] Owner decided 2026-12-26: add the seed 1 model to the app as a second detector (next section)
- [ ] Confirm on PFM-1 from another source

### Review

- PFM-1 in 3-1 within 1,000 proposals: 16, 12 and 14 of 18 against 2; in 19-1 9, 9 and 9 of 10 against 6.
- Strictly, only seed 1 meets the pass mark. Seeds 2 and 3 find 42 PFM-1 against 44 at 5 proposals per tile
  on dry grass, and match or beat the generic model everywhere else in it.
- Other items in 3-1 stay well below the generic model, so it can only be an addition.

## 2026-12-26 — Experimental second detector and size filter in the app

- [x] `MINEMARK_SECOND_MODEL` (off unless set): both detectors run on every tile. A place found by both is one
      candidate that keeps what each detector said. A missing second model stops the upload; it is never skipped.
- [x] Every candidate, the UI, and every export say which detector found it; the second is always called experimental
- [x] Record the second model's path and SHA-256 per image (schema 4; older sessions open unchanged)
- [x] Size in metres for GeoTIFFs in any CRS (the DRC mosaics are in degrees, so they had no scale at all) and for
      photos only when height and lens are measured, not assumed
- [x] Size filter, 4 to 80 cm, off by default: hides only pending candidates of known size, and says how many
- [x] `scripts/evaluate.py` always scores one model, whatever is configured for the app
- [x] Check on the real DRC images that the app gives the numbers in `models/README.md`
- [x] Independent review, full tests, pull request

### Review

- **Real images, through the app's own upload path:** 3-1 gives 2,414 candidates with 16 of 18 PFM-1 and 94 of 113
  others; 19-1 gives 926 with 9 of 10 and 14 of 21. Both match figures worked out separately from raw detections.
  With the size filter: 1,622 and 787 candidates, and no labelled item lost. Table in `models/README.md`.
- **The real screen was viewed** with the 3-1 session: 2,414 pending, 792 counted as hidden, sizes and detectors named.
- **Two independent reviews.** The first found faults in the screen, sizes, matching, exports and upgrade; the second,
  a recheck of those fixes, found six more, two of them made by the fixes. The serious one: when a list refresh
  failed, new candidates stayed missing while `p` said everything had been reviewed. All are fixed, each with a test
  except the README wording; the new browser tests were seen to fail with the fixes taken out.
- **Worth knowing:** Transformers only warns when weights are missing and fills them with random values. Both
  detectors now refuse such a model. A GeoTIFF whose coordinates do not fit its CRS is now exported as `unverified`.
- **Tests:** 46 pipeline, 13 browser, 45 training and data-set; ruff clean.
- **Still open:** PFM-1 from an independent source; real DJI photos (sizes and positions for photos are tested on
  made-up metadata only); a person checking the 131 boxes in 3-1; whether to publish the second model's weights.

## 2026-12-26 — Run the GeoTIFF tests in CI; look for PFM-1 imagery from another source

- [x] CI installs the `geotiff` extra, so the 10 tests it skipped run, and lists anything still skipped
- [x] Search for survey-like PFM-1 imagery not made by the Binghamton / Demining Research Community group, to test
      the second detector on. Evaluation only. Check origin, licence and real pictures before recommending any
- [x] Test seed 1 on butterfly mines we already hold from another source: SULAND_v2 `data-ood/val` (USA), shrunk to
      imitate survey height. Test only. **Fixed before the run (2026-12-26):**
      - Main figure: PFM-1 boxes in US4 to US10 (camera pointing down), `--scale 0.146` (mines about 30 px), app tiles.
      - Generic and seed 1 compared at 0.15 and at equal review effort: the best 0.5, 1, 2 and 5 proposals per frame.
      - Seed 1 is confirmed only if it finds more PFM-1 than the generic model at equal effort at most of those levels.
      - Also reported, whatever they show: PMA-2, US1 to US3, `--scale 0.075`, and false alarms on frames without mines.
      - Limits known beforehand: handheld video, so frames repeat a few mines and are not aerial images.
- [x] Test on the two sets the search found usable: "honors thesis" phone photos (CC BY 4.0; mines in several colours)
      and phartmann04 (CC0; bright green replicas). Test only. **Fixed before any detector saw them (2026-12-26):**
      - Photos are sorted by camera angle, ground and scene in two separate passes that see no detector output. Main
        set: thesis photos both passes call steep, with a recognisable mine. Green set: one frame per video, steep ones.
      - Size as in a survey: thesis photos unchanged (mines about 43 px), green frames shrunk to 43 px; both packed 2 x 2
        into 1024 px mosaics, so the app's tiling and resizing apply.
      - Generic and seed 1 compared at 0.15 and at the best 0.5, 1, 2 and 5 proposals per photo. Seed 1 passes if it finds
        more PFM-1 at three or more of the four levels in the main set. Bare ground (soil, sand, gravel, paving) is
        reported separately because the DRC gains were there. Results are also given per scene: repeats are not
        independent.

### Review

- **CI:** 104 tests run on GitHub, none skipped (it was 94 and 10 skipped).
- **Search:** seven agents, 44 leads. Two sets usable now, neither from a drone; one ideal drone set without a licence.
  Table in `data/README.md`.
- **Seed 1 failed both main tests set beforehand:** SULAND_v2 USA at 30 px (behind at all four levels) and the thesis
  photos (behind at all four). It passed on the green replicas.
- **The thesis test missed its planned size.** The median of 43 px was for all photos; the ones looking down were taken
  closer. Shrunk to 43 px it is ahead at all four levels, and the lead grows as mines get smaller. That repeat was
  decided after seeing the result, so it is a finding to confirm, not a pass.
- **Checks:** the SULAND_v2 run reproduces the recorded generic recall (67.8% and 36.2%); boxes and misses were viewed;
  the two blind sorting passes agree on 95% of camera angles and 99% of grounds; ranges are resampled by scene.
- **Next:** ask the owner of Luca207/original_landmines for a licence; test there at once if granted.

## 2026-12-26 — Test the second detector on MineInsight (Royal Military Academy, Belgium)

- [x] Track 1 and 2, sequence 1, RGB, from a ground robot: 15 PFM-1 that look like inert originals, dark, mostly hidden by
      autumn leaves, seen at a slant. CC BY-NC-SA 4.0: test only, images stay out of the repository.
      **Fixed before any detector ran (2026-12-26), after viewing the pictures and labels:**
      - Every 30th frame, original size, app tiles. PFM-1 count when the box is at least 20 px and clear of the edge.
        PFM-1 no. 31 is at most 10 px, so it drops out: 14 mines.
      - Main figure: for each mine, the share of its sampled frames in which it is found (IoU 0.5), averaged over the 14
        mines, in the best 1, 2, 5 and 10 proposals per frame. Seed 1 passes if it is ahead at three or more of the four.
      - Ranges are resampled over mines, since frames repeat them. Also reported: both detectors together at 0.15 against
        the generic model at the same effort, and the other items (bottles, cans, other mines).
      - Not a survey: a leaf-covered forest floor near the ground. Low scores for both are expected.
- [x] Luca207/original_landmines: the user asked the owner on 2026-12-26 for permission to test and train; checked daily.
      If granted, test on all 131 photos before any training. Granted on 2026-12-31 (last section).

**Review (2026-12-26):** seed 1 fails: 0 / 0, 0 / 0, 0 / 0 and 0 / 1 views at 1, 2, 5 and 10 per frame. The generic model is
no better, so this scene is beyond both rather than a comparison between them.
- **Checks:** proposals and labels were viewed together; a looser match and leaving out tile-sized boxes do not change
  the conclusion; the final frames were measured before the run (median 39 px).
- **Consequence:** the second detector stays experimental and off. Hidden mines among leaves are a stated limit.

## 2026-12-26 — Search for other open drone surveys

- [x] Search for mines and munitions, surveyed DJI photos, plain ground and small objects; check each at its source.
- [x] Run the app's own position code on the real photos found.
- [x] Fix the position faults below; measure accuracy on the orchard.
- [x] Measure accuracy on EuroSDR (59 points, targets must be clicked).
- [x] Count false alarms on dry ground (GeoNadir, Kalahari) for both detectors (2026-12-27, below).
- [x] Ask whether the ROCX 2025 data is out and includes colour drone photos. It is: the user found it on 2026-12-27 (below).

**Review (2026-12-26):** results are in `data/README.md`. No new PFM-1 survey, but the first real test of map positions:
- DJI photos are read without warnings, with plausible height, heading and scale (EuroSDR, pistachio orchard).
- **Autel photos:** height and heading are stored under `drone:`, and the app reads only `drone-dji:`. It falls back to
  height above sea level. Over 35 listed targets the median error is 110 m, at most 197 m. It does warn and marks them unverified.
- **Tilt:** with those tags read, the median error is still 8.3 m, because a camera tilted 10 degrees counts as straight down
  and gives no warning.
- **Slopes:** the app uses height above take-off as height above ground and gives no warning. The size of the error was
  not measured yet at this point (see the next section). It also changes the size estimate, so the 4 to 80 cm filter could hide real mines on sloping ground.

## 2026-12-26 — Fix photo positions on real drone photos

- [x] Read Autel tags; allow for tilt; stop trusting height above take-off as height above ground.
- [x] **Found while fixing:** some mapping flights report the gimbal as rolled 180 degrees with its heading reversed
      (Mavic 3E and Matrice P1 photos here). The app ignored it and mirrored every marker through the photo centre.
- [x] Check the fix on real photos and by independent review; open a pull request.

**Review (2026-12-26):**
- **How the last two were settled:** matching the ground between consecutive Mavic 3E photos gives the true direction and
  scale. The top edge faced 88 degrees where the app used -90, and a pixel covered about 16 mm where it used 5 to 6 mm.
- **Autel, 35 surveyed targets:** median error 110 m before, 0.7 m after (at most 1.2 m), with level ground confirmed.
- **DJI with ordinary GPS, orchard:** 10 sightings of 5 targets are 0.3 to 4.1 m off, median about 3 m, read by eye from
  crops. These photos were straight down, so the fix does not change them.
- **Two reviewers** checked the geometry against their own derivation (1,775 random pixels agree) and found six more
  problems, now fixed with tests: the map picture did not follow the tilt, cropped or zoomed photos were not flagged,
  a roll was ignored without a gimbal heading and below 3 degrees, height settings were read when a queued photo was
  processed and not when it was uploaded, and two texts were wrong.
- **Consequence for users:** ordinary DJI photos are now "unverified" with sizes unknown until the operator sets the height
  above ground or confirms level ground. That is deliberate.
- **Known and left:** photos saved in a narrower format than the sensor (16:9 on a Phantom 4 Pro) get a scale about 5% too large.

## 2026-12-27 — Accuracy on the EuroSDR quarry, and v0.1.1 release notes

Rules set before any result was seen. The position code stays as it is in `a62ae4a` for the whole measurement.

- [x] Photos: Phantom 4 RTK flights with and without RTK, and the P1 flight whose gimbal reports a 180 degree roll. All
      three are independent of the photos used while fixing. Keep every target seen in every photo read, not a selection.
- [x] Find the target discs in crops without using the app's own prediction, and check names against the cards.
- [x] Report horizontal error (median, 90th percentile, worst) per flight for: v0.1.0, today's code with level ground
      confirmed (which is false at this site), and today's code with the true height above each target. The last one separates the
      effect of slope from everything else.
- [x] Report the scale error, because it drives the 4 to 80 cm filter, and whether each photo is flagged by default.
- [x] Count targets that could not be found. Independent review of the measurement before publishing numbers.
- [x] Draft v0.1.1 release notes and version bump for the user to review. Nothing is published without them.
- [x] Correct lens distortion with the calibration stored in each photo (`DewarpData`): next section.

**Review (2026-12-27).** Median error in metres. "Level" is today's code with level ground confirmed, "true" uses the real
height above each target. The false picks two independent checkers found are taken out.

| Photos | Views / targets | v0.1.0 | Level | True | True + lens calibration |
|---|---|---|---|---|---|
| P4 RTK, straight down | 1,597 / 58 | 6.8 | 6.8 (max 37.0) | 2.6 (p90 8.2, max 18.2) | 1.5 (p90 2.4, max 4.8) |
| P4 RTK, tilted 20 degrees | 254 | 27.5 | 7.3 | 2.3 | |
| P4 RTK, tilted 45 degrees | 45 / 17, the nearest 8% | 53.3 | 6.4 | 1.8 | |
| P1, roll 180 | 27 / 7 | 33.5 | 2.3 | 2.2 | |
| P1, roll 0 | 18 / 6 | 2.1 | 2.1 | 2.6 | |
| P4, ordinary GPS, straight down | 1,486 / 58 | 5.6 | 5.7 (max 34.2) | 2.4 (p90 6.1, max 18.7) | 2.7 (p90 5.0, max 14.5) |

- **The roll and tilt fixes hold on photos not used to make them.** The P1 rows rest on 7 targets: a check that the half
  turn is read correctly, not a precise figure.
- **Tilted rows flatter the app**: small, far discs were missed. Over all targets in view the checkers estimate about 10
  (level) and 3 (true) at 20 degrees, and 25 to 29 and 7 to 11 at 45 degrees. Tilted photos stay unverified either way.
- **Slopes:** the ground was 0.92 to 1.43 times as far below the camera as the app assumed. By default all photos are
  unverified with unknown size; confirming level ground wrongly removes that warning while errors reach 37 m.
- **New fault, lens distortion:** with the true height, the error grows from 0.7 m near the centre to 10.8 at 60 to 70 m and
  15 beyond. The camera's own calibration cuts these to 2.3 and 3.0. A bend fitted from the targets alone agrees with
  it (k1 -0.278 against -0.268). Discs near corners measure 16 to 22% too small. The Mavic 3E stores a calibration too, also
  marked uncorrected; it implies about 7 m at the corners from 55 m up (calculated, not measured).
- **With ordinary GPS** the calibration helps only from about 40 m out (9.0 to 4.2 at 60 to 70 m) and is
  slightly worse in the middle, where GPS drift dominates. These picks were not checked by eye.
- **Limits:** one site, one flight for each row, 58 targets seen many times. Resampling whole targets gives 5.6 to 8.0
  for the 6.8. GF8 is left out: the sheet lacks its coordinates.
- **Mistakes caught in the measuring:** crops that cut off photo corners (first medians 5 instead of 6.8), name cards and
  stones taken for discs, and neighbouring targets mixed up.

## 2026-12-27 — Lens distortion fix

- [x] Undo lens bend for positions, sizes, map outline and the photo drawn on the map, from `DewarpData` with `DewarpFlag` 0.
- [x] Flag photos with no usable record. Give no size beyond half the centre-to-corner distance: on a Phantom 4
      RTK sizes read up to 10% too small there.
- [x] Flag positions in sessions from development builds (schema 5) as older.
- [x] Tests against a projection written separately; corners included.
- [x] Score the EuroSDR targets again with the app's own code, and check a second camera without surveyed points.
- [x] Independent review, then a pull request for the user to merge.

**Review (2026-12-27).** Median error in metres with the app's code after the fix, on the same sightings as above:

| Photos | Level, before | Level, after | True, before | True, after |
|---|---|---|---|---|
| P4 RTK, straight down | 6.8 (max 37.0) | 4.5 (max 24.9) | 2.6 (max 18.2) | 1.5 (p90 2.4, max 4.8) |
| P4 RTK, tilted 20 degrees | 7.3 | 5.5 | 2.3 | 1.6 |
| P4 RTK, tilted 45 degrees, nearest targets | 6.4 | 6.3 | 1.8 | 1.8 |
| P4, ordinary GPS, straight down | 5.7 (max 34.2) | 4.4 (max 25.8) | 2.4 (max 18.7) | **2.7, worse** (max 14.5) |
| P4, ordinary GPS, tilted 20 degrees | 6.4 | 5.1 | 3.2 | **4.3, worse** |
| P4, ordinary GPS, tilted 45 degrees | 5.7 | 5.7 | 2.4 | **3.0, worse** |
| P1 (no calibration in the photo) | 2.3, 2.1 | unchanged | 2.2, 2.6 | unchanged |

- The worse rows are one flight with ordinary GPS whose position drifts by metres; there the bend had partly hidden the
  drift. Its picks were not checked by eye. The RTK flight, where drift cannot hide anything, improves or stays level.
- The fault was found on these photos, so they are not an independent test of the idea. The correction uses the camera's
  numbers only, nothing fitted to the targets.
- **Mavic 3E, no surveyed points:** three overlapping photos of another site were matched in pairs. Fitting one flat
  surface leaves a median misfit of 8.5, 7.5 and 14.8 px as taken, 5.6, 4.5 and 6.8 px with the bend removed, and 12.6, 11.8
  and 22.9 px with it applied the wrong way. The ground there is not flat, so some misfit remains.
- **Two independent reviewers** agreed with OpenCV to 2e-10 and found one serious fault: of the two real Phantom 4 RTK calibrations
  at hand, one was refused for the whole photo because its formula stops 40 pixels short of the corners. Such photos are
  now corrected; the last few pixels take the last position the formula reaches, and give no size. No surveyed points were
  available for that drone. They also found safeguards without tests; the ones that matter now have one.
- **A third reviewer** found that sizes meant nothing in the outermost corners of that second drone's photos: a 40 cm disc
  read 1.9 m, and the size filter could have hidden a mine. No size is given now where the lens squeezes shapes to under 0.6
  (1.4% and 2.5% of the two Phantom 4 photos, 0.04% of a Mavic 3 one). Elsewhere a disc reads at most 19% too large.
- The corners of a Phantom 4 photo tilted 45 degrees now look 82 to 83 degrees from straight down, so the limit beyond which
  there is no position went from 80 to 85. Flatter photos have positions but are not drawn on the map.
- The Mavic 3 files here all carry the same numbers, across three drones and two models, so differences between drones
  are not corrected there. The two Phantom 4 RTKs each have their own.
- **Cost of being honest:** Phantom 4 Pro, P1 and Autel photos record no lens data, so they are always unverified now, even
  though 35 Autel targets were 0.7 m off. No photo marked as corrected in the camera (`DewarpFlag` 1) was available to test.

## 2026-12-27 — A release button

The user asked for it because cloud sessions may not create releases.

- [x] `.github/workflows/release.yml`: started by hand from main only, runs the full tests, then publishes. Refuses when the
      notes are missing, still marked as a draft, or lack the safety statement, and when the version already has a tag.
- [x] `scripts/release_notes.py` prepares the notes (GitHub shows every line break, so wrapped lines are joined), with tests.
- [x] First real run: the user published v0.1.1 with it on 2026-12-27, 11:20 AM CST. Tag on `ca888f4`, notes identical to the
      approved text, and the published source starts as 0.1.1 when installed the documented way (`pip install -e .`). Found then: a plain
      `pip install .` leaves out `frontend/` and cannot start, in v0.1.0 as well.

**Review (2026-12-27).** actionlint and all 173 tests pass. The workflow's shell steps were run against a stand-in for GitHub: they
publish once, and stop when the tag exists, when the lookup fails, and when GitHub refuses. That run found that a refused
release was at first shown as done, because a pipe hid the failure; fixed.

## 2026-12-27 — Plain install

- [x] `pip install .` now brings `frontend/` along; before, the app could not start that way (v0.1.0 and v0.1.1).
- [x] `scripts/check_install.py` starts an installed copy; CI runs it on a plain install. It fails on the v0.1.1 wheel.

## 2026-12-27 — False alarms on dry ground, both detectors

Rules set before any detector ran on these pictures.

- [x] **Ground:** open mosaics without known mines, none used in training: GeoNadir 7879 and 8062 (red stony ground, Australia),
      577, 587 and 862 to 864 (US desert), and the three Kalahari mosaics. A mosaic that cannot be read is named, not replaced.
- [x] **Sample:** 60 windows of 1024 px per mosaic at its own resolution, placed at random with a fixed seed, only where the
      whole window has data. Everything in them counts, vehicles and markers too.
- [x] **Run:** the app's own detection and size code, 0.15 cut-off, generic model and seed 1.
- [x] **Report** per mosaic: candidates per tile and per hectare for the generic model, the second one, and both together, with and
      without the 4 to 80 cm filter; share of tiles without any. Ranges by resampling tiles.
- [x] **Bar:** with the filter on, both detectors together give at most 2.1 times the candidates of the generic model alone in
      at least half of the mosaics. That is the worse of the two DRC images (1.8 and 2.1 times).
- [x] Also shown, not part of the bar: the second detector at higher cut-offs, beside the PFM-1 it still finds in the DRC images.
- [x] View the strongest candidates and a random sample, and say what they are.
- No mines are here, so this says nothing about finding them.

**Review (2026-12-27):** the bar is missed: two of ten mosaics, five needed. All ten were readable. Results in `models/README.md`.
- **Checks:** a second count written separately gives the same totals; candidates were viewed for every mosaic; the photo comparison was
  redone with the app's own merging code and then matches the recorded 68 against 58.
- **Consequence:** the second detector stays experimental and off by default. Its cut-off stays at 0.15: raising it looked free on the DRC
  images but loses the gain on unrelated photos.

## 2026-12-27 — Retrain the second detector with dry ground

Goal: fewer false alarms on dry ground without losing PFM-1. Rules set before any training.

- [x] **Pictures:** 40 windows of 1024 px from each of 11 GeoNadir surveys (CC BY 4.0) of red sand, spinifex, clay, gravel, rock and
      steppe: 59, 62, 64, 66, 3681 (Australia), 12810, 15851, 17816 (Arizona), 9875 (California), 18167 (Argentina), 20161 (Lesotho).
      None within 100 km of a mosaic on which false alarms are counted; the builder refuses those mosaics.
- [x] **Set:** `scripts/build_drone_set.py` with `--background dry=...` and `--empty 450`: dry ground is half of the pasted and half of the
      empty images. Real photos, validation, pasted total and everything else as before.
- [x] **Training:** exactly the settings of seeds 1 to 3 (600 steps, generic model as the start, best epoch by PFM-1 on the gravel
      flight). Three seeds, all reported, since seeds differ. The one with the best gravel score is judged, as before.
- [x] **Pass, both needed**, generic model plus the new one at 0.15:
      - Dry ground: at most 2.1 times the generic candidates on at least five of the ten mosaics (4 to 80 cm), as before.
      - PFM-1 kept: at least 14 of 18 in DRC 3-1 and 8 of 10 in 19-1, at least 47 of 57 on dry grass, and on the thesis photos a lead
        over the generic model at equal effort of at least 6 at 30 px and 5 at 43 px (half of seed 1's).
- [x] Also shown: other items, seeds 1 to 3 of the old set on the dry mosaics, and the strongest candidates viewed.
- If it passes it replaces seed 1 as the recommended second detector, still experimental and off by default.
- [x] **Added after the scores were seen, rule set before running:** old seed 3 happens to meet every limit above on the test images, but
      it was noticed among six models there, so that proves nothing. Count false alarms for old seeds 1 to 3 on the 440 windows of the
      11 surveys above, which none of them was trained on. Seed 3 holds up if it stays at or under 2.1 times the generic candidates
      on at least 6 of the 11.

**Review (2026-12-27): failed, seed 1 stays.** Table and limits in `models/README.md`.

- Reference check first: the generic model and seed 1 gave the recorded counts again on all ten mosaics and the thesis photos.
- Judged run 3 (best gravel score, 0.487): 2 of 10 mosaics within the limit, 5 needed. PFM-1 kept: 14 of 18, 9 of 10, 47 of 57,
  leads of 10 and 13. Runs 1 and 2 fail as well (2 and 4 mosaics; run 2 also loses PFM-1).
- The three new runs differ from each other more than from the old ones, so the dry pictures made no visible difference.
- Old seed 3 held up on the 11 surveys it was not trained on (8 of 11, 6 needed), but so did seed 1 (6 of 11). Seed 1 at a cut-off of
  0.17 to 0.20 gives the same trade, so there is no reason to switch.
- Not done: longer runs, other mixes, or a checkpoint score that counts false alarms.

## 2026-12-27 — Test on ROCX 2025: PFM-1 from another source, seen from a drone

The user found the [landmine story](https://storymaps.arcgis.com/collections/90b818e2ac2f4844bf1714142d446257?item=10). It offers an RGB
mosaic of the mine field (DJI Mavic, 10 September 2025, 4.34 mm per pixel) and GPS points for all 110 printed PFM-1 (50 green, 60
brown), some under plants. A PFM-1 is about 28 px long. No licence is stated: test only, no training, nothing redistributed.
Looked at before these rules: crops round the points of regions 2 and 4, to check that points and picture agree (they do, to about
10 cm). No detector had run.

- [ ] **Run:** generic model and seed 1 on the whole mosaic with the app's own code, 1024 px tiles, 0.15 cut-off, 4 to 80 cm filter.
      Only candidates inside the marked field (corner points R0 to R5) count.
- [ ] **Found, main measure:** centre of a candidate within 15 cm of the recorded point, after one common shift for the whole field, taken
      from the drawn boxes and not from detections. Luck is measured by moving all points at random and is reported beside it.
- [ ] **Found, second measure:** overlap of at least 0.5 with a box drawn by two annotators who see no detections, only for
      mines they can see. This also says how many of the 110 are visible at all.
- [ ] **Pass for seed 1:** generic plus seed 1 finds at least 10 more of the 110 PFM-1 than the generic model alone with the same number of
      candidates in the field.
- [ ] Also shown, whatever the outcome: colour, cover, region, the five other munitions, the eleven pieces of litter, seeds 2 and 3,
      the three dry-ground runs, and the strongest false alarms viewed. Seed 1 is judged; no model is chosen on this field.

**On hold (2026-12-27):** the user decided that nothing about the outcome is published until the data's owners answer about terms. Do not add
results, pictures, positions or labels from ROCX 2025 to this repository, a pull request or a release before that.

- [x] The user sends the question about terms (sent 2026-12-27; waiting for the answer).
- [ ] After the answer: publish the result as the terms allow, good or bad.

## 2026-12-27 — Train the second detector on PFM-1 of more colours and sources

Goal: find PFM-1 that do not come from the group that supplied the training photos. So far all training mines did. The user agreed to use two
sets that were test sets until now: the "honors thesis" photos (CC BY 4.0) and phartmann04 (CC0). They are no longer tests.
**Rules set before any training:**

- [x] **Photos:** only those looking steeply down, sorted earlier in two passes that saw no detections: 121 thesis photos (80 scenes) and 32 green ones. 20
      thesis scenes (27 photos) and 6 green ones are held out for choosing checkpoints. 21 training photos are left out: a white paper tag on the
      mine gives it away (19), or the cut-out is broken (2).
- [x] **Set:** `scripts/build_drone_set.py --phone`, with the dry ground of the last run: each phone photo in three directions, and half of the
      pasted PFM-1 cut out of these photos, three quarters of them repainted in olive, brown, sand, grey or green. The rest as before.
- [x] **Training:** the settings of the earlier seeds (600 steps, generic model as the start). Best epoch by PFM-1 on the held-out photos, now
      gravel plus phone. Three seeds, all reported; the one with the best score is judged.
- [x] **Pass, all three needed**, generic model plus the new one at 0.15 (checked; **failed**, whatever rule 1 says):
      1. ROCX 2025, another source seen from a drone: at least 10 more of the 110 PFM-1 than the generic model at the same effort, the rule
         set for seed 1. The outcome stays private until the owners answer about terms.
      2. Dry ground: at most 2.1 times the generic candidates on at least five of the ten mosaics, as before.
      3. Old finds kept: at least 14 of 18 in DRC 3-1, 8 of 10 in 19-1 and 47 of 57 on dry grass.
- [x] Also shown: SULAND_v2 USA at 30 px, other items, and the strongest candidates viewed.

Limits known beforehand: the plan was made after the ROCX run was seen, so ROCX is not a fully blind test of it; the held-out phone photos show the same few
mines as the training ones; the thesis photos may come from the college that filmed SULAND_v2 USA. If it passes it stays experimental and off by default.

**Review (2026-12-27):** run 2 had the best validation score (0.482 against 0.454 and 0.463) and is the one judged.

- Rule 1: checked; the outcome is kept private until the owners answer. Rule 2: **failed**, 3 of 10 mosaics (5 needed). Rule 3: passed, 14 of
  18, 9 of 10 and 49 of 57. All three were needed, so it fails whatever rule 1 says. Seed 1 stays the recommended second detector.
- Better than seed 1 on two counts: 954 added candidates on dry ground against 1,564, and 107 of 113 other items in DRC 3-1 against 94. No
  gain on PFM-1 in the DRC and dry-grass images. Numbers and limits: `models/README.md`.
- The mosaics for the SULAND_v2 check were reused from the earlier run; the script first reproduced the stored generic results.
- Next: run 2 with a cut-off of 0.20 on dry ground that no run has seen (below).

## 2026-12-27 — Run 2 at a cut-off of 0.20, on dry ground no detector has seen

Question: does run 2 of the phone-photo training stay within the false-alarm limit at 0.20? That cut-off was picked after seeing the ten test
mosaics, so they cannot answer it. The user agreed to this test. **Rules set before looking at any candidate picture:**

- [x] **Places:** open drone mosaics with a stated open licence, 3 to 9.5 mm per pixel, at least 100 km from the ten test mosaics and the 11
      training surveys and 20 km from each other, one per place. Chosen by eye from overview pictures, before any detector runs, for mostly bare or thinly covered dry
      ground (sand, gravel, stones, clay, steppe). Not beaches, crops, lawns or towns. Aim for 12, at least 8. If fewer are found, the
      test is reported as not possible.
- **Chosen before any detector ran.** Of 97 places viewed (96 GeoNadir surveys and one Zenodo mosaic), two reviewers who saw only pictures and the
      criteria above rated the 96. Seven are clearly dry ground: GeoNadir 2506, 8042, 10962 (Australia), 16520 (Mexico), 17441 (Arizona), 4369
      (Washington State), and the [Nima gravel fan, Tibet](https://zenodo.org/records/4899184), found later and viewed only by the author of
      this test. To reach 12, the best of those that both reviewers put at 50% or more bare dry ground, without towns or streams: 7880 (Australia),
      17733 (New Mexico), 18908 and 19027 (South Africa), 20897 (Texas). Six of 12 must hold; the seven clear ones are also shown alone.
- [x] **Sample:** as before: 60 random windows of 1024 px per place with the same fixed seed, only where the whole window has data. A place that
      cannot be read or has no room for 60 windows is named and replaced before any detector runs, never after.
- [x] **Run:** the app's own detection, merging and size code. Generic model at 0.15 plus run 2 at 0.20, 4 to 80 cm.
- [x] **Pass, both needed:**
      1. at most 2.1 times the generic candidates on at least half of the places, the limit used so far;
      2. fewer added candidates in total than seed 1 at 0.15, the detector it would replace.
- [x] Also shown, not judged: seed 1 at 0.20, run 2 at 0.15, runs 1 and 3 at both, added candidates per tile, and the strongest candidates
      viewed. A second count is written separately.
- If it passes, run 2 at 0.20 becomes the recommended second detector, still experimental and off by default.

Limits known beforehand: there are no known mines here, so this tests false alarms only. What run 2 still finds at 0.20 was seen before this test.

**Review (2026-12-27): passed.** 10 of 12 places within the limit (6 needed), 7 of the 7 clear ones. 1,013 candidates added against 2,950 for seed 1
at 0.15. Table and limits in `models/README.md`.

- **Checks:** the runner first gave exactly the recorded result on an old mosaic; all 12 places gave 60 windows, so none was replaced; a second
  count without the app's merging code gives the same totals; the strongest marks were viewed at every place.
- The builder now refuses these places as training background.
- [x] Next, if the user agrees: a separate cut-off for the second detector in the app (they agreed; next section).

## 2026-12-27 — A separate cut-off for the second detector

- [x] `MINEMARK_SECOND_CONF`, off by default: without it the second detector uses the main cut-off, as before.
- [x] A cut-off outside 0 to 1, or not a number, stops the app. Before, `MINEMARK_CONF=20` would have found nothing without a word.
- [x] `/api/config` reports both cut-offs.
- [x] Tests for each cut-off on its own detector, the default, zero and bad values; README, `models/README.md` and `AGENTS.md`.
- [x] The real app with run 2 at 0.20: same candidates as the recorded test on 20 of 20 pictures (67 in total).

**Review.** No change for anyone who does not set it. Exports give each candidate's confidence and the model checksums, but not the
cut-offs used, for either detector; that was so before and is not changed here.

**Reviewed before the pull request** by three independent readers (code, numbers, what becomes public). No test result changed. Fixed:

- [x] The builder did not refuse the Nima mosaic under its real file names, nor the Kalahari ones. It does now.
- [x] The review page's slider stopped at 0.05, so candidates from a lower cut-off were counted but could not be shown. It now goes to 0.
- [x] Two phone photos with the same name in different folders overwrote each other. The builder now refuses them; the set used had none.
- [x] Tests that would have passed with the cut-off settings, or the phone photo safeguards, broken.
- [x] Pixel sizes of the unseen places came from the catalogue; now read from the images. 96 surveys were viewed, not 97.

## 2026-12-31 — Test on drone photos of PFM-1 from another source (Luca Nicolae, CC BY 4.0)

The owner agreed to testing and training on 2026-12-31 and added the licence. 131 photos from above, 464 boxes, three days in October 2024 and January
2025. **Fixed before any detector ran (2026-12-31), after viewing every photo and box:**

- [x] **Mines:** 462 boxes. Two are left out: a pale stone and a bright turquoise object. The boxes vary in tightness, so the length of a mine in
      each photo (31 to 139 px) was measured from its outline, and by eye in five photos where the outline failed.
- [x] **Size:** each photo is shrunk so that a mine is 30 px long, about 4 mm per pixel, as in a survey. Then the app's own detection and merging.
- [x] **Found** means: the middle of a candidate lies in the box, and its longer side is 0.5 to 2 times the mine's length. One candidate per mine.
- [x] **Judged:** the recommended pair, generic model at 0.15 plus run 2 at 0.20, against the generic model alone with the same total number of
      candidates (its strongest ones, down to 0.01). No size filter.
- [x] **Pass, both needed:** the pair finds at least 23 more of the 462 (5%), and it is ahead in at least four of the six flights (A to F,
      starting 8 October 20:26 and 20:38, 20 October 23:02, 11 January 21:52, 22:01 and 23:02 in the file names). If the generic model alone already finds 95%, there is no room to compare; that is reported as such, not as a pass.
- [x] Also shown, not judged: mines at 20 and 43 px and the photos unshrunk; seed 1 at 0.15 in place of run 2; overlap of at least 0.5 with the box;
      the 4 to 80 cm filter; candidates per photo; missed mines and strongest false alarms viewed. A second count is written separately.
- No training on these photos before the result is recorded. If they are used for training later, they stop being a test.

Limits known beforehand: nearly all the mines have one pale blue colour that stands out on most of this ground, so the figures will flatter any
detector. The same few mines recur from photo to photo. Photos taken low and shrunk are sharper than ones taken at survey height.

**Result (2026-12-31): passed, both rules.** Full table in `models/README.md`.

- At 30 px: the pair 438 of 462, the generic model alone 376 with the same 7,405 candidates (62 more; 23 needed), ahead in six of six flights (four needed).
  The generic model is at 81%, below the 95% that would have left no room to compare.
- At 20 px 408 against 303, at 43 px 454 against 419, unshrunk 451 against 411 (21,991 candidates).
- Overlap of at least 0.5 goes the other way, 193 against 210: the labels are typically 1.43 times as long as the mine, so closely fitting marks fail.
- By luck alone (labels moved to random places) either side would find about 3.
- Second count, written separately: the same totals. It also pointed out the uneven gain (30 of the 62 in flight C) and the shrinking lead at larger sizes.
- None of these photos were in run 2's training set (checked against its source list and by comparing pictures).
- All 24 missed mines and the 35 strongest false alarms of run 2 viewed.
- The background run reached its two-hour limit before the last two extra sizes; they were started again and finished at 9:40 PM CST. The judged sizes were complete.
- **Next:** the user decides whether these photos may be used for training, which would end their use as a test.
