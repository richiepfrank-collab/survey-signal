# Survey Signal

**Open-source aerial threat-signal triage.** Upload drone imagery → AI flags candidate surface objects → a human analyst confirms or rejects each flag → export a georeferenced hazard map (GeoJSON/KML) and survey report for accredited mine-action teams.

> ⚠️ **[Read the disclaimer](DISCLAIMER.md).** Survey Signal is a survey-assist research tool. It does not detect buried mines, it does not achieve humanitarian-clearance reliability, and it must never be used to declare land safe. Humans stay in the loop by design.

Built for [OpenAI Build Week](https://openai.com/build-week/) with Codex. Apache-2.0.

## Build Week: how Codex was used

Survey Signal was built and meaningfully extended during Build Week in Codex. Codex
was used to design and implement the FastAPI workflow, bounded-window GeoTIFF
ingest, local-only RT-DETR inference adapter, human review UI, georeferenced
exports, automated tests, data/model provenance, and this documentation.

The engineering trail is intentionally public: see the dated
[Codex build log](docs/codex-log.md), the governed
[task record](tasks/todo.md), and the [submission draft](SUBMISSION_DRAFT.md).
Before submitting, the entrant must verify that the required GPT-5.6 usage and
the `/feedback` Codex Session ID are correctly represented in Devpost; do not
make a claim that the session evidence cannot support.

## Why

Drone RGB imagery + AI detects ~95% of surface-laid ordnance in peer-reviewed field benchmarks, and runs operationally at scale in Ukraine — on proprietary platforms. The most mine-affected low-income countries have no access to this capability. Survey Signal is the open, offline-capable version.

## Quickstart

```bash
git clone https://github.com/richiepfrank-collab/survey-signal && cd survey-signal
pip install -e .
MINEMARK_MODEL=/absolute/path/to/local-model-directory minemark serve
```

Upload GPS-tagged drone JPEGs or PNGs, review detections on the map (keys: **y** confirm / **n** reject / **u** unsure / **p** next pending; the header counts every candidate and says how many pending ones the confidence slider is hiding), then export GeoJSON, KML, or an HTML survey report. Detection runs in the background with a per-image progress bar, so you can keep reviewing while a large orthomosaic is processed; tiles outside the orthomosaic's valid area are skipped. GeoTIFF orthomosaics are also supported after `pip install -e ".[geotiff]"`.

Survey Signal will not download a model at runtime. Stage approved detector weights locally, then start it with `MINEMARK_MODEL=models/rtdetr-r18vd minemark serve`. This preserves the offline operating model and makes the exact model used in a survey traceable. The development baseline is Apache-2.0 RT-DETR-R18, a generic COCO proposal model—not an ordnance detector. See [models/README.md](models/README.md).

For GeoTIFF imagery, install the optional local reader first:

```bash
pip install -e ".[geotiff]"
python scripts/stage_model.py --repo PekingU/rtdetr_r18vd --out models/rtdetr-r18vd
MINEMARK_MODEL=models/rtdetr-r18vd minemark serve
```

## Second detector and size filter

**Experimental second detector.** In the two DRC survey images tested, the generic baseline finds
only 6 of 28 PFM-1 "butterfly" mines at the default cut-off. It does much better on lawn and dry
grass, where a second model adds little. A second model can run beside it:

```bash
MINEMARK_MODEL=models/rtdetr-r18vd MINEMARK_SECOND_MODEL=models/pfm1-second-detector-run2 \
  MINEMARK_SECOND_CONF=0.20 minemark serve
```

`MINEMARK_SECOND_CONF` is the second detector's own confidence cut-off; without it, it uses the main one
(`MINEMARK_CONF`, 0.15). Both apply to images uploaded afterwards, and a value outside 0 to 1 stops the app from
starting. The recommended second model, "run 2", was tested at 0.20: on 12 dry places without known mines it added
about a third as many extra candidates as the earlier one, "seed 1", did at 0.15.

Both look at every tile, so detection takes about twice as long and there are more candidates to
review. A place found by both is one candidate. The review panel and every export say which
detector found each candidate, what each one called it, and which images the second one looked at,
and always mark the second as experimental. On resized phone photos of mines from other sources seed 1
helped where mines were small in the picture (about 20 to 43 pixels long), not where they were
larger, and showed no clear gain on grass at that size. Neither detector found dark mines part hidden by autumn leaves:
of 115 views, the two together found 5 (also seed 1). On 131 drone photos from another source (by Luca Nicolae,
CC BY 4.0), shrunk to survey size, run 2 beside the generic model found 438 of 462 sightings of pale blue PFM-1 replicas, against 376 for
the generic model with as many candidates. Those replicas stand out, and the photos are not a survey, so do not expect such figures in the field. The two detectors' confidence values are not comparable. If the second model is configured
but cannot be loaded, uploads are refused; it is never skipped silently. Results, limits, and the
checksums of the models tested are in [models/README.md](models/README.md); their weights are not
published.

**Size filter.** Tick "Only 4–80 cm" to hide pending candidates that are too large or too small on
the ground. It is off by default and only affects the review list. Larger ordnance exists, so the
header always counts what is hidden. Reviewed candidates and those of unknown size always stay
visible. Size is known for GeoTIFFs whose coordinates fit their coordinate system, and for photos
only when the focal length and a camera within 10° of straight down are recorded and the height above
ground is known. Photos with no lens calibration get sizes only in the middle, and corrected ones not in the
outermost corners. Set `MINEMARK_AGL_M` or `MINEMARK_LEVEL_GROUND=1` (see below).

## Positions, sessions, and offline use

**Marker positions.** GeoTIFF orthomosaics are positioned exactly from their transform. For
single GPS-tagged photos, Survey Signal estimates the ground footprint and records where each
input came from:

| Input | Preferred source | Fallback (flagged as *unverified*) |
|---|---|---|
| Height above ground | `MINEMARK_AGL_M`, or XMP `RelativeAltitude` with `MINEMARK_LEVEL_GROUND=1` | `RelativeAltitude` alone, which is height above the **take-off point**; then EXIF GPS altitude, which is height above **sea level** |
| Camera tilt | XMP gimbal pitch, up to 10° from straight down | larger tilts, which are allowed for but less certain; without a pitch, assumed straight down |
| Camera heading | XMP gimbal/flight yaw, then EXIF `GPSImgDirection` | assumed north-up |
| Lens field of view | the calibration DJI stores in the photo (`DewarpData`), then EXIF 35 mm-equivalent focal length | assumed 13.2 mm sensor width |
| Lens bend (distortion) | undone with the calibration in the photo, or marked by DJI as already corrected | no usable calibration, as on the Phantom 4 Pro, Zenmuse P1 and Autel photos tested: nothing is corrected, and objects more than halfway to the corners get no size |

XMP tags are read from DJI and Autel photos. Set the height above ground yourself where you know it, for
example `MINEMARK_AGL_M=40 minemark serve`. If the whole area is level with the take-off point, set
`MINEMARK_LEVEL_GROUND=1` instead. Both apply to photos uploaded afterwards. Without either, photo
positions are *unverified* and sizes unknown, so the size filter hides nothing: on a real glacier slope, height above take-off made the ground look
about three times finer than it was. Every detection carries a `position_quality` of
`georeferenced`, `approximate`, or `unverified` in the UI, GeoJSON, KML, and report, and the
report lists the reason for each unverified image. Slopes within a photo still shift markers.

**How far off.** At 58 surveyed targets in a quarry with 28 m of height difference, Phantom 4 RTK photos taken straight down from
about 55 m placed markers a typical 1.5 m off (worst 4.8 m) with the true height above each target, and 4.5 m off (worst 25 m)
with one height for the whole site. Details: [tasks/todo.md](tasks/todo.md).

Use original photos: a cropped, resized or digitally zoomed one is flagged only if its camera data
shows it. A candidate seen near the horizon gets no map position; every export lists such candidates.

**Sessions from older versions.** Version 0.1.0 and development builds before 0.1.1 ignored camera tilt and lens bend, and
could mirror markers through the centre of photos from mapping flights that report the camera as rolled by 180°. Photo positions in such
sessions are kept but marked *unverified*. Process the photos again in a new session to correct them.

**Sessions and audit trail.** Imagery, detections, and review decisions are stored in
`minemark_session/session.sqlite3` and survive a restart. Every confirm/reject/unsure is
appended to a review log with the analyst name entered in the header and a UTC timestamp
(`GET /api/audit`). Each image also records the SHA-256 of the model weights that
processed it, and every export names it, so a survey can be traced to the exact model
listed in [models/README.md](models/README.md). Use `MINEMARK_SESSION=/path/to/survey-042` to keep surveys separate; back
up or archive that directory to preserve a survey.

**Offline review.** Leaflet is vendored in `frontend/vendor/leaflet/`, and the map backdrop is
your own uploaded imagery rendered locally, so the review UI makes no external requests. To
add a tile basemap on a connected machine, opt in with
`MINEMARK_BASEMAP_URL='https://tile.example.org/{z}/{x}/{y}.png'` (and
`MINEMARK_BASEMAP_ATTRIBUTION`); check the tile provider's usage terms first.

## Judge setup and testing

Survey Signal is a local web application, not a hosted service. Follow the GeoTIFF
quickstart above, open `http://127.0.0.1:8000`, and upload a GPS-tagged image or
GeoTIFF. Confirm one proposal with `y`, then download GeoJSON from the header.

For a reproducible public test asset, use the CC-BY DRC Field 1 pre-burial
orthomosaic and its recorded checksum in [data/DRC_PROVENANCE.md](data/DRC_PROVENANCE.md).
The staged RT-DETR baseline is generic COCO object detection; it validates the
review workflow only and must not be treated as an ordnance-quality model.

See [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md) for Devpost-only
requirements, licenses, and video constraints.

## Architecture

```
images ─► bounded overlapping tiles ─► local RT-DETR detector(s) ─► seam-aware NMS
        ─► pixel→WGS84 georeferencing (EXIF GPS + flight geometry / GeoTIFF CRS)
        ─► SQLite session store + review audit log
        ─► human review UI (Leaflet + crop viewer)
        ─► exports: GeoJSON · KML · HTML survey report
```

- `backend/` — FastAPI app, detection pipeline, georeferencing, exports
- `frontend/` — single-file review UI with vendored Leaflet 1.9.4 (BSD-2-Clause; no build step, no CDN)
- `scripts/` — model staging, dataset-label conversion, fine-tuning, and evaluation
- `data/` — open dataset sources ([data/README.md](data/README.md))

## Training your own model

[docs/TRAINING.md](docs/TRAINING.md) has the full recipe for fine-tuning on SULAND_v2 and
scoring the result on a held-out site:

```bash
python scripts/train.py --data datasets/SULAND_v2 --init models/rtdetr-r18vd --out models/rtdetr-r18-suland
python scripts/evaluate.py --model models/rtdetr-r18-suland --data datasets/SULAND_v2 --split data-ood/val
```

Other open datasets are listed in [data/README.md](data/README.md). Datasets with COCO
annotations can be converted with `scripts/prepare_labels.py`.

## Status

Hackathon MVP. Detection quality depends entirely on the model you load; the staged baseline is a generic pretrained checkpoint in low-threshold "proposal mode" — useful for demonstrating the workflow, not for real survey. Contributions welcome, especially legally reusable object-level labels from vegetated/tropical terrain.
