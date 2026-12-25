# Local model artifacts

Model binaries are never committed. Survey Signal loads only a local model directory
supplied through `MINEMARK_MODEL`; it never downloads weights while serving.

## Staged baseline

| Field | Value |
|---|---|
| Model | PekingU `rtdetr_r18vd` |
| Source | <https://huggingface.co/PekingU/rtdetr_r18vd> |
| License | Apache-2.0 |
| `model.safetensors` SHA-256 | `fe87a5a30f5daf298d10794c7682a63b6107986f97d6a770ba948d89e4340093` |
| Runtime | Hugging Face Transformers RT-DETR |
| Intended role | Generic COCO proposal baseline only; not an ordnance detector |

The checkpoint is locally staged at `models/rtdetr-r18vd/` for development and
ignored by Git. Before a release or demo, record its exact revision and
SHA-256 in the submission evidence.

To stage it on a connected preparation machine:

```bash
python scripts/stage_model.py --repo PekingU/rtdetr_r18vd --out models/rtdetr-r18vd
```

Then run Survey Signal offline:

```bash
MINEMARK_MODEL=models/rtdetr-r18vd minemark serve
```

## Baseline on the held-out site

The generic checkpoint above, scored on SULAND_v2 `data-ood/val` (USA site, all
4,436 frames, 3,856 objects) on 2026-12-21 with the app's own tiled detector:

```bash
python scripts/evaluate.py --model models/rtdetr-r18vd --data datasets/SULAND_v2 \
    --split data-ood/val --class-agnostic --device cpu
```

Scored **class-agnostic**: any proposal may match any mine, because COCO class ids
mean nothing for this dataset and the review app shows every proposal to the
analyst whatever its label. This is the "before" number for a fine-tuned model
scored the same way.

| Metric | Value |
|---|---|
| AP50 / AP50-95 | 50.6 / 30.9 |
| At the app's default confidence 0.15: recall | 88.7% (3,422 found, 434 missed, in 393 frames) |
| At 0.15: precision | 7.0% (45,721 non-mine proposals, about 10 per frame) |
| Mine-free frames with at least one proposal | 849 of 850 |

Reading: the generic model already puts a box on most surface mines, but buries
them in clutter, so an analyst would review ~13 false proposals per real one. The
missed objects concentrate in sequence US2 (39 of the 50 worst frames), which is
oblique, near-ground footage with small distant objects (the median object is
~205 px; the smallest tenth under ~82 px). That is not the nadir drone view the
app is built for, and a missed object there is still a miss.

By camera angle (1,500 frames spread evenly across the ten sequences, rerun on
2026-12-21 with `--sample 1500`; AP50 51.1 and recall 89.2% overall, close to the
full run above):

| Sequences | Frames | Objects | Recall at 0.15 | Missed | Precision |
|---|---|---|---|---|---|
| US1–US3, oblique, horizon in view | 324 | 375 | 78.9% | 79 | 6–9% |
| US4–US10, camera pointing down from walking height | 1,176 | 930 | 93.3% | 62 | 5–12% |

Every one of the 288 mine-free frames in the subset raised a false alarm. The
downward-looking sequences are closer to a survey view, but the objects there
are still far larger than from a drone; see the next section.

### Simulated survey altitude (a stand-in, not a field result)

The held-out objects are large (median ~205 px) because the footage is handheld,
whereas a surface mine seen from a survey drone is far smaller: a 12 cm mine is
about 38 px in the DRC's Mavic 3E images from 12 m, which would make it about 15 px
from 30 m. (Their Autel images are finer: about 44 to 67 px.) To see
how the generic model copes with small objects, `--scale` shrinks every frame
and packs the results per sequence into 1024 px mosaics before running the
app's tiled detector (2026-12-21, class-agnostic, confidence 0.15):

```bash
python scripts/evaluate.py --model models/rtdetr-r18vd --data datasets/SULAND_v2 \
    --split data-ood/val --class-agnostic --device cpu --scale 0.075   # and 0.146
```

| Scale | Median object | Mosaics | Recall at 0.15 | Missed (of 3,856) | Worst sequence |
|---|---|---|---|---|---|
| 1 (above) | ~205 px | 4,436 frames | 88.7% | 434 | US2 |
| 0.146 | 29.9 px | 375 | 67.8% | 1,241 | US2 (29.8%) |
| 0.075 | 15.4 px | 76 | 36.2% | 2,459 | US2 (12.3%) |

Reading: at ~15 px, a mine seen from about 30 m, the generic model finds
about one in three objects. Recall is the number to compare across rows.
Precision and AP are not comparable with the full-size run (scaled runs: AP50
69.0 at 0.146 and 46.7 at 0.075; precision 75.8% and 87.8%), because packing
frames into mosaics shrinks the background clutter too and leaves almost no
mine-free images (13 and 1). Also note that the RT-DETR processor resizes each
1024 px tile to 640 px, so a 15 px object reaches the model at about 9 px. The
next section measures tiling at the model's input size.

Limits: resampling a handheld photo is not aerial imagery. It keeps the
handheld viewing angle and lighting and has no motion blur, haze or real lens
softness. Real flights will likely do worse than these rows, which measure only
what small size costs. Confirm with real survey flights that have surveyed target positions.

### Tile size: 1024 px (the app) vs 640 px (the model's input)

Same generic model, class-agnostic, confidence 0.15, run with `--tile 640
--overlap 128` on 2026-12-22. Full size uses the same 1,500-frame sample as the
per-sequence table above.

| Objects | Tiles | Recall | Missed | Precision | Proposals per image | AP50 |
|---|---|---|---|---|---|---|
| ~15 px (`--scale 0.075`) | 1024 | 36.2% | 2,459 of 3,856 | 87.8% | ~21 per mosaic | 46.7 |
| | 640 | **60.0%** | 1,544 | 79.2% | ~37 per mosaic | 64.1 |
| ~30 px (`--scale 0.146`) | 1024 | 67.8% | 1,241 of 3,856 | 75.8% | ~9 per mosaic | 69.0 |
| | 640 | **76.8%** | 896 | 61.4% | ~13 per mosaic | 73.2 |
| ~205 px (full size) | 1024 | 89.2% | 141 of 1,305 | 7.0% | 11.0 per frame | 51.1 |
| | 640 | 88.9% | 145 | **2.7%** | 28.9 per frame | 31.1 |

Reading: tiling at 640 px finds far more small objects (915 more at ~15 px), and
US2 improves from 12.3% to 21.5% recall at that size. On full-size frames it
finds nothing extra and nearly triples the clutter, to about 36 false proposals
per real object. It also ran about 3.5 times slower on CPU (0.2 against 0.7
frames per second). The app's 1024 px default is unchanged. The better choice
depends on the real ground sample distance and on how much clutter a fine-tuned
model leaves, so score the fine-tuned model at both tilings before deciding.

### Real drone survey: DRC seeded field, image 19-1 (2026-12-25)

Site 2, DJI Mavic 3E at 12 m, bare soil, 31 items on the surface with hand-drawn
boxes (`data/drc/19-1.json`; `data/DRC_PROVENANCE.md`). Same generic model,
class-agnostic, IoU 0.5, `--overlap 128`:

```bash
python scripts/evaluate.py --model models/rtdetr-r18vd --labels data/drc/19-1.json \
    --image data/raw/drc/19-1_Field2_Mavic3E_RGB_0days.tif --tile 1024   # and 640
```

| Tiles | Items found at 0.15 | PFM-1 found | Proposals | Precision | AP50 |
|---|---|---|---|---|---|
| 1024 (the app) | 16 of 31 | 4 of 10 | 510 | 3.1% | 3.8 |
| 640 | 21 of 31 | 8 of 10 | 1,328 | 1.6% | 2.4 |

640 px tiles look better at a fixed confidence only because they propose more. At
equal review effort neither wins clearly (items found, with PFM-1 in brackets):

| Highest-scoring proposals reviewed | 1024 px tiles | 640 px tiles |
|---|---|---|
| 250 | 11 (3) | 8 (5) |
| 500 | 16 (4) | 14 (6) |
| 1,000 | 21 (6) | 19 (8) |
| 2,000 | 25 (9) | 23 (8) |

Reading: on real survey imagery the generic model misses about half the surface
items at the app's default threshold, including six of ten butterfly mines, and
about 97 of 100 proposals are not an item. Failures at 1024 px include PFM-1 (D1 to D5,
D10), a riot grenade, a drill round, an M42 and two other projectiles.
About 85 of the 490 or so false proposals sit on a white row marker, which a real
minefield would not have.

Limits: one image, one flight, one soil type, 31 items; a difference of two or three
items means little. The boxes exclude shadows; a second annotator agreed closely. False
proposals include flags, survey targets and ground outside the seeded grid.

### Real drone survey: DRC seeded field, image 3-1 (2026-12-25)

Site 1, Autel EVO II Dual at 12 m, before burial: 131 items on the surface, about 1.8 mm
per pixel east-west (median item 68 px, PFM-1 about 67 px). Same model, matching and
command as above, with `data/drc/3-1.json`:

| Tiles | Items found at 0.15 | PFM-1 found | Proposals | Precision | AP50 |
|---|---|---|---|---|---|
| 1024 (the app) | 87 of 131 | **2 of 18** | 1,325 | 6.6% | 15.4 |
| 640 | 109 of 131 | 8 of 18 | 3,285 | 3.3% | 13.1 |

At equal review effort (items found, with PFM-1 in brackets):

| Highest-scoring proposals reviewed | 1024 px tiles | 640 px tiles |
|---|---|---|
| 500 | 58 (0) | 45 (1) |
| 1,000 | 81 (1) | 64 (3) |
| 2,000 | 102 (3) | 94 (7) |

Found at 0.15 by type, 1024 px tiles:

| Type | Found | Type | Found |
|---|---|---|---|
| Projectiles | 18 of 26 | 40 mm grenades | 13 of 13 |
| Hand grenades | 8 of 18 | Submunitions | 9 of 9 |
| Anti-personnel mines | 5 of 23 | IEDs | 7 of 7 |
| Casings | 8 of 11 | Clutter items | 8 of 11 |
| 3D-printed replicas | 8 of 10 | Anti-tank mines, explosive block | 3 of 3 |

Reading: **the generic model is worst on the target that matters most here.** It finds
shiny, dark or strongly coloured objects, and misses soil-coloured PFM-1 even at 67 px, so
size is not the only problem. Even in 5,000 proposals it finds 11 of the 18. PFM-1 is one of
the two classes in SULAND_v2, so this is the clearest number for the fine-tuned model to
improve. Do not read a high overall count as coverage of butterfly mines.

Across both images, 1024 px tiles find more items for the same review effort and 640 px
tiles find slightly more PFM-1. The app default stays at 1024 px.

Limits: one soil type and the same items as image 19-1, from another flight and field, so
the two images are not independent samples of ordnance. Items were laid out in rows with
strings and paper labels, which may attract or distract a detector.

## Fine-tuned model

Produced by `scripts/train.py` (see [docs/TRAINING.md](../docs/TRAINING.md)). Fill this in
from `training_run.json` and the evaluation reports after each training run.

| Field | Value |
|---|---|
| Model directory | `models/rtdetr-r18-suland/` |
| Started from | `models/rtdetr-r18vd` (SHA-256 above) |
| Training data | SULAND_v2 `data-iid/train` (CC-BY-4.0; academic research) |
| `model.safetensors` SHA-256 | _not yet trained_ |
| Code commit | _from `training_run.json`_ |
| Held-out result (`data-ood/val`) | _AP50, recall, missed objects, false-alarm rate_ |
| Real drone survey (DRC 19-1 and 3-1) | _items and PFM-1 found within the top 500, 1,000 and 2,000 proposals, AP50_ |
| Known failure cases | _summarise `worst_images` from `eval-ood.json`_ |
