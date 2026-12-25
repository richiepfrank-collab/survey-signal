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
| Known failure cases | _summarise `worst_images` from `eval-ood.json`_ |
