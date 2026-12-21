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
