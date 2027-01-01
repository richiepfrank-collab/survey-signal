# Local model artifacts

Model binaries are never committed. Survey Signal loads only a local model directory
supplied through `MINEMARK_MODEL` (and, optionally, an experimental second one through
`MINEMARK_SECOND_MODEL`, with its own cut-off in `MINEMARK_SECOND_CONF`); it never downloads weights while serving.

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

### Real drone survey: Binghamton PFM-1 tiles (2026-12-26)

674 tiles from four drone flights over lawn and dry grass (source and limits: `data/README.md`),
after removing blank and repeated tiles: 108 PFM-1 boxes, about 45 px long. Same model and
matching as above, class-agnostic, confidence 0.15:

| Ground | PFM-1 found, tiles as supplied | PFM-1 found, app scale | Proposals per tile |
|---|---|---|---|
| Lawn | 44 of 51 | 43 of 51 | 3.8 |
| Dry grass | 44 of 57 | 37 of 57 | 5.2 |
| Both | **88 of 108** | **80 of 108** | 4.5 |

"App scale" places each tile that holds a mine on a 1024 px canvas, because the supplied tiles (664 to 993 px) are
magnified more than the app's 1024 px windows. AP50 is 8.4 and precision 3.6%; 550 of 556 empty
tiles raise a false alarm. Reviewing the best 674 proposals, one per tile on average, finds 49 of
the 108. Repeat flights probably show the same mines, so 108 boxes are not 108 independent mines.

**Correction (2026-12-26): the two sand flights do not count.** This section first reported 113 of
159, with 25 of 51 on sand, "where the mines blend in". Enlarged, the sand mines are cut-outs pasted
onto photos of sand: jagged outlines, no shadows, and mostly the very same pictures of mines as in
Datasets 8 and 9 below. They are neither a real survey nor independent of anything trained on
those datasets, so they are left out here and must not be used as a test.

The fine-tuned model of 2026-12-25 finds **none** of these mines, even at a 0.01 cut-off.

### Real drone survey: Binghamton lawn, rubble and gravel photos (2026-12-26)

Datasets 8 and 9 of the same university series: 183 photos of about 1032 x 1032 px from seven
flights, each centred on one item (149 PFM-1, about 46 px long, and 34 casings). The middle 1024 px
of each photo was scored as one app tile, class-agnostic, confidence 0.15:

| Ground | Photos | PFM-1 found | Casings found | Proposals per photo |
|---|---|---|---|---|
| Lawn (3 flights) | 85 | 69 of 71 | 14 of 14 | 5.0 |
| Bare, stony soil (3 flights, "rubble") | 80 | 64 of 64 | 16 of 16 | 5.0 |
| Gravel with weeds (1 flight) | 18 | **10 of 14** | 3 of 4 | 2.1 |
| All | 183 | 143 of 149 | 33 of 34 | 4.7 |

Only the centred item of each photo counts here. About one proposal in four is a labelled item. The
strongest 126 of the 469 mine-sized false alarms were viewed: nearly all are fallen leaves, with
some acorns and stones, and none is an unlabelled mine.

Limits:

- Every photo was cut around an item, so these rates say nothing about empty ground.
- Centring is not what makes them easy: with each photo rolled so that the item lands at a random
  place, 141 of 149 PFM-1 and 31 of 34 casings are still found (gravel: 8 of 14 and 1 of 4).
- The three lawn flights show the same layout, and so do the three stony-soil flights: roughly 60
  distinct PFM-1 placements, not 149. The lawn flights are the ones in the tiles above: all 47
  lawn mines that could be compared match a mine here almost pixel for pixel.
- Recall on lawn and stony soil is already near the ceiling, so these photos cannot show that a new
  model finds more there. Fewer false alarms, the gravel flight, the dry-grass tiles and the DRC
  images can.

The fine-tuned model below finds **none** of the 183 centred items, even at a 0.01 cut-off.

### A size filter helps the generic model for free (2026-12-26)

Many false alarms are far too big or too small to be ordnance. Keeping only proposals whose longer
side is 4 to 80 cm on the ground, limits set beforehand and not tuned, gives (1024 px tiles):

| Image | Proposals at 0.15 | PFM-1 / other items in the best 500 | in the best 1,000 | in the best 2,000 |
|---|---|---|---|---|
| 3-1, no filter | 1,325 | 0 / 58 | 1 / 80 | 3 / 99 |
| 3-1, 4 to 80 cm | **889** | 1 / **75** | 2 / **95** | 7 / 102 |
| 19-1, no filter | 510 | 4 / 12 | 6 / 15 | 9 / 16 |
| 19-1, 4 to 80 cm | **379** | 5 / 13 | 7 / 15 | 9 / 16 |

All labelled items in both images are 5 to 57 cm long. The app offers this as "Only 4–80 cm": off
by default, applied only where the ground sample distance is measured, and always counting what it
hides, because larger ordnance exists.

## Short trial on the drone-view set (2026-12-26): promising for PFM-1, not a usable model

A 47-minute CPU run on the set from `scripts/build_drone_set.py` (`data/README.md`), to find out
whether a longer run is worth paying for: 600 steps of 4 images, 2 images per training photo on
average, `--warmup-steps 50`, other settings default, epoch 4 of 4 kept. SHA-256
`5775e02f49214b97f9c154e4693f2357ad509e63db0e7dd5c3a27b79d255cdd7`; not published.

At the app's 0.15 it finds 0 of 31 and 2 of 131 DRC items and no dry-grass PFM-1, because its
confidence values are very low. The models are therefore compared at equal review effort, 1024 px
tiles, generic model first, trial second:

| Imagery | Proposals reviewed | PFM-1 | Other items |
|---|---|---|---|
| DRC 3-1 (18 PFM-1, 113 others) | best 500 | 0 / **6** | **58** / 38 |
| | best 1,000 | 1 / **9** | **80** / 52 |
| | best 2,000 | 3 / **11** | **99** / 71 |
| DRC 19-1 (10 PFM-1, 21 others) | best 500 | 4 / **8** | 12 / 13 |
| | best 1,000 | 6 / 8 | 15 / 15 |
| | best 2,000 | 9 / 8 | 16 / 18 |
| Binghamton dry grass (57 PFM-1, 354 tiles) | 0.5 per tile | 18 / **23** | |
| | 1, 2 and 5 per tile | 27 / 29, 35 / 36, 44 / 43 | |

With the 4 to 80 cm size filter on both models, 3-1 becomes 1 / 9 PFM-1 and 75 / 49 others in the best
500, and 2 / 11 and 95 / 70 in the best 1,000. AP50, class-agnostic, generic / trial: 3-1 15.4 / 8.9; 19-1
3.8 / 5.5; dry grass 8.1 / 17.1; the validation photos (gravel flight and empty garden) 3.4 / 11.1.

Reading:

- **It finds more PFM-1 in 3-1 for the same review effort** than the generic model at either tile
  size (best 1,000: 9, against 1 at 1024 px and 3 at 640 px). An independent rerun with separate
  matching code gave the same counts, and randomly shifted boxes hit none.
- **On dry grass there is no clear gain** beyond the first half-proposal per tile, and in 19-1 the
  lead is gone by 2,000 proposals.
- **It gives up other ordnance:** 28% to 35% fewer other items in 3-1, though none lost in 19-1. A
  trained version would have to run beside the generic model, not replace it.
- It is under-trained: AP50 is only 39 on its own real training photos. Whether more training
  helps or starts to memorise about 46 mine placements is not known.

Limits: the clear gain rests on 18 mines in one image. All these mines come from the same research
group, so the DRC mines may be the very objects in the training photos: this shows new sites, not
new mines. All of them, in training and test, have the same white dot, and whether the model
depends on it was not tested. The random colours of the pasted mines were added after looking at
crops of the DRC mines, which are greener than the training ones, so the DRC images are no longer a
fully blind test of that choice. The Binghamton lawn tiles are left out because they are the
training flights, and the sand tiles because their mines are pasted copies of the training ones.

### Second trial, on the corrected set (2026-12-26): the PFM-1 gain holds

Same length and settings on the set as fixed after review (labels at photo edges, no black gaps
in mosaics), with `--seed 1` and `--select-class PFM-1`; epoch 2 of 4 kept. SHA-256
`fa5533769d4b1b4be7a1588f9882df701c2242a070a9069fe0f8ae84ac9d5d44`; not published. Generic model /
first trial / second trial, 1024 px tiles:

| Imagery | Proposals reviewed | PFM-1 | Other items |
|---|---|---|---|
| DRC 3-1 (18 PFM-1, 113 others) | best 500 | 0 / 6 / **13** | **58** / 38 / 55 |
| | best 1,000 | 1 / 9 / **15** | **80** / 52 / 70 |
| | best 2,000 | 3 / 11 / **16** | **99** / 71 / 87 |
| DRC 19-1 (10 PFM-1, 21 others) | best 500 | 4 / 8 / 8 | 12 / 13 / 13 |
| | best 1,000 | 6 / 8 / **9** | 15 / 15 / **18** |
| | best 2,000 | 9 / 8 / 10 | 16 / 18 / 18 |
| Binghamton dry grass (57 PFM-1) | 1 per tile | 27 / 29 / 27 | |
| | 2 and 5 per tile | 35 / 36 / 40, 44 / 43 / 46 | |

AP50, class-agnostic: 3-1 15.4 / 8.9 / 18.2; 19-1 3.8 / 5.5 / 9.3; dry grass 8.1 / 17.1 / 14.3.

- **Two models side by side cost little.** Reviewing the best 500 of each, 1,000 in all, finds 13 PFM-1
  and 81 other items in 3-1, against 1 and 80 for the best 1,000 of the generic model alone. With the
  4 to 80 cm filter: 14 and 92, against 2 and 95.
- The boxes on all 18 PFM-1 in 3-1 were viewed: the 16 found are real, tightly boxed mines. The strongest
  false alarms there are paper row labels, sticks and pale debris.
- Still no gain on dry grass, and still not usable as it is: at 0.15 it finds 10 of 131 and 1 of 31
  DRC items, so the app's cut-off would hide nearly everything.
- The two trials differ by 9 and 15 PFM-1 in 3-1. Set, seed and chosen epoch all changed, so the
  cause is unknown; expect such swings from short runs. Its validation score peaked at epoch 2, so
  longer training may not help by itself.
- The limits of the first trial apply: same research group, probably the same kind of
  inert mines, and DRC images that are no longer fully blind.

### Three longer runs (2026-12-26): not better, and trained with a fault

50 epochs on a rented RTX 4090 ($1.78 in all), batch 8, `--select-class PFM-1`, seeds 1, 2 and 3; plan
and pass mark written down beforehand (`tasks/todo.md`). Chosen epochs 7, 8 and 10. Each cell is
generic model / run 1 / run 2 / run 3, 1024 px tiles:

| Imagery | Proposals reviewed | PFM-1 | Other items |
|---|---|---|---|
| DRC 3-1 (18 PFM-1, 113 others) | best 500 | 0 / 6 / 2 / 6 | 58 / 37 / 40 / 14 |
| | best 1,000 | 2 / 9 / 5 / 7 | 81 / 47 / 53 / 26 |
| | best 2,000 | 3 / 10 / 5 / 8 | 99 / 66 / 65 / 31 |
| DRC 19-1 (10 PFM-1, 21 others) | best 500 | 4 / 4 / 4 / 7 | 12 / 9 / 12 / 7 |
| | best 1,000 | 6 / 7 / 6 / 8 | 15 / 14 / 13 / 10 |
| | best 2,000 | 9 / 9 / 8 / 9 | 16 / 18 / 15 / 14 |
| Binghamton dry grass (57 PFM-1) | 1 per tile | 27 / 24 / 31 / 24 | |
| | 2 and 5 per tile | 34, 44 / 30, 39 / 34, 41 / 31, 36 | |

(The generic model's counts differ by one here and there from the tables above: these come from a
GPU run.) **They fail the pass mark:** more PFM-1 in 3-1, but fewer on dry grass and fewer other
items. At 0.15 they find 0 to 2 of 131 items in 3-1. The final epochs are far worse: 0, 1 and 0 PFM-1
in the best 1,000 of 3-1.

**The fault.** Confidence fell during training even on the training photos: median 0.12 on their labelled
items at the chosen epoch of run 1, 0.03 at its last. That is not memorising. In training, RT-DETR also
decodes noisy copies of the labels; transformers 4.57.6 removes them from every decoder layer's loss
except the last. There they win the matching (9 of 9 items in a test batch), so the real queries, the
only ones used for detection, are taught "no object". `scripts/train.py` now removes them
(`score_real_queries_only`), with a test that fails without the fix.

**Every model trained here before the fix has this fault:** the SULAND_v2 model below, both short
trials, and these three. Their results stand as measured, but they do not show what this training
data can do.

### The same three runs without the spoiled layer (2026-12-26)

The fault affects only the last of the three decoder layers. The layer before it is sound: in run 1 its
median confidence is 0.94 on training items and 0.89 on the gravel flight, against 0.03 and 0.02. Dropping
the last layer leaves an ordinary two-layer RT-DETR that the app can load. For each run the final epoch
scored best on the gravel flight and garden (PFM-1 AP50 82 to 90 full size, 32 to 35 shrunken), so that is
the one scored here. That rule was written down first, but it is a second look at the same test images.

At the app's 0.15 cut-off, 1024 px tiles:

| Imagery | | Generic | Run 1 | Run 2 | Run 3 |
|---|---|---|---|---|---|
| DRC 3-1 | proposals | 1,326 | 185 | 166 | 264 |
| | PFM-1 of 18 / others of 113 | 2 / 85 | 6 / 10 | 7 / 10 | 4 / 10 |
| DRC 19-1 | proposals | 508 | 260 | 208 | 215 |
| | PFM-1 of 10 / others of 21 | 4 / 12 | 7 / 1 | 7 / 3 | 7 / 4 |
| Dry grass, 354 tiles | proposals per tile | 5.2 | 0.35 | 0.41 | 0.35 |
| | PFM-1 of 57 | 44 | 29 | 19 | 23 |
| | empty tiles with a false alarm, of 288 | 283 | 65 | 90 | 66 |

At equal review effort, generic / run 1 / run 2 / run 3:

| Imagery | Proposals reviewed | PFM-1 | Other items |
|---|---|---|---|
| DRC 3-1 | best 500 | 0 / 7 / 7 / 5 | 58 / 13 / 16 / 13 |
| | best 1,000 | 2 / 11 / 8 / 6 | 81 / 20 / 20 / 15 |
| DRC 19-1 | best 500 | 4 / 7 / 7 / 9 | 12 / 1 / 5 / 6 |
| | best 1,000 | 6 / 7 / 9 / 9 | 15 / 2 / 7 / 7 |
| Dry grass | 0.5 per tile | 18 / 31 / 19 / 26 | |
| | 1 per tile | 27 / 32 / 24 / 31 | |
| | 2 and 5 per tile | 34, 44 / 34, 38 / 27, 31 / 36, 40 | |

- **As a second detector for PFM-1 it is useful but not proven.** Adding all its proposals to the generic
  model's at 0.15 raises PFM-1 in 3-1 from 2 to 6 to 8 of 18 and in 19-1 from 4 to 8 of 10, for 139 to 240 more
  proposals per image; on dry grass from 44 to 46 to 48 of 57. Reviewing as many more of the generic
  model's own proposals instead finds 2 and 6 PFM-1, but about 10 more other items in 3-1.
- **It still fails the pass mark:** run 2 finds fewer PFM-1 on dry grass at 1 per tile, and at 5 per tile all
  three are behind the generic model.
- **It finds little else.** It cannot replace the generic model.
- It misses 11 to 14 of the 18 PFM-1 in 3-1 at 0.15. Run 1's detections were viewed: the hits are real,
  tightly boxed mines; the strongest false alarms are torn paper labels, pale stones and clods.
- Longer training did help once the fault is out of the way: the final epoch beats the earlier one in
  all three runs. The limits listed under the first trial still apply.

SHA-256 of the two-layer models, not published: run 1 `a15bc3d22d189beb6910032577a5c6295ca3fa1e1b442de40e5c1351f84d3743`, run 2 `76ffdb355f8e62d148beab71c4cff219b147ca967ea20e21e93b59de56db7c3f`, run 3 `09e7ca43c9a969ab39a323053407a1d95a39f7dc3c5eaae4f7d62464c5215790`.

### Three short runs with the fault fixed (2026-12-26): the best models so far

600 steps on a CPU, exactly the settings of the second trial, with `score_real_queries_only` in place
and only the seed changed. All three are shown. At the app's 0.15 cut-off, 1024 px tiles:

| Imagery | | Generic | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|---|---|
| DRC 3-1 | proposals | 1,326 | 1,271 | 841 | 718 |
| | PFM-1 of 18 / others of 113 | 2 / 85 | **16** / 53 | **12** / 49 | **14** / 52 |
| DRC 19-1 | proposals | 508 | 580 | 388 | 386 |
| | PFM-1 of 10 / others of 21 | 4 / 12 | **9** / 14 | **9** / 12 | **8** / 13 |
| Dry grass, 354 tiles | proposals per tile | 5.2 | 3.5 | 2.5 | 2.1 |
| | PFM-1 of 57 | 44 | 46 | 40 | 39 |
| | empty tiles with a false alarm, of 288 | 283 | 229 | 205 | 193 |

At equal review effort, generic / seed 1 / seed 2 / seed 3:

| Imagery | Proposals reviewed | PFM-1 | Other items |
|---|---|---|---|
| DRC 3-1 | best 500 | 0 / 15 / 11 / 14 | 58 / 39 / 42 / 42 |
| | best 1,000 | 2 / 16 / 12 / 14 | 81 / 49 / 53 / 57 |
| | best 2,000 | 3 / 16 / 13 / 14 | 99 / 63 / 65 / 74 |
| DRC 19-1 | best 500 | 4 / 9 / 9 / 8 | 12 / 13 / 13 / 13 |
| | best 1,000 | 6 / 9 / 9 / 9 | 15 / 19 / 15 / 17 |
| | best 2,000 | 9 / 10 / 9 / 9 | 16 / 20 / 20 / 19 |
| Dry grass | 0.5 and 1 per tile | 18, 27 / 30, 38 / 20, 27 / 32, 35 | |
| | 2 and 5 per tile | 34, 44 / 43, 47 / 36, 42 / 39, 42 | |

AP50, class-agnostic, generic / seeds 1 to 3: 3-1 15.4 / 12.6 / 10.3 / 14.3; 19-1 3.8 / 8.1 / 12.8 / 9.3; dry
grass 8.2 / 20.3 / 19.5 / 34.6.

- **The PFM-1 gain is steady across seeds** in both DRC images. Together with the generic model at 0.15 it
  gives 13 to 16 of 18 in 3-1 and 8 or 9 of 10 in 19-1, for 571 to 1,089 and 279 to 415 more proposals. Spending
  the same effort on the generic model alone gives 3 to 5 and 6.
- **Seed 1 meets every part of the pass mark; seeds 2 and 3 miss one part:** 42 PFM-1 against 44 on dry grass
  at 5 proposals per tile. They match or beat the generic model at the other three levels.
- **It does not replace the generic model.** In 3-1 at 0.15 it finds 49 to 53 of the 113 other items against
  85; seed 1 misses, for example, both M6A1 rockets, the pressure cooker and all four drill rounds.
- Of these three, use seed 1 (a later run is now recommended instead, see the 0.20 cut-off section below): it has the best score on the gravel flight (0.57 against 0.45 and 0.50), the
  measure reserved for choosing. SHA-256 `1ce750143323f490e8ce2eb968c40e2644f879d2fa4c7847554092ae1c95e071`;
  not published.
- Detections of all three were viewed. The hits are real mines; the strongest false alarms are torn paper
  labels, pale stones, leaves and debris.

**In the app** (generic model plus seed 1 through `MINEMARK_SECOND_MODEL`, 0.15 cut-off, run through the
real upload path):

| Imagery | View | Candidates to review | PFM-1 | Other items |
|---|---|---|---|---|
| DRC 3-1 | generic alone | 1,326 | 2 of 18 | 85 of 113 |
| | both detectors | 2,414 | 16 of 18 | 94 of 113 |
| | both, only 4 to 80 cm | 1,622 | 16 of 18 | 94 of 113 |
| DRC 19-1 | generic alone | 508 | 4 of 10 | 12 of 21 |
| | both detectors | 926 | 9 of 10 | 14 of 21 |
| | both, only 4 to 80 cm | 787 | 9 of 10 | 14 of 21 |

The gain costs review time: with the size filter, 22% more candidates in 3-1 and 55% more in 19-1 than the
generic model gives unfiltered. The filter lost no labelled item here, but every labelled item is 5 to 57 cm
long, so this says nothing about larger ordnance. Even with both, 2 of 18 and 1 of 10 PFM-1 and many other
items get no marker.

Limits: 28 PFM-1 in two DRC images and 57 boxes on one lawn, some of them probably the same mines seen
twice. The mines come from the research group that supplied the training photos, so they may be the same
objects, and all have the same white dot. These images have now been used for several comparisons.
The result needs confirming on PFM-1 from another source.

### Seed 1 on PFM-1 from other sources (2026-12-26): helps when mines are small in the picture

None of this is drone imagery. It is handheld footage looking down, resized so that mines are as small as in
a survey. Rules were written before each run (`tasks/todo.md`). Cells are PFM-1 found, generic / seed 1, in the best
0.5, 1, 2 and 5 proposals per photo or frame; the app's tiling, class-agnostic, IoU 0.5.

| Test | PFM-1 | 0.5 | 1 | 2 | 5 |
|---|---|---|---|---|---|
| **SULAND_v2 USA, US4 to US10, about 30 px (main figure)** | 1,917 | **963** / 936 | **1,444** / 1,330 | **1,571** / 1,517 | **1,658** / 1,555 |
| Same, about 15 px | 1,917 | 789 / **840** | 1,017 / **1,201** | 1,057 / **1,212** | the same |
| **Thesis photos as supplied (main figure)** | 135 | **36** / 22 | **47** / 29 | **55** / 39 | **71** / 62 |
| Bright green replica, 43 px | 33 | 11 / **15** | 22 / **30** | 31 / **33** | 31 / **33** |

**By the rules set beforehand, seed 1 failed both main tests** and passed only on the bright green replica, which is
easy to see. But the thesis test did not have the size it was meant to: the plan assumed mines of about 43 px, and
the 121 photos looking down had been taken closer (two in three mines over 65 px). Repeating it with each photo
shrunk to a chosen mine size, decided after seeing the first result, gives:

| Thesis photos, longest mine side at most | 0.5 | 1 | 2 | 5 | Difference at 2 per photo, 95% range over scenes |
|---|---|---|---|---|---|
| 20 px (about 6 mm per pixel) | 10 / **30** | 20 / **44** | 22 / **54** | 32 / **72** | +24 points (+15 to +33) |
| 30 px (4 mm) | 19 / **29** | 30 / **45** | 45 / **60** | 57 / **80** | +11 (+3 to +19) |
| 43 px (2.8 mm) | 26 / **38** | 38 / **47** | 53 / **60** | 68 / **78** | +5 (-3 to +14) |
| 60 px (2 mm) | 29 / **34** | **46** / 44 | **57** / 53 | **69** / 67 | -3 (-13 to +6) |
| as supplied | **36** / 22 | **47** / 29 | **55** / 39 | **71** / 62 | -12 (-22 to -2) |

- **Seed 1 recognises mines it was not trained on**, in olive, brown, grey and green. Its lead grows steadily as mines
  get smaller, and it is behind once they are large: it then misses olive mines in plain view on bare soil.
- **On grass there is no clear gain at 30 to 43 px:** at 30 px it is behind on SULAND_v2, and at 43 px the two are level on the thesis
  grass photos. The gain at 43 px is on leaves and mulch (18 / 25 of 77 at 2 per photo) and bare ground (10 / 13 of 14,
  only five scenes).
- **Together at 0.15**, against the generic model alone at the same effort: thesis at 43 px 68 against 58; as
  supplied 68 against 63; SULAND_v2 at 30 px 1,483 against 1,444; green 33 against 31.
- Still experimental and off by default. Many mines are missed by both: 67 of 135 at 43 px, mostly among leaves.

Limits: resized phone pictures lack a drone's blur and height; the sets repeat a few objects (about 80 thesis scenes and
at least four mines; ten SULAND_v2 videos); the thesis set may come from the college that filmed SULAND_v2 USA, so they
may not be two separate sources; the size table was not planned. A drone survey with PFM-1 from another source is still
needed.

### Dark PFM-1 among autumn leaves, MineInsight (2026-12-26): neither detector works

[MineInsight](https://github.com/mariomlz99/MineInsight) (Royal Military Academy, Belgium, CC BY-NC-SA 4.0), tracks 1 and
2, sequence 1, colour camera on a ground robot, original size. 14 dark PFM-1 that look like inert originals, mostly part
hidden, seen at a slant; 237 frames, 115 views of a mine, median 39 px. Rules were written before either run.

| Proposals per frame | Views found, generic / seed 1 | Mines ever found | Other items (261 views) |
|---|---|---|---|
| 1 | 0 / 0 | 0 / 0 | **9** / 5 |
| 2 | 0 / 0 | 0 / 0 | **16** / 9 |
| 5 | 0 / 0 | 0 / 0 | **28** / 15 |
| 10 | 0 / 1 | 0 / 1 | **39** / 27 |

- **Seed 1 fails the preset rule, and so does the generic model as a tool for this scene.** At 0.15 the generic model finds 3
  of 115 views, seed 1 finds 2, and both together 5, the same as the generic model alone at equal effort. That
  takes about 20, 32 and 50 candidates per frame.
- **Not a fault in the test:** the boxes were viewed on the pictures, and both detectors find some bottles and cans.
  A looser match (IoU 0.3) changes little. Even among all proposals down to 0.02, 99 and 93 of the 115 views are missed.
- Seed 1's top proposals are mostly pale leaves; many of the generic model's are boxes the size of a tile. Leaving out boxes
  over 150 px, decided after seeing this, gives 0 / 0, 0 / 0, 1 / 0 and 3 / 1 views.
- **So being small in the picture is not enough for seed 1 to help.** Dark mines part hidden by leaves are missed.

Limits: a slanted view from near the ground, one forest and one day, and only 14 mines.

### False alarms on dry ground (2026-12-27): the second detector adds two or three per tile

Ten open mosaics without known mines, none used in training (`data/README.md`): 60 random windows of 1024 px each, at their own
resolution, app detection and size code, 0.15 cut-off. Rules were written before the run (`tasks/todo.md`). Cells are
generic / generic plus seed 1. A tile covers 11 to 72 m² here, so counts per hectare depend heavily on resolution.

| Mosaic | mm per pixel | Per tile, no filter | Per tile, 4 to 80 cm | Per hectare, 4 to 80 cm | Both against generic (95% range) | Empty tiles of 60 |
|---|---|---|---|---|---|---|
| Australia, red stones (7879) | 3.3 | 3.5 / 9.1 | 1.8 / 7.4 | 1,606 / 6,618 | 4.1 (3.0 to 6.2) | 28 / 2 |
| Australia, stones and bushes (8062) | 5.4 | 20.5 / 26.3 | 12.7 / 18.5 | 4,115 / 5,974 | 1.5 (1.3 to 1.6) | 3 / 0 |
| US desert (577) | 6.6 | 3.1 / 3.6 | 0.5 / 1.0 | 101 / 212 | 2.1 (1.6 to 3.3) | 46 / 28 |
| US dry clay (587) | 6.7 | 6.2 / 7.4 | 4.4 / 5.5 | 941 / 1,191 | 1.3 (1.2 to 1.5) | 14 / 7 |
| US desert (862) | 8.3 | 2.4 / 4.6 | 0.2 / 2.4 | 33 / 333 | 10.2 (5.6 to 30.2) | 52 / 9 |
| US desert (863) | 4.5 | 1.8 / 4.4 | 0.2 / 2.9 | 93 / 1,332 | 14.3 (9.0 to 30.0) | 50 / 9 |
| US desert, stony (864) | 6.1 | 2.7 / 5.2 | 0.8 / 3.2 | 190 / 823 | 4.3 (3.0 to 7.9) | 44 / 9 |
| Kalahari 1 | 6.2 | 2.2 / 3.8 | 0.6 / 2.1 | 142 / 537 | 3.8 (2.4 to 10.1) | 47 / 13 |
| Kalahari 2 | 5.8 | 2.5 / 4.9 | 0.9 / 3.3 | 245 / 931 | 3.8 (2.5 to 8.4) | 40 / 14 |
| Kalahari 3 | 6.1 | 2.8 / 4.5 | 0.8 / 2.5 | 206 / 640 | 3.1 (2.1 to 6.9) | 45 / 12 |

- **The limit set beforehand is missed.** Both detectors together were to give at most 2.1 times the generic model's candidates, as
  in the DRC images, on at least five of the ten mosaics. They do on two; 577 misses narrowly (2.11).
- **In candidates to review:** seed 1 adds 0.5 to 5.8 per tile, 2.3 at the median. The highest ratios come where the generic
  model marks almost nothing (0.2 per tile), so the ratio alone overstates the cost there.
- **Quiet ground stops being quiet:** on seven of the ten the generic model leaves 40 or more of 60 tiles empty; with seed 1
  only 9 to 28 of those tiles stay empty.
- **What they mark** (strongest and random candidates viewed): seed 1 marks pale stones with a shadow, dung, twigs, yellow flowers and
  patches of bare ground; the generic model marks small bushes, dead wood, stone piles, survey markers and people. Some marks are smears
  and hard edges made by the stitching. None looked like a mine; a 23 cm piece of green plastic came closest.

**A higher cut-off for seed 1 alone is not a free fix.** Generic model at 0.15 plus seed 1 at the cut-off shown. This was tried after
seeing the counts above, first on the DRC images, then on the thesis photos, which come from another source:

| Seed 1 cut-off | Added per tile, dry ground, median | DRC 3-1 / 19-1, 4 to 80 cm: PFM-1 of 18 / 10 | Thesis photos, 30 / 43 px: PFM-1 of 135 | Generic alone, same effort, 30 / 43 px |
|---|---|---|---|---|
| off | 0 | 2 / 4 | 39 / 53 | 39 / 53 |
| 0.30 | 0.2 | 14 / 9 | 40 / 59 | 40 / 54 |
| 0.20 | 1.0 | 15 / 9 | 50 / 63 | 45 / 56 |
| 0.15 (the app) | 2.3 | 16 / 9 | 60 / 68 | 48 / 58 |

At 0.30 the DRC images lose little, but on the unrelated photos the gain is gone at 30 px. The DRC mines come from the group that
supplied the training photos, which may be why seed 1 is surer of them. The cut-off stays at 0.15.

Limits: no mines here, so the mosaics say nothing about finding them; a PFM-1 would be only 14 to 37 px long at these resolutions.
That the ground holds no mines rests on where it is, not on a check. Five of the ten places are in the US. Ranges resample tiles
within a mosaic, not places.

### Retrained with dry ground (2026-12-27): no improvement, keep seed 1

Three new runs with exactly the settings of seeds 1 to 3, but with half of the pasted and half of the empty training images on dry
ground: 440 windows from 11 open surveys, none within 100 km of the ten mosaics above (`data/README.md`). The pass rules were
written before training (`tasks/todo.md`), and the run with the best gravel score, run 3, is the one judged.

Generic model plus each second detector at 0.15. Dry-ground and DRC counts use the 4 to 80 cm filter. In brackets: the generic model
alone at the same review effort.

| | Needed | Old seed 1 | Old seed 2 | Old seed 3 | New run 1 | New run 2 | **New run 3** |
|---|---|---|---|---|---|---|---|
| Score on the gravel flight | | 0.572 | 0.451 | 0.502 | 0.466 | 0.478 | **0.487** |
| Mosaics at or under 2.1 times the generic candidates | 5 of 10 | 2 | 5 | 5 | 2 | 4 | **2** |
| Candidates added per tile, median mosaic | | 2.3 | 1.7 | 1.1 | 2.6 | 1.0 | **6.0** |
| PFM-1 in DRC 3-1, of 18 | 14 | 16 (5) | 13 (2) | 14 (3) | 15 (3) | 11 (2) | **14 (3)** |
| PFM-1 in DRC 19-1, of 10 | 8 | 9 (6) | 9 (6) | 8 (6) | 9 (6) | 9 (6) | **9 (6)** |
| PFM-1 on dry grass, of 57 | 47 | 50 (47) | 48 (47) | 48 (46) | 48 (47) | 46 (47) | **47 (47)** |
| Thesis photos, 30 px, of 135 | lead of 6 | 60 (48) | 56 (45) | 57 (47) | 59 (45) | 46 (43) | **58 (48)** |
| Thesis photos, 43 px, of 135 | lead of 5 | 68 (58) | 68 (57) | 61 (56) | 68 (56) | 59 (56) | **70 (57)** |
| Other items in 3-1 / 19-1, of 113 / 21 | | 94 / 16 | 96 / 14 | 98 / 15 | 98 / 16 | 95 / 12 | **96 / 16** |

- **Failed.** Run 3 keeps the PFM-1 but adds 6.0 candidates per dry tile, more than twice as many as seed 1. Neither other new run
  passes: run 1 is about as noisy as seed 1, and run 2 is quieter but finds fewer PFM-1.
- **Dry ground in training made no visible difference.** The three new runs differ from each other more than from the old ones, so chance in a
  600-step run outweighs the change of pictures. Longer runs or other settings were not tried.
- **What run 3 marks** (its eight strongest per mosaic viewed): pale stones with a shadow, yellow flowers, dark balls or cans,
  survey markers and glare. None looked like a mine.
- **The gravel score gives no warning of false alarms.** The best score in each set belongs to its noisiest model. That flight has
  18 mines and parts, and 36 empty tiles of one kind of ground.

**Old seed 3 meets every limit, but is not a better choice.** This was noticed only after seeing the scores, so it was checked on
the 11 training surveys, which no old seed was trained on, with a rule set first (at most 2.1 times on at least 6 of 11). It held on 8;
seed 2 did on 7 and seed 1 on 6, so these places are easier. Seed 3 marks less of everything, though, and a slightly higher
cut-off for seed 1 does the same or better:

| Second detector | Added on the ten mosaics / the 11 surveys | PFM-1 found, all five tests (of 355; the thesis mines count twice, at two sizes) |
|---|---|---|
| Seed 1 at 0.15 (the app) | 1,564 / 1,265 | 203 |
| Seed 1 at 0.17 | 1,129 / 986 | 197 |
| Seed 3 at 0.15 | 1,178 / 717 | 188 |
| Seed 1 at 0.20 | 700 / 691 | 187 |

Seed 1 at 0.15 stayed the recommended second detector after this test, because it finds the most PFM-1 (replaced on 2026-12-27, see the
0.20 cut-off section below). The cost
in false alarms on dry ground stands. The limits of the section above apply here too, and all these test images have now been
used for many comparisons. SHA-256, not published: run 1 `4de4e61d1bca4a6d406885371b778a89c2583073ebd73aa85f0ede49d3effb29`, run 2
`956f15af0e137c2744de32ca28d5dc646014e3095701be515ae0b6f956b99dd3`, run 3 `a2a908fd308550b60f3387a9123ca0a6d28050e81a227aec62552ef9f2501e1a`.

### Trained with phone photos of more PFM-1 (2026-12-27): more other items found, but over the dry-ground limit

Until now every training mine came from one research group. Three new runs, with the settings of the earlier seeds and the
dry ground of the section above in the training set, also learned from 99 phone photos of PFM-1 from two other sources (`data/README.md`). Half of the pasted PFM-1 were cut from them, and three quarters
of those were repainted in olive, brown, sand, grey or green. Rules were written before training (`tasks/todo.md`). The run with the
best validation score, run 2, is the one judged. These scores (gravel flight plus held-out phone photos) are not comparable with the earlier ones.

Generic model plus each second detector at 0.15; brackets show the generic model alone at the same review effort. Dry-ground and DRC
counts use the 4 to 80 cm filter.

| | Needed | Old seed 1 | New run 1 | **New run 2** | New run 3 |
|---|---|---|---|---|---|
| Validation score | | | 0.454 | **0.482** | 0.463 |
| Mosaics at or under 2.1 times the generic candidates | 5 of 10 | 2 | 2 | **3** | 2 |
| Candidates added on the ten mosaics, total / median per tile | | 1,564 / 2.3 | 1,848 / 2.7 | **954 / 1.4** | 2,686 / 4.5 |
| PFM-1 in DRC 3-1, of 18 | 14 | 16 (5) | 16 (3) | **14 (3)** | 18 (5) |
| PFM-1 in DRC 19-1, of 10 | 8 | 9 (6) | 8 (6) | **9 (6)** | 9 (7) |
| PFM-1 on dry grass, of 57 | 47 | 50 (47) | 49 (47) | **49 (47)** | 49 (48) |
| Other items in 3-1 / 19-1, of 113 / 21 | | 94 / 16 (100 / 15) | 107 / 15 (99 / 15) | **107 / 19 (99 / 14)** | 105 / 16 (101 / 15) |
| SULAND_v2 USA, US4 to US10, about 30 px, PFM-1 of 1,917 | | 1,483 (1,444) | 1,528 (1,440) | **1,527 (1,439)** | 1,559 (1,442) |

- **Failed.** Run 2 stays within the dry-ground limit on three of the ten mosaics, not five. It keeps the PFM-1 found before. A third rule
  used a survey whose owners have been asked about terms, so its outcome is not given here, good or bad. All three were needed, so the
  verdict is the same either way.
- **The new pictures helped with other items.** All three new runs find 105 to 107 of the 113 in 3-1, the six earlier ones 94 to 98.
  That is more than the spread between runs, though the image is the same one used many times before.
- **On PFM-1 in the DRC and dry-grass images there is no gain:** 72 of 85 for run 2 against 75 for seed 1.
- **SULAND_v2 USA** is handheld, ground-level video shrunk to imitate survey height, not a drone survey. The lead over the generic model
  grows from 39 to between 88 and 117 mines, but the new photos may come from the college that filmed it.
- **False alarms still vary by chance:** run 2 adds fewer than seed 1, runs 1 and 3 add more, and run 3 almost three times as many as run 2. The strongest marks of run 2 were viewed:
  pale stones with a shadow, dark patches, survey markers, glare, leaves and yellow flowers. None looked like a mine.

**A cut-off of 0.20 for run 2 would meet the dry-ground limit** (7 of 10 mosaics, 526 candidates added) and still keep 14 of 18, 9 of
10 and 48 of 57. This was noticed only after seeing the scores, on the images used to judge it, so it is an idea to test and not a result.
Seed 1 at 0.20 is similar there (5 of 10, 700 added; 15, 9 and 50). It needed dry ground that none of these runs had seen, with the rule set first; the next section has that test.

At 0.15, seed 1 stays the better choice. The thesis and green replica photos of the
sections above were used for this training, so they are no longer a test for these runs. SHA-256, not published:
run 1 `8b9cdeeb100343275feb1c7f7009e6eae8fda5ba534c48c02db5ed6ebfefa26b`, run 2
`3e397e7b281d2063a9ffcc0d280806b6e468dd32c7d3898545d26179cc812f37`, run 3 `198eec203f27a4d6f61243d561943a8e04f97f59552f2b8264f3db8e29ff924c`.

### Run 2 at a cut-off of 0.20, on dry ground no detector had seen (2026-12-27): passed

The 0.20 cut-off above was picked after seeing the scores, so it got its own test, with the rules and the list of places
committed before any detector ran (`tasks/todo.md`). Twelve places in Australia, Tibet, Mexico, South Africa and the US,
each at least 100 km from every place used before (`data/README.md`), 60 random windows of 1024 px each. Generic model at 0.15
plus the second detector at the cut-off shown, 4 to 80 cm:

| Second detector | Places at or under 2.1 times the generic candidates | Candidates added, total | Added per tile, median place | The seven clearly dry places alone |
|---|---|---|---|---|
| **Run 2 at 0.20 (judged)** | **10 of 12** (6 needed) | **1,013** (under 2,950 needed) | 1.3 | 7 of 7 |
| Seed 1 at 0.15 (used until now) | 2 | 2,950 | 4.2 | 1 of 7 |
| Seed 1 at 0.20 | 8 | 1,456 | 1.9 | 5 of 7 |
| Run 2 at 0.15 | 5 | 2,011 | 2.3 | 3 of 7 |
| Run 1 at 0.15 / 0.20 | 3 / 9 | 2,728 / 1,327 | 3.3 / 1.7 | 1 / 6 of 7 |
| Run 3 at 0.15 / 0.20 | 2 / 6 | 3,621 / 1,688 | 4.5 / 2.2 | 1 / 3 of 7 |

- **Passed, both rules.** The two places over the limit are the New Mexico and Texas ones (2.11 and 2.18 times), two of the five mixed
  ones, where the generic model marks about one thing per tile. A second count, written separately, gives the same totals.
- **The higher cut-off does most of the work:** it helps seed 1 too. At the same 0.20, run 2 still adds 30% fewer candidates.
- **What it costs in finds**, seen before this test on the usual images: 14 of 18 PFM-1 in DRC 3-1, 9 of 10 in 19-1 and 48 of 57 on dry grass,
  against 16, 9 and 50 for seed 1 at 0.15; other items 103 of 113 and 16 of 21, against 94 and 16. On SULAND_v2 USA (handheld, shrunk to
  about 30 px) 1,470 of 1,917 PFM-1, 50 more than the generic model at the same effort; seed 1 at 0.15 finds 1,483, 39 more.
- **What it marks** (eight strongest per place viewed): stones, mostly with a shadow, dark patches, pieces of wood, foil and other litter. None
  looked like a mine.

**Run 2 at 0.20 is now the recommended second detector**, still experimental and off by default. Set `MINEMARK_SECOND_CONF=0.20`; the
main detector keeps its own cut-off (`MINEMARK_CONF`, 0.15). Run through the real upload path on 20 of these windows (Arizona), the app gave
the same 67 candidates as the test, picture by picture.

Limits: no known mines at these places, so this says nothing about finding them, and that they hold none rests on where they are. Five of
the 12 places are mixed ground with plants, buildings or tracks, because too few clearly dry ones were found. At 4.2 to 9.0 mm per pixel a
PFM-1 would be only 13 to 29 px long.

### Run 2 on drone photos of PFM-1 from another source (2026-12-31): passed

Photos and labels by **Luca Nicolae** ([original_landmines](https://huggingface.co/datasets/Luca207/original_landmines), CC BY 4.0), used with
the owner's agreement: 131 drone photos from six flights, 462 sightings of exact 3D-printed PFM-1 replicas. None of the photos
were in run 2's training set, and their maker has no known link to it. The rules were committed before any detector ran (`tasks/todo.md`).
Each photo was shrunk until a mine is 30 px long, about 4 mm per pixel. Both sides get the same number of candidates; no size filter.

| Mine length | Candidates, both sides | **Generic at 0.15 + run 2 at 0.20** | Generic alone, same number | Generic alone at 0.15 (its candidates) | Flights ahead |
|---|---|---|---|---|---|
| **30 px (judged)** | 7,405 | **438 of 462 (95%)** | 376 (81%) | 360 (5,783) | **6 of 6** |
| 20 px | 4,244 | 408 (88%) | 303 (66%) | 285 (3,461) | 6 |
| 43 px | 13,377 | 454 (98%) | 419 (91%) | 412 (10,606) | 4, two level |
| Unshrunk, 31 to 139 px | 21,991 | 451 (98%) | 411 (89%) | 398 (17,324) | 5, one level |

- **Passed, both rules:** 62 more mines (23 needed) and ahead in six flights (four needed). A second count, written separately, gives
  the same totals in every row.
- **The gain depends on the ground.** Flight C (grass and wheel tracks) 87 of 95 against 57, E (stubble and a gravel track) 52 of 55 against 42,
  F (grass, soil and litter) 69 of 76 against 56, D (stubble) 65 of 69 against 58. On the mostly bare soil of A and B the generic model already finds nearly all: 65 of 66 against 64, 100 of 101 against 99,
  so "six of six" sounds stronger than it is: C alone gives 30 of the 62.
- **One measure goes the other way.** Counting only candidates that overlap the label by at least half, the pair finds 193 and the generic model
  210. The labels are loose: their longer side is typically 1.43 times the mine, so a mark that fits the mine closely can fail. Run 2's marks are
  typically 0.99 times the mine's length, the generic model's 1.11, which fits that explanation but does not prove it. At an overlap of 0.3 the pair
  leads, 353 against 340. This measure was listed beforehand as not judged. The test shows mines pointed at, not outlined better.
- **Luck explains almost none of it:** with the labels moved to random places in the same photos, either side "finds" about 3.
- **Seed 1 at 0.15 in place of run 2** finds 442 with 10,434 candidates, against 400 for the generic model with as many, ahead in four flights. Four more
  mines than run 2 for 3,029 more candidates, so run 2 stays the recommended one. The 4 to 80 cm filter changes little: 438 against 378.
- **The lead is smaller when mines are larger in the picture:** 105 more at 20 px, 62 at 30, 35 at 43 (where 48 photos had to be enlarged), 40 unshrunk.
  Unshrunk photos give 168 candidates each, three times as many to review. Do not expect the lead at 30 px in closer pictures.
- **Still a lot to look at:** 57 candidates per photo for 3.5 mines, 47 with the size filter.
- **The 24 missed mines** are plain to a person: half hidden in grass or under twigs, but also whole ones on open stubble and gravel. The strongest false
  alarms of run 2 are pale stones, a blue barrel's opening, litter, sticks, a shoe and people.

Seen afterwards, so an idea and not a result: run 2 alone at 0.20 finds 430 with only 3,079 candidates. It must not replace the generic model, because in
the DRC images models of this kind miss many items of other types.

Limits: nearly all the mines are one pale blue that stands out on this ground, so the figures flatter both detectors. The same few mines recur from photo
to photo, so 462 sightings are far fewer mines, and three of the six flights are from one evening. The photos were taken low and shrunk, which leaves them sharper than photos from survey height. This is
not a survey: no flight pattern, one owner, one kind of mine, no other munitions.

## Fine-tuned model (2026-12-25): do not use

> Trained with the loss fault described above, found on 2026-12-26. The fault does not explain its
> failure on survey imagery: without the spoiled layer it still finds 0 PFM-1 at 0.15 in DRC 3-1, 19-1 and
> the dry-grass tiles. Among all its proposals down to 0.01 it finds 3 of 18 in 3-1 and 5 of 10 in 19-1.
> Retraining with the fix was not tried.

**This model is worse than the generic baseline where it matters.** On the two real drone
images it finds none of the 28 PFM-1, even with the confidence cut-off lowered to 0.002. Keep `models/rtdetr-r18vd` as the
model. The result is recorded so that nobody repeats the run expecting it to help.

| Field | Value |
|---|---|
| Model directory | `models/rtdetr-r18-suland/` (not published; the owner keeps the only copy) |
| Started from | `models/rtdetr-r18vd` (SHA-256 above) |
| Training data | SULAND_v2 `data-iid/train` (CC-BY-4.0; academic research) |
| `model.safetensors` SHA-256 | `48fef9d694140e6ea6a92aeb890bcff397d004989b0b5bcb5b5be9c6124bd901` |
| Code commit | `51e66b7`, default settings, 20 epochs; epoch 19 kept (validation score 0.590) |
| Machine | One RTX PRO 4500 (32 GB), about 3 hours |

### Results

The training site flatters it. Per class, at confidence 0.15:

| Split | AP50 | PFM-1 / PMA-2 AP50 | Recall | Mine-free frames with a false alarm |
|---|---|---|---|---|
| `data-iid/test` (same site, other videos) | 72.4 | 68.3 / 76.5 | 75.7% | 58 of 2,737 |
| `data-ood/val` (held-out USA site) | 34.2 | 24.9 / 43.5 | 33.6% | 4 of 850 |

Against the generic model on the held-out site, class-agnostic, confidence 0.15. SULAND_v2 is
handheld, ground-level footage; the scaled rows only imitate survey altitude:

| Objects | Tiles | Generic recall | Fine-tuned recall | Generic AP50 | Fine-tuned AP50 |
|---|---|---|---|---|---|
| ~205 px (all 4,436 frames) | 1024 | 88.7% | **34.5%** | 50.6 | 31.7 |
| ~205 px (1,500 frames) | 640 | 88.9% | 32.4% | 31.1 | 29.4 |
| ~30 px (`--scale 0.146`) | 1024 | 67.8% | 6.0% | 69.0 | 8.9 |
| | 640 | 76.8% | 11.3% | 73.2 | 13.8 |
| ~15 px (`--scale 0.075`) | 1024 | 36.2% | 0.2% | 46.7 | 1.0 |
| | 640 | 60.0% | 3.4% | 64.1 | 5.9 |

Real drone survey images (DRC), items found at confidence 0.15:

| Image | Tiles | Generic: items, PFM-1, proposals | Fine-tuned: items, PFM-1, proposals |
|---|---|---|---|
| 19-1 (31 items, 10 PFM-1) | 1024 | 16, 4, 510 | **0, 0**, 1 |
| | 640 | 21, 8, 1,328 | 0, 0, 1 |
| 3-1 (131 items, 18 PFM-1) | 1024 | 87, 2, 1,325 | **4, 0**, 6 |
| | 640 | 109, 8, 3,285 | 11, 0, 14 |

### The cut-off is not the cause

Confidence is not comparable between models, so both were rescored keeping every
detection above 0.002 (`--min-conf 0.002`). Items found, with PFM-1 in brackets, 1024 px tiles:

| Highest-scoring proposals reviewed | 19-1 generic | 19-1 fine-tuned | 3-1 generic | 3-1 fine-tuned |
|---|---|---|---|---|
| 50 | 2 (0) | 1 (0) | 13 (0) | 11 (0) |
| 500 | 16 (4) | 1 (0), only 74 exist | 57 (0) | 12 (0) |
| 1,000 | 21 (6) | | 81 (1) | 14 (0) |

- 640 px tiles do not rescue it: at most 20 items in 3-1 within 2,000 proposals, none in 19-1,
  and no PFM-1 in either.
- Magnifying further helps in one case. With 320 px tiles on 3-1 its first 25 proposals find 18
  items, against 7 for the generic model at 1024 px. It then stalls at 29 of 131, however many
  are reviewed, still with no PFM-1, and finds nothing in 1,000 proposals on 19-1.
- On the held-out site (1,500 full-size frames), reviewing one proposal per frame finds 37.1% of
  mines against 54.2% for the generic model; at five per frame, 38.3% against 84.6%. The two are
  level only at one proposal per two frames (36.6% and 35.8%).
- The 0.05 floor in the tables above lowers the fine-tuned AP50 slightly: 32.0 becomes 33.2,
  against 51.2 for the generic model.

### What it does better, and where it fails

- Far less clutter: 69% of its proposals on the held-out site are mines, against 7%, and it
  raises a false alarm on 4 of 850 mine-free frames, against 849. That is no use when it misses
  two mines in three.
- Failures at full size concentrate in the oblique sequences US1, US2 and US3 (5% to 10% recall)
  and in US4 (11%). All 50 worst images are from US2. The best sequence, US8, reaches 73%.
- In the drone images it finds a few items, such as an anti-tank mine, an IED and
  plastic replicas, and misses almost everything else.

### Likely reasons (not proven)

- 6,269 training images with a mine come from videos of one Italian site, and neighbouring
  frames are nearly alike. The model appears to have learned that site and those two objects,
  and lost the generic model's habit of proposing any object that stands out.
- Validation used the same site, so its score (about 75 AP50 at full size) never showed the
  problem. The validation score had also stopped improving much after epoch 6.

Before another run: hold out whole Italian videos and add imagery from another site for choosing the
checkpoint (never `data-ood` or the DRC images), and score a short run on the drone images
before paying for a long one. Real drone training images are likely to matter more than more epochs.

Limits: one training run with one seed; two drone images holding the same kinds of item.
