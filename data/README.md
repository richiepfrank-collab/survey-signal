# Open datasets for training

No data ships in this repo. All sources below are openly published; check each license before redistribution.

For the locally staged DRC demo orthomosaic, its exact source, license,
checksum, and training-label status are recorded in [DRC_PROVENANCE.md](DRC_PROVENANCE.md).

**0. SULAND_v2 — the dataset the training recipe uses.**
33,771 UAV/UGV RGB images with 12,433 boxes for PFM-1 and PMA-2 surface mines, in YOLO format, with an Italian training site and a separate USA site for held-out evaluation. CC-BY-4.0; the dataset card states it is intended for academic research. Recipe: [docs/TRAINING.md](../docs/TRAINING.md). Source: https://huggingface.co/datasets/SagarLekhak/SULAND_v2_RGB_Surface_Landmine_Dataset (paper: https://arxiv.org/abs/2607.28996).

**1. Baur et al. 2026 — seeded-minefield UAV benchmark (evaluation only, not for training).**
34 open multimodal UAV/geophysical datasets over a 143-item seeded test field, including RGB from 12 m. This is the main real survey-altitude test imagery, and its sites share one layout, so training on any of them would spoil it. Images 19-1 and 3-1 have boxes in `data/drc/`; for the others the item placement is published but boxes still have to be drawn: see [DRC_PROVENANCE.md](DRC_PROVENANCE.md). Follow the *Data Availability* section of the paper for the archive links and interactive web map: https://www.mdpi.com/2072-4292/18/13/2182

**2. Binghamton University PFM-1 drone flights** — see the shortlist below.

**3. UAV VNIR hyperspectral landmine/UXO benchmark** (labels/geometry reusable): https://arxiv.org/abs/2510.02700

**4. Roboflow Universe** — search "UXO", "landmine", "ordnance"; several small community-labeled sets exist. Verify licenses; use as augmentation only.

## Drone-view training data: shortlist (searched 2026-12-25)

SULAND_v2 alone did not work (`models/README.md`), so this search looked for mines seen from
above, on several sites, with a usable licence. **No ready-made set meets all of that.** The best
route is a small real core plus objects pasted onto varied drone backgrounds.

| Source | What it adds | Licence | Limits |
|---|---|---|---|
| [Binghamton PFM-1 tiles](https://github.com/joelUSD/PFM1-Detection), folder `BinghamtonDataset` | 1,278 tiles cut from six drone flights; real PFM-1, about 45 px long, on lawn and dry grass. **The two sand flights hold mines pasted in from Datasets 8 and 9, not real ones** (seen 2026-12-26) | **Confirmed for the lawn only:** those flights (5 Nov 2019) are in the university's CC BY 4.0 series. The dry grass (16 Mar 2020) and sand (14 Apr 2021) flights are not listed there; this copy says MIT and Apache-2.0 | Use the dry grass as a test. The lawn repeats Datasets 8 and 9. Do not use the sand, for training or testing. Same research group as the DRC images, so the mines themselves may be the same |
| [Binghamton Datasets 8 and 9](https://orb.binghamton.edu/geology_fac/11) (series page) | 183 photos (about 1032 px) with matching Pascal VOC boxes: 189 PFM-1 and 38 casing boxes from three lawn, three stony-soil and one gravel flight. **Opened and checked 2026-12-26:** all pairs match; five items cut by a photo's edge were unlabelled and are added by the builder | CC BY 4.0 | Downloads need a person in a browser (human check). Every photo is centred on an item; the flights over each ground repeat one layout. Datasets 10 to 24 (15 sand flights, 13 May 2020, two without mines) are not opened yet |
| [Munich gardens](https://zenodo.org/records/18757882) | Backgrounds: 24 mosaics, five gardens, 3.2-7.9 mm per pixel; masks for soil, stone, grass, litter | CC BY 4.0 | No mines; use the full mosaics and split by garden |
| [RumexDrone](https://zenodo.org/records/25233056) | Backgrounds: 13,575 images of Swiss grassland, about 1-1.5 mm per pixel | CC BY 4.0 | No mines; little bare soil |
| [Counting Canola](https://zenodo.org/records/11055599) | Backgrounds: bare soil, stubble, seedlings; 54 image sets | CC BY 4.0 | No mines; flown at 2 m, so shrink it |
| [UAVVaste](https://zenodo.org/records/8214061) | 772 drone images, 3,718 pieces of litter: hard negatives or pretraining | CC BY 4.0 | No mines |
| [AMLID](https://zenodo.org/records/18001447) | 1,097 plain RGB drone images of 21 simulated mine types | CC BY 4.0 | One site (Kansas); mines only 10-26 px and often brightly coloured; probably no PFM-1 |

Only with someone's permission or access:

- [Luca207/original_landmines](https://huggingface.co/datasets/Luca207/original_landmines): 131 sharp
  drone frames with 464 boxes. **No licence is stated, so do not use it** unless the uploader grants one.
- UNDP Ukraine, HALO Trust and UADamage field images, and two Oak Ridge National Laboratory
  collections (2026): described publicly, no download found.

Checked and not useful: CTX-UXO (phone photos), UnVeilX POM-2/POM-3 (one patch of grass), UXOTi_NPA
(thermal), and most Roboflow "landmine" sets (web pictures with doubtful licences).

Backgrounds of desert, rubble or gravel at under 1 cm per pixel were not found. Some hosts were
blocked during the search (Roboflow, Kaggle, Mendeley, figshare, IEEE DataPort, OSTI,
OpenAerialMap), so this list is not complete.

Pasted or rendered objects help only alongside real drone images: in one landmine study
(arXiv 2611.40200, read only as a search extract) training on synthetic images alone gave about 14
mAP50. Keep one real background out of training to choose checkpoints, and never use
the DRC images or `data-ood` for that.

## PFM-1 from other sources, for testing only (searched 2026-12-26)

Every PFM-1 the second detector was trained on came from one research group, so this search looked for others.
**No set was found that is drone imagery, independent, licensed and downloadable.** Do not train on any of these.

| Source | Content | Licence | Limits |
|---|---|---|---|
| "Honors thesis" photos, [copy in SafeMine](https://github.com/sunand284517/SafeMine/tree/main/Combined%20Landmine%20Detection.v1-all-images.yolov8) ([original](https://universe.roboflow.com/honors-thesis-rsqz3/combined-landmine-detection)) | 482 photos with 618 PFM-1 in several colours, on soil, gravel, leaves, grass and snow. **Used:** 121 look steeply down | CC BY 4.0, stated in its files | Phone, stretched to 512 x 512; no author named; may share its origin with SULAND_v2 USA |
| [phartmann04/pfm1-dataset](https://huggingface.co/datasets/phartmann04/pfm1-dataset) | 45 clips of a bright green replica on many grounds. **Used:** 32 frames | CC0 | Phone; one very visible colour |
| [Luca207/original_landmines](https://huggingface.co/datasets/Luca207/original_landmines) | 131 sharp drone frames straight down; mines about 70 px, on soil, stubble and gravel. **Best match** | None stated | Needs the owner's permission; pale, probably printed replicas |
| [MineInsight](https://github.com/mariomlz99/MineInsight) (Royal Military Academy, Belgium) | 15 PFM-1 positions with RGB, seen from a ground robot; look like inert originals. **Used:** 237 frames, 14 mines | CC BY-NC-SA 4.0: keep the images out of this repository | Slanted view, one forest floor; links described as temporary (21 December 2026) |
| [Oak Ridge National Laboratory](https://doi.org/10.2172/3384814) | Drone survey, thermal and RGB; four "makeshift" PFM-1 according to a search extract | Not seen | Report not opened; unknown whether images are released |

Roboflow, Kaggle, figshare, Mendeley, OSTI and dataset indexes were blocked, so more may exist there.

## Drone-view training set (built 2026-12-26)

`scripts/build_drone_set.py` turns Datasets 8 and 9 plus background imagery into a set that
`scripts/train.py` can read. Nothing it uses is published here; the script and its fixed seed
rebuild it from the sources.

| Part | Images | Content |
|---|---|---|
| Train, real | 330 | 165 lawn and stony-soil photos, each once as supplied and once shifted so that the item is not in the middle |
| Train, pasted | 600 | Mines and casings cut from those photos, at true scale and in varied colours, on Munich gardens and Counting Canola fields; unlabelled leaves and stones beside them |
| Train, empty | 300 | The same backgrounds plus UAVVaste, half of the garden and field ones with pasted leaves and stones |
| Validation | 54 | Real photos only: the gravel flight (18 items) and 36 windows of the Freiham garden, which training never sees |

Limits: only about 46 distinct PFM-1 placements feed the training part, all from one university's
mines; pasted items have no cast shadow; 18 validation items make a noisy score (one item is over
5 points of recall), and the gravel flight is from the same research group, so it is a new
ground, not an independent source. The DRC images, SULAND_v2 `data-ood` and the Binghamton dry-grass
tiles stay out of training and checkpoint choice, as tests.

## Workflow

```bash
# after downloading a source into data/raw/<name>/
python scripts/prepare_labels.py --source data/raw/<name> --out data/yolo
# Fine-tuning: see docs/TRAINING.md (the DRC orthomosaics are for evaluation only).
MINEMARK_MODEL=models/rtdetr-r18vd minemark serve
```

Keep a held-out test split from a *different* flight/site than training — same-site splits wildly overstate performance, and honest metrics are the credibility of this project.
