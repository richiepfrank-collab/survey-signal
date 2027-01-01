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

## PFM-1 from other sources (searched 2026-12-26)

Every PFM-1 the second detector was trained on came from one research group, so this search looked for others.
**No set was found that is drone imagery, independent, licensed and downloadable.** The first two were tests until 2026-12-27; since then
they are training data (`--phone`, below) and no longer a test for anything trained with them. Do not train on the others.

| Source | Content | Licence | Limits |
|---|---|---|---|
| "Honors thesis" photos, [copy in SafeMine](https://github.com/sunand284517/SafeMine/tree/main/Combined%20Landmine%20Detection.v1-all-images.yolov8) ([original](https://universe.roboflow.com/honors-thesis-rsqz3/combined-landmine-detection)) | 482 photos with 618 PFM-1 in several colours, on soil, gravel, leaves, grass and snow. **Used:** 121 look steeply down; 73 now train, 27 choose checkpoints, 21 left out | CC BY 4.0, stated in its files | Phone, stretched to 512 x 512; no author named; may share its origin with SULAND_v2 USA |
| [phartmann04/pfm1-dataset](https://huggingface.co/datasets/phartmann04/pfm1-dataset) | 45 clips of a bright green replica on many grounds. **Used:** 32 frames; 26 now train, 6 choose checkpoints | CC0 | Phone; one very visible colour |
| [Luca207/original_landmines](https://huggingface.co/datasets/Luca207/original_landmines) | 131 sharp drone frames straight down; mines 31 to 139 px long, on soil, grass, stubble and gravel. **Used as a test on 2026-12-31** (passed, `models/README.md`); no training on them unless the project's owner agrees, because they would stop being a test | CC BY 4.0 since 2026-12-31; credit Luca Nicolae, who also [agreed to testing and training](https://huggingface.co/datasets/Luca207/original_landmines/discussions/2) | Exact 3D-printed replicas, all but one in the same pale blue; six flights, so the same mines recur; boxes vary in tightness and two are not mines |
| [MineInsight](https://github.com/mariomlz99/MineInsight) (Royal Military Academy, Belgium) | 15 PFM-1 positions with RGB, seen from a ground robot; look like inert originals. **Used:** 237 frames, 14 mines | CC BY-NC-SA 4.0: keep the images out of this repository | Slanted view, one forest floor; links described as temporary (21 December 2026) |
| [Oak Ridge National Laboratory](https://doi.org/10.2172/3384814) | Drone survey, thermal and RGB; four "makeshift" PFM-1 according to a search extract | Not seen | Report not opened; unknown whether images are released |

Roboflow, Kaggle, figshare, Mendeley, OSTI and dataset indexes were blocked, so more may exist there.

## Other open drone surveys (searched 2026-12-26)

A wider search: any mine or munition, real photos with surveyed points, plain ground, and small objects. Each entry was
opened at its source and a sample read. **Still no open, labelled drone survey with PFM-1 from an unrelated group.**

**Real drone photos with surveyed ground points**, to check map positions (none has mines):

| Source | Content | Licence | Limits |
|---|---|---|---|
| [EuroSDR benchmark, Wards Hill Quarry](https://zenodo.org/records/10059050) | DJI Phantom 4 RTK, with and without RTK, about 55 m up; 59 surveyed points. **Most thorough** | CC BY 4.0 | **Measured 2026-12-27** (`tasks/todo.md`). Names in the coordinate sheet sit one row above their values, and GF8's are missing; ground varies by 28 m; one solid 43 GB archive pair |
| [Pistachio orchard, Spain](https://zenodo.org/records/7271542) | DJI, ordinary GPS, 86 photos straight down, 55 m; 5 points on near-flat ground | CC BY 4.0 | Targets must be clicked; survey accuracy not stated |
| [Iuvanum theatre, Italy](https://zenodo.org/records/17431997) | DJI Mini 4 Pro, about 22 m up; targets surveyed to about 1 cm | CC BY 4.0 | One 6.4 GB archive; stepped ground |
| [Helenenschacht](https://github.com/OpenDroneMap/odm_data_helenenschacht) | Autel, RTK, 50 m; target pixels already listed for 35 photos | GPL-3.0 | Tilted 10 degrees |

**Ground without mines**, to count false alarms and as empty backgrounds. The first two were used for that on 2026-12-27
(`models/README.md`), so do not train on them:

| Source | Content | Licence | Limits |
|---|---|---|---|
| [GeoNadir open collection](https://registry.opendata.aws/geonadir-fair-data/) | 8,356 surveys. Useful: 7879 and 8062 (red stony ground, Australia, 5 to 6 mm per pixel); 862 to 864, 577 and 587 (US desert, about 8.5 mm) | CC BY 4.0 | Vehicles, fences and markers to mask; few other dry sites this fine |
| GeoNadir, used for training on 2026-12-27 | 40 windows each from 59, 62, 64, 66, 3681 (Australia), 12810, 15851, 17816 (Arizona), 9875 (California), 18167 (Argentina), 20161 (Lesotho): red sand, spinifex, clay, gravel, rock, steppe | CC BY 4.0 | Do not count false alarms on them for a model trained on them; no gain from them (`models/README.md`) |
| GeoNadir, second false-alarm test on 2026-12-27 | 60 windows each from 2506, 7880, 8042, 10962 (Australia), 16520 (Mexico), 17441 (Arizona), 4369 (Washington State), 17733 (New Mexico), 20897 (Texas), 18908 and 19027 (South Africa), 4.2 to 9.0 mm | CC BY 4.0 | Test only, the builder refuses them; 7880, 17733, 18908, 19027 and 20897 are mixed ground |
| [Kalahari, Botswana](https://zenodo.org/records/16874171) | Three mosaics of sand, dry grass and scrub, about 6 mm | CC BY 4.0 | Mosaics only |
| [Swiss river gravel](https://zenodo.org/records/6415047) | 762 photos, about 1.5 mm | CC BY 4.0 | Three places; rounded wet stones |
| [Nima, Tibet](https://zenodo.org/records/4899184) | Dry gravel fan, 7.7 mm; in the second false-alarm test | CC BY 4.0 | Mosaic only; two vehicles; test only |

**Small objects**, for training: [PlasticObs+](https://zenodo.org/records/15126023) (CC BY 4.0) has 9,027 boxes on real litter
in 661 pictures at 2 mm per pixel, mostly 5 to 40 cm long, on grass, stubble and soil. One festival site.

**Mines and munitions:** little is usable.

| Source | Content | Licence | Limits |
|---|---|---|---|
| [Penn student flights](https://github.com/pranavgupta55/5810FinalProject/tree/main/realTesting) | Drone video at 3 to 5 m over PFM-1 replicas on lawn and mud | MIT, for the repository | Bright turquoise; low-resolution video with another detector's boxes drawn on it; few replicas; no labels |
| [UnVeilX](https://github.com/UnVeilX/slm-od-ml-comparison/tree/main/datasets) | 98 DJI frames of POM-2 and POM-3 models | MIT, for the repository | One patch of grass; shrunk |
| [ROCX 2025](https://storymaps.arcgis.com/collections/90b818e2ac2f4844bf1714142d446257?item=10) (Rochester Institute of Technology, Royal Military Academy) | 110 printed PFM-1, other munitions and litter; RGB drone mosaic, 4.34 mm per pixel; [GPS points](https://storymaps.arcgis.com/stories/2d651295ed5c4dc88042fef89cea69d4). **Best lead**, found 2026-12-27 | **None stated**; the owners are being asked | Until they answer: no images, labels or results here, and no training |

Not found: open surveys of Ukraine, the Middle East or the Sahel, or of building rubble, finer than 8 mm per pixel.
Mendeley, Roboflow, IEEE DataPort, USGS and figshare were blocked here.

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

**With `--phone DIR`** (2026-12-27) the set also takes phone photos of PFM-1, sorted beforehand into YOLO `train` and `val` folders. Each
training photo is saved in three directions, and half of the pasted PFM-1 are cut from these photos, three quarters of them
repainted in real mine colours. The 33 held-out photos join validation, but show the same few mines as the training ones.

## Workflow

```bash
# after downloading a source into data/raw/<name>/
python scripts/prepare_labels.py --source data/raw/<name> --out data/yolo
# Fine-tuning: see docs/TRAINING.md (the DRC orthomosaics are for evaluation only).
MINEMARK_MODEL=models/rtdetr-r18vd minemark serve
```

Keep a held-out test split from a *different* flight/site than training — same-site splits wildly overstate performance, and honest metrics are the credibility of this project.
