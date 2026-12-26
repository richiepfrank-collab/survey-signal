# Fine-tuning on SULAND_v2

This turns the generic COCO baseline into a detector for the two surface mine
types in SULAND_v2, and scores it on a site it never saw during training.

**Read first**

- **This recipe has been run once, and the model was worse than the generic baseline** on the
  held-out site and on real drone images, where it found none of 28 PFM-1 (2026-12-25; see
  `models/README.md`). Do not expect a rerun with the default settings to help.
- SULAND_v2 is published under CC-BY-4.0, and its dataset card states it is
  intended for academic research. Credit the authors (Lekhak et al., 2026,
  arXiv:2607.28996; original SULAND by Vivoli, Bertini, and Capineri) wherever
  you publish a model or result trained on it.
- It covers two mine types (PFM-1 "butterfly" and PMA-2 "starfish"), filmed in
  Italy (training) and the USA (held out). A good score says nothing about
  other ordnance, terrain, or burial. Survey-assist only; never a clearance claim.

## What you need

One GPU with 24 GB of memory and about 120 GB of disk. The two archives used
here are 16.7 GB and 7 MB; the disk allowance covers the archive, the unzipped
images, and the merged copy.

## Commands

Run these on the GPU machine. `tmux` keeps the job alive if your connection drops.

```bash
apt-get update && apt-get install -y unzip rsync tmux
tmux new -s train

cd /workspace
git clone https://github.com/richiepfrank-collab/survey-signal && cd survey-signal
pip install -e ".[train,geotiff]"   # geotiff: step 6 reads survey orthomosaics
pip install hf_transfer             # some GPU images (Runpod's) turn this on without installing it
python -c "import rasterio, torch; assert torch.cuda.is_available(), 'no GPU visible'"

# 1. Starting checkpoint (Apache-2.0)
python scripts/stage_model.py --repo PekingU/rtdetr_r18vd --out models/rtdetr-r18vd

# 2. Dataset: download, unzip, merge (steps from the dataset card)
python - <<'PY'
from huggingface_hub import hf_hub_download
repo = "SagarLekhak/SULAND_v2_RGB_Surface_Landmine_Dataset"
for name in ("Annotation_files_for_SULAND_v2.zip", "SULAND_images.zip"):
    hf_hub_download(repo_id=repo, filename=name, repo_type="dataset", local_dir="./datasets/")
PY
unzip -q ./datasets/Annotation_files_for_SULAND_v2.zip -d ./datasets
unzip -q ./datasets/SULAND_images.zip -d ./datasets
rsync -a ./datasets/SULAND_images/ ./datasets/SULAND_v2/

# 3. A short rehearsal, then train on the Italian site; the best checkpoint lands in
#    models/rtdetr-r18-suland
python scripts/train.py --data datasets/SULAND_v2 --init models/rtdetr-r18vd \
    --out models/rehearsal --epochs 1 --steps-per-epoch 50
python scripts/train.py --data datasets/SULAND_v2 \
    --init models/rtdetr-r18vd --out models/rtdetr-r18-suland

# 4. Score it: same-site test set, then the held-out USA site
python scripts/evaluate.py --model models/rtdetr-r18-suland --data datasets/SULAND_v2 \
    --split data-iid/test --out models/rtdetr-r18-suland/eval-iid-test.json
python scripts/evaluate.py --model models/rtdetr-r18-suland --data datasets/SULAND_v2 \
    --split data-ood/val --out models/rtdetr-r18-suland/eval-ood.json

# 5. The runs that match the generic baseline in models/README.md: any label may match,
#    at full size and at survey size (~30 px and ~15 px), with the app's tiles and 640 px tiles
score() { python scripts/evaluate.py --model models/rtdetr-r18-suland \
    --data datasets/SULAND_v2 --split data-ood/val --class-agnostic "${@:2}" \
    --out models/rtdetr-r18-suland/eval-ood-$1.json; }
score agnostic
for tile in 1024 640; do
  score sample1500-tile$tile --sample 1500 --tile $tile
  score scale0.146-tile$tile --scale 0.146 --tile $tile
  score scale0.075-tile$tile --scale 0.075 --tile $tile
done

# 6. Real drone imagery: two DRC survey images with 31 and 131 labelled surface items
#    (CC BY 4.0; 61 MB and 644 MB)
mkdir -p data/raw/drc
drc=https://zenodo.org/api/records/19100554/files
curl -L -o data/raw/drc/19-1.tif $drc/19-1_Field2_Mavic3E_RGB_0days.tif/content
curl -L -o data/raw/drc/3-1.tif \
    $drc/3-1%20Field1_RGB_PreBurial_ortho_georeferenced_transparent.tif/content
for name in 19-1 3-1; do for tile in 1024 640; do
  python scripts/evaluate.py --model models/rtdetr-r18-suland --labels data/drc/$name.json \
      --image data/raw/drc/$name.tif --tile $tile \
      --out models/rtdetr-r18-suland/eval-drc-$name-tile$tile.json
done; done
```

Step 6 is the closest thing here to real use. Compare "Reviewing the top N proposals"
with the generic baseline in `models/README.md`, not the counts at one confidence:
two models' confidence values do not mean the same thing. If a model makes too few proposals
to fill that list, add `--min-conf 0.002`. Never train or choose
checkpoints on these images.

`train.py` expects `datasets/SULAND_v2/data-iid/{train,val}/{images,labels}`.
If the archives unpack differently, it stops and prints what it found.

## While it runs

- Measured on 2026-12-25: an RTX 4090 with 16 CPU cores trains at about 60 images per
  second with the default settings, using 5.4 GB of GPU memory. 16 workers or `--amp`
  changed that by less than 10%. An RTX PRO 4500 averaged about 47: 3 hours for 20 epochs,
  then 22 minutes for steps 4 to 6 with three scoring runs at a time.
- The log prints images per second. Training images × epochs ÷ that rate is the
  time remaining. To shorten a first run, pass `--epochs 8`.
- Mosaics take several times longer to prepare than plain windows. If the GPU sits
  partly idle (`nvidia-smi`), raise `--workers` towards the number of CPU cores.
- If the machine stops, rerun the same `train.py` command with `--resume`.
- `--amp` roughly halves memory use and speeds training up; if the loss turns
  into `nan`, the script stops and tells you to drop the flag.

## Afterwards

1. Copy `models/rtdetr-r18-suland/` off the machine **before** terminating it.
   You need `config.json`, `model.safetensors`, `preprocessor_config.json`,
   `training_run.json`, and the `eval-*.json` reports. `last-checkpoint.pt`
   is only for resuming and can be left behind.
2. Record the SHA-256 printed at the end of training in `models/README.md`.
3. Quote the `data-ood/val` numbers. The validation numbers printed during
   training picked the checkpoint, so they flatter it.
4. Open the `worst_images` list in `eval-ood.json` and look at the misses.
5. Serve it: `MINEMARK_MODEL=models/rtdetr-r18-suland minemark serve`.

## What the scripts do

- **Training windows match inference.** The app detects on 1024-pixel tiles, so
  each training sample is a tile-sized window from a frame, usually one that
  contains an object. Object-free frames are kept as negatives.
- **Half the samples imitate survey altitude.** SULAND_v2 is close-range footage,
  so its mines are far larger than in drone imagery: a 12 cm mine is about 38 px
  long in the DRC's Mavic 3E images flown at 12 m, and smaller from higher up.
  With `--small-prob 0.5` (the default), half the training samples are mosaics:
  the frame is shrunk until one of its objects spans 10 to 60 px (`--small-size`),
  and object-free frames at the same scale fill the rest of the tile. Both kinds of
  sample therefore hold objects about equally often. RT-DETR's loss is averaged
  over the objects in a batch, so extra mines in the mosaics would drown out the
  full-size ones. Pass `--small-prob 0` for full-size windows only. Shrinking a close-up does not
  reproduce a real drone camera, so confirm on real survey imagery.
- **The saved checkpoint must do well at both sizes.** Each epoch scores
  full-size validation frames and a fixed set of such mosaics made from them. The
  mean of the two AP@0.5 values picks the checkpoint; `training_run.json` lists both.
- **Evaluation runs the app's detector.** `evaluate.py` calls the same tiled
  inference and seam merging as `minemark serve`, so its numbers describe what
  a reviewer would see.
- **Metrics.** AP@0.5 and AP@[0.5:0.95] per class; precision, recall, and missed
  objects at the app's default confidence; false alarms on object-free images.
  AP is computed in-repo (101-point interpolation, no size buckets), so expect
  small differences from pycocotools or Ultralytics figures.
- **The held-out site is protected.** `train.py` refuses any `data-ood` split.
