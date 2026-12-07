# Fine-tuning on SULAND_v2

This turns the generic COCO baseline into a detector for the two surface mine
types in SULAND_v2, and scores it on a site it never saw during training.

**Read first**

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
pip install -e ".[train]"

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

# 3. Train on the Italian site; the best checkpoint lands in models/rtdetr-r18-suland
python scripts/train.py --data datasets/SULAND_v2 \
    --init models/rtdetr-r18vd --out models/rtdetr-r18-suland

# 4. Score it: same-site test set, then the held-out USA site
python scripts/evaluate.py --model models/rtdetr-r18-suland --data datasets/SULAND_v2 \
    --split data-iid/test --out models/rtdetr-r18-suland/eval-iid-test.json
python scripts/evaluate.py --model models/rtdetr-r18-suland --data datasets/SULAND_v2 \
    --split data-ood/val --out models/rtdetr-r18-suland/eval-ood.json
```

`train.py` expects `datasets/SULAND_v2/data-iid/{train,val}/{images,labels}`.
If the archives unpack differently, it stops and prints what it found.

## While it runs

- The log prints images per second. Training images × epochs ÷ that rate is the
  time remaining. To shorten a first run, pass `--epochs 8`.
- If the machine stops, rerun the same `train.py` command with `--resume`.
- `--amp` roughly halves memory use and speeds training up; if the loss turns
  into `nan`, the script stops and tells you to drop the flag.

## Afterwards

1. Copy `models/rtdetr-r18-suland/` off the machine **before** terminating it.
   You need `config.json`, `model.safetensors`, `preprocessor_config.json`,
   `training_run.json`, and the two `eval-*.json` reports. `last-checkpoint.pt`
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
- **Evaluation runs the app's detector.** `evaluate.py` calls the same tiled
  inference and seam merging as `minemark serve`, so its numbers describe what
  a reviewer would see.
- **Metrics.** AP@0.5 and AP@[0.5:0.95] per class; precision, recall, and missed
  objects at the app's default confidence; false alarms on object-free images.
  AP is computed in-repo (101-point interpolation, no size buckets), so expect
  small differences from pycocotools or Ultralytics figures.
- **The held-out site is protected.** `train.py` refuses any `data-ood` split.
