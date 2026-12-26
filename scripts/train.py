"""Fine-tune the staged RT-DETR checkpoint on a YOLO-format detection dataset.

    python scripts/train.py --data datasets/SULAND_v2 \\
        --init models/rtdetr-r18vd --out models/rtdetr-r18-suland

Training mirrors how the app detects: the app runs the model on 1024-pixel
tiles, so each training sample is a tile-sized window cut from a frame (biased
towards windows that contain an object). After every epoch the app's own tiled
detector scores a fixed sample of the validation split, and the checkpoint with
the best AP@0.5 is what ends up in ``--out``, ready for ``MINEMARK_MODEL``.

SULAND_v2 is close-range footage, so its objects are far larger than they look
from a survey drone. A share of the training samples (``--small-prob``) are
therefore mosaics: the frame shrunk until one object spans ``--small-size`` pixels,
surrounded by object-free frames at the same scale. An object-free frame gives an
object-free mosaic, so both kinds of sample hold objects about equally often.
The checkpoint is then chosen on the mean of two AP@0.5 scores, for full-size
validation frames and for such mosaics of them; full-size frames alone would
still favour a model that only finds large objects.

Honest-metrics rule: this script only ever reads the training site
(``data-iid``). The other-site split (``data-ood``) is for
``scripts/evaluate.py`` after training, and is refused here so it cannot leak
into model selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import format_report, predict, summarize
from yolo_data import (
    Record,
    boxes_in_crop,
    describe,
    load_split,
    read_class_names,
    sample_crop,
    small_object_mosaic,
)

HELD_OUT_MARKER = "data-ood"
DEFAULT_NAMES = {0: "Butterfly (PFM-1)", 1: "Starfish (PMA-2)"}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", required=True, type=Path, help="dataset root (holds data-iid/)")
    p.add_argument("--init", required=True, type=Path,
                   help="local RT-DETR directory to start from (see models/README.md)")
    p.add_argument("--out", required=True, type=Path, help="where the best model is written")
    p.add_argument("--train-split", default="data-iid/train")
    p.add_argument("--val-split", default="data-iid/val")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4, help="head learning rate; backbone gets 10%%")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--val-images", type=int, default=400,
                   help="validation images scored each epoch (half with objects)")
    p.add_argument("--small-prob", type=float, default=0.5,
                   help="share of training samples that are mosaics of shrunken frames, to "
                        "imitate survey altitude (0 turns this off)")
    p.add_argument("--small-size", type=float, nargs=2, default=(10.0, 60.0),
                   metavar=("MIN", "MAX"), help="object length in those mosaics, in tile pixels (log-uniform)")
    p.add_argument("--select-class", metavar="NAME",
                   help="choose the checkpoint on this class's AP@0.5 alone (default: the mean "
                        "over classes, in which a class with few objects counts as much)")
    p.add_argument("--steps-per-epoch", type=int,
                   help="cap optimiser steps per epoch (default: one window per training image)")
    p.add_argument("--limit", type=int, help="use only the first N images of each split")
    p.add_argument("--amp", action="store_true", help="mixed precision (faster; watch for NaNs)")
    p.add_argument("--resume", action="store_true", help="continue from --out/last-checkpoint.pt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)
    if not 0 <= args.small_prob <= 1:
        p.error("--small-prob must be between 0 and 1")
    if not 0 < args.small_size[0] <= args.small_size[1]:
        p.error("--small-size needs 0 < MIN <= MAX")
    for split in (args.train_split, args.val_split):
        if HELD_OUT_MARKER in Path(split).parts or HELD_OUT_MARKER in split:
            p.error(f"{split} is the held-out other-site split. Train and select on the training "
                    "site only, then score it once with scripts/evaluate.py.")
    return args


def pick_validation_sample(records: list[Record], n: int, seed: int) -> list[Record]:
    """A fixed sample, half with objects and half without where the split allows."""
    rng = random.Random(seed)
    positives = [r for r in records if r.boxes]
    negatives = [r for r in records if not r.boxes]
    rng.shuffle(positives)
    rng.shuffle(negatives)
    n_pos = min(len(positives), max(n // 2, n - len(negatives)))
    return positives[:n_pos] + negatives[:n - n_pos]


def small_validation(records: list[Record], object_px: tuple[float, float], tile: int, seed: int,
                     out_dir: Path) -> list[Record]:
    """One fixed mosaic around each validation frame, with or without objects."""
    positives, negatives = [r for r in records if r.boxes], [r for r in records if not r.boxes]
    if not positives:
        return []
    mosaics = []
    for i, record in enumerate(records):
        image, boxes = small_object_mosaic(record, positives, negatives,
                                           random.Random(f"{seed}-val-{i}"), tile, object_px)
        path = out_dir / f"mosaic_{i:04d}.png"
        image.save(path)
        mosaics.append(Record(path, tile, tile, boxes))
    return mosaics


def selection_score(report: dict, class_name: str | None) -> float:
    """AP@0.5 of one class, or the mean over classes."""
    return (report["per_class"][class_name]["ap50"] if class_name else report["map50"]) or 0.0


def score_real_queries_only(model) -> None:
    """Keep the denoising copies out of the final layer's loss.

    In training, RT-DETR also decodes noisy copies of the labels. transformers (seen in 4.57.6)
    removes them from every decoder layer's loss except the last, where they win the matching
    because they start next to the answer. The real queries, the only ones used for detection,
    are then all taught "no object", and confidence falls the longer the training runs.
    Fixed upstream in 5.18.0 (huggingface/transformers#48528); this project uses 4.x, and slicing
    twice is harmless.
    """
    original = model.loss_function

    def loss(logits, labels, device, pred_boxes, config, *args, **kwargs):
        real = config.num_queries  # the copies come first
        return original(logits[:, -real:], labels, device, pred_boxes[:, -real:], config,
                        *args, **kwargs)

    model.loss_function = loss


def build_dataset(records: list[Record], processor, tile: int, seed: int,
                  small_prob: float = 0.0, small_size: tuple[float, float] = (10.0, 60.0)):
    import torch
    from PIL import Image, ImageEnhance

    positives, negatives = [r for r in records if r.boxes], [r for r in records if not r.boxes]

    class TileWindows(torch.utils.data.Dataset):
        epoch = 0

        def __len__(self) -> int:
            return len(records)

        def __getitem__(self, index: int) -> dict:
            record = records[index]
            # Reseeded per (run, epoch, image): reproducible, and different every epoch.
            rng = random.Random(f"{seed}-{self.epoch}-{index}")
            if small_prob and rng.random() < small_prob:
                window, boxes = small_object_mosaic(record, positives, negatives, rng, tile,
                                                    small_size)
                cw = ch = tile
            else:
                crop = sample_crop(record, rng, tile)
                x0, y0, cw, ch = crop
                with Image.open(record.image) as image:
                    window = image.convert("RGB").crop((x0, y0, x0 + cw, y0 + ch))
                boxes = boxes_in_crop(record.boxes, crop)
            if rng.random() < 0.5:
                window = window.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                boxes = [(c, cw - x2, y1, cw - x1, y2) for c, x1, y1, x2, y2 in boxes]
            window = ImageEnhance.Brightness(window).enhance(rng.uniform(0.75, 1.25))
            window = ImageEnhance.Contrast(window).enhance(rng.uniform(0.75, 1.25))
            pixel_values = processor(images=window, return_tensors="pt")["pixel_values"][0]
            return {
                "pixel_values": pixel_values,
                "labels": {
                    "class_labels": torch.tensor([b[0] for b in boxes], dtype=torch.long),
                    # RT-DETR expects normalised (cx, cy, w, h).
                    "boxes": torch.tensor(
                        [[(x1 + x2) / 2 / cw, (y1 + y2) / 2 / ch, (x2 - x1) / cw, (y2 - y1) / ch]
                         for _, x1, y1, x2, y2 in boxes], dtype=torch.float32).reshape(-1, 4),
                },
            }

    return TileWindows()


def collate(batch: list[dict]) -> dict:
    import torch

    return {"pixel_values": torch.stack([b["pixel_values"] for b in batch]),
            "labels": [b["labels"] for b in batch]}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    try:
        import scipy  # noqa: F401 - RT-DETR's training loss needs it; fail before loading data
    except ImportError as exc:
        raise SystemExit("Training needs extra packages: pip install -e '.[train]'") from exc
    import torch
    from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

    from backend import detector

    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        print("WARNING: no GPU found. Training on CPU is only useful as a smoke test.",
              file=sys.stderr)

    train_dir, val_dir = args.data / args.train_split, args.data / args.val_split
    print(f"Reading {train_dir} and {val_dir} ...", flush=True)
    train_records, val_records = load_split(train_dir, args.limit), load_split(val_dir, args.limit)
    names = read_class_names(train_dir.parent)
    class_ids = sorted({b[0] for r in train_records for b in r.boxes})
    if not class_ids:
        raise SystemExit(f"No labelled objects found under {train_dir}/labels.")
    if class_ids != list(range(len(class_ids))):
        raise SystemExit(f"Class ids must be 0..N-1 without gaps, found {class_ids}.")
    id2label = {i: names.get(i) or DEFAULT_NAMES.get(i, f"class_{i}") for i in class_ids}
    if args.select_class and args.select_class not in id2label.values():
        raise SystemExit(f"--select-class must be one of {sorted(id2label.values())}.")
    print(f"Classes: {id2label}")
    print(f"Train: {describe(train_records, id2label)}")
    print(f"Val:   {describe(val_records, id2label)}")
    val_sample = pick_validation_sample(val_records, args.val_images, args.seed)
    small_size = tuple(args.small_size)
    small_dir = tempfile.TemporaryDirectory()  # removed when training ends
    small_val = (small_validation(val_sample, small_size, detector.TILE, args.seed,
                                  Path(small_dir.name)) if args.small_prob else [])

    processor = RTDetrImageProcessor.from_pretrained(args.init, local_files_only=True)
    # Without a prior, transformers starts the new class heads at 1 / (classes + 1): one query in
    # three for two classes, which makes the first losses enormous. 0.01 is the RT-DETR default.
    model = RTDetrForObjectDetection.from_pretrained(
        args.init, local_files_only=True, num_labels=len(id2label), id2label=id2label,
        label2id={v: k for k, v in id2label.items()}, ignore_mismatched_sizes=True,
        initializer_bias_prior_prob=0.01,
    ).to(device)
    score_real_queries_only(model)

    backbone = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    head = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": args.lr * 0.1}, {"params": head, "lr": args.lr}],
        weight_decay=args.weight_decay)

    dataset = build_dataset(train_records, processor, detector.TILE, args.seed,
                            args.small_prob, small_size)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        collate_fn=collate, drop_last=True, persistent_workers=False,
        generator=torch.Generator().manual_seed(args.seed))
    steps_per_epoch = min(len(loader), args.steps_per_epoch or len(loader))
    if steps_per_epoch == 0:
        raise SystemExit("Fewer training images than --batch-size.")
    total_steps = steps_per_epoch * args.epochs

    def lr_scale(step: int) -> float:
        if step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        progress = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    scaler = torch.amp.GradScaler(enabled=args.amp and device.startswith("cuda"))

    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.out / "last-checkpoint.pt"
    history: list[dict] = []
    start_epoch, best = 0, {"score": -1.0, "epoch": None}
    # What the checkpoint score means; a resumed run must keep comparing like with like.
    selection = list(small_size) if small_val else None
    if args.select_class:
        selection = [selection, args.select_class]
    if args.resume:
        if not checkpoint_path.exists():
            raise SystemExit(f"--resume given but {checkpoint_path} does not exist.")
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if state.get("selection", "not recorded") != selection:
            raise SystemExit("--resume needs the same --small-prob, --small-size and "
                             "--select-class as the interrupted run, because they decide how "
                             "checkpoints are compared.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, best, history = state["epoch"], state["best"], state["history"]
        print(f"Resumed after epoch {start_epoch} (best score so far: {best['score']:.3f}).")

    for epoch in range(start_epoch, args.epochs):
        dataset.epoch = epoch
        model.train()
        started, running, seen = time.time(), 0.0, 0
        for step, batch in enumerate(loader):
            if step >= steps_per_epoch:
                break
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            labels = [{k: v.to(device) for k, v in t.items()} for t in batch["labels"]]
            with torch.autocast(device_type=device.split(":")[0], enabled=scaler.is_enabled()):
                loss = model(pixel_values=pixel_values, labels=labels).loss
            if not torch.isfinite(loss):
                raise SystemExit(
                    f"Loss became {loss.item()} at epoch {epoch + 1}, step {step + 1}. "
                    "Re-run without --amp, or with a lower --lr.")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()
            seen += 1
            if (step + 1) % 50 == 0 or step + 1 == steps_per_epoch:
                rate = seen * args.batch_size / (time.time() - started)
                print(f"epoch {epoch + 1}/{args.epochs} step {step + 1}/{steps_per_epoch} "
                      f"loss {running / seen:.3f} lr {scheduler.get_last_lr()[1]:.2e} "
                      f"{rate:.1f} img/s", flush=True)

        predictions = predict(val_sample, processor, model, torch, min_conf=0.05)
        report = summarize(val_sample, predictions, id2label, detector.DEFAULT_CONF)
        score = selection_score(report, args.select_class)
        small_report = None
        if small_val:
            small_report = summarize(small_val, predict(small_val, processor, model, torch,
                                                        min_conf=0.05),
                                     id2label, detector.DEFAULT_CONF)
            score = (score + selection_score(small_report, args.select_class)) / 2
        history.append({"epoch": epoch + 1, "train_loss": running / max(seen, 1),
                        "val_map50": report["map50"], "val_map50_95": report["map50_95"],
                        "val_recall": report["recall"],
                        "small_val_map50": small_report and small_report["map50"],
                        "small_val_recall": small_report and small_report["recall"],
                        "score": score,
                        "minutes": round((time.time() - started) / 60, 1)})
        print(f"epoch {epoch + 1} validation ({len(val_sample)} images):")
        print(format_report(report), flush=True)
        if small_report:
            print(f"epoch {epoch + 1} small-object validation ({len(small_val)} mosaics):")
            print(format_report(small_report), flush=True)
        if score > best["score"]:
            best = {"score": score, "epoch": epoch + 1}
            model.save_pretrained(args.out)
            processor.save_pretrained(args.out)
            print(f"  new best score {score:.3f}: saved to {args.out}", flush=True)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch + 1, "best": best,
                    "history": history, "selection": selection}, checkpoint_path)

    weights = args.out / "model.safetensors"
    init_weights = args.init / "model.safetensors"
    run = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": git_commit(),
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "init_model_sha256": sha256(init_weights) if init_weights.exists() else None,
        "model_sha256": sha256(weights) if weights.exists() else None,
        "classes": id2label,
        "train": describe(train_records, id2label), "val": describe(val_records, id2label),
        "validation_images_per_epoch": len(val_sample),
        "small_validation_mosaics": len(small_val),
        "best": best, "history": history,
        "note": "Validation numbers come from the training site and guided checkpoint "
                "selection. Quote the other-site result from scripts/evaluate.py instead.",
    }
    (args.out / "training_run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(f"\nBest epoch {best['epoch']} (validation score {best['score']:.3f}).")
    print(f"Model: {args.out}\nmodel.safetensors SHA-256: {run['model_sha256']}")
    print(f"Next: python scripts/evaluate.py --model {args.out} --data {args.data} "
          f"--split data-ood/val --out {args.out}/eval-ood.json")
    return run


if __name__ == "__main__":
    main()
