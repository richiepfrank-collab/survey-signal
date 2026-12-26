"""Score a detector on a labelled split, using the same tiled inference the app runs.

    python scripts/evaluate.py --model models/rtdetr-r18-suland \\
        --data datasets/SULAND_v2 --split data-ood/val --out reports/ood.json

Reported numbers:

* AP@0.5 and AP@[0.5:0.95] per class (101-point interpolation, COCO-style
  matching without crowd or size buckets), over detections at or above
  ``--min-conf``.
* Precision, recall, and missed objects at the app's operating threshold
  (``--conf``, default the app's own default), which is what a reviewer sees.
* False-alarm rate on images that contain no objects.
* The images with the most missed objects, so failures can be inspected.
* The same operating-point numbers per sequence (each image's parent folder),
  because one flight's conditions can dominate a whole split.

``--scale F`` simulates a higher flight: every frame is shrunk by ``F`` and the
shrunken frames of each sequence are packed into tile-sized mosaics. Packing
matters because the model resizes each tile to its 640-pixel input, so a lone
shrunken frame would simply be enlarged again. It is a stand-in for real aerial
imagery, not a substitute: resampling a close-up is not the optics, blur and
viewing angle of a camera at altitude. Report it as such.

``--tile`` and ``--overlap`` change the detector's tile size for this run only
(the app uses 1024 and 128), to measure whether tiling at the model's 640-pixel
input size helps small objects. Mosaics from ``--scale`` stay 1024 pixels, so
runs with different tiles score the same images.

``--class-agnostic`` scores every proposal against every object, whatever the
labels. That is how the review app uses a detector (any proposal is shown to the
analyst), and the only fair way to score a model not trained on the dataset's
classes, such as the generic COCO baseline.

``--labels data/drc/19-1.json --image <orthomosaic>`` scores one hand-labelled
survey image instead of a split, always class-agnostic, and lists every item as
found or missed, plus how many are found within the N highest-scoring proposals. Use
that to compare models or tile sizes at equal review effort: confidence values are not
comparable between them. The image is not in the repository; its checksum must match. These
labels are for evaluation only and ``train.py`` cannot read them
(``data/DRC_PROVENANCE.md``).

Survey-assist only: these scores describe one dataset. They are not evidence
that the detector finds ordnance elsewhere, and never that ground is safe.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from yolo_data import Record, describe, load_split, read_class_names

Prediction = tuple[int, float, float, float, float, float]  # class, score, x1, y1, x2, y2
IOU_THRESHOLDS = [round(0.5 + 0.05 * i, 2) for i in range(10)]
AGNOSTIC_NAMES = {0: "any object"}


def class_agnostic(records: list[Record], predictions: list[list[Prediction]]
                   ) -> tuple[list[Record], list[list[Prediction]]]:
    """Collapse every ground-truth and predicted class into one."""
    return ([Record(r.image, r.width, r.height, [(0, *b[1:]) for b in r.boxes])
             for r in records],
            [[(0, *p[1:]) for p in preds] for preds in predictions])


def shrink_to_mosaics(records: list[Record], scale: float, out_dir: Path,
                      size: int) -> list[Record]:
    """Shrink every frame by ``scale`` and pack each sequence's frames into ``size`` mosaics."""
    from PIL import Image

    by_sequence: dict[str, list[Record]] = {}
    for record in records:
        by_sequence.setdefault(record.image.parent.name, []).append(record)
    mosaics = []
    for sequence, group in by_sequence.items():
        cell_w = max(1, round(max(r.width for r in group) * scale))
        cell_h = max(1, round(max(r.height for r in group) * scale))
        cols, rows = max(1, size // cell_w), max(1, size // cell_h)
        for start in range(0, len(group), cols * rows):
            chunk = group[start:start + cols * rows]
            used_rows = -(-len(chunk) // cols)
            canvas = Image.new("RGB", (cols * cell_w, used_rows * cell_h))
            boxes = []
            for k, record in enumerate(chunk):
                ox, oy = (k % cols) * cell_w, (k // cols) * cell_h
                with Image.open(record.image) as image:
                    small = image.convert("RGB").resize(
                        (max(1, round(record.width * scale)), max(1, round(record.height * scale))),
                        Image.Resampling.LANCZOS)
                canvas.paste(small, (ox, oy))
                boxes += [(c, ox + x1 * scale, oy + y1 * scale, ox + x2 * scale, oy + y2 * scale)
                          for c, x1, y1, x2, y2 in record.boxes]
            path = out_dir / sequence / f"mosaic_{start // (cols * rows):04d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(path)
            mosaics.append(Record(path, canvas.width, canvas.height, boxes))
    return mosaics


def load_survey_labels(labels: Path, image: Path) -> tuple[Record, list[dict]]:
    """A hand-labelled survey image: its record (one class) and the labelled items."""
    data = json.loads(labels.read_text(encoding="utf-8"))
    if hashlib.sha256(image.read_bytes()).hexdigest() != data["sha256"]:
        raise SystemExit(f"{image} is not the image {labels} was drawn on ({data['image']}, "
                         f"SHA-256 {data['sha256']}); the boxes would be in the wrong places")
    for item in data["items"]:
        x1, y1, x2, y2 = item["box"]
        if not (0 <= x1 < x2 <= data["width"] and 0 <= y1 < y2 <= data["height"]):
            raise SystemExit(f"{labels}: the box of {item['cell']} is not inside the image")
    return (Record(image, data["width"], data["height"],
                   [(0, *map(float, item["box"])) for item in data["items"]]), data["items"])


def item_results(items: list[dict], predictions: list[Prediction], conf: float,
                 match_iou: float) -> list[dict]:
    """Whether each labelled item is found at the operating threshold, and by how close a box."""
    shown = [p for p in predictions if p[1] >= conf]
    results = []
    for item in items:
        overlap, score = max(((_iou(p[2:], tuple(item["box"])), p[1]) for p in shown),
                             default=(0.0, 0.0))
        results.append({"cell": item["cell"], "item": item["item"], "type": item["type"],
                        "found": overlap >= match_iou, "best_iou": round(overlap, 3),
                        "confidence": round(score, 3) if overlap else None})
    return results


def found_by_workload(items: list[dict], predictions: list[Prediction], match_iou: float,
                      workloads: tuple[int, ...] = (100, 250, 500, 1000, 2000)) -> list[dict]:
    """Items found when an analyst reviews only the ``proposals`` highest-scoring boxes."""
    ranked = sorted(predictions, key=lambda p: p[1], reverse=True)
    rows = []
    for n in workloads:
        if n > len(ranked):
            break
        found = [r["item"] for r in item_results(items, ranked[:n], 0.0, match_iou) if r["found"]]
        rows.append({"proposals": n, "confidence": round(ranked[n - 1][1], 3), "found": len(found),
                     "found_by_item": {name: found.count(name) for name in sorted(set(found))}})
    return rows


def format_items(results: list[dict]) -> str:
    """Found and missed items, grouped by item name."""
    groups: dict[str, list[dict]] = {}
    for result in results:
        groups.setdefault(f"{result['item']} ({result['type']})", []).append(result)
    lines = [f"{'item':<44}{'found':>8}  missed cells"]
    for name, group in sorted(groups.items(), key=lambda g: (-len(g[1]), g[0])):
        missed = ", ".join(r["cell"] for r in group if not r["found"])
        lines.append(f"{name:<44}{sum(r['found'] for r in group):>5}/{len(group):<2}  {missed}")
    return "\n".join(lines)


def evenly_spaced(records: list[Record], n: int | None) -> list[Record]:
    """``n`` records spread evenly over the (sorted) split, so every sequence is represented."""
    if n is None or n >= len(records):
        return records
    return [records[i * len(records) // n] for i in range(n)]


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def match_image(gt_boxes: list[tuple[float, float, float, float]],
                detections: list[tuple[float, tuple[float, float, float, float]]],
                iou_thr: float) -> list[tuple[float, bool]]:
    """Greedy matching, highest score first: [(score, is_true_positive)]."""
    taken = [False] * len(gt_boxes)
    out: list[tuple[float, bool]] = []
    for score, box in sorted(detections, key=lambda d: d[0], reverse=True):
        best, best_iou = -1, iou_thr
        for i, gt in enumerate(gt_boxes):
            if not taken[i]:
                iou = _iou(box, gt)
                if iou >= best_iou:
                    best, best_iou = i, iou
        if best >= 0:
            taken[best] = True
        out.append((score, best >= 0))
    return out


def average_precision(scored: list[tuple[float, bool]], n_gt: int) -> float | None:
    """101-point interpolated AP from pooled (score, is_true_positive) pairs."""
    if n_gt == 0:
        return None
    scored = sorted(scored, key=lambda s: s[0], reverse=True)
    precisions, recalls, tp = [], [], 0
    for rank, (_, hit) in enumerate(scored, 1):
        tp += hit
        precisions.append(tp / rank)
        recalls.append(tp / n_gt)
    for i in range(len(precisions) - 2, -1, -1):  # precision envelope
        precisions[i] = max(precisions[i], precisions[i + 1])
    total, j = 0.0, 0
    for step in range(101):
        target = step / 100
        while j < len(recalls) and recalls[j] < target:
            j += 1
        total += precisions[j] if j < len(recalls) else 0.0
    return total / 101


def summarize(records: list[Record], predictions: list[list[Prediction]],
              names: dict[int, str], conf: float, match_iou: float = 0.5) -> dict:
    """Turn per-image predictions into the report dictionary."""
    classes = sorted({b[0] for r in records for b in r.boxes} | set(names))
    per_class: dict[str, dict] = {}
    for cls in classes:
        gts = [[b[1:] for b in r.boxes if b[0] == cls] for r in records]
        dets = [[(p[1], p[2:]) for p in preds if p[0] == cls] for preds in predictions]
        n_gt = sum(len(g) for g in gts)
        aps = []
        for thr in IOU_THRESHOLDS:
            pooled = [m for g, d in zip(gts, dets, strict=True) for m in match_image(g, d, thr)]
            aps.append(average_precision(pooled, n_gt))
        operating = [m for g, d in zip(gts, dets, strict=True)
                     for m in match_image(g, [x for x in d if x[0] >= conf], match_iou)]
        tp = sum(hit for _, hit in operating)
        fp = len(operating) - tp
        per_class[names.get(cls, str(cls))] = {
            "objects": n_gt,
            "ap50": aps[0],
            "ap50_95": None if aps[0] is None else sum(aps) / len(aps),
            "true_positives": tp, "false_positives": fp, "missed": n_gt - tp,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / n_gt if n_gt else None,
        }

    def mean(key: str) -> float | None:
        values = [c[key] for c in per_class.values() if c[key] is not None]
        return sum(values) / len(values) if values else None

    # Per-image failures at the operating threshold, any class.
    failures, negatives, negatives_with_alarm = [], 0, 0
    for record, preds in zip(records, predictions, strict=True):
        shown = [p for p in preds if p[1] >= conf]
        if not record.boxes:
            negatives += 1
            negatives_with_alarm += bool(shown)
            continue
        missed = 0
        for cls in {b[0] for b in record.boxes}:
            gt = [b[1:] for b in record.boxes if b[0] == cls]
            hits = match_image(gt, [(p[1], p[2:]) for p in shown if p[0] == cls], match_iou)
            missed += len(gt) - sum(hit for _, hit in hits)
        if missed:
            failures.append({"image": str(record.image), "objects": len(record.boxes),
                             "missed": missed})
    failures.sort(key=lambda f: (-f["missed"], f["image"]))
    per_sequence = {}
    for seq in sorted({r.image.parent.name for r in records}):
        idx = [i for i, r in enumerate(records) if r.image.parent.name == seq]
        objects = hits = proposals = alarms = negatives_seq = 0
        for i in idx:
            record, shown = records[i], [p for p in predictions[i] if p[1] >= conf]
            proposals += len(shown)
            objects += len(record.boxes)
            if not record.boxes:
                negatives_seq += 1
                alarms += bool(shown)
            for cls in {b[0] for b in record.boxes}:
                gt = [b[1:] for b in record.boxes if b[0] == cls]
                hits += sum(hit for _, hit in match_image(
                    gt, [(p[1], p[2:]) for p in shown if p[0] == cls], match_iou))
        per_sequence[seq] = {
            "images": len(idx), "objects": objects, "missed": objects - hits,
            "recall": hits / objects if objects else None,
            "precision": hits / proposals if proposals else None,
            "proposals_per_image": proposals / len(idx),
            "negative_images": negatives_seq, "negative_images_with_false_alarm": alarms,
        }
    total_objects = sum(c["objects"] for c in per_class.values())
    total_missed = sum(c["missed"] for c in per_class.values())
    return {
        "operating_confidence": conf, "match_iou": match_iou,
        "map50": mean("ap50"), "map50_95": mean("ap50_95"),
        "recall": (total_objects - total_missed) / total_objects if total_objects else None,
        "objects": total_objects, "missed_objects": total_missed,
        "per_class": per_class,
        "negative_images": negatives, "negative_images_with_false_alarm": negatives_with_alarm,
        "images_with_missed_objects": len(failures),
        "per_sequence": per_sequence,
        "worst_images": failures[:50],
    }


def predict(records: list[Record], processor, model, torch, min_conf: float,
            progress_every: int = 0, tile: int | None = None,
            overlap: int | None = None) -> list[list[Prediction]]:
    """Run the app's own tiled detector over each image, optionally with other tiling."""
    from backend import detector

    label2id = {str(v): int(k) for k, v in model.config.id2label.items()}
    previous, was_training = detector._model, model.training
    tiling = detector.TILE, detector.OVERLAP
    detector.TILE = tile or detector.TILE
    detector.OVERLAP = detector.OVERLAP if overlap is None else overlap
    if not 0 <= detector.OVERLAP < detector.TILE:
        detector.TILE, detector.OVERLAP = tiling
        raise ValueError("overlap must be at least 0 and smaller than the tile")
    detector._model = (processor, model.eval(), torch)
    # Score this model alone, even where the app is set up to run a second detector.
    second, detector.SECOND_MODEL_PATH = detector.SECOND_MODEL_PATH, None
    started, out = time.time(), []
    try:
        for i, record in enumerate(records, 1):
            dets = detector.detect_image(str(record.image), conf=min_conf)
            out.append([(label2id[d.label], d.conf, d.x1, d.y1, d.x2, d.y2) for d in dets])
            if progress_every and i % progress_every == 0:
                rate = i / (time.time() - started)
                print(f"  evaluated {i}/{len(records)} images ({rate:.1f}/s)", flush=True)
    finally:
        detector._model, detector.SECOND_MODEL_PATH = previous, second
        detector.TILE, detector.OVERLAP = tiling
        model.train(was_training)
    return out


def format_report(report: dict) -> str:
    def pct(value: float | None) -> str:
        return "  n/a" if value is None else f"{100 * value:5.1f}"

    header = (f"{'class':<24}{'objects':>8}{'AP50':>7}{'AP50-95':>9}{'prec':>7}{'recall':>8}"
              f"{'missed':>8}")
    lines = [header]
    for name, c in report["per_class"].items():
        lines.append(f"{name:<24}{c['objects']:>8}{pct(c['ap50']):>7}{pct(c['ap50_95']):>9}"
                     f"{pct(c['precision']):>7}{pct(c['recall']):>8}{c['missed']:>8}")
    lines.append(f"{'all (mean AP)':<24}{report['objects']:>8}{pct(report['map50']):>7}"
                 f"{pct(report['map50_95']):>9}{'':>7}{pct(report['recall']):>8}"
                 f"{report['missed_objects']:>8}")
    lines.append(
        f"At confidence >= {report['operating_confidence']}: "
        f"{report['images_with_missed_objects']} images had a missed object; "
        f"{report['negative_images_with_false_alarm']} of {report['negative_images']} "
        "object-free images raised a false alarm.")
    if len(report.get("per_sequence", {})) > 1:
        lines.append(f"{'sequence':<24}{'images':>8}{'objects':>8}{'recall':>8}{'prec':>7}"
                     f"{'missed':>8}{'props/img':>10}")
        for seq, q in report["per_sequence"].items():
            lines.append(f"{seq:<24}{q['images']:>8}{q['objects']:>8}{pct(q['recall']):>8}"
                         f"{pct(q['precision']):>7}{q['missed']:>8}"
                         f"{q['proposals_per_image']:>10.1f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict:
    from backend import detector

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, type=Path, help="local RT-DETR model directory")
    parser.add_argument("--data", type=Path, help="dataset root (holds data-iid/)")
    parser.add_argument("--labels", type=Path,
                        help="score one hand-labelled survey image instead of --data (see above)")
    parser.add_argument("--image", type=Path, help="the image that --labels describes")
    parser.add_argument("--split", default="data-ood/val",
                        help="split directory under --data (default: the held-out other-site set)")
    parser.add_argument("--out", type=Path, help="write the full report here as JSON")
    parser.add_argument("--conf", type=float, default=detector.DEFAULT_CONF,
                        help="operating threshold for precision/recall (app default)")
    parser.add_argument("--min-conf", type=float, default=0.05,
                        help="lowest-scoring detections kept for AP")
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--limit", type=int, help="evaluate only the first N images")
    parser.add_argument("--sample", type=int,
                        help="evaluate N images spaced evenly across the split")
    parser.add_argument("--scale", type=float,
                        help="simulate a higher flight: shrink frames by this factor into mosaics")
    parser.add_argument("--tile", type=int,
                        help=f"detector tile size for this run (app: {detector.TILE})")
    parser.add_argument("--overlap", type=int,
                        help=f"detector tile overlap for this run (app: {detector.OVERLAP})")
    parser.add_argument("--class-agnostic", action="store_true",
                        help="ignore labels: any proposal may match any object (see above)")
    parser.add_argument("--device", default=None, help="cuda, cpu, ... (default: cuda if present)")
    args = parser.parse_args(argv)
    if (args.data is None) == (args.labels is None):
        parser.error("give either --data or --labels")
    if (args.labels is None) != (args.image is None):
        parser.error("--labels and --image go together")
    if args.labels and (args.scale or args.sample or args.limit):
        parser.error("--scale, --sample and --limit apply to --data only")
    args.class_agnostic = args.class_agnostic or args.labels is not None
    items: list[dict] = []
    if args.labels:
        record, items = load_survey_labels(args.labels, args.image)

    import torch
    from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = RTDetrImageProcessor.from_pretrained(args.model, local_files_only=True)
    model = RTDetrForObjectDetection.from_pretrained(args.model, local_files_only=True).to(device)
    if args.labels:
        split_dir, records, dataset_names = args.image, [record], AGNOSTIC_NAMES
    else:
        split_dir = args.data / args.split
        records = evenly_spaced(load_split(split_dir, args.limit), args.sample)
        dataset_names = read_class_names(split_dir.parent)
    names = {int(k): str(v) for k, v in model.config.id2label.items()}
    if not args.class_agnostic and dataset_names and any(names.get(k) != v for k, v in dataset_names.items()):
        print(f"WARNING: model classes {names} differ from dataset classes {dataset_names}; "
              "scores are matched by class id.", file=sys.stderr)
    with tempfile.TemporaryDirectory() as mosaic_dir:
        if args.scale:
            frames = len(records)
            records = shrink_to_mosaics(records, args.scale, Path(mosaic_dir), detector.TILE)
            sizes = sorted(max(b[3] - b[1], b[4] - b[2]) for r in records for b in r.boxes)
            print(f"Scaled by {args.scale}: {frames} frames in {len(records)} mosaics; median "
                  f"object {sizes[len(sizes) // 2]:.1f} px" if sizes else "")
        print(f"Evaluating {args.model} on {split_dir} ({device}): "
              f"{describe(records, dataset_names or names)}")
        predictions = predict(records, processor, model, torch, min(args.min_conf, args.conf),
                              progress_every=200, tile=args.tile, overlap=args.overlap)
    if args.class_agnostic:
        records, predictions = class_agnostic(records, predictions)
        names = AGNOSTIC_NAMES
    report = summarize(records, predictions, names, args.conf, args.match_iou)
    report.update({"model": str(args.model), "split": str(split_dir), "images": len(records),
                   "sample": args.sample, "scale": args.scale,
                   "tile": args.tile or detector.TILE,
                   "overlap": detector.OVERLAP if args.overlap is None else args.overlap,
                   "class_agnostic": args.class_agnostic,
                   "min_confidence_for_ap": min(args.min_conf, args.conf)})
    print(format_report(report))
    if items:
        report["labels"] = str(args.labels)
        report["items"] = item_results(items, predictions[0], args.conf, args.match_iou)
        found = report["per_class"][AGNOSTIC_NAMES[0]]
        print(f"{found['true_positives'] + found['false_positives']} proposals to review")
        print(format_items(report["items"]))
        report["found_by_workload"] = found_by_workload(items, predictions[0], args.match_iou)
        for row in report["found_by_workload"]:
            pfm1 = row["found_by_item"].get("PFM-1", 0)
            print(f"Reviewing the top {row['proposals']} proposals (confidence >= "
                  f"{row['confidence']}) finds {row['found']} of {len(items)}, {pfm1} PFM-1")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Full report, including the worst images: {args.out}")
    return report


if __name__ == "__main__":
    main()
