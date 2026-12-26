"""Read YOLO-format detection splits and sample training crops from them.

A split is a directory holding ``images/`` and ``labels/`` (SULAND_v2 layout:
``data-iid/train``, ``data-iid/val``, ``data-iid/test``, ``data-ood/val``).
Each label file has one ``<class> <cx> <cy> <w> <h>`` line per object, all
normalised to the image size. An image with no label file, or an empty one, is
a negative example and is kept: negatives are what teach the detector not to
raise false alarms.
"""
from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

Box = tuple[int, float, float, float, float]  # class id, x1, y1, x2, y2 in pixels


@dataclass
class Record:
    image: Path
    width: int
    height: int
    boxes: list[Box] = field(default_factory=list)


def read_class_names(dataset_dir: Path) -> dict[int, str]:
    """Class id -> name from the split's Ultralytics-style YAML (``names:``), if present."""
    for candidate in sorted(dataset_dir.glob("*.yaml")) + sorted(dataset_dir.glob("*.yml")):
        import yaml

        names = (yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}).get("names")
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        if isinstance(names, list):
            return {i: str(v) for i, v in enumerate(names)}
    return {}


def _label_path(image_path: Path, images_dir: Path, labels_dir: Path) -> Path:
    return (labels_dir / image_path.relative_to(images_dir)).with_suffix(".txt")


def _read_record(image_path: Path, label_path: Path) -> Record:
    with Image.open(image_path) as image:
        width, height = image.size
    boxes: list[Box] = []
    if label_path.exists():
        for line_no, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(
                    f"{label_path}:{line_no}: expected 5 values (class cx cy w h), got "
                    f"{len(parts)}. Segmentation or keypoint labels are not supported."
                )
            cls, (cx, cy, w, h) = int(float(parts[0])), (float(v) for v in parts[1:])
            x1, y1 = (cx - w / 2) * width, (cy - h / 2) * height
            x2, y2 = (cx + w / 2) * width, (cy + h / 2) * height
            x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(width, x2), min(height, y2)
            if x2 - x1 >= 1 and y2 - y1 >= 1:
                boxes.append((cls, x1, y1, x2, y2))
    return Record(image_path, width, height, boxes)


def load_split(split_dir: Path, limit: int | None = None) -> list[Record]:
    """Load every image in ``split_dir/images`` with its boxes, in a stable order."""
    images_dir, labels_dir = split_dir / "images", split_dir / "labels"
    if not images_dir.is_dir():
        found = sorted(p.name for p in split_dir.iterdir()) if split_dir.is_dir() else "nothing"
        raise FileNotFoundError(
            f"No images/ directory in {split_dir} (found: {found}). Expected the SULAND_v2 "
            "layout, e.g. <data>/data-iid/train/images and <data>/data-iid/train/labels."
        )
    paths = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if limit is not None:
        paths = paths[:limit]
    if not paths:
        raise FileNotFoundError(f"No images found under {images_dir}")
    with ThreadPoolExecutor(max_workers=16) as pool:
        return list(pool.map(
            lambda p: _read_record(p, _label_path(p, images_dir, labels_dir)), paths))


def describe(records: list[Record], names: dict[int, str]) -> dict:
    per_class: dict[str, int] = {}
    for record in records:
        for cls, *_ in record.boxes:
            key = names.get(cls, str(cls))
            per_class[key] = per_class.get(key, 0) + 1
    return {"images": len(records), "images_with_objects": sum(bool(r.boxes) for r in records),
            "objects": sum(per_class.values()), "objects_per_class": per_class}


def sample_crop(record: Record, rng: random.Random, tile: int, jitter: float = 0.25,
                positive_prob: float = 0.8) -> tuple[int, int, int, int]:
    """Pick an (x0, y0, width, height) window shaped like one inference tile.

    The app detects on ``tile``-pixel windows, so training sees windows of about
    that size (``jitter`` varies it for scale robustness). Windows are biased
    towards containing an object, because objects cover a tiny part of a frame.
    """
    side = round(tile * rng.uniform(1 - jitter, 1 + jitter))
    cw, ch = min(side, record.width), min(side, record.height)
    if record.boxes and rng.random() < positive_prob:
        _, bx1, by1, bx2, by2 = rng.choice(record.boxes)
        lo_x, hi_x = max(0.0, bx2 - cw), min(bx1, record.width - cw)
        lo_y, hi_y = max(0.0, by2 - ch), min(by1, record.height - ch)
        # A box larger than the window cannot fit: centre the window on it instead.
        x0 = rng.uniform(lo_x, hi_x) if lo_x <= hi_x else (bx1 + bx2 - cw) / 2
        y0 = rng.uniform(lo_y, hi_y) if lo_y <= hi_y else (by1 + by2 - ch) / 2
    else:
        x0, y0 = rng.uniform(0, record.width - cw), rng.uniform(0, record.height - ch)
    x0 = int(min(max(0, x0), record.width - cw))
    y0 = int(min(max(0, y0), record.height - ch))
    return x0, y0, cw, ch


def boxes_in_crop(boxes: list[Box], crop: tuple[int, int, int, int],
                  min_visible: float = 0.4) -> list[Box]:
    """Boxes clipped to the window, in window pixels; mostly-cut-off boxes are dropped."""
    x0, y0, cw, ch = crop
    kept: list[Box] = []
    for cls, x1, y1, x2, y2 in boxes:
        nx1, ny1 = max(x1 - x0, 0.0), max(y1 - y0, 0.0)
        nx2, ny2 = min(x2 - x0, float(cw)), min(y2 - y0, float(ch))
        if nx2 - nx1 < 2 or ny2 - ny1 < 2:
            continue
        if (nx2 - nx1) * (ny2 - ny1) < min_visible * (x2 - x1) * (y2 - y1):
            continue
        kept.append((cls, nx1, ny1, nx2, ny2))
    return kept


def small_object_mosaic(record: Record, positives: list[Record], negatives: list[Record],
                        rng: random.Random, tile: int, object_px: tuple[float, float],
                        max_frames: int = 8) -> tuple[Image.Image, list[Box]]:
    """A ``tile``-sized image around a shrunken ``record``, with its boxes: a simulated
    higher flight.

    The shrink factor makes one object span a random length within ``object_px``, drawn
    log-uniformly: an object of ``record``, or of a random positive if ``record`` has none.
    ``record`` lands where that object is fully visible, and object-free frames shrunk by the
    same factor fill the rest, because a lone shrunken frame would be enlarged again by the
    model's fixed input size. Filling with object-free frames only keeps the number and sizes
    of objects under control: dozens of frames fit at small scales, and their objects would
    otherwise outnumber those in full-size samples. At most ``max_frames`` files are read;
    they repeat, randomly mirrored, when more are needed.
    """
    _, bx1, by1, bx2, by2 = rng.choice((record if record.boxes else rng.choice(positives)).boxes)
    low, high = object_px
    target = low * (high / low) ** rng.random()
    scale = min(1.0, target / max(bx2 - bx1, by2 - by1))
    cell_w, cell_h = max(1, round(record.width * scale)), max(1, round(record.height * scale))
    if record.boxes:  # anywhere that keeps the chosen object whole
        x0 = round(rng.uniform(-bx1 * scale, tile - bx2 * scale))
        y0 = round(rng.uniform(-by1 * scale, tile - by2 * scale))
    else:
        x0, y0 = rng.randrange(tile), rng.randrange(tile)
    # The other cells tile outwards from there, over the whole canvas.
    cells = [(x, y) for y in range(y0 % cell_h - cell_h, tile, cell_h)
             for x in range(x0 % cell_w - cell_w, tile, cell_w)
             if x + cell_w > 0 and y + cell_h > 0]
    # With no object-free frame to draw on, repeat the record itself: labelled, never blank.
    fillers = rng.sample(negatives, min(max_frames - 1, len(negatives))) or [record]
    canvas = Image.new("RGB", (tile, tile))
    frames: dict[Path, Image.Image] = {}
    boxes: list[Box] = []
    for x, y in cells:
        is_record = (x, y) == (x0, y0)
        source = record if is_record else rng.choice(fillers)
        # A frame smaller than the record is stretched to fill its cell: a black gap would mark
        # out the samples built around larger frames.
        size = (max(cell_w, round(source.width * scale)), max(cell_h, round(source.height * scale)))
        fx, fy = size[0] / source.width, size[1] / source.height
        if source.image not in frames:
            with Image.open(source.image) as image:
                image.draft("RGB", size)  # JPEGs decode straight to a reduced size: much faster
                frames[source.image] = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        frame = frames[source.image]
        placed = [(c, x1 * fx, y1 * fy, x2 * fx, y2 * fy)
                  for c, x1, y1, x2, y2 in source.boxes]
        if not is_record and rng.random() < 0.5:
            frame = frame.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            placed = [(c, size[0] - x2, y1, size[0] - x1, y2) for c, x1, y1, x2, y2 in placed]
        canvas.paste(frame.crop((0, 0, min(size[0], cell_w), min(size[1], cell_h))), (x, y))
        boxes += [(c, x + x1, y + y1, x + x2, y + y2) for c, x1, y1, x2, y2 in placed]
    return canvas, boxes_in_crop(boxes, (0, 0, tile, tile))
