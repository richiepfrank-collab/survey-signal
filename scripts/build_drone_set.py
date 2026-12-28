"""Build a small drone-view training set from openly licensed imagery.

    python scripts/build_drone_set.py --photos datasets/PNGImages --labels datasets/Annotations \\
        --background munich=datasets/munich --background canola=datasets/canola \\
        --background vaste=datasets/uavvaste --background dry=datasets/dry --out datasets/drone-set

Real mines come from Binghamton University "Scatterable Landmine Detection Project"
Datasets 8 (photos) and 9 (Pascal VOC boxes): three lawn and three rubble flights for training,
and the gravel flight for choosing checkpoints. Because each photo is centred on an item, a second
copy of each is shifted, with mirrored edges, so that position says nothing. Items cut out of the
training photos are also pasted at true scale onto other drone imagery. Leaves and stones cut
out the same way are pasted beside them without a label, so that a pasted edge is not a clue.

``dry`` is optional: GeoTIFF windows of stony or sandy ground, named after their GeoNadir survey.
When given, it supplies half of the pasted and half of the empty images.

``--phone`` is optional: photos of PFM-1 from other sources, looking steeply down, as two YOLO
splits (``train/`` and ``val/``, class 0 = PFM-1) that share no scene. Training gets each photo
in three directions, and half of the pasted PFM-1 are cut out of them, most of them repainted in
another colour that these mines have.

Validation holds real photos only: the gravel flight, any ``--phone`` ones, plus object-free windows of a garden that
training never sees. Nothing from it is cut out or pasted. The DRC images and SULAND_v2's
``data-ood`` are final tests and are refused as input.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parent))

from yolo_data import IMAGE_SUFFIXES, Box, Record, boxes_in_crop, load_split

CLASSES = ["PFM-1", "KSF Casing"]
TILE = 1024
VAL_FLIGHT = "6_Test"
VAL_BACKGROUND = "Freiham"  # this garden, on every date, is kept for validation
MINE_PX = 46  # length of a PFM-1 in the photos of Dataset 8; other cut-outs are brought to it
PHOTO_MM_PER_PX = 120 / MINE_PX  # a PFM-1 is about 120 mm long
MAX_SHIFT = 400  # smaller than half a photo, so the centred item is never mirrored into view
MIN_SOLIDITY = 0.78
# Items cut by the photo's edge that Dataset 9 leaves out (found by viewing every photo).
UNLABELLED: dict[str, Box] = {
    "SplitDataset_2019_12_19_261961_bers": (0, 990, 401, 1032, 428),
    "SplitDataset_2019_12_19_378482_nhvw": (0, 993, 398, 1032, 426),
    "SplitDataset_2019_12_19_280715_ghkt": (1, 1004, 911, 1032, 946),
    "SplitDataset_2019_12_19_878994_fflu": (1, 0, 605, 62, 640),
    "SplitDataset_2019_12_19_910109_tuiv": (1, 0, 605, 62, 640),
}
# Colours of PFM-1 bodies, read off the phone photos: olive, dark green, brown, dark brown, sand,
# grey, grey-green, bright green.
PAINTS = [(105, 105, 75), (70, 85, 70), (110, 88, 68), (78, 62, 52), (178, 158, 125),
          (135, 132, 135), (125, 138, 122), (110, 190, 125)]
FORBIDDEN = {"drc", "data-ood"}
# Dry-ground mosaics on which false alarms are counted (models/README.md), by the first part of
# the file name in lower case: GeoNadir numbers, then Kalahari and Nima under the names used here
# and the ones they are published under.
DRY_TESTS = {"7879", "8062", "577", "587", "862", "863", "864",
             "2506", "7880", "8042", "10962", "16520", "17441", "4369", "17733", "20897", "18908",
             "19027", "kal1", "kal2", "kal3", "aoi1", "aoi2", "aoi3", "nima", "900001", "alluvial"}


@dataclass
class Cutout:
    pixels: Image.Image  # RGBA
    cls: int | None  # None: a leaf or stone, pasted without a label


def read_voc(path: Path) -> tuple[str, list[Box]]:
    """Flight name and boxes from one Dataset 9 file."""
    root = ET.parse(path).getroot()
    boxes: list[Box] = []
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip()
        if name not in CLASSES:
            raise ValueError(f"{path}: unknown item {name!r}, expected one of {CLASSES}")
        box = obj.find("bndbox")
        corners = [float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        boxes.append((CLASSES.index(name), *corners))
    return Path((root.findtext("origin") or "").strip()).stem, boxes


def load_photos(photos: Path, labels: Path) -> list[tuple[str, Record]]:
    """(flight, record) for every photo. A photo without a label, or the reverse, is an error."""
    images = {p.stem: p for p in photos.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
    files = {p.stem: p for p in labels.glob("*.xml")}
    if not images or set(images) != set(files):
        raise ValueError(f"{len(images)} photos and {len(files)} label files do not pair up; "
                         f"unmatched: {sorted(set(images) ^ set(files))[:5]}")
    out = []
    for stem in sorted(images):
        flight, boxes = read_voc(files[stem])
        boxes += [UNLABELLED[stem]] if stem in UNLABELLED else []
        with Image.open(images[stem]) as image:
            out.append((flight, Record(images[stem], *image.size, boxes)))
    return out


def shifted_window(image: Image.Image, boxes: list[Box], dx: int, dy: int,
                   tile: int = TILE) -> tuple[Image.Image, list[Box]]:
    """A ``tile`` window offset by (dx, dy) from the photo's middle, mirrored past its edges."""
    w, h, pad = *image.size, max(abs(dx), abs(dy)) + max(0, tile - min(image.size)) + 1
    if pad > min(w, h):
        raise ValueError(f"shift ({dx}, {dy}) is too large for a {w} x {h} photo")
    padded = np.pad(np.asarray(image.convert("RGB")), ((pad, pad), (pad, pad), (0, 0)), "symmetric")
    x0, y0 = pad + (w - tile) // 2 + dx, pad + (h - tile) // 2 + dy
    moved = [(c, *xs, *ys) for c, bx1, by1, bx2, by2 in boxes
             for xs in ((bx1, bx2), (-bx2, -bx1), (2 * w - bx2, 2 * w - bx1))
             for ys in ((by1, by2), (-by2, -by1), (2 * h - by2, 2 * h - by1))]
    window = Image.fromarray(padded[y0:y0 + tile, x0:x0 + tile])
    return window, boxes_in_crop([(c, x1 + pad, y1 + pad, x2 + pad, y2 + pad)
                                  for c, x1, x2, y1, y2 in moved], (x0, y0, tile, tile))


def random_shift(record: Record, rng: random.Random) -> tuple[int, int]:
    """A shift that never mirrors at an edge where an item is cut off: the item and its mirror
    image would merge into a shape that does not exist."""
    def pick(lows: list[float], highs: list[float], size: int) -> int:
        low = 0 if any(v <= 3 for v in lows) else -MAX_SHIFT
        high = 0 if any(v >= size - 3 for v in highs) else MAX_SHIFT
        return rng.randint(low, high)
    return (pick([b[1] for b in record.boxes], [b[3] for b in record.boxes], record.width),
            pick([b[2] for b in record.boxes], [b[4] for b in record.boxes], record.height))


def foreground(patch: np.ndarray, ring: np.ndarray, threshold: float = 4.0) -> np.ndarray:
    """Pixels whose colour is unlike the ``ring`` of ground around an object."""
    ground = patch[ring].astype(float)
    centre = np.median(ground, axis=0)
    inverse = np.linalg.inv(np.cov(ground.T) + 9 * np.eye(3))
    diff = ndimage.gaussian_filter(patch.astype(float), (0.7, 0.7, 0)) - centre
    return np.einsum("...i,ij,...j", diff, inverse, diff) > threshold ** 2


def cut_out(image: Image.Image, box: tuple[float, float, float, float],
            cls: int | None, margin: int = 14) -> Cutout | None:
    """The object in ``box`` with a soft edge, or None when it does not stand out clearly."""
    x1, y1, x2, y2 = (round(v) for v in box)
    frame = (x1 - margin, y1 - margin, x2 + margin, y2 + margin)
    if frame[0] < 0 or frame[1] < 0 or frame[2] > image.width or frame[3] > image.height:
        return None
    patch = np.asarray(image.convert("RGB").crop(frame))
    inside = np.zeros(patch.shape[:2], bool)
    inside[margin - 2:-margin + 2, margin - 2:-margin + 2] = True
    mask = ndimage.binary_opening(foreground(patch, ~inside) & inside)
    parts, count = ndimage.label(ndimage.binary_dilation(mask, iterations=2))
    if not count:
        return None
    sizes = ndimage.sum(mask, parts, range(1, count + 1))
    mask = mask & (parts == 1 + int(np.argmax(sizes)))
    mask = ndimage.binary_fill_holes(ndimage.binary_closing(mask, iterations=3))
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if not len(rows):
        return None
    tall, wide = rows[-1] - rows[0] + 1, cols[-1] - cols[0] + 1
    if min(tall, wide) < 3 or tall < 0.75 * (y2 - y1) or wide < 0.75 * (x2 - x1):
        return None
    # A mask with a bite out of it covers little of its own outline.
    if cls is not None and mask.sum() < MIN_SOLIDITY * ConvexHull(np.argwhere(mask)).volume:
        return None
    alpha = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))
    cut = Image.fromarray(patch).convert("RGBA")
    cut.putalpha(alpha)
    return Cutout(cut.crop((cols[0] - 2, rows[0] - 2, cols[-1] + 3, rows[-1] + 3)), cls)


def distractors(image: Image.Image, boxes: list[Box], limit: int = 6) -> list[Cutout]:
    """Leaves, stones and the like: compact things that stand out and touch no labelled item."""
    pixels = np.asarray(image.convert("RGB"))
    mask = ndimage.binary_opening(
        foreground(pixels, np.ones(pixels.shape[:2], bool), 5.0), iterations=2)
    parts, _ = ndimage.label(ndimage.binary_dilation(mask, iterations=2))
    out: list[Cutout] = []
    for rows, cols in ndimage.find_objects(parts):
        box = (cols.start, rows.start, cols.stop, rows.stop)
        if not 16 <= max(box[2] - box[0], box[3] - box[1]) <= 80 or len(out) >= limit:
            continue
        if any(box[0] < x2 + 20 and box[2] > x1 - 20 and box[1] < y2 + 20 and box[3] > y1 - 20
               for _, x1, y1, x2, y2 in boxes):
            continue
        cut = cut_out(image, box, None)
        if cut:
            out.append(cut)
    return out


def used_to_count_false_alarms(path: Path) -> bool:
    return re.split(r"[_\-\s]", path.stem.lower())[0] in DRY_TESTS


def phone_cut_outs(record: Record) -> list[Cutout]:
    """The PFM-1 in a photo of unknown scale, each brought to about the size it has in Dataset 8.

    The see-through rim counts towards that size, so the mine itself comes out up to a sixth
    smaller. Left so, because the published runs were trained this way.
    """
    out = []
    with Image.open(record.image) as opened:
        photo = opened.convert("RGB")
    for cls, *box in record.boxes:
        longest = max(box[2] - box[0], box[3] - box[1])
        if longest < MINE_PX / 2:
            continue  # too coarse to enlarge
        # The cut-out's filters are set for items of about this size.
        shrink = min(1.0, 2 * MINE_PX / longest)
        size = round(photo.width * shrink), round(photo.height * shrink)
        cut = cut_out(photo.resize(size, Image.Resampling.LANCZOS),
                      tuple(v * shrink for v in box), cls)
        if cut:
            scale = MINE_PX / max(cut.pixels.size)
            size = max(3, round(cut.pixels.width * scale)), max(3, round(cut.pixels.height * scale))
            out.append(Cutout(cut.pixels.resize(size, Image.Resampling.LANCZOS), cls))
    return out


def repaint(cut: Cutout, rng: random.Random) -> Cutout:
    """The same item in another of the PAINTS, with its shading. Mostly bright mines stand out
    enough to be cut out, so without this the dull ones would be missing from the pasted items."""
    pixels = np.asarray(cut.pixels).astype(float)
    shade = pixels[..., :3].mean(axis=-1)  # of the light only, else highlights turn pink
    shade /= max(1.0, float(np.median(shade[pixels[..., 3] > 200])))
    pixels[..., :3] = shade[..., None] * np.array(rng.choice(PAINTS))
    return Cutout(Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)), cut.cls)


def turned(image: Image.Image, boxes: list[Box], quarters: int) -> tuple[Image.Image, list[Box]]:
    """The photo and its boxes after ``quarters`` quarter turns to the left."""
    for _ in range(quarters):
        width = image.width
        image = image.transpose(Image.Transpose.ROTATE_90)
        boxes = [(c, y1, width - x2, y2, width - x1) for c, x1, y1, x2, y2 in boxes]
    return image, boxes


def tint(pixels: np.ndarray, rng: random.Random) -> np.ndarray:
    """A random colour cast, because these mines are also made in green and brown. Near-white
    parts, such as the end of the fuse, keep their colour."""
    cast = np.array([rng.uniform(0.7, 1.1), rng.uniform(0.85, 1.1), rng.uniform(0.7, 1.1)])
    weight = np.clip((235 - pixels.min(axis=-1, keepdims=True)) / 50, 0, 1)
    return np.clip(pixels * (1 + weight * (cast - 1)), 0, 255).astype(np.uint8)


def paste(canvas: Image.Image, cut: Cutout, scale: float, rng: random.Random,
          taken: list[tuple[float, float, float, float]]) -> Box | None:
    """Paste ``cut``, turned and scaled, clear of ``taken``; returns its tight box."""
    item = cut.pixels.rotate(rng.uniform(0, 360), Image.Resampling.BICUBIC, expand=True)
    size = max(3, round(item.width * scale)), max(3, round(item.height * scale))
    item = item.resize(size, Image.Resampling.LANCZOS)
    visible = np.asarray(item.getchannel("A")) > 127
    if not visible.any():
        return None
    rows, cols = np.flatnonzero(visible.any(1)), np.flatnonzero(visible.any(0))
    for _ in range(20):
        x, y = rng.randrange(canvas.width - size[0]), rng.randrange(canvas.height - size[1])
        box = (x + cols[0], y + rows[0], x + cols[-1] + 1, y + rows[-1] + 1)
        if all(box[0] > t[2] + 8 or box[2] < t[0] - 8 or box[1] > t[3] + 8 or box[3] < t[1] - 8
               for t in taken):
            break
    else:
        return None
    # Part of the way towards the brightness of the ground it lands on.
    under = np.asarray(canvas.crop((x, y, x + size[0], y + size[1])).convert("L")).mean()
    gain = min(1.25, max(0.6, (under / 125) ** 0.5)) * rng.uniform(0.85, 1.15)
    colour = tint(np.asarray(item.convert("RGB")) * gain, rng)
    canvas.paste(Image.fromarray(colour), (x, y), item.getchannel("A"))
    taken.append(box)
    return (-1 if cut.cls is None else cut.cls, *(float(v) for v in box))


def background_window(path: Path, kind: str, rng: random.Random
                      ) -> tuple[Image.Image, float] | None:
    """A TILE window and its mm per pixel. None when it is mostly outside the mosaic."""
    if kind in ("munich", "dry"):
        import rasterio  # the "geotiff" extra
        from rasterio.windows import Window

        with rasterio.open(path) as mosaic:  # reads only the window; these files are huge
            side = min(TILE, mosaic.width, mosaic.height)
            place = Window(rng.randint(0, mosaic.width - side),
                           rng.randint(0, mosaic.height - side), side, side)
            pixels = np.moveaxis(mosaic.read((1, 2, 3), window=place), 0, 2)
            # One mosaic stores its 0-255 colours as int32.
            window = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
            mm, shrink = mosaic.res[0] * 1000, 1.0  # these mosaics are in metres
    else:
        if kind == "canola":  # flown at about 2 m, roughly 0.5 mm per pixel
            mm = rng.uniform(1.6, 2.4)
            shrink = mm / 0.5
        else:  # unknown height: used without pasted items
            mm, shrink = float("nan"), rng.uniform(1.0, 2.5)
        with Image.open(path) as image:
            side = min(round(TILE * shrink), *image.size)
            x, y = rng.randint(0, image.width - side), rng.randint(0, image.height - side)
            window = image.crop((x, y, x + side, y + side)).convert("RGB")
    pixels = np.asarray(window.resize((128, 128)))
    if ((pixels.max(2) < 5) | (pixels.min(2) > 250)).mean() > 0.05:
        return None
    if side != TILE:
        window = window.resize((TILE, TILE), Image.Resampling.LANCZOS)
        mm = mm if side == round(TILE * shrink) else mm * side / (TILE * shrink)
    return window, mm


def match_sharpness(window: Image.Image, scale: float) -> Image.Image:
    """Blur ground that is sharper than items enlarged by ``scale``; else blur gives them away."""
    if scale <= 1:
        return window
    small = window.resize((round(window.width / scale), round(window.height / scale)),
                          Image.Resampling.LANCZOS)
    return small.resize(window.size, Image.Resampling.BICUBIC)


def save(out: Path, split: str, name: str, image: Image.Image, boxes: list[Box]) -> None:
    for sub in ("images", "labels"):
        (out / split / sub / name).parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(out / split / "images" / f"{name}.jpg", quality=95)
    lines = [f"{c} {(x1 + x2) / 2 / image.width:.6f} {(y1 + y2) / 2 / image.height:.6f} "
             f"{(x2 - x1) / image.width:.6f} {(y2 - y1) / image.height:.6f}\n"
             for c, x1, y1, x2, y2 in boxes]
    (out / split / "labels" / f"{name}.txt").write_text("".join(lines), encoding="utf-8")


def build(photos: Path, labels: Path, backgrounds: dict[str, Path], out: Path,
          pasted: int = 600, empty: int = 300, val_empty: int = 36, seed: int = 0,
          phone: Path | None = None) -> dict:
    for path in (photos, labels, *backgrounds.values(), *([phone] if phone else [])):
        if FORBIDDEN & {part.lower() for part in path.resolve().parts}:
            raise ValueError(f"{path} is final-test imagery and must not be trained on")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty")
    rng = random.Random(seed)
    counts = {"train_real": 0, "train_pasted": 0, "train_empty": 0, "val_real": 0, "val_empty": 0}
    items: list[Cutout] = []
    clutter: list[Cutout] = []
    labelled = 0
    for flight, record in load_photos(photos, labels):
        with Image.open(record.image) as opened:
            image = opened.convert("RGB")
        name = f"flight{flight}/{record.image.stem}"
        if flight == VAL_FLIGHT:
            save(out, "val", name, image, record.boxes)
            counts["val_real"] += 1
            continue
        save(out, "train", name, image, record.boxes)
        window, boxes = shifted_window(image, record.boxes, *random_shift(record, rng))
        save(out, "train", f"{name}_shifted", window, boxes)
        counts["train_real"] += 2
        labelled += len(record.boxes)
        items += filter(None, (cut_out(image, tuple(b[1:]), b[0]) for b in record.boxes))
        clutter += distractors(image, record.boxes)
    by_class = [[c for c in items if c.cls == k] for k in range(len(CLASSES))]
    if not all(by_class) or not clutter:
        raise ValueError("Too few items could be cut out of the training photos")

    phone_mines: list[Cutout] = []
    if phone:
        splits = {split: load_split(phone / split) for split in ("train", "val")}
        if any(b[0] != 0 for records in splits.values() for r in records for b in r.boxes):
            raise ValueError(f"{phone}: every box must be class 0, PFM-1")
        for records in splits.values():
            names = Counter(r.image.stem for r in records)
            if twice := [n for n, count in names.items() if count > 1]:
                raise ValueError(f"{phone}: two photos are named {twice[0]}; one would be lost")
        for split, records in splits.items():
            for record in records:
                with Image.open(record.image) as opened:
                    image = opened.convert("RGB")
                quarters = [0] if split == "val" else rng.sample(range(4), 3)
                for q in quarters:
                    save(out, split, f"phone/{record.image.stem}_{q}",
                         *turned(image, record.boxes, q))
            counts[f"{split}_phone"] = len(records) * len(quarters)
        phone_mines = [c for r in splits["train"] for c in phone_cut_outs(r)]
        if not phone_mines:
            raise ValueError(f"{phone}: no PFM-1 could be cut out")

    pool = {kind: sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
            for kind, folder in backgrounds.items()}
    if tests := [p.name for p in pool.get("dry", []) if used_to_count_false_alarms(p)]:
        raise ValueError(f"{tests[0]} is from a mosaic used to count false alarms")
    held = [("munich", p) for p in pool.get("munich", []) if VAL_BACKGROUND in p.name]
    train = {kind: [p for p in paths if VAL_BACKGROUND not in p.name]
             for kind, paths in pool.items()}
    if not held or not all(train.values()):
        raise ValueError("Need backgrounds for training and the held-out garden for validation")
    scaled = [kind for kind in train if kind in ("munich", "canola", "dry")]

    def windows(pick, wanted: int):
        done = 0
        for _ in range(wanted * 30):
            if done == wanted:
                return
            kind, path = pick()
            found = background_window(path, kind, rng)
            if found:
                done += 1
                yield done, kind, *found
        if done < wanted:
            raise ValueError(f"Only {done} of {wanted} usable background windows")

    def pick_from(kinds: list[str]):
        if "dry" in kinds and rng.random() < 0.5:
            kind = "dry"
        else:
            kind = rng.choice([k for k in kinds if k != "dry"])
        return kind, rng.choice(train[kind])

    for i, kind, window, mm in windows(lambda: pick_from(scaled), pasted):
        taken: list = []
        scale = PHOTO_MM_PER_PX / mm * rng.uniform(0.9, 1.15)
        window = match_sharpness(window, scale)
        chosen = [rng.choice(by_class[int(rng.random() < 0.15)]) for _ in range(rng.randint(1, 3))]
        if phone_mines:
            for k, cut in enumerate(chosen):
                if cut.cls == 0 and rng.random() < 0.5:
                    cut = rng.choice(phone_mines)
                    chosen[k] = repaint(cut, rng) if rng.random() < 0.75 else cut
        chosen += [rng.choice(clutter) for _ in range(rng.randint(2, 6))]
        boxes = [b for b in (paste(window, c, scale, rng, taken) for c in chosen) if b]
        save(out, "train", f"pasted/{kind}_{i:04d}", window, [b for b in boxes if b[0] >= 0])
        counts["train_pasted"] += 1
    for i, kind, window, mm in windows(lambda: pick_from(list(train)), empty):
        if kind in scaled and rng.random() < 0.5:  # pasted clutter alone must not raise an alarm
            taken = []
            window = match_sharpness(window, PHOTO_MM_PER_PX / mm)
            for _ in range(rng.randint(2, 6)):
                paste(window, rng.choice(clutter), PHOTO_MM_PER_PX / mm, rng, taken)
        save(out, "train", f"empty/{kind}_{i:04d}", window, [])
        counts["train_empty"] += 1
    for i, _, window, _ in windows(lambda: rng.choice(held), val_empty):
        save(out, "val", f"empty/garden_{i:04d}", window, [])
        counts["val_empty"] += 1

    (out / "dataset.yaml").write_text(
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)), encoding="utf-8")
    summary = {"seed": seed, "counts": counts, "labelled_boxes_in_training_photos": labelled,
               "cutouts": {n: len(by_class[i]) for i, n in enumerate(CLASSES)},
               "clutter_cutouts": len(clutter), "validation_flight": VAL_FLIGHT,
               "validation_garden": VAL_BACKGROUND,
               "background_files": {k: len(v) for k, v in train.items()}}
    if phone:
        summary["phone_cutouts"] = len(phone_mines)
    (out / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--photos", required=True, type=Path, help="Dataset 8 (PNGImages)")
    p.add_argument("--labels", required=True, type=Path, help="Dataset 9 (Annotations)")
    p.add_argument("--background", required=True, action="append", metavar="KIND=DIR",
                   help="munich (required), canola, vaste or dry, with its folder; repeatable")
    p.add_argument("--phone", type=Path, metavar="DIR",
                   help="photos of PFM-1 from other sources, as YOLO splits DIR/train and DIR/val")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--pasted", type=int, default=600)
    p.add_argument("--empty", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    backgrounds = {}
    for entry in args.background:
        kind, _, folder = entry.partition("=")
        if not re.fullmatch("munich|canola|vaste|dry", kind) or not folder:
            p.error(f"--background {entry}: use munich=DIR, canola=DIR, vaste=DIR or dry=DIR")
        backgrounds[kind] = Path(folder)
    try:
        print(json.dumps(build(args.photos, args.labels, backgrounds, args.out, args.pasted,
                               args.empty, seed=args.seed, phone=args.phone), indent=2))
    except ValueError as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
