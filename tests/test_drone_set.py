"""Tests for the drone-view training set builder, on synthetic photos."""
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import build_drone_set as bds
import yolo_data

GROUND, MINE, LEAF = (110, 120, 100), (225, 180, 140), (200, 60, 40)


def _photo(boxes, size=1032, seed=0, leaf=None):
    noise = np.random.default_rng(seed).normal(0, 4, (size, size, 3))
    image = Image.fromarray(np.clip(np.array(GROUND) + noise, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for x1, y1, x2, y2 in boxes:
        draw.ellipse((x1, y1, x2 - 1, y2 - 1), fill=MINE)
    if leaf:
        draw.ellipse(leaf, fill=LEAF)
    return image


def _voc(flight, items):
    objects = "".join(
        f"<object><name>{n}</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax>"
        f"<ymax>{y2}</ymax></bndbox></object>" for n, x1, y1, x2, y2 in items)
    return f"<annotation><origin>/data/{flight}.png</origin>{objects}</annotation>"


def _mine_pixels(image, box):
    """Share of the box centre that has the mine's colour."""
    x1, y1, x2, y2 = box
    cx, cy, rx, ry = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 5, (y2 - y1) / 5
    patch = np.asarray(image.crop((int(cx - rx), int(cy - ry), int(cx + rx) + 1,
                                   int(cy + ry) + 1))).astype(int)
    return (np.abs(patch - MINE).max(2) < 25).mean()


@pytest.mark.parametrize("dx,dy", [(0, 0), (400, -400), (-317, 250)])
def test_shifted_window_boxes_follow_the_items_and_their_mirror_images(dx, dy):
    items = [(495, 500, 540, 530), (60, 700, 105, 730), (900, 40, 930, 85)]
    image = _photo(items)
    window, boxes = bds.shifted_window(image, [(0, *b) for b in items], dx, dy)
    assert window.size == (1024, 1024)
    centre = [b for b in boxes if abs((b[1] + b[3]) / 2 - (513.5 - dx)) < 1
              and abs((b[2] + b[4]) / 2 - (511 - dy)) < 1]
    assert len(centre) == 1  # the centred item is there once, where the shift puts it
    assert all(_mine_pixels(window, b[1:]) == 1 for b in boxes if b[3] - b[1] > 25)
    # Nothing mine-coloured is left without a box.
    left = np.abs(np.asarray(window).astype(int) - MINE).max(2) < 10
    for _, x1, y1, x2, y2 in boxes:
        left[int(y1) - 1:int(y2) + 2, int(x1) - 1:int(x2) + 2] = False
    assert left.sum() < 400  # at most an item cut off by the window's edge


def test_photos_are_never_mirrored_where_an_item_is_cut_off():
    record = yolo_data.Record(Path("x"), 1032, 1033, [(0, 990.0, 401.0, 1032.0, 428.0),
                                                      (1, 300.0, 0.0, 340.0, 30.0)])
    shifts = [bds.random_shift(record, random.Random(i)) for i in range(200)]
    assert max(dx for dx, _ in shifts) <= 0 and min(dx for dx, _ in shifts) < -300
    assert min(dy for _, dy in shifts) >= 0 and max(dy for _, dy in shifts) > 300


def test_shift_too_large_for_the_photo_is_an_error():
    with pytest.raises(ValueError, match="too large"):
        bds.shifted_window(_photo([], size=600), [], 400, 0)


def test_cut_out_keeps_the_item_and_drops_the_ground():
    cut = bds.cut_out(_photo([(500, 500, 546, 530)]), (497, 497, 549, 533), 0)
    alpha = np.asarray(cut.pixels.getchannel("A"))
    assert alpha[alpha.shape[0] // 2, alpha.shape[1] // 2] == 255 and alpha[0, 0] == 0
    assert 0.85 < (alpha > 127).sum() / (np.pi * 23 * 15) < 1.15
    assert bds.cut_out(_photo([]), (497, 497, 549, 533), 0) is None  # nothing stands out
    assert bds.cut_out(_photo([]), (2, 2, 40, 40), 0) is None  # too close to the edge


def test_pasted_boxes_are_tight_scaled_and_apart():
    cut = bds.cut_out(_photo([(500, 500, 546, 530)]), (500, 500, 546, 530), 0)
    canvas, rng, taken = Image.new("RGB", (1024, 1024)), random.Random(1), []
    boxes = [bds.paste(canvas, cut, 0.5, rng, taken) for _ in range(8)]
    changed = np.asarray(canvas).max(2) > 40
    for cls, x1, y1, x2, y2 in boxes:
        assert cls == 0 and 12 < max(x2 - x1, y2 - y1) < 28
        assert changed[int(y1):int(y2), int(x1):int(x2)].mean() > 0.4
        changed[int(y1) - 2:int(y2) + 2, int(x1) - 2:int(x2) + 2] = False
    assert not changed.any()


@pytest.mark.parametrize("quarters", range(4))
def test_turned_photos_keep_their_boxes_on_the_mine(quarters):
    boxes = [(0, 100, 60, 146, 90)]
    image, moved = bds.turned(_photo([boxes[0][1:]]).crop((0, 0, 400, 300)), boxes, quarters)
    assert image.size == ((400, 300) if quarters % 2 == 0 else (300, 400))
    assert _mine_pixels(image, moved[0][1:]) == 1
    x1, y1, x2, y2 = moved[0][1:]
    assert (x2 - x1, y2 - y1) == ((46, 30) if quarters % 2 == 0 else (30, 46))


@pytest.mark.parametrize("length", [40, 90, 300])
def test_phone_cut_outs_are_brought_to_one_size(tmp_path, length):
    box = (300, 300, 300 + length, 300 + length * 2 // 3)
    _photo([box]).save(tmp_path / "a.png")
    cuts = bds.phone_cut_outs(yolo_data.Record(tmp_path / "a.png", 1032, 1032, [(0, *box)]))
    assert len(cuts) == 1 and max(cuts[0].pixels.size) == bds.MINE_PX
    assert bds.phone_cut_outs(yolo_data.Record(tmp_path / "a.png", 1032, 1032,
                                               [(0, 300, 300, 320, 315)])) == []


def test_repainting_changes_the_colour_but_not_the_shape_or_shading():
    cut = bds.cut_out(_photo([(500, 500, 546, 530)]), (500, 500, 546, 530), 0)
    before = np.asarray(cut.pixels).astype(float)
    seen = set()
    for i in range(30):
        after = np.asarray(bds.repaint(cut, random.Random(i)).pixels).astype(float)
        assert (after[..., 3] == before[..., 3]).all()
        body = after[after[..., 3] > 200][:, :3]
        paint = min(bds.PAINTS, key=lambda p: np.abs(np.median(body, axis=0) - p).max())
        assert np.abs(np.median(body, axis=0) - paint).max() <= 2
        seen.add(paint)
    assert len(seen) >= 6


def test_tint_recolours_the_body_but_not_the_white_fuse_end():
    pixels = np.array([[[200.0, 160, 120], [245, 245, 245]]])
    out = [bds.tint(pixels, random.Random(i)).astype(int) for i in range(20)]
    assert all((o[0, 1] == 245).all() for o in out)
    assert max(o[0, 0, 0] for o in out) - min(o[0, 0, 0] for o in out) > 30


def test_ground_is_blurred_only_when_items_are_enlarged():
    noise = np.random.default_rng(0).integers(0, 255, (256, 256, 3), "uint8")
    ground = Image.fromarray(noise)
    assert bds.match_sharpness(ground, 0.6) is ground
    blurred = bds.match_sharpness(ground, 1.5)
    assert blurred.size == ground.size and np.asarray(blurred).std() < 0.8 * noise.std()


def test_leaves_become_clutter_but_labelled_items_do_not():
    image = _photo([(500, 500, 546, 530)], leaf=(200, 200, 240, 225))
    found = bds.distractors(image, [(0, 500, 500, 546, 530)])
    assert len(found) == 1 and found[0].cls is None
    assert len(bds.distractors(image, [])) == 2


def test_labels_must_pair_up_and_name_known_items(tmp_path):
    photos, labels = tmp_path / "p", tmp_path / "l"
    photos.mkdir(), labels.mkdir()
    _photo([]).save(photos / "a.png")
    (labels / "b.xml").write_text(_voc("0", []))
    with pytest.raises(ValueError, match="do not pair up"):
        bds.load_photos(photos, labels)
    known, missed = next(iter(bds.UNLABELLED.items()))
    for folder, name in ((photos, "a.png"), (labels, "b.xml")):
        (folder / name).rename(folder / (known + Path(name).suffix))
    assert bds.load_photos(photos, labels)[0][1].boxes == [missed]
    (labels / "b.xml").write_text(_voc("0", [("Teapot", 1, 1, 9, 9)]))
    with pytest.raises(ValueError, match="unknown item"):
        bds.read_voc(labels / "b.xml")


def test_build_keeps_validation_apart_and_refuses_final_tests(tmp_path, monkeypatch):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    photos, labels, munich = tmp_path / "p", tmp_path / "l", tmp_path / "munich"
    for folder in (photos, labels, munich):
        folder.mkdir()
    for flight in ("0", "3", "6_Test"):
        boxes = [(493, 501, 539, 531), (100, 120, 190, 150)]
        _photo(boxes, seed=len(flight), leaf=(700, 700, 740, 725)).save(photos / f"f{flight}.png")
        (labels / f"f{flight}.xml").write_text(
            _voc(flight, [("PFM-1", *boxes[0]), ("KSF Casing", *boxes[1])]))
    for name, value, dtype in (("Stadtacker", 90, "int32"), ("Freiham", 160, "uint8")):
        with rasterio.open(munich / f"{name}.tif", "w", driver="GTiff", width=1300, height=1200,
                           count=3, dtype=dtype, crs="EPSG:25832",
                           transform=from_origin(690000, 5335000, 0.005, 0.005)) as out:
            out.write(np.full((3, 1200, 1300), value, dtype))

    out = tmp_path / "set"
    summary = bds.build(photos, labels, {"munich": munich}, out, pasted=4, empty=3, val_empty=2)
    assert summary["counts"] == {"train_real": 4, "train_pasted": 4, "train_empty": 3,
                                 "val_real": 1, "val_empty": 2}
    assert summary == json.loads((out / "manifest.json").read_text())
    train, val = yolo_data.load_split(out / "train"), yolo_data.load_split(out / "val")
    assert not [r for r in train if "6_Test" in str(r.image)]
    assert sorted(r.image.parent.name for r in val) == ["empty", "empty", "flight6_Test"]
    assert yolo_data.read_class_names(out) == dict(enumerate(bds.CLASSES))
    pasted = [r for r in train if r.image.parent.name == "pasted"]
    assert all(r.boxes for r in pasted)
    # A 46 px item at 2.6 mm per pixel is about 24 px on a 5 mm background.
    longest = [max(b[3] - b[1], b[4] - b[2]) for r in pasted for b in r.boxes if b[0] == 0]
    assert longest and all(17 < v < 31 for v in longest)
    # Validation's garden is lighter than the training garden, and never shows up in training.
    shade = {r.image.parent.name: np.median(np.asarray(Image.open(r.image))) for r in train}
    assert shade["pasted"] == shade["empty"] == 90

    dry = tmp_path / "dry"
    dry.mkdir()
    (munich / "Stadtacker.tif").rename(dry / "59_1_2.tif")  # shade 90, now as dry ground
    with rasterio.open(munich / "Stadtacker.tif", "w", driver="GTiff", width=1300, height=1200,
                       count=3, dtype="uint8", crs="EPSG:25832",
                       transform=from_origin(690000, 5335000, 0.005, 0.005)) as other:
        other.write(np.full((3, 1200, 1300), 40, "uint8"))
    both = {"munich": munich, "dry": dry}
    mixed = tmp_path / "mixed"
    counts = bds.build(photos, labels, both, mixed, pasted=2, empty=24, val_empty=1)["counts"]
    assert counts["train_empty"] == 24
    shades = [np.median(np.asarray(Image.open(p))) for p in (mixed / "train/images/empty").iterdir()]
    assert 6 <= sum(s == 90 for s in shades) <= 18 and set(shades) == {40, 90}
    (dry / "59_1_2.tif").rename(dry / "862_1_2.tif")
    with pytest.raises(ValueError, match="count false alarms"):
        bds.build(photos, labels, both, tmp_path / "refused")
    for name in ("2506", "7880", "8042", "10962", "16520", "17441", "4369", "17733", "20897",
                 "18908", "19027", "900001", "Nima", "nima 1", "alluvial-fan site Orthophoto image",
                 "AOI1_orthomosaic_rgb"):
        assert bds.used_to_count_false_alarms(Path(f"{name}.tif")), name
        assert bds.used_to_count_false_alarms(Path(f"{name}_10_20.tif")), name
    assert not bds.used_to_count_false_alarms(Path("59_2506_7880.tif"))  # a window's position

    phone = tmp_path / "phone"
    for split, seed in (("train", 1), ("val", 2)):
        (phone / split / "images").mkdir(parents=True), (phone / split / "labels").mkdir()
        _photo([(400, 400, 480, 450)], size=800, seed=seed).save(
            phone / split / "images" / f"{split}.png")
        (phone / split / "labels" / f"{split}.txt").write_text("0 0.55 0.53125 0.1 0.0625\n")
    cut_from, repainted = [], []
    cut, paint = bds.phone_cut_outs, bds.repaint
    monkeypatch.setattr(bds, "phone_cut_outs", lambda r: cut_from.append(r.image.stem) or cut(r))
    monkeypatch.setattr(bds, "repaint", lambda *a: repainted.append(1) or paint(*a))
    summary = bds.build(photos, labels, {"munich": munich}, tmp_path / "phones", pasted=6, empty=2,
                        val_empty=1, phone=phone)
    assert summary["phone_cutouts"] == 1
    assert cut_from == ["train"] and repainted  # held-out photos must not be pasted into training
    for record in yolo_data.load_split(tmp_path / "phones" / "train"):
        if record.image.stem.startswith("train_"):  # turned boxes still lie on the mine
            pixels = np.asarray(Image.open(record.image).convert("RGB")).astype(float)
            _, *box = record.boxes[0]
            x1, y1, x2, y2 = (round(v) for v in box)
            ground = np.median(pixels, axis=(0, 1))
            assert np.abs(np.median(pixels[y1:y2, x1:x2], axis=(0, 1)) - ground).max() > 10
    assert summary["counts"]["train_phone"] == 3 and summary["counts"]["val_phone"] == 1
    names = [r.image.stem for r in yolo_data.load_split(tmp_path / "phones" / "train")]
    assert sum(n.startswith("train_") for n in names) == 3
    assert not any(n.startswith("val_") for n in names)
    (phone / "val" / "labels" / "val.txt").write_text("1 0.55 0.53 0.1 0.06\n")
    with pytest.raises(ValueError, match="class 0"):
        bds.build(photos, labels, {"munich": munich}, tmp_path / "wrong", phone=phone)
    (phone / "val" / "labels" / "val.txt").write_text("0 0.55 0.53 0.1 0.06\n")
    for kind, ending in (("images", "png"), ("labels", "txt")):
        folder = phone / "train" / kind
        (folder / "more").mkdir()
        shutil.copy(folder / f"train.{ending}", folder / "more" / f"train.{ending}")
    with pytest.raises(ValueError, match="two photos are named train"):
        bds.build(photos, labels, {"munich": munich}, tmp_path / "twice", phone=phone)
    with pytest.raises(ValueError, match="final-test"):
        bds.build(photos, labels, {"munich": munich}, tmp_path / "ood", phone=tmp_path / "data-ood")

    with pytest.raises(ValueError, match="not empty"):
        bds.build(photos, labels, {"munich": munich}, out)
    with pytest.raises(ValueError, match="final-test"):
        bds.build(photos, labels, {"munich": tmp_path / "DRC"}, tmp_path / "other")
