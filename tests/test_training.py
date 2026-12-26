"""Tests for the training/evaluation scripts. The end-to-end run uses a tiny random model."""
import hashlib
import json
import random
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import evaluate
import yolo_data
from yolo_data import Record


def _make_split(split_dir: Path, n_images: int = 6, size=(1400, 1100)) -> None:
    """Images with one dark square each; every third image is an object-free negative."""
    (split_dir / "images" / "seq_a").mkdir(parents=True)
    (split_dir / "labels" / "seq_a").mkdir(parents=True)
    for i in range(n_images):
        image = Image.new("RGB", size, (110, 130, 90))
        name = f"seq_a/frame_{i:03d}"
        if i % 3 != 2:
            x, y = 200 + 150 * i, 300 + 60 * i
            image.paste((30, 30, 30), (x, y, x + 60, y + 40))
            cx, cy = (x + 30) / size[0], (y + 20) / size[1]
            (split_dir / "labels" / f"{name}.txt").write_text(
                f"{i % 2} {cx:.6f} {cy:.6f} {60 / size[0]:.6f} {40 / size[1]:.6f}\n")
        image.save(split_dir / "images" / f"{name}.jpg")


def test_load_split_reads_nested_images_boxes_and_negatives(tmp_path):
    _make_split(tmp_path / "data-iid" / "train")
    (tmp_path / "data-iid" / "ITA.yaml").write_text("names:\n  0: Butterfly\n  1: Starfish\n")
    records = yolo_data.load_split(tmp_path / "data-iid" / "train")
    assert len(records) == 6 and [bool(r.boxes) for r in records] == [True, True, False] * 2
    cls, x1, y1, x2, y2 = records[1].boxes[0]
    assert cls == 1 and (round(x1), round(y1), round(x2), round(y2)) == (350, 360, 410, 400)
    names = yolo_data.read_class_names(tmp_path / "data-iid")
    assert names == {0: "Butterfly", 1: "Starfish"}
    assert yolo_data.describe(records, names)["objects_per_class"] == {"Butterfly": 2,
                                                                      "Starfish": 2}


def test_load_split_rejects_non_box_labels_and_missing_layout(tmp_path):
    with pytest.raises(FileNotFoundError, match="images/"):
        yolo_data.load_split(tmp_path)
    _make_split(tmp_path / "train", n_images=1)
    (tmp_path / "train" / "labels" / "seq_a" / "frame_000.txt").write_text("0 .1 .1 .2 .2 .3 .3\n")
    with pytest.raises(ValueError, match="expected 5 values"):
        yolo_data.load_split(tmp_path / "train")


def test_positive_crops_contain_the_whole_object_and_stay_in_frame():
    record = Record(Path("x.jpg"), 4000, 3000, [(0, 3900.0, 2950.0, 3990.0, 2995.0),
                                                (1, 5.0, 5.0, 40.0, 30.0)])
    rng = random.Random(1)
    for _ in range(200):
        crop = yolo_data.sample_crop(record, rng, tile=1024, positive_prob=1.0)
        x0, y0, cw, ch = crop
        assert 0 <= x0 and x0 + cw <= 4000 and 0 <= y0 and y0 + ch <= 3000
        assert 768 <= cw <= 1280 and 768 <= ch <= 1280
        kept = yolo_data.boxes_in_crop(record.boxes, crop)
        assert kept, "a positive crop must keep the object it was drawn around"
        assert all(0 <= b[1] < b[3] <= cw and 0 <= b[2] < b[4] <= ch for b in kept)


def test_small_images_are_used_whole_and_cut_off_boxes_are_dropped():
    record = Record(Path("x.jpg"), 640, 512, [(0, 100.0, 100.0, 140.0, 140.0)])
    assert yolo_data.sample_crop(record, random.Random(0), tile=1024) == (0, 0, 640, 512)
    # 10% of the box is inside the window: too little to count as a training target.
    assert yolo_data.boxes_in_crop(record.boxes, (136, 0, 400, 400)) == []
    assert yolo_data.boxes_in_crop(record.boxes, (110, 90, 400, 400)) == [(0, 0.0, 10.0, 30.0,
                                                                           50.0)]


def _records():
    return [Record(Path("a.jpg"), 100, 100, [(0, 10.0, 10.0, 30.0, 30.0),
                                             (0, 60.0, 60.0, 80.0, 80.0)]),
            Record(Path("b.jpg"), 100, 100, [(1, 20.0, 20.0, 40.0, 40.0)]),
            Record(Path("c.jpg"), 100, 100, [])]


def test_perfect_predictions_score_one():
    predictions = [[(0, 0.9, 10, 10, 30, 30), (0, 0.8, 60, 60, 80, 80)],
                   [(1, 0.7, 20, 20, 40, 40)], []]
    report = evaluate.summarize(_records(), predictions, {0: "a", 1: "b"}, conf=0.15)
    assert report["map50"] == pytest.approx(1.0) and report["map50_95"] == pytest.approx(1.0)
    assert report["recall"] == 1.0 and report["missed_objects"] == 0
    assert report["negative_images_with_false_alarm"] == 0 and report["worst_images"] == []


def test_misses_false_alarms_and_wrong_classes_are_counted():
    predictions = [
        [(0, 0.9, 10, 10, 30, 30),          # hit
         (0, 0.10, 60, 60, 80, 80)],        # right place, but below the operating threshold
        [(0, 0.8, 20, 20, 40, 40)],         # right place, wrong class
        [(1, 0.6, 5, 5, 25, 25)],           # false alarm on an object-free image
    ]
    report = evaluate.summarize(_records(), predictions, {0: "a", 1: "b"}, conf=0.15)
    a, b = report["per_class"]["a"], report["per_class"]["b"]
    assert (a["true_positives"], a["false_positives"], a["missed"]) == (1, 1, 1)
    assert (b["true_positives"], b["false_positives"], b["missed"]) == (0, 1, 1)
    assert a["recall"] == 0.5 and b["recall"] == 0.0 and report["recall"] == pytest.approx(1 / 3)
    # AP uses every detection, so the low-confidence hit still counts there: P/R points are
    # (1, 0.5), (0.5, 0.5), (0.67, 1.0) -> envelope 1.0 up to recall 0.5, then 2/3.
    assert a["ap50"] == pytest.approx((51 * 1.0 + 50 * 2 / 3) / 101)
    assert b["ap50"] == 0.0
    assert report["negative_images"] == 1 and report["negative_images_with_false_alarm"] == 1
    assert [f["missed"] for f in report["worst_images"]] == [1, 1]


def test_loose_boxes_lower_strict_ap_only():
    records = [Record(Path("a.jpg"), 100, 100, [(0, 10.0, 10.0, 30.0, 30.0)])]
    predictions = [[(0, 0.9, 10, 10, 30, 26)]]  # IoU 0.8 with the ground truth
    report = evaluate.summarize(records, predictions, {0: "a"}, conf=0.15)
    assert report["per_class"]["a"]["ap50"] == pytest.approx(1.0)
    assert report["per_class"]["a"]["ap50_95"] == pytest.approx(0.7)  # passes 0.50 .. 0.80


def test_shrunken_frames_are_packed_per_sequence_with_boxes_moved(tmp_path):
    from PIL import Image

    records = []
    for seq, n in (("s1", 5), ("s2", 1)):
        (tmp_path / seq).mkdir()
        for i in range(n):
            path = tmp_path / seq / f"{i}.png"
            Image.new("RGB", (100, 80), (i * 40, 0, 0)).save(path)
            records.append(Record(path, 100, 80, [(0, 20.0, 20.0, 60.0, 40.0)]))
    mosaics = evaluate.shrink_to_mosaics(records, 0.5, tmp_path / "out", size=100)
    # 50 x 40 cells: 2 columns x 2 rows per mosaic -> s1 needs 2 mosaics, s2 one.
    assert [(m.image.parent.name, m.width, m.height, len(m.boxes)) for m in mosaics] == [
        ("s1", 100, 80, 4), ("s1", 100, 40, 1), ("s2", 100, 40, 1)]
    assert mosaics[0].boxes[3] == (0, 60.0, 50.0, 80.0, 60.0)  # 4th frame: bottom-right cell
    with Image.open(mosaics[0].image) as image:
        assert image.getpixel((75, 60))[0] == 120  # the 4th frame's colour, shrunk into place


def _marked_frames(tmp_path, n=8, size=(720, 960), object_size=(120, 90)):
    """Grey PNG frames with one black object each, off-centre so mirroring matters."""
    records = []
    for i in range(n):
        path = tmp_path / f"m{i}.png"
        image = Image.new("RGB", size, (150, 150, 150))
        x, y = 40 + 60 * i, 100 + 80 * i
        image.paste((0, 0, 0), (x, y, x + object_size[0], y + object_size[1]))
        image.save(path)
        records.append(Record(path, *size, [(i % 2, float(x), float(y),
                                             float(x + object_size[0]), float(y + object_size[1]))]))
    return records


def test_small_object_mosaic_boxes_sit_on_the_objects_at_the_requested_size(tmp_path):
    records = _marked_frames(tmp_path)
    lengths = []
    for seed in range(12):
        # No object-free frames here, so every cell repeats the labelled record, mirrored or not.
        image, boxes = yolo_data.small_object_mosaic(records[seed % 8], records, [],
                                                     random.Random(seed), 512, (15, 60))
        assert image.size == (512, 512) and boxes
        whole = [b for b in boxes if b[1] > 0 and b[2] > 0 and b[3] < 512 and b[4] < 512]
        assert whole, "the chosen object must be fully visible"
        lengths += [max(b[3] - b[1], b[4] - b[2]) for b in whole]
        dark = image.convert("L").point(lambda v: 255 if v < 75 else 0)
        for _, x1, y1, x2, y2 in whole:
            assert dark.getpixel((int((x1 + x2) / 2), int((y1 + y2) / 2))) == 255
            around = (int(x1) - 3, int(y1) - 3, int(x2) + 4, int(y2) + 4)
            found = dark.crop(around).getbbox()
            got = [found[0] + around[0], found[1] + around[1],
                   found[2] + around[0], found[3] + around[1]]
            assert got == pytest.approx([x1, y1, x2, y2], abs=2)
        # Every dark pixel belongs to a labelled object (allowing cut-off ones at the edge).
        for _, x1, y1, x2, y2 in boxes:
            dark.paste(0, (int(x1) - 2, int(y1) - 2, int(x2) + 3, int(y2) + 3))
        inner = dark.crop((60, 60, 452, 452)).getbbox()
        assert inner is None, f"unlabelled object left in the mosaic (seed {seed})"
    assert min(lengths) >= 13 and max(lengths) <= 62 and max(lengths) > 2 * min(lengths)


def test_small_object_mosaic_is_reproducible_and_never_enlarges(tmp_path):
    records = _marked_frames(tmp_path, object_size=(20, 12))

    def build(seed):
        return yolo_data.small_object_mosaic(records[0], records, [], random.Random(seed), 256,
                                             (40, 60))

    first, second = build(3), build(3)
    assert first[1] == second[1] and first[0].tobytes() == second[0].tobytes()
    assert max(b[3] - b[1] for b in first[1]) <= 20  # already smaller than asked: kept as is


def test_small_object_mosaic_handles_frames_larger_than_the_tile(tmp_path):
    records = _marked_frames(tmp_path, n=2)
    records[0].boxes = [(0, 600.0, 900.0, 640.0, 930.0)]  # bottom right of a 720 x 960 frame
    for seed in range(20):
        image, boxes = yolo_data.small_object_mosaic(records[0], records, [],
                                                     random.Random(seed), 200, (40, 40))
        assert image.size == (200, 200)
        assert any(b[3] - b[1] == pytest.approx(40, abs=1) and b[4] - b[2] == pytest.approx(
            30, abs=1) for b in boxes)


def test_small_object_mosaic_adds_no_objects_beyond_the_frame_itself(tmp_path):
    (tmp_path / "empty").mkdir()
    positives = _marked_frames(tmp_path)
    negatives = [Record(r.image, r.width, r.height) for r in _marked_frames(
        tmp_path / "empty", n=5, object_size=(0, 0))]
    for seed in range(10):
        rng = random.Random(seed)
        image, boxes = yolo_data.small_object_mosaic(positives[seed % 8], positives, negatives,
                                                     rng, 512, (10, 60))
        assert len(boxes) == 1 and 9 <= max(boxes[0][3] - boxes[0][1],
                                            boxes[0][4] - boxes[0][2]) <= 61
        assert image.convert("L").getextrema()[1] <= 200  # nothing but frame content
        image, boxes = yolo_data.small_object_mosaic(negatives[0], positives, negatives, rng, 512,
                                                     (10, 60))
        assert boxes == [] and image.convert("L").getextrema() == (150, 150)  # full, mine-free


def test_operating_point_is_also_reported_per_sequence():
    records = [Record(Path("s1/a.jpg"), 100, 100, [(0, 10.0, 10.0, 30.0, 30.0)]),
               Record(Path("s1/b.jpg"), 100, 100, []),
               Record(Path("s2/c.jpg"), 100, 100, [(0, 50.0, 50.0, 70.0, 70.0)])]
    predictions = [[(0, 0.9, 10, 10, 30, 30), (0, 0.5, 60, 60, 80, 80)],
                   [(0, 0.4, 1, 1, 5, 5)],
                   [(0, 0.05, 50, 50, 70, 70)]]  # below the operating threshold: a miss
    report = evaluate.summarize(records, predictions, {0: "a"}, conf=0.15)
    s1, s2 = report["per_sequence"]["s1"], report["per_sequence"]["s2"]
    assert (s1["objects"], s1["missed"], s1["recall"]) == (1, 0, 1.0)
    assert s1["precision"] == pytest.approx(1 / 3) and s1["proposals_per_image"] == 1.5
    assert (s1["negative_images"], s1["negative_images_with_false_alarm"]) == (1, 1)
    assert (s2["missed"], s2["recall"], s2["precision"]) == (1, 0.0, None)
    assert "s2" in evaluate.format_report(report)


def test_class_agnostic_scoring_ignores_labels():
    # COCO-style ids that mean nothing for this dataset, in the right places.
    predictions = [[(57, 0.9, 10, 10, 30, 30), (3, 0.8, 60, 60, 80, 80)],
                   [(0, 0.7, 20, 20, 40, 40)], []]
    by_class = evaluate.summarize(_records(), predictions, {0: "a", 1: "b"}, conf=0.15)
    assert by_class["recall"] == 0.0  # only the id-0 box lands, on a class-1 object
    records, preds = evaluate.class_agnostic(_records(), predictions)
    report = evaluate.summarize(records, preds, evaluate.AGNOSTIC_NAMES, conf=0.15)
    assert list(report["per_class"]) == ["any object"]
    assert report["recall"] == 1.0 and report["map50"] == pytest.approx(1.0)


def test_evenly_spaced_sample_spans_the_split():
    records = [Record(Path(f"{i:03}.jpg"), 1, 1, []) for i in range(100)]
    picked = [r.image.name for r in evaluate.evenly_spaced(records, 4)]
    assert picked == ["000.jpg", "025.jpg", "050.jpg", "075.jpg"]
    assert evaluate.evenly_spaced(records, None) is records
    assert evaluate.evenly_spaced(records, 500) is records


def test_training_refuses_the_held_out_site():
    import train

    with pytest.raises(SystemExit):
        train.parse_args(["--data", "d", "--init", "i", "--out", "o",
                          "--val-split", "data-ood/val"])


@pytest.mark.parametrize("bad", [["--small-prob", "1.5"], ["--small-size", "0", "60"],
                                 ["--small-size", "60", "10"]])
def test_training_rejects_impossible_small_object_settings(bad):
    import train

    with pytest.raises(SystemExit):
        train.parse_args(["--data", "d", "--init", "i", "--out", "o", *bad])


def _survey_labels(tmp_path, boxes):
    image = tmp_path / "survey.png"
    Image.new("RGB", (300, 200), (150, 120, 90)).save(image)
    labels = tmp_path / "survey.json"
    labels.write_text(json.dumps({
        "image": "survey.png", "sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        "width": 300, "height": 200,
        "items": [{"cell": f"D{i}", "item": "PFM-1", "type": "mine", "box": box}
                  for i, box in enumerate(boxes, 1)]}))
    return labels, image


def test_survey_labels_are_tied_to_their_exact_image(tmp_path):
    labels, image = _survey_labels(tmp_path, [[10, 10, 40, 30], [100, 50, 130, 70]])
    record, items = evaluate.load_survey_labels(labels, image)
    assert record.boxes == [(0, 10.0, 10.0, 40.0, 30.0), (0, 100.0, 50.0, 130.0, 70.0)]
    assert [i["cell"] for i in items] == ["D1", "D2"]

    outside, image = _survey_labels(tmp_path, [[290, 10, 310, 30]])
    with pytest.raises(SystemExit, match="D1 is not inside"):
        evaluate.load_survey_labels(outside, image)
    Image.new("RGB", (300, 200)).save(image)  # same size, other content
    with pytest.raises(SystemExit, match="is not the image"):
        evaluate.load_survey_labels(labels, image)


def test_item_results_list_what_was_missed_at_the_operating_threshold():
    items = [{"cell": c, "item": "PFM-1", "type": "mine", "box": b}
             for c, b in (("D1", [10, 10, 40, 30]), ("D2", [100, 50, 130, 70]),
                          ("D3", [200, 50, 230, 70]))]
    predictions = [(7, 0.9, 10, 10, 40, 30), (3, 0.1, 100, 50, 130, 70),  # below the threshold
                   (1, 0.8, 180, 30, 260, 100)]  # covers D3, far too loosely
    results = evaluate.item_results(items, predictions, conf=0.15, match_iou=0.5)
    assert [r["found"] for r in results] == [True, False, False]
    assert results[1]["best_iou"] == 0 and results[1]["confidence"] is None
    assert 0 < results[2]["best_iou"] < 0.5
    assert "1/3   D2, D3" in evaluate.format_items(results)
    # At equal review effort the threshold does not matter, only the ranking does.
    assert evaluate.found_by_workload(items, predictions, 0.5, workloads=(1, 2, 3, 4)) == [
        {"proposals": 1, "confidence": 0.9, "found": 1, "found_by_item": {"PFM-1": 1}},
        {"proposals": 2, "confidence": 0.8, "found": 1, "found_by_item": {"PFM-1": 1}},
        {"proposals": 3, "confidence": 0.1, "found": 2, "found_by_item": {"PFM-1": 2}}]


@pytest.mark.parametrize("name, items, pfm1, pfm1_px, longest",
                         [("19-1", 31, 10, (25, 40), 65), ("3-1", 131, 18, (45, 75), 325)])
def test_committed_drc_labels_describe_the_surface_items(name, items, pfm1, pfm1_px, longest):
    path = Path(__file__).resolve().parent.parent / "data" / "drc" / f"{name}.json"
    data = json.loads(path.read_text())
    assert len({i["cell"] for i in data["items"]}) == len(data["items"]) == items
    assert sum(i["item"] == "PFM-1" for i in data["items"]) == pfm1
    assert "never training" in data["use"]
    for item in data["items"]:
        x1, y1, x2, y2 = item["box"]
        assert 0 <= x1 < x2 <= data["width"] and 0 <= y1 < y2 <= data["height"]
        assert 10 < max(x2 - x1, y2 - y1) < longest, item["cell"]
        if item["item"] == "PFM-1":  # all the same size, 12 cm across
            assert pfm1_px[0] < max(x2 - x1, y2 - y1) < pfm1_px[1], item["cell"]


@pytest.mark.parametrize("bad", [[], ["--labels", "l"], ["--data", "d", "--image", "i"],
                                 ["--data", "d", "--labels", "l", "--image", "i"],
                                 ["--labels", "l", "--image", "i", "--scale", "0.1"]])
def test_evaluate_rejects_mixed_up_sources(bad):
    with pytest.raises(SystemExit):
        evaluate.main(["--model", "m", *bad])


def test_mosaic_leaves_no_black_gap_around_frames_smaller_than_the_record(tmp_path):
    for name, size in (("record", (1032, 1033)), ("filler", (1024, 1024))):
        Image.new("RGB", size, (150, 150, 150)).save(tmp_path / f"{name}.png")
    record = Record(tmp_path / "record.png", 1032, 1033, [(0, 500.0, 500.0, 546.0, 530.0)])
    filler = Record(tmp_path / "filler.png", 1024, 1024)
    for seed in range(8):
        image, boxes = yolo_data.small_object_mosaic(record, [record], [filler],
                                                     random.Random(seed), 1024, (10, 60))
        assert image.convert("L").getextrema() == (150, 150) and len(boxes) == 1


def test_checkpoint_can_be_chosen_on_one_class():
    import train

    report = {"map50": 0.4, "per_class": {"PFM-1": {"ap50": 0.1}, "Casing": {"ap50": None}}}
    assert train.selection_score(report, None) == 0.4
    assert train.selection_score(report, "PFM-1") == 0.1
    assert train.selection_score(report, "Casing") == 0.0


def _tiny_rtdetr(transformers):
    """A tiny randomly initialised RT-DETR."""
    return transformers.RTDetrForObjectDetection(transformers.RTDetrConfig(
        backbone_config=transformers.RTDetrResNetConfig(
            embedding_size=8, hidden_sizes=[8, 16, 24, 32], depths=[1, 1, 1, 1],
            layer_type="basic", out_features=["stage2", "stage3", "stage4"]),
        encoder_in_channels=[16, 24, 32], encoder_hidden_dim=32, d_model=32,
        encoder_ffn_dim=32, decoder_ffn_dim=32, encoder_attention_heads=2,
        decoder_attention_heads=2, decoder_layers=1, decoder_in_channels=[32, 32, 32],
        num_queries=12, num_denoising=4, num_labels=80))


def test_final_layer_is_never_scored_on_the_denoising_copies(monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("scipy")
    import train
    from transformers.loss import loss_rt_detr

    torch.manual_seed(0)
    model = _tiny_rtdetr(transformers).train()
    sizes, original = [], loss_rt_detr.RTDetrHungarianMatcher.forward

    def matcher(self, outputs, targets):
        sizes.append(outputs["logits"].shape[1])
        return original(self, outputs, targets)

    monkeypatch.setattr(loss_rt_detr.RTDetrHungarianMatcher, "forward", matcher)
    labels = [{"class_labels": torch.tensor([3]), "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.1]])}]
    train.score_real_queries_only(model)
    output = model(pixel_values=torch.rand(1, 3, 160, 160), labels=labels)
    assert output.denoising_meta_values["dn_num_split"][0] > 0  # the copies are really there
    assert sizes and set(sizes) == {model.config.num_queries}
    output.loss.backward()
    assert torch.isfinite(output.loss)


def test_train_then_evaluate_end_to_end(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    import train

    data = tmp_path / "SULAND_v2"
    for split in ("data-iid/train", "data-iid/val", "data-ood/val"):
        _make_split(data / split)
    (data / "data-iid" / "ITA.yaml").write_text("names:\n  0: Butterfly\n  1: Starfish\n")

    # Stands in for the staged COCO checkpoint.
    torch.manual_seed(0)
    init = tmp_path / "init"
    _tiny_rtdetr(transformers).save_pretrained(init)
    transformers.RTDetrImageProcessor(size={"height": 160, "width": 160}).save_pretrained(init)

    out = tmp_path / "model"
    common = ["--data", str(data), "--init", str(init), "--out", str(out), "--batch-size", "2",
              "--workers", "0", "--val-images", "4", "--warmup-steps", "2", "--device", "cpu"]
    run = train.main([*common, "--epochs", "1"])
    assert run["best"]["epoch"] == 1 and len(run["history"]) == 1
    assert run["classes"] == {0: "Butterfly", 1: "Starfish"}
    assert (out / "model.safetensors").exists() and (out / "preprocessor_config.json").exists()
    # New class heads must start near "no object", or the first losses are enormous.
    assert json.loads((out / "config.json").read_text())["initializer_bias_prior_prob"] == 0.01
    saved = json.loads((out / "training_run.json").read_text())
    assert len(saved["model_sha256"]) == 64 and saved["train"]["images_with_objects"] == 4
    # Half the samples are shrunken mosaics by default, and checkpoints are scored on both sizes.
    assert saved["arguments"]["small_prob"] == 0.5 and saved["small_validation_mosaics"] == 4
    epoch = saved["history"][0]
    assert epoch["score"] == pytest.approx(((epoch["val_map50"] or 0)
                                            + (epoch["small_val_map50"] or 0)) / 2)
    checkpoint = torch.load(out / "last-checkpoint.pt", weights_only=False)
    assert checkpoint["selection"] == [10.0, 60.0]
    with pytest.raises(SystemExit, match="same --small-prob"):
        train.main([*common, "--epochs", "2", "--resume", "--small-prob", "0"])
    with pytest.raises(SystemExit, match="--select-class as"):
        train.main([*common, "--epochs", "2", "--resume", "--select-class", "Butterfly"])
    with pytest.raises(SystemExit, match="must be one of"):
        train.main([*common, "--epochs", "1", "--select-class", "Teapot"])

    resumed = train.main([*common, "--epochs", "2", "--resume"])
    assert [h["epoch"] for h in resumed["history"]] == [1, 2]

    # The saved directory loads through the app's own offline loader and reports the new classes.
    from backend import detector
    monkeypatch.setattr(detector, "MODEL_PATH", str(out))
    monkeypatch.setattr(detector, "_model", None)
    _, model, _ = detector.get_model()
    assert model.config.id2label == {0: "Butterfly", 1: "Starfish"}
    monkeypatch.setattr(detector, "_model", None)

    report = evaluate.main(["--model", str(out), "--data", str(data), "--device", "cpu",
                            "--out", str(tmp_path / "reports" / "ood.json")])
    assert report["images"] == 6 and report["objects"] == 4 and report["negative_images"] == 2
    assert set(report["per_class"]) == {"Butterfly", "Starfish"}
    assert json.loads((tmp_path / "reports" / "ood.json").read_text())["split"].endswith(
        "data-ood/val")

    labels, image = _survey_labels(tmp_path, [[10, 10, 40, 30], [100, 50, 130, 70]])
    report = evaluate.main(["--model", str(out), "--labels", str(labels), "--image", str(image),
                            "--device", "cpu"])
    assert report["class_agnostic"] and report["objects"] == 2 and len(report["items"]) == 2


class _StubConfig:
    def __init__(self):
        self.id2label = {0: "starfish"}


class _StubModel:
    def __init__(self):
        self.config, self.training = _StubConfig(), False

    def eval(self):
        return self

    def train(self, mode=True):
        self.training = mode


def test_tile_override_applies_during_scoring_only(tmp_path, monkeypatch):
    from backend import detector

    seen = []
    monkeypatch.setattr(detector, "detect_image",
                        lambda path, conf: seen.append((detector.TILE, detector.OVERLAP)) or [])
    records = [Record(tmp_path / "a.jpg", 10, 10, [])]
    app_tiling = detector.TILE, detector.OVERLAP
    evaluate.predict(records, None, _StubModel(), None, 0.05, tile=640, overlap=64)
    assert seen == [(640, 64)]
    assert (detector.TILE, detector.OVERLAP) == app_tiling
    with pytest.raises(ValueError, match="overlap"):
        evaluate.predict(records, None, _StubModel(), None, 0.05, tile=640, overlap=640)
    assert (detector.TILE, detector.OVERLAP) == app_tiling
