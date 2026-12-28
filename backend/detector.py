"""Tiled, local-only RT-DETR inference for Survey Signal."""
from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .imageio import open_tile_reader

TILE = 1024
OVERLAP = 128


def _cutoff(name: str) -> float | None:
    """A confidence cut-off from the environment, or None when it is not set.

    A value such as 20 (for 0.20) would leave a detector finding nothing without a
    word, so anything outside 0 to 1 stops the app.
    """
    if not (text := os.environ.get(name, "").strip()):
        return None
    try:
        value = float(text)
    except ValueError:
        value = -1.0
    if not 0 <= value < 1:
        raise RuntimeError(f"{name} must be a number from 0 up to, not including, 1, for example "
                           f"0.15; got {text!r}.")
    return value


DEFAULT_CONF = 0.15 if (_conf := _cutoff("MINEMARK_CONF")) is None else _conf
MODEL_PATH = os.environ.get("MINEMARK_MODEL")
# Optional experimental detector that runs beside the main one and never replaces it.
SECOND_MODEL_PATH = os.environ.get("MINEMARK_SECOND_MODEL") or None
# The second detector's own cut-off; None means the same as the main detector's.
SECOND_CONF = _cutoff("MINEMARK_SECOND_CONF")

# Which detector proposed a candidate; stored in ``Detection.extra["found_by"]``.
MAIN, SECOND = "main", "second"

_model = None
_second_model = None
_loaded_identities: dict[str, dict] = {}  # fixed when the weights are loaded

# Hugging Face weight files, in the order Transformers prefers them.
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def _identify(path: str | None) -> dict:
    """Path and weights SHA-256 of a model directory, so every survey names its models.

    The hash matches the ``model_sha256`` recorded by ``scripts/train.py`` and in
    ``models/README.md``. It is kept once the model is loaded and read afresh until
    then, so weights still being copied are never recorded under a wrong hash.
    ``None`` means no weights file was found.
    """
    if path in _loaded_identities:
        return _loaded_identities[path]
    weights = next((Path(path) / name for name in WEIGHT_FILES
                    if path and (Path(path) / name).is_file()), None)
    digest = None
    if weights is not None:
        h = hashlib.sha256()
        with weights.open("rb") as handle:
            while chunk := handle.read(1 << 20):
                h.update(chunk)
        digest = h.hexdigest()
    return {"path": path, "weights_file": weights.name if weights else None, "sha256": digest}


def model_identity() -> dict:
    """Identity of the main detector."""
    return _identify(MODEL_PATH)


def second_model_identity() -> dict | None:
    """Identity of the experimental second detector, or None when it is off."""
    return _identify(SECOND_MODEL_PATH) if SECOND_MODEL_PATH else None


def _load(path: str):
    if not Path(path).is_dir():
        raise RuntimeError(f"Configured model does not exist: {path}")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from transformers import AutoConfig, RTDetrForObjectDetection, RTDetrImageProcessor

    identity = _identify(path)
    try:
        processor = RTDetrImageProcessor.from_pretrained(path, local_files_only=True)
        kind = AutoConfig.from_pretrained(path, local_files_only=True).model_type
        if kind != "rt_detr":
            raise ValueError(f"expected an RT-DETR model, found {kind}")
        model, info = RTDetrForObjectDetection.from_pretrained(
            path, local_files_only=True, output_loading_info=True)
        # Transformers only warns here and fills the gaps with random values.
        if gaps := sorted(info["missing_keys"]) + [str(k) for k in info["mismatched_keys"]]:
            raise ValueError(f"{len(gaps)} weights are missing or do not fit, first: {gaps[0]}")
    except Exception as exc:  # incomplete or damaged files raise many different types
        raise RuntimeError(f"Configured model could not be loaded: {path}: {exc}") from exc
    model.eval()
    _loaded_identities[path] = identity
    return processor, model, torch


def get_model():
    """Load an explicitly staged model without allowing network resolution."""
    global _model
    if _model is None:
        if not MODEL_PATH:
            raise RuntimeError(
                "No local detector is configured. Set MINEMARK_MODEL to an approved local model directory."
            )
        _model = _load(MODEL_PATH)
    return _model


def get_second_model():
    """Load the second detector, or return None when it is off.

    A configured second model that cannot be loaded is an error, never a silent
    fall-back to one detector: the analyst would believe both had looked.
    """
    global _second_model
    if not SECOND_MODEL_PATH:
        return None
    if _second_model is None:
        if MODEL_PATH and Path(SECOND_MODEL_PATH).resolve() == Path(MODEL_PATH).resolve():
            raise RuntimeError("MINEMARK_SECOND_MODEL is the same model as MINEMARK_MODEL.")
        _second_model = _load(SECOND_MODEL_PATH)
    return _second_model


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    label: str
    id: str = ""
    status: str = "pending"
    lon: float | None = None
    lat: float | None = None
    extra: dict = field(default_factory=dict)

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2


def _iou(a: Detection, b: Detection) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a.x2 - a.x1) * (a.y2 - a.y1)
    area_b = (b.x2 - b.x1) * (b.y2 - b.y1)
    return inter / (area_a + area_b - inter)


def _nms(dets: list[Detection], iou_thr: float = 0.5) -> list[Detection]:
    dets = sorted(dets, key=lambda d: d.conf, reverse=True)
    kept: list[Detection] = []
    for d in dets:
        if all(_iou(d, k) < iou_thr for k in kept):
            kept.append(d)
    return kept


def _merge(main: list[Detection], second: list[Detection],
           iou_thr: float = 0.5) -> list[Detection]:
    """Join two detectors' candidates, pairing boxes on the same place one to one.

    A pair becomes one candidate with the more confident box, and ``found_by`` lists
    what both said. Unpaired candidates all stay: neither detector can remove what
    the other found.
    """
    pairs = sorted(((iou, i, j) for i, a in enumerate(main) for j, b in enumerate(second)
                    if (iou := _iou(a, b)) >= iou_thr), reverse=True)
    paired_main, paired_second, out = set(), set(), []
    for _, i, j in pairs:
        if i in paired_main or j in paired_second:
            continue
        paired_main.add(i)
        paired_second.add(j)
        best, other = sorted((main[i], second[j]), key=lambda d: d.conf, reverse=True)
        best.extra["found_by"] = best.extra["found_by"] + other.extra["found_by"]
        out.append(best)
    out += [d for i, d in enumerate(main) if i not in paired_main]
    out += [d for j, d in enumerate(second) if j not in paired_second]
    return sorted(out, key=lambda d: d.conf, reverse=True)


Progress = Callable[[int, int, int], None]  # (tiles done, tiles total, tiles skipped)


def _detect_tile(tile, tx: int, ty: int, conf: float, name: str, processor, model,
                 torch) -> list[Detection]:
    """Run the model on one RGB tile; boxes come back in full-image pixel coordinates."""
    device = next(model.parameters()).device  # CPU when serving; a GPU during evaluation
    inputs = processor(images=tile, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
    target_sizes = torch.tensor([[tile.shape[0], tile.shape[1]]], device=device)
    result = processor.post_process_object_detection(
        outputs, target_sizes=target_sizes, threshold=conf
    )[0]
    dets = []
    for box, score, label_id in zip(result["boxes"], result["scores"], result["labels"],
                                    strict=True):
        x1, y1, x2, y2 = box.tolist()
        label, score = model.config.id2label[int(label_id)], float(score)
        dets.append(Detection(
            x1=x1 + tx, y1=y1 + ty, x2=x2 + tx, y2=y2 + ty, conf=score, label=label,
            extra={"found_by": [{"detector": name, "label": label, "conf": score}]}))
    return dets


def detect_image(image_path: str, conf: float = DEFAULT_CONF,
                 progress: Progress | None = None) -> list[Detection]:
    """Detect each bounded image tile and return full-image pixel coordinates.

    Tiles with no image data (orthomosaic margins) are skipped without running the
    model. ``progress`` is called after every tile, skipped ones included. When a
    second detector is configured, both run on every tile and a place found by both
    becomes one detection whose ``extra["found_by"]`` lists what each one said.
    ``conf`` is the main detector's cut-off, and the second one's too unless
    ``MINEMARK_SECOND_CONF`` gives it its own.
    """
    detectors = [(MAIN, conf, *get_model())]
    if second := get_second_model():
        detectors.append((SECOND, conf if SECOND_CONF is None else SECOND_CONF, *second))
    with open_tile_reader(image_path) as image:
        step = TILE - OVERLAP
        found: dict[str, list[Detection]] = {name: [] for name, *_ in detectors}
        xs = list(range(0, max(image.width - OVERLAP, 1), step)) or [0]
        ys = list(range(0, max(image.height - OVERLAP, 1), step)) or [0]
        tiles = [(tx, ty) for ty in ys for tx in xs]
        skipped = 0
        for done, (tx, ty) in enumerate(tiles, 1):
            if image.has_data(tx, ty, TILE, TILE):
                tile = image.read_rgb(tx, ty, TILE, TILE)
                if tile.size:
                    for name, cutoff, *loaded in detectors:
                        found[name] += _detect_tile(tile, tx, ty, cutoff, name, *loaded)
            else:
                skipped += 1
            if progress:
                progress(done, len(tiles), skipped)
    # Each detector's own duplicates go first, so adding the second changes nothing there.
    dets = _nms(found[MAIN])
    return _merge(dets, _nms(found[SECOND])) if SECOND in found else dets
