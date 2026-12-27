"""Bounded-window image reads for Survey Signal's tiled detection and crop APIs."""
from __future__ import annotations

import math
import warnings
from contextlib import AbstractContextManager
from pathlib import Path

import numpy as np
from PIL import Image

from .georef import Lens

GEOTIFF_SUFFIXES = {".tif", ".tiff"}


def _bands_to_rgb8(data: np.ndarray) -> np.ndarray:
    """(bands, rows, cols) raster block -> (rows, cols, 3) uint8."""
    if data.shape[0] == 1:
        data = np.repeat(data, 3, axis=0)
    elif data.shape[0] == 2:
        data = np.concatenate((data, data[1:2]), axis=0)
    data = np.moveaxis(data, 0, -1)
    if data.dtype != np.uint8:
        max_value = np.iinfo(data.dtype).max if np.issubdtype(data.dtype, np.integer) else 1.0
        data = np.clip(data.astype(np.float32) * (255 / max_value), 0, 255).astype(np.uint8)
    return data


class TileReader(AbstractContextManager):
    """Read RGB regions without materializing an entire orthomosaic."""

    width: int
    height: int

    def read_rgb(self, x: int, y: int, width: int, height: int) -> np.ndarray:
        raise NotImplementedError

    def has_data(self, x: int, y: int, width: int, height: int) -> bool:
        """False only when the region is known to hold no image data (e.g. ortho margins)."""
        return True

    def close(self) -> None:
        raise NotImplementedError

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


class PillowTileReader(TileReader):
    def __init__(self, image_path: str):
        # Treat Pillow's decompression warning as an error. Very large imagery
        # must be supplied as a GeoTIFF so rasterio can perform bounded reads.
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            self._image = Image.open(image_path)
        self.width, self.height = self._image.size

    def read_rgb(self, x: int, y: int, width: int, height: int) -> np.ndarray:
        box = (x, y, min(self.width, x + width), min(self.height, y + height))
        return np.asarray(self._image.crop(box).convert("RGB"))

    def close(self) -> None:
        self._image.close()


class GeoTiffTileReader(TileReader):
    def __init__(self, image_path: str):
        try:
            import rasterio
        except ImportError as exc:
            raise RuntimeError(
                "GeoTIFF support requires the optional dependency: pip install -e '.[geotiff]'"
            ) from exc
        self._rasterio = rasterio
        self._source = rasterio.open(image_path)
        self.width, self.height = self._source.width, self._source.height
        if self._source.count < 1:
            self.close()
            raise ValueError("GeoTIFF has no raster bands")

    def read_rgb(self, x: int, y: int, width: int, height: int) -> np.ndarray:
        window = self._rasterio.windows.Window(x, y, width, height)
        indexes = list(range(1, min(self._source.count, 3) + 1))
        data = self._source.read(indexes=indexes, window=window, boundless=False)
        return _bands_to_rgb8(data)

    def has_data(self, x: int, y: int, width: int, height: int) -> bool:
        # The dataset mask is 0 where the raster has no data (nodata value or alpha 0).
        window = self._rasterio.windows.Window(x, y, width, height)
        return bool(self._source.dataset_mask(window=window).any())

    def close(self) -> None:
        self._source.close()


def open_tile_reader(image_path: str) -> TileReader:
    if Path(image_path).suffix.lower() in GEOTIFF_SUFFIXES:
        return GeoTiffTileReader(image_path)
    return PillowTileReader(image_path)


def _perspective(corners: list[tuple[float, float]],
                 sources: list[tuple[float, float]]) -> list[float]:
    """Pillow PERSPECTIVE coefficients that take four output points to four source points."""
    rows, values = [], []
    for (x, y), (u, v) in zip(corners, sources, strict=True):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        values += [u, v]
    return np.linalg.solve(np.array(rows, dtype=float), np.array(values, dtype=float)).tolist()


def _draw_without_lens_bend(photo: Image.Image, size: tuple[int, int],
                            corners: list[tuple[float, float]], lens: dict) -> Image.Image:
    """Lay an RGBA photo on the ground with its corners at these points and its lens bend undone.

    A bent photo has curved edges on the ground, so each output pixel is looked up on its own.
    """
    lens = dict(lens)
    w, h = lens.pop("width_px"), lens.pop("height_px")
    lens = Lens(**lens)
    frame = [lens.straighten(*p, w, h) for p in ((0, 0), (w, 0), (w, h), (0, h))]
    a, b, c, d, e, f, g, k = _perspective(corners, frame)
    # Beyond the photo's own corners the lens model means nothing and can fold back into it.
    reach = 1.001 * max(math.hypot(*p) for p in frame)
    source = np.asarray(photo, dtype=np.float32)
    rows, cols = source.shape[:2]
    out = np.zeros((size[1], size[0], 4), dtype=np.uint8)
    x = np.arange(size[0]) + 0.5
    for row in range(size[1]):
        y = row + 0.5
        depth = g * x + k * y + 1
        # Photo corners have a positive depth; ground behind the camera has none.
        ahead = np.where(depth > 1e-9, depth, np.nan)
        across, down = (a * x + b * y + c) / ahead, (d * x + e * y + f) / ahead
        near = np.nan_to_num(np.hypot(across, down), nan=np.inf) <= reach
        bent_x, bent_y = lens.bend(across[near], down[near])
        u = (bent_x * lens.fx + w / 2 + lens.cx) * cols / w
        v = (bent_y * lens.fy + h / 2 + lens.cy) * rows / h
        inside = (u >= 0) & (u <= cols) & (v >= 0) & (v <= rows)
        u = np.clip(u[inside] - 0.5, 0, cols - 1)
        v = np.clip(v[inside] - 0.5, 0, rows - 1)
        left, top = u.astype(int), v.astype(int)
        right, bottom = np.minimum(left + 1, cols - 1), np.minimum(top + 1, rows - 1)
        du, dv = (u - left)[:, None], (v - top)[:, None]
        colour = ((source[top, left] * (1 - du) + source[top, right] * du) * (1 - dv)
                  + (source[bottom, left] * (1 - du) + source[bottom, right] * du) * dv)
        out[row, np.flatnonzero(near)[inside]] = np.rint(colour)
    return Image.fromarray(out)


def render_preview(image_path: str, max_px: int = 2048, rotate_cw_deg: float = 0.0,
                   outline: dict | None = None) -> Image.Image:
    """Downsampled RGBA overview of an image, for use as the review map's backdrop.

    GeoTIFFs are read decimated, so a multi-hundred-megapixel orthomosaic never
    has to fit in memory; areas outside the raster's valid mask are transparent.
    ``outline`` (``ImageGeo.outline``) lays a camera frame on the ground with north up, so it
    lines up with its markers. ``rotate_cw_deg`` only turns it, as sessions from before
    tilt was allowed for need.
    """
    if Path(image_path).suffix.lower() in GEOTIFF_SUFFIXES:
        try:
            import rasterio
        except ImportError as exc:
            raise RuntimeError(
                "GeoTIFF support requires the optional dependency: pip install -e '.[geotiff]'"
            ) from exc
        with rasterio.open(image_path) as src:
            scale = min(1.0, max_px / max(src.width, src.height))
            rows, cols = max(1, round(src.height * scale)), max(1, round(src.width * scale))
            indexes = list(range(1, min(src.count, 3) + 1))
            rgb = _bands_to_rgb8(src.read(indexes=indexes, out_shape=(len(indexes), rows, cols)))
            alpha = src.dataset_mask(out_shape=(rows, cols))
        preview = Image.fromarray(np.dstack((rgb, alpha)))
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(image_path) as image:
                image.thumbnail((max_px, max_px))
                preview = image.convert("RGBA")
    if outline:
        wide, high = outline["size_px"]
        scale = min(1.0, max_px / max(wide, high))
        size = (max(1, round(wide * scale)), max(1, round(high * scale)))
        corners = [(x * size[0], y * size[1]) for x, y in outline["corners"]]
        if outline.get("lens"):
            return _draw_without_lens_bend(preview, size, corners, outline["lens"])
        w, h = preview.size
        return preview.transform(size, Image.Transform.PERSPECTIVE,
                                 _perspective(corners, [(0, 0), (w, 0), (w, h), (0, h)]),
                                 resample=Image.Resampling.BICUBIC)
    if rotate_cw_deg % 360:
        # Pillow rotates counter-clockwise; the expanded corners stay transparent.
        preview = preview.rotate(-rotate_cw_deg, resample=Image.Resampling.BICUBIC, expand=True)
    return preview
