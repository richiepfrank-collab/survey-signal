"""Pixel -> WGS84 georeferencing.

GeoTIFF path (optional extra): rasterio affine transform, exact per-pixel CRS.

EXIF path: GPS-tagged JPEGs looking down. The ground footprint is derived from
the camera's GPS fix, the height above ground, the lens field of view, and the
camera's heading and tilt, over flat ground. Each input is taken from the most
trustworthy source present and the source is recorded, because a wrong
assumption here moves markers:

* Height above ground: ``MINEMARK_AGL_M`` operator override, then the XMP
  ``RelativeAltitude``. That is height above the take-off point, so it is flagged
  unless the operator states that the ground is level (``MINEMARK_LEVEL_GROUND=1``).
  EXIF ``GPSAltitude`` is height above sea level; it is a last resort and flagged.
* Heading: XMP gimbal/flight yaw, then EXIF ``GPSImgDirection``. Without one
  the image is assumed north-up and flagged.
* Tilt: XMP gimbal pitch. Without it the camera is assumed to point straight
  down and flagged. Large tilts are allowed for, but flagged.
* Field of view: EXIF 35 mm-equivalent focal length, else focal length with an
  assumed sensor width (flagged).

This is survey-assist accuracy (metres), NOT surveying-grade.
"""
from __future__ import annotations

import math
import os
import re
import struct
from dataclasses import dataclass, field

import piexif
from PIL import Image

EARTH_RADIUS_M = 6_378_137.0
FULL_FRAME_DIAGONAL_MM = 43.2666  # 36 x 24 mm reference frame

# Fallbacks, used only when the image carries no better information.
DEFAULT_SENSOR_WIDTH_MM = 13.2  # 1" sensor (Mavic 3E / Phantom 4 Pro class)
DEFAULT_FOCAL_MM = 8.8
DEFAULT_ALTITUDE_M = 60.0

NADIR_PITCH_TOLERANCE_DEG = 10.0
ROLL_TOLERANCE_DEG = 3.0
MAX_VIEW_ANGLE_DEG = 80.0  # from straight down; further out the ground point is meaningless
_XMP_SCAN_BYTES = 1 << 20

QUALITY_GEOREFERENCED = "georeferenced"  # GeoTIFF affine transform
QUALITY_APPROXIMATE = "approximate"      # EXIF footprint, every input measured or confirmed
QUALITY_UNVERIFIED = "unverified"        # EXIF footprint, at least one input assumed


@dataclass
class ImageGeo:
    lat: float
    lon: float
    altitude_m: float  # height above ground used for the footprint
    width_px: int
    height_px: int
    gsd_m: float  # ground sample distance, meters/pixel, for a camera pointing straight down
    yaw_deg: float = 0.0  # compass heading of the image's top edge, clockwise from north
    pitch_deg: float = -90.0  # -90 is straight down; above that the view leans towards yaw_deg
    roll_deg: float = 0.0  # turn of the camera about its line of sight
    altitude_source: str = "unspecified"
    yaw_source: str = "unspecified"
    gsd_source: str = "unspecified"
    warnings: list[str] = field(default_factory=list)
    scale_measured: bool = False  # height and lens known, and camera known to point down

    @property
    def quality(self) -> str:
        return QUALITY_UNVERIFIED if self.warnings else QUALITY_APPROXIMATE

    def _ground_offset_m(self, px: float, py: float) -> tuple[float, float] | None:
        """(right, forward) metres from below the camera to a pixel's point on flat ground.

        None when the pixel looks at or near the horizon, where there is no usable point.
        """
        x, y = (px - self.width_px / 2) * self.gsd_m, (py - self.height_px / 2) * self.gsd_m
        roll = math.radians(self.roll_deg)
        right = x * math.cos(roll) - y * math.sin(roll)
        up = -(x * math.sin(roll) + y * math.cos(roll))  # image y grows downward
        tilt = math.radians(self.pitch_deg + 90)
        ahead = up * math.cos(tilt) + self.altitude_m * math.sin(tilt)
        down = self.altitude_m * math.cos(tilt) - up * math.sin(tilt)
        if math.degrees(math.atan2(math.hypot(right, ahead), down)) > MAX_VIEW_ANGLE_DEG:
            return None
        return right * self.altitude_m / down, ahead * self.altitude_m / down

    def size_m(self, x1: float, y1: float, x2: float, y2: float) -> float | None:
        """Longer side of a box on the ground, or None when the scale was assumed."""
        if not self.scale_measured:
            return None
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        ends = [self._ground_offset_m(*p) for p in ((x1, cy), (x2, cy), (cx, y1), (cx, y2))]
        if None in ends:
            return None
        return max(math.dist(ends[0], ends[1]), math.dist(ends[2], ends[3]))

    def pixel_to_lonlat(self, px: float, py: float) -> tuple[float, float] | None:
        """Pixel -> WGS84 lon/lat on flat ground; None when it looks near the horizon."""
        offset = self._ground_offset_m(px, py)
        if offset is None:
            return None
        right_m, ahead_m = offset
        yaw = math.radians(self.yaw_deg)
        east_m = right_m * math.cos(yaw) + ahead_m * math.sin(yaw)
        north_m = -right_m * math.sin(yaw) + ahead_m * math.cos(yaw)
        dlat = north_m / EARTH_RADIUS_M * (180 / math.pi)
        dlon = east_m / (EARTH_RADIUS_M * math.cos(math.radians(self.lat))) * (180 / math.pi)
        return self.lon + dlon, self.lat + dlat

    def outline(self) -> dict | None:
        """Where the photo's corners fall in its north-up bounding box, to draw it on the map.

        ``corners`` are fractions of the box from its north-west corner, for the photo's
        top-left, top-right, bottom-right and bottom-left; ``size_px`` is the box in pixels.
        """
        bounds = footprint_bounds(self)
        if bounds is None:
            return None
        (south, west), (north, east) = bounds
        w, h = self.width_px, self.height_px
        corners = [self.pixel_to_lonlat(*p) for p in ((0, 0), (w, 0), (w, h), (0, h))]
        per_degree = EARTH_RADIUS_M * math.pi / 180 / self.gsd_m
        return {"corners": [[(lon - west) / (east - west), (north - lat) / (north - south)]
                            for lon, lat in corners],
                "size_px": [(east - west) * per_degree * math.cos(math.radians(self.lat)),
                            (north - south) * per_degree]}

    def describe(self) -> dict:
        return {
            "method": "exif_footprint", "quality": self.quality,
            "altitude_agl_m": round(self.altitude_m, 2), "altitude_source": self.altitude_source,
            "yaw_deg": round(self.yaw_deg, 2), "yaw_source": self.yaw_source,
            "pitch_deg": round(self.pitch_deg, 2), "roll_deg": round(self.roll_deg, 2),
            "outline": self.outline(),
            "gsd_m": self.gsd_m, "gsd_source": self.gsd_source,
            "scale_measured": self.scale_measured,
            "warnings": list(self.warnings),
        }


@dataclass
class GeoTiffGeo:
    """Exact pixel georeferencing supplied by a GeoTIFF affine transform."""

    transform: object
    to_wgs84: object
    width_px: int
    height_px: int
    gsd_m: float | None  # ground length of one pixel along a row; None if it makes no sense
    gsd_y_m: float | None  # and down a column; they differ when the CRS is in degrees
    lat: float | None = None
    lon: float | None = None
    yaw_deg: float = 0.0
    warnings: list[str] = field(default_factory=list)

    @property
    def quality(self) -> str:
        return QUALITY_UNVERIFIED if self.warnings else QUALITY_GEOREFERENCED

    def pixel_to_lonlat(self, px: float, py: float) -> tuple[float, float]:
        x, y = self.transform * (px, py)
        lon, lat = self.to_wgs84.transform(x, y)
        return lon, lat

    @property
    def scale_measured(self) -> bool:
        return self.gsd_m is not None

    def size_m(self, x1: float, y1: float, x2: float, y2: float) -> float | None:
        """Longer side of a box on the ground, or None when the file gives no usable scale."""
        if not self.scale_measured:
            return None
        return max((x2 - x1) * self.gsd_m, (y2 - y1) * self.gsd_y_m)

    def describe(self) -> dict:
        return {"method": "geotiff_transform", "quality": self.quality, "gsd_m": self.gsd_m,
                "gsd_y_m": self.gsd_y_m, "scale_measured": self.scale_measured,
                "warnings": list(self.warnings)}


def footprint_bounds(geo: ImageGeo | GeoTiffGeo) -> list[list[float]] | None:
    """[[south, west], [north, east]] box enclosing the image's four corners.

    None when a corner looks near the horizon, so the photo has no usable outline.
    """
    corners = [geo.pixel_to_lonlat(x, y) for x in (0, geo.width_px) for y in (0, geo.height_px)]
    if None in corners:
        return None
    lons, lats = [c[0] for c in corners], [c[1] for c in corners]
    return [[min(lats), min(lons)], [max(lats), max(lons)]]


def _dms_to_deg(dms, ref) -> float:
    deg = dms[0][0] / dms[0][1] + dms[1][0] / dms[1][1] / 60 + dms[2][0] / dms[2][1] / 3600
    return -deg if ref in (b"S", b"W", "S", "W") else deg


def _rational(value) -> float | None:
    if not value or not value[1]:
        return None
    return value[0] / value[1]


def _read_xmp_numbers(image_path: str) -> dict[str, float]:
    """Pull the flight-geometry values out of a JPEG's XMP packet, if any.

    DJI writes them as ``drone-dji:...``; Autel writes the same names as ``drone:...``.
    """
    with open(image_path, "rb") as handle:
        head = handle.read(_XMP_SCAN_BYTES)
    found: dict[str, float] = {}
    for key in ("RelativeAltitude", "GimbalYawDegree", "GimbalPitchDegree", "GimbalRollDegree",
                "FlightYawDegree"):
        # Values appear as attributes (key="+12.3") or as elements (<key>+12.3</key>).
        pattern = rb"\bdrone(?:-dji)?:" + key.encode() + rb"\s*(?:=\s*\"|>)\s*([+-]?\d+(?:\.\d+)?)"
        match = re.search(pattern, head)
        if match:
            found[key] = float(match.group(1))
    return found


def height_settings() -> dict[str, str]:
    """The operator's height settings now, as given; kept with each upload for its later job."""
    return {k: os.environ[k] for k in ("MINEMARK_AGL_M", "MINEMARK_LEVEL_GROUND")
            if os.environ.get(k)}


def _operator_agl_override(settings: dict[str, str]) -> float | None:
    raw = settings.get("MINEMARK_AGL_M")
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise RuntimeError(f"MINEMARK_AGL_M must be a number of metres, got {raw!r}") from exc
    if value <= 0:
        raise RuntimeError("MINEMARK_AGL_M must be greater than zero")
    return value


def _operator_level_ground(settings: dict[str, str]) -> bool:
    """Whether the operator states that the ground is level with the take-off point."""
    raw = settings.get("MINEMARK_LEVEL_GROUND", "")
    if raw not in ("", "0", "1"):
        raise RuntimeError(f"MINEMARK_LEVEL_GROUND must be 1 or 0, got {raw!r}")
    return raw == "1"


# Ground size of one pixel, in metres, that aerial imagery can have. Outside this the
# coordinates are wrong, not the camera: survey drones give millimetres to centimetres.
_PIXEL_RANGE_M = (1e-4, 10.0)


def _pixel_ground_size(transform, to_wgs84, width: int, height: int) -> tuple[float, float] | None:
    """Metres covered by one pixel along a row and down a column, at the image centre.

    Measured on the WGS84 ellipsoid, so it holds for any CRS: degrees, feet, or
    a projection such as Web Mercator whose own metres are stretched. None means the
    coordinates do not fit the CRS, as in a mislabelled export: they fall off the
    Earth, or give a pixel size no aerial image has.
    """
    from pyproj import Geod

    geod, px, py = Geod(ellps="WGS84"), width / 2, height / 2
    sizes = []
    # Span up to 100 px, within the image, so rounding does not matter.
    for dx, dy in ((min(50, px), 0), (0, min(50, py))):
        a = to_wgs84.transform(*(transform * (px - dx, py - dy)))
        b = to_wgs84.transform(*(transform * (px + dx, py + dy)))
        if not all(math.isfinite(v) for v in (*a, *b)) or max(abs(a[1]), abs(b[1])) > 90:
            return None
        sizes.append(geod.inv(*a, *b)[2] / (2 * max(dx, dy)))
    low, high = _PIXEL_RANGE_M
    return (sizes[0], sizes[1]) if all(low <= s <= high for s in sizes) else None


def _extract_geotiff_geo(image_path: str) -> GeoTiffGeo | None:
    """Read a georeferenced TIFF, returning None for ordinary TIFFs."""
    try:
        import rasterio
        from pyproj import Transformer
    except ImportError as exc:
        raise RuntimeError(
            "GeoTIFF support requires the optional dependency: pip install -e '.[geotiff]'"
        ) from exc

    with rasterio.open(image_path) as src:
        if src.crs is None or src.transform.is_identity:
            return None
        to_wgs84 = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
        center_x, center_y = src.transform * (src.width / 2, src.height / 2)
        lon, lat = to_wgs84.transform(center_x, center_y)
        size = _pixel_ground_size(src.transform, to_wgs84, src.width, src.height)
        warnings = []
        if size is None:
            warnings.append(
                "The file's coordinates do not fit its coordinate system, so positions and sizes "
                "cannot be trusted. Check how it was exported.")
        return GeoTiffGeo(src.transform, to_wgs84, src.width, src.height, *(size or (None, None)),
                          lat, lon, warnings=warnings)


def extract_geo(image_path: str,
                settings: dict[str, str] | None = None) -> ImageGeo | GeoTiffGeo | None:
    """Read EXIF GPS + camera geometry; return None if the image has no GPS.

    ``settings`` are the ``height_settings()`` that applied when the photo was uploaded.
    """
    settings = height_settings() if settings is None else settings
    if image_path.lower().endswith((".tif", ".tiff")):
        return _extract_geotiff_geo(image_path)

    with Image.open(image_path) as img:
        w, h = img.size
    try:
        exif = piexif.load(image_path)
    except (piexif.InvalidImageDataError, ValueError, KeyError, IndexError, struct.error, OSError):
        return None  # not a JPEG/TIFF, or unreadable EXIF: treat as an image with no GPS
    gps = exif.get("GPS") or {}
    if piexif.GPSIFD.GPSLatitude not in gps or piexif.GPSIFD.GPSLongitude not in gps:
        return None
    lat = _dms_to_deg(gps[piexif.GPSIFD.GPSLatitude], gps.get(piexif.GPSIFD.GPSLatitudeRef, b"N"))
    lon = _dms_to_deg(gps[piexif.GPSIFD.GPSLongitude], gps.get(piexif.GPSIFD.GPSLongitudeRef, b"E"))
    xmp = _read_xmp_numbers(image_path)
    warnings: list[str] = []

    # --- height above ground -------------------------------------------------
    override = _operator_agl_override(settings)
    gps_alt = _rational(gps.get(piexif.GPSIFD.GPSAltitude))
    if override is not None:
        alt, alt_source = override, "operator_override"
    elif xmp.get("RelativeAltitude", 0) > 0:
        alt, alt_source = xmp["RelativeAltitude"], "xmp_relative_altitude"
        if _operator_level_ground(settings):
            alt_source = "xmp_relative_altitude_level_ground_confirmed"
        else:
            warnings.append(
                "Height is measured from the take-off point, not from the ground in the photo. "
                "If the ground is higher or lower there, positions and sizes are wrong. Set "
                "MINEMARK_AGL_M to the height above ground, or MINEMARK_LEVEL_GROUND=1 if the "
                "whole area is level with the take-off point, then upload the photo again."
            )
    elif gps_alt is not None and gps_alt > 0:
        alt, alt_source = gps_alt, "exif_gps_altitude_above_sea_level"
        warnings.append(
            "Height above ground is unknown: EXIF GPS altitude is measured from sea level, so "
            "marker offsets from the image centre are unreliable. Set MINEMARK_AGL_M to the "
            "flight height above ground, then upload the photo again."
        )
    else:
        alt, alt_source = DEFAULT_ALTITUDE_M, "assumed_default"
        warnings.append(
            f"No altitude in the image: assumed {DEFAULT_ALTITUDE_M:.0f} m above ground. "
            "Set MINEMARK_AGL_M to the flight height above ground, then upload the photo again."
        )

    # --- heading of the image's top edge -------------------------------------
    img_direction = _rational(gps.get(piexif.GPSIFD.GPSImgDirection))
    if "GimbalYawDegree" in xmp:
        yaw, yaw_source = xmp["GimbalYawDegree"], "xmp_gimbal_yaw"
    elif "FlightYawDegree" in xmp:
        yaw, yaw_source = xmp["FlightYawDegree"], "xmp_flight_yaw"
    elif img_direction is not None:
        yaw, yaw_source = img_direction, "exif_gps_img_direction"
    else:
        yaw, yaw_source = 0.0, "assumed_north_up"
        warnings.append(
            "Camera heading is unknown: the image is assumed north-up, so markers may be "
            "rotated about the image centre."
        )

    # --- tilt ----------------------------------------------------------------
    pitch, roll = xmp.get("GimbalPitchDegree"), xmp.get("GimbalRollDegree", 0.0)
    if yaw_source == "xmp_gimbal_yaw" and abs(roll) > 90:
        # Mapping flights can report the gimbal as rolled half a turn, with its yaw reversed.
        # Write the same direction without the half turn: the top edge faces the other way.
        yaw = (yaw + 360) % 360 - 180
        pitch = None if pitch is None else -180 - pitch
        roll -= math.copysign(180, roll)
    if abs(roll) > ROLL_TOLERANCE_DEG:
        warnings.append(
            f"Camera was rolled ({xmp['GimbalRollDegree']:.0f}°) in a way that has not been checked "
            "on real photos: markers may be rotated about the image centre."
        )
    if yaw_source != "xmp_gimbal_yaw":
        roll = 0.0  # it belongs with the gimbal's own yaw
    tilt = None if pitch is None else abs(pitch + 90)
    if tilt is None:
        warnings.append(
            "Camera tilt is unknown: it is assumed to point straight down, so markers may be "
            "shifted."
        )
    elif tilt > NADIR_PITCH_TOLERANCE_DEG:
        warnings.append(
            f"Camera was not pointing straight down (tilted {tilt:.0f}°): positions allow for the "
            "tilt, but errors in height or slope move them much further."
        )
    nadir = tilt is not None and tilt <= NADIR_PITCH_TOLERANCE_DEG

    # --- ground sample distance ----------------------------------------------
    exif_ifd = exif.get("Exif") or {}
    taken = tuple(exif_ifd.get(tag) for tag in (piexif.ExifIFD.PixelXDimension,
                                                piexif.ExifIFD.PixelYDimension))
    zoom = _rational(exif_ifd.get(piexif.ExifIFD.DigitalZoomRatio)) or 1.0
    altered = (all(taken) and taken != (w, h)) or zoom > 1
    if altered:
        warnings.append(
            "The photo was cropped, resized, turned or digitally zoomed, so its camera data may no "
            "longer fit it: positions and sizes may be wrong. Use the original photo."
        )
    focal_35 = exif_ifd.get(piexif.ExifIFD.FocalLengthIn35mmFilm)
    focal_mm = _rational(exif_ifd.get(piexif.ExifIFD.FocalLength))
    if focal_35:
        # 35 mm equivalence is defined on the frame diagonal, so no sensor size is needed.
        gsd = alt * FULL_FRAME_DIAGONAL_MM / (focal_35 * math.hypot(w, h))
        gsd_source = "exif_35mm_equivalent_focal_length"
    else:
        gsd = DEFAULT_SENSOR_WIDTH_MM * alt / ((focal_mm or DEFAULT_FOCAL_MM) * w)
        gsd_source = "assumed_sensor_width"
        warnings.append(
            f"Lens field of view is partly assumed (sensor width {DEFAULT_SENSOR_WIDTH_MM} mm"
            + ("" if focal_mm else f", focal length {DEFAULT_FOCAL_MM} mm")
            + "): marker offsets scale with this assumption."
        )

    return ImageGeo(lat=lat, lon=lon, altitude_m=alt, width_px=w, height_px=h, gsd_m=gsd,
                    yaw_deg=yaw, pitch_deg=-90.0 if pitch is None else pitch,
                    roll_deg=roll, altitude_source=alt_source, yaw_source=yaw_source,
                    gsd_source=gsd_source, warnings=warnings,
                    scale_measured=bool(focal_35) and nadir and not altered and alt_source in (
                        "operator_override", "xmp_relative_altitude_level_ground_confirmed"))
