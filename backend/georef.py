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
* Lens bend: the calibration DJI stores for photos it has not corrected
  (``DewarpData`` with ``DewarpFlag`` 0), which also gives the field of view. A
  photo that does not say how its lens bends the picture is used as it is and
  flagged, and objects far from its centre get no size.

This is survey-assist accuracy (metres), NOT surveying-grade.
"""
from __future__ import annotations

import math
import os
import re
import struct
from dataclasses import asdict, dataclass, field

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
# How far the calibrated focal length may lie from the 35 mm-equivalent one. Cropping to another
# shape explains a few percent; more means the calibration is not for this photo.
LENS_FOCAL_TOLERANCE = 0.10
# With an unknown lens, sizes are given only this far out, as a share of the centre-to-corner
# distance. On a Phantom 4 RTK the bend makes them up to 10% too small there, and 22% in the corners.
UNKNOWN_LENS_SIZE_RADIUS = 0.5
# A real calibration's formula can stop just short of the photo's extreme corners. Points up to this
# share further out are put at the last place it reaches; a calibration that stops earlier is refused.
LENS_CORNER_GAP = 0.02
# Near the corners a lens can squeeze things far more outwards than sideways, and a box then says
# little about size. No size is given where one is under this share of the other. That leaves out 1
# to 3% of a Phantom 4 photo and almost nothing of a Mavic 3 one; elsewhere a disc reads under 20% too large.
LENS_SQUEEZE_LIMIT = 0.6
# From straight down; further out the ground point is meaningless. A Phantom 4 tilted 45 degrees
# sees 82 to 83 degrees in its top corners, and its photo should still be drawn.
MAX_VIEW_ANGLE_DEG = 85.0
_XMP_SCAN_BYTES = 1 << 20

QUALITY_GEOREFERENCED = "georeferenced"  # GeoTIFF affine transform
QUALITY_APPROXIMATE = "approximate"      # EXIF footprint, every input measured or confirmed
QUALITY_UNVERIFIED = "unverified"        # EXIF footprint, at least one input assumed

LENS_CALIBRATED = "xmp_dewarp_data"
LENS_ALREADY_CORRECTED = "corrected_in_camera"
LENS_UNKNOWN = "unknown"


@dataclass(frozen=True)
class Lens:
    """The calibration DJI stores in a photo: focal lengths and centre offset in pixels, and lens bend.

    Points are positions on a flat plane one unit in front of the camera. ``bend`` turns where
    a straight-line (pinhole) camera would see a point into where this lens puts it.
    """

    fx: float
    fy: float
    cx: float  # offset of the optical centre from the image centre
    cy: float
    k1: float
    k2: float
    p1: float
    p2: float
    k3: float

    def bend(self, x, y):
        """Works on numbers and on numpy arrays."""
        r2 = x * x + y * y
        radial = 1 + r2 * (self.k1 + r2 * (self.k2 + r2 * self.k3))
        return (x * radial + 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x * x),
                y * radial + self.p1 * (r2 + 2 * y * y) + 2 * self.p2 * x * y)

    def _slopes(self, x: float, y: float) -> tuple[float, float, float]:
        """d(bent x)/dx, d(bent x)/dy (the same as d(bent y)/dx), and d(bent y)/dy."""
        r2 = x * x + y * y
        radial = 1 + r2 * (self.k1 + r2 * (self.k2 + r2 * self.k3))
        change = 2 * (self.k1 + r2 * (2 * self.k2 + r2 * 3 * self.k3))
        return (radial + x * x * change + 2 * self.p1 * y + 6 * self.p2 * x,
                x * y * change + 2 * self.p1 * x + 2 * self.p2 * y,
                radial + y * y * change + 6 * self.p1 * y + 2 * self.p2 * x)

    def unbend(self, x_bent: float, y_bent: float) -> tuple[float, float] | None:
        """The inverse of ``bend`` by Newton's method; None where the lens model has none."""
        x, y = x_bent, y_bent
        for _ in range(50):
            seen_x, seen_y = self.bend(x, y)
            off_x, off_y = x_bent - seen_x, y_bent - seen_y
            if math.hypot(off_x, off_y) < 1e-10:
                return x, y
            a, b, d = self._slopes(x, y)
            det = a * d - b * b
            if det <= 0:
                return None
            x, y = x + (d * off_x - b * off_y) / det, y + (a * off_y - b * off_x) / det
        return None

    def _plane(self, px: float, py: float, width: int, height: int) -> tuple[float, float]:
        return ((px - width / 2 - self.cx) / self.fx, (py - height / 2 - self.cy) / self.fy)

    def keeps_shape(self, px: float, py: float, width: int, height: int) -> bool:
        """Whether the lens leaves shapes at this pixel intact enough to measure a size."""
        point = self.unbend(*self._plane(px, py, width, height))
        if point is None:
            return False
        a, b, d = self._slopes(*point)
        mean, spread = (a + d) / 2, math.hypot((a - d) / 2, b)
        return mean - spread >= LENS_SQUEEZE_LIMIT * (mean + spread)

    def straighten(self, px: float, py: float, width: int, height: int
                   ) -> tuple[float, float] | None:
        """A pixel's point on the plane one unit in front of the camera, lens bend removed.

        Just beyond the formula's reach (``LENS_CORNER_GAP``) it is the last point reached.
        """
        x, y = self._plane(px, py, width, height)
        found = self.unbend(x, y)
        if found is None:
            reached, missed = 1 - LENS_CORNER_GAP, 1.0
            found = self.unbend(x * reached, y * reached)
            for _ in range(20 if found else 0):
                middle = (reached + missed) / 2
                nearer = self.unbend(x * middle, y * middle)
                if nearer:
                    found, reached = nearer, middle
                else:
                    missed = middle
        return found

    def fits(self, width: int, height: int) -> bool:
        """Whether each point of the photo has a single straightened position, corner gaps aside."""
        steps = [i / 8 for i in range(9)]
        for s in steps:
            for px, py in ((s * width, 0), (s * width, height), (0, s * height),
                           (width, s * height)):
                edge = self.straighten(px, py, width, height)
                if edge is None:
                    return False
                for t in steps:
                    a, b, d = self._slopes(edge[0] * t, edge[1] * t)
                    if a * d - b * b <= 0 or a + d <= 0:
                        return False
        return True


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
    lens: Lens | None = None  # to undo the lens bend; None when there is nothing to undo or to use
    lens_source: str = "unspecified"

    @property
    def quality(self) -> str:
        return QUALITY_UNVERIFIED if self.warnings else QUALITY_APPROXIMATE

    def _ground_offset_m(self, px: float, py: float) -> tuple[float, float] | None:
        """(right, forward) metres from below the camera to a pixel's point on flat ground.

        None when the pixel looks at or near the horizon, where there is no usable point.
        """
        if self.lens:
            straight = self.lens.straighten(px, py, self.width_px, self.height_px)
            if straight is None:
                return None
            x, y = (v * self.altitude_m for v in straight)
        else:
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
        """Longer side of a box on the ground, or None when the scale was assumed.

        Also None far from the centre of a photo whose lens bend is unknown, and in the outermost
        corners where a known bend distorts shapes too much.
        """
        if not self.scale_measured:
            return None
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        out = math.hypot(cx - self.width_px / 2, cy - self.height_px / 2)
        if self.lens_source == LENS_UNKNOWN and (
                out > UNKNOWN_LENS_SIZE_RADIUS * math.hypot(self.width_px, self.height_px) / 2):
            return None
        points = ((x1, cy), (x2, cy), (cx, y1), (cx, y2))
        if self.lens and not all(self.lens.keeps_shape(*p, self.width_px, self.height_px)
                                 for p in points):
            return None
        ends = [self._ground_offset_m(*p) for p in points]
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
        ``lens``, when the lens bend is known, is what drawing the photo without it needs.
        """
        bounds = footprint_bounds(self)
        if bounds is None:
            return None
        (south, west), (north, east) = bounds
        w, h = self.width_px, self.height_px
        corners = [self.pixel_to_lonlat(*p) for p in ((0, 0), (w, 0), (w, h), (0, h))]
        per_degree = EARTH_RADIUS_M * math.pi / 180 / self.gsd_m
        outline = {"corners": [[(lon - west) / (east - west), (north - lat) / (north - south)]
                               for lon, lat in corners],
                   "size_px": [(east - west) * per_degree * math.cos(math.radians(self.lat)),
                               (north - south) * per_degree]}
        if self.lens:
            outline["lens"] = {**asdict(self.lens), "width_px": w, "height_px": h}
        return outline

    def describe(self) -> dict:
        return {
            "method": "exif_footprint", "quality": self.quality,
            "altitude_agl_m": round(self.altitude_m, 2), "altitude_source": self.altitude_source,
            "yaw_deg": round(self.yaw_deg, 2), "yaw_source": self.yaw_source,
            "pitch_deg": round(self.pitch_deg, 2), "roll_deg": round(self.roll_deg, 2),
            "outline": self.outline(),
            "gsd_m": self.gsd_m, "gsd_source": self.gsd_source, "lens_source": self.lens_source,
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
    """[[south, west], [north, east]] box enclosing the image's corners and edge midpoints.

    None when one of them looks near the horizon, so the photo has no usable outline.
    """
    corners = [geo.pixel_to_lonlat(x, y) for x in (0, geo.width_px / 2, geo.width_px)
               for y in (0, geo.height_px / 2, geo.height_px)]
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


def _read_xmp_numbers(head: bytes) -> dict[str, float]:
    """Pull the flight-geometry values out of a JPEG's XMP packet, if any.

    DJI writes them as ``drone-dji:...``; Autel writes the same names as ``drone:...``.
    """
    found: dict[str, float] = {}
    for key in ("RelativeAltitude", "GimbalYawDegree", "GimbalPitchDegree", "GimbalRollDegree",
                "FlightYawDegree", "DewarpFlag"):
        # Values appear as attributes (key="+12.3") or as elements (<key>+12.3</key>).
        pattern = rb"\bdrone(?:-dji)?:" + key.encode() + rb"\s*(?:=\s*\"|>)\s*([+-]?\d+(?:\.\d+)?)"
        match = re.search(pattern, head)
        if match:
            found[key] = float(match.group(1))
    return found


def _read_lens(head: bytes, width: int, height: int, focal_px: float) -> Lens | None:
    """The lens calibration in a JPEG's XMP packet, if it can be used for this photo.

    DJI writes "date;fx,fy,cx,cy,k1,k2,p1,p2,k3". Autel writes the same tag full of zeros.
    ``focal_px`` is the focal length the EXIF data gives, as a check that they belong together.
    """
    match = re.search(rb"\bdrone(?:-dji)?:DewarpData\s*(?:=\s*\"|>)([^\"<]*)", head)
    if not match:
        return None
    try:
        values = [float(v) for v in match.group(1).split(b";")[-1].split(b",")]
    except ValueError:
        return None
    if len(values) != 9 or not all(map(math.isfinite, values)):
        return None
    lens = Lens(*values)
    if any(abs(f / focal_px - 1) > LENS_FOCAL_TOLERANCE for f in (lens.fx, lens.fy)):
        return None
    return lens if lens.fits(width, height) else None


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
    with open(image_path, "rb") as handle:
        head = handle.read(_XMP_SCAN_BYTES)
    xmp = _read_xmp_numbers(head)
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

    # --- lens bend -----------------------------------------------------------
    lens = None
    if xmp.get("DewarpFlag") == 1:
        lens_source = LENS_ALREADY_CORRECTED
    else:
        if xmp.get("DewarpFlag") == 0 and focal_35 and not altered:
            lens = _read_lens(head, w, h, alt / gsd)
        lens_source = LENS_CALIBRATED if lens else LENS_UNKNOWN
    if lens:
        gsd = alt / math.sqrt(lens.fx * lens.fy)
        gsd_source = "xmp_dewarp_data"
    elif lens_source == LENS_UNKNOWN:
        warnings.append(
            "The photo has no lens calibration that can be used, so the way its lens bends the "
            "picture was not corrected: markers towards the corners may be off by a third of the "
            "flight height, and by much more in a tilted photo. Objects far from the centre get no "
            "size."
        )

    return ImageGeo(lat=lat, lon=lon, altitude_m=alt, width_px=w, height_px=h, gsd_m=gsd,
                    yaw_deg=yaw, pitch_deg=-90.0 if pitch is None else pitch,
                    roll_deg=roll, altitude_source=alt_source, yaw_source=yaw_source,
                    gsd_source=gsd_source, warnings=warnings, lens=lens, lens_source=lens_source,
                    scale_measured=bool(focal_35) and nadir and not altered and alt_source in (
                        "operator_override", "xmp_relative_altitude_level_ground_confirmed"))
