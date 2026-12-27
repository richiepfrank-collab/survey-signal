# v0.1.1 (draft, not published)

Marker positions from drone photos are now right on the cameras tested. In v0.1.0 they could be badly wrong, sometimes
with no warning. **If you used v0.1.0 with single photos, process those photos again.** GeoTIFF maps were not affected.

**Survey-assist only.** Survey Signal flags possible surface objects for a person to review. It never declares land safe,
and a missing marker means nothing.

## Fixed

- **Mirrored markers.** Some mapping flights report the camera as rolled by 180°. Markers landed on the opposite side of
  the photo, with no warning.
- **Tilted cameras.** A camera up to 10° off straight down was treated as level, with no warning. Markers and the photo
  drawn on the map now allow for the tilt.
- **Autel photos.** Their height and direction are now read. Before, positions were flagged but far off.
- **Height above take-off** is no longer trusted as height above the ground.
- **Cropped, resized or zoomed photos** are flagged when their camera data shows it.
- GeoTIFFs whose coordinates do not fit their coordinate system are flagged.

## Accuracy on surveyed points

ACCURACY_TABLE

## New

- **"Only 4–80 cm" filter**, off by default. It hides pending candidates of the wrong size on the ground and always counts
  what it hides. Candidates of unknown size stay visible.
- **Optional second detector** (`MINEMARK_SECOND_MODEL`, off by default, experimental). Its weights are not included.
  Exports say what each detector found and on which photos each one ran.
- Candidates without a map position are listed in every export.

## What you need to do

- Set `MINEMARK_AGL_M` to the flight height above ground. Use `MINEMARK_LEVEL_GROUND=1` only if the whole area is level with
  the take-off point. Without either, photo positions are *unverified* and sizes unknown. Set it before uploading.
- Sessions from v0.1.0 open as before. Their photo positions are kept but marked *unverified*. To correct them, process the
  photos again in a new session.

## Known limits

- The detector is still a generic one, not trained on mines. In one real 12 m drone survey image it found 87 of 131 items
  but only 2 of 18 PFM-1 "butterfly" mines (`models/README.md`).
- One height is used for the whole photo, so slopes shift markers and change sizes.
- 16:9 photos from a Phantom 4 Pro come out about 5% too large.
