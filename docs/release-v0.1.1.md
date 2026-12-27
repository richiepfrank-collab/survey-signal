# v0.1.1 (draft, not published)

Marker positions from single drone photos are much better, and are flagged when they rest on a guess. In v0.1.0 they could
be tens of metres off, sometimes with no warning. They are still only good to metres: see the table.

**If you used v0.1.0 with single photos, process those photos again.** GeoTIFF maps were not affected.

**Survey-assist only.** Survey Signal flags possible surface objects for a person to review. It never declares land safe,
and a missing marker means nothing.

## Fixed

- **Mirrored markers.** Some mapping flights report the camera as rolled by 180°. Markers landed on the opposite side of
  the photo, with no warning.
- **Tilted cameras.** A camera up to 10° off straight down was treated as pointing straight down, with no warning.
  Markers and the photo drawn on the map now allow for the tilt.
- **Lens distortion.** Wide lenses bend the picture, which moved markers by up to about 15 m near the corners from 55 m up
  and made objects there look 16 to 22% too small. This is now corrected with the calibration DJI stores in the photo.
  Photos without one are flagged, and objects far from their centre get no size.
- **Autel photos.** Their height and direction are now read. Before, positions were flagged but far off.
- **Height above take-off** is no longer trusted as height above the ground.
- **Cropped, resized or zoomed photos** are flagged when their camera data shows it.
- GeoTIFFs whose coordinates do not fit their coordinate system are flagged.

## Accuracy on surveyed points

Typical (median) distance between a marker and its surveyed target:

| Photos | v0.1.0 | v0.1.1 | v0.1.1 with the exact height of each target |
| --- | --- | --- | --- |
| Zenmuse P1, camera reported as rolled 180° (27 views of 7 targets) | 33.5 m | 2.3 m | 2.2 m |
| Phantom 4 RTK, tilted 20° (254 views, mostly nearer targets) | 27.5 m | 5.5 m | 1.6 m |
| Phantom 4 RTK, straight down (1,597 views of 58 targets) | 6.8 m | 4.5 m, worst 25 m | 1.5 m, worst 5 m |
| Phantom 4, ordinary GPS, straight down (1,486 views of 58 targets) | 5.6 m | 4.4 m, worst 26 m | 2.7 m, worst 15 m |

- The site is an old quarry with 28 m of height difference, and level ground was confirmed although it is not level. That is
  the main cause of the 4.5 m. Without that setting, every one of these photos is marked *unverified*.
- On nearly level ground, Autel photos were 0.7 m off (35 targets) and DJI photos with ordinary GPS about 3 m (10 views).
  The Autel photos were used while making the fix.
- Lens distortion was found and fixed with the help of these same photos. The correction itself comes from the camera, not
  from the targets, and three Mavic 3E photos of another site also fit together better with it.
- With ordinary GPS, the lens correction helps towards the edges but not in the middle, where GPS drift matters more. With
  exact heights, typical errors on that flight got slightly worse: 2.4 to 2.7 m straight down, and about 1 m more when tilted.
- The tilted row covers mostly nearer targets. Counting every target in view, typical errors before the lens fix were about
  10 m at 20° and at least 25 m at 45°. Photos tilted by more than 10° always stay *unverified*.

## New

- **"Only 4–80 cm" filter**, off by default. It hides pending candidates of the wrong size on the ground and always counts
  what it hides. Candidates of unknown size stay visible.
- **Optional second detector** (`MINEMARK_SECOND_MODEL`, off by default, experimental). Its weights are not included.
  Exports say what each detector found and on which photos each one ran.

## What you need to do

- Set `MINEMARK_AGL_M` to the flight height above ground. Use `MINEMARK_LEVEL_GROUND=1` only if the whole area is level with
  the take-off point. Without either, photo positions are *unverified* and sizes unknown. Set it before uploading.
- Sessions from v0.1.0 open as before. Their photo positions are kept but marked *unverified*. To correct them, process the
  photos again in a new session.

## Known limits

- The detector is still a generic one, not trained on mines. In one real 12 m drone survey image it found 87 of 131 items
  but only 2 of 18 PFM-1 "butterfly" mines (`models/README.md`).
- One height is used for the whole photo, so slopes shift markers and change sizes.
- Many cameras do not record their lens distortion: the Phantom 4 Pro, Zenmuse P1 and Autel photos we tested do not. Their
  photos are now always *unverified*. Trust the middle of each photo most.
- Sizes are estimates. In the outermost corners of a corrected photo none is given; just inside them an object can read up
  to about 20% too large.
- 16:9 photos from a Phantom 4 Pro come out about 5% too large.
