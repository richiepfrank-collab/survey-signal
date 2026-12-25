# DRC seeded-field demo asset provenance

## Local asset

| Field | Value |
|---|---|
| Dataset | Demining Research Community Seeded Field Multimodal Landmine Detection Dataset, v2 |
| Dataset DOI | [10.5281/zenodo.19100554](https://doi.org/10.5281/zenodo.19100554) |
| License | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Downloaded | 2026-07-18 |
| File | `3-1_Field1_RGB_PreBurial_ortho_georeferenced_transparent.tif` |
| SHA-256 | `9deb1da62bd68df49c81fe125bf6b89eb6a936e051a71966dfcd90be7c2df14a` |
| Collection | DRC / Baur & Steinberg, Site 1, June 12–16 2023; Autel EVO II Dual RGB, 12 m AGL, pre-burial |
| Raster | GeoTIFF, 13,717 × 22,790 px, 4 `uint8` bands, EPSG:4326 |

The local binary is intentionally stored under `data/raw/drc/`, which is
ignored by Git. Any screenshot, derivative, or publication using it must credit
the Demining Research Community dataset and link its DOI and CC BY 4.0 license.

## Ground-truth status

**Updated 2026-12-25: the placement of every item is published**, in the 2023
field-design paper rather than in the Zenodo records:

- Baur, Steinberg, Frucci, Brinkley (2023), "An Accessible Seeded Field for
  Humanitarian Mine Action Research", Journal of Conventional Weapons Destruction
  27(3): [article](https://www.jmu.edu/news/cisr/2023/10/273/01-273-baur.shtml),
  [Table 4](https://www.jmu.edu/_images/cisr/journal/27-3/baur/baur-table4.pdf).
- Tables 2 and 4 give item, class, depth and size for each cell of a grid of six
  columns (A to F, 2 m apart) by 25 rows. Rows are 1.5 m apart at Site 1 and 1 m
  apart at Site 2. Table 3 gives coordinates for Site 2's control points (±5 cm).
- 31 cells are at depth 0: ten PFM-1, 20 other munitions, replicas or
  casings, and one piece of clutter.
- The paper says a visual drone survey was flown after all items were placed and
  before burial, so pre-burial imagery should show every item on the surface. Confirmed
  on image 3-1; image 34-1 has not been checked.
- Baur et al. 2026 says the items kept the same placement at Sites 1, 2 and 3.

Checked on image `19-1` (Site 2, DJI Mavic 3E, 12 m; pixels are about 3.1 mm wide and
3.9 mm tall on the ground):
the grid fits the wooden row markers with a median error of about 5 cm, and all 31
depth-0 items are visible in the cells the table gives. The south-west control
point's longitude in Table 3 repeats the north-west-centre value and does not match
the image, so do not use it.

**Status: usable for evaluation, not for training.** The three sites hold the same
items in the same layout, so training on any of them would spoil the only real
survey-altitude test.

**Labelled: image `19-1`** (`data/drc/19-1.json`, 2026-12-25). Boxes were drawn by eye
around the 31 depth-0 items at four times magnification with no model boxes shown,
without shadows but with the grenade levers and the M42's ribbon. Apart from
those, box lengths agree with Table 4 to within about 2 cm. A second annotator, who saw
neither the first boxes nor any model output, boxed every item again: median overlap
(IoU) 0.93, lowest 0.83.

**Labelled: image `3-1`** (`data/drc/3-1.json`, 2026-12-25). Flown before burial, so all
131 items lie on the surface, whatever depth the table gives. Every item is visible in
the cell the tables give, and the empty and control-hole cells are bare. Two independent
annotators boxed each item without seeing model output: median IoU 0.97, 127 of 131 at
0.8 or above. Boxes are averaged, except five settled by eye (A12, D15, E22, E23, E25).
Shadows, strings and paper labels are excluded; ribbons, fins and levers are included;
shells touching each other share one box. Items over 20 cm
measure about 4% longer than in Table 4 on median, and up to 13%. The georeferenced spacing is
about 2.8 m between columns and 1.8 m between rows, not the 2 m and 1.5 m the paper
states, so locate cells from the image.

All annotators were AI models, not people. Each label file records its image's SHA-256
and `scripts/evaluate.py` refuses any other image. Scores: `models/README.md`.

For any further image:

- Draw boxes around the visible items; the tables give cells, and item centres
  lie up to about 35 cm from their marker.
- Most items sit beside a white marker, which a detector could respond to instead of
  the item. In image `19-1` most of the ten surface PFM-1s have no visible marker
  (D1 and B1 have flags), so report PFM-1 separately and count hits on markers.
- Items at depth > 0 are not surface objects. Exclude them after burial.
- Cite the dataset and the field-design paper.

History, 2026-12-21 (superseded by the above): neither the v2 record (19100554, 27 files) nor the 2023
orthomosaic record ([10.5281/zenodo.8323244](https://doi.org/10.5281/zenodo.8323244))
releases target positions or labels. Baur et al. 2026 (Remote Sensing 18(13),
2182, [10.3390/rs18132182](https://doi.org/10.3390/rs18132182)) analyses the
same release and points to the same record. The item count differs between
sources (143 in the paper, 150 in record 8323244). The
owner sent a request for the positions to the paper's corresponding author on
2026-12-22. No reply yet.
