# OliveSmart manifest checklist

Start with `manifest_template.csv`. Add one row per original, full source
image; do not add one row per tile, crop, resize, or augmentation. Keep image
and label paths relative to the data root configured in the Colab notebook.

## Required fields

- `scene_id`: unique safe ID for this source image, using letters, numbers,
  `_` or `-`.
- `group_id`: the real independent provenance group, normally a parcel or a
  set of flights over that parcel. Reuse it for related images, derived views,
  and matching scenes from another sensor.
- `group_evidence`: where the group assignment was verified, such as a flight
  log, parcel record, or source-image correspondence. Do not infer it from a
  filename, timestamp, or tile number.
- `sensor`: exactly `drone` or `satellite`.
- `image` and `label`: existing paths relative to the data root. A label file
  must exist even for a verified negative scene; leave that file empty.
- `source` and `licence`: dataset/source reference and its usage licence.
- `species_verified`: `true` for a positive image only when the olive-tree
  species is independently verified. For a negative image this may be
  `false`; an unknown tree must not be labelled as an olive positive.
- `negative_verified`: `true` only when the complete scene was checked and
  confirmed to contain no olive trees. It is required for an empty label.
- `is_full_scene`: `true` for the original complete scene, not a crop or tile.

For positive scenes, labels use one YOLO class (`0`) and normalized
`class cx cy width height` boxes. Each coordinate must be finite; width and
height must be positive. Inspect boxes that cross image edges; the notebook
rejects them by default. Enable clipping only after confirming the visible
tree extent and recording the audit.

## Before running Colab

- Confirm the source licence permits the intended training and evaluation.
- Check that image and label files exist, open correctly, and match the
  manifest. Do not turn missing labels into negatives.
- Use a single `group_id` for the same parcel, related flights, duplicate
  scenes, and cross-sensor views. Do not treat publisher train/val/test labels
  as proof of independent parcels or flights.
- The notebook requires at least five independent groups as a technical
  minimum. It also requires positive scenes in train, validation, and test,
  and verified negative scenes in validation and test for every sensor being
  evaluated. Five groups alone do not establish a strong scientific benchmark.
- The notebook creates group-disjoint partitions before tiling. Never split
  overlapping tiles of the same original scene across partitions.
- Evaluate drone and satellite as separate domains. If a domain lacks the
  required verified scenes, omit it instead of borrowing the other sensor's
  data.
- Health labels are a separate task: ExG/GCC proxies are not field-verified
  health labels.

The notebook stops when required provenance or label checks fail. Resolve the
source data and evidence; do not fill unknown fields with guessed values just
to make training start.
