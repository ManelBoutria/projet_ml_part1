# Spatial grouping decision

## Evidence (15000 rows)
- 30 sensors, 5 zones; each sensor appears in 5-5 zones.
- Distinct coordinate pairs per sensor: 453-553 (not a fixed location).
- Each sensor's bounding box overlaps at least 29 other sensors.

## Decision
No reliable independent spatial group exists, so no spatial generalisation is claimed.
GroupKFold by sensor_node_id and field_zone is still run because Step 11 asks for both; read it as a sensitivity analysis.

## Limitations
- Sensor folds test unseen sensor IDs, not unseen places.
- Zone folds keep the same sensor IDs in training and validation.
