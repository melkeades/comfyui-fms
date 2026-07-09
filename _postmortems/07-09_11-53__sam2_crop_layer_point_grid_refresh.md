# SAM2 crop layer point grid refresh

## Problem

The full smoke failed inside SAM2 automatic mask generation with:

```text
IndexError: list index out of range
```

The FMS wrapper updates `crop_n_layers` after the SAM2 automatic generator is created. The upstream generator builds `point_grids` only in `__init__`, so changing `crop_n_layers` to `1` left only the old layer-0 grid available.

## Solution

Refresh `model.point_grids` after updating `points_per_side`, `crop_n_layers`, and `crop_n_points_downscale_factor`:

```python
generator_module = sys.modules.get(model.__class__.__module__)
build_point_grids = getattr(generator_module, "build_all_layer_point_grids", None)
if build_point_grids is not None:
    model.point_grids = build_point_grids(points_per_side, crop_n_layers, crop_n_points_downscale_factor)
```

This keeps the wrapper non-invasive and avoids editing the installed SAM2 node.
