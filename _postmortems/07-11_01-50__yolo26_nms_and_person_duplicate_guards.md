# YOLO26 NMS and person duplicate guards

## Problem

The person supplement passed `iou=0.60` to `yolo26x.pt`, but YOLO26 uses its
NMS-free one-to-one head by default, so that setting did not suppress competing
boxes. Switching to the more accurate one-to-many head exposed two generic
failure modes: a tight crop of an existing person could be inserted as a new
person, and a small bright edge artifact could receive moderate person
confidence.

## Solution

Use the one-to-many head explicitly so NMS is real:

```python
model.predict(..., end2end=False, iou=0.70)
```

Then require an overlapping addition to have meaningful lateral separation
from the Qwen person anchor, and require stronger confidence for very small
candidates:

```python
distinct = center_shift >= 0.20 or side_overflow >= 0.12
if overlapping_existing and not distinct:
    action = "suppressed_same_person_extent"
elif area_ratio < 0.05 and confidence < 0.80:
    action = "rejected_small_low_confidence"
```

On the 34-image folder, this preserved the intended second person in
`motionblur-7` while preventing the duplicate in `blurred-8` and the edge
artifact in `lowlight-5`.
