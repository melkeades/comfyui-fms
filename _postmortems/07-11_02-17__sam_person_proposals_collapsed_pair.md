# SAM person proposals collapsed a recovered pair

## Problem

SAM3.1 independently accepted two highly overlapping `person` proposals for
the two distinct `motionblur-7` anchors. Both proposals described nearly the
same broad foreground extent, so applying both erased the separation recovered
by the Ultralytics supplement.

## Solution

Compare peer proposal overlap with the overlap of their incoming boxes. Reject
the lower-association proposal when person candidates become both highly
overlapping and substantially more collapsed than their originals:

```python
candidate_iou = iou(left_candidate, right_candidate)
original_iou = iou(left_original, right_original)
collapsed = candidate_iou >= 0.72 and candidate_iou - original_iou >= 0.25
```

Rejected proposals remain visible in the SAM proposal artifacts, while the
final caption keeps the incoming peer box. The guarded full-folder rerun kept
both `motionblur-7` people distinct and completed without SAM errors.
