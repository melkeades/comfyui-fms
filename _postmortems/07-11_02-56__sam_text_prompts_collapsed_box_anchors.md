# SAM text prompts collapsed box anchors

## Problem

The bbox-correction stage converted canonical figure boxes into short text
concepts such as `head` or `face`, ran exhaustive full-image concept detection,
and associated a returned instance back to the original box. This allowed a
valid upper-body or figure anchor to contract to a small face even though SAM3
was behaving correctly for the text prompt it received.

## Solution

Use SAM3.1's visual box-prompt path for bbox correction and derive candidates
from the individual mask extents:

```python
output = SAM3_Detect.execute(
    model=model,
    image=image,
    bboxes=canonical_boxes,
    individual_masks=True,
)
candidate = mask_to_box(output.result[0][index])
```

Apply the existing conservative area/IoU/center gates to each one-to-one mask.
Text prompting remains concept discovery and is not used to replace canonical
boxes. OCR confidence gates were also made route-independent so a document
misclassified as a photograph still receives text refinement.
