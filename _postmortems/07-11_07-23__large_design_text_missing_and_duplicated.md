# Large design text was missing or duplicated

## Problem

The design OCR path used CRAFT only to refine PP-OCR boxes. Large faint text
that PP-OCR never proposed therefore remained invisible, while multiscale
results could preserve both a complete title line and its contained words.

## Solution

Add a coarse PP-OCR detector pass for oversized typography, suppress nested
same-line fragments, and allow a current upstream caption transcription to be
promoted only when independent CRAFT text support exists inside the same large
region. Existing object elements remain unchanged.

```python
DESIGN_SCALES = (640, 1600, 3200)

if shorter_text in complete_text and shorter_box_is_contained:
    reject(shorter_detection)

if caption_explicitly_reads_text and craft_support_inside_caption_box:
    add_text_element_without_mutating_the_object()
```

The full-folder OCR rerun confirmed the missing `FESTIVAL`/`DrewEbert` title
recovery and removed the duplicate `Shop`/`Smart,` fragments without executing
either VL stage.
