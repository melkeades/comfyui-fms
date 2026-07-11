# DB kernels are not title glyph boxes

## Problem

Reducing PP-OCRv6's DB `unclip_ratio` produced smaller title rectangles, but the
detector score map represents a contracted text kernel. The resulting boxes
mechanically clipped first/last glyphs and did not satisfy the equal text and
geometry accuracy requirement.

## Solution

Keep PP-OCRv6 at its normal `unclip=1.4` geometry for recognition and all
ordinary text. Run the official CRAFT general detector once on a design image,
then allow only large title lines to consume its character-region/affinity box:

```python
eligible = height >= image_height * 0.050 and width >= image_width * 0.08
proposal = select_craft_title_box(ocr_item, craft_boxes, width, height)
```

Acceptance also requires learned CRAFT confidence, compatible width/height and
area ratios, recognition endpoint coverage, overlap or bounded outward edge
correction, and image containment. CRAFT never changes recognized text or
non-title boxes.

On the three-image proof run, complete `IDENTITY`, `FOR`, and `SHIFT` boxes were
obtained without string-specific selection. The second timed run measured a
4.2389 s one-time load, 0.2911 s warmup, and 0.1879 s mean synchronized GPU
forward time per 3200×2400 image.

The CRAFT rectangles are tight enough that the former 8 px inward preview
stroke could cover glyph-edge pixels and look like clipping. OCR previews now
draw a 2 px stroke outside the stored box, and accepted CRAFT coordinates use
outward quantization (`floor` on minimum edges, `ceil` on maximum edges) through
OCR line fusion so canonical conversion cannot contract the learned proposal.

The full Shifty review also exposed an occluded headline split into two large
PP-OCR fragments plus nearby tiny phone text. Line grouping now requires a
minimum 0.50 height ratio. A single CRAFT component may consolidate multiple
same-baseline large fragments as geometry-only, but multi-line components are
rejected. Geometry-only corrections preserve incoming caption text and cannot
create additions, preventing incomplete recognition from degrading a correct
title.
