# Superseded PP-OCR compact-kernel experiment

> Superseded by `07-11_06-03__db_kernels_are_not_title_glyph_boxes.md`.
> The compact DB geometry below passed mechanical mask assertions but failed
> visual acceptance because it clipped glyph endpoints. It is retained as the
> failed-attempt record, not as the current solution.

## Problem

The PP-OCRv5 mobile detector clipped large artistic words (`IDENTITY` and
`SHIFT`) and returned heavily expanded rectangles. A Paddle-native server-model
experiment also failed in the installed environment during oneDNN/PIR runtime
conversion, so it was not a viable deployment path.

During the PP-OCRv6 refinement, widening the component search to one line
height initially caused `FOR` to fall back to its loose polygon: the wider crop
included a different image region and changed the inferred background color.

## Attempted solution (rejected)

Use repo-local RapidOCR 3.9.1 with PP-OCRv6 medium ONNX weights at 1600 and
3200 maximum-side scales. Refine from detector probability support plus visible
foreground components, with recognition character extents protecting clipped
end glyphs.

Keep the component search wide, but calculate the modal background only from
the original detector neighborhood:

```python
search_x = 1.00 * line_height
background_x = 0.15 * line_height
```

Adjacent components are accepted only with vertical overlap `>= 0.55` and a
gap no larger than one line height. The final glyph envelope receives a 2–8 px
safety margin; invalid support falls back to the original OCR polygon.

The frozen single-image script returned the requested strings and unchanged
object elements, but visual inspection showed clipped title glyphs. The mask
coverage assertion was circular because it measured a contracted DB kernel,
not complete glyph coverage. The production path now keeps normal PP-OCRv6
geometry and uses CRAFT only for large title boxes.
