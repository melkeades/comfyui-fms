# Design second pass missed containers

## Problem

The design second-pass prompt treated buttons, cards, and image-backed blocks
as optional details while explicitly discouraging background-like regions. It
therefore transcribed inner text but frequently omitted the visible container.
Verbose repeated JSON descriptions also caused one response to become malformed
after several elements.

## Solution

Use Qwen's grounding-style output with controlled structural labels and make
parent containers independent of already-grounded children.

```python
{"elements": [{"bbox": [x1, y1, x2, y2], "label": "card"}]}

labels = {"button", "card", "section", "image", "logo", "icon", "toggle"}
```

The isolated design test returned valid JSON with buttons, cards, the logo,
icons, a toggle, navigation, and both major section surfaces. Text-only regions
were no longer emitted. A repetition penalty of `1.0` is used because repeated
grounding records are expected output, not unwanted prose repetition.

The folder run exposed one decoder loop that repeated an identical card until
the token limit. Raising repetition penalty reduced unique coverage and did not
stop the loop. The durable guard is deterministic canonical deduplication:

```python
signature = (controlled_label, tuple(canonical_bbox))
if signature in seen:
    reject("exact duplicate label and bbox")
```

Raw output remains preserved for audit; only unique controlled-label elements
enter the canonical second-pass record.
