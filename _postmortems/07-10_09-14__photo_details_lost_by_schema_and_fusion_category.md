# Photo details lost by schema and fusion category

## Problem

The unified 32B prompt returned few photo details. After making the photo scan more systematic, some correct later elements still disappeared during parsing or fusion.

## Cause

Qwen occasionally malformed the redundant `"type":"obj"` key, so JSON salvage retained only the earlier valid elements. Fusion also matched the broad word `person` before specific words such as `face` or `hand`, then rejected those large but legitimate nested regions as subject restatements. The person vocabulary omitted `child`, which let broad child duplicates pass.

## Solution

The photo-facing schema now asks for only `bbox` and `desc`; normalization deterministically assigns object type:

```python
{"elements": [{"bbox": [x1, y1, x2, y2], "desc": "..."}]}
```

Fusion now gives specific nested categories precedence and recognizes child/person synonyms:

```python
if category not in NESTED_DETAIL_CATEGORIES and candidate_area >= 80_000:
    reject_broad_restatement()
```

The generic photo/scene prompt treats anchor prose as context rather than spatial coverage, prioritizes visible heads/faces, interacting hands and objects, and suppresses routine anatomy fragmentation.

## Verification

Four isolated `32B -> fusion` iterations reused the saved first-pass records for `lowcontrast-2`, `motionblur-7`, and `washout-8` and stopped before OCR. The final run retained `3,3,4` second-pass additions respectively, rejected only three broad child restatements, passed 16 tests, and left no llama-server process.
