# First-pass content-crop coordinates and text runaway

## Problem

Qwen3-VL 8B placed boxes too high on `blurred-5` and `lowres-4`, and emitted dozens of text and decorative-line boxes for `compression-4`. The latter response reached the 3072-token limit and repeated thin full-width rules.

## Root cause

The raw model responses already contained the displaced coordinates. The single `[x1,y1,x2,y2]` to `[y1,x1,y2,x2]` conversion was correct, and Qwen's image processor preserved aspect ratio without padding. The model had inferred a content crop/grid and ignored visible canvas margins. The exhaustive first-pass prompt also asked the 8B model to perform work intended for the 32B and OCR stages.

## Solution

The first pass now requests only coherent semantic object anchors and explicitly defines coordinates against the complete uncropped image, including blank margins. Text transcription and small decorative fragments are deferred to later stages.

A deterministic post-normalization policy enforces the stage boundary:

```python
caption, policy_audit = enforce_first_pass_policy(caption)
```

The policy removes text and thin divider-like fragments while retaining broad carriers such as a page or poster:

```python
if kind == "text" or _is_decorative_fragment(element):
    dropped.append(element)
```

## Verification

The three affected images were rerun from pixels through BF16 8B, llama-server 32B, fusion, RapidOCR, and SAM3. First-pass counts were `1,1,1`, routes were `photo,design,design`, all contract invariants passed, and no inference process remained afterward. Artifacts are in `_artifacts/full_cycle/three-coordinate-text-deferral-full-v1`.
