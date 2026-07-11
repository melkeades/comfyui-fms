# SAM3.1 box decoder was used as a detector

## Problem

The final stage sent Qwen boxes to ComfyUI's box-only `SAM3_Detect` path. That
path calls the interactive `forward_segment` decoder, does not use text
conditioning or detector scores, and repeatedly feeds the mask back for local
refinement. With four pixels of padding it could mostly contract the original
box; the old IoU, center, and area gates also prevented meaningful recovery.

## Solution

Keep the existing Comfy wiring, but carry both components inside its `MODEL`
payload:

```python
return (SAM3Bundle(model=model, clip=clip, image_model="SAM31"),)
```

Run short, caption-derived concepts through SAM3.1's full-image detector, then
associate instances one-to-one with Qwen anchors. Use owned face/limb/detail
boxes as association and whole-person constraints:

```python
candidates = runtime.detect(bundle, image, concept, threshold, refine_iterations)
assignments = associate_candidates(targets, candidates, width, height)
```

Only if full-image discovery fails, use a relative expanded geometric prompt;
the legacy padding widget is merely the minimum:

```python
pad_x = max(minimum_padding, box["width"] * 0.40, image_width * 0.03)
pad_y = max(minimum_padding, box["height"] * 0.40, image_height * 0.03)
```

Unstable object-part targets remain audit-only. Large expansions of people in
crowded same-concept groups require higher detector confidence, preventing
low-confidence masks from absorbing neighboring people.

## Verification

- Unit and fake-runtime integration suite: 23 tests passed.
- Real SAM-only run from the hash-verified frozen OCR snapshot:
  `_artifacts/sam_tuning/sam31-concept-v2`.
- Visual review confirmed that the cropped figure retains both hands, large
  mirror/person boxes can expand or move, the microphone-stand fragment remains
  unchanged, and the merged low-confidence child candidate is rejected.
