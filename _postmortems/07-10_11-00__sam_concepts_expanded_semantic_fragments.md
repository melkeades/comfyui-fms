# SAM concepts expanded semantic fragments

## Problem

SAM3.1 correctly detected its prompt but the prompt did not always represent the
canonical element's scope. A small green light became the phrase `in the
foreground` and matched most of the foreground; a partially visible rear person
was replaced by a full person; and a chain detail prompted `clothing`, expanding
the detail into the garment.

## Solution

Strip locational tails while retaining discriminative colors:

```python
phrase = re.split(r"\b(?:in|on|behind|against)\s+(?:the\s+)?", label, maxsplit=1)[0]
# "a small green light in the foreground" -> "green light"
```

Make semantic scope explicit in target policy:

```python
if partial_subject and category in {"person", "animal"}:
    return audit_only("partial/occluded subject scope remains Qwen-owned")
if leading_phrase_is_detail or text_is_printed_on_carrier:
    return audit_only("object-part target has no stable full-object concept extent")
```

Finally, reject non-subject candidates that expand beyond eight times the
canonical area. The cap does not apply to people, animals, or face/head targets,
whose recovery legitimately needs different scale behavior.

Tiny face/head details need a separate confidence rule. When a face/head
candidate expands beyond four times its canonical area, require both detector
score `>= 0.60` and IoU `>= 0.10`. This rejected a 22.25x low-light face
candidate whose score was only 0.395 and IoU only 0.045.

## Verification

- 25 unit and fake-runtime integration tests passed.
- The three reported images were iterated and visually checked under
  `_artifacts/sam_guardrails/guardrails-v2-three`.
- All 34 frozen OCR records were rerun under
  `_artifacts/full_cycle/low-quality-res-all-20260710-sam31-v2-guardrails`.
- Eligible targets decreased from 144 to 135 and accepted corrections from 121
  to 111; all final boxes remained valid and no SAM errors occurred.
- `_artifacts/sam_guardrails/lowlight-face-v1` verifies that `lowlight-8` keeps
  the original illuminated face/head box unchanged.
