# Frozen OCR and native-size SAM person refinement

## Problem

The isolated OCR launch initially used system Python, which lacked RapidOCR. The first SAM runner also attempted to concatenate three native-resolution images into one tensor. After enabling person targets, broad descriptions containing words such as `microphone` or `hair` were misclassified as small parts, so the wrong acceptance policy applied.

## Cause

RapidOCR and Comfy/SAM dependencies live in Comfy's embedded Python. Ordinary Comfy image batches require equal dimensions, but the selected inputs differ in size. Fusion category matching also searched every noun without preserving the subject-first convention used by model descriptions.

## Solution

OCR is generated once in the installed runtime and frozen with a SHA-256 manifest. Every SAM run verifies that hash before loading the model:

```python
if sha256_file(records_path) != manifest["records_sha256"]:
    raise RuntimeError("Frozen OCR hash mismatch")
```

SAM reuses one model while processing each image independently at native size:

```python
for record, image in zip(records, images):
    node.run(image, one_record_payload, model, ...)
```

Person and coherent object anchors are now eligible, while text, documents, hands, and limbs remain audit-only. Subject-first descriptions stay `person`; possessive part phrases such as `person's head` become `face/head`. Person/animal candidates may trim up to 30% from one loose edge but still must pass the existing area, center, overlap, and IoU gates.

## Verification

Five SAM-only iterations reused OCR hash `df286d92c344481053187cacd268a6dce1d2eefcb925778ad1d0cf323526e6d8`. The final visual audit accepted three corrections on `blownout-9`, one on `cropped-7`, and eight on `washout-8`, with no SAM errors and no OCR rerun.
