# Approved PaddleOCR change was not wired

## Problem

The accepted design OCR comparison selected official PaddleOCR 3.7 with
PP-OCRv6 medium, but the product `DesignOCREngine` still constructed RapidOCR.
Later CRAFT work reused that stale class, so ordinary design OCR never received
the approved official preprocessing and postprocessing.

## Solution

Audit thread decisions against the actual public-node call graph, not only the
latest tests and experiment harnesses. The design route now constructs the
official local pipeline explicitly:

```python
PaddleOCR(
    text_detection_model_dir=str(detector_dir),
    text_recognition_model_dir=str(recognizer_dir),
    engine="onnxruntime",
)
```

RapidOCR remains only for the unchanged photo PP-OCRv5 profile. CRAFT remains
the accepted learned geometry correction for eligible large design titles.
The three-image frozen-fusion regression and full Comfy API design/photo cycles
both pass after deleting `_deps`.
