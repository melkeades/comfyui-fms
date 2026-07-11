# comfyui-fms VL caption pipeline

This repository provides a staged, image-only structured-caption pipeline:

1. Qwen3-VL 32B Instruct Q4_K_S GGUF full-resolution first pass using the ai-toolkit Ideogram caption contract.
2. Photo-only additive Ultralytics person supplementation.
3. A route-specific second Qwen3-VL 32B GGUF completeness pass through
   `llama-server`.
4. Deterministic fusion with the supplemented first pass as anchor owner.
5. Route-independent OCR text refinement, with CRAFT geometry correction only
   for large design-route title lines.
6. SAM3.1 visual box-prompt segmentation with conservative mask-to-bbox
   correction for object and person anchors.

All internal and final caption boxes use normalized `[y1,x1,y2,x2]` values on
a 0–1000 grid. Raw Qwen boxes are parsed once as `[x1,y1,x2,y2]`.

## Local models

Install Python dependencies into the environment that launches ComfyUI. For a
Windows portable install, run this from the ComfyUI parent directory:

```powershell
.\python_embeded\python.exe -s -m pip install -r .\ComfyUI\custom_nodes\comfyui-fms\requirements.txt
```

The OCR model layout is:

```text
ComfyUI/models/
├── craft/craft_mlt_25k.pth
└── onnx/fms/
    ├── paddleocr/
    │   ├── PP-OCRv6_medium_det_onnx/{inference.onnx,inference.yml}
    │   └── PP-OCRv6_medium_rec_onnx/{inference.onnx,inference.yml}
    └── ppocrv5-mobile/{ch_PP-OCRv5_det_mobile.onnx,en_PP-OCRv5_rec_mobile.onnx,ch_ppocr_mobile_v2.0_cls_mobile.onnx}
```

- Put the [Qwen3-VL 32B Instruct model](https://huggingface.co/unsloth/Qwen3-VL-32B-Instruct-GGUF)
  and mmproj below `ComfyUI/models/llm/GGUF`, set `FMS_QWEN32_MODEL_DIR`, or use
  absolute paths in the nodes. Both Qwen stages use local files only. The
  reference workflows use portable filenames resolved from the model folder or
  `FMS_QWEN32_MODEL_DIR`.
- Put `yolo26x.pt` below `ComfyUI/models/ultralytics/bbox`. The person node uses
  this exact local model and never downloads or silently substitutes weights.
- Put `sam3.1_multiplex_fp16.safetensors` in `ComfyUI/models/checkpoints`.
  Despite occasional “BF16” shorthand, this official-shaped checkpoint contains
  FP16 tensors. The FMS loader keeps the existing `MODEL` connection, so older
  workflow wiring does not need an additional socket.
- Put `llama-server` on `PATH`, set `FMS_LLAMA_SERVER_BIN`, or enter its path in
  either Qwen node.
- Keep the existing ONNX Runtime backend supplied by the Comfy environment:
  `onnxruntime-gpu` for CUDA or `onnxruntime` for CPU. FMS does not force one
  backend over the other in `requirements.txt`.
- Put PP-OCR weights below `ComfyUI/models/onnx/fms`: the official PaddleOCR
  PP-OCRv6 medium ONNX design directories in `paddleocr`, and PP-OCRv5 mobile
  photo weights in `ppocrv5-mobile`. Put `craft_mlt_25k.pth` in
  `ComfyUI/models/craft`.
  Exact filenames and SHA-256 hashes are listed in `ocr_models.json`.
  `FMS_ONNX_MODEL_DIR` and `FMS_CRAFT_MODEL_DIR` can override these roots.

Each 32B node uses one serialized server slot, no RAM prompt cache, and stops its
hidden `llama-server` process after the stage call.

The deterministic first pass uses the frozen, conservative ai-toolkit-style
image-only caption call that was validated on the photo route. It sends the
original full-resolution image to llama.cpp with a fixed 4096-token vision
budget. Seed 1, greedy sampling, the canonical generic prompt, and the
3072-token output limit are the defaults. It classifies the route, retains
background and style prose, and emits broad semantic anchors. Design-specific
decomposition is intentionally deferred so it cannot perturb photo results.

The second pass is route-specific. Photo records use a missing-detail spatial
inventory. Design records run an independent semantic-and-structural inventory
covering missing people, products, food, illustrations and decorative assets,
as well as buttons, cards, panels, bounded sections, images, device frames,
logos, icons, toggles, badges, navigation containers, and visible background
regions. Only independently grounded first-pass boxes and short subject names
are supplied as context; a child mentioned inside broad parent prose does not
count as grounded. Each design addition carries a controlled internal category,
a concise description, and a normalized bbox. Free-floating text remains the
OCR stage's responsibility.

The Ultralytics node runs only for photo-route records. Existing Qwen elements
are immutable: detections at confidence 0.60 or greater may add a generic
`person` anchor only when they are spatially unmatched. Scores from 0.45 to 0.60
are recorded for audit but are not inserted.
A spatially unmatched detection
that still overlaps or centers inside an existing person requires confidence
0.80, preventing offset boxes for the same broad person from being duplicated.
Explicit couple, family, group, people, and crowd anchors accept multiple
detector matches without being split.

## Outputs

Every node returns records JSON, a rendered preview, and its artifact folder.
Raw model responses, normalized records, decisions, runtime information, and
overlays are written only below `_artifacts/`. Product inference uses images
only; saved artifacts and test manifests are never read by product nodes.
The fusion node preserves accepted first-pass anchors, admits distinct nested
design children, and removes same-category duplicates. Background regions and
other broad design surfaces remain audit-only in SAM.

The OCR node runs for every route. Designs use the official PaddleOCR 3.7.0
pipeline with local PP-OCRv6 medium detector and recognizer ONNX exports.
RapidOCR 3.9.1 is used only by the unchanged photo-route PP-OCRv5 mobile
profile; it is not fused with the design result. Designs run the English
recognizer at maximum-side scales 640, 1600, and 3200 with the model's normal
`unclip=1.4` recognition geometry. Large, high-confidence design title lines
are then eligible for one CRAFT full-page geometry pass. CRAFT consumes only
image pixels and contributes character-region/affinity boxes; it never changes
recognized text or small/body-text boxes. Proposals must pass overlap, scale,
confidence, recognition-endpoint, and bounded-edge-expansion gates. Photos
retain the PP-OCRv5 mobile profile. All weights are local and hash verified,
with no inference-time downloads. Confidence filtering, line grouping,
replacement, and new-text insertion remain route-independent; OCR can never
change object elements.

When one CRAFT component spans multiple same-baseline large OCR fragments, the
fragments may be consolidated into a geometry-only title proposal. OCR then
corrects the existing caption box while preserving its incoming text;
incomplete fragments can neither replace that text nor become new elements.
Components spanning distinct vertical title lines remain conservative
rejections and retain their PP-OCRv6 boxes.

The SAM stage batches all eligible canonical boxes for one image as visual box
prompts. It does not use exhaustive text-concept discovery for bbox correction.
Individual masks are converted to candidate boxes and accepted only through the
conservative area, overlap, center, edge-movement, and narrow-target gates. Text,
limbs, unstable object parts, and rejected masks keep their incoming boxes.
Masks, decisions, proposal overlays, and final overlays are recorded under the
stage artifact directory.

The API-format example is `workflows/fms_vl_pipeline_api.json`; the editable
Comfy graph is `workflows/fms_vl_pipeline_ui.json`.
