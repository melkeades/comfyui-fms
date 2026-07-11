# Source notices

- The structured Ideogram caption contract is adapted from ai-toolkit by
  Ostris, LLC under the MIT License. The required copyright and license text is
  in `LICENSE.ai-toolkit`.
- Qwen model weights retain their own license. The two 32B GGUF stages launch
  the locally installed llama.cpp `llama-server` with local weights only.
- OCR uses RapidOCR 3.9.1 and ONNX Runtime with local PaddleOCR PP-OCRv6
  medium detector/recognizer weights for designs. RapidOCR is Apache-2.0;
  PaddleOCR code and official model weights are Apache-2.0. Their upstream
  copyright and license terms remain in force.
- Large design-title geometry optionally uses the official NAVER Clova AI CRAFT
  implementation and general `craft_mlt_25k` checkpoint. CRAFT is MIT licensed;
  its upstream copyright and license terms remain in force. The repo-local
  dependency is pinned to commit `e332dd8b718e291f51b66ff8f9ef2c98ee4474c8`.
- Optional person supplementation imports the locally installed Ultralytics
  package and a user-provided local YOLO checkpoint. Ultralytics software and
  model weights retain their own AGPL-3.0 or separately purchased enterprise
  licensing terms; this repository does not redistribute them.
- SAM correction uses ComfyUI's installed SAM3.1 implementation and locally
  installed checkpoint.
- The fusion, canonical record schema, OCR merge policy, visual-box prompt
  orchestration, mask-to-box conversion, and SAM acceptance layer are
  repository-local implementations.

No installed third-party source files are modified by this package.
