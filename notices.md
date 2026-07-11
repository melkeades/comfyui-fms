# Source notices

- The structured Ideogram caption contract is adapted from ai-toolkit by
  Ostris, LLC under the MIT License. The required copyright and license text is
  in `LICENSE.ai-toolkit`.
- Qwen model weights retain their own license. The two 32B GGUF stages launch
  the locally installed llama.cpp `llama-server` with local weights only.
- OCR uses RapidOCR and ONNX Runtime.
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
