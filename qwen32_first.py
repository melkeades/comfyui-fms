from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    from .llama32 import LlamaServer, _release_comfy_models, gguf_mmprojs, gguf_models, llama_devices, preferred_choice
    from .preview import render_records, save_previews
    from .prompts import DEFAULT_ADDITIONAL_INSTRUCTIONS, first_prompt
    from .records import (
        artifact_dir,
        caption_elements,
        dumps,
        enforce_first_pass_policy,
        image_batch,
        infer_route,
        make_payload,
        normalize_caption,
        parse_model_json,
        tensor_to_pil,
        write_json,
        write_text,
    )
except ImportError:
    from llama32 import LlamaServer, _release_comfy_models, gguf_mmprojs, gguf_models, llama_devices, preferred_choice
    from preview import render_records, save_previews
    from prompts import DEFAULT_ADDITIONAL_INSTRUCTIONS, first_prompt
    from records import (
        artifact_dir,
        caption_elements,
        dumps,
        enforce_first_pass_policy,
        image_batch,
        infer_route,
        make_payload,
        normalize_caption,
        parse_model_json,
        tensor_to_pil,
        write_json,
        write_text,
    )


MODEL_CARD = "https://huggingface.co/unsloth/Qwen3-VL-32B-Instruct-GGUF"
FIRST_PASS_IMAGE_TOKENS = 4096


def infer_first_pass_image(
    server,
    image_path: Path,
    width: int,
    height: int,
    additional_instructions: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    repetition_penalty: float,
    top_p: float = 1.0,
    top_k: int = 1,
    presence_penalty: float = 0.0,
) -> dict[str, Any]:
    prompt = first_prompt(width, height, additional_instructions)
    raw = server.invoke(
        prompt,
        image_path,
        max_tokens,
        temperature,
        seed,
        repetition_penalty,
        top_p,
        top_k,
        presence_penalty,
    )
    stats = dict(server.last_stats)
    parsed, salvaged = parse_model_json(raw)
    caption = normalize_caption(parsed, raw_bbox_order="xyxy") if parsed is not None else None
    caption, policy = enforce_first_pass_policy(caption)
    return {
        "caption": caption,
        "policy": policy,
        "prompt": prompt,
        "raw": raw,
        "stats": stats,
        "parsed": parsed,
        "salvaged": salvaged,
    }


class FMSQwen32BLlamaFirstPass:
    server_factory = LlamaServer

    @classmethod
    def INPUT_TYPES(cls):
        models, mmprojs, devices = gguf_models(), gguf_mmprojs(), llama_devices()
        return {
            "required": {
                "images": ("IMAGE",),
                "model_path": (models, {"default": preferred_choice(models, "32b-instruct-q4_k_s")}),
                "mmproj_path": (mmprojs, {"default": preferred_choice(mmprojs, "32b-instruct-gguf")}),
                "llama_server_bin": ("STRING", {"default": ""}),
                "device": (devices, {"default": devices[0]}),
                "ctx": ("INT", {"default": 10240, "min": 1024, "max": 262144, "step": 512}),
                "n_batch": ("INT", {"default": 2048, "min": 64, "max": 32768, "step": 64}),
                "gpu_layers": ("INT", {"default": -1, "min": -1, "max": 256}),
                "image_tokens": ("INT", {"default": FIRST_PASS_IMAGE_TOKENS, "min": 256, "max": 32768, "step": 256}),
                "mtmd_batch_max_tokens": ("INT", {"default": 8192, "min": 0, "max": 131072, "step": 256}),
                "max_tokens": ("INT", {"default": 3072, "min": 64, "max": 16384, "step": 64}),
                "temperature": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "repetition_penalty": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.05}),
                "seed": ("INT", {"default": 1, "min": 0, "max": 2**32 - 1}),
                "additional_instructions": ("STRING", {"default": DEFAULT_ADDITIONAL_INSTRUCTIONS, "multiline": True}),
                "output_dir": ("STRING", {"default": "_artifacts/vl_pipeline"}),
            },
            "optional": {"run_name": ("STRING", {"default": ""})},
        }

    RETURN_TYPES = ("STRING", "STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("FIRST_PASS_RECORDS_JSON", "RAW_RESPONSES_JSON", "PREVIEW", "OUTPUT_DIR")
    FUNCTION = "run"
    CATEGORY = "fms/vl-caption"
    DESCRIPTION = "Qwen3-VL 32B Instruct first pass using the original full-resolution image."

    def run(
        self,
        images,
        model_path,
        mmproj_path,
        llama_server_bin,
        device,
        ctx,
        n_batch,
        gpu_layers,
        image_tokens,
        mtmd_batch_max_tokens,
        max_tokens,
        temperature,
        repetition_penalty,
        seed,
        additional_instructions,
        output_dir,
        run_name="",
    ):
        batches = image_batch(images)
        out_dir = artifact_dir(output_dir, run_name, "01-qwen32-llama")
        _release_comfy_models()
        server = self.server_factory(out_dir / "logs")
        records: list[dict[str, Any]] = []
        raw_records: list[dict[str, Any]] = []
        model_info = {
            "model_path": str(model_path),
            "mmproj_path": str(mmproj_path),
            "model_card": MODEL_CARD,
            "device": str(device),
            "ctx": int(ctx),
            "image_min_tokens": int(image_tokens),
            "image_max_tokens": int(image_tokens),
            "preprocessing": {
                "resize": "none",
                "source": "original full-resolution image",
            },
            "sampling": {
                "temperature": float(temperature),
                "top_p": 1.0,
                "top_k": 1,
                "presence_penalty": 0.0,
                "repetition_penalty": float(repetition_penalty),
                "seed": int(seed),
            },
            "deterministic": float(temperature) == 0.0,
        }
        try:
            server.start(
                str(model_path),
                str(mmproj_path),
                str(llama_server_bin),
                str(device),
                int(ctx),
                int(n_batch),
                int(gpu_layers),
                int(image_tokens),
                int(mtmd_batch_max_tokens),
                None,
            )
            for index, tensor in enumerate(batches):
                pil = tensor_to_pil(tensor)
                item_dir = out_dir / f"{index:04d}"
                item_dir.mkdir(parents=True, exist_ok=True)
                staged_path = out_dir / f"{index:04d}-input.png"
                pil.save(staged_path)
                model_input_path = item_dir / "model-input.png"
                pil.save(model_input_path)
                result = infer_first_pass_image(
                    server,
                    model_input_path,
                    pil.width,
                    pil.height,
                    str(additional_instructions),
                    int(max_tokens),
                    float(temperature),
                    int(seed) + index,
                    float(repetition_penalty),
                )
                caption = result["caption"]
                parse_ok = isinstance(caption, dict) and bool(caption_elements(caption))
                if isinstance(caption, dict):
                    for element_index, element in enumerate(caption_elements(caption)):
                        element["element_id"] = f"p1-{index:04d}-{element_index:03d}"
                        element["source_stage"] = "qwen32_llama_first"
                record = {
                    "schema_version": "fms-caption-v1",
                    "index": index,
                    "stage": "qwen32_llama_first",
                    "status": "ok" if parse_ok else "parse_error",
                    "image_path": str(staged_path),
                    "image_width": pil.width,
                    "image_height": pil.height,
                    "route": infer_route(caption or {}),
                    "caption": caption,
                    "audit": {
                        "parse_ok": parse_ok,
                        "parse_salvaged": result["salvaged"],
                        "first_pass_policy": result["policy"],
                        "normalization": {"raw_bbox_order": "xyxy", "canonical_bbox_order": "yxyx"},
                        "preprocessing": {
                            "original_size": [pil.width, pil.height],
                            "model_input_size": [pil.width, pil.height],
                            "resize": "none",
                            "image_min_tokens": int(image_tokens),
                            "image_max_tokens": int(image_tokens),
                        },
                    },
                    "runtime": result["stats"],
                }
                records.append(record)
                raw_records.append({"index": index, "raw_text": result["raw"], "runtime": result["stats"]})
                write_text(item_dir / "prompt.txt", result["prompt"])
                write_text(item_dir / "raw.txt", result["raw"])
                write_json(item_dir / "record.json", record)
        finally:
            server.stop()
        payload = make_payload(records, "qwen32_llama_first", out_dir)
        raw_payload = {"stage": "qwen32_llama_first", "items": raw_records, "model": model_info}
        previews = render_records(images, records, "qwen32_llama_first")
        save_previews(previews, out_dir, "first-pass")
        write_json(out_dir / "records.json", payload)
        write_json(out_dir / "raw-responses.json", raw_payload)
        write_json(out_dir / "runtime.json", model_info)
        return dumps(payload), dumps(raw_payload), previews, str(out_dir)
