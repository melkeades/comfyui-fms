from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = REPO_ROOT.parents[1]
CUSTOM_NODES_ROOT = REPO_ROOT.parent
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from final_json import FMSBBoxCaptionJSON
from fms_wrappers import FMSFlorence2RunPlus, FMSSam2AutoSegmentationPlus
from proposal_builder import FMSDynamicProposalBuilder
from qwen_server import DEFAULT_QWEN_MMPROJ, DEFAULT_QWEN_MODEL, FMSQwenVLCropCaptionBatch, stop_all_cached_servers


def _load_custom_node_package(folder: Path, package_name: str):
    package = types.ModuleType(package_name)
    package.__path__ = [str(folder)]
    sys.modules[package_name] = package
    spec = importlib.util.spec_from_file_location(f"{package_name}.nodes", folder / "nodes.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {folder / 'nodes.py'}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _image_to_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)


def _save_tensor_image(tensor: torch.Tensor, path: Path) -> None:
    if tensor.ndim == 4:
        tensor = tensor[0]
    array = (tensor.detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
    Image.fromarray(array, mode="RGB").save(path)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def _load_florence_model(florence_nodes, precision: str):
    loader = florence_nodes.DownloadAndLoadFlorence2Model()
    return loader.loadmodel("microsoft/Florence-2-large-ft", precision, convert_to_safetensors=False)[0]


def _load_sam_model(sam_nodes, model_name: str, precision: str):
    loader = sam_nodes.DownloadAndLoadSAM2Model()
    return loader.loadmodel(model_name, "automaskgenerator", "cuda", precision)[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=r"D:\dataset\images\low-quality\res\occlusion-3.webp")
    parser.add_argument("--output-dir", default="_artifacts/full_smoke")
    parser.add_argument("--run-name", default="occlusion-3")
    parser.add_argument("--max-crops", type=int, default=12)
    parser.add_argument("--skip-qwen", action="store_true")
    parser.add_argument("--model-path", default=DEFAULT_QWEN_MODEL)
    parser.add_argument("--mmproj-path", default=DEFAULT_QWEN_MMPROJ)
    args = parser.parse_args()

    out_dir = REPO_ROOT / args.output_dir if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    if not str(out_dir.resolve()).lower().startswith(str(REPO_ROOT.resolve()).lower()):
        out_dir = REPO_ROOT / "_artifacts" / "full_smoke"
    out_dir = out_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    image_path = Path(args.image)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    image = _image_to_tensor(image_path)
    _save_tensor_image(image, out_dir / "input.png")

    florence_nodes = _load_custom_node_package(CUSTOM_NODES_ROOT / "ComfyUI-Florence2", "_fms_smoke_florence2")
    sam_nodes = _load_custom_node_package(CUSTOM_NODES_ROOT / "ComfyUI-segment-anything-2", "_fms_smoke_sam2")

    precision_attempts = ["bf16", "fp16"]
    fl_model = None
    fl_precision = ""
    for precision in precision_attempts:
        try:
            fl_model = _load_florence_model(florence_nodes, precision)
            fl_precision = precision
            break
        except Exception as exc:
            _write_json(out_dir / f"florence-load-{precision}-error.json", {"error": str(exc)})
    if fl_model is None:
        raise RuntimeError("failed to load Florence2 large-ft with bf16/fp16")

    fl_runner = FMSFlorence2RunPlus()
    dense = fl_runner.encode(image, "", fl_model, "dense_region_caption", False, keep_model_loaded=True, max_new_tokens=2048, num_beams=3, do_sample=False, seed=1)
    region = fl_runner.encode(image, "", fl_model, "region_proposal", False, keep_model_loaded=True, max_new_tokens=2048, num_beams=3, do_sample=False, seed=1)
    ocr = fl_runner.encode(image, "", fl_model, "ocr_with_region", False, keep_model_loaded=True, max_new_tokens=4096, num_beams=3, do_sample=False, seed=1)
    _write_json(out_dir / "florence-dense-proposals.json", dense[4])
    _write_json(out_dir / "florence-region-proposals.json", region[4])
    _write_json(out_dir / "florence-ocr-proposals.json", ocr[4])

    sam_model = None
    sam_choice = ""
    for model_name in ("sam2.1_hiera_large.safetensors", "sam2.1_hiera_base_plus.safetensors"):
        for precision in precision_attempts:
            try:
                sam_model = _load_sam_model(sam_nodes, model_name, precision)
                sam_choice = f"{model_name}:{precision}"
                break
            except Exception as exc:
                _write_json(out_dir / f"sam-load-{model_name}-{precision}-error.json", {"error": str(exc)})
        if sam_model is not None:
            break
    if sam_model is None:
        raise RuntimeError("failed to load SAM2.1 large/base-plus with bf16/fp16")

    sam_runner = FMSSam2AutoSegmentationPlus()
    sam = sam_runner.segment(
        image,
        sam_model,
        points_per_side=48,
        points_per_batch=128,
        pred_iou_thresh=0.78,
        stability_score_thresh=0.90,
        stability_score_offset=1.0,
        crop_n_layers=1,
        box_nms_thresh=0.70,
        crop_n_points_downscale_factor=2,
        min_mask_region_area=0.0,
        use_m2m=False,
        mask_threshold=0.0,
        crop_nms_thresh=0.70,
        crop_overlap_ratio=0.34,
        keep_model_loaded=False,
    )
    _write_json(out_dir / "sam2-proposals.json", sam[3])

    builder = FMSDynamicProposalBuilder()
    crops, metadata, proposal_debug, preview = builder.build(
        image,
        dense[4],
        region[4],
        ocr[4],
        sam[3],
        max_crops=int(args.max_crops),
    )
    _write_json(out_dir / "metadata.json", metadata)
    _write_json(out_dir / "proposal-debug.json", proposal_debug)
    _save_tensor_image(preview, out_dir / "proposal-preview.png")

    if args.skip_qwen or len(metadata) == 0:
        labels_json = json.dumps([item.get("label_hint") or "visible region" for item in metadata], ensure_ascii=False)
        raw_qwen = {"responses": [], "skipped": bool(args.skip_qwen), "reason": "skip_qwen_or_no_metadata"}
        qwen_output_dir = ""
    else:
        qwen = FMSQwenVLCropCaptionBatch()
        labels_json, raw_qwen_json, qwen_output_dir = qwen.run(
            crops,
            metadata,
            crop_prompt=(
                "Describe the main visible object or coherent visual region in this crop in 3-10 words.\n"
                "Be precise but neutral.\n"
                "If identity is uncertain, describe visible appearance or function.\n"
                "Do not infer brand, species, job, material, or tool type unless visually clear.\n"
                "Return only the label text."
            ),
            strict_retry_prompt="Return only a 3-10 word neutral visual label for the main visible region. No sentence.",
            system_prompt="You are a precise vision-language extraction system. Return only the requested final answer.",
            model_path=args.model_path,
            mmproj_path=args.mmproj_path,
            llama_server_bin="",
            device="cuda:0",
            max_tokens=48,
            ctx=10240,
            n_batch=2048,
            gpu_layers=-1,
            image_max_tokens=4096,
            image_min_tokens=4096,
            mtmd_batch_max_tokens=8192,
            top_k=1,
            temperature=0.0,
            top_p=1.0,
            repetition_penalty=1.1,
            seed=1,
            server_policy="reuse_stop_after_run",
            output_dir=str(out_dir / "qwen_crop_caption"),
            run_name="",
            min_p=0.0,
        )
        raw_qwen = json.loads(raw_qwen_json)
    _write_json(out_dir / "qwen-labels.json", json.loads(labels_json))
    _write_json(out_dir / "qwen-raw.json", raw_qwen)

    final = FMSBBoxCaptionJSON()
    final_json_string, final_data, final_debug = final.assemble(
        metadata,
        labels_json,
        image,
        coordinate_grid=999,
        use_original_bbox_for_output=True,
        use_padded_crop_box_for_output=False,
        strip_quotes=True,
        strip_period=True,
        strip_bullet_prefix=True,
        collapse_whitespace=True,
        max_label_chars=80,
        reject_empty_labels=True,
        reject_generic_unknown=True,
        fallback_to_label_hint=True,
        drop_if_no_good_label=True,
        same_label_iou_reject=0.75,
        generic_inside_specific_ioa_reject=0.90,
        keep_ocr_inside_ui=True,
        keep_small_inside_large_if_area_ratio_below=0.20,
        final_sort="top_to_bottom_left_to_right",
    )
    parsed = json.loads(final_json_string)
    assert isinstance(parsed, list)
    assert parsed == final_data
    for item in final_data:
        assert isinstance(item.get("bbox_2d"), list) and len(item["bbox_2d"]) == 4
        assert all(isinstance(value, int) and 0 <= value <= 999 for value in item["bbox_2d"])
        assert isinstance(item.get("label"), str) and item["label"].strip()
    assert len(metadata) <= int(args.max_crops)
    assert "raw_count_by_source" in proposal_debug

    _write_json(out_dir / "final.json", final_data)
    _write_json(out_dir / "final-debug.json", final_debug)
    summary = {
        "image": str(image_path),
        "image_shape": list(image.shape),
        "florence_precision": fl_precision,
        "sam_choice": sam_choice,
        "metadata_count": len(metadata),
        "crop_batch_shape": list(crops.shape),
        "qwen_output_dir": qwen_output_dir,
        "final_count": len(final_data),
        "output_dir": str(out_dir),
        "proposal_debug": proposal_debug,
        "final_debug": final_debug,
    }
    _write_json(out_dir / "summary.json", summary)
    stop_all_cached_servers()
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
