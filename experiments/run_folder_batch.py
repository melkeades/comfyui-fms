from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(EXPERIMENTS_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_ROOT))

from final_json import FMSBBoxCaptionJSON
from fms_wrappers import (
    FMSFlorence2RunPlus,
    FMSSam2AutoSegmentationPlus,
    clear_model_cache,
    release_florence_model,
    release_sam_model,
)
from proposal_builder import FMSDynamicProposalBuilder
from qwen_server import DEFAULT_QWEN_MMPROJ, DEFAULT_QWEN_MODEL, FMSQwenVLCropCaptionBatch, stop_all_cached_servers
from run_full_smoke import (
    CUSTOM_NODES_ROOT,
    _image_to_tensor,
    _load_custom_node_package,
    _load_florence_model,
    _load_sam_model,
    _save_tensor_image,
    _write_json,
)


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _safe_name(value: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-") or "image"


def _chunked(items: list[Path], size: int) -> list[list[Path]]:
    size = max(1, int(size))
    return [items[index : index + size] for index in range(0, len(items), size)]


def _proposal_batches(value: Any, count: int) -> list[Any]:
    if count == 1:
        return [value]
    if isinstance(value, list) and len(value) == count and all(isinstance(item, list) for item in value):
        return value
    raise ValueError(f"expected {count} proposal batches, got {type(value).__name__}")


def _pad_crop_batches(crop_batches: list[torch.Tensor]) -> torch.Tensor:
    crops = [crop for batch in crop_batches if isinstance(batch, torch.Tensor) for crop in batch]
    if not crops:
        return torch.zeros((0, 1, 1, 3), dtype=torch.float32)
    max_h = max(int(crop.shape[0]) for crop in crops)
    max_w = max(int(crop.shape[1]) for crop in crops)
    out = torch.zeros((len(crops), max_h, max_w, 3), dtype=torch.float32)
    for index, crop in enumerate(crops):
        h, w = int(crop.shape[0]), int(crop.shape[1])
        out[index, :h, :w, :] = crop.detach().cpu()
    return out


def _load_node_packages():
    florence_nodes = _load_custom_node_package(CUSTOM_NODES_ROOT / "ComfyUI-Florence2", "_fms_batch_florence2")
    sam_nodes = _load_custom_node_package(CUSTOM_NODES_ROOT / "ComfyUI-segment-anything-2", "_fms_batch_sam2")
    return florence_nodes, sam_nodes


def _load_florence_with_fallback(florence_nodes, out_dir: Path):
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
    return fl_model, fl_precision


def _load_sam_with_fallback(sam_nodes, out_dir: Path):
    precision_attempts = ["bf16", "fp16"]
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
    return sam_model, sam_choice


def _run_florence_group(fl_runner, image_batch: torch.Tensor, fl_model):
    dense = fl_runner.encode(image_batch, "", fl_model, "dense_region_caption", False, keep_model_loaded=True, max_new_tokens=2048, num_beams=3, do_sample=False, seed=1)
    region = fl_runner.encode(image_batch, "", fl_model, "region_proposal", False, keep_model_loaded=True, max_new_tokens=2048, num_beams=3, do_sample=False, seed=1)
    ocr = fl_runner.encode(image_batch, "", fl_model, "ocr_with_region", False, keep_model_loaded=True, max_new_tokens=4096, num_beams=3, do_sample=False, seed=1)
    count = int(image_batch.shape[0])
    return _proposal_batches(dense[4], count), _proposal_batches(region[4], count), _proposal_batches(ocr[4], count)


def _run_sam_group(sam_runner, image_batch: torch.Tensor, sam_model, keep_model_loaded: bool = True):
    sam = sam_runner.segment(
        image_batch,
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
        keep_model_loaded=bool(keep_model_loaded),
    )
    return _proposal_batches(sam[3], int(image_batch.shape[0]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default=r"D:\dataset\images\low-quality\res")
    parser.add_argument("--images", nargs="*", default=[])
    parser.add_argument("--output-dir", default="_artifacts/folder_batch")
    parser.add_argument("--run-name", default="low-quality-res")
    parser.add_argument("--file-batch-size", type=int, default=4)
    parser.add_argument("--max-crops", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-qwen", action="store_true")
    parser.add_argument("--model-path", default=DEFAULT_QWEN_MODEL)
    parser.add_argument("--mmproj-path", default=DEFAULT_QWEN_MMPROJ)
    args = parser.parse_args()

    explicit_images = [Path(value) for value in args.images if str(value).strip()]
    if explicit_images:
        files = explicit_images
        for path in files:
            if not path.is_file():
                raise FileNotFoundError(path)
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError(f"unsupported image extension: {path}")
        input_dir = files[0].parent
    else:
        input_dir = Path(args.input_dir)
        if not input_dir.is_dir():
            raise NotADirectoryError(input_dir)
        files = sorted(path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if int(args.limit) > 0:
        files = files[: int(args.limit)]
    if not files:
        raise RuntimeError(f"no supported images found in {input_dir}")

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    try:
        out_dir.resolve().relative_to(REPO_ROOT.resolve())
    except Exception:
        out_dir = REPO_ROOT / "_artifacts" / "folder_batch"
    out_dir = out_dir / _safe_name(str(args.run_name))
    out_dir.mkdir(parents=True, exist_ok=True)

    florence_nodes, sam_nodes = _load_node_packages()
    fl_precision = ""
    sam_choice = ""
    fl_runner = FMSFlorence2RunPlus()
    sam_runner = FMSSam2AutoSegmentationPlus()
    builder = FMSDynamicProposalBuilder()
    qwen = FMSQwenVLCropCaptionBatch()
    final_node = FMSBBoxCaptionJSON()

    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    batches = _chunked(files, int(args.file_batch_size))

    try:
        for batch_index, batch_paths in enumerate(batches):
            batch_dir = out_dir / f"batch_{batch_index:03d}"
            batch_dir.mkdir(parents=True, exist_ok=True)
            loaded: list[tuple[Path, torch.Tensor]] = []
            for path in batch_paths:
                tensor = _image_to_tensor(path)
                loaded.append((path, tensor))

            proposal_by_path: dict[Path, dict[str, Any]] = {
                path: {"image": tensor.detach().cpu()} for path, tensor in loaded
            }

            fl_model = None
            try:
                fl_model, fl_precision = _load_florence_with_fallback(florence_nodes, batch_dir)
                for path, tensor in loaded:
                    image_batch = tensor.detach().cpu()
                    dense_batches, region_batches, ocr_batches = _run_florence_group(fl_runner, image_batch, fl_model)
                    proposal_by_path[path].update(
                        {
                            "dense": dense_batches[0],
                            "region": region_batches[0],
                            "ocr": ocr_batches[0],
                        }
                    )
            finally:
                if fl_model is not None:
                    release_florence_model(fl_model)
                del fl_model
                clear_model_cache()

            sam_model = None
            try:
                sam_model, sam_choice = _load_sam_with_fallback(sam_nodes, batch_dir)
                for path, tensor in loaded:
                    image_batch = tensor.detach().cpu()
                    sam_batches = _run_sam_group(sam_runner, image_batch, sam_model, keep_model_loaded=True)
                    proposal_by_path[path]["sam"] = sam_batches[0]
            finally:
                if sam_model is not None:
                    release_sam_model(sam_model)
                del sam_model
                clear_model_cache()

            crop_batches: list[torch.Tensor] = []
            metadata_batches: list[list[dict[str, Any]]] = []
            image_records: list[dict[str, Any]] = []
            for path in batch_paths:
                item_dir = batch_dir / _safe_name(path.stem)
                item_dir.mkdir(parents=True, exist_ok=True)
                proposal = proposal_by_path[path]
                image = proposal["image"]
                _save_tensor_image(image, item_dir / "input.png")
                crops, metadata, proposal_debug, preview = builder.build(
                    image,
                    proposal["dense"],
                    proposal["region"],
                    proposal["ocr"],
                    proposal["sam"],
                    max_crops=int(args.max_crops),
                )
                for item in metadata:
                    item["source_image"] = path.name
                    item["batch_index"] = batch_index
                _write_json(item_dir / "florence-dense-proposals.json", proposal["dense"])
                _write_json(item_dir / "florence-region-proposals.json", proposal["region"])
                _write_json(item_dir / "florence-ocr-proposals.json", proposal["ocr"])
                _write_json(item_dir / "sam2-proposals.json", proposal["sam"])
                _write_json(item_dir / "metadata.json", metadata)
                _write_json(item_dir / "proposal-debug.json", proposal_debug)
                _save_tensor_image(preview, item_dir / "proposal-preview.png")
                crop_batches.append(crops)
                metadata_batches.append(metadata)
                image_records.append(
                    {
                        "path": path,
                        "image": image,
                        "item_dir": item_dir,
                        "metadata_count": len(metadata),
                        "proposal_debug": proposal_debug,
                    }
                )

            flat_crops = _pad_crop_batches(crop_batches)
            flat_metadata: list[dict[str, Any]] = []
            for image_index, metadata in enumerate(metadata_batches):
                for item in metadata:
                    copied = dict(item)
                    copied["folder_batch_image_index"] = image_index
                    flat_metadata.append(copied)

            if args.skip_qwen or not flat_metadata:
                flat_labels = [item.get("label_hint") or "visible region" for item in flat_metadata]
                raw_qwen: dict[str, Any] = {"responses": [], "skipped": bool(args.skip_qwen), "reason": "skip_qwen_or_no_metadata"}
            else:
                labels_json, raw_qwen_json, _ = qwen.run(
                    flat_crops,
                    flat_metadata,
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
                    seed=1 + batch_index * 1000,
                    server_policy="reuse_stop_after_run",
                    output_dir=str(batch_dir / "qwen_crop_caption"),
                    run_name="",
                    min_p=0.0,
                )
                flat_labels = json.loads(labels_json)
                raw_qwen = json.loads(raw_qwen_json)
            _write_json(batch_dir / "qwen-labels.json", flat_labels)
            _write_json(batch_dir / "qwen-raw.json", raw_qwen)

            label_offset = 0
            for record, metadata in zip(image_records, metadata_batches):
                count = len(metadata)
                labels = flat_labels[label_offset : label_offset + count]
                label_offset += count
                final_json_string, final_data, final_debug = final_node.assemble(
                    metadata,
                    json.dumps(labels, ensure_ascii=False),
                    record["image"],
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
                assert parsed == final_data
                for item in final_data:
                    assert isinstance(item.get("bbox_2d"), list) and len(item["bbox_2d"]) == 4
                    assert all(isinstance(value, int) and 0 <= value <= 999 for value in item["bbox_2d"])
                    assert isinstance(item.get("label"), str) and item["label"].strip()
                _write_json(record["item_dir"] / "qwen-labels.json", labels)
                _write_json(record["item_dir"] / "final.json", final_data)
                _write_json(record["item_dir"] / "final-debug.json", final_debug)
                records.append(
                    {
                        "image": str(record["path"]),
                        "item_dir": str(record["item_dir"]),
                        "metadata_count": count,
                        "final_count": len(final_data),
                        "proposal_debug": record["proposal_debug"],
                        "final_debug": final_debug,
                    }
                )
            print(json.dumps({"batch": batch_index, "files": len(batch_paths), "crop_count": len(flat_metadata)}, ensure_ascii=False), flush=True)
    except Exception as exc:
        failures.append({"error": str(exc)})
        raise
    finally:
        stop_all_cached_servers()

    summary = {
        "input_dir": str(input_dir),
        "file_count": len(files),
        "processed_count": len(records),
        "failure_count": len(failures),
        "file_batch_size": int(args.file_batch_size),
        "max_crops": int(args.max_crops),
        "florence_precision": fl_precision,
        "sam_choice": sam_choice,
        "model_residency": {
            "florence_keep_model_loaded": True,
            "sam_keep_model_loaded": False,
            "qwen_server_policy": "reuse_stop_after_run",
            "qwen_server_stopped_after_folder_run": True,
        },
        "records": records,
        "failures": failures,
        "output_dir": str(out_dir),
    }
    _write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    if failures or len(records) != len(files):
        raise RuntimeError(f"folder batch incomplete: processed={len(records)} expected={len(files)} failures={len(failures)}")


if __name__ == "__main__":
    main()
