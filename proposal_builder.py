from __future__ import annotations

from collections import Counter
from typing import Any

import torch
import torch.nn.functional as torch_f

try:
    from .bbox_utils import Box, area_ratio, clamp_xyxy, intersection_area, ioa, iou, pad_box, quad_to_xyxy, xywh_to_xyxy
    from .json_utils import as_items, dumps_json
    from .preview_utils import draw_preview
except ImportError:
    from bbox_utils import Box, area_ratio, clamp_xyxy, intersection_area, ioa, iou, pad_box, quad_to_xyxy, xywh_to_xyxy
    from json_utils import as_items, dumps_json
    from preview_utils import draw_preview


SOURCES = ("florence_dense", "florence_region", "florence_ocr", "sam2_auto")


def _empty_counts() -> dict[str, int]:
    return {source: 0 for source in SOURCES}


def _priority(source: str, item: dict[str, Any], params: dict[str, float]) -> float:
    if source == "sam2_auto":
        quality = 0.0
        if item.get("predicted_iou") is not None:
            quality += 0.15 * float(item["predicted_iou"])
        if item.get("stability_score") is not None:
            quality += 0.15 * float(item["stability_score"])
        value = 0.55 + quality
    else:
        value = params[source]
    return max(0.0, min(1.0, float(value)))


def _ingest_box(item: dict[str, Any], source: str, width: int, height: int) -> Box | None:
    fmt = str(item.get("format", "")).lower()
    if source == "sam2_auto" or fmt == "xywh":
        return xywh_to_xyxy(item.get("bbox", []), width, height)
    if source == "florence_ocr" or fmt == "quad" or "quad" in item:
        return quad_to_xyxy(item.get("quad", item.get("bbox", [])), width, height)
    if "bbox" in item:
        return clamp_xyxy(item.get("bbox", []), width, height)
    if "bbox_2d" in item:
        return clamp_xyxy(item.get("bbox_2d", []), width, height)
    return None


def _resize_crop(crop: torch.Tensor, short_target: int, long_max: int) -> tuple[torch.Tensor, tuple[int, int]]:
    height, width = int(crop.shape[0]), int(crop.shape[1])
    short_side = max(1, min(width, height))
    long_side = max(width, height)
    scale = float(short_target) / short_side if short_side < int(short_target) else 1.0
    if long_side * scale > int(long_max):
        scale = float(long_max) / long_side
    if abs(scale - 1.0) < 1e-6:
        return crop.detach().cpu(), (height, width)
    new_h = max(1, int(round(height * scale)))
    new_w = max(1, int(round(width * scale)))
    nchw = crop.permute(2, 0, 1).unsqueeze(0)
    resized = torch_f.interpolate(nchw, size=(new_h, new_w), mode="bilinear", align_corners=False)
    bhwc = resized.squeeze(0).permute(1, 2, 0).detach().cpu().clamp(0, 1)
    return bhwc, (new_h, new_w)


def _pad_batch(crops: list[torch.Tensor]) -> torch.Tensor:
    if not crops:
        return torch.zeros((0, 1, 1, 3), dtype=torch.float32)
    max_h = max(int(crop.shape[0]) for crop in crops)
    max_w = max(int(crop.shape[1]) for crop in crops)
    batch = torch.zeros((len(crops), max_h, max_w, 3), dtype=torch.float32)
    for index, crop in enumerate(crops):
        h, w = int(crop.shape[0]), int(crop.shape[1])
        batch[index, :h, :w, :] = crop
    return batch


def build_proposals(
    image: torch.Tensor,
    florence_dense_json: Any,
    florence_region_json: Any,
    florence_ocr_json: Any,
    sam2_json: Any,
    *,
    min_area_ratio: float = 0.00025,
    absolute_min_area_px: int = 64,
    max_area_ratio: float = 0.65,
    min_side_ratio: float = 0.003,
    absolute_min_side_px: int = 4,
    ocr_priority: float = 0.95,
    florence_dense_priority: float = 0.85,
    sam2_priority: float = 0.70,
    florence_region_priority: float = 0.60,
    ocr_padding_ratio: float = 0.03,
    default_padding_ratio: float = 0.10,
    nms_iou_reject: float = 0.70,
    nested_ioa_reject: float = 0.92,
    nested_area_ratio_keep_below: float = 0.55,
    max_crops: int = 96,
    crop_short_side_target: int = 336,
    crop_long_side_max: int = 1024,
    fallback_to_florence_label: bool = True,
) -> tuple[torch.Tensor, list[dict[str, Any]], dict[str, Any], torch.Tensor]:
    if not isinstance(image, torch.Tensor) or image.ndim != 4:
        raise ValueError(f"image must be a Comfy IMAGE tensor with shape BHWC, got {type(image).__name__}")
    if int(image.shape[0]) != 1:
        raise ValueError("DynamicProposalBuilder v1 supports single image only")

    height, width = int(image.shape[1]), int(image.shape[2])
    image_area = width * height
    min_area_px = max(int(absolute_min_area_px), int(image_area * float(min_area_ratio)))
    max_area_px = int(image_area * float(max_area_ratio))
    min_side_px = max(int(absolute_min_side_px), int(min(width, height) * float(min_side_ratio)))

    raw_by_source = {
        "florence_dense": as_items(florence_dense_json),
        "florence_region": as_items(florence_region_json),
        "florence_ocr": as_items(florence_ocr_json),
        "sam2_auto": as_items(sam2_json),
    }
    debug = {
        "image_width": width,
        "image_height": height,
        "raw_count_by_source": {source: len(raw_by_source[source]) for source in SOURCES},
        "kept_count_by_source": _empty_counts(),
        "rejected_invalid": 0,
        "rejected_too_small": 0,
        "rejected_too_large": 0,
        "rejected_duplicate": 0,
        "kept_before_cap": 0,
        "kept_after_cap": 0,
        "dropped_by_cap": 0,
        "thresholds": {
            "min_area_px": min_area_px,
            "max_area_px": max_area_px,
            "min_side_px": min_side_px,
        },
    }
    priority_params = {
        "florence_ocr": float(ocr_priority),
        "florence_dense": float(florence_dense_priority),
        "sam2_auto": float(sam2_priority),
        "florence_region": float(florence_region_priority),
    }

    candidates: list[dict[str, Any]] = []
    for source, items in raw_by_source.items():
        for item in items:
            box = _ingest_box(item, source, width, height)
            if box is None:
                debug["rejected_invalid"] += 1
                continue
            if box.area < min_area_px or box.width < min_side_px or box.height < min_side_px:
                debug["rejected_too_small"] += 1
                continue
            if box.area > max_area_px:
                debug["rejected_too_large"] += 1
                continue
            label_hint = str(item.get("label", "") or "") if bool(fallback_to_florence_label) else ""
            candidates.append(
                {
                    "source": source,
                    "priority": _priority(source, item, priority_params),
                    "box": box,
                    "area": box.area,
                    "label_hint": label_hint,
                    "predicted_iou": item.get("predicted_iou"),
                    "stability_score": item.get("stability_score"),
                    "raw_source_item": item,
                }
            )

    candidates.sort(key=lambda item: (-float(item["priority"]), int(item["area"])))

    kept: list[dict[str, Any]] = []
    for candidate in candidates:
        candidate_box: Box = candidate["box"]
        duplicate = False
        for existing in kept:
            existing_box: Box = existing["box"]
            inter = intersection_area(candidate_box, existing_box)
            if inter <= 0:
                continue
            if iou(candidate_box, existing_box) >= float(nms_iou_reject):
                duplicate = True
                break
            candidate_ioa = ioa(candidate_box, existing_box)
            ratio = area_ratio(candidate_box, existing_box)
            if candidate_ioa >= float(nested_ioa_reject) and ratio >= float(nested_area_ratio_keep_below):
                duplicate = True
                break
        if duplicate:
            debug["rejected_duplicate"] += 1
            continue
        kept.append(candidate)

    debug["kept_before_cap"] = len(kept)
    kept = kept[: max(0, int(max_crops))]
    debug["kept_after_cap"] = len(kept)
    debug["dropped_by_cap"] = max(0, debug["kept_before_cap"] - len(kept))

    metadata: list[dict[str, Any]] = []
    crop_tensors: list[torch.Tensor] = []
    for index, item in enumerate(kept):
        box: Box = item["box"]
        pad_ratio = float(ocr_padding_ratio) if item["source"] == "florence_ocr" else float(default_padding_ratio)
        crop_box = pad_box(box, width, height, pad_ratio)
        crop = image[0, crop_box.y1 : crop_box.y2, crop_box.x1 : crop_box.x2, :].detach().cpu()
        resized, resized_size = _resize_crop(crop, int(crop_short_side_target), int(crop_long_side_max))
        crop_tensors.append(resized)
        record = {
            "index": index,
            "source": item["source"],
            "priority": round(float(item["priority"]), 6),
            "bbox_px": box.as_list(),
            "crop_px": crop_box.as_list(),
            "area": int(item["area"]),
            "label_hint": item["label_hint"],
            "resized_crop_size": [int(resized_size[1]), int(resized_size[0])],
        }
        if item.get("predicted_iou") is not None:
            record["predicted_iou"] = item["predicted_iou"]
        if item.get("stability_score") is not None:
            record["stability_score"] = item["stability_score"]
        metadata.append(record)

    kept_counts = Counter(item["source"] for item in metadata)
    debug["kept_count_by_source"] = {source: int(kept_counts.get(source, 0)) for source in SOURCES}
    crops = _pad_batch(crop_tensors)
    preview = draw_preview(image, metadata)
    return crops, metadata, debug, preview


class FMSDynamicProposalBuilder:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "florence_dense_json": ("JSON",),
                "florence_region_json": ("JSON",),
                "florence_ocr_json": ("JSON",),
                "sam2_json": ("JSON",),
                "min_area_ratio": ("FLOAT", {"default": 0.00025, "min": 0.0, "max": 1.0, "step": 0.00005}),
                "absolute_min_area_px": ("INT", {"default": 64, "min": 1, "max": 1000000}),
                "max_area_ratio": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_side_ratio": ("FLOAT", {"default": 0.003, "min": 0.0, "max": 1.0, "step": 0.001}),
                "absolute_min_side_px": ("INT", {"default": 4, "min": 1, "max": 100000}),
                "ocr_priority": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01}),
                "florence_dense_priority": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01}),
                "sam2_priority": ("FLOAT", {"default": 0.70, "min": 0.0, "max": 1.0, "step": 0.01}),
                "florence_region_priority": ("FLOAT", {"default": 0.60, "min": 0.0, "max": 1.0, "step": 0.01}),
                "ocr_padding_ratio": ("FLOAT", {"default": 0.03, "min": 0.0, "max": 1.0, "step": 0.01}),
                "default_padding_ratio": ("FLOAT", {"default": 0.10, "min": 0.0, "max": 1.0, "step": 0.01}),
                "nms_iou_reject": ("FLOAT", {"default": 0.70, "min": 0.0, "max": 1.0, "step": 0.01}),
                "nested_ioa_reject": ("FLOAT", {"default": 0.92, "min": 0.0, "max": 1.0, "step": 0.01}),
                "nested_area_ratio_keep_below": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 1.0, "step": 0.01}),
                "max_crops": ("INT", {"default": 96, "min": 0, "max": 512}),
                "crop_short_side_target": ("INT", {"default": 336, "min": 16, "max": 4096, "step": 8}),
                "crop_long_side_max": ("INT", {"default": 1024, "min": 16, "max": 4096, "step": 8}),
                "fallback_to_florence_label": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("IMAGE", "JSON", "JSON", "IMAGE")
    RETURN_NAMES = ("crops", "metadata_json", "debug_json", "preview_image")
    FUNCTION = "build"
    CATEGORY = "fms/unknown-region-caption"

    def build(self, image, florence_dense_json, florence_region_json, florence_ocr_json, sam2_json, **kwargs):
        crops, metadata, debug, preview = build_proposals(
            image,
            florence_dense_json,
            florence_region_json,
            florence_ocr_json,
            sam2_json,
            **kwargs,
        )
        return (crops, metadata, debug, preview)
