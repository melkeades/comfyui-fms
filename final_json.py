from __future__ import annotations

from typing import Any

import torch

try:
    from .bbox_utils import Box, area_ratio, coerce_box, ioa, iou, norm_box_xyxy
    from .json_utils import dumps_json, parse_jsonish, parse_labels
    from .label_utils import clean_label, is_bad_label, labels_similar, normalized_label
except ImportError:
    from bbox_utils import Box, area_ratio, coerce_box, ioa, iou, norm_box_xyxy
    from json_utils import dumps_json, parse_jsonish, parse_labels
    from label_utils import clean_label, is_bad_label, labels_similar, normalized_label


def _metadata_items(value: Any) -> list[dict[str, Any]]:
    parsed = parse_jsonish(value, default=[])
    if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
        parsed = parsed["items"]
    if not isinstance(parsed, list):
        return []
    return [item for item in parsed if isinstance(item, dict)]


def _box_from_metadata(item: dict[str, Any]) -> Box | None:
    return coerce_box(item.get("bbox_px") or item.get("bbox") or item.get("bbox_2d"))


def _generic_inside_specific(generic_label: str, specific_label: str) -> bool:
    generic = normalized_label(generic_label)
    specific = normalized_label(specific_label)
    if not generic or not specific or generic == specific:
        return False
    generic_words = set(generic.split())
    specific_words = set(specific.split())
    return bool(generic_words) and generic_words.issubset(specific_words)


def assemble_final_json(
    metadata_json: Any,
    qwen_labels: Any,
    image: torch.Tensor,
    *,
    coordinate_grid: int = 999,
    use_original_bbox_for_output: bool = True,
    use_padded_crop_box_for_output: bool = False,
    strip_quotes: bool = True,
    strip_period: bool = True,
    strip_bullet_prefix: bool = True,
    collapse_whitespace: bool = True,
    max_label_chars: int = 80,
    reject_empty_labels: bool = True,
    reject_generic_unknown: bool = True,
    fallback_to_label_hint: bool = True,
    drop_if_no_good_label: bool = True,
    same_label_iou_reject: float = 0.75,
    generic_inside_specific_ioa_reject: float = 0.90,
    keep_ocr_inside_ui: bool = True,
    keep_small_inside_large_if_area_ratio_below: float = 0.20,
    final_sort: str = "top_to_bottom_left_to_right",
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    if not isinstance(image, torch.Tensor) or image.ndim != 4:
        raise ValueError(f"image must be a Comfy IMAGE tensor with shape BHWC, got {type(image).__name__}")
    width = int(image.shape[2])
    height = int(image.shape[1])
    metadata = _metadata_items(metadata_json)
    labels = parse_labels(qwen_labels)
    if len(labels) != len(metadata):
        raise ValueError(f"qwen label count mismatch: labels={len(labels)} metadata={len(metadata)}")

    debug = {
        "metadata_count": len(metadata),
        "label_count": len(labels),
        "rejected_empty_or_generic": 0,
        "fallback_to_hint_count": 0,
        "dropped_without_label": 0,
        "dedupe_rejected": 0,
        "final_count": 0,
    }

    candidates: list[dict[str, Any]] = []
    for index, (item, raw_label) in enumerate(zip(metadata, labels)):
        label = clean_label(raw_label, max_chars=int(max_label_chars))
        bad = (bool(reject_empty_labels) and not label) or (bool(reject_generic_unknown) and is_bad_label(label))
        if bad:
            debug["rejected_empty_or_generic"] += 1
            hint = clean_label(item.get("label_hint", ""), max_chars=int(max_label_chars))
            if bool(fallback_to_label_hint) and hint and not is_bad_label(hint):
                label = hint
                debug["fallback_to_hint_count"] += 1
            elif bool(drop_if_no_good_label):
                debug["dropped_without_label"] += 1
                continue
        box_key = "crop_px" if bool(use_padded_crop_box_for_output) and not bool(use_original_bbox_for_output) else "bbox_px"
        box = coerce_box(item.get(box_key))
        if box is None:
            continue
        candidates.append(
            {
                "index": index,
                "metadata": item,
                "label": label,
                "box": box,
                "source": item.get("source", ""),
            }
        )

    kept: list[dict[str, Any]] = []
    for candidate in candidates:
        c_box: Box = candidate["box"]
        reject = False
        for existing in kept:
            e_box: Box = existing["box"]
            if labels_similar(candidate["label"], existing["label"]) and iou(c_box, e_box) >= float(same_label_iou_reject):
                reject = True
                break
            if bool(keep_ocr_inside_ui) and (candidate["source"] == "florence_ocr" or existing["source"] == "florence_ocr"):
                continue
            ratio = area_ratio(c_box, e_box)
            if ratio < float(keep_small_inside_large_if_area_ratio_below):
                continue
            if _generic_inside_specific(candidate["label"], existing["label"]) and ioa(c_box, e_box) >= float(generic_inside_specific_ioa_reject):
                reject = True
                break
        if reject:
            debug["dedupe_rejected"] += 1
            continue
        kept.append(candidate)

    if str(final_sort) == "top_to_bottom_left_to_right":
        kept.sort(key=lambda item: (item["box"].y1, item["box"].x1, item["box"].y2, item["box"].x2))

    final_items = [
        {"bbox_2d": norm_box_xyxy(item["box"].as_list(), width, height, int(coordinate_grid)), "label": item["label"]}
        for item in kept
    ]
    debug["final_count"] = len(final_items)
    return dumps_json(final_items), final_items, debug


class FMSBBoxCaptionJSON:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "metadata_json": ("JSON",),
                "qwen_labels": ("STRING", {"default": "", "multiline": True}),
                "image": ("IMAGE",),
                "coordinate_grid": ("INT", {"default": 999, "min": 1, "max": 100000}),
                "use_original_bbox_for_output": ("BOOLEAN", {"default": True}),
                "use_padded_crop_box_for_output": ("BOOLEAN", {"default": False}),
                "strip_quotes": ("BOOLEAN", {"default": True}),
                "strip_period": ("BOOLEAN", {"default": True}),
                "strip_bullet_prefix": ("BOOLEAN", {"default": True}),
                "collapse_whitespace": ("BOOLEAN", {"default": True}),
                "max_label_chars": ("INT", {"default": 80, "min": 1, "max": 1000}),
                "reject_empty_labels": ("BOOLEAN", {"default": True}),
                "reject_generic_unknown": ("BOOLEAN", {"default": True}),
                "fallback_to_label_hint": ("BOOLEAN", {"default": True}),
                "drop_if_no_good_label": ("BOOLEAN", {"default": True}),
                "same_label_iou_reject": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.01}),
                "generic_inside_specific_ioa_reject": ("FLOAT", {"default": 0.90, "min": 0.0, "max": 1.0, "step": 0.01}),
                "keep_ocr_inside_ui": ("BOOLEAN", {"default": True}),
                "keep_small_inside_large_if_area_ratio_below": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 1.0, "step": 0.01}),
                "final_sort": (["top_to_bottom_left_to_right"], {"default": "top_to_bottom_left_to_right"}),
            }
        }

    RETURN_TYPES = ("STRING", "JSON", "JSON")
    RETURN_NAMES = ("json_string", "json_data", "debug_json")
    FUNCTION = "assemble"
    CATEGORY = "fms/unknown-region-caption"

    def assemble(self, metadata_json, qwen_labels, image, **kwargs):
        return assemble_final_json(metadata_json, qwen_labels, image, **kwargs)
