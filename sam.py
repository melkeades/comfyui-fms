from __future__ import annotations

import copy
import importlib.util
import math
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw

try:
    from .fusion import element_category
    from .preview import render_records, save_previews
    from .records import (
        artifact_dir,
        caption_elements,
        clean_caption,
        dumps,
        make_payload,
        payload_records,
        pixel_box_to_yxyx,
        tensor_to_pil,
        write_json,
        yxyx_to_pixel_box,
    )
except ImportError:
    from fusion import element_category
    from preview import render_records, save_previews
    from records import artifact_dir, caption_elements, clean_caption, dumps, make_payload, payload_records, pixel_box_to_yxyx, tensor_to_pil, write_json, yxyx_to_pixel_box


REFINABLE = {
    "person", "face/head", "animal", "vehicle", "glove", "sports pad",
    "microphone", "equipment", "furniture", "product", "surface detail",
    "clothing/accessory", "object",
}
AUDIT_ONLY = {"arm/hand", "leg/foot", "sign/document", "text"}

CONCEPTS = {
    "person": "person",
    "face/head": "face",
    "animal": "animal",
    "vehicle": "vehicle",
    "glove": "glove",
    "sports pad": "protective sports pad",
    "microphone": "microphone",
    "equipment": "equipment",
    "furniture": "furniture",
    "product": "product",
    "surface detail": "graphic",
    "clothing/accessory": "clothing",
}


@dataclass
class SAM3Bundle:
    """Wiring-compatible payload carried through the existing MODEL socket."""

    model: Any
    clip: Any
    checkpoint: str
    image_model: str


def comfy_core_nodes():
    """Return ComfyUI's core nodes module even if this package's nodes.py won the name collision."""
    import nodes

    if hasattr(nodes, "CheckpointLoaderSimple"):
        return nodes
    core_path = Path(__file__).resolve().parents[2] / "nodes.py"
    if not core_path.is_file():
        raise RuntimeError(
            "ComfyUI core nodes.py could not be resolved. Run this node from a ComfyUI installation "
            "or add the ComfyUI root to sys.path before loading SAM3."
        )
    module_name = "_fms_comfy_core_nodes"
    cached = sys.modules.get(module_name)
    if cached is not None and hasattr(cached, "CheckpointLoaderSimple"):
        return cached
    spec = importlib.util.spec_from_file_location(module_name, core_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load ComfyUI core nodes from {core_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "CheckpointLoaderSimple"):
        raise RuntimeError(f"ComfyUI core nodes at {core_path} do not expose CheckpointLoaderSimple")
    return module


def patch_sam3_loader() -> bool:
    import comfy.supported_models as supported_models

    sam3_class = getattr(supported_models, "SAM3", None)
    if sam3_class is None or getattr(sam3_class, "_fms_projection_patch", False):
        return False
    original = sam3_class.process_clip_state_dict

    def without_rectangular_projection(self, state_dict):
        clip_state = original(self, state_dict)
        key = "sam3_clip.transformer.text_projection.weight"
        projection = clip_state.get(key)
        shape = tuple(getattr(projection, "shape", ()))
        if len(shape) == 2 and shape[0] != shape[1]:
            clip_state = dict(clip_state)
            clip_state.pop(key, None)
        return clip_state

    sam3_class.process_clip_state_dict = without_rectangular_projection
    sam3_class._fms_projection_patch = True
    return True


class FMSSAM3ModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        checkpoints = [name for name in folder_paths.get_filename_list("checkpoints") if "sam3" in name.lower()]
        preferred = "sam3.1_multiplex_fp16.safetensors"
        default = preferred if preferred in checkpoints else (checkpoints[0] if checkpoints else preferred)
        return {"required": {"checkpoint": (checkpoints or [preferred], {"default": default})}}

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("SAM3_MODEL",)
    FUNCTION = "load"
    CATEGORY = "fms/vl-caption"

    def load(self, checkpoint):
        patch_sam3_loader()
        model, clip, _vae = comfy_core_nodes().CheckpointLoaderSimple().load_checkpoint(str(checkpoint))
        base = getattr(model, "model", None)
        config = getattr(base, "model_config", None)
        image_model = str(getattr(config, "unet_config", {}).get("image_model") or "")
        if image_model != "SAM31":
            raise RuntimeError(
                f"{checkpoint!r} loaded as {image_model or 'an unknown architecture'}, not SAM3.1. "
                "Select a SAM3.1 Multiplex checkpoint."
            )
        if clip is None:
            raise RuntimeError(
                f"{checkpoint!r} did not provide the SAM3 text encoder. "
                "Use the complete SAM3.1 Multiplex checkpoint, not a detector-only conversion."
            )
        return (SAM3Bundle(model=model, clip=clip, checkpoint=str(checkpoint), image_model=image_model),)


def mask_to_box(mask: torch.Tensor) -> dict[str, float] | None:
    values = mask.detach()
    if values.ndim > 2:
        values = values.squeeze()
    if values.ndim != 2:
        return None
    points = torch.nonzero(values > 0.5, as_tuple=False)
    if points.numel() == 0:
        return None
    y1, x1 = points.min(dim=0).values.tolist()
    y2, x2 = points.max(dim=0).values.tolist()
    return {"x": float(x1), "y": float(y1), "width": float(x2 - x1 + 1), "height": float(y2 - y1 + 1)}


def _area(box: dict[str, Any]) -> float:
    return max(0.0, float(box.get("width") or 0)) * max(0.0, float(box.get("height") or 0))


def _iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    ax1, ay1 = float(a["x"]), float(a["y"])
    ax2, ay2 = ax1 + float(a["width"]), ay1 + float(a["height"])
    bx1, by1 = float(b["x"]), float(b["y"])
    bx2, by2 = bx1 + float(b["width"]), by1 + float(b["height"])
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = _area(a) + _area(b) - inter
    return inter / union if union else 0.0


def _intersection_area(a: dict[str, Any], b: dict[str, Any]) -> float:
    ax1, ay1 = float(a["x"]), float(a["y"])
    ax2, ay2 = ax1 + float(a["width"]), ay1 + float(a["height"])
    bx1, by1 = float(b["x"]), float(b["y"])
    bx2, by2 = bx1 + float(b["width"]), by1 + float(b["height"])
    return max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))


def _box_center(box: dict[str, Any]) -> tuple[float, float]:
    return float(box["x"]) + float(box["width"]) / 2.0, float(box["y"]) + float(box["height"]) / 2.0


def _center_inside(inner: dict[str, Any], outer: dict[str, Any]) -> bool:
    cx, cy = _box_center(inner)
    return (
        float(outer["x"]) <= cx <= float(outer["x"]) + float(outer["width"])
        and float(outer["y"]) <= cy <= float(outer["y"]) + float(outer["height"])
    )


def _union_box(a: dict[str, Any], b: dict[str, Any]) -> dict[str, float]:
    x1, y1 = min(float(a["x"]), float(b["x"])), min(float(a["y"]), float(b["y"]))
    x2 = max(float(a["x"]) + float(a["width"]), float(b["x"]) + float(b["width"]))
    y2 = max(float(a["y"]) + float(a["height"]), float(b["y"]) + float(b["height"]))
    return {"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1}


def detection_concept(element: dict[str, Any]) -> str:
    """Return a short, image-only SAM concept from the canonical element."""
    category = element_category(element)
    label = str(element.get("desc") or element.get("label") or "").lower().strip()
    if category == "face/head":
        return "head" if re.search(r"\bhead\b", label) and not re.search(r"\bface\b", label) else "face"
    if category == "microphone" and re.search(r"\bstand\b", label):
        return "microphone stand"
    if category == "equipment":
        match = re.search(r"\b([a-z]+\s+)?(equipment rack|machine|apparatus)\b", label)
        if match:
            return match.group(0).strip()
    if category in CONCEPTS:
        return CONCEPTS[category]

    phrase = re.split(
        r"\b(?:with|wearing|holding|positioned|showing|covering)\b|"
        r"\b(?:in|on|at|along|near|beside|behind|against|from)\s+(?:the\s+)?|[,;]",
        label,
        maxsplit=1,
    )[0]
    phrase = re.sub(r"^(?:a|an|the)\s+", "", phrase).strip()
    phrase = re.sub(
        r"^(?:(?:large|small|"
        r"overexposed|blurred|blurry|washed-out|visible|partial|partially)\s+)+",
        "",
        phrase,
    )
    words = re.findall(r"[a-z0-9-]+", phrase)
    return " ".join(words[-4:]) if words else "object"


def expanded_search_box(box: dict[str, Any], width: int, height: int, minimum_padding: int) -> dict[str, float]:
    """Build a relative fallback search region; the legacy pixel value is a floor only."""
    pad_x = max(float(minimum_padding), float(box["width"]) * 0.40, float(width) * 0.03)
    pad_y = max(float(minimum_padding), float(box["height"]) * 0.40, float(height) * 0.03)
    x1, y1 = max(0.0, float(box["x"]) - pad_x), max(0.0, float(box["y"]) - pad_y)
    x2 = min(float(width), float(box["x"]) + float(box["width"]) + pad_x)
    y2 = min(float(height), float(box["y"]) + float(box["height"]) + pad_y)
    return {"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1}


def association_metrics(
    original: dict[str, Any],
    candidate: dict[str, Any],
    image_width: int,
    image_height: int,
    detector_score: float,
    owned_detail_boxes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    inter = _intersection_area(original, candidate)
    iou = _iou(original, candidate)
    original_coverage = inter / max(1.0, _area(original))
    candidate_coverage = inter / max(1.0, _area(candidate))
    ocx, ocy = _box_center(original)
    ccx, ccy = _box_center(candidate)
    reference = max(
        math.hypot(float(original["width"]), float(original["height"])),
        math.hypot(float(candidate["width"]), float(candidate["height"])),
        math.hypot(image_width, image_height) * 0.05,
    )
    center_distance_norm = math.hypot(ccx - ocx, ccy - ocy) / reference
    proximity = max(0.0, 1.0 - center_distance_norm)
    area_ratio = _area(candidate) / max(1.0, _area(original))
    scale_penalty = min(1.0, abs(math.log2(max(area_ratio, 1e-6))) / 4.0)
    owned = owned_detail_boxes or []
    owner_support = sum(_center_inside(detail, candidate) for detail in owned) / len(owned) if owned else 0.0
    score = (
        0.32 * iou
        + 0.18 * original_coverage
        + 0.12 * candidate_coverage
        + 0.14 * proximity
        + 0.14 * float(detector_score)
        + 0.18 * owner_support
        - 0.08 * scale_penalty
    )
    return {
        "score": round(score, 6),
        "iou": round(iou, 6),
        "original_coverage": round(original_coverage, 6),
        "candidate_coverage": round(candidate_coverage, 6),
        "center_distance_norm": round(center_distance_norm, 6),
        "area_ratio": round(area_ratio, 6),
        "owner_support": round(owner_support, 6),
    }


def associate_candidates(
    targets: list[dict[str, Any]], candidates: list[dict[str, Any]], image_width: int, image_height: int
) -> list[dict[str, Any]]:
    """Maximum-score one-to-one assignment without an optional scipy dependency."""
    if not targets:
        return []
    if not candidates:
        return [{"candidate_index": None, "metrics": {}, "ambiguity_margin": 0.0} for _ in targets]
    matrix = [
        [
            association_metrics(
                target["original_bbox"],
                candidate["bbox"],
                image_width,
                image_height,
                float(candidate.get("score") or 0.0),
                target.get("owned_detail_bboxes"),
            )
            for candidate in candidates
        ]
        for target in targets
    ]

    @lru_cache(maxsize=None)
    def solve(target_index: int, used_mask: int) -> tuple[float, tuple[int | None, ...]]:
        if target_index >= len(targets):
            return 0.0, ()
        best_score, best_assignment = solve(target_index + 1, used_mask)
        best_assignment = (None,) + best_assignment
        for candidate_index in range(len(candidates)):
            if used_mask & (1 << candidate_index):
                continue
            tail_score, tail_assignment = solve(target_index + 1, used_mask | (1 << candidate_index))
            total = float(matrix[target_index][candidate_index]["score"]) + tail_score
            if total > best_score:
                best_score = total
                best_assignment = (candidate_index,) + tail_assignment
        return best_score, best_assignment

    _, assignment = solve(0, 0)
    results = []
    for target_index, candidate_index in enumerate(assignment):
        if candidate_index is None:
            results.append({"candidate_index": None, "metrics": {}, "ambiguity_margin": 0.0})
            continue
        assigned_score = float(matrix[target_index][candidate_index]["score"])
        alternatives = [float(item["score"]) for idx, item in enumerate(matrix[target_index]) if idx != candidate_index]
        margin = assigned_score - max(alternatives) if alternatives else assigned_score
        results.append({
            "candidate_index": candidate_index,
            "metrics": matrix[target_index][candidate_index],
            "ambiguity_margin": round(margin, 6),
            "candidate_scores": [round(float(item["score"]), 6) for item in matrix[target_index]],
        })
    return results


def peer_candidates_collapse_topology(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """Detect when peer proposals collapse previously distinct instances."""
    if left.get("concept") != right.get("concept"):
        return False
    left_candidate = (left.get("candidate") or {}).get("bbox")
    right_candidate = (right.get("candidate") or {}).get("bbox")
    if not isinstance(left_candidate, dict) or not isinstance(right_candidate, dict):
        return False
    candidate_iou = _iou(left_candidate, right_candidate)
    if candidate_iou >= 0.85:
        return True
    if left.get("concept") != "person" or candidate_iou < 0.72:
        return False
    left_original, right_original = left.get("original_bbox"), right.get("original_bbox")
    if not isinstance(left_original, dict) or not isinstance(right_original, dict):
        return False
    return candidate_iou - _iou(left_original, right_original) >= 0.25


def recovery_candidate_acceptable(
    candidate: dict[str, Any],
    target: dict[str, Any],
    image_width: int,
    image_height: int,
    association: dict[str, Any],
    group_size: int,
) -> tuple[bool, str, dict[str, Any]]:
    original = target["original_bbox"]
    policy = target["policy"]
    metrics = dict(association.get("metrics") or {})
    metrics["ambiguity_margin"] = float(association.get("ambiguity_margin") or 0.0)
    metrics["detector_score"] = round(float(candidate.get("score") or 0.0), 6)
    candidate_box = candidate["bbox"]
    image_area = max(1.0, image_width * image_height)
    candidate_image_ratio = _area(candidate_box) / image_area
    metrics["area_ratio"] = round(_area(candidate_box) / max(1.0, _area(original)), 6)
    metrics["candidate_image_ratio"] = round(candidate_image_ratio, 6)
    edge_delta = max(
        abs(float(candidate_box["x"]) - float(original["x"])),
        abs(float(candidate_box["y"]) - float(original["y"])),
        abs(float(candidate_box["x"]) + float(candidate_box["width"]) - float(original["x"]) - float(original["width"])),
        abs(float(candidate_box["y"]) + float(candidate_box["height"]) - float(original["y"]) - float(original["height"])),
    )
    metrics["edge_delta_px"] = round(edge_delta, 3)
    if edge_delta < max(2.0, min(float(original["width"]), float(original["height"])) * 0.025):
        return False, "detector candidate does not materially change the box", metrics
    if float(metrics.get("score") or 0.0) < 0.20:
        return False, "detector candidate has weak association with the canonical element", metrics
    related = (
        float(metrics.get("iou") or 0.0) >= 0.06
        or _center_inside(original, candidate_box)
        or _center_inside(candidate_box, original)
        or float(metrics.get("center_distance_norm") or 99.0) <= 0.80
    )
    if not related:
        return False, "detector candidate is spatially unrelated to the canonical element", metrics
    if group_size > 1 and float(metrics["ambiguity_margin"]) < 0.02 and float(metrics.get("iou") or 0.0) < 0.25:
        return False, "detector instance assignment is ambiguous", metrics
    category = str(policy.get("category") or "object")
    if category not in {"person", "animal"} and candidate_image_ratio > 0.85:
        return False, "non-subject candidate is implausibly broad", metrics
    if category not in {"person", "animal", "face/head"} and float(metrics["area_ratio"]) > 8.0:
        return False, "non-subject candidate expands more than 8x", metrics
    if (
        category == "face/head"
        and float(metrics["area_ratio"]) > 4.0
        and (float(metrics["detector_score"]) < 0.60 or float(metrics.get("iou") or 0.0) < 0.10)
    ):
        return False, "large face/head expansion lacks detector confidence or overlap", metrics
    if category == "person":
        if group_size > 1 and float(metrics["area_ratio"]) > 1.25 and float(metrics["detector_score"]) < 0.80:
            return False, "crowded-person expansion requires stronger detector confidence", metrics
        if float(candidate_box["height"]) < float(original["height"]) * 0.35 and _area(original) / image_area > 0.05:
            return False, "person candidate appears to be only a body fragment", metrics
        owned = target.get("owned_detail_bboxes") or []
        missing = [index for index, detail in enumerate(owned) if not _center_inside(detail, candidate_box)]
        metrics["owned_detail_count"] = len(owned)
        metrics["missing_owned_detail_indices"] = missing
        if missing:
            return False, "person candidate excludes an owned face/limb/detail", metrics
    return True, "accepted concept-detector recovery candidate", metrics


def target_policy(element: dict[str, Any], route: str, box: dict[str, Any], width: int, height: int) -> dict[str, Any]:
    category = element_category(element)
    label = str(element.get("desc") or element.get("text") or "")
    image_area = max(1.0, width * height)
    area_ratio = _area(box) / image_area
    width_ratio = box["width"] / max(1, width)
    height_ratio = box["height"] / max(1, height)
    if element.get("type") != "obj":
        return {"policy": "audit_only", "category": category, "reason": "text/non-object target"}
    if category in AUDIT_ONLY or category not in REFINABLE:
        return {"policy": "audit_only", "category": category, "reason": f"{category} remains audit-only"}
    partial_subject = bool(re.search(
        r"\b(?:partially|partly)\s+(?:visible|obscured|occluded|hidden)|"
        r"\bmostly\s+(?:obscured|occluded|hidden)|\bonly\s+part\s+of\b",
        label,
        re.IGNORECASE,
    ))
    if partial_subject and category in {"person", "animal"}:
        return {"policy": "audit_only", "category": category, "reason": "partial/occluded subject scope remains Qwen-owned"}
    scope_head = re.split(r"[,;]|\b(?:with|wearing|holding)\b", label, maxsplit=1, flags=re.IGNORECASE)[0]
    part_like = bool(re.search(
        r"\b(?:top|bottom|edge|corner|tip|section|part|portion|detail|region|area)\b",
        scope_head,
        re.IGNORECASE,
    ))
    text_carrier_detail = bool(re.search(
        r"\b(?:text|word|lettering|logo|graphic|print|printed)\b.*\b(?:on|across|over)\b",
        label,
        re.IGNORECASE,
    ))
    if (part_like or text_carrier_detail or category == "surface detail") and category not in {"person", "face/head", "animal"}:
        return {"policy": "audit_only", "category": category, "reason": "object-part target has no stable full-object concept extent"}
    degraded = bool(re.search(r"\b(blur|blurry|blurred|motion|streak|indistinct|overexposed|glare|washed out)\b", label, re.IGNORECASE))
    person_like = category in {"person", "face/head", "animal"}
    if person_like:
        if area_ratio > 0.95 or (width_ratio > 0.98 and height_ratio > 0.98):
            return {"policy": "audit_only", "category": category, "reason": "person/animal target is effectively full-frame"}
    elif area_ratio > 0.70 or (width_ratio > 0.92 and height_ratio > 0.92):
        return {"policy": "audit_only", "category": category, "reason": "object target is too broad for bbox refinement"}
    return {
        "policy": "refine",
        "category": category,
        "reason": "visible person/object target",
        "area_ratio": area_ratio,
        "degraded_target": degraded,
        "anchor_role": element.get("fusion_role"),
    }


def candidate_acceptable(candidate: dict[str, Any], original: dict[str, Any], image_width: int, image_height: int, policy: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    if policy.get("policy") != "refine":
        return False, str(policy.get("reason") or "audit-only"), {"policy": policy.get("policy")}
    original_area = max(1.0, _area(original))
    candidate_area = max(1.0, _area(candidate))
    area_ratio = candidate_area / original_area
    iou = _iou(candidate, original)
    ow, oh = max(1.0, original["width"]), max(1.0, original["height"])
    smaller = min(ow, oh)
    narrow = original_area / max(1.0, image_width * image_height) <= 0.04 or smaller <= min(image_width, image_height) * 0.08 or smaller / max(ow, oh) <= 0.35
    ox1, oy1 = original["x"], original["y"]
    ox2, oy2 = ox1 + ow, oy1 + oh
    cx1, cy1 = candidate["x"], candidate["y"]
    cx2, cy2 = cx1 + candidate["width"], cy1 + candidate["height"]
    ccx, ccy = (cx1 + cx2) / 2, (cy1 + cy2) / 2
    center_inside = ox1 <= ccx <= ox2 and oy1 <= ccy <= oy2
    ocx, ocy = (ox1 + ox2) / 2, (oy1 + oy2) / 2
    center_distance = ((ccx - ocx) ** 2 + (ccy - ocy) ** 2) ** 0.5
    horizontal_overlap = max(0.0, min(ox2, cx2) - max(ox1, cx1)) / ow
    vertical_overlap = max(0.0, min(oy2, cy2) - max(oy1, cy1)) / oh
    long_axis_overlap = vertical_overlap if oh >= ow else horizontal_overlap
    edge_delta = max(abs(cx1 - ox1), abs(cx2 - ox2), abs(cy1 - oy1), abs(cy2 - oy2))
    useful = edge_delta >= max(2.0, smaller * 0.03)
    inward_left = max(0.0, cx1 - ox1) / ow
    inward_right = max(0.0, ox2 - cx2) / ow
    inward_top = max(0.0, cy1 - oy1) / oh
    inward_bottom = max(0.0, oy2 - cy2) / oh
    metrics = {
        "iou": round(iou, 6), "area_ratio": round(area_ratio, 6), "center_inside_original": center_inside,
        "center_distance_px": round(center_distance, 3), "narrow_or_small": narrow,
        "horizontal_overlap": round(horizontal_overlap, 6), "vertical_overlap": round(vertical_overlap, 6),
        "useful_edge_delta": useful,
    }
    if not 0.60 <= area_ratio <= 1.30:
        return False, "candidate area ratio outside 0.60..1.30", metrics
    if not useful:
        return False, "candidate edge delta too small", metrics
    if not center_inside and not (narrow and center_distance <= smaller):
        return False, "candidate center moved too far", metrics
    if narrow:
        if long_axis_overlap < 0.60:
            return False, "narrow candidate has insufficient long-axis overlap", metrics
        if oh >= ow and (inward_top > 0.20 or inward_bottom > 0.20):
            return False, "narrow vertical candidate moved inward on major axis", metrics
        if ow > oh and (inward_left > 0.20 or inward_right > 0.20):
            return False, "narrow horizontal candidate moved inward on major axis", metrics
        return True, "accepted compact narrow SAM candidate", metrics
    if iou < 0.55:
        return False, "candidate IoU below 0.55", metrics
    inward_limit = 0.30 if policy.get("category") in {"person", "face/head", "animal"} else 0.20
    metrics["inward_limit"] = inward_limit
    if max(inward_left, inward_right, inward_top, inward_bottom) > inward_limit:
        return False, "candidate moved too far inward", metrics
    return True, "accepted compact SAM candidate", metrics


def padded_box(box: dict[str, Any], width: int, height: int, padding: int) -> dict[str, float]:
    x1, y1 = max(0.0, box["x"] - padding), max(0.0, box["y"] - padding)
    x2 = min(float(width), box["x"] + box["width"] + padding)
    y2 = min(float(height), box["y"] + box["height"] + padding)
    return {"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1}


def _panel(
    image: torch.Tensor,
    original: dict[str, Any],
    candidate: dict[str, Any] | None,
    path: Path,
    detector_box: dict[str, Any] | None = None,
    label: str = "",
) -> None:
    pil = tensor_to_pil(image)
    draw = ImageDraw.Draw(pil)
    draw.rectangle((original["x"], original["y"], original["x"] + original["width"], original["y"] + original["height"]), outline=(255, 80, 80), width=3)
    if detector_box:
        draw.rectangle(
            (
                detector_box["x"], detector_box["y"],
                detector_box["x"] + detector_box["width"], detector_box["y"] + detector_box["height"],
            ),
            outline=(80, 170, 255), width=2,
        )
    if candidate:
        draw.rectangle((candidate["x"], candidate["y"], candidate["x"] + candidate["width"], candidate["y"] + candidate["height"]), outline=(80, 255, 100), width=3)
    if label:
        draw.text((4, 4), label, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    pil.save(path)


def _save_mask(mask: torch.Tensor | None, path: Path) -> None:
    if not isinstance(mask, torch.Tensor):
        return
    values = mask.detach().float().squeeze().clamp(0, 1).mul(255).byte().cpu().numpy()
    if values.ndim != 2:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(values, mode="L").save(path)


def _serializable_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in candidate.items() if key != "mask"}


def run_sam_masks(model: Any, image: torch.Tensor, boxes: list[dict[str, float]], threshold: float, refine_iterations: int) -> torch.Tensor:
    """Legacy box-only adapter retained for compatibility and focused unit tests."""
    from comfy_extras import nodes_sam3

    output = nodes_sam3.SAM3_Detect.execute(
        model=model,
        image=image,
        bboxes=boxes,
        threshold=float(threshold),
        refine_iterations=int(refine_iterations),
        individual_masks=True,
    )
    return output.result[0]


class SAM3DetectionRuntime:
    def segment_boxes(
        self,
        bundle: Any,
        image: torch.Tensor,
        boxes: list[dict[str, float]],
        threshold: float,
        refine_iterations: int,
    ) -> list[dict[str, Any]]:
        """Segment one specific instance per visual box prompt."""
        if not isinstance(bundle, SAM3Bundle):
            raise RuntimeError(
                "SAM3 box segmentation requires the MODEL payload from FMSSAM3ModelLoader. "
                "Reconnect the existing loader output so SAM3.1 is available."
            )
        from comfy_extras import nodes_sam3

        output = nodes_sam3.SAM3_Detect.execute(
            model=bundle.model,
            image=image,
            bboxes=boxes,
            threshold=float(threshold),
            refine_iterations=int(refine_iterations),
            individual_masks=True,
        )
        masks = output.result[0]
        results: list[dict[str, Any]] = []
        for index, original in enumerate(boxes):
            mask = masks[index] if isinstance(masks, torch.Tensor) and index < int(masks.shape[0]) else None
            mask_box = mask_to_box(mask) if isinstance(mask, torch.Tensor) else None
            original_box = {key: float(original[key]) for key in ("x", "y", "width", "height")}
            results.append({
                "candidate_index": index,
                "concept": "visual box prompt",
                "score": 1.0,
                "detector_bbox": original_box,
                "mask_bbox": mask_box,
                "bbox": mask_box or original_box,
                "mask": mask,
            })
        return results

    def detect(
        self,
        bundle: Any,
        image: torch.Tensor,
        concept: str,
        threshold: float,
        refine_iterations: int,
        max_detections: int,
        search_boxes: list[dict[str, float]] | None = None,
    ) -> list[dict[str, Any]]:
        if not isinstance(bundle, SAM3Bundle):
            raise RuntimeError(
                "SAM3 concept detection requires the MODEL payload from FMSSAM3ModelLoader. "
                "Reconnect the existing loader output so both SAM3.1 and its CLIP encoder are available."
            )
        from comfy_extras import nodes_sam3

        prompt = f"{concept}:{max(1, int(max_detections))}"
        conditioning = comfy_core_nodes().CLIPTextEncode().encode(bundle.clip, prompt)[0]
        output = nodes_sam3.SAM3_Detect.execute(
            model=bundle.model,
            image=image,
            conditioning=conditioning,
            bboxes=search_boxes,
            threshold=float(threshold),
            refine_iterations=int(refine_iterations),
            individual_masks=True,
        )
        masks, per_image_boxes = output.result
        detector_boxes = per_image_boxes[0] if per_image_boxes and isinstance(per_image_boxes[0], list) else per_image_boxes
        results: list[dict[str, Any]] = []
        for index, detector_box in enumerate(detector_boxes or []):
            detector_box = {key: float(detector_box[key]) for key in ("x", "y", "width", "height", "score") if key in detector_box}
            mask = masks[index] if isinstance(masks, torch.Tensor) and index < int(masks.shape[0]) else None
            mask_box = mask_to_box(mask) if isinstance(mask, torch.Tensor) else None
            final_box = mask_box or {key: detector_box[key] for key in ("x", "y", "width", "height")}
            results.append({
                "candidate_index": index,
                "concept": concept,
                "score": float(detector_box.get("score") or 0.0),
                "detector_bbox": {key: detector_box[key] for key in ("x", "y", "width", "height")},
                "mask_bbox": mask_box,
                "bbox": final_box,
                "mask": mask,
            })
        return results


class FMSSAM3BBoxCorrect:
    runtime = SAM3DetectionRuntime()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "ocr_records_json": ("STRING", {"forceInput": True}),
                "sam3_model": ("MODEL",),
                "threshold": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01}),
                "refine_iterations": ("INT", {"default": 2, "min": 0, "max": 5}),
                "photo_padding": ("INT", {"default": 4, "min": 0, "max": 128}),
                "design_padding": ("INT", {"default": 20, "min": 0, "max": 128}),
                "output_dir": ("STRING", {"default": "_artifacts/vl_pipeline"}),
            },
            "optional": {"run_name": ("STRING", {"default": ""})},
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("FINAL_RECORDS_JSON", "FINAL_CAPTIONS_JSON", "SAM_AUDIT_JSON", "PREVIEW", "OUTPUT_DIR")
    FUNCTION = "run"
    CATEGORY = "fms/vl-caption"

    def run(self, images, ocr_records_json, sam3_model, threshold, refine_iterations, photo_padding, design_padding, output_dir, run_name=""):
        records = payload_records(ocr_records_json)
        by_index = {int(item.get("index", idx)): copy.deepcopy(item) for idx, item in enumerate(records)}
        out_dir = artifact_dir(output_dir, run_name, "05-sam3")
        output_records, audit_items = [], []
        for index in range(int(images.shape[0])):
            image = images[index : index + 1]
            height, width = int(image.shape[1]), int(image.shape[2])
            record = by_index.get(index, {"index": index, "caption": {}})
            caption = record.get("caption") if isinstance(record.get("caption"), dict) else {}
            elements = caption_elements(caption)
            element_boxes: dict[str, dict[str, float]] = {}
            for element in elements:
                pixel_box = yxyx_to_pixel_box(element.get("bbox"), width, height)
                if pixel_box is not None and element.get("element_id"):
                    element_boxes[str(element["element_id"])] = pixel_box

            targets, prompt_targets = [], []
            for element_index, element in enumerate(elements):
                original = yxyx_to_pixel_box(element.get("bbox"), width, height)
                if original is None:
                    continue
                policy = target_policy(element, str(record.get("route") or "photo"), original, width, height)
                element_id = element.get("element_id")
                owned_detail_boxes = [
                    element_boxes[str(child.get("element_id"))]
                    for child in elements
                    if element_id
                    and child.get("owner_id") == element_id
                    and child.get("element_id")
                    and str(child.get("element_id")) in element_boxes
                ]
                target = {
                    "element_index": element_index,
                    "element_id": element_id,
                    "label": element.get("text") or element.get("desc"),
                    "original_bbox": original,
                    "policy": policy,
                    "concept": detection_concept(element),
                    "owned_detail_bboxes": owned_detail_boxes,
                }
                targets.append(target)
                if policy["policy"] == "refine":
                    target["prompt_index"] = len(prompt_targets)
                    prompt_targets.append(target)

            groups: dict[str, list[dict[str, Any]]] = {}
            for target in prompt_targets:
                groups.setdefault(str(target["concept"]), []).append(target)
            decision_map: dict[int, dict[str, Any]] = {}
            detection_audit: list[dict[str, Any]] = []
            sam_errors: list[str] = []

            for target_index, target in enumerate(targets):
                if target["policy"]["policy"] != "refine":
                    decision_map[target_index] = {
                        "target_index": target_index,
                        **target,
                        "status": "kept-original",
                        "reason": target["policy"]["reason"],
                        "mode": "audit-only",
                    }

            def prepare_candidates(candidates: list[dict[str, Any]], group: list[dict[str, Any]]) -> list[dict[str, Any]]:
                categories = {str(target["policy"].get("category") or "") for target in group}
                if categories & {"person", "animal"}:
                    for candidate in candidates:
                        if candidate.get("mask_bbox") and candidate.get("detector_bbox"):
                            candidate["bbox"] = _union_box(candidate["detector_bbox"], candidate["mask_bbox"])
                return candidates

            def save_detection_call(mode: str, concept: str, candidates: list[dict[str, Any]], suffix: str = "") -> None:
                safe_concept = re.sub(r"[^A-Za-z0-9._-]+", "_", concept)
                call_index = len(detection_audit)
                serial = []
                for candidate_index, candidate in enumerate(candidates):
                    mask_path = out_dir / f"{index:04d}" / "detections" / f"{call_index:03d}-{mode}-{safe_concept}{suffix}-{candidate_index:02d}-mask.png"
                    _save_mask(candidate.get("mask"), mask_path)
                    item = _serializable_candidate(candidate)
                    if mask_path.is_file():
                        item["mask_artifact"] = str(mask_path)
                    serial.append(item)
                detection_audit.append({"mode": mode, "concept": concept, "suffix": suffix, "candidates": serial})

            box_prompt_mode = callable(getattr(self.runtime, "segment_boxes", None))
            groups_to_run = groups
            if box_prompt_mode:
                groups_to_run = {}
                box_candidates: list[dict[str, Any]] = []
                try:
                    box_candidates = self.runtime.segment_boxes(
                        sam3_model,
                        image,
                        [target["original_bbox"] for target in prompt_targets],
                        float(threshold),
                        int(refine_iterations),
                    )
                    save_detection_call("visual-box-prompt", "specific instance", box_candidates)
                except Exception as exc:
                    sam_errors.append(f"visual box prompts: {exc}")
                    detection_audit.append({
                        "mode": "visual-box-prompt",
                        "concept": "specific instance",
                        "error": str(exc),
                        "candidates": [],
                    })

                for prompt_index, target in enumerate(prompt_targets):
                    target_index = targets.index(target)
                    candidate = box_candidates[prompt_index] if prompt_index < len(box_candidates) else None
                    accepted, reason, metrics = False, "SAM3 returned no mask for the visual box prompt", {}
                    if candidate is not None:
                        accepted, reason, metrics = candidate_acceptable(
                            candidate["bbox"],
                            target["original_bbox"],
                            width,
                            height,
                            target["policy"],
                        )
                    decision_map[target_index] = {
                        "target_index": target_index,
                        **target,
                        "status": "accepted" if accepted else "kept-original",
                        "reason": reason,
                        "mode": "visual-box-prompt" if accepted else "rejected-box-prompt",
                        "candidate": _serializable_candidate(candidate) if candidate is not None else None,
                        "metrics": metrics,
                        "association": {},
                        "attempts": [{
                            "mode": "visual-box-prompt",
                            "candidate": _serializable_candidate(candidate) if candidate is not None else None,
                            "accepted": accepted,
                            "reason": reason,
                        }],
                        "_mask": candidate.get("mask") if candidate is not None else None,
                    }

            for concept, group in groups_to_run.items():
                max_detections = min(12, max(4, len(group) * 2 + 2))
                try:
                    candidates = self.runtime.detect(
                        sam3_model, image, concept, float(threshold), int(refine_iterations), max_detections,
                    )
                    candidates = prepare_candidates(candidates, group)
                    save_detection_call("full-image", concept, candidates)
                except Exception as exc:
                    message = f"{concept}: {exc}"
                    sam_errors.append(message)
                    candidates = []
                    detection_audit.append({"mode": "full-image", "concept": concept, "error": str(exc), "candidates": []})

                assignments = associate_candidates(group, candidates, width, height)
                for group_index, (target, association) in enumerate(zip(group, assignments)):
                    target_index = targets.index(target)
                    candidate_index = association.get("candidate_index")
                    candidate = candidates[int(candidate_index)] if candidate_index is not None else None
                    attempts: list[dict[str, Any]] = []
                    selected_mode = "full-image"
                    accepted, reason, metrics = False, "SAM3 detected no matching concept instance", {}
                    if candidate is not None:
                        accepted, reason, metrics = recovery_candidate_acceptable(
                            candidate, target, width, height, association, len(group),
                        )
                        attempts.append({
                            "mode": "full-image",
                            "candidate": _serializable_candidate(candidate),
                            "association": association,
                            "accepted": accepted,
                            "reason": reason,
                        })

                    if not accepted:
                        minimum_padding = int(photo_padding if str(record.get("route")) == "photo" else design_padding)
                        search_box = expanded_search_box(target["original_bbox"], width, height, minimum_padding)
                        try:
                            fallback_candidates = self.runtime.detect(
                                sam3_model,
                                image,
                                concept,
                                float(threshold),
                                int(refine_iterations),
                                min(8, max(4, len(group) + 2)),
                                [search_box],
                            )
                            fallback_candidates = prepare_candidates(fallback_candidates, [target])
                            save_detection_call("geometric-fallback", concept, fallback_candidates, f"-{group_index:02d}")
                            fallback_assignments = associate_candidates([target], fallback_candidates, width, height)
                            fallback_association = fallback_assignments[0]
                            fallback_index = fallback_association.get("candidate_index")
                            if fallback_index is not None:
                                fallback_candidate = fallback_candidates[int(fallback_index)]
                                fallback_accepted, fallback_reason, fallback_metrics = recovery_candidate_acceptable(
                                    fallback_candidate, target, width, height, fallback_association, len(group),
                                )
                                attempts.append({
                                    "mode": "geometric-fallback",
                                    "search_bbox": search_box,
                                    "candidate": _serializable_candidate(fallback_candidate),
                                    "association": fallback_association,
                                    "accepted": fallback_accepted,
                                    "reason": fallback_reason,
                                })
                                if fallback_accepted:
                                    candidate, association = fallback_candidate, fallback_association
                                    accepted, reason, metrics = fallback_accepted, fallback_reason, fallback_metrics
                                    selected_mode = "geometric-fallback"
                                else:
                                    reason, metrics = fallback_reason, fallback_metrics
                            elif candidate is None:
                                reason = "SAM3 found no concept instance in the full image or expanded fallback region"
                        except Exception as exc:
                            sam_errors.append(f"{concept} fallback: {exc}")
                            attempts.append({"mode": "geometric-fallback", "search_bbox": search_box, "error": str(exc)})

                    decision_map[target_index] = {
                        "target_index": target_index,
                        **target,
                        "status": "accepted" if accepted else "kept-original",
                        "reason": reason,
                        "mode": selected_mode if accepted else "rejected",
                        "candidate": _serializable_candidate(candidate) if candidate is not None else None,
                        "metrics": metrics,
                        "association": association,
                        "attempts": attempts,
                        "_mask": candidate.get("mask") if candidate is not None else None,
                    }

            # A single detected instance may not replace two peer elements of the same concept.
            accepted_decisions = [item for item in decision_map.values() if item.get("status") == "accepted" and item.get("candidate")]
            for left_index, left in enumerate(accepted_decisions):
                for right in accepted_decisions[left_index + 1:]:
                    if not peer_candidates_collapse_topology(left, right):
                        continue
                    left_score = float((left.get("metrics") or {}).get("score") or 0.0)
                    right_score = float((right.get("metrics") or {}).get("score") or 0.0)
                    loser = right if left_score >= right_score else left
                    loser.update(
                        status="kept-original",
                        reason="detector proposal would collapse a spatially distinct peer instance",
                        mode="rejected-peer-collapse",
                    )

            decisions = []
            for target_index, target in enumerate(targets):
                decision = decision_map[target_index]
                candidate_data = decision.get("candidate") or {}
                candidate_box = candidate_data.get("bbox")
                if decision.get("status") == "accepted" and candidate_box:
                    element = elements[int(target["element_index"])]
                    element["bbox"] = pixel_box_to_yxyx(candidate_box, width, height)
                    element["sam_refined"] = True
                    element["sam_bbox_px"] = candidate_box
                safe_label = re.sub(r"[^A-Za-z0-9._-]+", "_", str(target["policy"].get("category") or "object"))
                _panel(
                    image,
                    target["original_bbox"],
                    candidate_box,
                    out_dir / f"{index:04d}" / "decision-panels" / f"{target_index:03d}-{safe_label}.png",
                    candidate_data.get("detector_bbox"),
                    f"{decision.get('status')} | {target.get('concept')}",
                )
                _save_mask(decision.pop("_mask", None), out_dir / f"{index:04d}" / "selected-masks" / f"{target_index:03d}-{safe_label}.png")
                decisions.append(decision)
            record["stage"] = "sam3"
            record["caption"] = caption
            record["sam"] = {
                "architecture": "SAM31",
                "mode": "visual-box-prompt-refinement" if box_prompt_mode else "concept-detection-association-refinement",
                "target_count": len(targets),
                "refine_count": len(prompt_targets),
                "discovery_prompt_count": 0 if box_prompt_mode else len(groups),
                "accepted_count": sum(item["status"] == "accepted" for item in decisions),
                "error": "; ".join(dict.fromkeys(sam_errors)),
                "legacy_padding_role": "minimum expanded-fallback padding only",
                "detections": detection_audit,
                "decisions": decisions,
            }
            output_records.append(record)
            audit_items.append({"index": index, **record["sam"]})
            write_json(out_dir / f"{index:04d}" / "record.json", record)
            write_json(out_dir / f"{index:04d}" / "decisions.json", record["sam"])
            write_json(out_dir / f"{index:04d}" / "detections.json", {"items": detection_audit})
        try:
            import comfy.model_management as model_management
            model_management.unload_all_models()
            model_management.soft_empty_cache()
        except Exception:
            pass
        payload = make_payload(output_records, "sam3", out_dir)
        clean_payload = {"schema_version": "fms-caption-v1", "items": [{"index": item.get("index"), "route": item.get("route"), "caption": clean_caption(item.get("caption") or {})} for item in output_records]}
        audit_payload = {"schema_version": "fms-caption-v1", "stage": "sam3", "items": audit_items}
        previews = render_records(images, output_records, "sam3")
        save_previews(previews, out_dir, "final")
        write_json(out_dir / "records.json", payload)
        write_json(out_dir / "final-captions.json", clean_payload)
        write_json(out_dir / "sam-decisions.json", audit_payload)
        return dumps(payload), dumps(clean_payload), dumps(audit_payload), previews, str(out_dir)
