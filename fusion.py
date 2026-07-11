from __future__ import annotations

import copy
import re
from typing import Any

import torch

try:
    from .preview import render_records, save_previews
    from .records import (
        artifact_dir,
        box_area,
        box_overlap,
        caption_elements,
        dumps,
        make_payload,
        payload_records,
        write_json,
    )
except ImportError:
    from preview import render_records, save_previews
    from records import artifact_dir, box_area, box_overlap, caption_elements, dumps, make_payload, payload_records, write_json


CATEGORY_PATTERNS = [
    ("face/head", r"\b(face|head|hair)\b"),
    ("arm/hand", r"\b(arm|hand|finger|wrist)\b"),
    ("leg/foot", r"\b(leg|foot|feet|ankle|shin|calf|thigh|toe)\b"),
    ("surface detail", r"\b(graphic|pattern|emblem|marking|print)\b"),
    ("clothing/accessory", r"\b(shirt|jacket|coat|dress|skirt|pants|trousers|shoe|garment|fabric|scarf|hat|clothing|accessory)\b"),
    ("glove", r"\b(glove|hand wrap)\b"),
    ("sports pad", r"\b(pad|shin guard|headguard)\b"),
    ("microphone", r"\bmicrophone\b"),
    ("person", r"\b(person|people|woman|man|human|adult|child|boy|girl|baby|athlete|performer|figure|bride|groom|couple|family|crowd|group)\b"),
    ("equipment", r"\b(equipment|rack|machine|apparatus)\b"),
    ("furniture", r"\b(chair|table|desk|cabinet|shelf|furniture|sofa)\b"),
    ("product", r"\b(product|package|bottle|box|device|phone|camera)\b"),
    ("sign/document", r"\b(sign|screen|document|poster|page|label|banner)\b"),
    ("animal", r"\b(animal|dog|cat|bird|horse|fish)\b"),
    ("vehicle", r"\b(vehicle|car|truck|bus|train|bicycle|motorcycle)\b"),
]


NESTED_DETAIL_CATEGORIES = {
    "face/head",
    "arm/hand",
    "leg/foot",
    "surface detail",
    "clothing/accessory",
    "glove",
    "sports pad",
    "microphone",
    "button",
    "toggle",
    "input",
    "card",
    "panel",
    "section",
    "image",
    "media_frame",
    "device_frame",
    "screen",
    "logo",
    "icon",
    "badge",
    "chip",
    "avatar",
    "navigation",
    "toolbar",
    "object",
    "plant",
    "food",
    "product",
    "furniture",
    "equipment",
    "illustration",
    "decorative_asset",
    "background_region",
}


def element_category(element: dict[str, Any]) -> str:
    if str(element.get("type")) == "text":
        return "text"
    explicit = str(element.get("design_category") or "").strip().casefold()
    if explicit:
        return explicit
    text = str(element.get("desc") or element.get("label") or "").lower()
    prefix = text.split(":", 1)[0].strip()
    if prefix in {item[0] for item in CATEGORY_PATTERNS}:
        return prefix
    subject = re.match(
        r"^(?:a |an |the )?"
        r"(?:(?:young|small|older|elderly|middle-aged|blurred|silhouetted|overexposed|underexposed|foreground|background|standing|seated|carried|partial|partially visible)\s+){0,3}"
        r"(person|people|woman|man|human|adult|child|boy|girl|baby|athlete|performer|figure|bride|groom|couple|family|crowd|group)(?P<possessive>'s)?\b",
        text,
    )
    if subject:
        remainder = text[subject.end():].lstrip()
        if subject.group("possessive"):
            for category, lead_pattern in (
                ("face/head", r"^(?:\w+\s+){0,3}(face|head|hair)\b"),
                ("arm/hand", r"^(?:\w+\s+){0,3}(arm|hand|finger|wrist)\b"),
                ("leg/foot", r"^(?:\w+\s+){0,3}(leg|foot|feet|ankle|shin|calf|thigh|toe)\b"),
            ):
                if re.search(lead_pattern, remainder):
                    return category
        return "person"
    represented_person = re.match(
        r"^(?:a |an |the )?(?:dark |blurred |faint )?"
        r"(?:silhouette|outline|shadow|reflection|image|depiction)\s+of\s+"
        r"(?:a |an |the )?(?:young |older |elderly |blurred |silhouetted )?"
        r"(?:person|people|woman|man|human|adult|child|boy|girl|baby|athlete|performer|figure|bride|groom|couple|family|crowd|group)\b",
        text,
    )
    if represented_person:
        return "person"
    for category, lead_pattern in (
        ("face/head", r"^(?:\w+\s+){0,3}(face|head|hair)\b"),
        ("arm/hand", r"^(?:\w+\s+){0,3}(arm|hand|finger|wrist)\b"),
        ("leg/foot", r"^(?:\w+\s+){0,3}(leg|foot|feet|ankle|shin|calf|thigh|toe)\b"),
        ("surface detail", r"^(?:\w+\s+){0,3}(graphic|pattern|emblem|marking|print)\b"),
        ("glove", r"^(?:\w+\s+){0,3}(glove|hand wrap)\b"),
        ("sports pad", r"^(?:\w+\s+){0,3}(pad|shin guard|headguard)\b"),
        ("microphone", r"^(?:\w+\s+){0,3}microphone\b"),
    ):
        if re.search(lead_pattern, text):
            return category
    for category, pattern in CATEGORY_PATTERNS:
        if re.search(pattern, text):
            return category
    return "object"


def _is_anchor(element: dict[str, Any]) -> bool:
    if element.get("type") != "obj" or element.get("bbox") is None:
        return False
    category = element_category(element)
    return category in {"person", "animal", "vehicle"} or box_area(element.get("bbox")) >= 80_000


def _center_inside(detail: Any, anchor: Any) -> bool:
    if not isinstance(detail, (list, tuple)) or not isinstance(anchor, (list, tuple)):
        return False
    dy1, dx1, dy2, dx2 = detail
    ay1, ax1, ay2, ax2 = anchor
    cx, cy = (dx1 + dx2) / 2.0, (dy1 + dy2) / 2.0
    return ax1 <= cx <= ax2 and ay1 <= cy <= ay2


def _duplicate_reason(candidate: dict[str, Any], kept: list[dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
    candidate_box = candidate.get("bbox")
    if candidate_box is None:
        return None
    category = element_category(candidate)
    candidate_area = box_area(candidate_box)
    for existing in kept:
        existing_box = existing.get("bbox")
        if existing_box is None or existing.get("type") != candidate.get("type"):
            continue
        metrics = box_overlap(candidate_box, existing_box)
        same_category = element_category(existing) == category
        if same_category and (metrics["iou"] >= 0.82 or (metrics["a_coverage"] >= 0.92 and metrics["area_ratio"] >= 0.70)):
            return "same-category duplicate of first-pass element", {"existing_id": existing.get("element_id"), **metrics}
        if (
            existing.get("fusion_role") == "primary_anchor"
            and category not in NESTED_DETAIL_CATEGORIES
            and candidate_area >= 80_000
            and (metrics["a_coverage"] >= 0.65 or metrics["iou"] >= 0.40)
        ):
            return "broad second-pass restatement overlaps a first-pass anchor", {"existing_id": existing.get("element_id"), **metrics}
    return None


def _assign_owner(element: dict[str, Any], anchors: list[dict[str, Any]]) -> dict[str, Any]:
    box = element.get("bbox")
    if box is None or not anchors:
        return {"status": "unowned", "reason": "no bbox or anchor"}
    scored = []
    for anchor in anchors:
        metrics = box_overlap(box, anchor.get("bbox"))
        inside = _center_inside(box, anchor.get("bbox"))
        score = metrics["a_coverage"] * 2.0 + metrics["iou"] + (0.4 if inside else 0.0)
        if score > 0:
            scored.append({"anchor_id": anchor.get("element_id"), "score": score, "inside": inside, **metrics})
    scored.sort(key=lambda item: item["score"], reverse=True)
    if not scored or (scored[0]["a_coverage"] < 0.35 and not scored[0]["inside"]):
        return {"status": "unowned", "reason": "no anchor passed spatial gate", "candidates": scored[:3]}
    if len(scored) > 1 and scored[0]["score"] - scored[1]["score"] < 0.15:
        return {"status": "ambiguous", "candidates": scored[:3]}
    return {"status": "assigned", "owner_id": scored[0]["anchor_id"], "metrics": scored[0]}


def fuse_records(first: dict[str, Any], second: dict[str, Any], index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    first_caption = first.get("caption") if isinstance(first.get("caption"), dict) else None
    second_caption = second.get("caption") if isinstance(second.get("caption"), dict) else None
    first_valid = str(first.get("status")) == "ok" and bool(caption_elements(first_caption))
    second_valid = str(second.get("status")) == "ok" and second_caption is not None
    if first_valid:
        caption = copy.deepcopy(first_caption)
        elements = caption_elements(caption)
        first_source_stage = str(first.get("stage") or "first_pass")
        for element in elements:
            element.setdefault("source_stage", first_source_stage)
            element["fusion_role"] = "primary_anchor" if _is_anchor(element) else "first_pass_element"
        strategy = "first_pass_owner"
    elif second_valid:
        caption = copy.deepcopy(second_caption)
        elements = caption_elements(caption)
        for element in elements:
            element["source_stage"] = "qwen32_llama"
            element["fusion_role"] = "fallback_anchor" if _is_anchor(element) else "fallback_element"
        strategy = "qwen32_fallback"
    else:
        caption = copy.deepcopy(first_caption or second_caption or {
            "high_level_description": "",
            "style_description": {},
            "compositional_deconstruction": {"background": "", "elements": []},
        })
        elements = caption_elements(caption)
        strategy = "empty_fallback"

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    if first_valid and second_valid:
        for candidate_source in caption_elements(second_caption):
            candidate = copy.deepcopy(candidate_source)
            duplicate = _duplicate_reason(candidate, elements)
            if duplicate is not None:
                reason, metrics = duplicate
                rejected.append({"element_id": candidate.get("element_id"), "reason": reason, "metrics": metrics, "element": candidate})
                continue
            candidate["source_stage"] = "qwen32_llama"
            candidate["fusion_role"] = "second_pass_detail"
            elements.append(candidate)
            accepted.append({"element_id": candidate.get("element_id"), "reason": "separate visible detail"})

    anchors = [element for element in elements if element.get("fusion_role") in {"primary_anchor", "fallback_anchor"}]
    attribution: list[dict[str, Any]] = []
    for element in elements:
        if element in anchors or element.get("type") != "obj":
            continue
        result = _assign_owner(element, anchors)
        element["owner_attribution"] = result
        if result.get("status") == "assigned":
            element["owner_id"] = result.get("owner_id")
        attribution.append({"element_id": element.get("element_id"), **result})

    audit = {
        "strategy": strategy,
        "first_pass_valid": first_valid,
        "second_pass_valid": second_valid,
        "first_pass_count": len(caption_elements(first_caption)),
        "second_pass_count": len(caption_elements(second_caption)),
        "final_count": len(elements),
        "accepted_second_pass": accepted,
        "rejected_second_pass": rejected,
        "attribution": attribution,
    }
    record = {
        "schema_version": "fms-caption-v1",
        "index": index,
        "stage": "fusion",
        "status": "ok" if elements else "empty",
        "image_path": first.get("image_path") or second.get("image_path"),
        "image_width": first.get("image_width") or second.get("image_width"),
        "image_height": first.get("image_height") or second.get("image_height"),
        "route": first.get("route") or second.get("route") or "photo",
        "caption": caption,
        "audit": audit,
    }
    return record, audit


class FMSCaptionFusion:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "first_pass_records_json": ("STRING", {"forceInput": True}),
                "second_pass_records_json": ("STRING", {"forceInput": True}),
                "output_dir": ("STRING", {"default": "_artifacts/vl_pipeline"}),
            },
            "optional": {"run_name": ("STRING", {"default": ""})},
        }

    RETURN_TYPES = ("STRING", "STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("FUSED_RECORDS_JSON", "FUSION_AUDIT_JSON", "PREVIEW", "OUTPUT_DIR")
    FUNCTION = "run"
    CATEGORY = "fms/vl-caption"

    def run(self, images, first_pass_records_json, second_pass_records_json, output_dir, run_name=""):
        first_records, second_records = payload_records(first_pass_records_json), payload_records(second_pass_records_json)
        first_by_index = {int(item.get("index", idx)): item for idx, item in enumerate(first_records)}
        second_by_index = {int(item.get("index", idx)): item for idx, item in enumerate(second_records)}
        count = int(images.shape[0]) if isinstance(images, torch.Tensor) and images.ndim == 4 else 0
        records, audits = [], []
        out_dir = artifact_dir(output_dir, run_name, "03-fusion")
        for index in range(count):
            record, audit = fuse_records(first_by_index.get(index, {}), second_by_index.get(index, {}), index)
            records.append(record)
            audits.append({"index": index, **audit})
            write_json(out_dir / f"{index:04d}" / "record.json", record)
            write_json(out_dir / f"{index:04d}" / "decisions.json", audit)
        payload = make_payload(records, "fusion", out_dir)
        audit_payload = {"schema_version": "fms-caption-v1", "stage": "fusion", "items": audits}
        previews = render_records(images, records, "fusion")
        save_previews(previews, out_dir, "fused")
        write_json(out_dir / "records.json", payload)
        write_json(out_dir / "fusion-decisions.json", audit_payload)
        return dumps(payload), dumps(audit_payload), previews, str(out_dir)
