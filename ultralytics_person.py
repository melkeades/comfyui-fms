from __future__ import annotations

import copy
import gc
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import ImageDraw

try:
    from .fusion import element_category
    from .records import (
        artifact_dir,
        box_overlap,
        caption_elements,
        dumps,
        image_batch,
        make_payload,
        payload_records,
        pil_to_tensor,
        pixel_box_to_yxyx,
        tensor_to_pil,
        write_json,
    )
    from .runtime_paths import comfy_models_dir
except ImportError:
    from fusion import element_category
    from records import (
        artifact_dir,
        box_overlap,
        caption_elements,
        dumps,
        image_batch,
        make_payload,
        payload_records,
        pil_to_tensor,
        pixel_box_to_yxyx,
        tensor_to_pil,
        write_json,
    )
    from runtime_paths import comfy_models_dir


NO_MODEL = "(no local Ultralytics person model found)"
AUDIT_CONFIDENCE = 0.45
NMS_IOU = 0.70
END_TO_END = False
DEFAULT_IMAGE_SIZE = 1280
MATCH_IOU = 0.45
MATCH_DETECTION_COVERAGE = 0.85
OVERLAPPING_ADD_CONFIDENCE = 0.80
CROSS_CATEGORY_IOU = 0.75
CROSS_CATEGORY_COVERAGE = 0.90
CROSS_CATEGORY_AREA_RATIO = 0.65
MIN_IMAGE_AREA = 0.001
MAX_IMAGE_AREA = 0.95
SMALL_PERSON_AREA = 0.05
SMALL_PERSON_CONFIDENCE = 0.80
MIN_OVERLAP_CENTER_SHIFT = 0.20
MIN_OVERLAP_SIDE_OVERFLOW = 0.12
GROUP_RE = re.compile(r"\b(couple|family|crowd|group|people)\b", re.IGNORECASE)


def _ultralytics_files() -> list[Path]:
    roots = [
        comfy_models_dir() / "ultralytics" / "bbox",
        comfy_models_dir() / "ultralytics",
    ]
    files: list[Path] = []
    for root in roots:
        if root.is_dir():
            files.extend(path.resolve() for path in root.rglob("*.pt") if path.is_file())
    unique = sorted(set(files))
    people = [path for path in unique if path.name.casefold() in {"yolo26x.pt", "yolo11x.pt"}]
    return people or unique


def ultralytics_models() -> list[str]:
    paths = _ultralytics_files()
    counts: dict[str, int] = {}
    for path in paths:
        counts[path.name.casefold()] = counts.get(path.name.casefold(), 0) + 1
    return [path.name if counts[path.name.casefold()] == 1 else str(path) for path in paths] or [NO_MODEL]


def preferred_model(options: list[str]) -> str:
    return next((item for item in options if Path(item).name.casefold() == "yolo26x.pt"), options[0])


def detector_devices() -> list[str]:
    if torch.cuda.is_available():
        return [f"cuda:{index}" for index in range(torch.cuda.device_count())] + ["cpu"]
    return ["cpu"]


def _device_arg(value: str) -> Any:
    text = str(value or "cpu").strip().casefold()
    if text == "cuda":
        return 0
    if text.startswith("cuda:"):
        try:
            return int(text.split(":", 1)[1])
        except ValueError:
            pass
    return text


def normalize_detections(result: Any, width: int, height: int, model_path: str) -> list[dict[str, Any]]:
    boxes_object = getattr(result, "boxes", None)
    if boxes_object is None:
        return []

    def values(name: str) -> list[Any]:
        value = getattr(boxes_object, name, None)
        if value is None:
            return []
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        return value.tolist() if hasattr(value, "tolist") else list(value)

    raw_boxes, raw_scores, raw_classes = values("xyxy"), values("conf"), values("cls")
    detections: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_boxes):
        class_id = int(raw_classes[index]) if index < len(raw_classes) else 0
        if class_id != 0 or not isinstance(raw, (list, tuple)) or len(raw) != 4:
            continue
        try:
            x1, y1, x2, y2 = [float(part) for part in raw]
            confidence = float(raw_scores[index]) if index < len(raw_scores) else 0.0
        except (TypeError, ValueError):
            continue
        x1, x2 = sorted((max(0.0, min(float(width), x1)), max(0.0, min(float(width), x2))))
        y1, y2 = sorted((max(0.0, min(float(height), y1)), max(0.0, min(float(height), y2))))
        if x2 <= x1 or y2 <= y1:
            continue
        bbox_px = {"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1}
        bbox = pixel_box_to_yxyx(bbox_px, width, height)
        if bbox is None:
            continue
        detections.append({
            "bbox": bbox,
            "bbox_px": [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)],
            "confidence": round(confidence, 6),
            "class_id": 0,
            "class_name": "person",
            "model": str(model_path),
        })
    detections.sort(key=lambda item: float(item["confidence"]), reverse=True)
    return detections


def predict_person_detections(
    model: Any,
    image: torch.Tensor,
    model_path: str,
    device: str,
    imgsz: int = DEFAULT_IMAGE_SIZE,
) -> list[dict[str, Any]]:
    # Ultralytics treats ndarray sources as OpenCV BGR, while Comfy tensors and
    # PIL images are RGB. Path inputs are converted internally; arrays are not.
    array = np.asarray(tensor_to_pil(image), dtype=np.uint8)[..., ::-1].copy()
    results = model.predict(
        source=array,
        imgsz=int(imgsz),
        conf=AUDIT_CONFIDENCE,
        iou=NMS_IOU,
        max_det=100,
        classes=[0],
        agnostic_nms=False,
        # YOLO26 defaults to its one-to-one, NMS-free head. The person
        # supplement prioritizes accuracy and needs NMS to remove competing
        # person hypotheses, so use the one-to-many head explicitly.
        end2end=END_TO_END,
        device=_device_arg(str(device)),
        verbose=False,
    )
    result = results[0] if results else None
    return normalize_detections(result, int(image.shape[2]), int(image.shape[1]), str(model_path))


def _center_inside(inner: list[int], outer: list[int]) -> bool:
    iy1, ix1, iy2, ix2 = inner
    oy1, ox1, oy2, ox2 = outer
    cx, cy = (ix1 + ix2) / 2.0, (iy1 + iy2) / 2.0
    return ox1 <= cx <= ox2 and oy1 <= cy <= oy2


def _lateral_distinctness(inner: list[int], outer: list[int]) -> tuple[float, float]:
    """Return normalized center shift and one-sided overflow for side-by-side people."""
    _, ix1, _, ix2 = inner
    _, ox1, _, ox2 = outer
    inner_width = max(1.0, float(ix2 - ix1))
    outer_width = max(1.0, float(ox2 - ox1))
    center_shift = abs((ix1 + ix2) / 2.0 - (ox1 + ox2) / 2.0) / outer_width
    side_overflow = max(max(0.0, ox1 - ix1), max(0.0, ix2 - ox2)) / inner_width
    return center_shift, side_overflow


def _is_group_anchor(element: dict[str, Any]) -> bool:
    return element_category(element) == "person" and bool(GROUP_RE.search(str(element.get("desc") or "")))


def supplement_record(
    record: dict[str, Any],
    detections: list[dict[str, Any]],
    index: int,
    add_confidence: float = 0.60,
) -> tuple[dict[str, Any], dict[str, Any]]:
    supplemented = copy.deepcopy(record)
    route = str(record.get("route") or "").casefold()
    decisions: list[dict[str, Any]] = []
    if route != "photo":
        return supplemented, {
            "index": index,
            "status": "skipped_route",
            "route": route,
            "detections": copy.deepcopy(detections),
            "decisions": decisions,
            "added_count": 0,
        }

    caption = supplemented.get("caption")
    if not isinstance(caption, dict):
        return supplemented, {
            "index": index,
            "status": "invalid_first_pass",
            "route": route,
            "detections": copy.deepcopy(detections),
            "decisions": decisions,
            "added_count": 0,
        }

    elements = caption_elements(caption)
    object_anchors = [element for element in elements if element.get("type") == "obj" and element.get("bbox") is not None]
    anchors = [element for element in object_anchors if element_category(element) == "person"]
    used_singular: set[str] = set()
    additions: list[dict[str, Any]] = []
    for detection in detections:
        box = detection.get("bbox")
        confidence = float(detection.get("confidence") or 0.0)
        if not isinstance(box, list):
            continue
        area_ratio = max(0.0, (box[2] - box[0]) * (box[3] - box[1]) / 1_000_000.0)
        candidates = []
        proximities = []
        for anchor_index, anchor in enumerate(anchors):
            anchor_id = str(anchor.get("element_id") or f"anchor-{anchor_index}")
            group = _is_group_anchor(anchor)
            metrics = box_overlap(box, anchor.get("bbox"))
            inside = _center_inside(box, anchor.get("bbox"))
            proximities.append((metrics["iou"] + metrics["a_coverage"], anchor_id, metrics, inside, anchor))
            if not group and anchor_id in used_singular:
                continue
            matched = metrics["iou"] >= MATCH_IOU or (
                metrics["a_coverage"] >= MATCH_DETECTION_COVERAGE and inside
            )
            if matched:
                candidates.append((metrics["iou"] + metrics["a_coverage"], anchor_id, group, metrics, inside))
        if candidates:
            _, anchor_id, group, metrics, inside = max(candidates, key=lambda item: item[0])
            if not group:
                used_singular.add(anchor_id)
            decisions.append({
                "action": "matched_existing",
                "reason": "detector agrees with existing Qwen person anchor",
                "anchor_id": anchor_id,
                "group_anchor": group,
                "confidence": confidence,
                "bbox": box,
                "bbox_px": detection.get("bbox_px"),
                "metrics": {**metrics, "center_inside": inside},
            })
            continue

        cross_category_matches = []
        for anchor_index, anchor in enumerate(object_anchors):
            metrics = box_overlap(box, anchor.get("bbox"))
            same_extent = metrics["iou"] >= CROSS_CATEGORY_IOU or (
                metrics["a_coverage"] >= CROSS_CATEGORY_COVERAGE
                and metrics["b_coverage"] >= CROSS_CATEGORY_COVERAGE
                and metrics["area_ratio"] >= CROSS_CATEGORY_AREA_RATIO
            )
            if same_extent:
                cross_category_matches.append((
                    metrics["iou"] + metrics["a_coverage"] + metrics["b_coverage"],
                    str(anchor.get("element_id") or f"anchor-{anchor_index}"),
                    element_category(anchor),
                    metrics,
                ))
        if cross_category_matches:
            _, anchor_id, qwen_category, metrics = max(cross_category_matches, key=lambda item: item[0])
            decisions.append({
                "action": "matched_cross_category",
                "reason": "detector has the same spatial extent as an existing Qwen object",
                "anchor_id": anchor_id,
                "qwen_category": qwen_category,
                "confidence": confidence,
                "bbox": box,
                "bbox_px": detection.get("bbox_px"),
                "metrics": metrics,
            })
            continue

        nearest = max(proximities, key=lambda item: item[0]) if proximities else None
        overlapping_existing = bool(nearest and (nearest[2]["iou"] >= 0.10 or nearest[3]))
        center_shift, side_overflow = (0.0, 0.0)
        if nearest:
            center_shift, side_overflow = _lateral_distinctness(box, nearest[4].get("bbox"))
        spatially_distinct_overlap = bool(
            not overlapping_existing
            or not nearest
            or not nearest[3]
            or center_shift >= MIN_OVERLAP_CENTER_SHIFT
            or side_overflow >= MIN_OVERLAP_SIDE_OVERFLOW
        )
        required_confidence = max(
            float(add_confidence),
            OVERLAPPING_ADD_CONFIDENCE if overlapping_existing else float(add_confidence),
        )
        if area_ratio < MIN_IMAGE_AREA or area_ratio > MAX_IMAGE_AREA:
            action, reason = "rejected_geometry", "detector bbox has implausible image-area ratio"
        elif area_ratio < SMALL_PERSON_AREA and confidence < SMALL_PERSON_CONFIDENCE:
            action, reason = "rejected_small_low_confidence", "small person candidate requires stronger confidence"
        elif overlapping_existing and not spatially_distinct_overlap:
            action, reason = "suppressed_same_person_extent", "overlapping candidate lacks lateral separation from the Qwen person"
        elif confidence >= required_confidence:
            action, reason = "added", "high-confidence spatially unmatched person"
            element = {
                "type": "obj",
                "bbox": list(box),
                "desc": "person",
                "element_id": f"u1-{index:04d}-{len(additions):03d}",
                "source_stage": "ultralytics_person",
            }
            elements.append(element)
            additions.append(element)
        else:
            action, reason = "audit_only", "confidence below automatic-add threshold"
        decisions.append({
            "action": action,
            "reason": reason,
            "confidence": confidence,
            "bbox": box,
            "bbox_px": detection.get("bbox_px"),
            "area_ratio": round(area_ratio, 6),
            "required_confidence": required_confidence,
            "overlapping_existing_person": overlapping_existing,
            "spatial_distinctness": {
                "center_shift": round(center_shift, 6),
                "side_overflow": round(side_overflow, 6),
                "accepted": spatially_distinct_overlap,
            },
            "nearest_anchor": ({
                "anchor_id": nearest[1],
                "metrics": {**nearest[2], "center_inside": nearest[3]},
            } if nearest else None),
        })

    supplemented["stage"] = "qwen32_llama_first_supplemented"
    supplemented.setdefault("audit", {})["ultralytics_person"] = {
        "detector_count": len(detections),
        "added_count": len(additions),
        "add_confidence": float(add_confidence),
        "additive_only": True,
    }
    return supplemented, {
        "index": index,
        "status": "ok",
        "route": route,
        "detections": copy.deepcopy(detections),
        "decisions": decisions,
        "added_count": len(additions),
    }


def _draw_overlay(image: torch.Tensor, before: dict[str, Any], after: dict[str, Any], audit: dict[str, Any]) -> torch.Tensor:
    pil = tensor_to_pil(image)
    draw = ImageDraw.Draw(pil)
    width, height = pil.size

    def pixel_box(box: Any) -> tuple[int, int, int, int] | None:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            return None
        y1, x1, y2, x2 = box
        return (round(x1 / 1000 * width), round(y1 / 1000 * height), round(x2 / 1000 * width), round(y2 / 1000 * height))

    for element in caption_elements(before.get("caption")):
        if (bounds := pixel_box(element.get("bbox"))) is not None:
            draw.rectangle(bounds, outline="#35e06f", width=2)
    for element in caption_elements(after.get("caption")):
        if element.get("source_stage") != "ultralytics_person":
            continue
        if (bounds := pixel_box(element.get("bbox"))) is not None:
            draw.rectangle(bounds, outline="#25d9ff", width=3)
            draw.text((bounds[0] + 2, max(0, bounds[1] - 12)), "Ultralytics person", fill="#25d9ff")
    for decision in audit.get("decisions", []):
        if decision.get("action") != "audit_only":
            continue
        if (bounds := pixel_box(decision.get("bbox"))) is not None:
            draw.rectangle(bounds, outline="#ffb020", width=2)
            draw.text((bounds[0] + 2, max(0, bounds[1] - 12)), f"audit {decision.get('confidence', 0):.2f}", fill="#ffb020")
    return pil_to_tensor(pil)


class FMSUltralyticsPersonSupplement:
    model_factory = None

    @classmethod
    def INPUT_TYPES(cls):
        models, devices = ultralytics_models(), detector_devices()
        return {
            "required": {
                "images": ("IMAGE",),
                "first_pass_records_json": ("STRING", {"forceInput": True}),
                "model_path": (models, {"default": preferred_model(models)}),
                "device": (devices, {"default": devices[0]}),
                "imgsz": ("INT", {"default": DEFAULT_IMAGE_SIZE, "min": 320, "max": 4096, "step": 32}),
                "add_confidence": ("FLOAT", {"default": 0.60, "min": 0.0, "max": 1.0, "step": 0.01}),
                "output_dir": ("STRING", {"default": "_artifacts/vl_pipeline"}),
            },
            "optional": {"run_name": ("STRING", {"default": ""})},
        }

    RETURN_TYPES = ("STRING", "STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("SUPPLEMENTED_FIRST_PASS_RECORDS_JSON", "DETECTOR_AUDIT_JSON", "PREVIEW", "OUTPUT_DIR")
    FUNCTION = "run"
    CATEGORY = "fms/vl-caption"
    DESCRIPTION = "Photo-only additive Ultralytics person anchors; Qwen elements are never replaced or moved."

    def _load_model(self, model_path: str):
        path = Path(str(model_path))
        if not path.is_file():
            matches = [candidate for candidate in _ultralytics_files() if candidate.name.casefold() == path.name.casefold()]
            if len(matches) == 1:
                path = matches[0]
        if str(model_path) == NO_MODEL or not path.is_file():
            raise FileNotFoundError(f"Local Ultralytics model not found: {path}")
        if self.model_factory is not None:
            return self.model_factory(str(path))
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Ultralytics is not installed in the active ComfyUI Python environment") from exc
        return YOLO(str(path))

    def run(self, images, first_pass_records_json, model_path, device, imgsz, add_confidence, output_dir, run_name=""):
        batches = image_batch(images)
        source_records = payload_records(first_pass_records_json)
        by_index = {int(item.get("index", index)): item for index, item in enumerate(source_records)}
        out_dir = artifact_dir(output_dir, run_name, "01b-ultralytics-person")
        requires_detection = any(str(by_index.get(index, {}).get("route") or "").casefold() == "photo" for index in range(len(batches)))
        model = self._load_model(str(model_path)) if requires_detection else None
        records: list[dict[str, Any]] = []
        audits: list[dict[str, Any]] = []
        previews: list[torch.Tensor] = []
        stage_started = time.perf_counter()
        try:
            for index, image in enumerate(batches):
                item_started = time.perf_counter()
                source = by_index.get(index, {})
                detections: list[dict[str, Any]] = []
                if model is not None and str(source.get("route") or "").casefold() == "photo":
                    detections = predict_person_detections(model, image, str(model_path), str(device), int(imgsz))
                record, audit = supplement_record(source, detections, index, float(add_confidence))
                audit.update({
                    "model_path": str(model_path),
                    "params": {
                        "imgsz": int(imgsz),
                        "audit_confidence": AUDIT_CONFIDENCE,
                        "add_confidence": float(add_confidence),
                        "overlapping_add_confidence": OVERLAPPING_ADD_CONFIDENCE,
                        "audit_confidence": AUDIT_CONFIDENCE,
                        "nms_iou": NMS_IOU,
                        "end2end": END_TO_END,
                        "small_person_area": SMALL_PERSON_AREA,
                        "small_person_confidence": SMALL_PERSON_CONFIDENCE,
                        "min_overlap_center_shift": MIN_OVERLAP_CENTER_SHIFT,
                        "min_overlap_side_overflow": MIN_OVERLAP_SIDE_OVERFLOW,
                    },
                    "elapsed_sec": round(time.perf_counter() - item_started, 3),
                })
                preview = _draw_overlay(image, source, record, audit)
                records.append(record)
                audits.append(audit)
                previews.append(preview)
                item_dir = out_dir / f"{index:04d}"
                write_json(item_dir / "raw-detections.json", {"items": detections})
                write_json(item_dir / "decisions.json", audit)
                write_json(item_dir / "record.json", record)
                tensor_to_pil(preview).save(item_dir / "overlay.png")
        finally:
            model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        payload = make_payload(records, "ultralytics_person_supplement", out_dir)
        audit_payload = {
            "schema_version": "fms-caption-v1",
            "stage": "ultralytics_person_supplement",
            "items": audits,
            "runtime": {"elapsed_sec": round(time.perf_counter() - stage_started, 3)},
        }
        preview_batch = torch.cat(previews, dim=0) if previews else images
        write_json(out_dir / "records.json", payload)
        write_json(out_dir / "detector-decisions.json", audit_payload)
        return dumps(payload), dumps(audit_payload), preview_batch, str(out_dir)
