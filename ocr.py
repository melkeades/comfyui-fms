from __future__ import annotations

import copy
import difflib
import json
import re
from typing import Any

import numpy as np
import torch

try:
    from .preview import render_records, save_previews
    from .records import (
        artifact_dir,
        box_overlap,
        caption_elements,
        dumps,
        make_payload,
        payload_records,
        pixel_box_to_yxyx,
        tensor_to_pil,
        write_json,
        yxyx_to_pixel_box,
    )
except ImportError:
    from preview import render_records, save_previews
    from records import artifact_dir, box_overlap, caption_elements, dumps, make_payload, payload_records, pixel_box_to_yxyx, tensor_to_pil, write_json, yxyx_to_pixel_box


_ENGINE_CACHE: dict[tuple[str, str, int], Any] = {}


def available_providers() -> list[str]:
    try:
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception:
        return []


def resolve_provider(mode: str, gpu_provider: str) -> str | None:
    mode = str(mode or "auto").lower()
    if mode == "off":
        return None
    providers = available_providers()
    if mode == "onnx-cpu":
        if "CPUExecutionProvider" not in providers:
            raise RuntimeError(f"RapidOCR CPU provider unavailable; providers={providers}")
        return "CPUExecutionProvider"
    if gpu_provider in providers:
        return gpu_provider
    if mode == "onnx-gpu":
        raise RuntimeError(f"RapidOCR provider {gpu_provider} unavailable; providers={providers}")
    return "CPUExecutionProvider" if "CPUExecutionProvider" in providers else None


def pixel_box(value: Any, width: int, height: int) -> dict[str, float] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        if all(key in value for key in ("x", "y", "width", "height")):
            return {key: float(value[key]) for key in ("x", "y", "width", "height")}
        for key in ("bbox", "box", "points", "poly", "dt_poly", "rec_box"):
            found = pixel_box(value.get(key), width, height)
            if found:
                return found
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        if len(value) == 4 and all(isinstance(item, (int, float)) for item in value):
            x1, y1, x2, y2 = [float(item) for item in value]
            if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5:
                x1, x2, y1, y2 = x1 * width, x2 * width, y1 * height, y2 * height
            return {"x": min(x1, x2), "y": min(y1, y2), "width": abs(x2 - x1), "height": abs(y2 - y1)}
        points = []
        for point in value:
            if isinstance(point, np.ndarray):
                point = point.tolist()
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                try:
                    points.append((float(point[0]), float(point[1])))
                except (TypeError, ValueError):
                    pass
        if points:
            xs, ys = [item[0] for item in points], [item[1] for item in points]
            return {"x": min(xs), "y": min(ys), "width": max(xs) - min(xs), "height": max(ys) - min(ys)}
    return None


def _append_detection(output: list[dict[str, Any]], text: Any, box: Any, score: Any, width: int, height: int, source: str) -> None:
    value = " ".join(str(text or "").split())
    bounds = pixel_box(box, width, height)
    if not value or bounds is None or bounds["width"] <= 0 or bounds["height"] <= 0:
        return
    try:
        confidence = float(score)
    except (TypeError, ValueError):
        confidence = 1.0
    output.append({"text": value, "score": confidence, "bbox_px": bounds, "bbox": pixel_box_to_yxyx(bounds, width, height), "source": source})


def extract_detections(raw: Any, width: int, height: int) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    seen: set[int] = set()

    def visit(value: Any, source: str = "rapidocr", depth: int = 0) -> None:
        if value is None or depth > 6 or id(value) in seen:
            return
        seen.add(id(value))
        for method_name in ("to_dict", "model_dump", "to_json"):
            method = getattr(value, method_name, None)
            if callable(method):
                try:
                    converted = method()
                    if isinstance(converted, str):
                        converted = json.loads(converted)
                    visit(converted, f"{source}.{method_name}", depth + 1)
                    return
                except Exception:
                    pass
        attrs = getattr(value, "__dict__", None)
        if isinstance(attrs, dict) and any(key in attrs for key in ("boxes", "dt_polys", "txts", "rec_texts")):
            boxes = attrs.get("boxes") if attrs.get("boxes") is not None else attrs.get("dt_polys")
            texts = attrs.get("txts") if attrs.get("txts") is not None else attrs.get("rec_texts")
            scores = attrs.get("scores") if attrs.get("scores") is not None else attrs.get("rec_scores")
            if isinstance(boxes, np.ndarray):
                boxes = boxes.tolist()
            if isinstance(texts, np.ndarray):
                texts = texts.tolist()
            if isinstance(scores, np.ndarray):
                scores = scores.tolist()
            if isinstance(boxes, (list, tuple)) and isinstance(texts, (list, tuple)):
                for index, (box, text) in enumerate(zip(boxes, texts)):
                    score = scores[index] if isinstance(scores, (list, tuple)) and index < len(scores) else 1.0
                    _append_detection(detections, text, box, score, width, height, f"{source}.attrs")
                return
        if isinstance(value, dict):
            text = next((value[key] for key in ("text", "txt", "rec_text", "label") if value.get(key) is not None), None)
            box = next((value[key] for key in ("bbox", "box", "points", "poly", "dt_poly", "rec_box") if value.get(key) is not None), None)
            if text is not None and box is not None:
                score = next((value[key] for key in ("score", "confidence", "rec_score") if value.get(key) is not None), 1.0)
                _append_detection(detections, text, box, score, width, height, source)
                return
            boxes = next((value[key] for key in ("boxes", "dt_polys", "polys") if value.get(key) is not None), None)
            texts = next((value[key] for key in ("txts", "rec_texts", "texts") if value.get(key) is not None), None)
            scores = next((value[key] for key in ("scores", "rec_scores") if value.get(key) is not None), [])
            if isinstance(boxes, np.ndarray): boxes = boxes.tolist()
            if isinstance(texts, np.ndarray): texts = texts.tolist()
            if isinstance(scores, np.ndarray): scores = scores.tolist()
            if isinstance(boxes, (list, tuple)) and isinstance(texts, (list, tuple)):
                for index, (box_item, text_item) in enumerate(zip(boxes, texts)):
                    score = scores[index] if isinstance(scores, (list, tuple)) and index < len(scores) else 1.0
                    _append_detection(detections, text_item, box_item, score, width, height, source)
                return
            for child in value.values():
                if isinstance(child, (dict, list, tuple)):
                    visit(child, source, depth + 1)
        elif isinstance(value, (list, tuple)):
            if len(value) >= 2 and isinstance(value[1], str) and pixel_box(value[0], width, height):
                _append_detection(detections, value[1], value[0], value[2] if len(value) > 2 else 1.0, width, height, source)
                return
            for child in value:
                visit(child, source, depth + 1)

    visit(raw)
    unique, keys = [], set()
    for item in detections:
        key = (re.sub(r"\W+", "", item["text"].casefold()), tuple(item.get("bbox") or []))
        if key[0] and key not in keys:
            keys.add(key)
            unique.append(item)
    return unique


def group_lines(detections: list[dict[str, Any]], width: int, min_confidence: float) -> list[dict[str, Any]]:
    items = [copy.deepcopy(item) for item in detections if float(item.get("score") or 0) >= min_confidence]
    items.sort(key=lambda item: (item["bbox_px"]["y"], item["bbox_px"]["x"]))
    lines: list[list[dict[str, Any]]] = []
    for item in items:
        box = item["bbox_px"]
        cy = box["y"] + box["height"] / 2
        selected = None
        for line in lines:
            last = line[-1]["bbox_px"]
            lcy = last["y"] + last["height"] / 2
            gap = box["x"] - (last["x"] + last["width"])
            height_ratio = min(box["height"], last["height"]) / max(1.0, max(box["height"], last["height"]))
            if (
                height_ratio >= 0.50
                and abs(cy - lcy) <= max(box["height"], last["height"]) * 0.45
                and -4 <= gap <= max(12, width * 0.025)
            ):
                selected = line
                break
        if selected is None:
            lines.append([item])
        else:
            selected.append(item)
    output = []
    for line in lines:
        line.sort(key=lambda item: item["bbox_px"]["x"])
        x1 = min(item["bbox_px"]["x"] for item in line)
        y1 = min(item["bbox_px"]["y"] for item in line)
        x2 = max(item["bbox_px"]["x"] + item["bbox_px"]["width"] for item in line)
        y2 = max(item["bbox_px"]["y"] + item["bbox_px"]["height"] for item in line)
        box = {"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1}
        output.append({"text": " ".join(item["text"] for item in line), "score": min(item["score"] for item in line), "bbox_px": box, "parts": line})
    return output


def similarity(a: Any, b: Any) -> float:
    clean = lambda value: re.sub(r"\W+", "", str(value or "").casefold())
    return difflib.SequenceMatcher(None, clean(a), clean(b)).ratio()


def line_box_to_yxyx(line: dict[str, Any], width: int, height: int) -> list[int] | None:
    parts = line.get("parts") if isinstance(line.get("parts"), list) else []
    if any(
        str((part.get("geometry") or {}).get("status")) == "craft-title-refined"
        for part in parts
        if isinstance(part, dict)
    ):
        try:
            from .craft_title import outward_pixel_box_to_yxyx
        except ImportError:
            from craft_title import outward_pixel_box_to_yxyx
        return outward_pixel_box_to_yxyx(line["bbox_px"], width, height)
    return pixel_box_to_yxyx(line.get("bbox_px"), width, height)


def line_is_geometry_only(line: dict[str, Any]) -> bool:
    parts = line.get("parts") if isinstance(line.get("parts"), list) else []
    return any(
        bool((part.get("geometry") or {}).get("geometry_only"))
        for part in parts
        if isinstance(part, dict)
    )


def _quoted_display_text(description: Any) -> str | None:
    """Extract text only when the caption explicitly says an element reads it."""
    value = " ".join(str(description or "").split())
    patterns = (
        r"\b(?:text|wording|headline|title)\s+(?:reading|reads)\s+[\"“]([^\"”]{2,100})[\"”]",
        r"\btext\s+[\"“]([^\"”]{2,100})[\"”]",
    )
    for pattern in patterns:
        match = re.search(pattern, value, flags=re.IGNORECASE)
        if match:
            return " ".join(match.group(1).split())
    return None


def recover_large_caption_titles(
    caption: dict[str, Any],
    detections: list[dict[str, Any]],
    width: int,
    height: int,
    profile_audit: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Recover detector-missed display text with independent CRAFT support.

    Qwen supplies the transcription and approximate region, while CRAFT must
    independently confirm large text-like pixels inside that region.  This is
    useful for faint or occluded display typography that PP-OCR cannot
    transcribe as a complete line.  Existing caption objects are never changed.
    """
    output = copy.deepcopy(detections)
    craft_boxes = (
        ((profile_audit or {}).get("title_geometry") or {}).get("detections") or []
    )
    if not craft_boxes:
        return output, []

    candidates: list[dict[str, Any]] = []
    for element in caption_elements(caption):
        if element.get("type") != "obj" or element.get("bbox") is None:
            continue
        text = _quoted_display_text(element.get("desc"))
        box = yxyx_to_pixel_box(element.get("bbox"), width, height)
        if not text or box is None:
            continue
        if box["width"] < width * 0.20 or box["height"] < height * 0.08:
            continue
        candidates.append({"element": element, "text": text, "bbox_px": box, "craft": []})

    # Assign every large CRAFT component to at most one semantic title region.
    for craft in craft_boxes:
        box = craft.get("bbox_px") or {}
        if float(craft.get("confidence") or 0.0) < 0.70:
            continue
        if float(box.get("height") or 0.0) < max(64.0, height * 0.04):
            continue
        craft_bbox = pixel_box_to_yxyx(box, width, height)
        if any(
            float(item.get("score") or 0.0) >= 0.70
            and item.get("bbox") is not None
            and box_overlap(craft_bbox, item.get("bbox"))["a_coverage"] >= 0.50
            for item in output
        ):
            continue
        cx = float(box["x"]) + float(box["width"]) / 2
        cy = float(box["y"]) + float(box["height"]) / 2
        owners: list[tuple[float, dict[str, Any]]] = []
        for candidate in candidates:
            region = candidate["bbox_px"]
            if not (
                region["x"] <= cx <= region["x"] + region["width"]
                and region["y"] <= cy <= region["y"] + region["height"]
            ):
                continue
            region_cx = region["x"] + region["width"] / 2
            region_cy = region["y"] + region["height"] / 2
            distance = abs(cy - region_cy) / max(1.0, region["height"])
            distance += 0.20 * abs(cx - region_cx) / max(1.0, region["width"])
            owners.append((distance, candidate))
        if owners:
            min(owners, key=lambda value: value[0])[1]["craft"].append(craft)

    decisions: list[dict[str, Any]] = []
    for candidate in candidates:
        text = candidate["text"]
        region = candidate["bbox_px"]
        normalized_region = pixel_box_to_yxyx(region, width, height)
        overlapping_texts = [
            item
            for item in output
            if item.get("bbox") is not None
            and (
                box_overlap(normalized_region, item.get("bbox"))["iou"] >= 0.08
                or box_overlap(normalized_region, item.get("bbox"))["b_coverage"] >= 0.50
            )
        ]
        already_detected = any(
            similarity(text, item.get("text")) >= 0.88
            and (
                box_overlap(normalized_region, item.get("bbox"))["iou"] >= 0.08
                or box_overlap(normalized_region, item.get("bbox"))["b_coverage"] >= 0.50
            )
            for item in overlapping_texts
        )
        if not already_detected and overlapping_texts:
            ordered = sorted(
                overlapping_texts,
                key=lambda item: (
                    (item.get("bbox") or [0, 0, 0, 0])[0],
                    (item.get("bbox") or [0, 0, 0, 0])[1],
                ),
            )
            combined = " ".join(str(item.get("text") or "") for item in ordered)
            already_detected = similarity(text, combined) >= 0.88
        support = candidate["craft"]
        decision = {
            "element_id": candidate["element"].get("element_id"),
            "text": text,
            "caption_bbox_px": region,
            "craft_ids": [item.get("craft_id") for item in support],
        }
        if already_detected:
            decision.update(status="skipped-existing-ocr")
            decisions.append(decision)
            continue
        if not support:
            decision.update(status="rejected-no-craft-support")
            decisions.append(decision)
            continue
        x1 = min(item["bbox_px"]["x"] for item in support)
        y1 = min(item["bbox_px"]["y"] for item in support)
        x2 = max(item["bbox_px"]["x"] + item["bbox_px"]["width"] for item in support)
        y2 = max(item["bbox_px"]["y"] + item["bbox_px"]["height"] for item in support)
        craft_union = {"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1}
        width_support = craft_union["width"] / max(1.0, region["width"])
        if width_support >= 0.50:
            recovered_box = craft_union
            geometry_source = "craft-union"
        else:
            recovered_box = {
                "x": region["x"],
                "y": max(region["y"], craft_union["y"]),
                "width": region["width"],
                "height": min(region["y"] + region["height"], craft_union["y"] + craft_union["height"])
                - max(region["y"], craft_union["y"]),
            }
            geometry_source = "caption-horizontal-envelope-with-craft-vertical-support"
        if recovered_box["height"] <= 0:
            decision.update(status="rejected-invalid-supported-box")
            decisions.append(decision)
            continue
        score = max(float(item.get("confidence") or 0.0) for item in support)
        item = {
            "text": text,
            "score": score,
            "bbox_px": recovered_box,
            "bbox": pixel_box_to_yxyx(recovered_box, width, height),
            "source": "qwen-caption-with-craft-text-support",
            "scale": 0,
            "geometry": {
                "status": "craft-caption-title-recovered",
                "source": geometry_source,
                "caption_element_id": candidate["element"].get("element_id"),
                "craft_ids": decision["craft_ids"],
                "craft_union_bbox_px": craft_union,
                "width_support": round(width_support, 4),
            },
        }
        output.append(item)
        decision.update(
            status="recovered",
            score=round(score, 4),
            width_support=round(width_support, 4),
            recovered_bbox_px=recovered_box,
            geometry_source=geometry_source,
        )
        decisions.append(decision)
    return output, decisions


def refine_caption(caption: dict[str, Any], detections: list[dict[str, Any]], width: int, height: int, route: str, minimum: float, profile_audit: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    result = copy.deepcopy(caption)
    elements = caption_elements(result)
    original_objects = [copy.deepcopy(item) for item in elements if item.get("type") == "obj"]
    # OCR is image evidence, independent of the caption route. Route may be
    # useful audit metadata, but it must not suppress otherwise valid text.
    effective = max(minimum, 0.55)
    working_detections, title_recoveries = recover_large_caption_titles(
        caption, detections, width, height, profile_audit if route == "design" else None
    )
    lines = group_lines(working_detections, width, effective)
    used: set[int] = set()
    updates, additions = [], []
    for element in elements:
        if element.get("type") != "text" or element.get("bbox") is None:
            continue
        best = None
        for index, line in enumerate(lines):
            metrics = box_overlap(element.get("bbox"), line_box_to_yxyx(line, width, height))
            score = similarity(element.get("text"), line["text"]) * 1.5 + metrics["iou"] + metrics["a_coverage"]
            if best is None or score > best[0]:
                best = (score, index, line, metrics)
        if best and (best[0] >= 1.0 or best[3]["iou"] >= 0.20):
            _, index, line, metrics = best
            old = {"text": element.get("text"), "bbox": element.get("bbox")}
            geometry_only = line_is_geometry_only(line)
            if not geometry_only:
                element["text"] = line["text"]
            element["bbox"] = line_box_to_yxyx(line, width, height)
            element["desc"] = "Visible text geometry refined by OCR" if geometry_only else "Visible text refined by OCR"
            element["source_stage"] = "ocr"
            used.add(index)
            updates.append({"element_id": element.get("element_id"), "old": old, "new_text": element.get("text"), "new_bbox": element["bbox"], "geometry_only": geometry_only, "metrics": metrics})
    new_threshold = max(effective, 0.72)
    for index, line in enumerate(lines):
        if index in used or line_is_geometry_only(line) or float(line["score"]) < new_threshold or len(re.sub(r"\W+", "", line["text"])) < 2:
            continue
        bbox = line_box_to_yxyx(line, width, height)
        duplicate = any(item.get("type") == "text" and similarity(item.get("text"), line["text"]) >= 0.92 and box_overlap(item.get("bbox"), bbox)["iou"] >= 0.15 for item in elements)
        if duplicate:
            continue
        element = {
            "type": "text",
            "bbox": bbox,
            "text": line["text"],
            "desc": "Visible text detected by OCR",
            "element_id": f"ocr-{len(additions):03d}",
            "source_stage": "ocr",
        }
        elements.append(element)
        additions.append({"text": line["text"], "bbox": bbox, "score": line["score"]})
    if [item for item in elements if item.get("type") == "obj"] != original_objects:
        raise AssertionError("OCR attempted to mutate object elements")
    return result, {
        "provider_detection_count": len(detections),
        "effective_detection_count": len(working_detections),
        "caption_title_recoveries": title_recoveries,
        "line_count": len(lines),
        "effective_min_confidence": effective,
        "new_text_threshold": new_threshold,
        "route_independent": True,
        "updates": updates,
        "additions": additions,
    }


class FMSOCRRefine:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "fused_records_json": ("STRING", {"forceInput": True}),
                "ocr_mode": (["auto", "onnx-gpu", "onnx-cpu", "off"], {"default": "auto"}),
                "gpu_provider": (["CUDAExecutionProvider", "DmlExecutionProvider"], {"default": "CUDAExecutionProvider"}),
                "device_id": ("INT", {"default": 0, "min": 0, "max": 16}),
                "min_confidence": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 1.0, "step": 0.01}),
                "output_dir": ("STRING", {"default": "_artifacts/vl_pipeline"}),
            },
            "optional": {"run_name": ("STRING", {"default": ""})},
        }

    RETURN_TYPES = ("STRING", "STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("OCR_RECORDS_JSON", "OCR_AUDIT_JSON", "PREVIEW", "OUTPUT_DIR")
    FUNCTION = "run"
    CATEGORY = "fms/vl-caption"
    DESCRIPTION = (
        "Route-independent OCR refinement: official PaddleOCR PP-OCRv6 + CRAFT "
        "for designs, and RapidOCR PP-OCRv5 for photos."
    )

    def run(self, images, fused_records_json, ocr_mode, gpu_provider, device_id, min_confidence, output_dir, run_name=""):
        records = payload_records(fused_records_json)
        by_index = {int(item.get("index", idx)): copy.deepcopy(item) for idx, item in enumerate(records)}
        out_dir = artifact_dir(output_dir, run_name, "04-ocr")
        provider = resolve_provider(ocr_mode, gpu_provider)
        photo_engine = None
        design_engine = None
        if provider is not None:
            try:
                from .design_ocr import DesignOCREngine, create_photo_engine
            except ImportError:
                from design_ocr import DesignOCREngine, create_photo_engine

            routes = {str(item.get("route") or "photo").casefold() for item in by_index.values()}
            cache_device = int(device_id) if provider != "CPUExecutionProvider" else 0
            if "design" in routes:
                key = ("design", provider, cache_device)
                design_engine = _ENGINE_CACHE.get(key)
                if design_engine is None:
                    design_engine = DesignOCREngine(provider, cache_device)
                    _ENGINE_CACHE[key] = design_engine
            if any(route != "design" for route in routes):
                key = ("photo", provider, cache_device)
                photo_engine = _ENGINE_CACHE.get(key)
                if photo_engine is None:
                    photo_engine = create_photo_engine(provider, cache_device)
                    _ENGINE_CACHE[key] = photo_engine
        output_records, audits = [], []
        for index in range(int(images.shape[0])):
            record = by_index.get(index, {"index": index, "caption": {}})
            pil = tensor_to_pil(images[index : index + 1])
            input_path = out_dir / f"{index:04d}-input.png"
            pil.save(input_path)
            route = str(record.get("route") or "photo").casefold()
            profile_audit: dict[str, Any] = {}
            if provider is None:
                detections = []
            elif route == "design" and design_engine is not None:
                geometry_dir = out_dir / f"{index:04d}" / "geometry"
                detections, profile_audit = design_engine.run(pil, geometry_dir)
            elif photo_engine is not None:
                detections = extract_detections(photo_engine(str(input_path)), pil.width, pil.height)
                profile_audit = {"model": "PP-OCRv5-mobile", "rapidocr_version": "3.9.1", "scales": [2000]}
            else:
                detections = []
            caption = record.get("caption") if isinstance(record.get("caption"), dict) else {"high_level_description": "", "style_description": {}, "compositional_deconstruction": {"background": "", "elements": []}}
            refined, audit = refine_caption(caption, detections, pil.width, pil.height, route, float(min_confidence), profile_audit)
            record["stage"] = "ocr"
            record["caption"] = refined
            record["ocr"] = {"enabled": provider is not None, "provider": provider, "profile": profile_audit, "detections": detections, **audit}
            output_records.append(record)
            audits.append({"index": index, **record["ocr"]})
            write_json(out_dir / f"{index:04d}" / "record.json", record)
            write_json(out_dir / f"{index:04d}" / "decisions.json", record["ocr"])
        payload = make_payload(output_records, "ocr", out_dir)
        audit_payload = {"schema_version": "fms-caption-v1", "stage": "ocr", "items": audits}
        previews = render_records(images, output_records, "ocr")
        save_previews(previews, out_dir, "ocr")
        write_json(out_dir / "records.json", payload)
        write_json(out_dir / "ocr-decisions.json", audit_payload)
        return dumps(payload), dumps(audit_payload), previews, str(out_dir)


# Backward-compatible node ID for existing saved workflows.
FMSRapidOCRRefine = FMSOCRRefine
