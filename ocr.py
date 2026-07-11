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
    )
except ImportError:
    from preview import render_records, save_previews
    from records import artifact_dir, box_overlap, caption_elements, dumps, make_payload, payload_records, pixel_box_to_yxyx, tensor_to_pil, write_json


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
            if abs(cy - lcy) <= max(box["height"], last["height"]) * 0.45 and -4 <= gap <= max(12, width * 0.025):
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


def refine_caption(caption: dict[str, Any], detections: list[dict[str, Any]], width: int, height: int, route: str, minimum: float) -> tuple[dict[str, Any], dict[str, Any]]:
    result = copy.deepcopy(caption)
    elements = caption_elements(result)
    original_objects = [copy.deepcopy(item) for item in elements if item.get("type") == "obj"]
    # OCR is image evidence, independent of the caption route. Route may be
    # useful audit metadata, but it must not suppress otherwise valid text.
    effective = max(minimum, 0.55)
    lines = group_lines(detections, width, effective)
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
            element["text"] = line["text"]
            element["bbox"] = line_box_to_yxyx(line, width, height)
            element["desc"] = "Visible text refined by OCR"
            element["source_stage"] = "ocr"
            used.add(index)
            updates.append({"element_id": element.get("element_id"), "old": old, "new_text": line["text"], "new_bbox": element["bbox"], "metrics": metrics})
    new_threshold = max(effective, 0.72)
    for index, line in enumerate(lines):
        if index in used or float(line["score"]) < new_threshold or len(re.sub(r"\W+", "", line["text"])) < 2:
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
        "line_count": len(lines),
        "effective_min_confidence": effective,
        "new_text_threshold": new_threshold,
        "route_independent": True,
        "updates": updates,
        "additions": additions,
    }


class FMSRapidOCRRefine:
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
            refined, audit = refine_caption(caption, detections, pil.width, pil.height, route, float(min_confidence))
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
