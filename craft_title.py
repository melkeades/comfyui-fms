from __future__ import annotations

"""CRAFT geometry refinement for large design-route title text.

The runtime uses the official MIT-licensed CRAFT implementation by NAVER Clova
AI from a repo-local dependency checkout.  CRAFT is a detector only: PP-OCRv6
continues to own recognition and all non-title boxes.
"""

import hashlib
import importlib
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent
CRAFT_ROOT = REPO_ROOT / "_deps" / "craft-official"
CRAFT_WEIGHT = CRAFT_ROOT / "weights" / "craft_mlt_25k.pth"
CRAFT_WEIGHT_SHA256 = "4a5efbfb48b4081100544e75e1e2b57f8de3d84f213004b14b85fd4b3748db17"
CRAFT_SOURCE_COMMIT = "e332dd8b718e291f51b66ff8f9ef2c98ee4474c8"
CRAFT_CANVAS_SIZE = 1920
CRAFT_TEXT_THRESHOLD = 0.70
CRAFT_LINK_THRESHOLD = 0.40
CRAFT_LOW_TEXT = 0.40
_VERIFIED = False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preflight_craft() -> dict[str, Any]:
    global _VERIFIED
    required = [CRAFT_ROOT / "craft.py", CRAFT_ROOT / "craft_utils.py", CRAFT_ROOT / "imgproc.py"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(
            "Repo-local official CRAFT source is missing. Clone "
            "https://github.com/clovaai/CRAFT-pytorch into _deps/craft-official. "
            f"Missing: {missing}"
        )
    if not CRAFT_WEIGHT.is_file():
        raise RuntimeError(f"Repo-local CRAFT general checkpoint is missing: {CRAFT_WEIGHT}")
    actual = CRAFT_WEIGHT_SHA256 if _VERIFIED else _sha256(CRAFT_WEIGHT)
    if actual.casefold() != CRAFT_WEIGHT_SHA256:
        raise RuntimeError(
            f"CRAFT checkpoint hash mismatch: expected {CRAFT_WEIGHT_SHA256}, got {actual}"
        )
    _VERIFIED = True
    return {
        "model": "CRAFT general (craft_mlt_25k)",
        "source": "clovaai/CRAFT-pytorch",
        "source_commit": CRAFT_SOURCE_COMMIT,
        "weight": str(CRAFT_WEIGHT),
        "sha256": actual,
        "canvas_size": CRAFT_CANVAS_SIZE,
        "text_threshold": CRAFT_TEXT_THRESHOLD,
        "link_threshold": CRAFT_LINK_THRESHOLD,
        "low_text": CRAFT_LOW_TEXT,
        "refiner_model": None,
    }


def _load_official_modules() -> tuple[Any, Any, Any]:
    preflight_craft()
    # The 2019 source imports model_urls, removed by recent torchvision.  CRAFT
    # constructs VGG with pretrained=False because its checkpoint contains the
    # complete backbone, so this compatibility attribute never triggers a
    # network download.
    import torchvision.models.vgg as torchvision_vgg

    if not hasattr(torchvision_vgg, "model_urls"):
        torchvision_vgg.model_urls = {
            "vgg16_bn": "https://download.pytorch.org/models/vgg16_bn-6c64b313.pth"
        }
    loaded = sys.modules.get("craft")
    if loaded is not None:
        loaded_path = Path(str(getattr(loaded, "__file__", ""))).resolve()
        if CRAFT_ROOT.resolve() not in loaded_path.parents:
            raise RuntimeError(
                "A different module named 'craft' is already loaded. Restart ComfyUI "
                "before using the repo-local official CRAFT runtime."
            )
    if str(CRAFT_ROOT) not in sys.path:
        sys.path.insert(0, str(CRAFT_ROOT))
    craft_module = importlib.import_module("craft")
    craft_utils = importlib.import_module("craft_utils")
    imgproc = importlib.import_module("imgproc")
    return craft_module, craft_utils, imgproc


def _axis_box(polygon: Any) -> dict[str, float]:
    points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    return {"x": float(x1), "y": float(y1), "width": float(x2 - x1), "height": float(y2 - y1)}


def _xyxy(box: dict[str, float]) -> tuple[float, float, float, float]:
    return box["x"], box["y"], box["x"] + box["width"], box["y"] + box["height"]


def _overlap(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    ax1, ay1, ax2, ay2 = _xyxy(a)
    bx1, by1, bx2, by2 = _xyxy(b)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = iw * ih
    aa = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    ba = max(1.0, (bx2 - bx1) * (by2 - by1))
    return {
        "iou": intersection / max(1.0, aa + ba - intersection),
        "a_coverage": intersection / aa,
        "b_coverage": intersection / ba,
        "vertical_overlap": ih / max(1.0, min(ay2 - ay1, by2 - by1)),
    }


def is_large_title(item: dict[str, Any], image_width: int, image_height: int) -> tuple[bool, str]:
    box = item.get("bbox_px") or {}
    text = re.sub(r"\W+", "", str(item.get("text") or ""))
    if len(text) < 3:
        return False, "fewer than three visible characters"
    if float(item.get("score") or 0.0) < 0.75:
        return False, "OCR confidence below 0.75"
    min_height = max(64.0, image_height * 0.050)
    min_width = max(96.0, image_width * 0.08)
    if float(box.get("height") or 0.0) < min_height:
        return False, "line height below large-title threshold"
    if float(box.get("width") or 0.0) < min_width:
        return False, "line width below large-title threshold"
    return True, "large design title by relative line dimensions"


def _char_x_bounds(word_boxes: Any) -> tuple[float, float] | None:
    xs: list[float] = []
    if not isinstance(word_boxes, (list, tuple)):
        return None
    for item in word_boxes:
        if not isinstance(item, (list, tuple)) or len(item) < 3 or item[2] is None:
            continue
        points = np.asarray(item[2], dtype=np.float32).reshape(-1, 2)
        xs.extend(points[:, 0].tolist())
    return (min(xs), max(xs)) if xs else None


def outward_pixel_box_to_yxyx(
    box: dict[str, float], image_width: int, image_height: int
) -> list[int]:
    """Quantize without ever contracting a model-space box."""
    x1, y1, x2, y2 = _xyxy(box)
    return [
        max(0, min(1000, math.floor(y1 / image_height * 1000))),
        max(0, min(1000, math.floor(x1 / image_width * 1000))),
        max(0, min(1000, math.ceil(y2 / image_height * 1000))),
        max(0, min(1000, math.ceil(x2 / image_width * 1000))),
    ]


def select_craft_title_box(
    ocr_item: dict[str, Any],
    craft_boxes: list[dict[str, Any]],
    image_width: int,
    image_height: int,
) -> tuple[dict[str, float] | None, dict[str, Any]]:
    eligible, reason = is_large_title(ocr_item, image_width, image_height)
    loose = ocr_item.get("bbox_px") or {}
    decision: dict[str, Any] = {
        "text": ocr_item.get("text"),
        "eligible": eligible,
        "eligibility_reason": reason,
        "original_bbox_px": loose,
    }
    if not eligible:
        decision.update(status="not-eligible")
        return None, decision

    lx1, ly1, lx2, ly2 = _xyxy(loose)
    candidates: list[dict[str, Any]] = []
    for candidate in craft_boxes:
        box = candidate["bbox_px"]
        cx = box["x"] + box["width"] / 2
        cy = box["y"] + box["height"] / 2
        metrics = _overlap(loose, box)
        height_ratio = box["height"] / max(1.0, loose["height"])
        if not (lx1 <= cx <= lx2 and ly1 <= cy <= ly2):
            continue
        if metrics["vertical_overlap"] < 0.55 or not (0.40 <= height_ratio <= 1.15):
            continue
        candidates.append({**candidate, "match_metrics": metrics})
    if not candidates:
        decision.update(status="kept-original", reason="no aligned CRAFT title component")
        return None, decision

    x1 = min(item["bbox_px"]["x"] for item in candidates)
    y1 = min(item["bbox_px"]["y"] for item in candidates)
    x2 = max(item["bbox_px"]["x"] + item["bbox_px"]["width"] for item in candidates)
    y2 = max(item["bbox_px"]["y"] + item["bbox_px"]["height"] for item in candidates)
    merged = {"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1}
    width_ratio = merged["width"] / max(1.0, loose["width"])
    height_ratio = merged["height"] / max(1.0, loose["height"])
    area_ratio = width_ratio * height_ratio
    merged_metrics = _overlap(loose, merged)
    max_confidence = max(float(item.get("confidence") or 0.0) for item in candidates)
    endpoint_bounds = _char_x_bounds(ocr_item.get("word_boxes"))
    endpoint_slack = max(4.0, loose["height"] * 0.15)
    endpoint_ok = endpoint_bounds is None or (
        x1 <= endpoint_bounds[0] + endpoint_slack and x2 >= endpoint_bounds[1] - endpoint_slack
    )
    expansion = {
        "left": max(0.0, lx1 - x1),
        "top": max(0.0, ly1 - y1),
        "right": max(0.0, x2 - lx2),
        "bottom": max(0.0, y2 - ly2),
    }
    expansion_limit = loose["height"] * 0.25
    gates = {
        "width_ratio_0.55_1.05": 0.55 <= width_ratio <= 1.05,
        "height_ratio_0.45_1.05": 0.45 <= height_ratio <= 1.05,
        "area_reduction_0.30_0.98": 0.30 <= area_ratio <= 0.98,
        "craft_confidence_gte_0.70": max_confidence >= CRAFT_TEXT_THRESHOLD,
        "overlap_or_bounded_edge_expansion": (
            merged_metrics["b_coverage"] >= 0.92
            or max(expansion.values()) <= expansion_limit
        ),
        "recognition_endpoints_covered": endpoint_ok,
        "inside_image": x1 >= 0 and y1 >= 0 and x2 <= image_width and y2 <= image_height,
    }
    decision.update(
        candidate_count=len(candidates),
        candidate_ids=[item["craft_id"] for item in candidates],
        proposed_bbox_px=merged,
        width_ratio=round(width_ratio, 4),
        height_ratio=round(height_ratio, 4),
        area_ratio=round(area_ratio, 4),
        craft_confidence=round(max_confidence, 4),
        recognition_endpoint_bounds=list(endpoint_bounds) if endpoint_bounds else None,
        outward_expansion_px=expansion,
        outward_expansion_limit_px=round(expansion_limit, 3),
        gates=gates,
    )
    if not all(gates.values()):
        decision.update(status="kept-original", reason="CRAFT title proposal failed conservative gates")
        return None, decision
    decision.update(status="refined", reason="complete aligned CRAFT character/affinity title region")
    return merged, decision


def merge_same_line_title_fragments(
    ocr_items: list[dict[str, Any]],
    craft_boxes: list[dict[str, Any]],
    image_width: int,
    image_height: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Consolidate fragmented OCR boxes when one CRAFT component spans a line.

    The merged detection is geometry-only: downstream OCR may use its box to
    correct an existing caption element, but may not replace text or add a new
    text element from incomplete recognition fragments.
    """
    used: set[int] = set()
    additions: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    ordered_craft = sorted(
        craft_boxes,
        key=lambda item: item["bbox_px"]["width"] * item["bbox_px"]["height"],
        reverse=True,
    )
    for craft in ordered_craft:
        if float(craft.get("confidence") or 0.0) < CRAFT_TEXT_THRESHOLD:
            continue
        craft_box = craft["bbox_px"]
        matches: list[tuple[int, dict[str, Any], dict[str, float]]] = []
        for index, item in enumerate(ocr_items):
            if index in used:
                continue
            eligible, _reason = is_large_title(item, image_width, image_height)
            if not eligible:
                continue
            box = item.get("bbox_px") or {}
            metrics = _overlap(box, craft_box)
            height_ratio = craft_box["height"] / max(1.0, box["height"])
            if (
                metrics["a_coverage"] >= 0.45
                and metrics["vertical_overlap"] >= 0.55
                and 0.45 <= height_ratio <= 1.15
            ):
                matches.append((index, item, metrics))
        if len(matches) < 2:
            continue
        centers = [item["bbox_px"]["y"] + item["bbox_px"]["height"] / 2 for _idx, item, _metrics in matches]
        heights = [item["bbox_px"]["height"] for _idx, item, _metrics in matches]
        if max(centers) - min(centers) > max(heights) * 0.25:
            decisions.append(
                {
                    "status": "rejected-multiline-fragments",
                    "craft_id": craft["craft_id"],
                    "fragment_texts": [item.get("text") for _idx, item, _metrics in matches],
                }
            )
            continue
        union_x1 = min(item["bbox_px"]["x"] for _idx, item, _metrics in matches)
        union_y1 = min(item["bbox_px"]["y"] for _idx, item, _metrics in matches)
        union_x2 = max(item["bbox_px"]["x"] + item["bbox_px"]["width"] for _idx, item, _metrics in matches)
        union_y2 = max(item["bbox_px"]["y"] + item["bbox_px"]["height"] for _idx, item, _metrics in matches)
        union = {"x": union_x1, "y": union_y1, "width": union_x2 - union_x1, "height": union_y2 - union_y1}
        width_ratio = craft_box["width"] / max(1.0, union["width"])
        containment = _overlap(union, craft_box)["b_coverage"]
        if not (0.65 <= width_ratio <= 1.05 and containment >= 0.90):
            continue
        matches.sort(key=lambda value: value[1]["bbox_px"]["x"])
        fragment_texts = [str(item.get("text") or "").strip() for _idx, item, _metrics in matches]
        merged = {
            "text": " ".join(text for text in fragment_texts if text),
            "score": min(float(item.get("score") or 0.0) for _idx, item, _metrics in matches),
            "bbox_px": dict(craft_box),
            "bbox": outward_pixel_box_to_yxyx(craft_box, image_width, image_height),
            "recognition_bbox_px": union,
            "source": "craft-title-fragment-merge",
            "scale": max(int(item.get("scale") or 0) for _idx, item, _metrics in matches),
            "polygon": craft.get("polygon"),
            "word_boxes": None,
            "geometry": {
                "status": "craft-title-refined",
                "geometry_only": True,
                "source": "one CRAFT component spanning same-baseline OCR fragments",
                "craft_id": craft["craft_id"],
                "fragment_texts": fragment_texts,
                "fragment_boxes": [item["bbox_px"] for _idx, item, _metrics in matches],
                "craft_bbox_px": craft_box,
            },
        }
        used.update(index for index, _item, _metrics in matches)
        additions.append(merged)
        decisions.append(
            {
                "status": "refined",
                "eligible": True,
                "reason": "same-baseline OCR fragments consolidated by one CRAFT component",
                "text": merged["text"],
                "geometry_only": True,
                "craft_id": craft["craft_id"],
                "fragment_texts": fragment_texts,
                "original_bbox_px": union,
                "proposed_bbox_px": craft_box,
            }
        )
    output = [item for index, item in enumerate(ocr_items) if index not in used]
    output.extend(additions)
    return output, decisions


class CraftTitleRefiner:
    def __init__(self, device: str = "cuda"):
        started = time.perf_counter()
        import torch

        craft_module, self.craft_utils, self.imgproc = _load_official_modules()
        self.torch = torch
        self.device = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
        self.net = craft_module.CRAFT()
        state = torch.load(CRAFT_WEIGHT, map_location="cpu", weights_only=True)
        state = {str(key).removeprefix("module."): value for key, value in state.items()}
        self.net.load_state_dict(state, strict=True)
        self.net.to(self.device).eval()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.load_sec = time.perf_counter() - started

        warmup_started = time.perf_counter()
        warmup = torch.zeros((1, 3, 512, 768), dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            self.net(warmup)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.warmup_sec = time.perf_counter() - warmup_started
        del warmup
        self.profile = {
            **preflight_craft(),
            "device": str(self.device),
            "model_load_sec": round(self.load_sec, 4),
            "warmup_sec": round(self.warmup_sec, 4),
            "warmup_shape": [1, 3, 512, 768],
        }

    def detect(self, image: Image.Image, artifact_dir: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        torch = self.torch
        total_started = time.perf_counter()
        preprocess_started = time.perf_counter()
        rgb = np.asarray(image.convert("RGB"))
        resized, ratio, _heatmap_size = self.imgproc.resize_aspect_ratio(
            rgb, CRAFT_CANVAS_SIZE, interpolation=cv2.INTER_LINEAR, mag_ratio=1.0
        )
        tensor = torch.from_numpy(self.imgproc.normalizeMeanVariance(resized)).permute(2, 0, 1)
        tensor = tensor.unsqueeze(0).to(self.device, non_blocking=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        preprocess_sec = time.perf_counter() - preprocess_started

        inference_started = time.perf_counter()
        with torch.inference_mode():
            output, _features = self.net(tensor)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        inference_sec = time.perf_counter() - inference_started

        post_started = time.perf_counter()
        score_text = output[0, :, :, 0].float().cpu().numpy()
        score_link = output[0, :, :, 1].float().cpu().numpy()
        boxes, _polygons = self.craft_utils.getDetBoxes(
            score_text,
            score_link,
            CRAFT_TEXT_THRESHOLD,
            CRAFT_LINK_THRESHOLD,
            CRAFT_LOW_TEXT,
            False,
        )
        inverse_ratio = 1.0 / ratio
        boxes = self.craft_utils.adjustResultCoordinates(boxes, inverse_ratio, inverse_ratio)
        detections: list[dict[str, Any]] = []
        for index, polygon in enumerate(boxes):
            box = _axis_box(polygon)
            # Confidence is sampled from the learned character-region map inside
            # the proposal, not inferred from the OCR transcription.
            hx1 = max(0, int(np.floor(box["x"] * ratio / 2)))
            hy1 = max(0, int(np.floor(box["y"] * ratio / 2)))
            hx2 = min(score_text.shape[1], int(np.ceil((box["x"] + box["width"]) * ratio / 2)))
            hy2 = min(score_text.shape[0], int(np.ceil((box["y"] + box["height"]) * ratio / 2)))
            support = score_text[hy1:hy2, hx1:hx2]
            confidence = float(support.max()) if support.size else 0.0
            detections.append(
                {
                    "craft_id": f"craft-{index:04d}",
                    "bbox_px": box,
                    "polygon": np.asarray(polygon, dtype=float).round(3).tolist(),
                    "confidence": confidence,
                }
            )
        artifact_write_sec = 0.0
        if artifact_dir is not None:
            artifact_started = time.perf_counter()
            artifact_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(artifact_dir / "craft-character-map.png"), self.imgproc.cvt2HeatmapImg(score_text))
            cv2.imwrite(str(artifact_dir / "craft-affinity-map.png"), self.imgproc.cvt2HeatmapImg(score_link))
            artifact_write_sec = time.perf_counter() - artifact_started
        postprocess_sec = time.perf_counter() - post_started - artifact_write_sec
        del tensor, output, _features
        timing = {
            "preprocess_sec": round(preprocess_sec, 4),
            "inference_sec": round(inference_sec, 4),
            "postprocess_sec": round(postprocess_sec, 4),
            "artifact_heatmap_write_sec": round(artifact_write_sec, 4),
            "total_sec": round(time.perf_counter() - total_started, 4),
            "input_shape": [int(resized.shape[0]), int(resized.shape[1])],
            "detection_count": len(detections),
        }
        return detections, timing

    def refine(
        self,
        image: Image.Image,
        ocr_items: list[dict[str, Any]],
        artifact_dir: Path | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        craft_boxes, timing = self.detect(image, artifact_dir)
        working_items, fragment_decisions = merge_same_line_title_fragments(
            ocr_items, craft_boxes, image.width, image.height
        )
        output: list[dict[str, Any]] = []
        decisions: list[dict[str, Any]] = list(fragment_decisions)
        for item in working_items:
            updated = dict(item)
            if bool((item.get("geometry") or {}).get("geometry_only")):
                output.append(updated)
                continue
            proposal, decision = select_craft_title_box(item, craft_boxes, image.width, image.height)
            if proposal is not None:
                updated["recognition_bbox_px"] = item.get("bbox_px")
                updated["bbox_px"] = proposal
                updated["bbox"] = outward_pixel_box_to_yxyx(proposal, image.width, image.height)
                updated["geometry"] = {
                    **decision,
                    "status": "craft-title-refined",
                    "decision_status": decision["status"],
                    "source": "CRAFT character-region and affinity maps",
                }
            else:
                updated["geometry"] = {
                    **decision,
                    "status": "ppocrv6-original",
                    "decision_status": decision["status"],
                    "source": "PP-OCRv6 detector polygon",
                }
            output.append(updated)
            decisions.append(decision)
        return output, {
            **self.profile,
            "timing": timing,
            "detections": craft_boxes,
            "decisions": decisions,
            "eligible_count": sum(bool(item.get("eligible")) for item in decisions),
            "refined_count": sum(item.get("status") == "refined" for item in decisions),
            "fragment_merge_count": sum(bool(item.get("geometry_only")) for item in fragment_decisions),
        }
