from __future__ import annotations

import copy
import difflib
import hashlib
import importlib
import importlib.metadata
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    from .craft_title import CraftTitleRefiner
    from .runtime_paths import fms_onnx_dir
except ImportError:
    from craft_title import CraftTitleRefiner
    from runtime_paths import fms_onnx_dir


MODEL_ROOT = fms_onnx_dir() / "paddleocr"
DESIGN_DETECTOR_ROOT = MODEL_ROOT / "PP-OCRv6_medium_det_onnx"
DESIGN_RECOGNIZER_ROOT = MODEL_ROOT / "PP-OCRv6_medium_rec_onnx"
PHOTO_MODEL_ROOT = fms_onnx_dir() / "ppocrv5-mobile"
MODEL_FILES = {
    "detector_model": (
        DESIGN_DETECTOR_ROOT / "inference.onnx",
        "eb13b44b25bb36f89528b68720af8a61d9cf381176107f465db1757b65d086e1",
    ),
    "detector_config": (
        DESIGN_DETECTOR_ROOT / "inference.yml",
        "7298d5ead546584af2504d03355f881ac7a7bc0eb1e282d3e159277c1d0af871",
    ),
    "recognizer_model": (
        DESIGN_RECOGNIZER_ROOT / "inference.onnx",
        "9c09abf0957f7968c7586464b7397b84ad2387a0497a351af40e9acc71b673ba",
    ),
    "recognizer_config": (
        DESIGN_RECOGNIZER_ROOT / "inference.yml",
        "991b700facf5b50a7de193468207d5f4255b538dde0d312ae3b7c7a9b6873129",
    ),
}
# A deliberately coarse pass is needed for display typography whose glyphs are
# too large for the detector at ordinary document scales.  The fine passes
# continue to own navigation/body copy.
DESIGN_SCALES = (640, 1600, 3200)
RECOGNITION_UNCLIP_RATIO = 1.40
_VERIFIED = False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preflight_design_ocr() -> dict[str, Any]:
    global _VERIFIED
    try:
        importlib.import_module("paddleocr")
    except ImportError as exc:
        raise RuntimeError(
            "paddleocr==3.7.0 is missing from the ComfyUI Python environment. "
            "Install this node's requirements with that same Python executable."
        ) from exc
    try:
        version = importlib.metadata.version("paddleocr")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    if version != "3.7.0":
        raise RuntimeError(
            f"FMS requires paddleocr==3.7.0, but ComfyUI loaded {version}. "
            "Upgrade it using the ComfyUI Python executable and restart ComfyUI."
        )
    try:
        onnxruntime = importlib.import_module("onnxruntime")
    except ImportError as exc:
        raise RuntimeError(
            "ONNX Runtime is missing from the ComfyUI Python environment. Install "
            "onnxruntime-gpu for CUDA or onnxruntime for CPU, then restart ComfyUI."
        ) from exc
    hashes: dict[str, str] = {}
    for name, (path, expected) in MODEL_FILES.items():
        if not path.is_file():
            raise RuntimeError(
                f"Official PP-OCRv6 medium {name} is missing: {path}. "
                "Install both official ONNX model directories under "
                "ComfyUI/models/onnx/fms/paddleocr."
            )
        actual = _sha256(path) if not _VERIFIED else expected
        if actual.casefold() != expected.casefold():
            raise RuntimeError(
                f"PP-OCRv6 medium {name} hash mismatch: expected {expected}, got {actual}"
            )
        hashes[name] = actual
    _VERIFIED = True
    return {
        "paddleocr_version": version,
        "model": "PP-OCRv6-medium",
        "model_root": str(MODEL_ROOT),
        "hashes": hashes,
        "scales": list(DESIGN_SCALES),
        "backend": "onnxruntime",
        "onnxruntime_version": str(getattr(onnxruntime, "__version__", "unknown")),
        "providers": list(onnxruntime.get_available_providers()),
    }


def _load_rapidocr() -> Any:
    try:
        rapidocr = importlib.import_module("rapidocr")
        version = importlib.metadata.version("rapidocr")
    except (ImportError, importlib.metadata.PackageNotFoundError) as exc:
        raise RuntimeError(
            "rapidocr==3.9.1 is required only for the photo-route PP-OCRv5 "
            "profile. Install this node's requirements in the ComfyUI Python environment."
        ) from exc
    if version != "3.9.1":
        raise RuntimeError(f"Photo OCR requires rapidocr==3.9.1, but ComfyUI loaded {version}.")
    return rapidocr


def _load_paddleocr() -> Any:
    # Explicit local model directories below make these download guards a
    # second line of defense, not a model-discovery mechanism.
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "BOS")
    preflight_design_ocr()
    return importlib.import_module("paddleocr").PaddleOCR


def _axis_box(polygon: Any) -> dict[str, float]:
    points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    return {"x": float(x1), "y": float(y1), "width": float(x2 - x1), "height": float(y2 - y1)}


def _json_native(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_native(item) for item in value]
    return value


def _xyxy(box: dict[str, float]) -> tuple[float, float, float, float]:
    return box["x"], box["y"], box["x"] + box["width"], box["y"] + box["height"]


def _overlap(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    ax1, ay1, ax2, ay2 = _xyxy(a)
    bx1, by1, bx2, by2 = _xyxy(b)
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    aa, ba = max(1.0, (ax2 - ax1) * (ay2 - ay1)), max(1.0, (bx2 - bx1) * (by2 - by1))
    union = aa + ba - inter
    vertical = ih / max(1.0, min(ay2 - ay1, by2 - by1))
    return {
        "iou": inter / union if union > 0 else 0.0,
        "a_coverage": inter / aa,
        "b_coverage": inter / ba,
        "vertical_overlap": vertical,
    }


def _clean_text(value: Any) -> str:
    return re.sub(r"\W+", "", str(value or "").casefold())


def _similarity(a: Any, b: Any) -> float:
    return difflib.SequenceMatcher(None, _clean_text(a), _clean_text(b)).ratio()


def merge_multiscale_detections(candidates: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    clusters: list[list[dict[str, Any]]] = []
    decisions: list[dict[str, Any]] = []
    for candidate in sorted(candidates, key=lambda item: (item["bbox_px"]["y"], item["bbox_px"]["x"])):
        selected: list[dict[str, Any]] | None = None
        for cluster in clusters:
            reference = cluster[0]
            metrics = _overlap(candidate["bbox_px"], reference["bbox_px"])
            text_match = _similarity(candidate["text"], reference["text"])
            if (
                metrics["vertical_overlap"] >= 0.60
                and (metrics["iou"] >= 0.25 or min(metrics["a_coverage"], metrics["b_coverage"]) >= 0.55)
                and text_match >= 0.72
            ):
                selected = cluster
                break
        if selected is None:
            clusters.append([candidate])
        else:
            selected.append(candidate)

    merged: list[dict[str, Any]] = []
    for cluster in clusters:
        winner = max(
            cluster,
            key=lambda item: (
                round(float(item.get("score") or 0.0), 4)
                + 0.07 * len(_clean_text(item["text"])),
                item["bbox_px"]["width"] * item["bbox_px"]["height"],
            ),
        )
        merged.append(copy.deepcopy(winner))
        decisions.append(
            {
                "status": "selected",
                "selected_text": winner["text"],
                "selected_scale": winner["scale"],
                "candidate_count": len(cluster),
                "candidates": [
                    {"text": item["text"], "score": item["score"], "scale": item["scale"], "bbox_px": item["bbox_px"]}
                    for item in cluster
                ],
            }
        )

    keep: list[dict[str, Any]] = []
    for candidate in sorted(merged, key=lambda item: len(_clean_text(item["text"])), reverse=True):
        short = len(_clean_text(candidate["text"])) <= 2
        contained = None
        if short:
            for other in keep:
                metrics = _overlap(candidate["bbox_px"], other["bbox_px"])
                if metrics["a_coverage"] >= 0.72 and metrics["vertical_overlap"] >= 0.60:
                    contained = other
                    break
        if contained is not None:
            decisions.append(
                {
                    "status": "rejected-contained-fragment",
                    "text": candidate["text"],
                    "bbox_px": candidate["bbox_px"],
                    "container_text": contained["text"],
                }
            )
            continue
        keep.append(candidate)

    # Multiscale detection can return both a complete line and the individual
    # words inside it (for example, "Shop Smart" plus "Shop" and "Smart").
    # It can also return a low-confidence coarse transcription over the exact
    # same pixels as a high-confidence fine transcription.  Resolve both using
    # spatial/text evidence; this is not a blanket box contraction or a
    # fixture-specific word list.
    rejected: set[int] = set()
    for left_index, left in enumerate(keep):
        if left_index in rejected:
            continue
        for right_index in range(left_index + 1, len(keep)):
            if right_index in rejected:
                continue
            right = keep[right_index]
            metrics = _overlap(left["bbox_px"], right["bbox_px"])
            if metrics["vertical_overlap"] < 0.60:
                continue
            left_text, right_text = _clean_text(left["text"]), _clean_text(right["text"])
            left_inside = metrics["a_coverage"] >= 0.72
            right_inside = metrics["b_coverage"] >= 0.72
            nested_text = (
                left_text != right_text
                and ((left_text in right_text and left_inside) or (right_text in left_text and right_inside))
            )
            same_region = (
                metrics["iou"] >= 0.55
                or (metrics["a_coverage"] >= 0.75 and metrics["b_coverage"] >= 0.75)
                or (
                    max(metrics["a_coverage"], metrics["b_coverage"]) >= 0.90
                    and min(metrics["a_coverage"], metrics["b_coverage"]) >= 0.45
                )
            )
            if nested_text:
                loser_index = left_index if len(left_text) < len(right_text) else right_index
                winner = right if loser_index == left_index else left
                loser = keep[loser_index]
                rejected.add(loser_index)
                decisions.append(
                    {
                        "status": "rejected-contained-line-fragment",
                        "text": loser["text"],
                        "bbox_px": loser["bbox_px"],
                        "container_text": winner["text"],
                    }
                )
                if loser_index == left_index:
                    break
            elif same_region:
                left_rank = (round(float(left.get("score") or 0.0), 4), int(left.get("scale") or 0))
                right_rank = (round(float(right.get("score") or 0.0), 4), int(right.get("scale") or 0))
                loser_index = right_index if left_rank >= right_rank else left_index
                winner = left if loser_index == right_index else right
                loser = keep[loser_index]
                rejected.add(loser_index)
                decisions.append(
                    {
                        "status": "rejected-overlapping-alternative",
                        "text": loser["text"],
                        "score": loser.get("score"),
                        "bbox_px": loser["bbox_px"],
                        "selected_text": winner["text"],
                        "selected_score": winner.get("score"),
                    }
                )
                if loser_index == left_index:
                    break
    keep = [item for index, item in enumerate(keep) if index not in rejected]
    keep.sort(key=lambda item: (item["bbox_px"]["y"], item["bbox_px"]["x"]))
    return keep, decisions


class DesignOCREngine:
    def __init__(self, provider: str, device_id: int = 0):
        PaddleOCR = _load_paddleocr()
        device = f"gpu:{int(device_id)}" if provider == "CUDAExecutionProvider" else "cpu"
        provider_options = {"device_id": int(device_id)} if provider != "CPUExecutionProvider" else {}
        self.engine = PaddleOCR(
            text_detection_model_name="PP-OCRv6_medium_det",
            text_detection_model_dir=str(DESIGN_DETECTOR_ROOT),
            text_recognition_model_name="PP-OCRv6_medium_rec",
            text_recognition_model_dir=str(DESIGN_RECOGNIZER_ROOT),
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            engine="onnxruntime",
            device=device,
            engine_config={"providers": [provider], "provider_options": [provider_options]},
            text_det_limit_side_len=max(DESIGN_SCALES),
            text_det_limit_type="max",
            text_det_unclip_ratio=RECOGNITION_UNCLIP_RATIO,
            text_rec_score_thresh=0.50,
            return_word_box=True,
        )
        self.profile = preflight_design_ocr()
        self.profile.update({"provider": provider, "device_id": int(device_id), "pipeline": "official-paddleocr"})
        self.craft = CraftTitleRefiner("cuda" if provider == "CUDAExecutionProvider" else "cpu")

    def run(self, image: Image.Image, artifact_dir: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        started = time.perf_counter()
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        # PaddleOCR's ndarray interface follows OpenCV BGR convention. This is
        # equivalent to its file loader and avoids a temporary product input.
        model_input = rgb[..., ::-1].copy()
        height, width = rgb.shape[:2]
        all_candidates: list[dict[str, Any]] = []
        scale_audits: list[dict[str, Any]] = []
        for scale in DESIGN_SCALES:
            outputs = list(self.engine.predict(
                model_input,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                text_det_limit_side_len=int(scale),
                text_det_limit_type="max",
                text_det_unclip_ratio=RECOGNITION_UNCLIP_RATIO,
                text_rec_score_thresh=0.50,
                return_word_box=True,
            ))
            output = outputs[0] if outputs else {}
            scale_items: list[dict[str, Any]] = []
            boxes = list(output.get("rec_polys") or [])
            texts = list(output.get("rec_texts") or [])
            scores = list(output.get("rec_scores") or [])
            words = list(output.get("text_word_boxes") or [])
            for index, (polygon, text) in enumerate(zip(boxes, texts)):
                score = float(scores[index]) if index < len(scores) else 1.0
                word_result = _json_native(words[index]) if index < len(words) else None
                detector_box = _axis_box(polygon)
                item = {
                    "text": " ".join(str(text).split()),
                    "score": score,
                    "bbox_px": detector_box,
                    "bbox": [
                        round(detector_box["y"] / height * 1000),
                        round(detector_box["x"] / width * 1000),
                        round((detector_box["y"] + detector_box["height"]) / height * 1000),
                        round((detector_box["x"] + detector_box["width"]) / width * 1000),
                    ],
                    "source": "official-paddleocr-ppocrv6-medium-multiscale",
                    "scale": scale,
                    "polygon": np.asarray(polygon, dtype=float).round(3).tolist(),
                    "word_boxes": copy.deepcopy(word_result),
                    "geometry": {"status": "ppocrv6-original", "unclip_ratio": RECOGNITION_UNCLIP_RATIO},
                }
                all_candidates.append(item)
                scale_items.append(
                    {"text": item["text"], "score": score, "polygon": item["polygon"], "bbox_px": item["bbox_px"]}
                )
            scale_audits.append(
                {
                    "scale": scale,
                    "detector_max_side": scale,
                    "recognition_unclip_ratio": RECOGNITION_UNCLIP_RATIO,
                    "count": len(scale_items),
                    "items": scale_items,
                    "text_det_params": _json_native(output.get("text_det_params") or {}),
                }
            )
        merged, merge_decisions = merge_multiscale_detections(all_candidates)
        craft_dir = artifact_dir / "craft" if artifact_dir is not None else None
        refined, craft_audit = self.craft.refine(image.convert("RGB"), merged, craft_dir)
        return refined, {
            **self.profile,
            "elapsed_sec": round(time.perf_counter() - started, 3),
            "raw_candidate_count": len(all_candidates),
            "merged_count": len(refined),
            "recognition_unclip_ratio": RECOGNITION_UNCLIP_RATIO,
            "detector_scale_control": "official PaddleOCR per-call text_det_limit_side_len",
            "scale_runs": scale_audits,
            "merge_decisions": merge_decisions,
            "title_geometry": craft_audit,
        }


def create_photo_engine(provider: str, device_id: int = 0) -> Any:
    """Create the existing PP-OCRv5 mobile photo profile on the pinned runtime."""
    rapidocr = _load_rapidocr()
    paths = {
        "det": PHOTO_MODEL_ROOT / "ch_PP-OCRv5_det_mobile.onnx",
        "rec": PHOTO_MODEL_ROOT / "en_PP-OCRv5_rec_mobile.onnx",
        "cls": PHOTO_MODEL_ROOT / "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise RuntimeError(
            "PP-OCRv5 mobile photo models are missing from ComfyUI/models/onnx/fms: "
            f"{missing}"
        )
    return rapidocr.RapidOCR(
        params={
            "Global.use_cls": True,
            "Global.log_level": "warning",
            "Det.engine_type": rapidocr.EngineType.ONNXRUNTIME,
            "Det.lang_type": rapidocr.LangDet.CH,
            "Det.model_type": rapidocr.ModelType.MOBILE,
            "Det.ocr_version": rapidocr.OCRVersion.PPOCRV5,
            "Det.model_path": str(paths["det"]),
            "Rec.engine_type": rapidocr.EngineType.ONNXRUNTIME,
            "Rec.lang_type": rapidocr.LangRec.EN,
            "Rec.model_type": rapidocr.ModelType.MOBILE,
            "Rec.ocr_version": rapidocr.OCRVersion.PPOCRV5,
            "Rec.model_path": str(paths["rec"]),
            "Cls.engine_type": rapidocr.EngineType.ONNXRUNTIME,
            "Cls.lang_type": rapidocr.LangDet.CH,
            "Cls.model_type": rapidocr.ModelType.MOBILE,
            "Cls.ocr_version": rapidocr.OCRVersion.PPOCRV4,
            "Cls.model_path": str(paths["cls"]),
            "EngineConfig.onnxruntime.providers": [(provider, {"device_id": int(device_id)})],
        }
    )
