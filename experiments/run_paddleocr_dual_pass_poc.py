from __future__ import annotations

import argparse
import copy
import difflib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(REPO_ROOT / "_artifacts" / "cache" / "paddleocr370"))
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "BOS")

from paddleocr import PaddleOCR  # noqa: E402
from runtime_paths import fms_onnx_dir  # noqa: E402


RECOGNITION_UNCLIP = 1.4
GEOMETRY_UNCLIP = 0.4
EXPECTED_H1 = {
    "234cc47abcfd2f25ff1f9aaf65aeca34": ["BUILD YOUR", "VISUAL STYLE", "WITH AI"],
    "original-51fa9766d501a967f745b6f814a6d972": ["DRIVE", "UP YOUR", "GAME"],
    "adf55f73ef5668b3fdbd1464154dcc83": ["IDENTITY", "FOR", "SHIFT"],
}


def clean(value: str) -> str:
    return re.sub(r"\W+", "", str(value or "")).casefold()


def records_by_stem(path: Path) -> dict[str, dict]:
    items = json.loads(path.read_text(encoding="utf-8"))["items"]
    return {Path(str(item["source_path"])).stem.casefold(): item for item in items}


def axis_box(polygon) -> dict[str, float]:
    points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    return {"x": float(x1), "y": float(y1), "width": float(x2 - x1), "height": float(y2 - y1)}


def xyxy(box) -> tuple[float, float, float, float]:
    return box["x"], box["y"], box["x"] + box["width"], box["y"] + box["height"]


def overlap(a, b) -> dict[str, float]:
    ax1, ay1, ax2, ay2 = xyxy(a)
    bx1, by1, bx2, by2 = xyxy(b)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    aa = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    ba = max(1.0, (bx2 - bx1) * (by2 - by1))
    return {
        "iou": inter / max(1.0, aa + ba - inter),
        "a_coverage": inter / aa,
        "b_coverage": inter / ba,
        "vertical": ih / max(1.0, min(ay2 - ay1, by2 - by1)),
    }


def match_polygons(source_polygons, target_polygons) -> list[int | None]:
    target_boxes = [axis_box(value) for value in target_polygons]
    used: set[int] = set()
    matches = []
    for source in source_polygons:
        source_box = axis_box(source)
        best = None
        for index, target_box in enumerate(target_boxes):
            if index in used:
                continue
            metrics = overlap(source_box, target_box)
            cx = target_box["x"] + target_box["width"] / 2
            cy = target_box["y"] + target_box["height"] / 2
            x1, y1, x2, y2 = xyxy(source_box)
            if metrics["vertical"] < 0.45 or not (metrics["b_coverage"] >= 0.50 or (x1 <= cx <= x2 and y1 <= cy <= y2)):
                continue
            score = metrics["b_coverage"] * 2 + metrics["vertical"] + metrics["iou"]
            if best is None or score > best[0]:
                best = (score, index)
        if best is None:
            matches.append(None)
        else:
            used.add(best[1])
            matches.append(best[1])
    return matches


def restore_spacing(text: str, caption_texts: list[str]) -> tuple[str, str | None]:
    needle = clean(text)
    if not needle:
        return text, None
    for candidate in caption_texts:
        positions = [index for index, char in enumerate(candidate) if char.isalnum()]
        haystack = "".join(candidate[index].casefold() for index in positions)
        start = haystack.find(needle)
        if start < 0:
            continue
        end = start + len(needle) - 1
        restored = candidate[positions[start] : positions[end] + 1].strip()
        if clean(restored) == needle and (" " in restored or " " not in text):
            return restored, candidate
    return text, None


def endpoint_guard(
    expanded_text: str,
    compact_text: str | None,
    compact_box: dict[str, float],
    expanded_box: dict[str, float],
) -> tuple[float, float, dict]:
    x1, _y1, x2, _y2 = xyxy(compact_box)
    audit = {"compact_text": compact_text, "left_chars_restored": 0, "right_chars_restored": 0}
    expanded = clean(expanded_text)
    compact = clean(compact_text or "")
    if not expanded or not compact or len(compact) < 2:
        return x1, x2, audit
    char_width = compact_box["width"] / max(1, len(compact))
    if expanded.endswith(compact) and len(expanded) - len(compact) <= 2:
        missing = len(expanded) - len(compact)
        x1 = max(expanded_box["x"], x1 - char_width * missing)
        audit["left_chars_restored"] = missing
    if expanded.startswith(compact) and len(expanded) - len(compact) <= 2:
        missing = len(expanded) - len(compact)
        expanded_x2 = expanded_box["x"] + expanded_box["width"]
        x2 = min(expanded_x2, x2 + char_width * missing)
        audit["right_chars_restored"] = missing
    return x1, x2, audit


def compact_rec_text(compact_result, polygon) -> str | None:
    box = axis_box(polygon)
    best = None
    for text, rec_polygon in zip(compact_result["rec_texts"], compact_result["rec_polys"]):
        metrics = overlap(box, axis_box(rec_polygon))
        score = metrics["iou"] + metrics["a_coverage"] + metrics["b_coverage"]
        if best is None or score > best[0]:
            best = (score, text)
    return best[1] if best and best[0] >= 1.0 else None


def fuse_results(image: Image.Image, expanded, compact, caption_texts: list[str]) -> tuple[list[dict], list[dict]]:
    matches = match_polygons(expanded["rec_polys"], compact["dt_polys"])
    output, audit = [], []
    for index, (text, score, loose_polygon) in enumerate(zip(expanded["rec_texts"], expanded["rec_scores"], expanded["rec_polys"])):
        match = matches[index]
        if match is None:
            polygon = loose_polygon
            geometry_source = "expanded-fallback"
            compact_text = None
        else:
            polygon = compact["dt_polys"][match]
            geometry_source = "compact-db"
            compact_text = compact_rec_text(compact, polygon)
        box = axis_box(polygon)
        gx1, gx2, endpoint_audit = endpoint_guard(text, compact_text, box, axis_box(loose_polygon))
        _x1, gy1, _x2, gy2 = xyxy(box)
        margin = int(max(2, min(8, round((gy2 - gy1) * 0.03))))
        x1 = max(0, int(np.floor(gx1)) - margin)
        y1 = max(0, int(np.floor(gy1)) - margin)
        x2 = min(image.width, int(np.ceil(gx2)) + margin)
        y2 = min(image.height, int(np.ceil(gy2)) + margin)
        restored_text, spacing_source = restore_spacing(str(text), caption_texts)
        item = {
            "text": restored_text,
            "raw_recognition_text": str(text),
            "score": float(score),
            "bbox_px": {"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1},
            "geometry_source": geometry_source,
        }
        output.append(item)
        audit.append(
            {
                **item,
                "expanded_polygon": np.asarray(loose_polygon).tolist(),
                "compact_polygon": np.asarray(polygon).tolist(),
                "compact_recognition_text": compact_text,
                "endpoint_guard": endpoint_audit,
                "spacing_source": spacing_source,
            }
        )
    return output, audit


def render(image: Image.Image, items: list[dict], label: str) -> Image.Image:
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    line_width = max(3, round(max(output.size) / 900))
    for index, item in enumerate(items):
        box = item["bbox_px"]
        bounds = (box["x"], box["y"], box["x"] + box["width"], box["y"] + box["height"])
        draw.rectangle(bounds, outline="#ff3ea5", width=line_width)
        draw.text((bounds[0] + 2, max(0, bounds[1] - 18)), f"{index:02d} {item['text']}", fill="#ff3ea5")
    draw.rectangle((0, 0, min(output.width, 1200), 58), fill="#111111")
    draw.text((12, 14), label, fill="white")
    return output


def make_grid(cards: list[Image.Image], columns: int, path: Path) -> None:
    rendered = []
    for source in cards:
        image = source.copy()
        image.thumbnail((760, 570), Image.Resampling.LANCZOS)
        card = Image.new("RGB", (780, 590), "#080808")
        card.paste(image, ((780 - image.width) // 2, (590 - image.height) // 2))
        rendered.append(card)
    rows = (len(rendered) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * 780, rows * 590), "#050505")
    for index, card in enumerate(rendered):
        sheet.paste(card, ((index % columns) * 780, (index // columns) * 590))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="paddleocr-dual-pass-poc-v1")
    parser.add_argument("--fused-records", default="_artifacts/full_cycle/shifty-design-20260711-v2/03-fusion/records.json")
    parser.add_argument("--targets", nargs="+", required=True)
    args = parser.parse_args()

    records = records_by_stem(Path(args.fused_records))
    root = REPO_ROOT / "_artifacts" / "ocr_tuning" / args.run_name
    root.mkdir(parents=True, exist_ok=True)
    ocr = PaddleOCR(
        text_detection_model_name="PP-OCRv6_medium_det",
        text_detection_model_dir=str(fms_onnx_dir() / "paddleocr" / "PP-OCRv6_medium_det_onnx"),
        text_recognition_model_name="PP-OCRv6_medium_rec",
        text_recognition_model_dir=str(fms_onnx_dir() / "paddleocr" / "PP-OCRv6_medium_rec_onnx"),
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        engine="onnxruntime",
        device="gpu:0",
        engine_config={"providers": ["CUDAExecutionProvider"], "provider_options": [{"device_id": 0}]},
        text_det_limit_side_len=1600,
        text_det_limit_type="max",
        return_word_box=True,
    )
    cards, summaries = [], []
    for target in args.targets:
        stem = Path(target).stem.casefold()
        record = copy.deepcopy(records[stem])
        source = Path(str(record["source_path"]))
        image = Image.open(source).convert("RGB")
        caption_texts = [str(item.get("text")) for item in record["caption"]["compositional_deconstruction"]["elements"] if item.get("type") == "text" and item.get("text")]
        started = time.perf_counter()
        expanded = list(ocr.predict(str(source), text_det_limit_side_len=1600, text_det_limit_type="max", text_det_unclip_ratio=RECOGNITION_UNCLIP, return_word_box=True))[0]
        compact = list(ocr.predict(str(source), text_det_limit_side_len=1600, text_det_limit_type="max", text_det_unclip_ratio=GEOMETRY_UNCLIP, return_word_box=True))[0]
        fused, audit = fuse_results(image, expanded, compact, caption_texts)
        expanded_items = [
            {"text": text, "bbox_px": axis_box(poly)}
            for text, poly in zip(expanded["rec_texts"], expanded["rec_polys"])
        ]
        compact_items = [
            {"text": text, "bbox_px": axis_box(poly)}
            for text, poly in zip(compact["rec_texts"], compact["rec_polys"])
        ]
        cards.extend(
            [
                render(image, expanded_items, f"official recognition crop unclip={RECOGNITION_UNCLIP}"),
                render(image, compact_items, f"compact OCR diagnostic unclip={GEOMETRY_UNCLIP}"),
                render(image, fused, "dual-pass text + compact DB geometry"),
            ]
        )
        expected = EXPECTED_H1[stem]
        found = {item["text"].upper() for item in fused}
        h1 = [item for item in fused if item["text"].upper() in expected]
        summary = {
            "source": str(source),
            "elapsed_sec": round(time.perf_counter() - started, 3),
            "expected_h1": expected,
            "found_h1": [text for text in expected if text in found],
            "h1_items": h1,
            "all_expected_found": all(text in found for text in expected),
            "expanded_count": len(expanded_items),
            "compact_recognition_count": len(compact_items),
            "final_count": len(fused),
            "audit": audit,
        }
        summaries.append(summary)
        print(json.dumps({key: summary[key] for key in ("source", "elapsed_sec", "found_h1", "all_expected_found")}), flush=True)
    make_grid(cards, 3, root / "comparison-grid.png")
    result = "PASS" if all(item["all_expected_found"] for item in summaries) else "FAIL"
    (root / "summary.json").write_text(json.dumps({"result": result, "recognition_unclip": RECOGNITION_UNCLIP, "geometry_unclip": GEOMETRY_UNCLIP, "items": summaries}, indent=2), encoding="utf-8")
    print(json.dumps({"result": result, "grid": str(root / "comparison-grid.png")}, indent=2))
    return 0 if result == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
