from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from craft_title import is_large_title  # noqa: E402
from design_ocr import DesignOCREngine  # noqa: E402
from ocr import refine_caption  # noqa: E402
from records import caption_elements, write_json, yxyx_to_pixel_box  # noqa: E402


DEFAULT_TARGETS = (
    "234cc47abcfd2f25ff1f9aaf65aeca34",
    "original-51fa9766d501a967f745b6f814a6d972",
    "adf55f73ef5668b3fdbd1464154dcc83",
)


def load_items(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def find_record(items: list[dict], target: str) -> dict:
    wanted = Path(target).stem.casefold()
    for item in items:
        if Path(str(item.get("source_path") or "")).stem.casefold() == wanted:
            return copy.deepcopy(item)
    raise KeyError(f"No frozen fusion record for {target}")


def bounds(box: dict) -> tuple[int, int, int, int]:
    x1 = round(float(box["x"]))
    y1 = round(float(box["y"]))
    return x1, y1, round(x1 + float(box["width"])), round(y1 + float(box["height"]))


def draw_title_boxes(image: Image.Image, detections: list[dict], mode: str) -> Image.Image:
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    for item in detections:
        eligible, _reason = is_large_title(item, image.width, image.height)
        if not eligible:
            continue
        if mode == "baseline":
            box, color = item.get("recognition_bbox_px") or item["bbox_px"], "#ff3ea5"
        else:
            box = yxyx_to_pixel_box(item.get("bbox"), image.width, image.height) or item["bbox_px"]
            color = "#25d9ff" if item.get("geometry", {}).get("status") == "craft-title-refined" else "#ffb020"
        xyxy = bounds(box)
        outside = (max(0, xyxy[0] - 3), max(0, xyxy[1] - 3), min(image.width - 1, xyxy[2] + 3), min(image.height - 1, xyxy[3] + 3))
        draw.rectangle(outside, outline=color, width=3)
        draw.text((xyxy[0] + 4, max(0, xyxy[1] - 28)), str(item.get("text") or ""), fill=color)
    return output


def draw_craft_proposals(image: Image.Image, audit: dict) -> Image.Image:
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    used = {
        craft_id
        for decision in audit.get("decisions", [])
        if decision.get("eligible")
        for craft_id in ([decision.get("craft_id")] if decision.get("geometry_only") else decision.get("candidate_ids", []))
        if craft_id
    }
    for item in audit.get("detections", []):
        if item.get("craft_id") not in used:
            continue
        xyxy = bounds(item["bbox_px"])
        outside = (max(0, xyxy[0] - 3), max(0, xyxy[1] - 3), min(image.width - 1, xyxy[2] + 3), min(image.height - 1, xyxy[3] + 3))
        draw.rectangle(outside, outline="#35ff74", width=3)
        draw.text((xyxy[0] + 4, max(0, xyxy[1] - 28)), item["craft_id"], fill="#35ff74")
    return output


def card(image: Image.Image, label: str, size: tuple[int, int] = (800, 630)) -> Image.Image:
    width, height = size
    source = image.copy()
    source.thumbnail((width - 20, height - 45), Image.Resampling.LANCZOS)
    output = Image.new("RGB", size, "#101010")
    output.paste(source, ((width - source.width) // 2, 35 + (height - 45 - source.height) // 2))
    ImageDraw.Draw(output).text((10, 10), label, fill="white")
    return output


def make_grid(rows: list[list[tuple[str, Image.Image]]], path: Path) -> None:
    cell = (800, 630)
    sheet = Image.new("RGB", (cell[0] * 4, cell[1] * len(rows)), "#080808")
    for row_index, row in enumerate(rows):
        for column_index, (label, image) in enumerate(row):
            sheet.paste(card(image, label, cell), (column_index * cell[0], row_index * cell[1]))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def title_crop(image: Image.Image, box: dict, padding: int = 60) -> Image.Image:
    x1, y1, x2, y2 = bounds(box)
    return image.crop((max(0, x1 - padding), max(0, y1 - padding), min(image.width, x2 + padding), min(image.height, y2 + padding)))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run frozen-fusion design OCR plus CRAFT title geometry only.")
    parser.add_argument("--run-name", default="craft-large-titles-v1")
    parser.add_argument("--fused-run", default="_artifacts/full_cycle/shifty-design-20260711-v2")
    parser.add_argument("--output-dir", default="_artifacts/ocr_tuning")
    parser.add_argument("--targets", nargs="*", default=list(DEFAULT_TARGETS))
    args = parser.parse_args()

    root = (REPO_ROOT / args.output_dir / args.run_name).resolve()
    root.mkdir(parents=True, exist_ok=True)
    fused_path = (REPO_ROOT / args.fused_run / "03-fusion" / "records.json").resolve()
    frozen = load_items(fused_path)

    engine_started = time.perf_counter()
    engine = DesignOCREngine("CUDAExecutionProvider", 0)
    engine_init_sec = time.perf_counter() - engine_started
    rows: list[list[tuple[str, Image.Image]]] = []
    crop_rows: list[list[tuple[str, Image.Image]]] = []
    summaries: list[dict] = []
    final_records: list[dict] = []
    for target in args.targets:
        record = find_record(frozen, target)
        source = Path(str(record.get("source_path") or ""))
        image = Image.open(source).convert("RGB")
        item_root = root / source.stem
        detections, profile = engine.run(image, item_root / "geometry")
        craft_audit = profile["title_geometry"]
        baseline = draw_title_boxes(image, detections, "baseline")
        proposals = draw_craft_proposals(image, craft_audit)
        final = draw_title_boxes(image, detections, "final")
        rows.append(
            [
                (f"{source.stem} | original", image),
                ("PP-OCRv6 unclip=1.4 | eligible titles", baseline),
                ("CRAFT matched proposals", proposals),
                ("accepted CRAFT title boxes", final),
            ]
        )
        for item in detections:
            if item.get("geometry", {}).get("status") != "craft-title-refined":
                continue
            before_box = item["recognition_bbox_px"]
            after_box = item["bbox_px"]
            before = title_crop(baseline, before_box)
            after = title_crop(final, before_box)
            crop_rows.append(
                [
                    (f"{source.stem} | {item['text']} | before", before),
                    (f"{source.stem} | {item['text']} | CRAFT", after),
                    ("", Image.new("RGB", (10, 10), "#101010")),
                    ("", Image.new("RGB", (10, 10), "#101010")),
                ]
            )

        original_objects = copy.deepcopy(
            [item for item in caption_elements(record.get("caption")) if item.get("type") == "obj"]
        )
        caption, caption_audit = refine_caption(
            record.get("caption") or {}, detections, image.width, image.height, "design", 0.55, profile
        )
        objects_unchanged = original_objects == [
            item for item in caption_elements(caption) if item.get("type") == "obj"
        ]
        final_record = copy.deepcopy(record)
        final_record.update(stage="ocr", caption=caption, ocr={"profile": profile, "detections": detections, **caption_audit})
        final_records.append(final_record)
        item_summary = {
            "source": str(source),
            "ocr_total_sec": profile["elapsed_sec"],
            "craft_inference_timing": craft_audit["timing"],
            "craft_eligible_count": craft_audit["eligible_count"],
            "craft_refined_count": craft_audit["refined_count"],
            "title_decisions": [item for item in craft_audit["decisions"] if item.get("eligible")],
            "objects_unchanged": objects_unchanged,
        }
        summaries.append(item_summary)
        write_json(item_root / "record.json", final_record)
        write_json(item_root / "audit.json", {"profile": profile, "summary": item_summary})
        baseline.save(item_root / "01-ppocrv6-title-baseline.png")
        proposals.save(item_root / "02-craft-title-proposals.png")
        final.save(item_root / "03-craft-title-final.png")

    make_grid(rows, root / "comparison-grid.png")
    if crop_rows:
        make_grid(crop_rows, root / "title-crops-grid.png")
    total_craft_inference = sum(item["craft_inference_timing"]["inference_sec"] for item in summaries)
    summary = {
        "result": "PASS" if summaries and all(item["objects_unchanged"] for item in summaries) else "FAIL",
        "stages_run": ["ocr", "craft-title-geometry"],
        "vl_stages_run": False,
        "frozen_fusion_records": str(fused_path),
        "engine_init_sec_including_ocr_and_craft": round(engine_init_sec, 4),
        "craft_model_load_sec": engine.craft.profile["model_load_sec"],
        "craft_warmup_sec": engine.craft.profile["warmup_sec"],
        "craft_actual_inference_total_sec": round(total_craft_inference, 4),
        "craft_actual_inference_mean_sec_per_image": round(total_craft_inference / max(1, len(summaries)), 4),
        "items": summaries,
        "comparison_grid": str(root / "comparison-grid.png"),
        "title_crops_grid": str(root / "title-crops-grid.png"),
    }
    write_json(root / "records.json", {"schema_version": "fms-caption-v1", "stage": "ocr", "items": final_records})
    write_json(root / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["result"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
