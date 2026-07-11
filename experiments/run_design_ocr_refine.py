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

from design_ocr import DesignOCREngine  # noqa: E402
from ocr import refine_caption  # noqa: E402
from preview import render  # noqa: E402
from records import caption_elements, pil_to_tensor, tensor_to_pil, write_json  # noqa: E402


def load_items(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def find_record(items: list[dict], target: str) -> dict:
    wanted = Path(target).stem.casefold()
    for item in items:
        if Path(str(item.get("source_path") or "")).stem.casefold() == wanted:
            return copy.deepcopy(item)
    raise KeyError(f"No record for {target}")


def detection_overlay(image: Image.Image, detections: list[dict]) -> Image.Image:
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    for index, item in enumerate(detections):
        polygon = item.get("polygon")
        if isinstance(polygon, list) and len(polygon) >= 3:
            points = [(round(float(point[0])), round(float(point[1]))) for point in polygon]
            draw.line(points + [points[0]], fill="#25d9ff", width=4)
        box = item.get("bbox_px") or {}
        bounds = (
            round(float(box.get("x") or 0)),
            round(float(box.get("y") or 0)),
            round(float(box.get("x") or 0) + float(box.get("width") or 0)),
            round(float(box.get("y") or 0) + float(box.get("height") or 0)),
        )
        draw.rectangle(bounds, outline="#ff3ea5", width=4)
        draw.text((bounds[0] + 2, max(0, bounds[1] - 18)), f"{index:02d} {item.get('text', '')}", fill="#ff3ea5")
    return output


def comparison_grid(cards: list[tuple[str, Image.Image]], path: Path) -> None:
    rendered = []
    for label, source in cards:
        image = source.convert("RGB")
        image.thumbnail((960, 720), Image.Resampling.LANCZOS)
        card = Image.new("RGB", (980, 760), "#111111")
        card.paste(image, ((980 - image.width) // 2, 30 + (710 - image.height) // 2))
        ImageDraw.Draw(card).text((12, 8), label, fill="white")
        rendered.append(card)
    sheet = Image.new("RGB", (1960, ((len(rendered) + 1) // 2) * 760), "#080808")
    for index, card in enumerate(rendered):
        sheet.paste(card, ((index % 2) * 980, (index // 2) * 760))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run only PP-OCRv6 design refinement from a persisted fused record.")
    parser.add_argument("--run-name", default="adf55-ppocrv6-medium-v1")
    parser.add_argument("--fused-run", default="_artifacts/full_cycle/shifty-design-20260711-v2")
    parser.add_argument("--baseline-ocr-run", default="_artifacts/full_cycle/shifty-design-20260711-v2")
    parser.add_argument("--target", default="adf55f73ef5668b3fdbd1464154dcc83.webp")
    parser.add_argument("--output-dir", default="_artifacts/ocr_tuning")
    args = parser.parse_args()

    started = time.perf_counter()
    fused_root = Path(args.fused_run).resolve()
    fused_record = find_record(load_items(fused_root / "03-fusion" / "records.json"), args.target)
    source = Path(str(fused_record.get("source_path") or ""))
    if not source.is_file():
        raise FileNotFoundError(source)
    image = Image.open(source).convert("RGB")
    root = (Path(args.output_dir) / args.run_name).resolve()
    geometry_dir = root / "geometry"

    engine = DesignOCREngine("CUDAExecutionProvider", 0)
    detections, profile = engine.run(image, geometry_dir)
    original_objects = copy.deepcopy([item for item in caption_elements(fused_record.get("caption")) if item.get("type") == "obj"])
    refined_caption, refine_audit = refine_caption(
        fused_record.get("caption") or {}, detections, image.width, image.height, "design", 0.55, profile
    )
    final_record = copy.deepcopy(fused_record)
    final_record.update(
        stage="ocr",
        caption=refined_caption,
        ocr={"enabled": True, "provider": "CUDAExecutionProvider", "profile": profile, "detections": detections, **refine_audit},
    )
    objects_unchanged = original_objects == [item for item in caption_elements(refined_caption) if item.get("type") == "obj"]

    tensor = pil_to_tensor(image)
    new_overlay = tensor_to_pil(render(tensor, refined_caption, "ocr"))
    raw_overlay = detection_overlay(image, detections)
    baseline_path = Path(args.baseline_ocr_run).resolve() / "04-ocr" / "records.json"
    baseline_record = find_record(load_items(baseline_path), args.target) if baseline_path.is_file() else None
    current_overlay = (
        tensor_to_pil(render(tensor, baseline_record.get("caption") or {}, "ocr")) if baseline_record else image.copy()
    )
    mask_path = geometry_dir / "accepted-text-mask.png"
    mask = Image.open(mask_path).convert("L").convert("RGB") if mask_path.is_file() else Image.new("RGB", image.size)
    root.mkdir(parents=True, exist_ok=True)
    current_overlay.save(root / "01-current-ocr.png")
    raw_overlay.save(root / "02-ppocrv6-raw-and-refined.png")
    mask.save(root / "03-accepted-text-mask.png")
    new_overlay.save(root / "04-new-ocr.png")
    comparison_grid(
        [
            ("current PP-OCRv5 mobile", current_overlay),
            ("PP-OCRv6 raw cyan / refined magenta", raw_overlay),
            ("accepted text foreground mask", mask),
            ("new PP-OCRv6 refined caption", new_overlay),
        ],
        root / "comparison-grid.png",
    )

    expected = {"IDENTITY", "FOR", "SHIFT"}
    by_text = {str(item.get("text") or "").upper(): item for item in detections}
    target_items = [by_text.get(text) for text in sorted(expected)]
    target_geometry_ok = all(
        item is not None
        and item.get("geometry", {}).get("status") == "refined"
        and float(item["geometry"].get("foreground_coverage") or 0) >= 0.99
        and not item["geometry"].get("edge_touches")
        and max(item["geometry"].get("padding_px", {}).values(), default=999)
        <= int(item["geometry"].get("padding_limit_px") or 0)
        for item in target_items
    )
    wrong_headlines = sorted(text for text in by_text if text in {"NDENTITY", "DENTITY", "SHI", "SHII"})
    result = "PASS" if expected.issubset(by_text) and not wrong_headlines and target_geometry_ok and objects_unchanged else "FAIL"
    summary = {
        "result": result,
        "stages_run": ["ocr"],
        "source": str(source),
        "fused_record": str(fused_root / "03-fusion" / "records.json"),
        "elapsed_sec": round(time.perf_counter() - started, 3),
        "model": profile,
        "expected_headlines": sorted(expected),
        "found_headlines": sorted(expected.intersection(by_text)),
        "wrong_headlines": wrong_headlines,
        "target_geometry_ok": target_geometry_ok,
        "objects_unchanged": objects_unchanged,
        "target_items": target_items,
        "artifact_inputs_used_for_inference": [str(fused_root / "03-fusion" / "records.json")],
        "baseline_used_for_inference": False,
        "comparison_grid": str(root / "comparison-grid.png"),
    }
    write_json(root / "record.json", final_record)
    write_json(root / "detections.json", {"items": detections})
    write_json(root / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if result == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
