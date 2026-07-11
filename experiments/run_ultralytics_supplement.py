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

from records import artifact_dir, caption_elements, pil_to_tensor, tensor_to_pil, write_json  # noqa: E402
from ultralytics_person import _draw_overlay, predict_person_detections, supplement_record  # noqa: E402


DEFAULT_MODEL = r"H:\cg-git\comfy-port\ComfyUI\models\ultralytics\bbox\yolo26x.pt"


def grid(images, labels, path: Path) -> None:
    cards = []
    for tensor, label in zip(images, labels):
        image = tensor_to_pil(tensor)
        image.thumbnail((480, 360), Image.Resampling.LANCZOS)
        card = Image.new("RGB", (500, 400), "#181818")
        card.paste(image, ((500 - image.width) // 2, 28 + (350 - image.height) // 2))
        ImageDraw.Draw(card).text((12, 8), label, fill="white")
        cards.append(card)
    sheet = Image.new("RGB", (1000, ((len(cards) + 1) // 2) * 400), "#101010")
    for index, card in enumerate(cards):
        sheet.paste(card, ((index % 2) * 500, (index // 2) * 400))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the additive photo-only Ultralytics stage on fresh first-pass records.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--first-pass-records", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--add-confidence", type=float, default=0.60)
    parser.add_argument("--output-dir", default="_artifacts/person_supplement")
    args = parser.parse_args()

    records_path = Path(args.first_pass_records).resolve()
    payload = json.loads(records_path.read_text(encoding="utf-8"))
    source_records = payload.get("items", [])
    model_path = Path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(f"Local Ultralytics model not found: {model_path}")
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    root = artifact_dir(args.output_dir, args.run_name)
    before_previews, after_previews, labels = [], [], []
    output_records, audits = [], []
    started = time.perf_counter()
    for index, source_record in enumerate(source_records):
        source_path = Path(str(source_record.get("source_path") or source_record.get("image_path") or ""))
        if not source_path.is_file():
            raise FileNotFoundError(f"Source image for record {index} not found: {source_path}")
        item_started = time.perf_counter()
        image = pil_to_tensor(Image.open(source_path).convert("RGB"))
        detections = []
        if str(source_record.get("route") or "").casefold() == "photo":
            detections = predict_person_detections(model, image, str(model_path), args.device, args.imgsz)
        supplemented, audit = supplement_record(source_record, detections, index, args.add_confidence)
        audit["elapsed_sec"] = round(time.perf_counter() - item_started, 3)
        before = _draw_overlay(image, source_record, source_record, {"decisions": []})
        after = _draw_overlay(image, source_record, supplemented, audit)
        before_previews.append(before)
        after_previews.append(after)
        labels.append(source_path.stem)
        output_records.append(supplemented)
        audits.append(audit)
        item_dir = root / "01b-ultralytics-person" / f"{index:04d}-{source_path.stem}"
        write_json(item_dir / "raw-detections.json", {"items": detections})
        write_json(item_dir / "decisions.json", audit)
        write_json(item_dir / "record.json", supplemented)
        tensor_to_pil(after).save(item_dir / "overlay.png")
        before_elements = copy.deepcopy(caption_elements(source_record.get("caption")))
        after_elements = caption_elements(supplemented.get("caption"))
        if after_elements[: len(before_elements)] != before_elements:
            raise AssertionError(f"Existing Qwen elements changed for {source_path.name}")
        print(json.dumps({
            "index": index,
            "source": source_path.name,
            "route": source_record.get("route"),
            "detector_count": len(detections),
            "added_count": audit.get("added_count", 0),
            "seconds": audit["elapsed_sec"],
        }), flush=True)

    model = None
    if __import__("torch").cuda.is_available():
        __import__("torch").cuda.empty_cache()
    records_payload = {"schema_version": "fms-caption-v1", "stage": "ultralytics_person_supplement", "items": output_records}
    audit_payload = {"schema_version": "fms-caption-v1", "stage": "ultralytics_person_supplement", "items": audits}
    write_json(root / "01b-ultralytics-person" / "records.json", records_payload)
    write_json(root / "01b-ultralytics-person" / "detector-decisions.json", audit_payload)
    grid(before_previews, labels, root / "00-before-grid.png")
    grid(after_previews, labels, root / "01-after-grid.png")
    total = round(time.perf_counter() - started, 3)
    audits_by_stem = {Path(str(record.get("source_path") or record.get("image_path") or "")).stem: audit for record, audit in zip(source_records, audits)}
    all_additions_passed = all(
        decision.get("action") != "added" or float(decision.get("confidence") or 0.0) >= float(decision.get("required_confidence") or args.add_confidence)
        for audit in audits for decision in audit.get("decisions", [])
    )
    summary = {
        "result": "PASS",
        "records": len(output_records),
        "added_count": sum(int(item.get("added_count") or 0) for item in audits),
        "elapsed_sec": total,
        "seconds_per_image": round(total / len(output_records), 3) if output_records else None,
        "first_pass_records": str(records_path),
        "model": str(model_path),
        "before_grid": str(root / "00-before-grid.png"),
        "after_grid": str(root / "01-after-grid.png"),
        "acceptance": {
            "all_additions_passed_confidence_gate": all_additions_passed,
            "designs_skipped": all(audit.get("status") == "skipped_route" for record, audit in zip(source_records, audits) if str(record.get("route") or "").casefold() == "design"),
            "motionblur_7_added": int(audits_by_stem.get("motionblur-7", {}).get("added_count") or 0) == 1,
            "blurred_8_not_duplicated": int(audits_by_stem.get("blurred-8", {}).get("added_count") or 0) == 0,
            "undersized_couple_not_split": int(audits_by_stem.get("undersized-9", {}).get("added_count") or 0) == 0,
        },
    }
    write_json(root / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
