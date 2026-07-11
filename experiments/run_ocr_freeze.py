from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ocr import extract_detections, refine_caption, resolve_provider  # noqa: E402
from preview import render  # noqa: E402
from records import artifact_dir, caption_elements, pil_to_tensor, tensor_to_pil, write_json  # noqa: E402


DEFAULT_FUSED_RUN = REPO_ROOT / "_artifacts" / "second_fusion_photo" / "photo-prompt-v4-all-20260710-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_grid(images: list[Any], labels: list[str], path: Path) -> None:
    cards = []
    for image, label in zip(images, labels):
        pil = tensor_to_pil(image)
        pil.thumbnail((480, 360), Image.Resampling.LANCZOS)
        card = Image.new("RGB", (500, 400), "#181818")
        card.paste(pil, ((500 - pil.width) // 2, 28 + (350 - pil.height) // 2))
        ImageDraw.Draw(card).text((12, 8), label, fill="white")
        cards.append(card)
    columns = 2
    rows = (len(cards) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * 500, rows * 400), "#101010")
    for index, card in enumerate(cards):
        sheet.paste(card, ((index % columns) * 500, (index // columns) * 400))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def load_fused_records(fused_run: Path, targets: list[str]) -> tuple[list[dict[str, Any]], list[Path]]:
    records_path = fused_run / "03-fusion" / "records.json"
    if not records_path.is_file():
        raise FileNotFoundError(f"Fused records not found: {records_path}")
    payload = json.loads(records_path.read_text(encoding="utf-8"))
    available = {Path(str(item.get("source_path", ""))).stem.lower(): item for item in payload.get("items", [])}
    records, sources = [], []
    for index, target in enumerate(targets):
        key = Path(target).stem.lower()
        if key not in available:
            raise KeyError(f"No fused record for {target}")
        record = copy.deepcopy(available[key])
        source = Path(str(record.get("source_path", "")))
        if not source.is_file():
            raise FileNotFoundError(f"Source image is missing: {source}")
        record["source_index"] = record.get("source_index", record.get("index"))
        record["index"] = index
        records.append(record)
        sources.append(source)
    return records, sources


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and freeze RapidOCR artifacts from existing fused records.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--fused-run", default=str(DEFAULT_FUSED_RUN))
    parser.add_argument("--targets", nargs="+", required=True)
    parser.add_argument("--output-dir", default="_artifacts/ocr_freeze")
    parser.add_argument("--min-confidence", type=float, default=0.55)
    args = parser.parse_args()

    started = time.perf_counter()
    fused_run = Path(args.fused_run).resolve()
    records, sources = load_fused_records(fused_run, args.targets)
    root = artifact_dir(args.output_dir, args.run_name)
    ocr_dir = root / "04-ocr"
    provider = resolve_provider("auto", "CUDAExecutionProvider")
    from design_ocr import DesignOCREngine, create_photo_engine

    design_engine = DesignOCREngine(provider or "CPUExecutionProvider", 0)
    photo_engine = create_photo_engine(provider or "CPUExecutionProvider", 0)

    output_records, audits, previews = [], [], []
    objects_unchanged = True
    for index, (record_source, source) in enumerate(zip(records, sources)):
        record = copy.deepcopy(record_source)
        pil = Image.open(source).convert("RGB")
        tensor = pil_to_tensor(pil)
        before_objects = copy.deepcopy([item for item in caption_elements(record.get("caption")) if item.get("type") == "obj"])
        profile_audit = {}
        if str(record.get("route") or "photo").casefold() == "design":
            detections, profile_audit = design_engine.run(pil, ocr_dir / f"{index:04d}-{source.stem}" / "geometry")
        else:
            detections = extract_detections(photo_engine(str(source)), pil.width, pil.height)
            profile_audit = {"model": "PP-OCRv5-mobile", "rapidocr_version": "3.9.1", "scales": [2000]}
        refined, audit = refine_caption(
            record.get("caption") or {}, detections, pil.width, pil.height,
            str(record.get("route") or "photo"), float(args.min_confidence), profile_audit,
        )
        after_objects = [item for item in caption_elements(refined) if item.get("type") == "obj"]
        objects_unchanged = objects_unchanged and before_objects == after_objects
        record.update(
            stage="ocr",
            caption=refined,
            ocr={"provider": provider, "profile": profile_audit, "detections": detections, **audit},
            frozen_source_fusion_run=str(fused_run),
        )
        output_records.append(record)
        audits.append({"index": index, "source": source.name, **record["ocr"]})
        preview = render(tensor, refined, "ocr")
        previews.append(preview)
        item_dir = ocr_dir / f"{index:04d}-{source.stem}"
        write_json(item_dir / "record.json", record)
        write_json(item_dir / "decisions.json", record["ocr"])
        tensor_to_pil(preview).save(item_dir / "overlay.png")
        print(json.dumps({
            "index": index,
            "source": source.name,
            "detections": len(detections),
            "updates": len(audit["updates"]),
            "additions": len(audit["additions"]),
        }), flush=True)

    records_path = ocr_dir / "records.json"
    decisions_path = ocr_dir / "ocr-decisions.json"
    write_json(records_path, {"schema_version": "fms-caption-v1", "stage": "ocr", "items": output_records})
    write_json(decisions_path, {"schema_version": "fms-caption-v1", "stage": "ocr", "items": audits})
    make_grid(previews, [source.stem for source in sources], root / "04-ocr-grid.png")
    manifest = {
        "schema_version": "fms-caption-v1",
        "frozen": True,
        "source_fusion_run": str(fused_run),
        "targets": [str(source) for source in sources],
        "records_path": str(records_path),
        "records_sha256": sha256_file(records_path),
        "decisions_sha256": sha256_file(decisions_path),
    }
    write_json(root / "freeze-manifest.json", manifest)
    summary = {
        "result": "PASS" if objects_unchanged else "FAIL",
        "run_name": args.run_name,
        "provider": provider,
        "objects_unchanged": objects_unchanged,
        "elapsed_sec": round(time.perf_counter() - started, 3),
        "items": [
            {
                "source": source.name,
                "detections": len(audit.get("detections", [])),
                "updates": len(audit.get("updates", [])),
                "additions": len(audit.get("additions", [])),
            }
            for source, audit in zip(sources, audits)
        ],
        "grid": str(root / "04-ocr-grid.png"),
        "freeze_manifest": str(root / "freeze-manifest.json"),
    }
    write_json(root / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if objects_unchanged else 2


if __name__ == "__main__":
    raise SystemExit(main())
