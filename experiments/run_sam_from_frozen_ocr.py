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
COMFY_ROOT = REPO_ROOT.parents[1]
for dependency in (COMFY_ROOT, REPO_ROOT):
    if str(dependency) not in sys.path:
        sys.path.insert(0, str(dependency))

from records import artifact_dir, caption_elements, clean_caption, dumps, pil_to_tensor, tensor_to_pil, write_json  # noqa: E402
from preview import render  # noqa: E402
from sam import FMSSAM3BBoxCorrect, FMSSAM3ModelLoader  # noqa: E402


DEFAULT_FROZEN_OCR = REPO_ROOT / "_artifacts" / "ocr_freeze" / "sam-three-ocr-v1"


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


def render_proposals(image: Any, record: dict[str, Any], audit: dict[str, Any]) -> Any:
    pil = tensor_to_pil(image)
    draw = ImageDraw.Draw(pil)
    width, height = pil.size

    for element in caption_elements(record.get("caption")):
        box = element.get("bbox")
        if not isinstance(box, list) or len(box) != 4:
            continue
        y1, x1, y2, x2 = box
        bounds = (round(x1 / 1000 * width), round(y1 / 1000 * height), round(x2 / 1000 * width), round(y2 / 1000 * height))
        draw.rectangle(bounds, outline="#35e06f", width=2)

    for decision in audit.get("decisions", []):
        candidate = decision.get("candidate")
        box = candidate.get("bbox") if isinstance(candidate, dict) else None
        if not isinstance(box, dict):
            continue
        bounds = (
            round(float(box.get("x") or 0.0)),
            round(float(box.get("y") or 0.0)),
            round(float(box.get("x") or 0.0) + float(box.get("width") or 0.0)),
            round(float(box.get("y") or 0.0) + float(box.get("height") or 0.0)),
        )
        status = str(decision.get("status") or "proposal")
        color = "#25d9ff" if status == "accepted" else "#ffb020"
        draw.rectangle(bounds, outline=color, width=3)
        label = f"SAM proposal {decision.get('target_index', '?')} {status}"
        draw.text((bounds[0] + 2, max(0, bounds[1] - 12)), label, fill=color)
    return pil_to_tensor(pil)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SAM3 only from a hash-verified frozen OCR snapshot.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--frozen-ocr-run", default=str(DEFAULT_FROZEN_OCR))
    parser.add_argument("--checkpoint", default="sam3.1_multiplex_fp16.safetensors")
    parser.add_argument("--targets", nargs="*", default=[], help="Optional source filenames or stems to run from the frozen snapshot.")
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--refine-iterations", type=int, default=2)
    parser.add_argument("--photo-padding", type=int, default=4)
    parser.add_argument("--design-padding", type=int, default=20)
    parser.add_argument("--output-dir", default="_artifacts/sam_tuning")
    args = parser.parse_args()

    started = time.perf_counter()
    frozen_root = Path(args.frozen_ocr_run).resolve()
    manifest_path = frozen_root / "freeze-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("frozen") is not True:
        raise RuntimeError(f"OCR snapshot is not marked frozen: {manifest_path}")
    records_path = Path(str(manifest.get("records_path", "")))
    actual_hash = sha256_file(records_path)
    if actual_hash != manifest.get("records_sha256"):
        raise RuntimeError(f"Frozen OCR hash mismatch: expected {manifest.get('records_sha256')}, got {actual_hash}")
    payload = json.loads(records_path.read_text(encoding="utf-8"))
    records = payload.get("items", [])
    if args.targets:
        wanted = {Path(value).stem.casefold() for value in args.targets}
        available = {Path(str(record.get("source_path", ""))).stem.casefold(): record for record in records}
        missing = sorted(wanted - set(available))
        if missing:
            raise KeyError(f"Frozen OCR snapshot does not contain requested targets: {missing}")
        records = [available[key] for key in sorted(wanted)]
    sources = [Path(str(record.get("source_path", ""))) for record in records]
    if any(not source.is_file() for source in sources):
        raise FileNotFoundError(f"Frozen OCR source image missing: {[str(source) for source in sources if not source.is_file()]}")
    tensors = [pil_to_tensor(Image.open(source).convert("RGB")) for source in sources]
    root = artifact_dir(args.output_dir, args.run_name)
    model = FMSSAM3ModelLoader().load(args.checkpoint)[0]
    node = FMSSAM3BBoxCorrect()
    final_records, audit_items, previews, proposal_previews = [], [], [], []
    comparison_previews, comparison_labels = [], []
    for index, (source, frozen_record, tensor) in enumerate(zip(sources, records, tensors)):
        one_record = copy.deepcopy(frozen_record)
        one_record["index"] = 0
        final_json, _clean_json, audit_json, preview, _out_dir = node.run(
            tensor,
            dumps({"schema_version": "fms-caption-v1", "stage": "ocr", "items": [one_record]}),
            model,
            float(args.threshold),
            int(args.refine_iterations),
            int(args.photo_padding),
            int(args.design_padding),
            str(root),
            f"work-{index:04d}-{source.stem}",
        )
        final_record = json.loads(final_json)["items"][0]
        audit = json.loads(audit_json)["items"][0]
        final_record["index"] = index
        final_record["source_index"] = frozen_record.get("source_index")
        final_record["source_path"] = str(source)
        audit["index"] = index
        final_records.append(final_record)
        audit_items.append(audit)
        previews.append(preview)
        proposal_preview = render_proposals(tensor, frozen_record, audit)
        proposal_previews.append(proposal_preview)
        comparison_previews.extend([render(tensor, frozen_record.get("caption") or {}, "ocr"), preview])
        comparison_labels.extend([f"{source.stem} | before SAM", f"{source.stem} | after SAM"])
        named_dir = root / "05-sam3" / f"{index:04d}-{source.stem}"
        named_dir.mkdir(parents=True, exist_ok=True)
        tensor_to_pil(preview).save(named_dir / "overlay.png")
        tensor_to_pil(proposal_preview).save(named_dir / "proposal-overlay.png")
        write_json(named_dir / "record.json", final_record)
        write_json(named_dir / "decisions.json", final_record.get("sam", {}))
    write_json(root / "05-sam3" / "records.json", {"schema_version": "fms-caption-v1", "items": final_records})
    write_json(root / "05-sam3" / "final-captions.json", {"schema_version": "fms-caption-v1", "items": [{"index": item.get("index"), "caption": clean_caption(item.get("caption") or {})} for item in final_records]})
    write_json(root / "05-sam3" / "sam-decisions.json", {"schema_version": "fms-caption-v1", "items": audit_items})
    make_grid(previews, [source.stem for source in sources], root / "05-final-sam-grid.png")
    make_grid(proposal_previews, [source.stem for source in sources], root / "05-sam-proposal-grid.png")
    make_grid(comparison_previews, comparison_labels, root / "04-ocr-vs-05-sam-grid.png")

    items = []
    for source, before, after, audit in zip(sources, records, final_records, audit_items):
        before_boxes = {item.get("element_id"): item.get("bbox") for item in caption_elements(before.get("caption"))}
        after_boxes = {item.get("element_id"): item.get("bbox") for item in caption_elements(after.get("caption"))}
        changed = [element_id for element_id, bbox in after_boxes.items() if element_id in before_boxes and bbox != before_boxes[element_id]]
        items.append({
            "source": source.name,
            "target_count": audit.get("target_count"),
            "refine_count": audit.get("refine_count"),
            "accepted_count": audit.get("accepted_count"),
            "changed_element_ids": changed,
            "error": audit.get("error"),
        })
    summary = {
        "result": "PASS" if all(not item.get("error") for item in items) else "FAIL",
        "run_name": args.run_name,
        "frozen_ocr_run": str(frozen_root),
        "frozen_ocr_sha256": actual_hash,
        "stages_run": ["sam3"],
        "elapsed_sec": round(time.perf_counter() - started, 3),
        "parameters": {
            "threshold": args.threshold,
            "refine_iterations": args.refine_iterations,
            "photo_padding": args.photo_padding,
            "design_padding": args.design_padding,
        },
        "items": items,
        "grid": str(root / "05-final-sam-grid.png"),
        "proposal_grid": str(root / "05-sam-proposal-grid.png"),
        "comparison_grid": str(root / "04-ocr-vs-05-sam-grid.png"),
    }
    write_json(root / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["result"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
