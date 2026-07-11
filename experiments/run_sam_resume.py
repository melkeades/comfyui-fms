from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = REPO_ROOT.parents[1]
for path in (REPO_ROOT, COMFY_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from preview import render  # noqa: E402
from records import artifact_dir, caption_elements, clean_caption, dumps, pil_to_tensor, tensor_to_pil, write_json  # noqa: E402
from sam import FMSSAM3BBoxCorrect, FMSSAM3ModelLoader  # noqa: E402


def load_items(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def make_grid(images: list[torch.Tensor], labels: list[str], path: Path) -> None:
    cards = []
    for image, label in zip(images, labels):
        pil = tensor_to_pil(image)
        pil.thumbnail((480, 360), Image.Resampling.LANCZOS)
        card = Image.new("RGB", (500, 400), "#181818")
        card.paste(pil, ((500 - pil.width) // 2, 28 + (350 - pil.height) // 2))
        ImageDraw.Draw(card).text((12, 8), label, fill="white")
        cards.append(card)
    sheet = Image.new("RGB", (1000, ((len(cards) + 1) // 2) * 400), "#101010")
    for index, card in enumerate(cards):
        sheet.paste(card, ((index % 2) * 500, (index // 2) * 400))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Resume SAM3 acceptance from persisted OCR records.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-dir", default="_artifacts/full_cycle")
    parser.add_argument("--sam-checkpoint", default="sam3.1_multiplex.pt")
    args = parser.parse_args()

    root = artifact_dir(args.output_dir, args.run_name)
    first_path = root / "01-qwen32-llama" / "records.json"
    if not first_path.is_file():
        first_path = root / "01-qwen8-bf16" / "records.json"
    first_records = load_items(first_path)
    fused_records = load_items(root / "03-fusion" / "records.json")
    ocr_records = load_items(root / "04-ocr" / "records.json")
    if not (len(first_records) == len(fused_records) == len(ocr_records)):
        raise RuntimeError("Persisted first/fusion/OCR record counts do not match")
    paths = [Path(item["source_path"]) for item in ocr_records]
    tensors = [pil_to_tensor(Image.open(path).convert("RGB")) for path in paths]

    started = time.perf_counter()
    sam_model = FMSSAM3ModelLoader().load(args.sam_checkpoint)[0]
    sam_node = FMSSAM3BBoxCorrect()
    final_records, final_previews, audits = [], [], []
    for index, (record, tensor, source) in enumerate(zip(ocr_records, tensors, paths)):
        payload = {"schema_version": "fms-caption-v1", "items": [{**record, "index": 0}]}
        final_json, _clean_json, audit_json, preview, _ = sam_node.run(
            tensor,
            dumps(payload),
            sam_model,
            0.35,
            2,
            4,
            20,
            args.output_dir,
            f"{args.run_name}/sam-{index:04d}-{source.stem}",
        )
        final_record = json.loads(final_json)["items"][0]
        final_record.update(index=index, source_path=str(source))
        final_records.append(final_record)
        final_previews.append(preview)
        audit = json.loads(audit_json)["items"][0]
        audits.append({**audit, "index": index})
        print(dumps({"stage": "sam", "index": index, "source": source.name, "targets": audit["target_count"], "refine": audit["refine_count"], "accepted": audit["accepted_count"], "error": audit["error"]}), flush=True)

    write_json(root / "05-sam3" / "records.json", {"schema_version": "fms-caption-v1", "items": final_records})
    write_json(root / "05-sam3" / "final-captions.json", {"schema_version": "fms-caption-v1", "items": [{"index": item["index"], "caption": clean_caption(item["caption"])} for item in final_records]})
    write_json(root / "05-sam3" / "sam-decisions.json", {"schema_version": "fms-caption-v1", "items": audits})
    make_grid(final_previews, [path.stem for path in paths], root / "05-final-sam-grid.png")

    first_counts = [len(caption_elements(item.get("caption"))) for item in first_records[:5]]
    topology_ok = all(actual >= expected for actual, expected in zip(first_counts, [1, 1, 1, 2, 3]))
    fusion_preserved = all(
        all(any(final.get("element_id") == first.get("element_id") and final.get("bbox") == first.get("bbox") for final in caption_elements(fused["caption"])) for first in caption_elements(primary["caption"]))
        for primary, fused in zip(first_records, fused_records) if primary["status"] == "ok"
    )
    sam_text_unchanged = all(
        [(item.get("text"), item.get("bbox")) for item in caption_elements(ocr["caption"]) if item.get("type") == "text"]
        == [(item.get("text"), item.get("bbox")) for item in caption_elements(final["caption"]) if item.get("type") == "text"]
        for ocr, final in zip(ocr_records, final_records)
    )
    decisions_complete = all(
        len(item["decisions"]) == item["target_count"] and all(decision.get("status") in {"accepted", "kept-original"} for decision in item["decisions"])
        for item in audits
    )
    summary = {
        "sam_resume_result": "PASS" if topology_ok and fusion_preserved and sam_text_unchanged and decisions_complete else "FAIL",
        "elapsed_sec": round(time.perf_counter() - started, 3),
        "first_pass_counts": first_counts,
        "topology_ok": topology_ok,
        "fusion_preserved_first_pass": fusion_preserved,
        "sam_text_unchanged": sam_text_unchanged,
        "sam_decisions_complete": decisions_complete,
        "routes": [item.get("route") for item in first_records],
        "note": "The eighth input in this run is a poster and correctly routes as design; the required extra degraded-photo smoke is run separately.",
    }
    write_json(root / "sam-resume-summary.json", summary)
    print(dumps(summary), flush=True)
    return 0 if summary["sam_resume_result"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
