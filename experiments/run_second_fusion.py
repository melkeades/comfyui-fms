from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fusion import fuse_records  # noqa: E402
from llama32 import LlamaServer, _release_comfy_models, compact_first_record, enforce_design_structure_policy  # noqa: E402
from preview import render  # noqa: E402
from prompts import second_prompt, second_prompt_family  # noqa: E402
from records import (  # noqa: E402
    artifact_dir,
    caption_elements,
    normalize_caption,
    parse_model_json,
    pil_to_tensor,
    tensor_to_pil,
    write_json,
    write_text,
)


DEFAULT_FIRST_PASS = REPO_ROOT / "_artifacts" / "first_pass_probe" / "low-quality-res-all-20260710-v2"
DEFAULT_MODEL = Path(r"H:\cg-git\comfy-port\ComfyUI\models\llm\GGUF\unsloth\Qwen3-VL-32B-Instruct-GGUF\Qwen3-VL-32B-Instruct-Q4_K_S.gguf")
DEFAULT_MMPROJ = Path(r"H:\cg-git\comfy-port\ComfyUI\models\llm\GGUF\unsloth\Qwen3-VL-32B-Instruct-GGUF\mmproj-F32.gguf")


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


def load_reused_records(first_pass_root: Path, targets: list[str]) -> tuple[list[dict[str, Any]], list[Path]]:
    record_candidates = [
        first_pass_root / "01b-ultralytics-person" / "records.json",
        first_pass_root / "01-qwen32-llama" / "records.json",
        first_pass_root / "01-qwen8-bf16" / "records.json",
        first_pass_root / "summary.json",
    ]
    records_path = next((path for path in record_candidates if path.is_file()), None)
    if records_path is None:
        raise FileNotFoundError(f"No reusable first-pass records found beneath: {first_pass_root}")
    payload = json.loads(records_path.read_text(encoding="utf-8"))
    available = {Path(str(item.get("source_path", ""))).stem.lower(): item for item in payload.get("items", [])}
    if not available:
        raise ValueError(f"Reusable first-pass payload contains no source records: {records_path}")
    records: list[dict[str, Any]] = []
    sources: list[Path] = []
    for index, target in enumerate(targets):
        key = Path(target).stem.lower()
        if key not in available:
            raise KeyError(f"No saved first-pass record for {target}; available: {sorted(available)}")
        record = copy.deepcopy(available[key])
        original_index = record.get("index")
        source = Path(str(record.get("source_path", "")))
        if not source.is_file():
            raise FileNotFoundError(f"Source image from saved record is missing: {source}")
        record["source_index"] = original_index
        record["index"] = index
        record.setdefault("audit", {})["reused_from"] = str(records_path)
        records.append(record)
        sources.append(source)
    return records, sources


def main() -> int:
    parser = argparse.ArgumentParser(description="Run only Qwen32 second pass and deterministic fusion from saved first-pass records.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--first-pass-run", default=str(DEFAULT_FIRST_PASS))
    parser.add_argument("--targets", nargs="+", required=True)
    parser.add_argument("--output-dir", default="_artifacts/second_fusion_photo")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--mmproj", default=str(DEFAULT_MMPROJ))
    parser.add_argument("--llama-server-bin", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--second-only", action="store_true", help="Stop after writing the second-pass records and preview.")
    args = parser.parse_args()

    started = time.perf_counter()
    first_pass_root = Path(args.first_pass_run).resolve()
    first_records, sources = load_reused_records(first_pass_root, args.targets)
    root = artifact_dir(args.output_dir, args.run_name)
    labels = [source.stem for source in sources]
    source_images = [Image.open(source).convert("RGB") for source in sources]
    tensors = [pil_to_tensor(image) for image in source_images]
    first_previews = [render(tensor, record.get("caption") or {}, "qwen32_llama_first") for tensor, record in zip(tensors, first_records)]
    write_json(root / "reused-first-pass-records.json", {
        "schema_version": "fms-caption-v1",
        "source_run": str(first_pass_root),
        "items": first_records,
    })

    second_dir = root / "02-qwen32-llama"
    second_records: list[dict[str, Any]] = []
    second_previews = []
    union_previews = []
    _release_comfy_models()
    server = LlamaServer(second_dir / "logs")
    try:
        server.start(args.model, args.mmproj, args.llama_server_bin, args.device, 10240, 2048, -1, 4096, 8192)
        for index, (first, source, pil, tensor) in enumerate(zip(first_records, sources, source_images, tensors)):
            item_dir = second_dir / f"{index:04d}-{source.stem}"
            input_path = item_dir / "input.png"
            input_path.parent.mkdir(parents=True, exist_ok=True)
            pil.save(input_path)
            context = compact_first_record(first)
            family = second_prompt_family(first.get("route", "photo"), context.get("medium", ""))
            prompt = second_prompt(
                json.dumps(context, ensure_ascii=False, separators=(",", ":")),
                first.get("route", "photo"),
                context.get("medium", ""),
            )
            raw = server.invoke(prompt, input_path, 3072, 0.0, index + 1, 1.0)
            parsed, salvaged = parse_model_json(raw)
            caption = normalize_caption(parsed, "xyxy") if parsed is not None else None
            design_policy = None
            if caption is not None and family == "design":
                caption, design_policy = enforce_design_structure_policy(caption)
            for element_index, element in enumerate(caption_elements(caption)):
                element.update(element_id=f"p2-{index:04d}-{element_index:03d}", source_stage="qwen32_llama")
            record = {
                "schema_version": "fms-caption-v1",
                "index": index,
                "source_index": first.get("source_index"),
                "stage": "qwen32_llama",
                "status": "ok" if caption is not None else "parse_error",
                "source_path": str(source),
                "image_width": pil.width,
                "image_height": pil.height,
                "route": first.get("route", "photo"),
                "caption": caption,
                "runtime": dict(server.last_stats),
                "audit": {
                    "parse_salvaged": salvaged,
                    "prompt_family": family,
                    "design_structure_policy": design_policy,
                    "first_pass_context": context,
                    "reused_first_pass_run": str(first_pass_root),
                },
            }
            second_records.append(record)
            preview = render(tensor, caption or {}, "qwen32_llama")
            second_previews.append(preview)
            union_caption = copy.deepcopy(first.get("caption") or {})
            caption_elements(union_caption).extend(copy.deepcopy(caption_elements(caption)))
            union_previews.append(render(tensor, union_caption, ""))
            write_text(item_dir / "prompt.txt", prompt)
            write_text(item_dir / "raw.txt", raw)
            write_json(item_dir / "record.json", record)
            tensor_to_pil(preview).save(item_dir / "overlay.png")
            print(json.dumps({
                "stage": "qwen32",
                "index": index,
                "source": source.name,
                "prompt_family": family,
                "elements": len(caption_elements(caption)),
                "stats": server.last_stats,
            }), flush=True)
    finally:
        server.stop()

    write_json(second_dir / "records.json", {"schema_version": "fms-caption-v1", "items": second_records})
    make_grid(first_previews, labels, root / "01-reused-first-pass-grid.png")
    make_grid(second_previews, labels, root / "02-second-pass-grid.png")
    make_grid(union_previews, labels, root / "02b-union-grid.png")

    if args.second_only:
        result = "PASS" if all(record.get("status") == "ok" for record in second_records) else "FAIL"
        summary = {
            "result": result,
            "run_name": args.run_name,
            "reused_first_pass_run": str(first_pass_root),
            "stages_run": ["qwen32_llama"],
            "stopped_before": "fusion",
            "elapsed_sec": round(time.perf_counter() - started, 3),
            "items": [
                {
                    "source": source.name,
                    "source_index": first.get("source_index"),
                    "route": first.get("route"),
                    "prompt_family": second.get("audit", {}).get("prompt_family"),
                    "first_count": len(caption_elements(first.get("caption"))),
                    "second_count": len(caption_elements(second.get("caption"))),
                    "runtime": second.get("runtime", {}),
                }
                for source, first, second in zip(sources, first_records, second_records)
            ],
            "second_grid": str(root / "02-second-pass-grid.png"),
            "first_grid": str(root / "01-reused-first-pass-grid.png"),
            "union_grid": str(root / "02b-union-grid.png"),
        }
        write_json(root / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
        return 0 if result == "PASS" else 2

    fused_records: list[dict[str, Any]] = []
    fusion_audits: list[dict[str, Any]] = []
    fused_previews = []
    fusion_dir = root / "03-fusion"
    for index, (first, second, source, tensor) in enumerate(zip(first_records, second_records, sources, tensors)):
        record, audit = fuse_records(first, second, index)
        record["source_path"] = str(source)
        record["source_index"] = first.get("source_index")
        fused_records.append(record)
        fusion_audits.append(audit)
        preview = render(tensor, record["caption"], "fusion")
        fused_previews.append(preview)
        item_dir = fusion_dir / f"{index:04d}-{source.stem}"
        write_json(item_dir / "record.json", record)
        write_json(item_dir / "decisions.json", audit)
        tensor_to_pil(preview).save(item_dir / "overlay.png")
    write_json(fusion_dir / "records.json", {"schema_version": "fms-caption-v1", "items": fused_records})
    write_json(fusion_dir / "fusion-decisions.json", {"schema_version": "fms-caption-v1", "items": fusion_audits})
    make_grid(fused_previews, labels, root / "03-fused-grid.png")

    result = "PASS" if all(record.get("status") == "ok" for record in second_records) else "FAIL"
    summary = {
        "result": result,
        "run_name": args.run_name,
        "reused_first_pass_run": str(first_pass_root),
        "stages_run": ["qwen32_llama", "fusion"],
        "stopped_before": "ocr",
        "elapsed_sec": round(time.perf_counter() - started, 3),
        "items": [
            {
                "source": source.name,
                "source_index": first.get("source_index"),
                "route": first.get("route"),
                "prompt_family": second.get("audit", {}).get("prompt_family"),
                "first_count": len(caption_elements(first.get("caption"))),
                "second_count": len(caption_elements(second.get("caption"))),
                "accepted_count": len(audit.get("accepted_second_pass", [])),
                "rejected_count": len(audit.get("rejected_second_pass", [])),
                "fused_count": len(caption_elements(fused.get("caption"))),
            }
            for source, first, second, audit, fused in zip(sources, first_records, second_records, fusion_audits, fused_records)
        ],
        "second_grid": str(root / "02-second-pass-grid.png"),
        "fused_grid": str(root / "03-fused-grid.png"),
    }
    write_json(root / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if result == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
