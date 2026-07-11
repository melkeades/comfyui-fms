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

from fusion import element_category  # noqa: E402
from llama32 import LlamaServer, _release_comfy_models  # noqa: E402
from preview import render  # noqa: E402
from prompts import DEFAULT_ADDITIONAL_INSTRUCTIONS  # noqa: E402
from qwen32_first import infer_first_pass_image  # noqa: E402
from records import (  # noqa: E402
    artifact_dir,
    box_overlap,
    caption_elements,
    enforce_first_pass_policy,
    infer_route,
    normalize_caption,
    parse_model_json,
    pil_to_tensor,
    tensor_to_pil,
    write_json,
    write_text,
)


DEFAULT_MODEL = r"D:\lmstudio\unsloth\Qwen3-VL-32B-Instruct-GGUF\Qwen3-VL-32B-Instruct-Q4_K_S.gguf"
DEFAULT_MMPROJ = r"D:\lmstudio\unsloth\Qwen3-VL-32B-Instruct-GGUF\mmproj-F32.gguf"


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


def load_baseline(root: Path, sources: list[Path]) -> list[dict[str, Any]]:
    candidates = [
        root / "01-qwen32-llama" / "records.json",
        root / "01-qwen8-bf16" / "records.json",
        root / "records.json",
    ]
    records_path = next((path for path in candidates if path.is_file()), None)
    if records_path is None:
        raise FileNotFoundError(f"First-pass baseline records not found below {root}")
    payload = json.loads(records_path.read_text(encoding="utf-8"))
    items = payload.get("items", [])
    by_stem = {Path(str(item.get("source_path", ""))).stem.casefold(): item for item in items if item.get("source_path")}
    selected = []
    for index, source in enumerate(sources):
        record = by_stem.get(source.stem.casefold())
        if record is None and index < len(items):
            record = items[index]
        if record is None:
            raise KeyError(f"No baseline record for {source.name}")
        record = copy.deepcopy(record)
        record["caption"], _policy = enforce_first_pass_policy(record.get("caption"))
        selected.append(record)
    return selected


def compare_record(baseline: dict[str, Any], candidate: dict[str, Any], source: Path) -> dict[str, Any]:
    baseline_elements = caption_elements(baseline.get("caption") or {})
    candidate_elements = caption_elements(candidate.get("caption") or {})
    best_ious: list[float] = []
    matches = []
    for baseline_element in baseline_elements:
        category = element_category(baseline_element)
        options = [element for element in candidate_elements if element_category(element) == category]
        ranked = sorted(
            ((box_overlap(baseline_element.get("bbox"), element.get("bbox"))["iou"], element) for element in options),
            key=lambda item: item[0],
            reverse=True,
        )
        best_iou, best = ranked[0] if ranked else (0.0, None)
        best_ious.append(float(best_iou))
        matches.append({
            "baseline_id": baseline_element.get("element_id"),
            "baseline_label": baseline_element.get("desc") or baseline_element.get("text"),
            "category": category,
            "candidate_id": best.get("element_id") if best else None,
            "candidate_label": (best.get("desc") or best.get("text")) if best else None,
            "best_iou": round(float(best_iou), 6),
        })
    covered = sum(value >= 0.30 for value in best_ious)
    return {
        "source": source.name,
        "baseline_route": baseline.get("route"),
        "candidate_route": candidate.get("route"),
        "route_equal": baseline.get("route") == candidate.get("route"),
        "baseline_count": len(baseline_elements),
        "candidate_count": len(candidate_elements),
        "baseline_covered_iou_0_30": covered,
        "coverage": round(covered / len(baseline_elements), 6) if baseline_elements else 1.0,
        "mean_best_iou": round(sum(best_ious) / len(best_ious), 6) if best_ious else 1.0,
        "matches": matches,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the real Qwen3-VL 32B GGUF first pass and compare it with 8B artifacts.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--mmproj", default=DEFAULT_MMPROJ)
    parser.add_argument("--llama-server-bin", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ctx", type=int, default=10240)
    parser.add_argument("--n-batch", type=int, default=2048)
    parser.add_argument("--gpu-layers", type=int, default=-1)
    parser.add_argument("--image-tokens", type=int, default=4096)
    parser.add_argument("--mtmd-batch-max-tokens", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--baseline-run", default="")
    parser.add_argument("--output-dir", default="_artifacts/first_pass_probe")
    parser.add_argument("--inputs", nargs="+", required=True)
    args = parser.parse_args()

    sources = [Path(value).resolve() for value in args.inputs]
    missing = [str(source) for source in sources if not source.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing inputs: {missing}")
    root = artifact_dir(args.output_dir, args.run_name)
    _release_comfy_models()
    server = LlamaServer(root / "logs")
    records: list[dict[str, Any]] = []
    previews = []
    started = time.perf_counter()
    startup_sec = None
    interrupted = False
    try:
        server.start(
            args.model,
            args.mmproj,
            args.llama_server_bin,
            args.device,
            args.ctx,
            args.n_batch,
            args.gpu_layers,
            args.image_tokens,
            args.mtmd_batch_max_tokens,
            None,
        )
        startup_sec = round(time.perf_counter() - started, 3)
        for index, source in enumerate(sources):
            image_started = time.perf_counter()
            image = Image.open(source).convert("RGB")
            tensor = pil_to_tensor(image)
            item_dir = root / "01-qwen32-llama" / f"{index:04d}-{source.stem}"
            input_path = item_dir / "input.png"
            input_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(input_path)
            model_input_path = item_dir / "model-input.png"
            image.save(model_input_path)
            result = infer_first_pass_image(
                server, model_input_path, image.width, image.height, DEFAULT_ADDITIONAL_INSTRUCTIONS,
                args.max_tokens, args.temperature, args.seed + index * 2,
                args.repetition_penalty, args.top_p, args.top_k, args.presence_penalty,
            )
            caption = result["caption"]
            policy = result["policy"]
            stats = dict(result["stats"])
            stats["model_call_sec"] = round(float(stats.get("elapsed_sec") or 0.0), 3)
            stats["wall_sec"] = round(time.perf_counter() - image_started, 3)
            for element_index, element in enumerate(caption_elements(caption)):
                element.update(element_id=f"p1-{index:04d}-{element_index:03d}", source_stage="qwen32_llama_first")
            record = {
                "schema_version": "fms-caption-v1",
                "index": index,
                "stage": "qwen32_llama_first",
                "status": "ok" if caption_elements(caption) else "parse_error",
                "source_path": str(source),
                "image_width": image.width,
                "image_height": image.height,
                "route": infer_route(caption or {}),
                "caption": caption,
                "runtime": stats,
                "audit": {
                    "parse_salvaged": result["salvaged"],
                    "first_pass_policy": policy,
                    "raw_bbox_order": "xyxy",
                    "canonical_bbox_order": "yxyx",
                    "preprocessing": {
                        "original_size": [image.width, image.height],
                        "model_input_size": [image.width, image.height],
                        "resize": "none",
                        "image_min_tokens": args.image_tokens,
                        "image_max_tokens": args.image_tokens,
                    },
                },
            }
            records.append(record)
            preview = render(tensor, caption or {}, "qwen32_llama_first")
            previews.append(preview)
            write_text(item_dir / "prompt.txt", result["prompt"])
            write_text(item_dir / "raw.txt", result["raw"])
            write_json(item_dir / "record.json", record)
            tensor_to_pil(preview).save(item_dir / "overlay.png")
            print(json.dumps({
                "index": index,
                "source": source.name,
                "status": record["status"],
                "route": record["route"],
                "elements": len(caption_elements(caption)),
                "dropped": len(policy.get("dropped", [])),
                "seconds_per_image": stats["wall_sec"],
                "stats": stats,
            }), flush=True)
    except KeyboardInterrupt:
        interrupted = True
        print(json.dumps({"status": "stopped", "completed_images": len(records)}), flush=True)
    finally:
        server.stop()

    records_payload = {"schema_version": "fms-caption-v1", "stage": "qwen32_llama_first", "items": records}
    write_json(root / "01-qwen32-llama" / "records.json", records_payload)
    make_grid(previews, [source.stem for source in sources], root / "01-first-pass-grid.png")

    comparison: list[dict[str, Any]] = []
    if args.baseline_run and not interrupted:
        baseline_records = load_baseline(Path(args.baseline_run).resolve(), sources)
        paired_previews, paired_labels = [], []
        for source, baseline, candidate, candidate_preview in zip(sources, baseline_records, records, previews):
            image = pil_to_tensor(Image.open(source).convert("RGB"))
            paired_previews.extend([render(image, baseline.get("caption") or {}, "qwen8_bf16"), candidate_preview])
            paired_labels.extend([f"{source.stem} | accepted baseline", f"{source.stem} | revised prompt"])
            comparison.append(compare_record(baseline, candidate, source))
        make_grid(paired_previews, paired_labels, root / "00-8b-vs-32b-grid.png")
        write_json(root / "comparison.json", {"items": comparison})

    total_baseline = sum(item["baseline_count"] for item in comparison)
    total_covered = sum(item["baseline_covered_iou_0_30"] for item in comparison)
    completed_wall_sec = sum(float(item.get("runtime", {}).get("wall_sec") or 0.0) for item in records)
    completed_model_sec = sum(float(item.get("runtime", {}).get("model_call_sec") or 0.0) for item in records)
    seconds_per_image = completed_wall_sec / len(records) if records else None
    summary = {
        "result": "STOPPED" if interrupted else ("PASS" if all(item["status"] == "ok" for item in records) else "FAIL"),
        "model": args.model,
        "mmproj": args.mmproj,
        "elapsed_sec": round(time.perf_counter() - started, 3),
        "startup_sec": startup_sec,
        "records": len(records),
        "requested_images": len(sources),
        "speed": {
            "completed_wall_sec": round(completed_wall_sec, 3),
            "completed_model_call_sec": round(completed_model_sec, 3),
            "seconds_per_image": round(seconds_per_image, 3) if seconds_per_image is not None else None,
            "model_call_seconds_per_image": round(completed_model_sec / len(records), 3) if records else None,
            "images_per_minute": round(60.0 / seconds_per_image, 3) if seconds_per_image else None,
            "per_image_seconds": [
                {"source": source.name, "seconds": record.get("runtime", {}).get("wall_sec")}
                for source, record in zip(sources, records)
            ],
        },
        "preprocessing": {
            "resize": "none",
            "image_min_tokens": args.image_tokens,
            "image_max_tokens": args.image_tokens,
        },
        "routes": [item.get("route") for item in records],
        "element_counts": [len(caption_elements(item.get("caption"))) for item in records],
        "baseline_comparison": {
            "route_matches": sum(item["route_equal"] for item in comparison),
            "compared_images": len(comparison),
            "baseline_box_coverage_iou_0_30": round(total_covered / total_baseline, 6) if total_baseline else None,
            "mean_image_best_iou": round(sum(item["mean_best_iou"] for item in comparison) / len(comparison), 6) if comparison else None,
        },
        "artifacts": {
            "first_pass_grid": str(root / "01-first-pass-grid.png"),
            "comparison_grid": str(root / "00-8b-vs-32b-grid.png") if comparison else None,
            "comparison_json": str(root / "comparison.json") if comparison else None,
        },
    }
    write_json(root / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 130 if interrupted else (0 if summary["result"] == "PASS" else 2)


if __name__ == "__main__":
    raise SystemExit(main())
