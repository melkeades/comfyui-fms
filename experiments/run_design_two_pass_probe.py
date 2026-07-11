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

from llama32 import (  # noqa: E402
    LlamaServer,
    _release_comfy_models,
    compact_first_record,
    enforce_design_structure_policy,
)
from preview import render  # noqa: E402
from prompts import DEFAULT_ADDITIONAL_INSTRUCTIONS, second_prompt  # noqa: E402
from qwen32_first import infer_first_pass_image  # noqa: E402
from records import (  # noqa: E402
    artifact_dir,
    caption_elements,
    infer_route,
    normalize_caption,
    parse_model_json,
    pil_to_tensor,
    tensor_to_pil,
    write_json,
    write_text,
)


DEFAULT_MODEL = Path(
    r"H:\cg-git\comfy-port\ComfyUI\models\llm\GGUF\unsloth\Qwen3-VL-32B-Instruct-GGUF\Qwen3-VL-32B-Instruct-Q4_K_S.gguf"
)
DEFAULT_MMPROJ = Path(
    r"H:\cg-git\comfy-port\ComfyUI\models\llm\GGUF\unsloth\Qwen3-VL-32B-Instruct-GGUF\mmproj-F32.gguf"
)


def make_grid(images: list[Any], labels: list[str], path: Path, columns: int = 2) -> None:
    cards = []
    for image, label in zip(images, labels):
        pil = tensor_to_pil(image)
        pil.thumbnail((560, 420), Image.Resampling.LANCZOS)
        card = Image.new("RGB", (580, 460), "#181818")
        card.paste(pil, ((580 - pil.width) // 2, 28 + (420 - pil.height) // 2))
        ImageDraw.Draw(card).text((12, 8), label, fill="white")
        cards.append(card)
    rows = (len(cards) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * 580, rows * 460), "#101010")
    for index, card in enumerate(cards):
        sheet.paste(card, ((index % columns) * 580, (index // columns) * 460))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run revised design first and second VL passes without downstream stages.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output-dir", default="_artifacts/design_two_pass")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--mmproj", default=str(DEFAULT_MMPROJ))
    parser.add_argument("--llama-server-bin", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    sources = [Path(value).resolve() for value in args.inputs]
    missing = [str(path) for path in sources if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing inputs: {missing}")
    root = artifact_dir(args.output_dir, args.run_name)
    images = [Image.open(path).convert("RGB") for path in sources]
    tensors = [pil_to_tensor(image) for image in images]
    labels = [path.stem for path in sources]

    first_records: list[dict[str, Any]] = []
    second_records: list[dict[str, Any]] = []
    first_previews = []
    second_previews = []
    union_previews = []
    started = time.perf_counter()
    _release_comfy_models()
    server = LlamaServer(root / "logs")
    try:
        server.start(str(args.model), str(args.mmproj), args.llama_server_bin, args.device, 10240, 2048, -1, 4096, 8192)

        for index, (source, image, tensor) in enumerate(zip(sources, images, tensors)):
            item_dir = root / "01-qwen32-llama" / f"{index:04d}-{source.stem}"
            input_path = item_dir / "input.png"
            input_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(input_path)
            result = infer_first_pass_image(
                server,
                input_path,
                image.width,
                image.height,
                DEFAULT_ADDITIONAL_INSTRUCTIONS,
                3072,
                0.0,
                args.seed + index * 2,
                1.0,
                1.0,
                1,
                0.0,
            )
            caption = result["caption"]
            for element_index, element in enumerate(caption_elements(caption)):
                element.update(element_id=f"p1-{index:04d}-{element_index:03d}", source_stage="qwen32_llama_first")
            record = {
                "schema_version": "fms-caption-v1",
                "index": index,
                "stage": "qwen32_llama_first",
                "status": "ok" if caption is not None else "parse_error",
                "source_path": str(source),
                "image_width": image.width,
                "image_height": image.height,
                "route": infer_route(caption or {}),
                "caption": caption,
                "runtime": dict(result["stats"]),
                "audit": {"parse_salvaged": result["salvaged"], "first_pass_policy": result["policy"]},
            }
            first_records.append(record)
            preview = render(tensor, caption or {}, "qwen32_llama_first")
            first_previews.append(preview)
            write_text(item_dir / "prompt.txt", result["prompt"])
            write_text(item_dir / "raw.txt", result["raw"])
            write_json(item_dir / "record.json", record)
            tensor_to_pil(preview).save(item_dir / "overlay.png")
            print(json.dumps({
                "stage": "first",
                "source": source.name,
                "route": record["route"],
                "elements": len(caption_elements(caption)),
                "runtime": record["runtime"],
            }), flush=True)

        for index, (source, image, tensor, first) in enumerate(zip(sources, images, tensors, first_records)):
            item_dir = root / "02-qwen32-llama" / f"{index:04d}-{source.stem}"
            input_path = item_dir / "input.png"
            input_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(input_path)
            context = compact_first_record(first)
            prompt = second_prompt(
                json.dumps(context, ensure_ascii=False, separators=(",", ":")),
                first.get("route", "design"),
                context.get("medium", "graphic_design"),
            )
            raw = server.invoke(prompt, input_path, 3072, 0.0, args.seed + index * 2 + 1, 1.0)
            parsed, salvaged = parse_model_json(raw)
            caption = normalize_caption(parsed, "xyxy") if parsed is not None else None
            caption, policy = enforce_design_structure_policy(caption)
            for element_index, element in enumerate(caption_elements(caption)):
                element.update(element_id=f"p2-{index:04d}-{element_index:03d}", source_stage="qwen32_llama")
            record = {
                "schema_version": "fms-caption-v1",
                "index": index,
                "stage": "qwen32_llama",
                "status": "ok" if caption is not None else "parse_error",
                "source_path": str(source),
                "image_width": image.width,
                "image_height": image.height,
                "route": first.get("route", "design"),
                "caption": caption,
                "runtime": dict(server.last_stats),
                "audit": {
                    "parse_salvaged": salvaged,
                    "first_pass_context": context,
                    "design_structure_policy": policy,
                },
            }
            second_records.append(record)
            second_preview = render(tensor, caption or {}, "qwen32_llama")
            second_previews.append(second_preview)
            union_caption = copy.deepcopy(first.get("caption") or {})
            caption_elements(union_caption).extend(copy.deepcopy(caption_elements(caption)))
            union_preview = render(tensor, union_caption, "")
            union_previews.append(union_preview)
            write_text(item_dir / "prompt.txt", prompt)
            write_text(item_dir / "raw.txt", raw)
            write_json(item_dir / "record.json", record)
            tensor_to_pil(second_preview).save(item_dir / "overlay.png")
            union_dir = root / "02b-union" / f"{index:04d}-{source.stem}"
            union_dir.mkdir(parents=True, exist_ok=True)
            tensor_to_pil(union_preview).save(union_dir / "overlay.png")
            print(json.dumps({
                "stage": "second",
                "source": source.name,
                "elements": len(caption_elements(caption)),
                "runtime": record["runtime"],
                "policy_dropped": len(policy.get("dropped", [])),
            }), flush=True)
    finally:
        server.stop()

    write_json(root / "01-qwen32-llama" / "records.json", {"schema_version": "fms-caption-v1", "items": first_records})
    write_json(root / "02-qwen32-llama" / "records.json", {"schema_version": "fms-caption-v1", "items": second_records})
    make_grid(first_previews, labels, root / "01-first-pass-grid.png")
    make_grid(second_previews, labels, root / "02-second-pass-grid.png")
    make_grid(union_previews, labels, root / "02b-union-grid.png")
    triptych_images = []
    triptych_labels = []
    for label, first_preview, second_preview, union_preview in zip(labels, first_previews, second_previews, union_previews):
        triptych_images.extend([first_preview, second_preview, union_preview])
        triptych_labels.extend([f"{label} | pass 1", f"{label} | pass 2", f"{label} | union"])
    make_grid(triptych_images, triptych_labels, root / "00-pass1-pass2-union-grid.png", columns=3)
    summary = {
        "result": "PASS" if all(item.get("status") == "ok" for item in first_records + second_records) else "FAIL",
        "stages_run": ["qwen32_llama_first", "qwen32_llama_second"],
        "stopped_before": "fusion",
        "elapsed_sec": round(time.perf_counter() - started, 3),
        "items": [
            {
                "source": source.name,
                "route": first.get("route"),
                "first_count": len(caption_elements(first.get("caption"))),
                "second_count": len(caption_elements(second.get("caption"))),
                "first_runtime": first.get("runtime"),
                "second_runtime": second.get("runtime"),
            }
            for source, first, second in zip(sources, first_records, second_records)
        ],
    }
    write_json(root / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["result"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
