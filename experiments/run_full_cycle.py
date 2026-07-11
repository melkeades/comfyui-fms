from __future__ import annotations

import argparse
import copy
import csv
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = REPO_ROOT.parents[1]
for path in (REPO_ROOT, COMFY_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from fusion import fuse_records  # noqa: E402
from llama32 import LlamaServer, _release_comfy_models, compact_first_record, enforce_design_structure_policy  # noqa: E402
from ocr import extract_detections, refine_caption, resolve_provider  # noqa: E402
from preview import render  # noqa: E402
from prompts import DEFAULT_ADDITIONAL_INSTRUCTIONS, second_prompt  # noqa: E402
from qwen32_first import infer_first_pass_image  # noqa: E402
from records import (  # noqa: E402
    artifact_dir,
    caption_elements,
    clean_caption,
    dumps,
    enforce_first_pass_policy,
    infer_route,
    normalize_caption,
    parse_model_json,
    pil_to_tensor,
    tensor_to_pil,
    write_json,
    write_text,
)
from sam import FMSSAM3BBoxCorrect, FMSSAM3ModelLoader  # noqa: E402
from ultralytics_person import _draw_overlay, predict_person_detections, supplement_record  # noqa: E402


FIVE = [
    Path(r"D:\dataset\images\low-quality\res\blownout-9.webp"),
    Path(r"D:\dataset\images\low-quality\res\blurred-8.webp"),
    Path(r"D:\dataset\images\low-quality\res\cropped-7.webp"),
    Path(r"D:\dataset\images\low-quality\res\motionblur-7.webp"),
    Path(r"D:\dataset\images\low-quality\res\occlusion-3.webp"),
]
GENERAL = [
    Path(r"H:\cg-git\comfy-port\ComfyUI\custom_nodes\comfyui_ig4-i2i\_artifacts\caption_batch_smoke\smoke\input\frame_00000.png"),
    Path(r"H:\cg-git\comfy-port\ComfyUI\custom_nodes\comfyui_ig4-i2i\_artifacts\caption_batch_smoke\smoke\input\frame_00001.png"),
    Path(r"D:\dataset\images\low-quality\res\noise-8.webp"),
]


class Telemetry:
    def __init__(self, path: Path):
        self.path = path
        self.rows: list[list[str]] = []
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self):
        def sample():
            while not self.stop_event.is_set():
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total,power.draw", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, check=False,
                )
                for line in result.stdout.splitlines():
                    self.rows.append([part.strip() for part in line.split(",")])
                self.stop_event.wait(1.0)
        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=5)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["timestamp", "gpu_index", "name", "utilization_pct", "memory_used_mib", "memory_total_mib", "power_w"])
            writer.writerows(self.rows)


def load_image(path: Path) -> tuple[Image.Image, torch.Tensor]:
    image = Image.open(path).convert("RGB")
    return image, pil_to_tensor(image)


def grid(images: list[torch.Tensor], labels: list[str], path: Path) -> None:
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="full-eight-v1")
    parser.add_argument("--output-dir", default="_artifacts/full_cycle")
    parser.add_argument("--first-model", default=r"D:\lmstudio\unsloth\Qwen3-VL-32B-Instruct-GGUF\Qwen3-VL-32B-Instruct-Q4_K_S.gguf")
    parser.add_argument("--first-mmproj", default=r"D:\lmstudio\unsloth\Qwen3-VL-32B-Instruct-GGUF\mmproj-F32.gguf")
    parser.add_argument("--qwen32-model", default=r"D:\lmstudio\unsloth\Qwen3-VL-32B-Instruct-GGUF\Qwen3-VL-32B-Instruct-Q4_K_S.gguf")
    parser.add_argument("--qwen32-mmproj", default=r"D:\lmstudio\unsloth\Qwen3-VL-32B-Instruct-GGUF\mmproj-F32.gguf")
    parser.add_argument("--ultralytics-model", default=r"H:\cg-git\comfy-port\ComfyUI\models\ultralytics\bbox\yolo26x.pt")
    parser.add_argument("--ultralytics-imgsz", type=int, default=1280)
    parser.add_argument("--ultralytics-add-confidence", type=float, default=0.60)
    parser.add_argument("--llama-server-bin", default="")
    parser.add_argument("--sam-checkpoint", default="sam3.1_multiplex_fp16.safetensors")
    parser.add_argument("--skip-sam", action="store_true")
    parser.add_argument("--acceptance-mode", choices=("benchmark", "folder"), default="benchmark")
    parser.add_argument("--inputs", nargs="*")
    args = parser.parse_args()

    paths = [Path(item) for item in args.inputs] if args.inputs else FIVE + GENERAL
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing inputs: {missing}")
    root = artifact_dir(args.output_dir, args.run_name)
    telemetry = Telemetry(root / "gpu-telemetry.csv")
    telemetry.start()
    started = time.perf_counter()
    source_images = [load_image(path) for path in paths]
    tensors = [item[1] for item in source_images]
    labels = [path.stem for path in paths]

    first_records = []
    first_previews = []
    first_dir = root / "01-qwen32-llama"
    load_info = {
        "model": args.first_model,
        "mmproj": args.first_mmproj,
        "quantization": "Q4_K_S",
        "image_min_tokens": 4096,
        "image_max_tokens": 4096,
        "resize": "none",
    }
    _release_comfy_models()
    server = LlamaServer(first_dir / "logs")
    try:
        server.start(args.first_model, args.first_mmproj, args.llama_server_bin, "cuda:0", 10240, 2048, -1, 4096, 8192, None)
        for index, ((pil, tensor), source) in enumerate(zip(source_images, paths)):
            input_path = first_dir / f"{index:04d}-{source.stem}" / "input.png"
            input_path.parent.mkdir(parents=True, exist_ok=True)
            pil.save(input_path)
            model_path = input_path.parent / "model-input.png"
            pil.save(model_path)
            result = infer_first_pass_image(
                server, model_path, pil.width, pil.height, DEFAULT_ADDITIONAL_INSTRUCTIONS,
                3072, 0.0, 1 + index, 1.0, 1.0, 1, 0.0,
            )
            caption = result["caption"]
            first_pass_policy = result["policy"]
            stats = result["stats"]
            for element_index, element in enumerate(caption_elements(caption)):
                element.update(element_id=f"p1-{index:04d}-{element_index:03d}", source_stage="qwen32_llama_first")
            record = {
                "schema_version": "fms-caption-v1", "index": index, "stage": "qwen32_llama_first",
                "status": "ok" if caption_elements(caption) else "parse_error", "source_path": str(source),
                "image_width": pil.width, "image_height": pil.height, "route": infer_route(caption or {}),
                "caption": caption, "runtime": stats,
                "audit": {"parse_salvaged": result["salvaged"], "first_pass_policy": first_pass_policy, "raw_bbox_order": "xyxy", "canonical_bbox_order": "yxyx"},
            }
            first_records.append(record)
            preview = render(tensor, caption or {}, "qwen32_llama_first")
            first_previews.append(preview)
            item = first_dir / f"{index:04d}-{source.stem}"
            write_text(item / "prompt.txt", result["prompt"])
            write_text(item / "raw.txt", result["raw"])
            write_json(item / "record.json", record)
            tensor_to_pil(preview).save(item / "overlay.png")
            print(json.dumps({"stage": "qwen32_first", "index": index, "source": source.name, "route": record["route"], "elements": len(caption_elements(caption)), "stats": stats}), flush=True)
    finally:
        server.stop()
    write_json(first_dir / "records.json", {"schema_version": "fms-caption-v1", "items": first_records, "runtime": load_info})
    grid(first_previews, labels, root / "01-first-pass-grid.png")

    from ultralytics import YOLO
    detector_path = Path(args.ultralytics_model)
    if not detector_path.is_file():
        raise FileNotFoundError(f"Local Ultralytics model not found: {detector_path}")
    detector = YOLO(str(detector_path))
    supplemented_records, detector_audits, detector_previews = [], [], []
    detector_dir = root / "01b-ultralytics-person"
    try:
        for index, (tensor, first, source) in enumerate(zip(tensors, first_records, paths)):
            item_started = time.perf_counter()
            detections = []
            if str(first.get("route") or "").casefold() == "photo":
                detections = predict_person_detections(detector, tensor, str(detector_path), "cuda:0", args.ultralytics_imgsz)
            supplemented, audit = supplement_record(first, detections, index, args.ultralytics_add_confidence)
            audit["elapsed_sec"] = round(time.perf_counter() - item_started, 3)
            preview = _draw_overlay(tensor, first, supplemented, audit)
            supplemented_records.append(supplemented)
            detector_audits.append(audit)
            detector_previews.append(preview)
            item = detector_dir / f"{index:04d}-{source.stem}"
            write_json(item / "raw-detections.json", {"items": detections})
            write_json(item / "decisions.json", audit)
            write_json(item / "record.json", supplemented)
            tensor_to_pil(preview).save(item / "overlay.png")
            print(json.dumps({"stage": "ultralytics_person", "index": index, "source": source.name, "detections": len(detections), "added": audit.get("added_count", 0)}), flush=True)
    finally:
        detector = None
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    first_records = supplemented_records
    write_json(detector_dir / "records.json", {"schema_version": "fms-caption-v1", "stage": "ultralytics_person_supplement", "items": first_records})
    write_json(detector_dir / "detector-decisions.json", {"schema_version": "fms-caption-v1", "stage": "ultralytics_person_supplement", "items": detector_audits})
    grid(detector_previews, labels, root / "01b-ultralytics-person-grid.png")

    second_records, second_previews = [], []
    second_dir = root / "02-qwen32-llama"
    _release_comfy_models()
    server = LlamaServer(second_dir / "logs")
    try:
        server.start(args.qwen32_model, args.qwen32_mmproj, args.llama_server_bin, "cuda:0", 10240, 2048, -1, 4096, 8192)
        for index, ((pil, tensor), first, source) in enumerate(zip(source_images, first_records, paths)):
            input_path = second_dir / f"{index:04d}-{source.stem}" / "input.png"
            input_path.parent.mkdir(parents=True, exist_ok=True)
            pil.save(input_path)
            context = compact_first_record(first)
            prompt = second_prompt(
                json.dumps(context, ensure_ascii=False, separators=(",", ":")),
                first.get("route", "photo"),
                context.get("medium", ""),
            )
            raw = server.invoke(prompt, input_path, 3072, 0.0, 1 + index, 1.0)
            parsed, salvaged = parse_model_json(raw)
            caption = normalize_caption(parsed, "xyxy") if parsed is not None else None
            design_policy = None
            if caption is not None and first.get("route") == "design":
                caption, design_policy = enforce_design_structure_policy(caption)
            for element_index, element in enumerate(caption_elements(caption)):
                element.update(element_id=f"p2-{index:04d}-{element_index:03d}", source_stage="qwen32_llama")
            record = {
                "schema_version": "fms-caption-v1", "index": index, "stage": "qwen32_llama",
                "status": "ok" if caption is not None else "parse_error", "source_path": str(source),
                "image_width": pil.width, "image_height": pil.height, "route": first["route"],
                "caption": caption, "runtime": dict(server.last_stats), "audit": {"parse_salvaged": salvaged, "first_pass_context": context, "design_structure_policy": design_policy},
            }
            second_records.append(record)
            preview = render(tensor, caption or {}, "qwen32_llama")
            second_previews.append(preview)
            item = second_dir / f"{index:04d}-{source.stem}"
            write_text(item / "prompt.txt", prompt)
            write_text(item / "raw.txt", raw)
            write_json(item / "record.json", record)
            tensor_to_pil(preview).save(item / "overlay.png")
            print(json.dumps({"stage": "qwen32", "index": index, "source": source.name, "elements": len(caption_elements(caption)), "stats": server.last_stats}), flush=True)
    finally:
        server.stop()
    write_json(second_dir / "records.json", {"schema_version": "fms-caption-v1", "items": second_records})
    grid(second_previews, labels, root / "02-second-pass-grid.png")

    fused_records, fused_previews = [], []
    for index, (first, second, tensor) in enumerate(zip(first_records, second_records, tensors)):
        record, audit = fuse_records(first, second, index)
        record["source_path"] = str(paths[index])
        fused_records.append(record)
        fused_preview = render(tensor, record["caption"], "fusion")
        fused_previews.append(fused_preview)
        item_dir = root / "03-fusion" / f"{index:04d}-{paths[index].stem}"
        write_json(item_dir / "record.json", record)
        write_json(item_dir / "decisions.json", audit)
        tensor_to_pil(fused_preview).save(item_dir / "overlay.png")
    write_json(root / "03-fusion" / "records.json", {"schema_version": "fms-caption-v1", "items": fused_records})
    grid(fused_previews, labels, root / "03-fused-grid.png")

    provider = resolve_provider("auto", "CUDAExecutionProvider")
    from design_ocr import DesignOCREngine, create_photo_engine
    design_engine = DesignOCREngine(provider or "CPUExecutionProvider", 0)
    photo_engine = create_photo_engine(provider or "CPUExecutionProvider", 0)
    ocr_records, ocr_previews = [], []
    for index, (record_source, (pil, tensor), source) in enumerate(zip(fused_records, source_images, paths)):
        record = copy.deepcopy(record_source)
        profile_audit = {}
        if str(record.get("route") or "photo").casefold() == "design":
            geometry_dir = root / "04-ocr" / f"{index:04d}-{source.stem}" / "geometry"
            detections, profile_audit = design_engine.run(pil, geometry_dir)
        else:
            detections = extract_detections(photo_engine(str(source)), pil.width, pil.height)
            profile_audit = {"model": "PP-OCRv5-mobile", "rapidocr_version": "3.9.1", "scales": [2000]}
        refined, audit = refine_caption(
            record["caption"], detections, pil.width, pil.height, record["route"], 0.55, profile_audit
        )
        record.update(stage="ocr", caption=refined, ocr={"provider": provider, "profile": profile_audit, "detections": detections, **audit})
        ocr_records.append(record)
        ocr_preview = render(tensor, refined, "ocr")
        ocr_previews.append(ocr_preview)
        item_dir = root / "04-ocr" / f"{index:04d}-{source.stem}"
        write_json(item_dir / "record.json", record)
        write_json(item_dir / "decisions.json", record["ocr"])
        tensor_to_pil(ocr_preview).save(item_dir / "overlay.png")
        print(json.dumps({"stage": "ocr", "index": index, "source": source.name, "detections": len(detections), "updates": len(audit["updates"]), "additions": len(audit["additions"])}), flush=True)
    write_json(root / "04-ocr" / "records.json", {"schema_version": "fms-caption-v1", "items": ocr_records})
    grid(ocr_previews, labels, root / "04-ocr-grid.png")

    final_records, final_previews, sam_audits = [], [], []
    if args.skip_sam:
        final_records, final_previews = ocr_records, ocr_previews
    else:
        sam_model = FMSSAM3ModelLoader().load(args.sam_checkpoint)[0]
        sam_node = FMSSAM3BBoxCorrect()
        for index, (record, tensor, source) in enumerate(zip(ocr_records, tensors, paths)):
            one_payload = {"schema_version": "fms-caption-v1", "items": [{**record, "index": 0}]}
            final_json, _clean_json, audit_json, preview, _ = sam_node.run(
                tensor, dumps(one_payload), sam_model, 0.35, 2, 4, 20,
                args.output_dir, f"{args.run_name}/sam-{index:04d}-{source.stem}",
            )
            final_record = json.loads(final_json)["items"][0]
            final_record["index"] = index
            final_record["source_path"] = str(source)
            final_records.append(final_record)
            final_previews.append(preview)
            sam_audits.append({**json.loads(audit_json)["items"][0], "index": index})
            item_dir = root / "05-sam3" / f"{index:04d}-{source.stem}"
            item_dir.mkdir(parents=True, exist_ok=True)
            tensor_to_pil(preview).save(item_dir / "overlay.png")
            print(json.dumps({"stage": "sam", "index": index, "source": source.name, "targets": final_record["sam"]["target_count"], "accepted": final_record["sam"]["accepted_count"], "error": final_record["sam"]["error"]}), flush=True)
    write_json(root / "05-sam3" / "records.json", {"schema_version": "fms-caption-v1", "items": final_records})
    write_json(root / "05-sam3" / "final-captions.json", {"schema_version": "fms-caption-v1", "items": [{"index": item["index"], "caption": clean_caption(item["caption"])} for item in final_records]})
    write_json(root / "05-sam3" / "sam-decisions.json", {"schema_version": "fms-caption-v1", "items": sam_audits})
    grid(final_previews, labels, root / "05-final-sam-grid.png")

    all_first_counts = [len(caption_elements(item.get("caption"))) for item in first_records]
    benchmark = args.acceptance_mode == "benchmark"
    first_counts = all_first_counts[:5] if benchmark else all_first_counts
    minimums = [1, 1, 1, 2, 3] if benchmark else []
    topology_ok = all(actual >= expected for actual, expected in zip(first_counts, minimums)) if benchmark else all(count > 0 for count in first_counts)
    routes = [item.get("route") for item in first_records]
    general_routes_ok = (len(routes) < 8 or routes[5:8] == ["design", "design", "photo"]) if benchmark else all(route in {"photo", "design"} for route in routes)
    fusion_preserved = all(
        all(any(final.get("element_id") == first.get("element_id") and final.get("bbox") == first.get("bbox") for final in caption_elements(fused["caption"])) for first in caption_elements(primary["caption"]))
        for primary, fused in zip(first_records, fused_records) if primary["status"] == "ok"
    )
    ocr_objects_unchanged = all(
        [item for item in caption_elements(fused["caption"]) if item.get("type") == "obj"] == [item for item in caption_elements(ocr["caption"]) if item.get("type") == "obj"]
        for fused, ocr in zip(fused_records, ocr_records)
    )
    no_sam_text_changes = all(
        [(item.get("text"), item.get("bbox")) for item in caption_elements(ocr["caption"]) if item.get("type") == "text"] == [(item.get("text"), item.get("bbox")) for item in caption_elements(final["caption"]) if item.get("type") == "text"]
        for ocr, final in zip(ocr_records, final_records)
    )
    result = "PASS" if topology_ok and general_routes_ok and fusion_preserved and ocr_objects_unchanged and no_sam_text_changes else "FAIL"
    summary = {
        "result": result, "run_name": args.run_name, "acceptance_mode": args.acceptance_mode, "elapsed_sec": round(time.perf_counter() - started, 3),
        "inputs": [str(path) for path in paths], "first_pass_counts": first_counts,
        "first_pass_minimums": minimums, "topology_ok": topology_ok, "routes": routes,
        "general_routes_ok": general_routes_ok, "fusion_preserved_first_pass": fusion_preserved,
        "ocr_objects_unchanged": ocr_objects_unchanged, "sam_text_unchanged": no_sam_text_changes,
        "grids": {"first": str(root / "01-first-pass-grid.png"), "second": str(root / "02-second-pass-grid.png"), "fused": str(root / "03-fused-grid.png"), "ocr": str(root / "04-ocr-grid.png"), "final": str(root / "05-final-sam-grid.png")},
    }
    write_json(root / "summary.json", summary)
    telemetry.stop()
    print(dumps(summary), flush=True)
    return 0 if result == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
