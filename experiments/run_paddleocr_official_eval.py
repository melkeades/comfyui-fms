from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(REPO_ROOT / "_artifacts" / "cache" / "paddleocr370"))
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "BOS")

from paddleocr import PaddleOCR  # noqa: E402
from runtime_paths import fms_onnx_dir  # noqa: E402


def records_by_stem(path: Path) -> dict[str, dict]:
    items = json.loads(path.read_text(encoding="utf-8"))["items"]
    return {Path(str(item["source_path"])).stem.casefold(): item for item in items}


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def render_result(image: Image.Image, result, label: str) -> Image.Image:
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    line_width = max(3, round(max(output.size) / 900))
    for index, (polygon, text, score) in enumerate(
        zip(result["rec_polys"], result["rec_texts"], result["rec_scores"])
    ):
        points = [(round(float(x)), round(float(y))) for x, y in polygon]
        draw.line(points + [points[0]], fill="#ff3ea5", width=line_width)
        x, y = points[0]
        draw.text((x + 2, max(0, y - 18)), f"{index:02d} {text} {float(score):.2f}", fill="#ff3ea5")
    draw.rectangle((0, 0, min(output.width, 1100), 58), fill="#111111")
    draw.text((12, 14), label, fill="white")
    return output


def make_grid(cards: list[Image.Image], columns: int, path: Path) -> None:
    rendered = []
    for source in cards:
        image = source.copy()
        image.thumbnail((760, 570), Image.Resampling.LANCZOS)
        card = Image.new("RGB", (780, 590), "#080808")
        card.paste(image, ((780 - image.width) // 2, (590 - image.height) // 2))
        rendered.append(card)
    rows = (len(rendered) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * 780, rows * 590), "#050505")
    for index, card in enumerate(rendered):
        sheet.paste(card, ((index % columns) * 780, (index // columns) * 590))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="paddleocr-official-v1")
    parser.add_argument(
        "--fused-records",
        default="_artifacts/full_cycle/shifty-design-20260711-v2/03-fusion/records.json",
    )
    parser.add_argument("--targets", nargs="+", required=True)
    args = parser.parse_args()

    records = records_by_stem(Path(args.fused_records))
    root = REPO_ROOT / "_artifacts" / "ocr_tuning" / args.run_name
    root.mkdir(parents=True, exist_ok=True)
    ocr = PaddleOCR(
        text_detection_model_name="PP-OCRv6_medium_det",
        text_detection_model_dir=str(fms_onnx_dir() / "paddleocr" / "PP-OCRv6_medium_det_onnx"),
        text_recognition_model_name="PP-OCRv6_medium_rec",
        text_recognition_model_dir=str(fms_onnx_dir() / "paddleocr" / "PP-OCRv6_medium_rec_onnx"),
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        engine="onnxruntime",
        device="gpu:0",
        engine_config={"providers": ["CUDAExecutionProvider"], "provider_options": [{"device_id": 0}]},
        text_det_limit_side_len=1600,
        text_det_limit_type="max",
        return_word_box=True,
    )
    ratios = (0.4, 0.7, 1.0, 1.4)
    cards = []
    audits = []
    for target in args.targets:
        source = Path(str(records[Path(target).stem.casefold()]["source_path"]))
        image = Image.open(source).convert("RGB")
        for ratio in ratios:
            started = time.perf_counter()
            result = list(
                ocr.predict(
                    str(source),
                    text_det_limit_side_len=1600,
                    text_det_limit_type="max",
                    text_det_unclip_ratio=ratio,
                    return_word_box=True,
                )
            )[0]
            elapsed = time.perf_counter() - started
            cards.append(render_result(image, result, f"official PaddleOCR 3.7 / PP-OCRv6 medium / unclip={ratio} / {elapsed:.2f}s"))
            audits.append(
                {
                    "source": str(source),
                    "unclip_ratio": ratio,
                    "elapsed_sec": round(elapsed, 3),
                    "text_det_params": result["text_det_params"],
                    "rec_texts": result["rec_texts"],
                    "rec_scores": result["rec_scores"],
                    "rec_polys": result["rec_polys"],
                    "rec_boxes": result["rec_boxes"],
                    "text_word": result["text_word"],
                    "text_word_boxes": result["text_word_boxes"],
                }
            )
            print(json.dumps({"source": source.name, "unclip_ratio": ratio, "elapsed_sec": round(elapsed, 3), "texts": len(result["rec_texts"])}), flush=True)
    make_grid(cards, len(ratios), root / "comparison-grid.png")
    (root / "results.json").write_text(json.dumps({"items": audits}, indent=2, default=serializable), encoding="utf-8")
    print(root / "comparison-grid.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
