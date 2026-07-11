"""Render every OCR detection and every accepted final text element.

This is an artifact-only audit utility. It consumes completed OCR records and does
not execute OCR, VL, CRAFT, fusion, or SAM inference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageDraw, ImageFont


RAW_COLOR = (0, 230, 255)
FINAL_COLOR = (255, 70, 210)
BACKGROUND = (18, 18, 22)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    )
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _clip_box(box: Iterable[float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x1 = max(0, min(width - 1, round(x1)))
    y1 = max(0, min(height - 1, round(y1)))
    x2 = max(x1 + 1, min(width, round(x2)))
    y2 = max(y1 + 1, min(height, round(y2)))
    return x1, y1, x2, y2


def _detection_box(detection: dict[str, Any], width: int, height: int) -> tuple[int, int, int, int]:
    pixel = detection.get("bbox_px") or {}
    if all(key in pixel for key in ("x", "y", "width", "height")):
        x1 = float(pixel["x"])
        y1 = float(pixel["y"])
        return _clip_box((x1, y1, x1 + float(pixel["width"]), y1 + float(pixel["height"])), width, height)
    y1, x1, y2, x2 = detection["bbox"]
    return _clip_box((x1 * width / 1000, y1 * height / 1000, x2 * width / 1000, y2 * height / 1000), width, height)


def _element_box(element: dict[str, Any], width: int, height: int) -> tuple[int, int, int, int]:
    y1, x1, y2, x2 = element["bbox"]
    return _clip_box((x1 * width / 1000, y1 * height / 1000, x2 * width / 1000, y2 * height / 1000), width, height)


def _safe_text(value: Any, limit: int = 44) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _draw_annotations(
    image: Image.Image,
    annotations: list[tuple[tuple[int, int, int, int], str]],
    color: tuple[int, int, int],
) -> Image.Image:
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    width, height = output.size
    stroke = max(2, round(min(width, height) / 800))
    font = _font(max(13, round(min(width, height) / 115)))
    label_pad = max(2, stroke)

    for index, (box, label) in enumerate(annotations, start=1):
        x1, y1, x2, y2 = box
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=stroke)
        label_text = f"{index:02d} {_safe_text(label)}"
        left, top, right, bottom = draw.textbbox((0, 0), label_text, font=font)
        label_width = right - left + 2 * label_pad
        label_height = bottom - top + 2 * label_pad
        label_x = max(0, min(x1, width - label_width))
        label_y = y1 - label_height if y1 >= label_height else min(height - label_height, y1 + stroke)
        draw.rectangle(
            (label_x, label_y, label_x + label_width, label_y + label_height),
            fill=(0, 0, 0),
        )
        draw.text(
            (label_x + label_pad, label_y + label_pad - top),
            label_text,
            fill=color,
            font=font,
        )
    return output


def _card(image: Image.Image, title: str, max_size: tuple[int, int] = (590, 430)) -> Image.Image:
    thumb = image.copy()
    thumb.thumbnail(max_size, Image.Resampling.LANCZOS)
    font = _font(19)
    title_height = 40
    card = Image.new("RGB", (max_size[0], max_size[1] + title_height), BACKGROUND)
    x = (card.width - thumb.width) // 2
    y = title_height + (max_size[1] - thumb.height) // 2
    card.paste(thumb, (x, y))
    draw = ImageDraw.Draw(card)
    draw.text((10, 9), title, fill=(240, 240, 245), font=font)
    return card


def _make_grid(cards: list[Image.Image], columns: int, gap: int = 12) -> Image.Image:
    if not cards:
        raise ValueError("No cards to render")
    rows = (len(cards) + columns - 1) // columns
    cell_width = max(card.width for card in cards)
    cell_height = max(card.height for card in cards)
    grid = Image.new(
        "RGB",
        (columns * cell_width + (columns + 1) * gap, rows * cell_height + (rows + 1) * gap),
        BACKGROUND,
    )
    for index, card in enumerate(cards):
        column = index % columns
        row = index // columns
        grid.paste(card, (gap + column * (cell_width + gap), gap + row * (cell_height + gap)))
    return grid


def render(records_path: Path, output_dir: Path) -> dict[str, Any]:
    payload = json.loads(records_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_cards: list[Image.Image] = []
    final_cards: list[Image.Image] = []
    pair_cards: list[Image.Image] = []
    rows: list[dict[str, Any]] = []

    for record in payload["items"]:
        source_path = Path(record["source_path"])
        image = Image.open(source_path).convert("RGB")
        width, height = image.size
        detections = record.get("ocr", {}).get("detections", [])
        elements = [
            element
            for element in record["caption"]["compositional_deconstruction"]["elements"]
            if element.get("type") == "text"
        ]
        raw_annotations = [
            (_detection_box(detection, width, height), detection.get("text", ""))
            for detection in detections
        ]
        final_annotations = [
            (_element_box(element, width, height), element.get("text") or element.get("desc", ""))
            for element in elements
        ]
        raw_overlay = _draw_annotations(image, raw_annotations, RAW_COLOR)
        final_overlay = _draw_annotations(image, final_annotations, FINAL_COLOR)

        stem_dir = output_dir / source_path.stem
        stem_dir.mkdir(parents=True, exist_ok=True)
        raw_path = stem_dir / "all-ocr-detections.png"
        final_path = stem_dir / "all-final-text.png"
        raw_overlay.save(raw_path, quality=95)
        final_overlay.save(final_path, quality=95)

        raw_card = _card(raw_overlay, f"{source_path.stem} · OCR detections ({len(detections)})")
        final_card = _card(final_overlay, f"{source_path.stem} · final text ({len(elements)})")
        raw_cards.append(raw_card)
        final_cards.append(final_card)
        pair = Image.new("RGB", (raw_card.width * 2 + 12, raw_card.height), BACKGROUND)
        pair.paste(raw_card, (0, 0))
        pair.paste(final_card, (raw_card.width + 12, 0))
        pair_cards.append(pair)
        rows.append(
            {
                "image": str(source_path),
                "ocr_detection_count": len(detections),
                "final_text_count": len(elements),
                "raw_overlay": str(raw_path),
                "final_overlay": str(final_path),
            }
        )

    raw_grid = output_dir / "all-ocr-detections-grid.png"
    final_grid = output_dir / "all-final-text-grid.png"
    comparison_grid = output_dir / "full-text-comparison-grid.png"
    _make_grid(raw_cards, columns=2).save(raw_grid, quality=95)
    _make_grid(final_cards, columns=2).save(final_grid, quality=95)
    _make_grid(pair_cards, columns=2).save(comparison_grid, quality=95)
    summary = {
        "source_records": str(records_path),
        "inference_rerun": False,
        "image_count": len(rows),
        "total_ocr_detections": sum(row["ocr_detection_count"] for row in rows),
        "total_final_text_elements": sum(row["final_text_count"] for row in rows),
        "raw_grid": str(raw_grid),
        "final_grid": str(final_grid),
        "comparison_grid": str(comparison_grid),
        "items": rows,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--records",
        type=Path,
        default=Path("_artifacts/ocr_tuning/shifty-all-ocr-craft-v3-final/records.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("_artifacts/ocr_tuning/shifty-all-ocr-craft-v3-final/full-text-audit"),
    )
    args = parser.parse_args()
    summary = render(args.records.resolve(), args.output_dir.resolve())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
