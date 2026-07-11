from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw, ImageFont

try:
    from .records import caption_elements, pil_to_tensor, tensor_to_pil, yxyx_to_pixel_box
except ImportError:
    from records import caption_elements, pil_to_tensor, tensor_to_pil, yxyx_to_pixel_box


COLORS = {
    "qwen8_bf16": (32, 180, 255),
    "qwen32_llama_first": (32, 180, 255),
    "qwen32_llama": (255, 176, 32),
    "ocr": (255, 80, 180),
    "sam3": (80, 230, 120),
}


def _font(size: int = 14):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def element_label(element: dict[str, Any]) -> str:
    value = element.get("text") or element.get("desc") or "object"
    value = " ".join(str(value).split())
    return value if len(value) <= 48 else value[:45] + "..."


def render(image: torch.Tensor, caption: Any, stage: str = "") -> torch.Tensor:
    pil = tensor_to_pil(image).convert("RGB")
    draw = ImageDraw.Draw(pil)
    font = _font(max(11, min(pil.size) // 45))
    for index, element in enumerate(caption_elements(caption)):
        box = yxyx_to_pixel_box(element.get("bbox"), pil.width, pil.height)
        if box is None:
            continue
        x1, y1 = int(round(box["x"])), int(round(box["y"]))
        x2, y2 = int(round(box["x"] + box["width"])), int(round(box["y"] + box["height"]))
        source = str(element.get("source_stage") or stage)
        color = COLORS.get("sam3" if element.get("sam_refined") else source, (80, 220, 100))
        if source == "ocr":
            # CRAFT title boxes can be genuinely glyph-tight. Draw the OCR
            # preview stroke just outside the stored box so visualization does
            # not cover the outer pixels and create apparent clipping.
            stroke = 2
            display_pad = stroke
            display_box = (
                max(0, x1 - display_pad),
                max(0, y1 - display_pad),
                min(pil.width - 1, x2 + display_pad),
                min(pil.height - 1, y2 + display_pad),
            )
        else:
            stroke = max(2, min(pil.size) // 300)
            display_box = (x1, y1, x2, y2)
        draw.rectangle(display_box, outline=color, width=stroke)
        label = f"{index + 1:02d} {element_label(element)}"
        bounds = draw.textbbox((x1, y1), label, font=font)
        tw, th = bounds[2] - bounds[0], bounds[3] - bounds[1]
        ty = max(0, y1 - th - 4)
        draw.rectangle((x1, ty, min(pil.width, x1 + tw + 5), ty + th + 4), fill=(0, 0, 0))
        draw.text((x1 + 2, ty + 2), label, fill=color, font=font)
    return pil_to_tensor(pil)


def render_records(images: torch.Tensor, records: list[dict[str, Any]], stage: str = "") -> torch.Tensor:
    by_index = {int(record.get("index", index)): record for index, record in enumerate(records)}
    outputs = []
    for index in range(int(images.shape[0])):
        record = by_index.get(index, {})
        outputs.append(render(images[index : index + 1], record.get("caption") or {}, stage=stage))
    return torch.cat(outputs, dim=0) if outputs else torch.zeros((0, 1, 1, 3), dtype=torch.float32)


def save_previews(previews: torch.Tensor, output_dir: Path, prefix: str) -> list[str]:
    paths: list[str] = []
    for index in range(int(previews.shape[0])):
        path = output_dir / f"{index:04d}-{prefix}-overlay.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        tensor_to_pil(previews[index : index + 1]).save(path)
        paths.append(str(path))
    return paths
