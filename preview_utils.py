from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


COLORS = {
    "florence_ocr": (235, 91, 54, 235),
    "florence_dense": (66, 135, 245, 235),
    "sam2_auto": (50, 190, 120, 235),
    "florence_region": (170, 110, 230, 235),
}


def tensor_to_pil(image: torch.Tensor) -> Image.Image:
    if image.ndim == 4:
        image = image[0]
    array = (image.detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)


def draw_preview(image: torch.Tensor, metadata: list[dict[str, Any]]) -> torch.Tensor:
    pil = tensor_to_pil(image).convert("RGBA")
    draw = ImageDraw.Draw(pil, "RGBA")
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    occupied: list[tuple[int, int, int, int]] = []
    for item in metadata:
        box = item.get("bbox_px") or []
        if len(box) != 4:
            continue
        x1, y1, x2, y2 = [int(value) for value in box]
        source = str(item.get("source", ""))
        color = COLORS.get(source, (255, 210, 64, 235))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = f"{item.get('index', 0)} {source}"
        hint = str(item.get("label_hint", "") or "").strip()
        if hint:
            label = f"{label} {hint[:24]}"
        text_box = draw.textbbox((0, 0), label, font=font)
        label_w = min(max(36, text_box[2] - text_box[0] + 8), pil.width)
        label_h = min(max(18, text_box[3] - text_box[1] + 6), pil.height)
        lx = max(0, min(x1, pil.width - label_w))
        ly = max(0, min(y1 - label_h, pil.height - label_h))
        rect = (lx, ly, lx + label_w, ly + label_h)
        while any(_overlap(rect, used) for used in occupied) and ly < pil.height - label_h:
            ly = min(pil.height - label_h, ly + label_h)
            rect = (lx, ly, lx + label_w, ly + label_h)
        occupied.append(rect)
        draw.rectangle(rect, fill=color)
        draw.text((rect[0] + 4, rect[1] + 3), label, fill=(255, 255, 255, 255), font=font)
    return pil_to_tensor(pil.convert("RGB"))


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]
