from __future__ import annotations

import copy
import json
import math
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent
ARTIFACT_ROOT = REPO_ROOT / "_artifacts"
SCHEMA_VERSION = "fms-caption-v1"
GRID = 1000
INTERNAL_ELEMENT_KEYS = {
    "design_category",
    "element_id",
    "source_stage",
    "fusion_role",
    "owner_id",
    "owner_attribution",
    "sam_refined",
    "sam_bbox_px",
}


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(value), encoding="utf-8")


def write_text(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(value or ""), encoding="utf-8")


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def artifact_dir(output_dir: str, run_name: str = "", stage: str = "") -> Path:
    value = str(output_dir or "").strip().replace("\\", "/")
    candidate = Path(value) if value else ARTIFACT_ROOT
    if not candidate.is_absolute():
        candidate = REPO_ROOT / candidate
    candidate = candidate.resolve()
    if not _inside(candidate, ARTIFACT_ROOT):
        raise ValueError(f"Artifacts must stay under {ARTIFACT_ROOT}; got {candidate}")
    if run_name:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(run_name)).strip("._") or "run"
        candidate = candidate / safe
    if stage:
        candidate = candidate / stage
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


def strip_model_text(text: Any) -> str:
    value = str(text or "").strip()
    value = re.sub(r"<think>.*?</think>", "", value, flags=re.DOTALL | re.IGNORECASE).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", value, flags=re.DOTALL | re.IGNORECASE)
    return fence.group(1).strip() if fence else value


def _balanced_json_span(text: str) -> str | None:
    starts = [(text.find("{"), "{", "}"), (text.find("["), "[", "]")]
    starts = [item for item in starts if item[0] >= 0]
    if not starts:
        return None
    start, opener, closer = min(starts, key=lambda item: item[0])
    depth = 0
    quote = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if quote:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                quote = False
            continue
        if char == '"':
            quote = True
        elif char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _salvage_objects(text: str, start: int) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    items: list[dict[str, Any]] = []
    cursor = max(0, start)
    while cursor < len(text):
        match = re.search(r"\{", text[cursor:])
        if not match:
            break
        cursor += match.start()
        try:
            value, end = decoder.raw_decode(text[cursor:])
        except json.JSONDecodeError:
            cursor += 1
            continue
        if isinstance(value, dict):
            items.append(value)
        cursor += max(1, end)
    return items


def parse_model_json(text: Any) -> tuple[Any, bool]:
    value = strip_model_text(text)
    try:
        return json.loads(value), False
    except json.JSONDecodeError:
        span = _balanced_json_span(value)
        if span:
            try:
                return json.loads(span), False
            except json.JSONDecodeError:
                pass
    elements_pos = value.find('"elements"')
    list_pos = value.find("[", elements_pos if elements_pos >= 0 else 0)
    items = _salvage_objects(value, list_pos + 1 if list_pos >= 0 else 0)
    if items:
        return {
            "high_level_description": "",
            "style_description": {},
            "compositional_deconstruction": {"background": "", "elements": items},
        }, True
    return None, False


def clamp_grid(value: Any) -> int:
    return max(0, min(GRID, int(round(float(value)))))


def normalize_yxyx(bbox: Any) -> list[int] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        y1, x1, y2, x2 = [clamp_grid(value) for value in bbox]
    except (TypeError, ValueError, OverflowError):
        return None
    y1, y2 = sorted((y1, y2))
    x1, x2 = sorted((x1, x2))
    return [y1, x1, y2, x2] if y2 > y1 and x2 > x1 else None


def xyxy_to_yxyx(bbox: Any) -> list[int] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = bbox
        return normalize_yxyx([y1, x1, y2, x2])
    except (TypeError, ValueError):
        return None


def yxyx_to_xyxy(bbox: Any) -> list[int] | None:
    normalized = normalize_yxyx(bbox)
    if normalized is None:
        return None
    y1, x1, y2, x2 = normalized
    return [x1, y1, x2, y2]


def yxyx_to_pixel_box(bbox: Any, width: int, height: int) -> dict[str, float] | None:
    normalized = normalize_yxyx(bbox)
    if normalized is None or width <= 0 or height <= 0:
        return None
    y1, x1, y2, x2 = normalized
    left = x1 / GRID * width
    top = y1 / GRID * height
    right = x2 / GRID * width
    bottom = y2 / GRID * height
    return {"x": left, "y": top, "width": right - left, "height": bottom - top}


def pixel_box_to_yxyx(box: Any, width: int, height: int) -> list[int] | None:
    if not isinstance(box, dict) or width <= 0 or height <= 0:
        return None
    try:
        x1 = float(box["x"])
        y1 = float(box["y"])
        x2 = x1 + float(box["width"])
        y2 = y1 + float(box["height"])
    except (KeyError, TypeError, ValueError):
        return None
    return normalize_yxyx([y1 / height * GRID, x1 / width * GRID, y2 / height * GRID, x2 / width * GRID])


def _hex(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})", value.strip())
    if not match:
        return None
    body = match.group(1)
    if len(body) == 3:
        body = "".join(char * 2 for char in body)
    return "#" + body.upper()


def _style(raw: Any) -> OrderedDict[str, Any]:
    style = raw if isinstance(raw, dict) else {}
    medium = str(style.get("medium") or "").strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {"photo": "photograph", "graphic": "graphic_design", "3d": "3d_render", "render": "3d_render"}
    medium = aliases.get(medium, medium)
    photo = medium == "photograph" or ("photo" in style and "art_style" not in style)
    out: OrderedDict[str, Any] = OrderedDict()
    for key in ("aesthetics", "lighting"):
        if style.get(key) is not None:
            out[key] = style[key]
    if photo:
        if style.get("photo") is not None:
            out["photo"] = style["photo"]
        out["medium"] = "photograph"
    else:
        if medium:
            out["medium"] = medium
        if style.get("art_style") is not None:
            out["art_style"] = style["art_style"]
    palette: list[str] = []
    for color in style.get("color_palette") or []:
        normalized = _hex(color)
        if normalized and normalized not in palette:
            palette.append(normalized)
        if len(palette) == 16:
            break
    if palette:
        out["color_palette"] = palette
    return out


def _raw_elements(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if not isinstance(value, dict):
        return []
    decon = value.get("compositional_deconstruction")
    if isinstance(decon, list):
        return decon
    if isinstance(decon, dict) and isinstance(decon.get("elements"), list):
        return decon["elements"]
    for key in ("elements", "details", "items", "objects", "grounding"):
        if isinstance(value.get(key), list):
            return value[key]
    return []


def normalize_element(raw: Any, raw_bbox_order: str = "xyxy") -> OrderedDict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    source_box = raw.get("bbox") if raw.get("bbox") is not None else raw.get("bbox_2d")
    bbox = normalize_yxyx(source_box) if raw_bbox_order == "yxyx" else xyxy_to_yxyx(source_box)
    if source_box is not None and bbox is None:
        return None
    element_type = "text" if str(raw.get("type") or "").lower() == "text" or raw.get("text") is not None else "obj"
    desc = str(raw.get("desc") or raw.get("description") or raw.get("label") or "").strip()
    text = str(raw.get("text") or "").strip()
    if not desc and not text:
        return None
    out: OrderedDict[str, Any] = OrderedDict(type=element_type)
    if bbox is not None:
        out["bbox"] = bbox
    if element_type == "text" and text:
        out["text"] = text
    out["desc"] = desc or f"Visible text '{text}'"
    design_category = str(raw.get("category") or "").strip().casefold()
    if design_category:
        out["design_category"] = design_category
    palette: list[str] = []
    for color in raw.get("color_palette") or []:
        normalized = _hex(color)
        if normalized and normalized not in palette:
            palette.append(normalized)
        if len(palette) == 5:
            break
    if palette:
        out["color_palette"] = palette
    for key in INTERNAL_ELEMENT_KEYS:
        if key in raw:
            out[key] = copy.deepcopy(raw[key])
    return out


def normalize_caption(raw: Any, raw_bbox_order: str = "xyxy") -> OrderedDict[str, Any] | None:
    if not isinstance(raw, (dict, list)):
        return None
    source = raw if isinstance(raw, dict) else {}
    decon = source.get("compositional_deconstruction") if isinstance(source, dict) else None
    background = decon.get("background", "") if isinstance(decon, dict) else source.get("background", "")
    elements = [
        element
        for item in _raw_elements(raw)
        if (element := normalize_element(item, raw_bbox_order=raw_bbox_order)) is not None
    ]
    out: OrderedDict[str, Any] = OrderedDict()
    out["high_level_description"] = str(source.get("high_level_description") or "").strip()
    out["style_description"] = _style(source.get("style_description"))
    out["compositional_deconstruction"] = OrderedDict(background=str(background or "").strip(), elements=elements)
    return out


def enforce_first_pass_policy(caption: Any) -> tuple[Any, dict[str, Any]]:
    """Keep the first pass semantic and broad; text/decorative geometry belongs downstream."""
    if not isinstance(caption, dict):
        return caption, {"kept": 0, "dropped": []}
    elements = caption_elements(caption)
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    decorative = re.compile(
        r"^(?:a|an|the)?\s*(?:(?:thin|thick|horizontal|vertical|decorative|solid|dashed)\s+){0,3}"
        r"(?:line|divider|separator|border|stripe|rule)\b",
        re.IGNORECASE,
    )
    background_shell = re.compile(
        r"\bwallpaper\b|^(?:background|floor|ground|road|sky|ceiling|water surface|distant scenery)\b",
        re.IGNORECASE,
    )
    for index, element in enumerate(elements):
        reason = ""
        if element.get("type") == "text":
            reason = "text is deferred to the 32B/OCR stages"
        else:
            label = str(element.get("desc") or "").strip()
            if background_shell.search(label):
                reason = "background shell belongs in the background description"
            box = normalize_yxyx(element.get("bbox"))
            if not reason and box is not None:
                y1, x1, y2, x2 = box
                short_span, long_span = min(y2 - y1, x2 - x1), max(y2 - y1, x2 - x1)
                if decorative.search(str(element.get("desc") or "")) and (short_span <= 40 or long_span >= 900):
                    reason = "decorative line-like fragment is not a semantic anchor"
            signature = (
                re.sub(r"\W+", "", str(element.get("desc") or "").casefold()),
                tuple(element.get("bbox") or []),
            )
            if not reason and signature in seen:
                reason = "exact duplicate first-pass element"
            seen.add(signature)
        if reason:
            dropped.append({"index": index, "reason": reason, "type": element.get("type"), "bbox": element.get("bbox"), "label": element.get("text") or element.get("desc")})
        else:
            kept.append(element)
    elements[:] = kept
    return caption, {"kept": len(kept), "dropped": dropped, "policy": "semantic-object-anchors-only"}


def caption_elements(caption: Any) -> list[dict[str, Any]]:
    if not isinstance(caption, dict):
        return []
    decon = caption.get("compositional_deconstruction")
    if not isinstance(decon, dict) or not isinstance(decon.get("elements"), list):
        return []
    # Normalization guarantees dict entries. Return the owned list rather than a
    # filtered copy so fusion/OCR/SAM can append and replace elements in place.
    elements = decon["elements"]
    if any(not isinstance(item, dict) for item in elements):
        elements[:] = [item for item in elements if isinstance(item, dict)]
    return elements


def infer_route(caption: Any) -> str:
    style = caption.get("style_description") if isinstance(caption, dict) else {}
    style = style if isinstance(style, dict) else {}
    medium = str(style.get("medium") or "").lower()
    if medium == "photograph" or ("photo" in style and "art_style" not in style):
        return "photo"
    return "design"


def clean_caption(caption: Any) -> Any:
    result = copy.deepcopy(caption)
    for element in caption_elements(result):
        for key in INTERNAL_ELEMENT_KEYS:
            element.pop(key, None)
    if isinstance(result, dict):
        for key in ("normalization", "fusion", "ocr", "sam"):
            result.pop(key, None)
    return result


def payload_records(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    if isinstance(value, dict):
        value = value.get("items", value.get("records", []))
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def make_payload(records: list[dict[str, Any]], stage: str, output_dir: Path) -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "stage": stage, "items": records, "output_dir": str(output_dir)}


def tensor_to_pil(image: torch.Tensor) -> Image.Image:
    tensor = image.detach().cpu().float()
    if tensor.ndim == 4:
        tensor = tensor[0]
    array = tensor.clamp(0, 1).mul(255).round().byte().numpy()
    if array.shape[-1] == 4:
        return Image.fromarray(array, "RGBA").convert("RGB")
    return Image.fromarray(array[..., :3], "RGB")


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)


def resize_max_area(image: Image.Image, max_res: int) -> Image.Image:
    if max_res <= 0 or image.width * image.height <= max_res * max_res:
        return image
    scale = math.sqrt((max_res * max_res) / float(image.width * image.height))
    return image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.Resampling.BICUBIC)


def image_batch(images: Any) -> list[torch.Tensor]:
    if not isinstance(images, torch.Tensor) or images.ndim != 4:
        raise ValueError(f"images must be a BHWC IMAGE tensor, got {type(images).__name__}")
    return [images[index : index + 1] for index in range(int(images.shape[0]))]


def box_area(bbox: Any) -> float:
    normalized = normalize_yxyx(bbox)
    if normalized is None:
        return 0.0
    y1, x1, y2, x2 = normalized
    return float((y2 - y1) * (x2 - x1))


def box_overlap(a: Any, b: Any) -> dict[str, float]:
    first, second = normalize_yxyx(a), normalize_yxyx(b)
    if first is None or second is None:
        return {"iou": 0.0, "a_coverage": 0.0, "b_coverage": 0.0, "area_ratio": 0.0}
    ay1, ax1, ay2, ax2 = first
    by1, bx1, by2, bx2 = second
    inter = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    area_a, area_b = box_area(first), box_area(second)
    union = area_a + area_b - inter
    return {
        "iou": inter / union if union else 0.0,
        "a_coverage": inter / area_a if area_a else 0.0,
        "b_coverage": inter / area_b if area_b else 0.0,
        "area_ratio": min(area_a, area_b) / max(area_a, area_b) if max(area_a, area_b) else 0.0,
    }


def safe_index(value: Any, fallback: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback
