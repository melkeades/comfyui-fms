from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class Box:
    """Pixel-space xyxy box with x2/y2 exclusive."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    def as_list(self) -> list[int]:
        return [self.x1, self.y1, self.x2, self.y2]


def _round_int(value: Any) -> int:
    return int(round(float(value)))


def clamp_xyxy(values: Iterable[Any], width: int, height: int) -> Box | None:
    raw = list(values)
    if len(raw) != 4:
        return None
    x1, y1, x2, y2 = (_round_int(value) for value in raw)
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width, x2))
    y2 = max(0, min(height, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return Box(x1, y1, x2, y2)


def xywh_to_xyxy(values: Iterable[Any], width: int, height: int) -> Box | None:
    raw = list(values)
    if len(raw) != 4:
        return None
    x, y, w, h = (float(value) for value in raw)
    return clamp_xyxy([x, y, x + w, y + h], width, height)


def quad_to_xyxy(values: Iterable[Any], width: int, height: int) -> Box | None:
    raw = list(values)
    if len(raw) < 6 or len(raw) % 2 != 0:
        return None
    xs = raw[0::2]
    ys = raw[1::2]
    return clamp_xyxy([min(xs), min(ys), max(xs), max(ys)], width, height)


def intersection_area(a: Box, b: Box) -> int:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    if x2 <= x1 or y2 <= y1:
        return 0
    return (x2 - x1) * (y2 - y1)


def iou(a: Box, b: Box) -> float:
    inter = intersection_area(a, b)
    if inter <= 0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def ioa(inner: Box, outer: Box) -> float:
    if inner.area <= 0:
        return 0.0
    return intersection_area(inner, outer) / inner.area


def area_ratio(a: Box, b: Box) -> float:
    larger = max(a.area, b.area)
    if larger <= 0:
        return 0.0
    return min(a.area, b.area) / larger


def pad_box(box: Box, width: int, height: int, ratio: float) -> Box:
    pad_x = int(box.width * float(ratio))
    pad_y = int(box.height * float(ratio))
    return Box(
        max(0, box.x1 - pad_x),
        max(0, box.y1 - pad_y),
        min(width, box.x2 + pad_x),
        min(height, box.y2 + pad_y),
    )


def norm_box_xyxy(box: Iterable[int], width: int, height: int, grid: int = 999) -> list[int]:
    x1, y1, x2, y2 = [int(value) for value in box]
    return [
        max(0, min(grid, round(x1 / width * grid))),
        max(0, min(grid, round(y1 / height * grid))),
        max(0, min(grid, round(x2 / width * grid))),
        max(0, min(grid, round(y2 / height * grid))),
    ]


def coerce_box(value: Any) -> Box | None:
    if isinstance(value, Box):
        return value
    if isinstance(value, dict):
        if all(key in value for key in ("x1", "y1", "x2", "y2")):
            return Box(int(value["x1"]), int(value["y1"]), int(value["x2"]), int(value["y2"]))
        if all(key in value for key in ("x", "y", "width", "height")):
            x = int(value["x"])
            y = int(value["y"])
            return Box(x, y, x + int(value["width"]), y + int(value["height"]))
    if isinstance(value, (list, tuple)) and len(value) == 4:
        return Box(int(value[0]), int(value[1]), int(value[2]), int(value[3]))
    return None
