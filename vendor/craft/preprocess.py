"""CRAFT image preprocessing derived from clovaai/CRAFT-pytorch (MIT)."""

from __future__ import annotations

import cv2
import numpy as np


def normalize_mean_variance(
    image: np.ndarray,
    mean=(0.485, 0.456, 0.406),
    variance=(0.229, 0.224, 0.225),
) -> np.ndarray:
    result = image.copy().astype(np.float32)
    result -= np.asarray(mean, dtype=np.float32) * 255.0
    result /= np.asarray(variance, dtype=np.float32) * 255.0
    return result


def resize_aspect_ratio(image: np.ndarray, canvas_size: int, interpolation: int, mag_ratio: float = 1.0):
    height, width, channels = image.shape
    target_size = min(float(canvas_size), mag_ratio * max(height, width))
    ratio = target_size / max(height, width)
    target_height, target_width = int(height * ratio), int(width * ratio)
    resized_image = cv2.resize(image, (target_width, target_height), interpolation=interpolation)
    canvas_height = target_height + (-target_height % 32)
    canvas_width = target_width + (-target_width % 32)
    canvas = np.zeros((canvas_height, canvas_width, channels), dtype=np.float32)
    canvas[:target_height, :target_width] = resized_image
    return canvas, ratio, (canvas_width // 2, canvas_height // 2)


def heatmap_image(image: np.ndarray) -> np.ndarray:
    return cv2.applyColorMap((np.clip(image, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
