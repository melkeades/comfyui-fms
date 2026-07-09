from __future__ import annotations

import re
from typing import Any


BAD_LABELS = {
    "",
    "unknown",
    "unknown object",
    "object",
    "thing",
    "image",
    "region",
    "n/a",
    "na",
    "none",
    "null",
}

PREFIXES = (
    "the image shows",
    "this image shows",
    "this is",
    "it is",
    "a close-up of",
    "close-up of",
)


def clean_label(value: Any, max_chars: int = 80) -> str:
    label = str(value or "").strip()
    label = label.strip('"').strip("'")
    label = label.lstrip("-*0123456789. )(").strip()
    label = label.lstrip("•").strip()
    label = label.rstrip(".").strip()
    label = re.sub(r"\s+", " ", label)
    lower = label.lower()
    for prefix in PREFIXES:
        if lower.startswith(prefix):
            label = label[len(prefix) :].strip(" ,:;-")
            break
    label = re.sub(r"\s+", " ", label).strip()
    if len(label) > max_chars:
        label = label[:max_chars].rstrip(" ,.;:-")
    return label


def normalized_label(value: Any) -> str:
    cleaned = clean_label(value, max_chars=512).lower()
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def is_bad_label(value: Any) -> bool:
    norm = normalized_label(value)
    return norm in BAD_LABELS


def labels_similar(a: Any, b: Any) -> bool:
    first = normalized_label(a)
    second = normalized_label(b)
    if not first or not second:
        return False
    if first == second:
        return True
    first_words = set(first.split())
    second_words = set(second.split())
    if len(first_words) <= 2 and first_words.issubset(second_words):
        return True
    if len(second_words) <= 2 and second_words.issubset(first_words):
        return True
    return False
