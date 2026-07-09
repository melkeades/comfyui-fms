from __future__ import annotations

import json
from typing import Any


def dumps_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def parse_jsonish(value: Any, default: Any = None) -> Any:
    if value is None:
        return default
    if isinstance(value, (dict, list, tuple)):
        return value
    text = str(value).strip()
    if not text:
        return default
    try:
        return json.loads(text)
    except Exception:
        return default


def as_items(value: Any) -> list[dict[str, Any]]:
    parsed = parse_jsonish(value, default=[])
    if isinstance(parsed, dict):
        if isinstance(parsed.get("items"), list):
            parsed = parsed["items"]
        elif isinstance(parsed.get("proposals"), list):
            parsed = parsed["proposals"]
        else:
            return [parsed]
    if isinstance(parsed, tuple):
        parsed = list(parsed)
    if not isinstance(parsed, list):
        return []
    if parsed and all(isinstance(item, list) for item in parsed):
        parsed = parsed[0]
    return [item for item in parsed if isinstance(item, dict)]


def parse_labels(value: Any) -> list[str]:
    parsed = parse_jsonish(value, default=None)
    if isinstance(parsed, dict):
        if isinstance(parsed.get("labels"), list):
            return [str(item) for item in parsed["labels"]]
        if isinstance(parsed.get("items"), list):
            labels = []
            for item in parsed["items"]:
                if isinstance(item, dict):
                    labels.append(str(item.get("label", item.get("text", ""))))
                else:
                    labels.append(str(item))
            return labels
    if isinstance(parsed, list):
        labels = []
        for item in parsed:
            if isinstance(item, dict):
                labels.append(str(item.get("label", item.get("text", ""))))
            else:
                labels.append(str(item))
        return labels
    text = str(value or "")
    if not text.strip():
        return []
    return [line.strip() for line in text.splitlines() if line.strip()]
