from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bbox_utils import clamp_xyxy, iou, norm_box_xyxy, quad_to_xyxy, xywh_to_xyxy
from final_json import assemble_final_json
from label_utils import clean_label, is_bad_label
from proposal_builder import build_proposals


def main() -> None:
    artifacts = REPO_ROOT / "_artifacts" / "tests"
    artifacts.mkdir(parents=True, exist_ok=True)

    box = clamp_xyxy([-2.2, 3.8, 20.1, 25.9], 100, 80)
    assert box is not None and box.as_list() == [0, 4, 20, 26]
    xywh = xywh_to_xyxy([10, 20, 30, 40], 100, 100)
    assert xywh is not None and xywh.as_list() == [10, 20, 40, 60]
    quad = quad_to_xyxy([5, 5, 20, 4, 21, 30, 4, 29], 100, 100)
    assert quad is not None and quad.as_list() == [4, 4, 21, 30]
    assert round(iou(xywh, quad), 3) == 0.072
    assert norm_box_xyxy([0, 0, 100, 50], 200, 100, 999) == [0, 0, 500, 500]

    assert clean_label('"The image shows a red tool."') == "a red tool"
    assert is_bad_label("unknown object")

    image = torch.zeros((1, 100, 200, 3), dtype=torch.float32)
    dense = [
        {"bbox": [10, 10, 50, 50], "label": "red square", "source": "florence_dense", "format": "xyxy"},
        {"bbox": [0, 0, 200, 100], "label": "entire image", "source": "florence_dense", "format": "xyxy"},
    ]
    region = [{"bbox": [10, 10, 50, 50], "label": "", "source": "florence_region", "format": "xyxy"}]
    ocr = [{"quad": [100, 5, 140, 5, 140, 20, 100, 20], "label": "SALE", "source": "florence_ocr", "format": "quad"}]
    sam = [{"bbox": [15, 15, 10, 10], "area": 100, "predicted_iou": 0.9, "stability_score": 0.95, "source": "sam2_auto", "format": "xywh"}]
    crops, metadata, debug, preview = build_proposals(image, dense, region, ocr, sam, max_crops=96)
    assert crops.shape[0] == len(metadata) == 3
    assert preview.shape[0] == 1 and preview.shape[-1] == 3
    assert [item["index"] for item in metadata] == [0, 1, 2]
    assert metadata[0]["source"] == "florence_ocr"
    assert debug["rejected_too_large"] == 1
    assert debug["rejected_duplicate"] == 1
    assert debug["kept_after_cap"] == 3

    labels = json.dumps(["text sign", "unknown", "small green patch"])
    json_string, final_items, final_debug = assemble_final_json(metadata, labels, image)
    parsed = json.loads(json_string)
    assert parsed == final_items
    assert len(final_items) == 3
    assert final_items[1]["label"] == "red square"
    assert all(0 <= value <= 999 for item in final_items for value in item["bbox_2d"])
    assert final_debug["fallback_to_hint_count"] == 1

    summary = {
        "bbox_tests": "passed",
        "proposal_count": len(metadata),
        "final_count": len(final_items),
        "debug": debug,
        "final_debug": final_debug,
    }
    with open(artifacts / "core-test-summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
