"""Apply deterministic design-output guards to a completed second-pass run."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llama32 import enforce_design_structure_policy  # noqa: E402
from preview import render  # noqa: E402
from records import caption_elements, pil_to_tensor, tensor_to_pil, write_json  # noqa: E402
from run_second_fusion import make_grid  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-run", type=Path, required=True)
    args = parser.parse_args()
    source_root = args.source_run.resolve()
    output_root = args.output_run.resolve()
    source_stage = source_root / "02-qwen32-llama"
    payload = json.loads((source_stage / "records.json").read_text(encoding="utf-8"))
    output_stage = output_root / "02-qwen32-llama"
    records: list[dict] = []
    previews = []
    labels: list[str] = []
    summaries: list[dict] = []

    for index, source_record in enumerate(payload.get("items", [])):
        record = copy.deepcopy(source_record)
        source = Path(str(record.get("source_path") or ""))
        if not source.is_file():
            raise FileNotFoundError(source)
        before = len(caption_elements(record.get("caption")))
        if record.get("route") == "design" and isinstance(record.get("caption"), dict):
            record["caption"], policy = enforce_design_structure_policy(record["caption"])
        else:
            policy = {"kept": before, "dropped": [], "limit": 64}
        for element_index, element in enumerate(caption_elements(record.get("caption"))):
            element["element_id"] = f"p2-{index:04d}-{element_index:03d}"
            element["source_stage"] = "qwen32_llama"
        record.setdefault("audit", {})["design_structure_policy"] = policy
        record["audit"]["postprocessed_from"] = str(source_root)
        records.append(record)

        stem = source.stem
        source_item = source_stage / f"{index:04d}-{stem}"
        output_item = output_stage / f"{index:04d}-{stem}"
        output_item.mkdir(parents=True, exist_ok=True)
        for name in ("raw.txt", "prompt.txt", "input.png"):
            path = source_item / name
            if path.is_file():
                shutil.copy2(path, output_item / name)
        write_json(output_item / "record.json", record)
        image = Image.open(source).convert("RGB")
        preview = render(pil_to_tensor(image), record.get("caption") or {}, "qwen32_llama")
        tensor_to_pil(preview).save(output_item / "overlay.png")
        previews.append(preview)
        labels.append(stem)
        summaries.append(
            {
                "source": source.name,
                "before_count": before,
                "after_count": len(caption_elements(record.get("caption"))),
                "dropped_count": len(policy.get("dropped", [])),
                "finish_reason": (record.get("runtime") or {}).get("finish_reason"),
            }
        )

    output_root.mkdir(parents=True, exist_ok=True)
    write_json(output_stage / "records.json", {"schema_version": "fms-caption-v1", "items": records})
    grid_path = output_root / "02-second-pass-grid.png"
    make_grid(previews, labels, grid_path)
    summary = {
        "result": "PASS",
        "stages_run": ["qwen32_llama"],
        "inference_rerun": False,
        "postprocessed_from": str(source_root),
        "stopped_before": "fusion",
        "items": summaries,
        "second_grid": str(grid_path),
    }
    write_json(output_root / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
