from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from records import artifact_dir, write_json  # noqa: E402


PUBLIC_NODES = {
    "FMSQwen32BLlamaFirstPass",
    "FMSUltralyticsPersonSupplement",
    "FMSQwen32BLlamaSecondPass",
    "FMSCaptionFusion",
    "FMSRapidOCRRefine",
    "FMSOCRRefine",
    "FMSSAM3ModelLoader",
    "FMSSAM3BBoxCorrect",
}
PREVIEW_NODES = {"8", "9", "10", "11", "12", "14"}


def request_json(url: str, payload: dict | None = None, timeout: int = 60) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Submit and verify the FMS VL reference workflow through Comfy's API.")
    parser.add_argument("--server", default="http://127.0.0.1:8189")
    parser.add_argument("--workflow", default=str(REPO_ROOT / "workflows" / "fms_vl_pipeline_api.json"))
    parser.add_argument("--image", required=True, help="Filename already present in the configured Comfy input directory")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args()

    out_dir = artifact_dir("_artifacts/comfy_api", args.run_name)
    object_info = {}
    for node_name in sorted(PUBLIC_NODES):
        object_info.update(request_json(f"{args.server}/object_info/{node_name}", timeout=120))
    missing = sorted(PUBLIC_NODES - set(object_info))
    if missing:
        raise RuntimeError(f"FMS public nodes not registered: {missing}")

    workflow = json.loads(Path(args.workflow).read_text(encoding="utf-8"))
    workflow["1"]["inputs"]["image"] = args.image
    for node in workflow.values():
        inputs = node.get("inputs") or {}
        if "run_name" in inputs:
            inputs["run_name"] = args.run_name
    write_json(out_dir / "submitted-workflow.json", workflow)

    try:
        accepted = request_json(f"{args.server}/prompt", {"prompt": workflow, "client_id": str(uuid.uuid4())}, timeout=120)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Comfy rejected the workflow with HTTP {exc.code}: {body}") from exc
    write_json(out_dir / "submission.json", accepted)
    if accepted.get("node_errors"):
        raise RuntimeError(f"Comfy rejected one or more workflow nodes: {accepted['node_errors']}")
    prompt_id = accepted.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"Comfy did not return a prompt_id: {accepted}")

    deadline = time.monotonic() + args.timeout
    entry = None
    while time.monotonic() < deadline:
        history = request_json(f"{args.server}/history/{prompt_id}", timeout=120)
        entry = history.get(prompt_id)
        if entry:
            messages = (entry.get("status") or {}).get("messages") or []
            errors = [message for message in messages if isinstance(message, list) and message and message[0] == "execution_error"]
            if errors:
                write_json(out_dir / "history.json", entry)
                raise RuntimeError(f"Comfy workflow execution failed: {errors[-1]}")
            if (entry.get("status") or {}).get("completed"):
                break
        time.sleep(2)
    if not entry or not (entry.get("status") or {}).get("completed"):
        raise TimeoutError(f"Comfy workflow did not complete within {args.timeout} seconds")

    outputs = entry.get("outputs") or {}
    missing_previews = sorted(node for node in PREVIEW_NODES if not (outputs.get(node) or {}).get("images"))
    if missing_previews:
        write_json(out_dir / "history.json", entry)
        raise RuntimeError(f"Comfy workflow completed without expected preview outputs: {missing_previews}")
    summary = {
        "result": "PASS",
        "prompt_id": prompt_id,
        "image": args.image,
        "registered_nodes": sorted(PUBLIC_NODES),
        "preview_nodes": sorted(PREVIEW_NODES),
        "preview_images": {node: outputs[node]["images"] for node in sorted(PREVIEW_NODES)},
    }
    write_json(out_dir / "history.json", entry)
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
