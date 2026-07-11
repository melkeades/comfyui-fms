from __future__ import annotations

import json
from pathlib import Path

import torch

import ocr
from nodes import NODE_CLASS_MAPPINGS
from fusion import FMSCaptionFusion
from llama32 import FMSQwen32BLlamaSecondPass
from ocr import FMSRapidOCRRefine
from qwen32_first import FMSQwen32BLlamaFirstPass
from sam import FMSSAM3BBoxCorrect
from ultralytics_person import FMSUltralyticsPersonSupplement


def test_public_node_registry():
    assert set(NODE_CLASS_MAPPINGS) == {
        "FMSQwen32BLlamaFirstPass",
        "FMSUltralyticsPersonSupplement",
        "FMSQwen32BLlamaSecondPass",
        "FMSCaptionFusion",
        "FMSRapidOCRRefine",
        "FMSOCRRefine",
        "FMSSAM3ModelLoader",
        "FMSSAM3BBoxCorrect",
    }


def test_interstage_json_contracts_are_comfy_sockets():
    cases = [
        (FMSUltralyticsPersonSupplement, ["first_pass_records_json"]),
        (FMSQwen32BLlamaSecondPass, ["first_pass_records_json"]),
        (FMSCaptionFusion, ["first_pass_records_json", "second_pass_records_json"]),
        (FMSRapidOCRRefine, ["fused_records_json"]),
        (FMSSAM3BBoxCorrect, ["ocr_records_json"]),
    ]
    for node_class, names in cases:
        required = node_class.INPUT_TYPES()["required"]
        for name in names:
            assert required[name] == ("STRING", {"forceInput": True})


def test_reference_workflow_inserts_person_supplement_without_rewiring_later_stages():
    workflow = json.loads((Path(__file__).resolve().parents[1] / "workflows" / "fms_vl_pipeline_api.json").read_text(encoding="utf-8"))
    assert workflow["13"]["class_type"] == "FMSUltralyticsPersonSupplement"
    assert workflow["13"]["inputs"]["first_pass_records_json"] == ["2", 0]
    assert workflow["3"]["inputs"]["first_pass_records_json"] == ["13", 0]
    assert workflow["4"]["inputs"]["first_pass_records_json"] == ["13", 0]
    assert workflow["5"]["inputs"]["fused_records_json"] == ["4", 0]
    assert workflow["5"]["class_type"] == "FMSOCRRefine"
    assert workflow["7"]["inputs"]["ocr_records_json"] == ["5", 0]


def test_first_pass_node_artifact_contract_with_fake_runtime():
    starts = []
    invoked_images = []

    class FakeServer:
        def __init__(self, artifact_dir):
            self.last_stats = {"elapsed_sec": 0.01, "completion_tokens": 20}

        def start(self, *args):
            starts.append(args)
            return None

        def invoke(self, *args):
            invoked_images.append(args[1])
            return '{"high_level_description":"object","style_description":{"aesthetics":"plain","lighting":"even","photo":"documentary","medium":"photograph","color_palette":["#FFFFFF"]},"compositional_deconstruction":{"background":"plain","elements":[{"type":"obj","bbox":[100,100,900,900],"desc":"single object"}]}}'

        def stop(self):
            return None

    node = FMSQwen32BLlamaFirstPass()
    node.server_factory = FakeServer
    records, raw, preview, output_dir = node.run(
        torch.zeros(1, 32, 48, 3), "fake-model.gguf", "fake-mmproj.gguf", "fake-server", "cpu",
        10240, 2048, -1, 4096, 8192, 3072, 0.0, 1.0, 1,
        "generic", "_artifacts/tests", "first-pass-contract-32b",
    )
    payload = json.loads(records)
    assert payload["schema_version"] == "fms-caption-v1"
    assert payload["items"][0]["status"] == "ok"
    assert starts[0][-1] is None
    assert [Path(path).name for path in invoked_images] == ["model-input.png"]
    assert payload["items"][0]["audit"]["preprocessing"]["model_input_size"] == [48, 32]
    assert preview.shape == (1, 32, 48, 3)
    assert output_dir.endswith("01-qwen32-llama")


def test_ultralytics_node_artifact_contract_with_fake_model(tmp_path):
    model_path = tmp_path / "yolo26x.pt"
    model_path.write_bytes(b"fake")

    class FakeModel:
        def predict(self, **kwargs):
            boxes = type("Boxes", (), {
                "xyxy": torch.tensor([[70.0, 5.0, 99.0, 75.0], [0.0, 0.0, 5.0, 50.0]]),
                "conf": torch.tensor([0.85, 0.45]),
                "cls": torch.tensor([0.0, 0.0]),
            })()
            return [type("Result", (), {"boxes": boxes})()]

    first_element = {"type": "obj", "bbox": [100, 100, 900, 600], "desc": "person", "element_id": "p1", "source_stage": "qwen32_llama_first"}
    payload = {
        "schema_version": "fms-caption-v1",
        "items": [{
            "index": 0,
            "stage": "qwen32_llama_first",
            "status": "ok",
            "route": "photo",
            "caption": {
                "high_level_description": "one person",
                "style_description": {"medium": "photograph"},
                "compositional_deconstruction": {"background": "plain", "elements": [first_element]},
            },
        }],
    }
    node = FMSUltralyticsPersonSupplement()
    node.model_factory = lambda _path: FakeModel()
    records_json, audit_json, preview, output_dir = node.run(
        torch.zeros(1, 100, 100, 3), json.dumps(payload), str(model_path), "cpu", 1536, 0.60,
        "_artifacts/tests", "ultralytics-contract",
    )
    result = json.loads(records_json)["items"][0]
    elements = result["caption"]["compositional_deconstruction"]["elements"]
    audit = json.loads(audit_json)["items"][0]
    assert elements[0] == first_element
    assert elements[1]["source_stage"] == "ultralytics_person" and elements[1]["desc"] == "person"
    assert [item["action"] for item in audit["decisions"]] == ["added", "rejected_small_low_confidence"]
    assert preview.shape == (1, 100, 100, 3)
    assert output_dir.endswith("01b-ultralytics-person")
    assert Path(output_dir, "0000", "overlay.png").is_file()


def test_supplemented_records_flow_through_second_pass_and_fusion():
    first = {
        "schema_version": "fms-caption-v1",
        "index": 0,
        "stage": "qwen32_llama_first_supplemented",
        "status": "ok",
        "route": "photo",
        "caption": {
            "high_level_description": "two people",
            "style_description": {"medium": "photograph"},
            "compositional_deconstruction": {
                "background": "plain",
                "elements": [
                    {"type": "obj", "bbox": [100, 100, 900, 550], "desc": "person", "element_id": "p1", "source_stage": "qwen32_llama_first"},
                    {"type": "obj", "bbox": [100, 650, 900, 950], "desc": "person", "element_id": "u1-0000-000", "source_stage": "ultralytics_person"},
                ],
            },
        },
    }

    class FakeServer:
        def __init__(self, _artifact_dir):
            self.last_stats = {"elapsed_sec": 0.01}

        def start(self, *args):
            return None

        def invoke(self, *args):
            return '{"elements":[{"bbox":[700,300,850,500],"desc":"microphone"}]}'

        def stop(self):
            return None

    images = torch.zeros(1, 100, 100, 3)
    second_node = FMSQwen32BLlamaSecondPass()
    second_node.server_factory = FakeServer
    second_json, _raw, _preview, _out = second_node.run(
        images, json.dumps({"items": [first]}), "model", "mmproj", "server", "cpu",
        10240, 2048, -1, 4096, 8192, 3072, 0.0, 1.1, 1,
        "_artifacts/tests", "supplement-integration",
    )
    fusion_json, _audit, _preview, _out = FMSCaptionFusion().run(
        images, json.dumps({"items": [first]}), second_json,
        "_artifacts/tests", "supplement-integration",
    )
    elements = json.loads(fusion_json)["items"][0]["caption"]["compositional_deconstruction"]["elements"]
    assert next(item for item in elements if item["element_id"] == "u1-0000-000")["source_stage"] == "ultralytics_person"
    assert any(item.get("desc") == "microphone" for item in elements)


def test_design_ocr_node_uses_v6_profile_and_preserves_objects(monkeypatch):
    class FakeDesignEngine:
        def run(self, _image, artifact_dir):
            artifact_dir.mkdir(parents=True, exist_ok=True)
            (artifact_dir / "accepted-text-mask.png").write_bytes(b"mask")
            return [
                {
                    "text": "IDENTITY",
                    "score": 0.99,
                    "bbox_px": {"x": 10.0, "y": 10.0, "width": 70.0, "height": 20.0},
                    "bbox": [100, 100, 300, 800],
                    "source": "ppocrv6-medium-multiscale",
                    "scale": 1600,
                    "geometry": {"status": "refined", "foreground_coverage": 1.0},
                }
            ], {"model": "PP-OCRv6-medium", "rapidocr_version": "3.9.1", "scales": [1600, 3200]}

    monkeypatch.setattr(ocr, "resolve_provider", lambda *_args: "CPUExecutionProvider")
    ocr._ENGINE_CACHE.clear()
    ocr._ENGINE_CACHE[("design", "CPUExecutionProvider", 0)] = FakeDesignEngine()
    original_object = {"type": "obj", "bbox": [0, 0, 1000, 1000], "desc": "poster", "element_id": "obj-1"}
    payload = {
        "schema_version": "fms-caption-v1",
        "items": [{
            "index": 0,
            "route": "design",
            "caption": {
                "high_level_description": "poster",
                "style_description": {"medium": "graphic_design"},
                "compositional_deconstruction": {"background": "black", "elements": [original_object]},
            },
        }],
    }
    records_json, audit_json, preview, output_dir = FMSRapidOCRRefine().run(
        torch.zeros(1, 100, 100, 3), json.dumps(payload), "onnx-cpu", "CUDAExecutionProvider", 0, 0.55,
        "_artifacts/tests", "design-ocr-v6-contract",
    )
    record = json.loads(records_json)["items"][0]
    elements = record["caption"]["compositional_deconstruction"]["elements"]
    audit = json.loads(audit_json)["items"][0]
    assert elements[0] == original_object
    assert elements[1]["text"] == "IDENTITY" and elements[1]["source_stage"] == "ocr"
    assert audit["profile"]["model"] == "PP-OCRv6-medium"
    assert audit["profile"]["scales"] == [1600, 3200]
    assert preview.shape == (1, 100, 100, 3)
    assert Path(output_dir, "0000", "record.json").is_file()
    ocr._ENGINE_CACHE.clear()


def test_sam_node_keeps_wiring_and_uses_visual_box_prompts():
    class FakeRuntime:
        def segment_boxes(self, bundle, image, boxes, threshold, refine_iterations):
            assert boxes == [{"x": 20.0, "y": 20.0, "width": 50.0, "height": 60.0}]
            mask = torch.zeros(100, 100)
            mask[15:80, 15:70] = 1
            return [{
                "candidate_index": 0,
                "concept": "visual box prompt",
                "score": 1.0,
                "detector_bbox": boxes[0],
                "mask_bbox": {"x": 15.0, "y": 15.0, "width": 55.0, "height": 65.0},
                "bbox": {"x": 15.0, "y": 15.0, "width": 55.0, "height": 65.0},
                "mask": mask,
            }]

    payload = {
        "schema_version": "fms-caption-v1",
        "stage": "ocr",
        "items": [{
            "index": 0,
            "route": "photo",
            "caption": {
                "high_level_description": "A chair.",
                "style_description": {"medium": "photograph"},
                "compositional_deconstruction": {
                    "background": "plain",
                    "elements": [{"type": "obj", "bbox": [200, 200, 800, 700], "desc": "wooden chair", "element_id": "p1"}],
                },
            },
        }],
    }
    node = FMSSAM3BBoxCorrect()
    node.runtime = FakeRuntime()
    final_json, _clean, audit_json, preview, _out = node.run(
        torch.zeros(1, 100, 100, 3), json.dumps(payload), object(), 0.35, 1, 4, 20,
        "_artifacts/tests", "sam-concept-contract",
    )
    final = json.loads(final_json)["items"][0]
    audit = json.loads(audit_json)["items"][0]
    assert final["caption"]["compositional_deconstruction"]["elements"][0]["bbox"] == [150, 150, 800, 700]
    assert audit["accepted_count"] == 1
    assert audit["mode"] == "visual-box-prompt-refinement"
    assert audit["discovery_prompt_count"] == 0
    assert preview.shape == (1, 100, 100, 3)


def test_ui_workflow_preserves_first_pass_batch_and_vision_token_order():
    workflow = json.loads((Path(__file__).parents[1] / "workflows" / "fms_vl_pipeline_ui.json").read_text(encoding="utf-8"))
    node = next(item for item in workflow["nodes"] if item["type"] == "FMSQwen32BLlamaFirstPass")
    # model, mmproj, server, device, then ctx/n_batch/gpu_layers/image_tokens/mtmd
    assert node["widgets_values"][4:9] == [10240, 2048, -1, 4096, 8192]
