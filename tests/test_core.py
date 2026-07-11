from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
import numpy as np

import llama32
from craft_title import is_large_title, merge_same_line_title_fragments, outward_pixel_box_to_yxyx, select_craft_title_box
from design_ocr import merge_multiscale_detections
from fusion import element_category, fuse_records
from llama32 import LlamaServer, compact_first_record, enforce_design_structure_policy
from ocr import extract_detections, line_box_to_yxyx, refine_caption
from prompts import DEFAULT_ADDITIONAL_INSTRUCTIONS, first_prompt, second_prompt, second_prompt_family
from records import (
    box_overlap,
    caption_elements,
    clean_caption,
    enforce_first_pass_policy,
    normalize_caption,
    parse_model_json,
    pixel_box_to_yxyx,
    resize_max_area,
    xyxy_to_yxyx,
    yxyx_to_pixel_box,
    yxyx_to_xyxy,
)
from sam import (
    associate_candidates,
    candidate_acceptable,
    detection_concept,
    expanded_search_box,
    mask_to_box,
    peer_candidates_collapse_topology,
    recovery_candidate_acceptable,
    target_policy,
)
from ultralytics_person import normalize_detections, predict_person_detections, supplement_record


def caption(elements, medium="photograph"):
    style = {"aesthetics": "plain", "lighting": "even", "photo": "documentary", "medium": medium, "color_palette": ["#fff"]}
    if medium != "photograph":
        style.pop("photo")
        style["art_style"] = "flat graphic design"
    return {
        "high_level_description": "Visible scene.",
        "style_description": style,
        "compositional_deconstruction": {"background": "plain", "elements": elements},
    }


def test_bbox_round_trip_and_clamp():
    assert xyxy_to_yxyx([100, 200, 800, 900]) == [200, 100, 900, 800]
    assert yxyx_to_xyxy([200, 100, 900, 800]) == [100, 200, 800, 900]
    assert xyxy_to_yxyx([-2, 50, 1002, 900]) == [50, 0, 900, 1000]
    assert xyxy_to_yxyx([10, 10, 10, 20]) is None
    pixel = yxyx_to_pixel_box([250, 100, 750, 900], 200, 100)
    assert pixel == {"x": 20.0, "y": 25.0, "width": 160.0, "height": 50.0}
    assert pixel_box_to_yxyx(pixel, 200, 100) == [250, 100, 750, 900]


def test_ultralytics_detection_normalization_and_additive_merge():
    result = SimpleNamespace(boxes=SimpleNamespace(
        xyxy=torch.tensor([[70.0, 5.0, 99.0, 75.0], [0.0, 0.0, 5.0, 50.0]]),
        conf=torch.tensor([0.85, 0.45]),
        cls=torch.tensor([0.0, 0.0]),
    ))
    detections = normalize_detections(result, 100, 100, "yolo26x.pt")
    assert detections[0]["bbox"] == [50, 700, 750, 990]
    assert detections[0]["confidence"] == 0.85

    original_element = {"type": "obj", "bbox": [100, 100, 900, 600], "desc": "person", "element_id": "p1", "source_stage": "qwen32_llama_first"}
    record = {
        "index": 0,
        "stage": "qwen32_llama_first",
        "status": "ok",
        "route": "photo",
        "caption": caption([original_element]),
    }
    supplemented, audit = supplement_record(record, detections, 0, 0.60)
    elements = caption_elements(supplemented["caption"])
    assert elements[0] == original_element
    assert len(elements) == 2 and elements[1]["source_stage"] == "ultralytics_person"
    assert [item["action"] for item in audit["decisions"]] == ["added", "rejected_small_low_confidence"]


def test_ultralytics_tensor_input_is_converted_from_rgb_to_bgr():
    captured = {}

    class FakeModel:
        def predict(self, **kwargs):
            captured.update(kwargs)
            return [SimpleNamespace(boxes=None)]

    image = torch.zeros(1, 2, 2, 3)
    image[..., 0] = 1.0
    assert predict_person_detections(FakeModel(), image, "model.pt", "cpu") == []
    assert captured["source"][0, 0].tolist() == [0, 0, 255]
    assert captured["end2end"] is False
    assert captured["conf"] == 0.45
    assert captured["iou"] == 0.70
    assert captured["imgsz"] == 1280


def test_ultralytics_matches_existing_people_preserves_groups_and_skips_designs():
    contained = [
        {"bbox": [200, 150, 800, 450], "bbox_px": [15, 20, 45, 80], "confidence": 0.95},
        {"bbox": [200, 550, 800, 850], "bbox_px": [55, 20, 85, 80], "confidence": 0.92},
    ]
    group = {
        "index": 0,
        "stage": "qwen32_llama_first",
        "status": "ok",
        "route": "photo",
        "caption": caption([{"type": "obj", "bbox": [100, 100, 900, 900], "desc": "a couple standing together", "element_id": "p1"}]),
    }
    supplemented, audit = supplement_record(group, contained, 0, 0.60)
    assert len(caption_elements(supplemented["caption"])) == 1
    assert [item["action"] for item in audit["decisions"]] == ["matched_existing", "matched_existing"]
    assert all(item["group_anchor"] for item in audit["decisions"])

    design = copy = {
        "index": 1,
        "stage": "qwen32_llama_first",
        "status": "ok",
        "route": "design",
        "caption": caption([], medium="graphic_design"),
    }
    skipped, skipped_audit = supplement_record(design, contained, 1, 0.60)
    assert skipped == copy and skipped_audit["status"] == "skipped_route"


def test_ultralytics_requires_stronger_confidence_for_ambiguous_overlap():
    record = {
        "index": 0,
        "stage": "qwen32_llama_first",
        "status": "ok",
        "route": "photo",
        "caption": caption([{"type": "obj", "bbox": [100, 0, 980, 700], "desc": "person", "element_id": "p1"}]),
    }
    ambiguous = {"bbox": [0, 300, 500, 750], "bbox_px": [30, 0, 75, 50], "confidence": 0.79}
    low_result, low_audit = supplement_record(record, [ambiguous], 0, 0.60)
    assert len(caption_elements(low_result["caption"])) == 1
    assert low_audit["decisions"][0]["action"] == "audit_only"
    assert low_audit["decisions"][0]["required_confidence"] == 0.80

    ambiguous["confidence"] = 0.85
    high_result, high_audit = supplement_record(record, [ambiguous], 0, 0.60)
    assert len(caption_elements(high_result["caption"])) == 2
    assert high_audit["decisions"][0]["action"] == "added"


def test_ultralytics_suppresses_same_person_crop_and_small_weak_candidate():
    record = {
        "index": 0,
        "stage": "qwen32_llama_first",
        "status": "ok",
        "route": "photo",
        "caption": caption([{"type": "obj", "bbox": [90, 2, 998, 935], "desc": "person", "element_id": "p1"}]),
    }
    same_person_crop = {"bbox": [1, 281, 565, 983], "bbox_px": [281, 1, 983, 565], "confidence": 0.92}
    result, audit = supplement_record(record, [same_person_crop], 0, 0.60)
    assert len(caption_elements(result["caption"])) == 1
    assert audit["decisions"][0]["action"] == "suppressed_same_person_extent"

    small_record = {
        **record,
        "caption": caption([{"type": "obj", "bbox": [280, 339, 915, 788], "desc": "person", "element_id": "p1"}]),
    }
    distant_small = {"bbox": [906, 525, 1000, 783], "bbox_px": [525, 906, 783, 1000], "confidence": 0.74}
    result, audit = supplement_record(small_record, [distant_small], 0, 0.60)
    assert len(caption_elements(result["caption"])) == 1
    assert audit["decisions"][0]["action"] == "rejected_small_low_confidence"


def test_ultralytics_high_overlap_matches_qwen_object_even_when_category_is_not_person():
    qwen_element = {
        "type": "obj",
        "bbox": [0, 648, 300, 745],
        "desc": "dark clothing region",
        "element_id": "p1",
        "source_stage": "qwen32_llama_first",
    }
    record = {
        "index": 0,
        "stage": "qwen32_llama_first",
        "status": "ok",
        "route": "photo",
        "caption": caption([qwen_element]),
    }
    detection = {"bbox": [1, 641, 296, 746], "bbox_px": [410, 0, 477, 126], "confidence": 0.72}
    supplemented, audit = supplement_record(record, [detection], 0, 0.60)
    assert caption_elements(supplemented["caption"]) == [qwen_element]
    decision = audit["decisions"][0]
    assert decision["action"] == "matched_cross_category"
    assert decision["qwen_category"] == "clothing/accessory"
    assert decision["metrics"]["iou"] > 0.90


def test_strict_fenced_and_truncated_json_parsing():
    raw = '```json\n{"elements":[{"type":"obj","bbox":[1,2,3,4],"desc":"x"}]}\n```'
    value, salvaged = parse_model_json(raw)
    assert value["elements"][0]["desc"] == "x" and not salvaged
    truncated = '{"compositional_deconstruction":{"elements":[{"type":"obj","bbox":[1,2,30,40],"desc":"kept"},{"type":"obj","bbox":'
    value, salvaged = parse_model_json(truncated)
    assert salvaged
    assert value["compositional_deconstruction"]["elements"][0]["desc"] == "kept"


def test_normalize_raw_xyxy_once():
    normalized = normalize_caption(caption([{"type": "obj", "bbox": [100, 200, 800, 900], "desc": "person"}]), "xyxy")
    assert caption_elements(normalized)[0]["bbox"] == [200, 100, 900, 800]


def test_first_pass_area_resize_matches_bf16_geometry_without_upscaling():
    resized = resize_max_area(Image.new("RGB", (1333, 1000)), 512)
    assert resized.size == (591, 443)
    small = Image.new("RGB", (320, 200))
    assert resize_max_area(small, 512) is small


def test_qwen_native_grounding_fields_normalize_to_canonical_caption():
    raw = caption([{"bbox_2d": [100, 200, 800, 900], "label": "chair", "description": "red wooden chair"}])
    normalized = normalize_caption(raw, "xyxy")
    assert caption_elements(normalized)[0] == {"type": "obj", "bbox": [200, 100, 900, 800], "desc": "red wooden chair"}


def test_first_prompt_uses_canonical_ai_toolkit_caption_contract():
    prompt = first_prompt(1333, 1000, DEFAULT_ADDITIONAL_INSTRUCTIONS)
    assert "compositional_deconstruction" in prompt
    assert '"type":"obj"' in prompt
    assert "[SYSTEM]" in prompt and "[USER]" in prompt
    assert "instance_inventory" not in prompt and "bbox_2d" not in prompt
    assert "emit the whole visible carrier as one" in prompt
    assert "physical or depicted instance" not in prompt


def test_llama_invoke_uses_image_first_sampler_and_finish_reason(tmp_path, monkeypatch):
    image_path = tmp_path / "input.png"
    Image.new("RGB", (4, 3), "white").save(image_path)
    captured = {}

    def fake_http(method, url, payload=None, timeout=30):
        captured.update(payload or {})
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4},
        }

    monkeypatch.setattr(llama32, "_http_json", fake_http)
    server = LlamaServer(Path(tmp_path) / "logs")
    server.url = "http://127.0.0.1:1"
    server.invoke("prompt", image_path, 8192, 0.6, 1234, 1.0, 0.95, 20, 0.0)
    content = captured["messages"][1]["content"]
    assert content[0]["type"] == "image_url" and content[1] == {"type": "text", "text": "prompt"}
    assert (captured["temperature"], captured["top_p"], captured["top_k"]) == (0.6, 0.95, 20)
    assert captured["presence_penalty"] == 0.0
    assert server.last_stats["finish_reason"] == "stop"


def test_first_pass_policy_defers_text_and_decorative_fragments():
    value = caption([
        {"type": "text", "bbox": [10, 20, 30, 40], "text": "TITLE", "desc": "title"},
        {"type": "obj", "bbox": [500, 0, 510, 1000], "desc": "thin horizontal separator line"},
        {"type": "obj", "bbox": [0, 0, 1000, 1000], "desc": "pink patterned wallpaper"},
        {"type": "obj", "bbox": [100, 200, 800, 900], "desc": "poster containing several people"},
    ], medium="graphic_design")
    cleaned, audit = enforce_first_pass_policy(value)
    assert [item["desc"] for item in caption_elements(cleaned)] == ["poster containing several people"]
    assert audit["kept"] == 1
    assert len(audit["dropped"]) == 3

    document = caption([{"type": "obj", "bbox": [0, 54, 999, 999], "desc": "a printed document on lined paper"}])
    document_cleaned, document_audit = enforce_first_pass_policy(document)
    assert len(caption_elements(document_cleaned)) == 1
    assert document_audit["dropped"] == []


def test_second_pass_prompt_routes_scene_media_without_fixture_rules():
    context = '{"route":"photo","medium":"photograph","elements":[]}'
    assert second_prompt_family("photo", "photograph") == "photo_scene"
    assert second_prompt_family("design", "illustration") == "photo_scene"
    assert second_prompt_family("design", "graphic_design") == "design"
    photo_prompt = second_prompt(context, "photo", "photograph")
    design_prompt = second_prompt(context, "design", "graphic_design")
    assert "independent spatial inventory" in photo_prompt
    assert "This is not the OCR pass" in photo_prompt
    assert "design-layout grounding\ninventory" in design_prompt
    assert "button, call-to-action" in design_prompt
    assert "card, panel, tile" in design_prompt
    assert "Do not output free-floating text" in design_prompt
    assert '"type":"text"' not in design_prompt
    assert '"type":"obj"' not in design_prompt
    assert "glyphs alone are never evidence" in design_prompt
    assert '"category":"button"' in design_prompt
    assert '"description":"yellow rounded call-to-action button"' in design_prompt
    assert "background_region" in design_prompt
    assert "Always ground the outermost visible canvas" in design_prompt
    assert "bare text navigation link is not a component" in design_prompt
    assert "A child" in design_prompt and "is NOT covered" in design_prompt
    assert "categories outside" in design_prompt


def test_design_structure_policy_deduplicates_and_rejects_uncontrolled_labels():
    parsed = normalize_caption({"elements": [
        {"bbox": [1, 2, 30, 40], "label": "card"},
        {"bbox": [1, 2, 30, 40], "label": "card"},
        {"bbox": [5, 6, 20, 25], "label": "text_block"},
        {"bbox": [50, 60, 80, 90], "label": "button"},
    ]}, "xyxy")
    cleaned, audit = enforce_design_structure_policy(parsed)
    assert [item["desc"] for item in caption_elements(cleaned)] == ["card", "button"]
    assert audit["kept"] == 2
    assert {item["reason"] for item in audit["dropped"]} == {
        "exact duplicate label and bbox",
        "label outside controlled design vocabulary",
    }


def test_design_second_pass_preserves_category_and_rich_description():
    parsed = normalize_caption({"elements": [
        {"bbox": [10, 20, 100, 200], "category": "food", "description": "glossy red tomato with green stem"},
        {"bbox": [0, 0, 1000, 1000], "category": "background_region", "description": "solid red canvas background"},
    ]}, "xyxy")
    cleaned, audit = enforce_design_structure_policy(parsed)
    elements = caption_elements(cleaned)
    assert [item["design_category"] for item in elements] == ["food", "background_region"]
    assert [item["desc"] for item in elements] == ["glossy red tomato with green stem", "solid red canvas background"]
    assert audit["kept"] == 2 and audit["dropped"] == []


def test_compact_design_context_does_not_treat_parent_child_mentions_as_coverage():
    record = {
        "status": "ok",
        "route": "design",
        "caption": caption([
            {"type": "obj", "bbox": [10, 20, 900, 950], "desc": "A website panel featuring a red tomato, white card, and yellow folder icon."},
            {"type": "obj", "bbox": [100, 200, 300, 400], "desc": "A white bowl containing sliced fruit."},
        ], medium="graphic_design"),
    }
    context = compact_first_record(record)
    assert context["elements"][0]["subject"] == "A website panel"
    assert context["elements"][1]["subject"] == "A white bowl"
    assert all("desc" not in item for item in context["elements"])
    assert "tomato" not in json.dumps(context).casefold()


def test_fusion_preserves_first_pass_anchor_and_adds_detail():
    first_caption = normalize_caption(caption([{"type": "obj", "bbox": [100, 100, 900, 900], "desc": "person in red"}]), "xyxy")
    first_caption["compositional_deconstruction"]["elements"][0].update(element_id="p1", source_stage="qwen32_llama_first")
    second_caption = normalize_caption({"elements": [
        {"type": "obj", "bbox": [110, 110, 890, 890], "desc": "person"},
        {"type": "obj", "bbox": [300, 300, 450, 450], "desc": "glove"},
    ]}, "xyxy")
    for index, item in enumerate(caption_elements(second_caption)):
        item.update(element_id=f"p2-{index}", source_stage="qwen32_llama")
    record, audit = fuse_records({"status": "ok", "caption": first_caption, "route": "photo"}, {"status": "ok", "caption": second_caption}, 0)
    elements = caption_elements(record["caption"])
    assert elements[0]["bbox"] == [100, 100, 900, 900]
    assert len(elements) == 2
    assert elements[1]["owner_id"] == "p1"
    assert len(audit["rejected_second_pass"]) == 1


def test_fusion_keeps_large_but_semantically_nested_photo_detail():
    first_caption = normalize_caption(caption([{"type": "obj", "bbox": [100, 100, 900, 900], "desc": "person"}]), "xyxy")
    first_caption["compositional_deconstruction"]["elements"][0].update(element_id="p1", source_stage="qwen32_llama_first")
    second_caption = normalize_caption({"elements": [
        {"bbox": [200, 200, 400, 800], "desc": "visible arm and hand reaching downward"},
    ]}, "xyxy")
    second_caption["compositional_deconstruction"]["elements"][0].update(element_id="p2", source_stage="qwen32_llama")
    record, audit = fuse_records({"status": "ok", "caption": first_caption, "route": "photo"}, {"status": "ok", "caption": second_caption}, 0)
    assert len(caption_elements(record["caption"])) == 2
    assert len(audit["accepted_second_pass"]) == 1
    assert audit["rejected_second_pass"] == []


def test_fusion_category_prefers_specific_part_and_recognizes_children():
    assert element_category({"type": "obj", "desc": "blurred face of foreground person"}) == "face/head"
    assert element_category({"type": "obj", "desc": "person's head with curly hair"}) == "face/head"
    assert element_category({"type": "obj", "desc": "arm and hand of a child"}) == "arm/hand"
    assert element_category({"type": "obj", "desc": "child wearing plain clothes"}) == "person"
    assert element_category({"type": "obj", "desc": "person wearing white, holding microphone"}) == "person"
    assert element_category({"type": "obj", "desc": "man with short dark hair and a goatee"}) == "person"
    for description in (
        "bride wearing white",
        "groom in a suit",
        "a couple posing",
        "family portrait",
        "group of people",
        "Older man wearing a blue polo shirt",
        "blurred foreground person in dark clothing",
        "partially visible woman behind another person",
        "silhouette of a person in motion, wearing dark clothing",
    ):
        assert element_category({"type": "obj", "desc": description}) == "person"


def test_fusion_uses_second_pass_only_when_first_invalid():
    second = normalize_caption({"elements": [{"type": "obj", "bbox": [1, 2, 30, 40], "desc": "product"}]}, "xyxy")
    record, audit = fuse_records({"status": "parse_error", "caption": None}, {"status": "ok", "caption": second, "route": "design"}, 0)
    assert audit["strategy"] == "qwen32_fallback"
    assert len(caption_elements(record["caption"])) == 1


def test_rapidocr_output_object_shape_and_object_immutability():
    raw = SimpleNamespace(
        boxes=np_array([[[10, 10], [80, 10], [80, 30], [10, 30]]]),
        txts=["HELLO"],
        scores=[0.99],
    )
    detections = extract_detections(raw, 100, 50)
    assert detections[0]["text"] == "HELLO"
    base = caption([
        {"type": "obj", "bbox": [100, 100, 900, 900], "desc": "product"},
        {"type": "text", "bbox": [180, 80, 620, 850], "text": "HELO", "desc": "word"},
    ])
    before = json.dumps(caption_elements(base)[0], sort_keys=True)
    refined, audit = refine_caption(base, detections, 100, 50, "design", 0.55)
    assert json.dumps(caption_elements(refined)[0], sort_keys=True) == before
    assert any(item.get("text") == "HELLO" for item in caption_elements(refined))
    assert audit["provider_detection_count"] == 1


def test_rapidocr_new_text_gate_is_route_independent():
    raw = SimpleNamespace(
        boxes=np_array([[[10, 10], [80, 10], [80, 30], [10, 30]]]),
        txts=["VISIBLE"],
        scores=[0.75],
    )
    detections = extract_detections(raw, 100, 50)
    photo, photo_audit = refine_caption(caption([]), detections, 100, 50, "photo", 0.55)
    design, design_audit = refine_caption(caption([]), detections, 100, 50, "design", 0.55)
    assert [item.get("text") for item in caption_elements(photo)] == ["VISIBLE"]
    assert [item.get("text") for item in caption_elements(design)] == ["VISIBLE"]
    assert photo_audit["new_text_threshold"] == design_audit["new_text_threshold"] == 0.72
    assert photo_audit["route_independent"] is True


def _ocr_candidate(text, scale, box, score=0.9):
    return {
        "text": text,
        "scale": scale,
        "score": score,
        "bbox_px": {"x": box[0], "y": box[1], "width": box[2], "height": box[3]},
    }


def test_ppocrv6_multiscale_mapping_and_duplicate_merge_prefers_complete_text():
    candidates = [
        _ocr_candidate("DENTITY", 3200, (52, 20, 140, 40), 0.97),
        _ocr_candidate("IDENTITY", 1600, (40, 19, 155, 42), 0.91),
        _ocr_candidate("D", 3200, (55, 22, 18, 35), 0.99),
    ]
    merged, decisions = merge_multiscale_detections(candidates)
    assert [item["text"] for item in merged] == ["IDENTITY"]
    assert merged[0]["scale"] == 1600
    assert any(item["candidate_count"] == 2 for item in decisions if item["status"] == "selected")
    assert any(item["status"] == "rejected-contained-fragment" for item in decisions)


def test_ppocrv6_rejects_words_nested_inside_complete_same_line_detection():
    candidates = [
        _ocr_candidate("Shop", 1600, (100, 100, 180, 80), 0.999),
        _ocr_candidate("Smart,", 1600, (290, 100, 230, 80), 0.999),
        _ocr_candidate("Shop Smart,", 640, (95, 95, 430, 90), 0.998),
    ]
    merged, decisions = merge_multiscale_detections(candidates)
    assert [item["text"] for item in merged] == ["Shop Smart,"]
    assert sum(item["status"] == "rejected-contained-line-fragment" for item in decisions) == 2


def test_ppocrv6_rejects_low_confidence_coarse_transcription_of_same_region():
    candidates = [
        _ocr_candidate("Curlace", 640, (100, 100, 160, 70), 0.84),
        _ocr_candidate("Contact", 3200, (108, 108, 150, 50), 0.999),
    ]
    merged, decisions = merge_multiscale_detections(candidates)
    assert [item["text"] for item in merged] == ["Contact"]
    assert any(item["status"] == "rejected-overlapping-alternative" for item in decisions)


def test_craft_supported_caption_title_recovery_adds_text_without_mutating_object():
    base = caption([
        {
            "type": "obj",
            "bbox": [200, 80, 460, 920],
            "desc": 'Large, faint text reading "GENERIC TITLE" behind a foreground figure.',
            "element_id": "title-object",
        }
    ])
    before = json.dumps(caption_elements(base)[0], sort_keys=True)
    profile = {
        "title_geometry": {
            "detections": [
                {
                    "craft_id": "craft-support",
                    "confidence": 0.94,
                    "bbox_px": {"x": 330.0, "y": 220.0, "width": 180.0, "height": 180.0},
                }
            ]
        }
    }
    refined, audit = refine_caption(base, [], 1000, 1000, "design", 0.55, profile)
    elements = caption_elements(refined)
    assert json.dumps(elements[0], sort_keys=True) == before
    assert elements[1]["type"] == "text"
    assert elements[1]["text"] == "GENERIC TITLE"
    assert audit["caption_title_recoveries"][0]["status"] == "recovered"


def test_craft_title_eligibility_is_relative_and_does_not_use_expected_words():
    large = _ocr_candidate("ANY GENERIC TITLE", 1600, (200, 300, 900, 180), 0.95)
    small = _ocr_candidate("IDENTITY", 1600, (200, 300, 900, 60), 0.95)
    assert is_large_title(large, 3200, 2400)[0] is True
    assert is_large_title(small, 3200, 2400)[0] is False


def test_craft_title_threshold_includes_coherent_medium_large_headline():
    item = _ocr_candidate("GENERIC HEADLINE", 1600, (400, 300, 700, 121), 0.95)
    assert is_large_title(item, 3200, 2400)[0] is True


def test_craft_title_accepts_complete_aligned_model_proposal():
    item = _ocr_candidate("ANY GENERIC TITLE", 1600, (200, 300, 1000, 240), 0.98)
    craft = [{
        "craft_id": "craft-0001",
        "confidence": 0.96,
        "bbox_px": {"x": 250.0, "y": 330.0, "width": 900.0, "height": 175.0},
    }]
    proposal, decision = select_craft_title_box(item, craft, 3200, 2400)
    assert proposal == craft[0]["bbox_px"]
    assert decision["status"] == "refined"
    assert all(decision["gates"].values())


def test_craft_title_rejects_proposal_that_clips_recognition_endpoint():
    item = _ocr_candidate("ANY GENERIC TITLE", 1600, (200, 300, 1000, 240), 0.98)
    item["word_boxes"] = [
        ["ANY", 0.99, [[230, 330], [400, 330], [400, 500], [230, 500]]],
        ["TITLE", 0.99, [[900, 330], [1170, 330], [1170, 500], [900, 500]]],
    ]
    craft = [{
        "craft_id": "craft-0001",
        "confidence": 0.96,
        "bbox_px": {"x": 300.0, "y": 330.0, "width": 720.0, "height": 175.0},
    }]
    proposal, decision = select_craft_title_box(item, craft, 3200, 2400)
    assert proposal is None
    assert decision["status"] == "kept-original"
    assert decision["gates"]["recognition_endpoints_covered"] is False


def test_craft_canonical_quantization_never_contracts_model_box():
    box = {"x": 2055.853, "y": 1484.245, "width": 895.249, "height": 277.781}
    canonical = outward_pixel_box_to_yxyx(box, 3200, 2400)
    restored = {
        "x1": canonical[1] / 1000 * 3200,
        "y1": canonical[0] / 1000 * 2400,
        "x2": canonical[3] / 1000 * 3200,
        "y2": canonical[2] / 1000 * 2400,
    }
    assert restored["x1"] <= box["x"]
    assert restored["y1"] <= box["y"]
    assert restored["x2"] >= box["x"] + box["width"]
    assert restored["y2"] >= box["y"] + box["height"]


def test_ocr_line_preserves_outward_craft_quantization():
    box = {"x": 2055.853, "y": 1484.245, "width": 895.249, "height": 277.781}
    line = {
        "bbox_px": box,
        "parts": [{"geometry": {"status": "craft-title-refined"}}],
    }
    assert line_box_to_yxyx(line, 3200, 2400) == outward_pixel_box_to_yxyx(box, 3200, 2400)


def test_craft_merges_same_baseline_fragments_as_geometry_only():
    items = [
        _ocr_candidate("YOUR", 1600, (250, 530, 1320, 493), 0.99),
        _ocr_candidate("_OW", 1600, (1974, 541, 988, 462), 0.81),
    ]
    craft = [{
        "craft_id": "craft-title",
        "confidence": 0.98,
        "bbox_px": {"x": 313.0, "y": 599.0, "width": 2555.0, "height": 370.0},
        "polygon": [[313, 599], [2868, 599], [2868, 969], [313, 969]],
    }]
    merged, decisions = merge_same_line_title_fragments(items, craft, 3200, 2400)
    assert len(merged) == 1
    assert merged[0]["geometry"]["geometry_only"] is True
    assert merged[0]["bbox_px"] == craft[0]["bbox_px"]
    assert decisions[0]["status"] == "refined"


def test_craft_does_not_merge_distinct_vertical_title_lines():
    items = [
        _ocr_candidate("ORGANIC", 1600, (962, 505, 1192, 367), 0.99),
        _ocr_candidate("FOOD", 1600, (958, 740, 728, 328), 0.99),
    ]
    craft = [{
        "craft_id": "craft-multiline",
        "confidence": 0.98,
        "bbox_px": {"x": 997.0, "y": 547.0, "width": 1003.0, "height": 480.0},
        "polygon": [[997, 547], [2000, 547], [2000, 1027], [997, 1027]],
    }]
    merged, _decisions = merge_same_line_title_fragments(items, craft, 3200, 2400)
    assert len(merged) == 2


def test_ocr_geometry_only_title_preserves_existing_caption_text():
    caption = {
        "compositional_deconstruction": {
            "elements": [{"type": "text", "text": "YOUR FLOW", "bbox": [220, 70, 430, 930], "element_id": "title"}]
        }
    }
    detections = [{
        "text": "YOUR _OW",
        "score": 0.81,
        "bbox_px": {"x": 313.0, "y": 599.0, "width": 2555.0, "height": 370.0},
        "geometry": {"status": "craft-title-refined", "geometry_only": True},
    }]
    refined, audit = refine_caption(caption, detections, 3200, 2400, "design", 0.55)
    element = refined["compositional_deconstruction"]["elements"][0]
    assert element["text"] == "YOUR FLOW"
    assert audit["updates"][0]["geometry_only"] is True
    assert not audit["additions"]


def np_array(value):
    import numpy as np
    return np.asarray(value, dtype=np.float32)


def test_mask_to_box_and_sam_normal_gate():
    mask = torch.zeros(40, 50)
    mask[10:30, 12:42] = 1
    assert mask_to_box(mask) == {"x": 12.0, "y": 10.0, "width": 30.0, "height": 20.0}
    original = {"x": 10.0, "y": 10.0, "width": 32.0, "height": 20.0}
    candidate = {"x": 12.0, "y": 10.0, "width": 30.0, "height": 20.0}
    accepted, _, metrics = candidate_acceptable(candidate, original, 100, 100, {"policy": "refine"})
    assert accepted and metrics["iou"] >= 0.55


def test_sam_narrow_long_axis_gate_and_rejection():
    original = {"x": 20.0, "y": 10.0, "width": 5.0, "height": 60.0}
    shifted = {"x": 24.0, "y": 12.0, "width": 5.0, "height": 56.0}
    accepted, reason, _ = candidate_acceptable(shifted, original, 100, 100, {"policy": "refine"})
    assert accepted and "narrow" in reason
    bad = {"x": 50.0, "y": 12.0, "width": 5.0, "height": 56.0}
    accepted, _, _ = candidate_acceptable(bad, original, 100, 100, {"policy": "refine"})
    assert not accepted


def test_sam_policy_refines_primary_people_and_objects_but_not_text_or_limbs():
    person = {"type": "obj", "desc": "overexposed person", "fusion_role": "primary_anchor"}
    person_policy = target_policy(person, "photo", {"x": 10, "y": 0, "width": 70, "height": 100}, 100, 100)
    assert person_policy["policy"] == "refine"
    assert person_policy["degraded_target"] is True
    mirror = {"type": "obj", "desc": "large circular mirror", "fusion_role": "primary_anchor"}
    assert target_policy(mirror, "photo", {"x": 0, "y": 5, "width": 30, "height": 70}, 100, 100)["policy"] == "refine"
    hand = {"type": "obj", "desc": "raised hand"}
    assert target_policy(hand, "photo", {"x": 10, "y": 10, "width": 20, "height": 20}, 100, 100)["policy"] == "audit_only"
    text = {"type": "text", "text": "TITLE"}
    assert target_policy(text, "photo", {"x": 10, "y": 10, "width": 20, "height": 10}, 100, 100)["policy"] == "audit_only"
    object_part = {"type": "obj", "desc": "top of microphone stand"}
    assert target_policy(object_part, "photo", {"x": 10, "y": 10, "width": 20, "height": 10}, 100, 100)["policy"] == "audit_only"


def test_sam_person_gate_allows_background_trimming_without_relaxing_objects():
    original = {"x": 0.0, "y": 0.0, "width": 100.0, "height": 100.0}
    candidate = {"x": 25.0, "y": 0.0, "width": 75.0, "height": 100.0}
    accepted, _, _ = candidate_acceptable(candidate, original, 100, 100, {"policy": "refine", "category": "person"})
    assert accepted
    accepted, reason, _ = candidate_acceptable(candidate, original, 100, 100, {"policy": "refine", "category": "object"})
    assert not accepted and "inward" in reason


def test_sam_concept_and_relative_fallback_are_generic():
    assert detection_concept({"type": "obj", "desc": "person wearing a pale jacket"}) == "person"
    assert detection_concept({"type": "obj", "desc": "large circular mirror with a gold frame"}) == "circular mirror"
    assert detection_concept({"type": "obj", "desc": "a small green light in the foreground"}) == "green light"
    assert detection_concept({"type": "obj", "desc": "clock hanging on wall above counter"}) == "clock hanging"
    search = expanded_search_box({"x": 100, "y": 80, "width": 40, "height": 20}, 400, 300, 4)
    assert search["x"] <= 84 and search["y"] <= 71
    assert search["width"] >= 72 and search["height"] >= 38


def test_sam_association_is_one_to_one_and_uses_owned_details():
    targets = [
        {
            "original_bbox": {"x": 0, "y": 0, "width": 60, "height": 100},
            "owned_detail_bboxes": [{"x": 10, "y": 10, "width": 10, "height": 10}],
        },
        {
            "original_bbox": {"x": 40, "y": 0, "width": 60, "height": 100},
            "owned_detail_bboxes": [{"x": 80, "y": 10, "width": 10, "height": 10}],
        },
    ]
    candidates = [
        {"bbox": {"x": 0, "y": 0, "width": 48, "height": 100}, "score": 0.9},
        {"bbox": {"x": 52, "y": 0, "width": 48, "height": 100}, "score": 0.9},
    ]
    assigned = associate_candidates(targets, candidates, 100, 100)
    assert [item["candidate_index"] for item in assigned] == [0, 1]


def test_sam_peer_guard_rejects_person_proposals_that_collapse_distinct_instances():
    left = {
        "concept": "person",
        "original_bbox": {"x": 300, "y": 35, "width": 880, "height": 961},
        "candidate": {"bbox": {"x": 315, "y": 31, "width": 692, "height": 969}},
    }
    right = {
        "concept": "person",
        "original_bbox": {"x": 612, "y": 2, "width": 705, "height": 741},
        "candidate": {"bbox": {"x": 314, "y": 19, "width": 854, "height": 981}},
    }
    assert peer_candidates_collapse_topology(left, right)
    right["candidate"]["bbox"] = {"x": 800, "y": 20, "width": 500, "height": 720}
    assert not peer_candidates_collapse_topology(left, right)


def test_sam_recovery_allows_expansion_but_preserves_owned_person_details():
    target = {
        "original_bbox": {"x": 25, "y": 10, "width": 40, "height": 70},
        "policy": {"policy": "refine", "category": "person"},
        "owned_detail_bboxes": [{"x": 12, "y": 5, "width": 10, "height": 10}],
    }
    candidate = {"bbox": {"x": 8, "y": 0, "width": 72, "height": 95}, "score": 0.9}
    association = {
        "metrics": {"score": 0.5, "iou": 0.4, "center_distance_norm": 0.1},
        "ambiguity_margin": 0.2,
    }
    accepted, _, metrics = recovery_candidate_acceptable(candidate, target, 100, 100, association, 1)
    assert accepted and metrics["area_ratio"] > 1.0
    bad = {"bbox": {"x": 30, "y": 15, "width": 40, "height": 70}, "score": 0.9}
    accepted, reason, metrics = recovery_candidate_acceptable(bad, target, 100, 100, association, 1)
    assert not accepted and "owned" in reason and metrics["missing_owned_detail_indices"] == [0]


def test_sam_crowded_person_expansion_requires_strong_detection():
    target = {
        "original_bbox": {"x": 20, "y": 20, "width": 30, "height": 60},
        "policy": {"policy": "refine", "category": "person"},
        "owned_detail_bboxes": [],
    }
    association = {
        "metrics": {"score": 0.6, "iou": 0.5, "center_distance_norm": 0.1},
        "ambiguity_margin": 0.2,
    }
    weak = {"bbox": {"x": 10, "y": 10, "width": 50, "height": 75}, "score": 0.70}
    accepted, reason, _ = recovery_candidate_acceptable(weak, target, 100, 100, association, 3)
    assert not accepted and "crowded-person" in reason
    strong = {**weak, "score": 0.90}
    accepted, _, _ = recovery_candidate_acceptable(strong, target, 100, 100, association, 3)
    assert accepted


def test_sam_scope_guardrails_keep_partial_subjects_and_details_qwen_owned():
    partial_person = {"type": "obj", "desc": "person partially visible behind another person"}
    policy = target_policy(partial_person, "photo", {"x": 10, "y": 10, "width": 40, "height": 70}, 100, 100)
    assert policy["policy"] == "audit_only" and "partial" in policy["reason"]
    chain_detail = {"type": "obj", "desc": "vertical chain detail on the front of the clothing"}
    assert target_policy(chain_detail, "photo", {"x": 40, "y": 10, "width": 5, "height": 40}, 100, 100)["policy"] == "audit_only"
    whole_with_detail = {"type": "obj", "desc": "silhouetted human figure, wearing clothing with a vertical chain detail"}
    assert target_policy(whole_with_detail, "photo", {"x": 20, "y": 5, "width": 40, "height": 90}, 100, 100)["policy"] == "refine"
    printed_text = {"type": "obj", "desc": "blue cursive text printed on the black t-shirt"}
    assert target_policy(printed_text, "photo", {"x": 20, "y": 20, "width": 30, "height": 15}, 100, 100)["policy"] == "audit_only"


def test_sam_non_subject_candidate_cannot_expand_more_than_eightfold():
    target = {
        "original_bbox": {"x": 80, "y": 80, "width": 10, "height": 10},
        "policy": {"policy": "refine", "category": "object"},
        "owned_detail_bboxes": [],
    }
    candidate = {"bbox": {"x": 0, "y": 0, "width": 200, "height": 200}, "score": 0.95}
    association = {
        "metrics": {"score": 0.4, "iou": 0.0025, "center_distance_norm": 0.1},
        "ambiguity_margin": 0.3,
    }
    accepted, reason, metrics = recovery_candidate_acceptable(candidate, target, 300, 300, association, 1)
    assert not accepted and "8x" in reason and metrics["area_ratio"] == 400.0


def test_sam_large_face_expansion_requires_confidence_and_overlap():
    target = {
        "original_bbox": {"x": 148, "y": 67, "width": 10, "height": 11},
        "policy": {"policy": "refine", "category": "face/head"},
        "owned_detail_bboxes": [],
    }
    candidate = {"bbox": {"x": 121, "y": 60, "width": 45, "height": 54}, "score": 0.395}
    association = {
        "metrics": {"score": 0.28, "iou": 0.045, "center_distance_norm": 0.24},
        "ambiguity_margin": 0.28,
    }
    accepted, reason, metrics = recovery_candidate_acceptable(candidate, target, 225, 224, association, 1)
    assert not accepted and "face/head" in reason and metrics["area_ratio"] > 20


def test_clean_caption_strips_internal_fields():
    value = caption([{"type": "obj", "bbox": [1, 2, 3, 4], "desc": "x", "design_category": "food", "element_id": "p1", "owner_id": "a"}])
    cleaned = clean_caption(value)
    assert "element_id" not in caption_elements(cleaned)[0]
    assert "design_category" not in caption_elements(cleaned)[0]
