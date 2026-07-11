from __future__ import annotations

import numpy as np
from PIL import Image

import design_ocr


def test_design_engine_uses_official_paddleocr_and_bgr_ndarray(monkeypatch):
    init_args = {}
    calls = []

    class FakePaddleOCR:
        def __init__(self, **kwargs):
            init_args.update(kwargs)

        def predict(self, image, **kwargs):
            calls.append((image.copy(), dict(kwargs)))
            return [{
                "rec_polys": [np.asarray([[1, 2], [9, 2], [9, 8], [1, 8]], dtype=np.float32)],
                "rec_texts": ["TITLE"],
                "rec_scores": [0.99],
                "text_word_boxes": [[[1, 2, 9, 8]]],
                "text_det_params": {"unclip_ratio": kwargs["text_det_unclip_ratio"]},
            }]

    class FakeCraft:
        def __init__(self, device):
            self.device = device

        def refine(self, image, items, artifact_dir):
            return items, {"refined_count": 0, "detections": [], "decisions": []}

    monkeypatch.setattr(design_ocr, "_load_paddleocr", lambda: FakePaddleOCR)
    monkeypatch.setattr(design_ocr, "preflight_design_ocr", lambda: {"model": "PP-OCRv6-medium"})
    monkeypatch.setattr(design_ocr, "CraftTitleRefiner", FakeCraft)

    engine = design_ocr.DesignOCREngine("CUDAExecutionProvider", 0)
    image = Image.fromarray(np.full((12, 16, 3), [10, 20, 30], dtype=np.uint8), "RGB")
    items, audit = engine.run(image)

    assert init_args["text_detection_model_dir"] == str(design_ocr.DESIGN_DETECTOR_ROOT)
    assert init_args["text_recognition_model_dir"] == str(design_ocr.DESIGN_RECOGNIZER_ROOT)
    assert init_args["engine"] == "onnxruntime"
    assert [call[1]["text_det_limit_side_len"] for call in calls] == list(design_ocr.DESIGN_SCALES)
    assert all(call[1]["text_det_unclip_ratio"] == 1.4 for call in calls)
    assert calls[0][0][0, 0].tolist() == [30, 20, 10]
    assert [item["text"] for item in items] == ["TITLE"]
    assert audit["pipeline"] == "official-paddleocr"
