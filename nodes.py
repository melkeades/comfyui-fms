from __future__ import annotations

try:
    from .fusion import FMSCaptionFusion
    from .llama32 import FMSQwen32BLlamaSecondPass
    from .ocr import FMSOCRRefine, FMSRapidOCRRefine
    from .qwen32_first import FMSQwen32BLlamaFirstPass
    from .sam import FMSSAM3BBoxCorrect, FMSSAM3ModelLoader
    from .ultralytics_person import FMSUltralyticsPersonSupplement
except ImportError:
    from fusion import FMSCaptionFusion
    from llama32 import FMSQwen32BLlamaSecondPass
    from ocr import FMSOCRRefine, FMSRapidOCRRefine
    from qwen32_first import FMSQwen32BLlamaFirstPass
    from sam import FMSSAM3BBoxCorrect, FMSSAM3ModelLoader
    from ultralytics_person import FMSUltralyticsPersonSupplement


NODE_CLASS_MAPPINGS = {
    "FMSQwen32BLlamaFirstPass": FMSQwen32BLlamaFirstPass,
    "FMSUltralyticsPersonSupplement": FMSUltralyticsPersonSupplement,
    "FMSQwen32BLlamaSecondPass": FMSQwen32BLlamaSecondPass,
    "FMSCaptionFusion": FMSCaptionFusion,
    "FMSRapidOCRRefine": FMSRapidOCRRefine,
    "FMSOCRRefine": FMSOCRRefine,
    "FMSSAM3ModelLoader": FMSSAM3ModelLoader,
    "FMSSAM3BBoxCorrect": FMSSAM3BBoxCorrect,
}


NODE_DISPLAY_NAME_MAPPINGS = {
    "FMSQwen32BLlamaFirstPass": "FMS Qwen3-VL 32B Llama First Pass",
    "FMSUltralyticsPersonSupplement": "FMS Ultralytics Person Supplement",
    "FMSQwen32BLlamaSecondPass": "FMS Qwen3-VL 32B Llama Second Pass",
    "FMSCaptionFusion": "FMS Deterministic Caption Fusion",
    "FMSRapidOCRRefine": "FMS OCR Refine (Legacy Node ID)",
    "FMSOCRRefine": "FMS OCR Refine (PaddleOCR + CRAFT)",
    "FMSSAM3ModelLoader": "FMS SAM3 Model Loader",
    "FMSSAM3BBoxCorrect": "FMS SAM3 BBox Correct",
}
