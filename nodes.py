from __future__ import annotations

try:
    from .final_json import FMSBBoxCaptionJSON
    from .fms_wrappers import FMSFlorence2RunPlus, FMSSam2AutoSegmentationPlus
    from .proposal_builder import FMSDynamicProposalBuilder
    from .qwen_server import FMSQwenVL, FMSQwenVLCropCaptionBatch
except ImportError:
    from final_json import FMSBBoxCaptionJSON
    from fms_wrappers import FMSFlorence2RunPlus, FMSSam2AutoSegmentationPlus
    from proposal_builder import FMSDynamicProposalBuilder
    from qwen_server import FMSQwenVL, FMSQwenVLCropCaptionBatch


NODE_CLASS_MAPPINGS = {
    "FMSQwenVL": FMSQwenVL,
    "FMSQwenVLCropCaptionBatch": FMSQwenVLCropCaptionBatch,
    "FMSFlorence2RunPlus": FMSFlorence2RunPlus,
    "FMSSam2AutoSegmentationPlus": FMSSam2AutoSegmentationPlus,
    "FMSDynamicProposalBuilder": FMSDynamicProposalBuilder,
    "FMSBBoxCaptionJSON": FMSBBoxCaptionJSON,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FMSQwenVL": "fms QwenVL",
    "FMSQwenVLCropCaptionBatch": "fms QwenVL Crop Caption Batch",
    "FMSFlorence2RunPlus": "fms Florence2Run Plus",
    "FMSSam2AutoSegmentationPlus": "fms Sam2 Auto Segmentation Plus",
    "FMSDynamicProposalBuilder": "fms Dynamic Proposal Builder",
    "FMSBBoxCaptionJSON": "fms BBox Caption JSON",
}
