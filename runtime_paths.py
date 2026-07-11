from __future__ import annotations

"""Portable resolution of FMS model directories inside a ComfyUI install."""

import os
from pathlib import Path


# Avoid resolving a ComfyUI junction here: the user-facing installation root
# should remain the path ComfyUI was launched from.
REPO_ROOT = Path(__file__).absolute().parent


def comfy_models_dir() -> Path:
    override = os.environ.get("FMS_COMFY_MODELS_DIR")
    if override:
        return Path(override).expanduser().resolve()
    try:
        import folder_paths

        return Path(folder_paths.models_dir).absolute()
    except ImportError:
        # custom_nodes/comfyui-fms -> ComfyUI/models
        return REPO_ROOT.parents[1] / "models"


def fms_onnx_dir() -> Path:
    override = os.environ.get("FMS_ONNX_MODEL_DIR")
    return (
        Path(override).expanduser().resolve()
        if override
        else comfy_models_dir() / "onnx" / "fms"
    )


def craft_model_dir() -> Path:
    override = os.environ.get("FMS_CRAFT_MODEL_DIR")
    return (
        Path(override).expanduser().resolve()
        if override
        else comfy_models_dir() / "craft"
    )
