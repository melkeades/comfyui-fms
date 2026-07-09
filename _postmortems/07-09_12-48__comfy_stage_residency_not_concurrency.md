# Comfy stage residency, not concurrency

## Problem
The high VRAM use in the Comfy workflow was not caused by concurrent execution. Comfy can execute nodes serially while previous stage models remain resident.

The FMS wrappers originally relied on `soft_empty_cache()`, which only clears allocator cache. It does not unload Comfy-managed models from `comfy.model_management.current_loaded_models`, and SAM2 can also remain manually moved to CUDA after its node finishes.

## Solution
Make model stage boundaries explicit in the public nodes:

```python
def release_comfy_loaded_models():
    for device in devices_from(mm.current_loaded_models):
        mm.free_memory(1e30, device, keep_loaded=[])
    mm.soft_empty_cache()
```

`fms Sam2 Auto Segmentation Plus` calls this before moving SAM to GPU, so Florence does not overlap SAM. It also defaults `keep_model_loaded` to `False`, so SAM unloads after the whole image batch.

`fms QwenVL` and `fms QwenVL Crop Caption Batch` call the same Comfy-model release before launching external `llama-server`, so Qwen does not start with Comfy-managed models still resident.
