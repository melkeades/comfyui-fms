# Comfy core `nodes` name collision

## Problem

The standalone full-cycle runner imported this package's `nodes.py` as the top-level `nodes` module. `FMSSAM3ModelLoader` then tried to find ComfyUI's `CheckpointLoaderSimple` on the wrong module and failed after the earlier real stages had completed.

## Cause

ComfyUI and many custom nodes use a top-level module named `nodes`. A standalone runner can change import ordering while model integrations initialize, so a bare late `import nodes` is ambiguous.

## Solution

Resolve the normal module first, validate its API, and otherwise load the known ComfyUI core file under a private, unambiguous module name:

```python
nodes = importlib.import_module("nodes")
if not hasattr(nodes, "CheckpointLoaderSimple"):
    spec = importlib.util.spec_from_file_location("_fms_comfy_core_nodes", COMFY_ROOT / "nodes.py")
    nodes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nodes)
```

The public loader now fails with an actionable ComfyUI-root error if neither route is available.
