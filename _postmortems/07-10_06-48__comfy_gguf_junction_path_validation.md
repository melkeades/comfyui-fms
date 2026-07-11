# Comfy GGUF junction path validation

## Problem

The reference API workflow used the visible `H:\...\models\llm\GGUF` path. Comfy rejected its 32B inputs even though those files existed and standalone inference had succeeded.

## Cause

The model directory is a junction to `D:\lmstudio`. Model discovery intentionally calls `Path.resolve()`, so the Comfy dropdown exposed only the canonical D: paths. Comfy validates combo inputs by exact string equality.

## Solution

The reference workflow now stores the exact canonical paths returned by node discovery:

```json
{"model_path":"D:\\lmstudio\\...Q4_K_S.gguf","mmproj_path":"D:\\lmstudio\\...mmproj-F32.gguf"}
```

The API acceptance runner also fails immediately when `/prompt` returns `node_errors`, instead of waiting for partial output history.
