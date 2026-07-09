# Qwen lifecycle default mismatch

## Problem
The FMS Qwen wrapper copied the IG4 llama-server launch mechanics, but I changed the default lifecycle from IG4's `reuse_stop_after_run` to `reuse_keep_loaded`.

That made FMS behave differently during folder tests: after the crop-caption pass started, the 32B llama-server could remain resident unless the harness cleanup path ran, and the folder harness also advertised the wrong residency policy in its summary.

## Solution
Restore the IG4 default in the public node:

```python
"server_policy": (..., {"default": "reuse_stop_after_run"})
```

Use the same policy in smoke/folder harness Qwen calls:

```python
server_policy="reuse_stop_after_run"
```

The Qwen launch parameters remain IG4-style: `--parallel 1`, `--cache-ram 0`, deterministic decoding, and the same 32B GGUF/mmproj defaults.
