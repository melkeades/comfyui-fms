# Comfy string widgets broke stage links

## Problem

The editable graph imported all nodes, but Comfy reported missing required inputs and a missing model. The API workflow had already passed.

## Cause

Inter-stage JSON values were declared as ordinary multiline `STRING` widgets. A hand-authored graph could draw links to them, but the frontend still restored widget values in the old positions, shifting later model controls.

## Solution

Declare machine-to-machine JSON fields as native sockets:

```python
"first_pass_records_json": ("STRING", {"forceInput": True})
```

Fusion, OCR, and SAM record inputs use the same contract. Human-configurable strings such as paths and output directories remain widgets.
