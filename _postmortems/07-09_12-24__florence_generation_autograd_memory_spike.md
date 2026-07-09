# Florence generation autograd memory spike

## Problem

The folder run reported PyTorch holding about 30 GB during Florence OCR generation. That was not a reasonable Florence inference footprint.

The FMS Florence wrapper called `model.generate(...)` without disabling autograd. The Florence generation loop uses beam search and cached decoder states; with autograd enabled, PyTorch tracks and retains graph state across generation steps.

## Solution

Wrap Florence generation in inference mode:

```python
with torch.inference_mode():
    generated_ids = model.generate(...)
```

This matches the inference discipline used by the IG4 native Qwen paths, which call generation under `torch.no_grad()`.

After the patch, the isolated Florence/SAM smoke on `occlusion-3.webp` completed successfully without Qwen.
