# Folder batch OOM with resident Qwen

## Problem

The first full folder run completed batch 0, then failed in batch 1 with:

```text
torch.OutOfMemoryError: CUDA out of memory
```

The harness kept Qwen's `llama-server` resident after batch 0, then attempted a true multi-image Florence OCR batch with `max_new_tokens=4096`. With Florence, SAM2.1 large, and the 32B Qwen server all resident, the multi-image OCR beam search exhausted the 32 GB GPU.

## Solution

Keep models loaded, but avoid true multi-image Florence/SAM execution while Qwen is resident. The folder workflow now processes Florence/SAM per image inside each logical file batch, then batches all generated crops from that file batch into one Qwen crop-caption call:

```python
for path, tensor in loaded:
    dense, region, ocr = run_florence_single_image_keep_loaded(tensor)
    sam = run_sam_single_image_keep_loaded(tensor)

flat_crops = pad_crop_batches(crop_batches)
qwen.run(flat_crops, flat_metadata, server_policy="reuse_keep_loaded")
```

This preserves file-batch processing and model residency without coordinate-changing image padding or multi-image OCR VRAM spikes.
