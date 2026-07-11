# Ultralytics tensor input silently used the wrong channel order

## Problem

`yolo26x.pt` detected a person at 0.851 when given `motionblur-7.webp` as a
path, but returned no detections when the same pixels came from a Comfy IMAGE
tensor. Thresholds, resolution, weights, and NMS settings were identical.

## Cause

Comfy tensors and PIL images are RGB. Ultralytics interprets an ndarray source
as an OpenCV-style BGR image, whereas its file-path loader performs the channel
conversion internally. Passing the RGB array directly changed the detector
input without an error.

## Solution

Convert the RGB array to contiguous BGR before `model.predict`:

```python
source = np.asarray(tensor_to_pil(image), dtype=np.uint8)[..., ::-1].copy()
model.predict(source=source, ...)
```

An isolated path-versus-tensor check now returns the same 0.851 person
detection for `motionblur-7`.
