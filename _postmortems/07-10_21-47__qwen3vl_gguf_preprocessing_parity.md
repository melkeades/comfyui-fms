# Qwen3-VL GGUF merged distinct people

## Problem

Qwen3-VL GGUF first passes repeatedly merged two visibly distinct people even
though the 8B BF16 implementation returned two object anchors with the same
caption prompt.

## Cause

The model swap was not preprocessing-neutral. BF16 first downsized the image
to a 512-square-pixel-area intermediate. For the 1333x1000 test image this was
591x443, and the official processor produced a 28x36 grid with 252 merged
visual tokens. The GGUF path sent the full-size image and forced 1024..2048
image tokens. That version returned one merged person.

Controlled ablations showed that neither the extra server system message nor
the installed llama.cpp build caused the missed instance. Both the explicit
resize and preservation of the resulting grid geometry were required.

## Solution

Apply the same generic native-aspect area resize before llama.cpp and do not
force llama.cpp to upscale the resized image to a larger visual-token grid.

```python
scale = math.sqrt((512 * 512) / (image.width * image.height))
model_image = image.resize(
    (int(image.width * scale), int(image.height * scale)),
    Image.Resampling.BICUBIC,
)
```

For the tested input, the parity condition was a 591x443 PNG with a 252-token
vision grid. This restored two people using the existing Q4_K_S GGUF and the
current llama.cpp `9752 (bddfd2b11)` binary.

The returned second-person box remained narrower than BF16, so the result
isolates the missing-instance failure without claiming exact coordinate
equivalence.
