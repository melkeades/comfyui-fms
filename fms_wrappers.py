from __future__ import annotations

import gc
import hashlib
import random
import re
import sys
from contextlib import nullcontext
from typing import Any

import numpy as np
import torch
import torchvision.transforms.functional as tv_f
from PIL import Image, ImageColor, ImageDraw, ImageFont

import comfy.model_management as mm
from comfy.utils import ProgressBar


def _hash_seed(seed: int) -> int:
    digest = hashlib.sha256(str(seed).encode("utf-8")).hexdigest()
    return int(digest, 16) % (2**32)


def _pil_to_image_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)


def _mask_to_tensor(mask: Image.Image) -> torch.Tensor:
    array = np.asarray(mask.convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)


def _clean_caption(results: str, ocr: bool = False) -> str:
    clean = str(results)
    if ocr:
        cleaned = re.sub(r"</?s>|<[^>]*>", "\n", clean)
        return re.sub(r"\n+", "\n", cleaned).strip()
    return clean.replace("</s>", "").replace("<s>", "").strip()


def _selected(index: int, label: str, output_mask_select: str) -> bool:
    if not output_mask_select:
        return True
    options = {part.strip() for part in str(output_mask_select).split(",") if part.strip()}
    return str(index) in options or str(label) in options


def _free_florence(patcher: Any) -> None:
    try:
        keep = [item for item in mm.current_loaded_models if getattr(item, "model", None) is not patcher]
        mm.free_memory(1e30, patcher.load_device, keep_loaded=keep)
    except Exception:
        pass
    clear_model_cache()


def clear_model_cache() -> None:
    gc.collect()
    try:
        mm.soft_empty_cache()
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def release_comfy_loaded_models() -> None:
    devices = []
    for loaded_model in list(getattr(mm, "current_loaded_models", [])):
        device = getattr(loaded_model, "device", None)
        if device is not None and device not in devices:
            devices.append(device)
    for device in devices:
        try:
            mm.free_memory(1e30, device, keep_loaded=[])
        except Exception:
            pass
    clear_model_cache()


def release_florence_model(florence2_model: Any) -> None:
    if not florence2_model:
        clear_model_cache()
        return
    patcher = florence2_model.get("patcher") if isinstance(florence2_model, dict) else None
    if patcher is not None:
        _free_florence(patcher)
    else:
        clear_model_cache()


def release_sam_model(sam2_model: Any) -> None:
    if isinstance(sam2_model, dict):
        try:
            model = sam2_model.get("model")
            if model is not None and hasattr(model, "predictor"):
                model.predictor.model.to(mm.unet_offload_device())
        except Exception:
            pass
    clear_model_cache()


class FMSFlorence2RunPlus:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "florence2_model": ("FL2MODEL",),
                "text_input": ("STRING", {"default": "", "multiline": True}),
                "task": (["dense_region_caption", "region_proposal", "ocr_with_region"],),
                "fill_mask": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "keep_model_loaded": ("BOOLEAN", {"default": True}),
                "max_new_tokens": ("INT", {"default": 2048, "min": 1, "max": 4096}),
                "num_beams": ("INT", {"default": 3, "min": 1, "max": 64}),
                "do_sample": ("BOOLEAN", {"default": False}),
                "output_mask_select": ("STRING", {"default": ""}),
                "seed": ("INT", {"default": 1, "min": 1, "max": 0xFFFFFFFFFFFFFFFF}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "JSON", "JSON")
    RETURN_NAMES = ("image", "mask", "caption", "data", "proposals_json")
    FUNCTION = "encode"
    CATEGORY = "fms/unknown-region-caption"

    def encode(
        self,
        image,
        text_input,
        florence2_model,
        task,
        fill_mask,
        keep_model_loaded=True,
        num_beams=3,
        max_new_tokens=2048,
        do_sample=False,
        output_mask_select="",
        seed=1,
    ):
        if text_input:
            raise ValueError("FMS Florence2Run Plus supports empty text_input for proposal tasks")
        if task not in {"dense_region_caption", "region_proposal", "ocr_with_region"}:
            raise ValueError(f"Unsupported FMS Florence2 task: {task}")
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise ValueError(f"image must be a Comfy IMAGE tensor with shape BHWC, got {type(image).__name__}")

        prompts = {
            "dense_region_caption": "<DENSE_REGION_CAPTION>",
            "region_proposal": "<REGION_PROPOSAL>",
            "ocr_with_region": "<OCR_WITH_REGION>",
        }
        source_by_task = {
            "dense_region_caption": "florence_dense",
            "region_proposal": "florence_region",
            "ocr_with_region": "florence_ocr",
        }
        task_prompt = prompts[task]
        processor = florence2_model["processor"]
        patcher = florence2_model["patcher"]
        dtype = florence2_model["dtype"]
        mm.load_model_gpu(patcher)
        model = patcher.model
        if seed:
            torch.manual_seed(_hash_seed(int(seed)))

        images_chw = image.permute(0, 3, 1, 2)
        annotated: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        captions: list[str] = []
        old_data: list[Any] = []
        batch_proposals: list[list[dict[str, Any]]] = []
        pbar = ProgressBar(len(images_chw))

        for img in images_chw:
            image_pil = tv_f.to_pil_image(img).convert("RGB")
            width, height = image_pil.size
            inputs = processor(text=task_prompt, images=img.unsqueeze(0))
            load_device = patcher.load_device
            with torch.inference_mode():
                generated_ids = model.generate(
                    input_ids=inputs["input_ids"].to(load_device),
                    pixel_values=inputs["pixel_values"].to(dtype=dtype, device=load_device),
                    max_new_tokens=int(max_new_tokens),
                    do_sample=bool(do_sample),
                    num_beams=int(num_beams),
                )
            results = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
            captions.append(_clean_caption(results, ocr=task == "ocr_with_region"))
            parsed = processor.post_process_generation(results, task=task_prompt, image_size=(width, height))
            predictions = parsed.get(task_prompt, {})

            proposals: list[dict[str, Any]] = []
            overlay = image_pil.convert("RGBA")
            draw = ImageDraw.Draw(overlay, "RGBA")
            mask_image = Image.new("L", image_pil.size, 0)
            mask_draw = ImageDraw.Draw(mask_image)
            try:
                font = ImageFont.truetype("arial.ttf", 14)
            except Exception:
                font = ImageFont.load_default()

            if task in {"dense_region_caption", "region_proposal"}:
                bboxes = predictions.get("bboxes", []) or []
                labels = predictions.get("labels", []) or ["" for _ in bboxes]
                old_data.append(bboxes)
                for index, bbox in enumerate(bboxes):
                    label = str(labels[index] if index < len(labels) else "")
                    x1, y1, x2, y2 = [float(value) for value in bbox]
                    if x2 < x1:
                        x1, x2 = x2, x1
                    if y2 < y1:
                        y1, y2 = y2, y1
                    proposal_label = label if task == "dense_region_caption" else label
                    proposals.append(
                        {
                            "bbox": [x1, y1, x2, y2],
                            "label": proposal_label,
                            "source": source_by_task[task],
                            "format": "xyxy",
                        }
                    )
                    draw.rectangle([x1, y1, x2, y2], outline=(255, 48, 48, 230), width=2)
                    label_text = f"{index}.{label}" if label else str(index)
                    text_box = draw.textbbox((0, 0), label_text, font=font)
                    tx = max(0, min(int(x1), width - max(1, text_box[2] - text_box[0] + 6)))
                    ty = max(0, int(y1) - 18)
                    draw.rectangle([tx, ty, tx + text_box[2] - text_box[0] + 6, ty + 18], fill=(255, 48, 48, 180))
                    draw.text((tx + 3, ty + 2), label_text, fill=(255, 255, 255, 255), font=font)
                    if fill_mask and _selected(index, label, output_mask_select):
                        mask_draw.rectangle([x1, y1, x2, y2], fill=255)
            else:
                quad_boxes = predictions.get("quad_boxes", []) or []
                labels = predictions.get("labels", []) or ["" for _ in quad_boxes]
                for index, quad in enumerate(quad_boxes):
                    label = str(labels[index] if index < len(labels) else "")
                    quad_values = [float(value) for value in quad]
                    if len(quad_values) < 6:
                        continue
                    proposals.append(
                        {
                            "quad": quad_values,
                            "label": label,
                            "source": "florence_ocr",
                            "format": "quad",
                        }
                    )
                    scaled_box = [value / (width if idx % 2 == 0 else height) for idx, value in enumerate(quad_values)]
                    old_data.append({"label": label, "box": scaled_box})
                    color = random.choice(["blue", "orange", "green", "purple", "red", "cyan"])
                    rgba = ImageColor.getrgb(color) + (180,)
                    draw.polygon(quad_values, outline=rgba, fill=rgba if fill_mask else None, width=2)
                    if fill_mask:
                        mask_draw.polygon(quad_values, fill=255)
                    draw.text((quad_values[0] + 4, quad_values[1] + 2), label, fill=rgba, font=font)

            annotated.append(_pil_to_image_tensor(overlay.convert("RGB")))
            masks.append(_mask_to_tensor(mask_image))
            batch_proposals.append(proposals)
            pbar.update(1)

        if not keep_model_loaded:
            _free_florence(patcher)

        out_image = torch.cat(annotated, dim=0) if annotated else torch.zeros((1, 64, 64, 3), dtype=torch.float32)
        out_mask = torch.cat(masks, dim=0) if masks else torch.zeros((1, 64, 64), dtype=torch.float32)
        caption_out: str | list[str] = captions[0] if len(captions) == 1 else captions
        proposals_out: list[dict[str, Any]] | list[list[dict[str, Any]]] = batch_proposals[0] if len(batch_proposals) == 1 else batch_proposals
        return (out_image.cpu().float(), out_mask.cpu().float(), caption_out, old_data, proposals_out)


class FMSSam2AutoSegmentationPlus:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sam2_model": ("SAM2MODEL",),
                "image": ("IMAGE",),
                "points_per_side": ("INT", {"default": 48}),
                "points_per_batch": ("INT", {"default": 128}),
                "pred_iou_thresh": ("FLOAT", {"default": 0.78, "min": 0.0, "max": 1.0, "step": 0.01}),
                "stability_score_thresh": ("FLOAT", {"default": 0.90, "min": 0.0, "max": 1.0, "step": 0.01}),
                "stability_score_offset": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "mask_threshold": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "crop_n_layers": ("INT", {"default": 1}),
                "box_nms_thresh": ("FLOAT", {"default": 0.70, "min": 0.0, "max": 1.0, "step": 0.01}),
                "crop_nms_thresh": ("FLOAT", {"default": 0.70, "min": 0.0, "max": 1.0, "step": 0.01}),
                "crop_overlap_ratio": ("FLOAT", {"default": 0.34, "min": 0.0, "max": 1.0, "step": 0.01}),
                "crop_n_points_downscale_factor": ("INT", {"default": 2}),
                "min_mask_region_area": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "use_m2m": ("BOOLEAN", {"default": False}),
                "keep_model_loaded": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("MASK", "IMAGE", "BBOX", "JSON")
    RETURN_NAMES = ("mask", "segmented_image", "bbox", "proposals_json")
    FUNCTION = "segment"
    CATEGORY = "fms/unknown-region-caption"

    def segment(
        self,
        image,
        sam2_model,
        points_per_side,
        points_per_batch,
        pred_iou_thresh,
        stability_score_thresh,
        stability_score_offset,
        crop_n_layers,
        box_nms_thresh,
        crop_n_points_downscale_factor,
        min_mask_region_area,
        use_m2m,
        mask_threshold,
        crop_nms_thresh,
        crop_overlap_ratio,
        keep_model_loaded,
    ):
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise ValueError(f"image must be a Comfy IMAGE tensor with shape BHWC, got {type(image).__name__}")
        offload_device = mm.unet_offload_device()
        model = sam2_model["model"]
        device = sam2_model["device"]
        dtype = sam2_model["dtype"]
        segmentor = sam2_model["segmentor"]
        if segmentor != "automaskgenerator":
            raise ValueError("Loaded model is not SAM2AutomaticMaskGenerator")

        model.points_per_side = int(points_per_side)
        model.points_per_batch = int(points_per_batch)
        model.pred_iou_thresh = float(pred_iou_thresh)
        model.stability_score_thresh = float(stability_score_thresh)
        model.stability_score_offset = float(stability_score_offset)
        model.crop_n_layers = int(crop_n_layers)
        model.box_nms_thresh = float(box_nms_thresh)
        model.crop_n_points_downscale_factor = int(crop_n_points_downscale_factor)
        model.crop_nms_thresh = float(crop_nms_thresh)
        model.crop_overlap_ratio = float(crop_overlap_ratio)
        model.min_mask_region_area = float(min_mask_region_area)
        model.use_m2m = bool(use_m2m)
        model.mask_threshold = float(mask_threshold)
        generator_module = sys.modules.get(model.__class__.__module__)
        build_point_grids = getattr(generator_module, "build_all_layer_point_grids", None)
        if build_point_grids is not None:
            model.point_grids = build_point_grids(
                int(points_per_side),
                int(crop_n_layers),
                int(crop_n_points_downscale_factor),
            )
        release_comfy_loaded_models()
        model.predictor.model.to(device)

        batch, height, width, _ = image.shape
        image_np = (image.contiguous().detach().cpu() * 255).byte().numpy()
        masks: list[torch.Tensor] = []
        segment_images: list[np.ndarray] = []
        bbox_batches: list[list[Any]] = []
        proposal_batches: list[list[dict[str, Any]]] = []
        pbar = ProgressBar(int(batch))
        autocast_condition = not mm.is_device_mps(device)
        with torch.inference_mode():
            with torch.autocast(mm.get_autocast_device(device), dtype=dtype) if autocast_condition else nullcontext():
                for img_np in image_np:
                    result_dict = model.generate(img_np)
                    mask_list = [item["segmentation"] for item in result_dict]
                    bbox_list = [item["bbox"] for item in result_dict]
                    proposals = [
                        {
                            "bbox": item.get("bbox"),
                            "area": item.get("area"),
                            "predicted_iou": item.get("predicted_iou"),
                            "stability_score": item.get("stability_score"),
                            "source": "sam2_auto",
                            "format": "xywh",
                        }
                        for item in result_dict
                    ]
                    overlay_image = np.zeros((height, width, 3), dtype=np.uint8)
                    combined_mask = np.zeros((height, width), dtype=np.uint8)
                    colors = [tuple(random.choices(range(256), k=3)) for _ in mask_list]
                    for mask, color in zip(mask_list, colors):
                        combined_mask = np.logical_or(combined_mask, mask).astype(np.uint8)
                        mask_np = mask.astype(np.uint8)
                        colored = np.zeros_like(overlay_image)
                        for channel in range(3):
                            colored[:, :, channel] = mask_np * color[channel]
                        overlay_image = np.where(colored > 0, colored, overlay_image)
                    masks.append(torch.from_numpy(combined_mask))
                    segment_images.append(overlay_image)
                    bbox_batches.append(bbox_list)
                    proposal_batches.append(proposals)
                    pbar.update(1)

        if not keep_model_loaded:
            release_sam_model(sam2_model)

        if segment_images:
            segment_tensor = torch.from_numpy(np.stack(segment_images, axis=0)).float() / 255.0
            mask_tensor = torch.stack(masks, dim=0).float()
        else:
            segment_tensor = torch.zeros((1, height, width, 3), dtype=torch.float32)
            mask_tensor = torch.zeros((1, height, width), dtype=torch.float32)
        bbox_out = bbox_batches[0] if len(bbox_batches) == 1 else bbox_batches
        proposals_out = proposal_batches[0] if len(proposal_batches) == 1 else proposal_batches
        return (mask_tensor.cpu().float(), segment_tensor.cpu().float(), bbox_out, proposals_out)
