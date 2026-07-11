from __future__ import annotations

import base64
import gc
import json
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import torch

try:
    from .preview import render_records, save_previews
    from .prompts import second_prompt, second_prompt_family
    from .records import (
        artifact_dir,
        caption_elements,
        clean_caption,
        dumps,
        image_batch,
        make_payload,
        normalize_caption,
        parse_model_json,
        payload_records,
        tensor_to_pil,
        write_json,
        write_text,
    )
    from .runtime_paths import comfy_models_dir
except ImportError:
    from preview import render_records, save_previews
    from prompts import second_prompt, second_prompt_family
    from records import (
        artifact_dir,
        caption_elements,
        clean_caption,
        dumps,
        image_batch,
        make_payload,
        normalize_caption,
        parse_model_json,
        payload_records,
        tensor_to_pil,
        write_json,
        write_text,
    )
    from runtime_paths import comfy_models_dir


REPO_ROOT = Path(__file__).absolute().parent
NO_MODEL = "(no Qwen3-VL GGUF model found)"
NO_MMPROJ = "(no Qwen3-VL mmproj GGUF found)"
READY_TIMEOUT = int(os.environ.get("FMS_LLAMA_READY_TIMEOUT", "900"))
REQUEST_TIMEOUT = int(os.environ.get("FMS_LLAMA_REQUEST_TIMEOUT", "3600"))
DESIGN_STRUCTURE_LABELS = {
    "button", "toggle", "input", "card", "panel", "section", "image",
    "media_frame", "device_frame", "screen", "logo", "icon", "badge",
    "chip", "avatar", "navigation", "toolbar",
    "object", "person", "animal", "plant", "food", "product", "furniture",
    "vehicle", "equipment", "illustration", "decorative_asset",
    "background_region",
}


def enforce_design_structure_policy(caption: Any, limit: int = 64) -> tuple[Any, dict[str, Any]]:
    """Keep unique controlled-label design grounding records only."""
    elements = caption_elements(caption)
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    seen: set[tuple[str, tuple[int, ...]]] = set()
    for index, element in enumerate(elements):
        label = str(element.get("design_category") or element.get("desc") or "").strip().casefold()
        bbox = tuple(element.get("bbox") or [])
        reason = ""
        if label not in DESIGN_STRUCTURE_LABELS:
            reason = "label outside controlled design vocabulary"
        elif len(bbox) != 4:
            reason = "missing or invalid bbox"
        elif (label, bbox) in seen:
            reason = "exact duplicate label and bbox"
        elif len(kept) >= int(limit):
            reason = "design component safety limit reached"
        if reason:
            dropped.append({"index": index, "label": label, "bbox": list(bbox), "reason": reason})
            continue
        seen.add((label, bbox))
        kept.append(element)
    elements[:] = kept
    return caption, {"kept": len(kept), "dropped": dropped, "limit": int(limit)}


def _gguf_files() -> list[Path]:
    configured = os.environ.get("FMS_QWEN32_MODEL_DIR", "").strip()
    roots = [
        comfy_models_dir() / "llm" / "GGUF",
        comfy_models_dir() / "LLM" / "GGUF",
        Path(configured) if configured else None,
    ]
    files: list[Path] = []
    for root in roots:
        if root is not None and root.is_dir():
            files.extend(root.rglob("*.gguf"))
    return sorted(set(path.resolve() for path in files))


def gguf_models() -> list[str]:
    preferred = [path for path in _gguf_files() if "mmproj" not in path.name.lower() and "qwen3-vl-32b" in str(path).lower()]
    fallback = [path for path in _gguf_files() if "mmproj" not in path.name.lower()]
    return _portable_model_options(preferred or fallback) or [NO_MODEL]


def gguf_mmprojs() -> list[str]:
    preferred = [path for path in _gguf_files() if "mmproj" in path.name.lower() and "qwen3-vl-32b" in str(path).lower()]
    fallback = [path for path in _gguf_files() if "mmproj" in path.name.lower()]
    return _portable_model_options(preferred or fallback) or [NO_MMPROJ]


def _portable_model_options(paths: list[Path]) -> list[str]:
    counts: dict[str, int] = {}
    for path in paths:
        counts[path.name.casefold()] = counts.get(path.name.casefold(), 0) + 1
    return [path.name if counts[path.name.casefold()] == 1 else str(path) for path in paths]


def preferred_choice(options: list[str], needle: str) -> str:
    return next((item for item in options if needle in item.lower()), options[0])


def resolve_gguf_path(value: str, projector: bool = False) -> Path:
    candidate = Path(str(value).strip().strip('"'))
    if candidate.is_file():
        return candidate.absolute()
    matches = [
        path for path in _gguf_files()
        if path.name.casefold() == candidate.name.casefold()
        and ("mmproj" in path.name.casefold()) == bool(projector)
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise RuntimeError(f"Ambiguous GGUF filename {value!r}; select an absolute path: {matches}")
    return candidate


def llama_devices() -> list[str]:
    result = ["cpu"]
    if torch.cuda.is_available():
        result = [f"cuda:{index}" for index in range(torch.cuda.device_count())] + result
    return result


def resolve_server_bin(explicit: str = "") -> str:
    configured = str(explicit or "").strip().strip('"') or os.environ.get("FMS_LLAMA_SERVER_BIN", "").strip().strip('"')
    if configured:
        path = Path(configured)
        if path.is_file():
            return str(path)
        resolved = shutil.which(configured)
        if resolved:
            return resolved
        raise FileNotFoundError(f"llama-server binary not found: {configured}")
    for name in ("llama-server", "llama-server.exe", "llama-server.cmd"):
        resolved = shutil.which(name)
        if resolved:
            return resolved
    raise FileNotFoundError("llama-server is not on PATH; set llama_server_bin or FMS_LLAMA_SERVER_BIN")


def _server_env() -> dict[str, str]:
    env = dict(os.environ)
    extra = os.environ.get("FMS_LLAMA_SERVER_LIBRARY_PATH", "") or os.environ.get("QWENVL_LLAMA_SERVER_LIBRARY_PATH", "")
    if extra:
        key = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[key] = extra + os.pathsep + env.get(key, "")
    return env


def _http_json(method: str, url: str, payload: dict[str, Any] | None = None, timeout: int = 30) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _tail(path: Path | None, limit: int = 16000) -> str:
    if path is None or not path.is_file():
        return ""
    data = path.read_bytes()
    return data[-limit:].decode("utf-8", errors="replace")


def _release_comfy_models() -> None:
    try:
        import comfy.model_management as model_management

        model_management.unload_all_models()
        model_management.soft_empty_cache()
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class LlamaServer:
    def __init__(self, artifact_dir: Path):
        self.artifact_dir = artifact_dir
        self.process: subprocess.Popen | None = None
        self.log_handle = None
        self.log_path: Path | None = None
        self.url = ""
        self.alias = "fms-qwen32-vl"
        self.last_stats: dict[str, Any] = {}

    def stop(self) -> None:
        process = self.process
        self.process = None
        if process is not None and process.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=False)
            else:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
        if self.log_handle is not None:
            self.log_handle.close()
        self.log_handle = None
        self.url = ""
        gc.collect()

    def start(
        self,
        model: str,
        mmproj: str,
        server_bin: str,
        device: str,
        ctx: int,
        n_batch: int,
        gpu_layers: int,
        image_tokens: int,
        mtmd_tokens: int,
        image_min_tokens: int | None = None,
    ) -> None:
        model_path = resolve_gguf_path(model, projector=False)
        mmproj_path = resolve_gguf_path(mmproj, projector=True)
        if not model_path.is_file() or str(model) == NO_MODEL:
            raise FileNotFoundError(f"Qwen32 GGUF model not found: {model_path}")
        if not mmproj_path.is_file() or str(mmproj) == NO_MMPROJ:
            raise FileNotFoundError(f"Qwen32 mmproj not found: {mmproj_path}")
        binary = resolve_server_bin(server_bin)
        port = _free_port()
        self.url = f"http://127.0.0.1:{port}"
        self.alias = model_path.stem
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.artifact_dir / f"llama-server-{port}.log"
        self.log_handle = open(self.log_path, "ab", buffering=0)
        device_kind = str(device).lower()
        gpu = int(device_kind.split(":", 1)[1]) if device_kind.startswith("cuda:") else 0
        gpu_count = int(gpu_layers) if device_kind.startswith("cuda:") else 0
        image_max_tokens = max(1, int(image_tokens))
        image_min_tokens = image_max_tokens if image_min_tokens is None else max(1, min(int(image_min_tokens), image_max_tokens))
        command = [
            binary,
            "--model", str(model_path),
            "--mmproj", str(mmproj_path),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--alias", self.alias,
            "--ctx-size", str(int(ctx)),
            "--batch-size", str(int(n_batch)),
            "--gpu-layers", str(gpu_count),
            "--parallel", "1",
            "--cache-ram", "0",
            "--image-min-tokens", str(image_min_tokens),
            "--image-max-tokens", str(image_max_tokens),
            "--timeout", str(REQUEST_TIMEOUT),
        ]
        if int(mtmd_tokens) > 0:
            command.extend(["--mtmd-batch-max-tokens", str(int(mtmd_tokens))])
        if device_kind.startswith("cuda:"):
            command.extend(["--device", f"CUDA{gpu}", "--split-mode", "none", "--main-gpu", str(gpu)])
        final = ["cmd.exe", "/c", *command] if os.name == "nt" and binary.lower().endswith((".cmd", ".bat")) else command
        startup: dict[str, Any] = {}
        if os.name == "nt":
            startup["creationflags"] = subprocess.CREATE_NO_WINDOW
        self.process = subprocess.Popen(
            final,
            cwd=str(REPO_ROOT),
            env=_server_env(),
            stdin=subprocess.DEVNULL,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            **startup,
        )
        deadline = time.monotonic() + READY_TIMEOUT
        last_error = ""
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.process.returncode}\n{_tail(self.log_path)}")
            try:
                _http_json("GET", f"{self.url}/health", timeout=5)
                return
            except Exception as exc:
                last_error = str(exc)
                time.sleep(1)
        raise RuntimeError(f"llama-server was not ready: {last_error}\n{_tail(self.log_path)}")

    def invoke(
        self,
        prompt: str,
        image_path: Path,
        max_tokens: int,
        temperature: float,
        seed: int,
        repetition_penalty: float,
        top_p: float = 1.0,
        top_k: int = 1,
        presence_penalty: float = 0.0,
    ) -> str:
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        payload = {
            "model": self.alias,
            "messages": [
                {"role": "system", "content": "You are a precise vision extraction system. Return only the requested JSON."},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}, {"type": "text", "text": prompt}]},
            ],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "repeat_penalty": float(repetition_penalty),
            "presence_penalty": float(presence_penalty),
            "seed": int(seed),
            "stop": ["<|im_end|>", "<|im_start|>"],
        }
        started = time.perf_counter()
        try:
            result = _http_json("POST", f"{self.url}/v1/chat/completions", payload, timeout=REQUEST_TIMEOUT)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"llama-server HTTP {exc.code}: {body}\n{_tail(self.log_path)}") from exc
        elapsed = max(time.perf_counter() - started, 1e-6)
        if result.get("error"):
            raise RuntimeError(f"llama-server returned {result['error']}")
        usage = result.get("usage") or {}
        completion = usage.get("completion_tokens")
        self.last_stats = {
            "elapsed_sec": round(elapsed, 3),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": completion,
            "completion_tokens_per_sec": round(completion / elapsed, 3) if isinstance(completion, int) else None,
        }
        choice = (result.get("choices") or [{}])[0]
        message = choice.get("message", {})
        self.last_stats["finish_reason"] = choice.get("finish_reason")
        content = message.get("content", "")
        return str(content or "").strip()


def compact_first_record(record: dict[str, Any]) -> dict[str, Any]:
    caption = clean_caption(record.get("caption") or {})
    style = caption.get("style_description") if isinstance(caption, dict) else {}
    medium = style.get("medium", "") if isinstance(style, dict) else ""
    elements = []
    design_route = str(record.get("route") or "").strip().casefold() == "design"
    for element in caption_elements(record.get("caption") or {}):
        item = {key: element[key] for key in ("element_id", "type", "bbox", "text") if key in element}
        description = str(element.get("desc") or "").strip()
        if design_route and description:
            # A parent description can mention ungrounded children. Supplying
            # only the leading subject prevents that prose from masquerading
            # as child coverage in the independent second pass.
            subject = re.split(
                r"[,.;]|\b(?:with|featuring|containing|showing|holding|wearing|displaying|including)\b",
                description,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip()
            item["subject"] = subject or description
        elif description:
            item["desc"] = description
        elements.append(item)
    return {
        "status": record.get("status"),
        "route": record.get("route"),
        "medium": medium,
        "high_level_description": caption.get("high_level_description", "") if isinstance(caption, dict) else "",
        "elements": elements,
    }


class FMSQwen32BLlamaSecondPass:
    server_factory = LlamaServer

    @classmethod
    def INPUT_TYPES(cls):
        models, mmprojs, devices = gguf_models(), gguf_mmprojs(), llama_devices()
        return {
            "required": {
                "images": ("IMAGE",),
                "first_pass_records_json": ("STRING", {"forceInput": True}),
                "model_path": (models, {"default": preferred_choice(models, "q4_k_s")}),
                "mmproj_path": (mmprojs, {"default": preferred_choice(mmprojs, "f32")}),
                "llama_server_bin": ("STRING", {"default": ""}),
                "device": (devices, {"default": devices[0]}),
                "ctx": ("INT", {"default": 10240, "min": 1024, "max": 262144, "step": 512}),
                "n_batch": ("INT", {"default": 2048, "min": 64, "max": 32768, "step": 64}),
                "gpu_layers": ("INT", {"default": -1, "min": -1, "max": 256}),
                "image_tokens": ("INT", {"default": 4096, "min": 256, "max": 32768, "step": 256}),
                "mtmd_batch_max_tokens": ("INT", {"default": 8192, "min": 0, "max": 131072, "step": 256}),
                "max_tokens": ("INT", {"default": 3072, "min": 64, "max": 16384, "step": 64}),
                "temperature": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "repetition_penalty": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.05}),
                "seed": ("INT", {"default": 1, "min": 0, "max": 2**32 - 1}),
                "output_dir": ("STRING", {"default": "_artifacts/vl_pipeline"}),
            },
            "optional": {"run_name": ("STRING", {"default": ""})},
        }

    RETURN_TYPES = ("STRING", "STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("SECOND_PASS_RECORDS_JSON", "RAW_RESPONSES_JSON", "PREVIEW", "OUTPUT_DIR")
    FUNCTION = "run"
    CATEGORY = "fms/vl-caption"

    def run(self, images, first_pass_records_json, model_path, mmproj_path, llama_server_bin, device, ctx, n_batch, gpu_layers, image_tokens, mtmd_batch_max_tokens, max_tokens, temperature, repetition_penalty, seed, output_dir, run_name=""):
        tensors = image_batch(images)
        first_records = payload_records(first_pass_records_json)
        first_by_index = {int(record.get("index", index)): record for index, record in enumerate(first_records)}
        out_dir = artifact_dir(output_dir, run_name, "02-qwen32-llama")
        _release_comfy_models()
        server = self.server_factory(out_dir / "logs")
        records: list[dict[str, Any]] = []
        raw_records: list[dict[str, Any]] = []
        try:
            server.start(str(model_path), str(mmproj_path), str(llama_server_bin), str(device), int(ctx), int(n_batch), int(gpu_layers), int(image_tokens), int(mtmd_batch_max_tokens))
            for index, tensor in enumerate(tensors):
                pil = tensor_to_pil(tensor)
                image_path = out_dir / f"{index:04d}-input.png"
                pil.save(image_path)
                first = first_by_index.get(index, {"index": index, "status": "missing", "caption": {}})
                context = compact_first_record(first)
                family = second_prompt_family(first.get("route", "photo"), context.get("medium", ""))
                prompt = second_prompt(
                    json.dumps(context, ensure_ascii=False, separators=(",", ":")),
                    first.get("route", "photo"),
                    context.get("medium", ""),
                )
                if str(first.get("status")) != "ok":
                    prompt += "\nThe first pass is invalid or missing. Include the main visible subjects as fallback elements."
                raw = server.invoke(prompt, image_path, int(max_tokens), float(temperature), int(seed) + index, float(repetition_penalty))
                parsed_raw, salvaged = parse_model_json(raw)
                caption = normalize_caption(parsed_raw, raw_bbox_order="xyxy") if parsed_raw is not None else None
                parse_ok = isinstance(caption, dict)
                design_policy = None
                if parse_ok and family == "design":
                    caption, design_policy = enforce_design_structure_policy(caption)
                if isinstance(caption, dict):
                    for element_index, element in enumerate(caption_elements(caption)):
                        element["element_id"] = f"p2-{index:04d}-{element_index:03d}"
                        element["source_stage"] = "qwen32_llama"
                record = {
                    "schema_version": "fms-caption-v1",
                    "index": index,
                    "stage": "qwen32_llama",
                    "status": "ok" if parse_ok else "parse_error",
                    "image_path": str(image_path),
                    "image_width": pil.width,
                    "image_height": pil.height,
                    "route": first.get("route", "photo"),
                    "caption": caption,
                    "audit": {"parse_ok": parse_ok, "parse_salvaged": salvaged, "prompt_family": family, "first_pass_context": context, "design_structure_policy": design_policy, "normalization": {"raw_bbox_order": "xyxy", "canonical_bbox_order": "yxyx"}},
                    "runtime": dict(server.last_stats),
                }
                records.append(record)
                raw_records.append({"index": index, "raw_text": raw, "runtime": dict(server.last_stats)})
                item_dir = out_dir / f"{index:04d}"
                write_text(item_dir / "prompt.txt", prompt)
                write_text(item_dir / "raw.txt", raw)
                write_json(item_dir / "record.json", record)
        finally:
            server.stop()
        payload = make_payload(records, "qwen32_llama", out_dir)
        raw_payload = {"stage": "qwen32_llama", "items": raw_records}
        previews = render_records(images, records, "qwen32_llama")
        save_previews(previews, out_dir, "second-pass")
        write_json(out_dir / "records.json", payload)
        write_json(out_dir / "raw-responses.json", raw_payload)
        return dumps(payload), dumps(raw_payload), previews, str(out_dir)
