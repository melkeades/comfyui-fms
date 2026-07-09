from __future__ import annotations

import base64
import gc
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

try:
    import comfy.model_management as comfy_mm
except Exception:
    comfy_mm = None

try:
    from .json_utils import dumps_json, parse_jsonish
    from .label_utils import clean_label, is_bad_label
except ImportError:
    from json_utils import dumps_json, parse_jsonish
    from label_utils import clean_label, is_bad_label


REPO_ROOT = Path(__file__).resolve().parent
ARTIFACT_ROOT = REPO_ROOT / "_artifacts"
DEFAULT_QWEN_MODEL = (
    r"H:\cg-git\comfy-port\ComfyUI\models\llm\GGUF\unsloth"
    r"\Qwen3-VL-32B-Instruct-GGUF\Qwen3-VL-32B-Instruct-Q4_K_S.gguf"
)
DEFAULT_QWEN_MMPROJ = (
    r"H:\cg-git\comfy-port\ComfyUI\models\llm\GGUF\unsloth"
    r"\Qwen3-VL-32B-Instruct-GGUF\mmproj-F32.gguf"
)
DEFAULT_LLAMA_CTX = 10240
DEFAULT_LLAMA_MAX_TOKENS = 3072
DEFAULT_LLAMA_PARALLEL = 1
DEFAULT_LLAMA_CACHE_RAM_MIB = 0
LLAMA_SERVER_HOST = "127.0.0.1"
LLAMA_READY_TIMEOUT = int(os.environ.get("FMS_LLAMA_READY_TIMEOUT", "900"))
LLAMA_REQUEST_TIMEOUT = int(os.environ.get("FMS_LLAMA_REQUEST_TIMEOUT", "3600"))
CROP_PROMPT = (
    "Describe the main visible object or coherent visual region in this crop in 3-10 words.\n"
    "Be precise but neutral.\n"
    "If identity is uncertain, describe visible appearance or function.\n"
    "Do not infer brand, species, job, material, or tool type unless visually clear.\n"
    "Return only the label text."
)
STRICT_RETRY_PROMPT = "Return only a 3-10 word neutral visual label for the main visible region. No sentence."
_SERVER_CACHE: dict[tuple[Any, ...], "LlamaServerSession"] = {}


def _safe_name(value: Any, fallback: str = "run") -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "").strip()).strip("._-")
    return text[:120] or fallback


def _release_comfy_models_before_llama() -> None:
    if comfy_mm is not None:
        devices = []
        for loaded_model in list(getattr(comfy_mm, "current_loaded_models", [])):
            device = getattr(loaded_model, "device", None)
            if device is not None and device not in devices:
                devices.append(device)
        for device in devices:
            try:
                comfy_mm.free_memory(1e30, device, keep_loaded=[])
            except Exception:
                pass
        try:
            comfy_mm.soft_empty_cache()
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_output_dir(output_dir: str, run_name: str = "") -> Path:
    raw = Path(str(output_dir or "_artifacts/fms").strip())
    if raw.is_absolute():
        try:
            raw.resolve().relative_to(REPO_ROOT.resolve())
            out_dir = raw
        except Exception:
            out_dir = ARTIFACT_ROOT / _safe_name(raw, "external-output")
    else:
        parts = raw.parts
        out_dir = REPO_ROOT / raw if parts and parts[0] == "_artifacts" else ARTIFACT_ROOT / raw
    if run_name:
        out_dir = out_dir / _safe_name(run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _split_path_env(value: str) -> list[str]:
    paths = []
    for raw in (value or "").split(os.pathsep):
        item = os.path.expandvars(os.path.expanduser(raw.strip().strip('"')))
        if item:
            paths.append(item)
    return paths


def _path_key(env: dict[str, str]) -> str:
    if os.name != "nt":
        return "PATH"
    for key in env:
        if key.upper() == "PATH":
            return key
    return "PATH"


def _llama_server_env() -> dict[str, str]:
    env = os.environ.copy()
    runtime_paths = _split_path_env(
        os.environ.get("FMS_LLAMA_SERVER_LIBRARY_PATH", "") or os.environ.get("QWENVL_LLAMA_SERVER_LIBRARY_PATH", "")
    )
    if runtime_paths:
        key = _path_key(env)
        env[key] = os.pathsep.join(runtime_paths + ([env.get(key, "")] if env.get(key) else []))
        if os.name != "nt":
            lib_key = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
            env[lib_key] = os.pathsep.join(runtime_paths + ([env.get(lib_key, "")] if env.get(lib_key) else []))
    return env


def _resolve_llama_server_bin(explicit: str = "") -> str:
    configured = (
        str(explicit or "").strip().strip('"')
        or os.environ.get("FMS_LLAMA_SERVER_BIN", "").strip().strip('"')
        or os.environ.get("QWENVL_LLAMA_SERVER_BIN", "").strip().strip('"')
    )
    search_path = os.environ.get("PATH", "")
    if configured:
        expanded = os.path.expandvars(os.path.expanduser(configured))
        return shutil.which(expanded, path=search_path) or expanded
    for candidate in ("llama-server", "llama-server.exe"):
        found = shutil.which(candidate, path=search_path)
        if found:
            return found
    raise RuntimeError("llama-server was not found on PATH and no llama_server_bin was provided")


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((LLAMA_SERVER_HOST, 0))
        return int(sock.getsockname()[1])


def _http_json(method: str, url: str, payload: dict[str, Any] | None = None, timeout: int = 30) -> dict[str, Any]:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read().decode("utf-8", errors="replace")
    if not raw.strip():
        return {}
    parsed = json.loads(raw)
    return parsed if isinstance(parsed, dict) else {"data": parsed}


def _tail_file(path: Path | None, max_bytes: int = 12000) -> str:
    if path is None or not path.exists():
        return ""
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max_bytes))
            return handle.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return f"<failed to read llama-server log: {exc}>"


def _terminate_process_tree(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20, check=False)
            process.wait(timeout=20)
            return
        except Exception:
            pass
    try:
        process.terminate()
        process.wait(timeout=15)
    except Exception:
        process.kill()
        process.wait(timeout=15)


def _startup_kwargs() -> dict[str, Any]:
    if os.name != "nt":
        return {"start_new_session": True}
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    return {"startupinfo": startupinfo, "creationflags": creationflags}


def _pick_device(device_choice: str) -> str:
    value = str(device_choice or "auto").strip().lower()
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if value.startswith("cuda") and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _llama_gpu_device(device_choice: str, device_kind: str) -> tuple[str | None, int | None]:
    configured = os.environ.get("FMS_LLAMA_SERVER_DEVICE", "").strip()
    if configured:
        match = re.search(r"(\d+)$", configured)
        return configured, int(match.group(1)) if match else 0
    if device_kind != "cuda":
        return None, None
    match = re.match(r"cuda:(\d+)", str(device_choice or ""), flags=re.IGNORECASE)
    index = int(match.group(1)) if match else 0
    return f"CUDA{index}", index


def _image_to_base64_png(path: Path) -> str:
    with Image.open(path) as image:
        image = image.convert("RGB")
        import io

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _tensor_to_pil(image: torch.Tensor) -> Image.Image:
    if image.ndim == 4:
        image = image[0]
    array = (image.detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def _save_image_batch(images: torch.Tensor, out_dir: Path, prefix: str, metadata: list[dict[str, Any]] | None = None) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    count = int(images.shape[0]) if isinstance(images, torch.Tensor) and images.ndim == 4 else 0
    for index in range(count):
        frame = images[index]
        if metadata and index < len(metadata):
            size = metadata[index].get("resized_crop_size")
            if isinstance(size, list) and len(size) == 2:
                width, height = int(size[0]), int(size[1])
                frame = frame[:height, :width, :]
        image = _tensor_to_pil(frame)
        path = out_dir / f"{index:04d}-{prefix}.png"
        image.save(path)
        paths.append(path)
    return paths


class LlamaServerSession:
    def __init__(self, artifact_dir: Path):
        self.artifact_dir = artifact_dir
        self.process: subprocess.Popen | None = None
        self.log_handle = None
        self.log_path: Path | None = None
        self.url: str | None = None
        self.alias = "fms-qwen-vl"
        self.top_k = 1
        self.last_generation_stats: dict[str, Any] | None = None

    def clear(self) -> None:
        process = self.process
        self.process = None
        _terminate_process_tree(process)
        if self.log_handle is not None:
            try:
                self.log_handle.close()
            except Exception:
                pass
        self.log_handle = None
        self.log_path = None
        self.url = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None and self.url is not None

    def start(
        self,
        model_path: Path,
        mmproj_path: Path,
        llama_server_bin: str,
        device: str,
        ctx: int,
        n_batch: int,
        gpu_layers: int,
        image_max_tokens: int,
        image_min_tokens: int,
        mtmd_batch_max_tokens: int,
        top_k: int,
        parallel: int = DEFAULT_LLAMA_PARALLEL,
        cache_ram_mib: int = DEFAULT_LLAMA_CACHE_RAM_MIB,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"GGUF model not found: {model_path}")
        if not mmproj_path.is_file():
            raise FileNotFoundError(f"GGUF mmproj not found: {mmproj_path}")
        server_bin = _resolve_llama_server_bin(llama_server_bin)
        device_kind = _pick_device(device)
        llama_device, main_gpu = _llama_gpu_device(device, device_kind)
        n_gpu_layers = int(gpu_layers) if device_kind == "cuda" or llama_device else 0
        self.top_k = int(top_k)
        self.alias = _safe_name(model_path.stem, "fms-qwen-vl")
        port = _free_tcp_port()
        self.url = f"http://{LLAMA_SERVER_HOST}:{port}"
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.artifact_dir / f"llama-server-{port}.log"
        self.log_handle = open(self.log_path, "ab", buffering=0)
        cmd = [
            server_bin,
            "--model",
            str(model_path),
            "--host",
            LLAMA_SERVER_HOST,
            "--port",
            str(port),
            "--alias",
            self.alias,
            "--ctx-size",
            str(int(ctx)),
            "--batch-size",
            str(int(n_batch)),
            "--gpu-layers",
            str(n_gpu_layers),
            "--parallel",
            str(max(1, int(parallel))),
            "--image-max-tokens",
            str(max(1, int(image_max_tokens))),
            "--image-min-tokens",
            str(max(1, min(int(image_min_tokens), int(image_max_tokens)))),
            "--timeout",
            str(LLAMA_REQUEST_TIMEOUT),
            "--mmproj",
            str(mmproj_path),
            "--cache-ram",
            str(max(0, int(cache_ram_mib))),
        ]
        if int(mtmd_batch_max_tokens) > 0:
            cmd.extend(["--mtmd-batch-max-tokens", str(int(mtmd_batch_max_tokens))])
        if llama_device:
            cmd.extend(["--device", llama_device, "--split-mode", "none", "--main-gpu", str(main_gpu or 0)])
        if os.environ.get("FMS_LLAMA_FLASH_ATTN", "").strip().lower() in {"on", "off", "auto"}:
            cmd.extend(["--flash-attn", os.environ["FMS_LLAMA_FLASH_ATTN"].strip().lower()])
        final_cmd = ["cmd.exe", "/c", *cmd] if os.name == "nt" and server_bin.lower().endswith((".cmd", ".bat")) else cmd
        try:
            self.process = subprocess.Popen(
                final_cmd,
                cwd=str(REPO_ROOT),
                env=_llama_server_env(),
                stdin=subprocess.DEVNULL,
                stdout=self.log_handle,
                stderr=subprocess.STDOUT,
                **_startup_kwargs(),
            )
            self._wait_ready()
        except Exception:
            self.clear()
            raise

    def _wait_ready(self) -> None:
        if self.url is None or self.process is None:
            raise RuntimeError("llama-server was not started")
        deadline = time.monotonic() + LLAMA_READY_TIMEOUT
        last_error = ""
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited with code {self.process.returncode} while loading.\n"
                    f"Log: {self.log_path}\n{_tail_file(self.log_path)}"
                )
            try:
                _http_json("GET", f"{self.url}/health", timeout=5)
                return
            except urllib.error.HTTPError as exc:
                try:
                    body = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    body = ""
                last_error = f"HTTP {exc.code}: {body[:500]}"
            except Exception as exc:
                last_error = str(exc)
            time.sleep(1)
        raise RuntimeError(
            f"llama-server did not become ready within {LLAMA_READY_TIMEOUT}s. "
            f"Last error: {last_error}\nLog: {self.log_path}\n{_tail_file(self.log_path)}"
        )

    def invoke(
        self,
        prompt: str,
        image_path: Path,
        max_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        seed: int,
        min_p: float,
        system_prompt: str,
    ) -> str:
        if self.url is None:
            raise RuntimeError("llama-server is not running")
        payload: dict[str, Any] = {
            "model": self.alias,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_image_to_base64_png(image_path)}"}},
                    ],
                },
            ],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "repeat_penalty": float(repetition_penalty),
            "seed": int(seed),
            "stop": ["<|im_end|>", "<|im_start|>"],
        }
        if float(min_p) > 0:
            payload["min_p"] = float(min_p)
        if self.top_k > 0:
            payload["top_k"] = int(self.top_k)
        start = time.perf_counter()
        try:
            result = _http_json("POST", f"{self.url}/v1/chat/completions", payload=payload, timeout=LLAMA_REQUEST_TIMEOUT)
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                body = ""
            raise RuntimeError(f"llama-server chat failed with HTTP {exc.code}: {body}\nLog: {self.log_path}\n{_tail_file(self.log_path)}") from exc
        except Exception as exc:
            raise RuntimeError(f"llama-server chat request failed: {exc}\nLog: {self.log_path}\n{_tail_file(self.log_path)}") from exc
        elapsed = max(time.perf_counter() - start, 1e-6)
        if result.get("error"):
            raise RuntimeError(f"llama-server returned an error: {result['error']}")
        usage = result.get("usage") or {}
        completion_tokens = usage.get("completion_tokens")
        total_tokens = usage.get("total_tokens")
        self.last_generation_stats = {
            "elapsed_sec": round(elapsed, 3),
            "prompt_tokens": usage.get("prompt_tokens") if isinstance(usage.get("prompt_tokens"), int) else None,
            "completion_tokens": completion_tokens if isinstance(completion_tokens, int) else None,
            "total_tokens": total_tokens if isinstance(total_tokens, int) else None,
            "completion_tokens_per_sec": round(completion_tokens / elapsed, 3) if isinstance(completion_tokens, int) and completion_tokens > 0 else None,
            "total_tokens_per_sec": round(total_tokens / elapsed, 3) if isinstance(total_tokens, int) and total_tokens > 0 else None,
        }
        content = (result.get("choices") or [{}])[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            content = "".join(str(part.get("text", part)) if isinstance(part, dict) else str(part) for part in content)
        return _strip_thinking_and_fences(str(content or ""))


def _strip_thinking_and_fences(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.DOTALL | re.IGNORECASE).strip()
    text = re.sub(r"^```(?:json|text)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _server_key(
    model_path: Path,
    mmproj_path: Path,
    llama_server_bin: str,
    device: str,
    ctx: int,
    n_batch: int,
    gpu_layers: int,
    image_max_tokens: int,
    image_min_tokens: int,
    mtmd_batch_max_tokens: int,
    top_k: int,
) -> tuple[Any, ...]:
    def path_key(path: Path) -> str:
        try:
            return str(path.resolve()).lower()
        except Exception:
            return str(path).lower()

    return (
        path_key(model_path),
        path_key(mmproj_path),
        str(llama_server_bin or "").strip().lower(),
        str(device or "auto").strip().lower(),
        int(ctx),
        int(n_batch),
        int(gpu_layers),
        int(image_max_tokens),
        int(image_min_tokens),
        int(mtmd_batch_max_tokens),
        int(top_k),
    )


def _start_or_reuse_server(key: tuple[Any, ...], log_dir: Path, **kwargs) -> LlamaServerSession:
    cached = _SERVER_CACHE.get(key)
    if cached is not None and cached.is_running():
        return cached
    if cached is not None:
        cached.clear()
    session = LlamaServerSession(log_dir)
    session.start(**kwargs)
    _SERVER_CACHE[key] = session
    return session


def _stop_cached_server(key: tuple[Any, ...]) -> None:
    cached = _SERVER_CACHE.pop(key, None)
    if cached is not None:
        cached.clear()


def stop_all_cached_servers() -> None:
    for key in list(_SERVER_CACHE):
        _stop_cached_server(key)


def _device_options() -> list[str]:
    options = ["auto", "cpu"]
    try:
        options.extend(f"cuda:{index}" for index in range(torch.cuda.device_count()))
    except Exception:
        pass
    return options


def _common_input_fields(default_max_tokens: int = DEFAULT_LLAMA_MAX_TOKENS) -> dict[str, Any]:
    return {
        "model_path": ("STRING", {"default": DEFAULT_QWEN_MODEL}),
        "mmproj_path": ("STRING", {"default": DEFAULT_QWEN_MMPROJ}),
        "llama_server_bin": ("STRING", {"default": ""}),
        "device": (_device_options(), {"default": "cuda:0" if "cuda:0" in _device_options() else "auto"}),
        "max_tokens": ("INT", {"default": int(default_max_tokens), "min": 1, "max": 16384, "step": 1}),
        "ctx": ("INT", {"default": DEFAULT_LLAMA_CTX, "min": 1024, "max": 262144, "step": 512}),
        "n_batch": ("INT", {"default": 2048, "min": 64, "max": 32768, "step": 64}),
        "gpu_layers": ("INT", {"default": -1, "min": -1, "max": 200}),
        "image_max_tokens": ("INT", {"default": 4096, "min": 256, "max": 131072, "step": 256}),
        "image_min_tokens": ("INT", {"default": 4096, "min": 256, "max": 131072, "step": 256}),
        "mtmd_batch_max_tokens": ("INT", {"default": 8192, "min": 0, "max": 131072, "step": 256}),
        "top_k": ("INT", {"default": 1, "min": 0, "max": 32768}),
        "temperature": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05}),
        "top_p": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
        "repetition_penalty": ("FLOAT", {"default": 1.1, "min": 0.5, "max": 2.0, "step": 0.05}),
        "seed": ("INT", {"default": 1, "min": 1, "max": 2**32 - 1}),
        "server_policy": (["reuse_keep_loaded", "reuse_stop_after_run", "isolated_stop_after_run"], {"default": "reuse_stop_after_run"}),
        "output_dir": ("STRING", {"default": "_artifacts/llama_server_vl"}),
    }


def _run_server_over_paths(
    image_paths: list[Path],
    *,
    prompt: str,
    system_prompt: str,
    model_path: str,
    mmproj_path: str,
    llama_server_bin: str,
    device: str,
    max_tokens: int,
    ctx: int,
    n_batch: int,
    gpu_layers: int,
    image_max_tokens: int,
    image_min_tokens: int,
    mtmd_batch_max_tokens: int,
    top_k: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    seed: int,
    server_policy: str,
    min_p: float,
    output_dir: Path,
    stage: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    _release_comfy_models_before_llama()
    model = Path(str(model_path))
    mmproj = Path(str(mmproj_path))
    key = _server_key(model, mmproj, llama_server_bin, device, ctx, n_batch, gpu_layers, image_max_tokens, image_min_tokens, mtmd_batch_max_tokens, top_k)
    if not image_paths:
        if str(server_policy) == "reuse_stop_after_run":
            _stop_cached_server(key)
        return [], []

    reuse_server = str(server_policy).startswith("reuse")
    stop_after = str(server_policy) != "reuse_keep_loaded"
    server: LlamaServerSession | None = None
    records: list[dict[str, Any]] = []
    raw_records: list[dict[str, Any]] = []
    try:
        start_kwargs = {
            "model_path": model,
            "mmproj_path": mmproj,
            "llama_server_bin": llama_server_bin,
            "device": device,
            "ctx": int(ctx),
            "n_batch": int(n_batch),
            "gpu_layers": int(gpu_layers),
            "image_max_tokens": int(image_max_tokens),
            "image_min_tokens": int(image_min_tokens),
            "mtmd_batch_max_tokens": int(mtmd_batch_max_tokens),
            "top_k": int(top_k),
        }
        if reuse_server:
            server = _start_or_reuse_server(key, output_dir / "logs", **start_kwargs)
        else:
            server = LlamaServerSession(output_dir / "logs")
            server.start(**start_kwargs)
        for index, image_path in enumerate(image_paths):
            raw = server.invoke(
                prompt=prompt,
                image_path=image_path,
                max_tokens=int(max_tokens),
                temperature=float(temperature),
                top_p=float(top_p),
                repetition_penalty=float(repetition_penalty),
                seed=int(seed) + index,
                min_p=float(min_p),
                system_prompt=system_prompt,
            )
            record = {
                "index": index,
                "stage": stage,
                "image_path": str(image_path),
                "raw_text": raw,
                "stats": dict(server.last_generation_stats or {}),
            }
            records.append(record)
            raw_records.append({"index": index, "raw_text": raw, "stats": record["stats"]})
            with open(output_dir / f"{index:04d}-{stage}.json", "w", encoding="utf-8") as handle:
                json.dump(record, handle, ensure_ascii=False, indent=2)
    finally:
        if server is not None and not reuse_server:
            server.clear()
        if reuse_server and stop_after:
            _stop_cached_server(key)
    return records, raw_records


class FMSQwenVL:
    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "images": ("IMAGE",),
            "prompt": ("STRING", {"default": "Describe this image in detail.", "multiline": True}),
            "system_prompt": ("STRING", {"default": "You are a precise vision-language extraction system. Return only the requested final answer.", "multiline": True}),
        }
        required.update(_common_input_fields(DEFAULT_LLAMA_MAX_TOKENS))
        return {
            "required": required,
            "optional": {
                "run_name": ("STRING", {"default": ""}),
                "min_p": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("RECORDS_JSON", "RAW_RESPONSES_JSON", "OUTPUT_DIR")
    FUNCTION = "run"
    CATEGORY = "fms/unknown-region-caption"

    def run(self, images, prompt, system_prompt, **kwargs):
        output_dir = _resolve_output_dir(kwargs.get("output_dir", "_artifacts/llama_server_vl"), kwargs.get("run_name", ""))
        paths = _save_image_batch(images, output_dir / "staged_images", "qwen")
        records, raw = _run_server_over_paths(
            paths,
            prompt=str(prompt),
            system_prompt=str(system_prompt),
            output_dir=output_dir,
            stage="qwen",
            min_p=float(kwargs.get("min_p", 0.0)),
            **{key: kwargs[key] for key in _common_input_fields(DEFAULT_LLAMA_MAX_TOKENS) if key != "output_dir"},
        )
        payload = {"items": records, "stage": "qwen", "output_dir": str(output_dir)}
        raw_payload = {"responses": raw, "output_dir": str(output_dir)}
        with open(output_dir / "records.json", "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        with open(output_dir / "raw_responses.json", "w", encoding="utf-8") as handle:
            json.dump(raw_payload, handle, ensure_ascii=False, indent=2)
        return (dumps_json(payload), dumps_json(raw_payload), str(output_dir))


class FMSQwenVLCropCaptionBatch:
    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "crops": ("IMAGE",),
            "metadata_json": ("JSON",),
            "crop_prompt": ("STRING", {"default": CROP_PROMPT, "multiline": True}),
            "strict_retry_prompt": ("STRING", {"default": STRICT_RETRY_PROMPT, "multiline": True}),
            "system_prompt": ("STRING", {"default": "You are a precise vision-language extraction system. Return only the requested final answer.", "multiline": True}),
        }
        required.update(_common_input_fields(48))
        return {
            "required": required,
            "optional": {
                "run_name": ("STRING", {"default": ""}),
                "min_p": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("labels_json", "raw_responses_json", "output_dir")
    FUNCTION = "run"
    CATEGORY = "fms/unknown-region-caption"

    def run(self, crops, metadata_json, crop_prompt, strict_retry_prompt, system_prompt, **kwargs):
        metadata = parse_jsonish(metadata_json, default=[])
        if isinstance(metadata, dict) and isinstance(metadata.get("items"), list):
            metadata = metadata["items"]
        if not isinstance(metadata, list):
            metadata = []
        count = int(crops.shape[0]) if isinstance(crops, torch.Tensor) and crops.ndim == 4 else 0
        if len(metadata) != count:
            raise ValueError(f"metadata/crop count mismatch: metadata={len(metadata)} crops={count}")

        output_dir = _resolve_output_dir(kwargs.get("output_dir", "_artifacts/qwen_crop_caption"), kwargs.get("run_name", ""))
        paths = _save_image_batch(crops, output_dir / "staged_crops", "crop", metadata)
        if not paths:
            payload = {"labels": [], "items": [], "output_dir": str(output_dir)}
            with open(output_dir / "labels.json", "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
            return (dumps_json([]), dumps_json({"responses": [], "output_dir": str(output_dir)}), str(output_dir))

        records, raw = _run_server_over_paths(
            paths,
            prompt=str(crop_prompt),
            system_prompt=str(system_prompt),
            output_dir=output_dir,
            stage="crop-caption",
            min_p=float(kwargs.get("min_p", 0.0)),
            **{key: kwargs[key] for key in _common_input_fields(48) if key != "output_dir"},
        )
        labels: list[str] = []
        items: list[dict[str, Any]] = []
        retry_records: list[dict[str, Any]] = []
        bad_indices = [index for index, record in enumerate(records) if is_bad_label(clean_label(record.get("raw_text", "")))]
        if bad_indices:
            retry_paths = [paths[index] for index in bad_indices]
            retry_records, retry_raw = _run_server_over_paths(
                retry_paths,
                prompt=str(strict_retry_prompt),
                system_prompt=str(system_prompt),
                output_dir=output_dir / "retry",
                stage="crop-caption-retry",
                min_p=float(kwargs.get("min_p", 0.0)),
                **{key: kwargs[key] for key in _common_input_fields(48) if key != "output_dir"},
            )
            raw.extend({"retry_for_index": bad_indices[offset], **item} for offset, item in enumerate(retry_raw))
            for offset, original_index in enumerate(bad_indices):
                if offset < len(retry_records):
                    records[original_index]["retry_raw_text"] = retry_records[offset].get("raw_text", "")

        for index, record in enumerate(records):
            raw_text = record.get("retry_raw_text") if record.get("retry_raw_text") else record.get("raw_text", "")
            label = clean_label(raw_text)
            labels.append(label)
            item = {
                "index": index,
                "label": label,
                "raw_text": record.get("raw_text", ""),
                "retry_raw_text": record.get("retry_raw_text", ""),
                "metadata_index": metadata[index].get("index", index) if isinstance(metadata[index], dict) else index,
            }
            items.append(item)

        payload = {"labels": labels, "items": items, "output_dir": str(output_dir)}
        raw_payload = {"responses": raw, "output_dir": str(output_dir)}
        with open(output_dir / "labels.json", "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        with open(output_dir / "raw_responses.json", "w", encoding="utf-8") as handle:
            json.dump(raw_payload, handle, ensure_ascii=False, indent=2)
        return (dumps_json(labels), dumps_json(raw_payload), str(output_dir))
