import os
import re
import gc
import time
import json
import shutil
import traceback
import torch
import folder_paths
from tqdm import tqdm

# --- Transformers Imports ---
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
    from packaging import version
    import transformers
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    print("[LLM] transformers is missing. 'raw_transformers' backend will be disabled.")
    TRANSFORMERS_AVAILABLE = False

# --- Llama.cpp Imports ---
try:
    from llama_cpp import Llama
    LLAMA_CPP_AVAILABLE = True
except ImportError:
    print("[LLM] llama-cpp-python is missing. 'gguf' backend will be disabled.")
    LLAMA_CPP_AVAILABLE = False

try:
    import accelerate  # noqa: F401
    ACCELERATE_AVAILABLE = True
except ImportError:
    ACCELERATE_AVAILABLE = False

import threading
import subprocess
import socket
import requests

# ComfyUI websocket streaming
try:
    from server import PromptServer
    WEBSOCKET_AVAILABLE = True
except ImportError:
    WEBSOCKET_AVAILABLE = False


def _gpu_count():
    try:
        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        return 0


def _llama_cpp_has_cuda():
    if not LLAMA_CPP_AVAILABLE:
        return False
    try:
        from llama_cpp import llama_cpp as _llama_cpp_lib
        supports = getattr(_llama_cpp_lib, "llama_supports_gpu_offload", None)
        if supports is not None:
            return bool(supports())
        return True
    except Exception:
        return True


def _find_free_port(start=18500, end=18600):
    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("No free port found for llama-server")


def _send_stream_chunk(node_id, chunk, backend):
    """Broadcast live token to ComfyUI frontend via websocket."""
    if not WEBSOCKET_AVAILABLE or not node_id:
        return
    try:
        PromptServer.instance.send_sync("llm_stream_token", {
            "node": node_id,
            "backend": backend,
            "chunk": chunk,
        })
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 1. Register model folders
# ---------------------------------------------------------------------------
raw_models_dir = os.path.join(folder_paths.models_dir, "llm", "raw")
gguf_models_dir = os.path.join(folder_paths.models_dir, "llm", "gguf")
os.makedirs(raw_models_dir, exist_ok=True)
os.makedirs(gguf_models_dir, exist_ok=True)

folder_paths.add_model_folder_path("llm_raw", raw_models_dir)
folder_paths.add_model_folder_path("llm_gguf", gguf_models_dir)


def _scan_raw_folders():
    if not os.path.exists(raw_models_dir):
        return []
    return sorted([
        f for f in os.listdir(raw_models_dir)
        if os.path.isdir(os.path.join(raw_models_dir, f))
    ])


def _scan_gguf_files():
    if not os.path.exists(gguf_models_dir):
        return []
    return sorted([f for f in os.listdir(gguf_models_dir) if f.endswith(".gguf")])


# ---------------------------------------------------------------------------
# 2. Global caches
# ---------------------------------------------------------------------------
_CACHE = {
    "raw_path": None, "raw_model": None, "raw_tokenizer": None, "raw_gpu_signature": None,
    "gguf_path": None, "gguf_model": None, "gguf_ctx": None, "gguf_ngl": None, "gguf_gpu_signature": None,
    "server_process": None, "server_port": None, "server_model": None, "server_gpu_sig": None,
}

_LOCK = threading.Lock()

# Flexible think-tag regex: supports <think>...</think>, \think...\end,  \think... \end
THINK_TAG_RE = re.compile(
    r"(?:<think.*?>|\\think|\s\\think).*?(?:</think\s*>|\\end|\s\\end)",
    re.DOTALL | re.IGNORECASE
)
# Video script extraction
VIDEO_TAG_RE = re.compile(
    r"<video.*?>(.*?)</video\s*>",
    re.DOTALL | re.IGNORECASE
)


# ---------------------------------------------------------------------------
# 3. llama-server subprocess manager
# ---------------------------------------------------------------------------
class _LlamaServerManager:
    @classmethod
    def stop(cls):
        proc = _CACHE.get("server_process")
        if proc is not None:
            print("[LLM] Stopping llama-server...")
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
                try:
                    proc.wait(timeout=3)
                except Exception:
                    pass
            _CACHE["server_process"] = None
            _CACHE["server_port"] = None
            _CACHE["server_model"] = None
            _CACHE["server_gpu_sig"] = None

    @classmethod
    def start(cls, model_path, llama_server_path, extra_args):
        gpu_sig = "|".join(extra_args)
        if (
            _CACHE.get("server_process") is not None
            and _CACHE.get("server_model") == model_path
            and _CACHE.get("server_gpu_sig") == gpu_sig
        ):
            return _CACHE["server_port"]

        cls.stop()
        port = _find_free_port()
        cmd = [llama_server_path, "-m", model_path, "--host", "127.0.0.1", "--port", str(port)] + extra_args

        print(f"[LLM] Starting llama-server on port {port}...")
        print(f"[LLM] Command: {' '.join(cmd)}")

        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
        )
        _CACHE["server_process"] = proc
        _CACHE["server_port"] = port
        _CACHE["server_model"] = model_path
        _CACHE["server_gpu_sig"] = gpu_sig

        for attempt in range(120):
            try:
                r = requests.get(f"http://127.0.0.1:{port}/health", timeout=2)
                if r.status_code == 200:
                    print(f"[LLM] llama-server ready on port {port}")
                    return port
            except Exception:
                if proc.poll() is not None:
                    stdout, stderr = proc.communicate()
                    raise RuntimeError(
                        f"llama-server exited early (code {proc.returncode}).\n"
                        f"STDERR: {stderr[-4000:]}\nSTDOUT: {stdout[-2000:]}"
                    )
            time.sleep(1)

        proc.terminate()
        raise RuntimeError("llama-server did not become ready within 120s")

    @classmethod
    def generate(cls, port, prompt, gen_kwargs, node_id=None):
        payload = {
            "prompt": prompt,
            "n_predict": gen_kwargs.get("max_tokens", 256),
            "temperature": gen_kwargs.get("temperature", 0.7),
            "top_k": gen_kwargs.get("top_k", 40),
            "top_p": gen_kwargs.get("top_p", 0.95),
            "min_p": gen_kwargs.get("min_p", 0.05),
            "repeat_penalty": gen_kwargs.get("repeat_penalty", 1.0),
            "seed": gen_kwargs.get("seed", -1) if gen_kwargs.get("seed", -1) != -1 else None,
            "stream": True,
            "stop": ["User:", "System:"],
        }
        r = requests.post(
            f"http://127.0.0.1:{port}/completion",
            json=payload,
            stream=True,
            timeout=600,
        )
        r.raise_for_status()

        generated_text = ""
        for line in r.iter_lines():
            if not line:
                continue
            line = line.decode("utf-8", errors="replace")
            if line.startswith("data: "):
                data_str = line[6:]
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                    piece = data.get("content", "")
                    generated_text += piece
                    if node_id:
                        _send_stream_chunk(node_id, piece, "gguf_mtp")
                except json.JSONDecodeError:
                    continue
        return generated_text.strip()


# ---------------------------------------------------------------------------
# 4. Node
# ---------------------------------------------------------------------------
class UnifiedLLMNode:
    """
    Unified LLM node with 4 outputs:
      - generated_text : clean text (think/video tags stripped)
      - thinking_text  : extracted reasoning
      - video_script   : extracted video generation prompt
      - status         : ok / error

    Backends: raw_transformers, gguf, gguf_mtp
    Live websocket streaming via stream_websocket flag.
    """

    @classmethod
    def INPUT_TYPES(cls):
        raw_folders = _scan_raw_folders() or ["none_found"]
        gguf_files = _scan_gguf_files() or ["none_found.gguf"]

        return {
            "required": {
                "backend": (["raw_transformers", "gguf", "gguf_mtp"], {"default": "gguf_mtp"}),
                "raw_model": (raw_folders,),
                "gguf_model": (gguf_files,),
                "custom_instruction_template": ("STRING", {
                    "multiline": True,
                    "default": "You are a helpful AI assistant. Always follow user instructions precisely."
                }),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "Goku and vegeta fighting and doing their iconic moves..."
                }),

                # Shared generation args
                "max_length": ("INT", {"default": 8192, "min": 1, "max": 131072}),
                "temperature": ("FLOAT", {"default": 0.70, "min": 0.0, "max": 2.0, "step": 0.01}),
                "top_k": ("INT", {"default": 64, "min": 0, "max": 1000}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_p": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01}),
                "repetition_penalty": ("FLOAT", {"default": 1.05, "min": 0.0, "max": 5.0, "step": 0.01}),
                "seed": ("INT", {"default": 987656789, "min": -1, "max": 0xffffffffffffffff}),

                # Backend-specific
                "gpu_layers_gguf": ("INT", {"default": -1, "min": -1, "max": 256}),
                "gguf_context_length": ("INT", {"default": 8192, "min": 256, "max": 131072}),
                "n_batch": ("INT", {"default": 2048, "min": 1, "max": 32768}),
                "n_ubatch": ("INT", {"default": 512, "min": 1, "max": 32768}),
                "flash_attn": ("BOOLEAN", {"default": True}),

                # Multi-GPU
                "raw_gpu_strategy": (["auto_balanced", "single_gpu", "manual_split"], {"default": "auto_balanced"}),
                "raw_single_gpu_id": ("INT", {"default": 0, "min": 0, "max": 15}),
                "raw_manual_max_memory_gb": ("STRING", {"default": "0:14,1:14", "multiline": False}),
                "gguf_split_mode": (["layer", "row", "single_gpu_only"], {"default": "layer"}),
                "gguf_tensor_split": ("STRING", {"default": "", "multiline": False}),
                "gguf_main_gpu": ("INT", {"default": 0, "min": 0, "max": 15}),

                # MTP (gguf_mtp only)
                "mtp_enabled": ("BOOLEAN", {"default": True}),
                "mtp_draft_tokens": ("INT", {"default": 2, "min": 1, "max": 8}),
                "mtp_draft_min_p": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.01}),

                # Server path (gguf_mtp only)
                "llama_server_path": ("STRING", {"default": "llama-server"}),

                # Output behavior
                "thinking": ("BOOLEAN", {"default": True}),
                "strip_think_tags_from_output": ("BOOLEAN", {"default": False}),
                "use_chat_template_raw": ("BOOLEAN", {"default": True}),
                "stream_websocket": ("BOOLEAN", {"default": False}),
                "unload_after_generation": ("BOOLEAN", {"default": False}),

                # File saving
                "save_to_file": ("BOOLEAN", {"default": False}),
                "user_specified_save_folder": ("STRING", {"default": "C:/LLM_Outputs/"}),
            },
            "optional": {
                "image": ("IMAGE",),
                "video": ("VIDEO",),
                "audio": ("AUDIO",),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("generated_text", "thinking_text", "video_script", "status")
    FUNCTION = "generate_unified_text"
    CATEGORY = "LLM"

    # ------------------------------------------------------------------
    # VRAM management
    # ------------------------------------------------------------------
    def _free_raw(self):
        if _CACHE["raw_model"] is not None:
            print("[LLM] Freeing raw_transformers model from VRAM...")
            del _CACHE["raw_model"]
            del _CACHE["raw_tokenizer"]
            for k in ["raw_model", "raw_tokenizer", "raw_path", "raw_gpu_signature"]:
                _CACHE[k] = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _free_gguf(self):
        if _CACHE["gguf_model"] is not None:
            print("[LLM] Freeing gguf model from VRAM...")
            del _CACHE["gguf_model"]
            for k in ["gguf_model", "gguf_path", "gguf_ctx", "gguf_ngl", "gguf_gpu_signature"]:
                _CACHE[k] = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _free_server(self):
        _LlamaServerManager.stop()

    def clear_alternate_backend(self, active_backend):
        if active_backend == "gguf":
            self._free_raw(); self._free_server()
        elif active_backend == "raw_transformers":
            self._free_gguf(); self._free_server()
        elif active_backend == "gguf_mtp":
            self._free_raw(); self._free_gguf()

    # ------------------------------------------------------------------
    # Multimodal context
    # ------------------------------------------------------------------
    def _summarize_tensor(self, name, tensor):
        try:
            shape = tuple(tensor.shape)
            dtype = str(tensor.dtype)
            return f"[{name} attached: shape={shape}, dtype={dtype} - note: this backend does not caption media, treat as context only]"
        except Exception:
            return f"[{name} attached]"

    def _build_context_prefix(self, image, video, audio):
        parts = []
        if image is not None:
            parts.append(self._summarize_tensor("Image", image))
        if video is not None:
            parts.append(self._summarize_tensor("Video", video))
        if audio is not None:
            parts.append(self._summarize_tensor("Audio", audio))
        return ("\n".join(parts) + "\n\n") if parts else ""

    # ------------------------------------------------------------------
    # Text extraction helpers
    # ------------------------------------------------------------------
    def _extract_thinking(self, text):
        """Extract content from think tags."""
        matches = THINK_TAG_RE.findall(text)
        if not matches:
            return ""
        # Clean up the tags from the matched content
        cleaned = []
        for m in matches:
            # Remove opening and closing tags
            m = re.sub(r"^(?:<think.*?>|\\think|\s\\think)\s*", "", m, flags=re.IGNORECASE)
            m = re.sub(r"(?:</think\s*>|\\end|\s\\end)\s*$", "", m, flags=re.IGNORECASE)
            cleaned.append(m.strip())
        return "\n\n".join(cleaned)

    def _extract_video(self, text):
        """Extract content from <video> tags."""
        matches = VIDEO_TAG_RE.findall(text)
        if not matches:
            return ""
        return "\n\n".join(m.strip() for m in matches)

    def _clean_text(self, text):
        """Remove think and video tags from main output."""
        text = VIDEO_TAG_RE.sub("", text)
        text = THINK_TAG_RE.sub("", text)
        return text.strip()

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def generate_unified_text(self, backend, raw_model, gguf_model, custom_instruction_template, prompt,
                               max_length, temperature, top_k, top_p, min_p, repetition_penalty, seed,
                               gpu_layers_gguf, gguf_context_length, n_batch, n_ubatch, flash_attn,
                               raw_gpu_strategy, raw_single_gpu_id, raw_manual_max_memory_gb,
                               gguf_split_mode, gguf_tensor_split, gguf_main_gpu,
                               mtp_enabled, mtp_draft_tokens, mtp_draft_min_p,
                               llama_server_path,
                               thinking, strip_think_tags_from_output,
                               use_chat_template_raw, stream_websocket, unload_after_generation,
                               save_to_file, user_specified_save_folder,
                               image=None, video=None, audio=None):

        # Get node ID for websocket streaming
        node_id = getattr(self, "id", None)

        with _LOCK:
            try:
                prefix = self._build_context_prefix(image, video, audio)
                full_prompt = prefix + prompt

                instruction = custom_instruction_template
                if thinking:
                    instruction += ("\nThink step-by-step. Put your reasoning inside <think> and </think> tags. "
                                    "If you generate a video description, wrap it inside <video> and </video> tags.")

                self.clear_alternate_backend(backend)

                if backend == "raw_transformers":
                    raw_text, status = self._run_raw(
                        raw_model, instruction, full_prompt, max_length, temperature, top_k, top_p,
                        min_p, repetition_penalty, seed, use_chat_template_raw,
                        raw_gpu_strategy, raw_single_gpu_id, raw_manual_max_memory_gb,
                        stream_websocket, node_id
                    )
                elif backend == "gguf":
                    raw_text, status = self._run_gguf(
                        gguf_model, instruction, full_prompt, max_length, temperature, top_k, top_p,
                        min_p, repetition_penalty, seed, gpu_layers_gguf, gguf_context_length,
                        n_batch, n_ubatch, flash_attn,
                        gguf_split_mode, gguf_tensor_split, gguf_main_gpu,
                        stream_websocket, node_id
                    )
                elif backend == "gguf_mtp":
                    raw_text, status = self._run_gguf_mtp(
                        gguf_model, instruction, full_prompt, max_length, temperature, top_k, top_p,
                        min_p, repetition_penalty, seed, gpu_layers_gguf, gguf_context_length,
                        n_batch, n_ubatch, flash_attn,
                        gguf_split_mode, gguf_tensor_split, gguf_main_gpu,
                        mtp_enabled, mtp_draft_tokens, mtp_draft_min_p,
                        llama_server_path, stream_websocket, node_id
                    )
                else:
                    return ("", "", "", f"Error: unknown backend '{backend}'")

                if raw_text.startswith("Error:"):
                    return ("", "", "", raw_text)

                # Extract components
                thinking_text = self._extract_thinking(raw_text)
                video_script = self._extract_video(raw_text)
                generated_text = self._clean_text(raw_text)

                # Legacy option: if user explicitly wants think tags stripped from main output
                if strip_think_tags_from_output and not generated_text:
                    generated_text = THINK_TAG_RE.sub("", raw_text).strip()

                if save_to_file and user_specified_save_folder.strip():
                    self._save_output(user_specified_save_folder, prompt, generated_text, thinking_text, video_script)

                if unload_after_generation:
                    self._free_raw()
                    self._free_gguf()
                    self._free_server()

                return (generated_text, thinking_text, video_script, status)

            except Exception as e:
                err = f"Error: {type(e).__name__}: {e}"
                print(f"[LLM] Exception during generation:\n{traceback.format_exc()}")
                return ("", "", "", err)

    # ------------------------------------------------------------------
    # raw_transformers backend
    # ------------------------------------------------------------------
    def _parse_max_memory(self, spec_str, n_gpus):
        max_memory = {}
        if not spec_str or not spec_str.strip():
            return max_memory
        for part in spec_str.split(","):
            part = part.strip()
            if not part or ":" not in part:
                continue
            gpu_id_str, gb_str = part.split(":", 1)
            try:
                gpu_id = int(gpu_id_str.strip())
                gb = float(gb_str.strip())
                if gb > 0:
                    max_memory[gpu_id] = f"{gb}GiB"
            except ValueError:
                continue
        max_memory["cpu"] = "48GiB"
        return max_memory

    def _build_raw_device_map_kwargs(self, strategy, single_gpu_id, manual_mem_spec):
        n_gpus = _gpu_count()
        common = {
            "low_cpu_mem_usage": True,
            "offload_folder": os.path.join(raw_models_dir, "offload")
        }

        if n_gpus == 0:
            print("[LLM] No CUDA GPUs detected - raw_transformers will run on CPU.")
            return {**common, "device_map": "cpu"}, "cpu"

        if strategy == "single_gpu":
            if single_gpu_id >= n_gpus:
                single_gpu_id = 0
            return {**common, "device_map": {"": f"cuda:{single_gpu_id}"}}, f"single:{single_gpu_id}"

        if strategy == "manual_split":
            if not ACCELERATE_AVAILABLE:
                print("[LLM] accelerate not installed; falling back to device_map='auto'.")
                return {**common, "device_map": "auto"}, "auto_fallback"
            max_memory = self._parse_max_memory(manual_mem_spec, n_gpus)
            if not max_memory or len(max_memory) <= 1:
                print("[LLM] Could not parse raw_manual_max_memory_gb, falling back to device_map='auto'.")
                return {**common, "device_map": "auto"}, "auto_fallback"
            return {**common, "device_map": "auto", "max_memory": max_memory}, f"manual:{manual_mem_spec}"

        if n_gpus > 1 and not ACCELERATE_AVAILABLE:
            print("[LLM] Warning: multiple GPUs but 'accelerate' not installed. Run: pip install accelerate")
        return {**common, "device_map": "auto"}, "auto_balanced"

    def _run_raw(self, raw_model, instruction, prompt, max_length, temperature, top_k, top_p,
                 min_p, repetition_penalty, seed, use_chat_template_raw,
                 raw_gpu_strategy, raw_single_gpu_id, raw_manual_max_memory_gb,
                 stream_websocket, node_id):

        if not TRANSFORMERS_AVAILABLE:
            return ("Error: transformers is not installed. Run: pip install transformers accelerate", "error")
        if raw_model in (None, "none_found"):
            return (f"Error: no raw model found in {raw_models_dir}", "error")

        model_path = os.path.join(raw_models_dir, raw_model)
        if not os.path.isdir(model_path):
            return (f"Error: model folder not found: {model_path}", "error")

        device_kwargs, gpu_signature = self._build_raw_device_map_kwargs(
            raw_gpu_strategy, raw_single_gpu_id, raw_manual_max_memory_gb
        )

        needs_reload = (_CACHE["raw_path"] != model_path or _CACHE["raw_gpu_signature"] != gpu_signature)

        if needs_reload:
            print(f"[LLM] Loading raw_transformers model from {model_path} "
                  f"(gpu_strategy={raw_gpu_strategy}, signature={gpu_signature}) ...")
            try:
                self._free_raw()
                _CACHE["raw_tokenizer"] = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
                _CACHE["raw_model"] = AutoModelForCausalLM.from_pretrained(
                    model_path, torch_dtype="auto", trust_remote_code=True, **device_kwargs
                )
                _CACHE["raw_path"] = model_path
                _CACHE["raw_gpu_signature"] = gpu_signature
                if hasattr(_CACHE["raw_model"], "hf_device_map"):
                    print(f"[LLM] Device map: {_CACHE['raw_model'].hf_device_map}")
            except Exception as e:
                _CACHE["raw_path"] = None
                _CACHE["raw_gpu_signature"] = None
                return (f"Error: failed to load raw model: {e}", "error")

        tokenizer = _CACHE["raw_tokenizer"]
        model = _CACHE["raw_model"]

        if use_chat_template_raw and hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            messages = []
            if instruction.strip():
                messages.append({"role": "system", "content": instruction.strip()})
            messages.append({"role": "user", "content": prompt})
            formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            sys_prompt = f"System: {instruction}\n\n" if instruction.strip() else ""
            formatted_prompt = f"{sys_prompt}User: {prompt}\n\nAssistant:"

        inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
        torch.manual_seed(seed if seed != -1 else int(time.time()))

        gen_kwargs = dict(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=max_length,
            do_sample=temperature > 0.0,
            temperature=max(temperature, 1e-5),
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        if version.parse(transformers.__version__) >= version.parse("4.43.0"):
            gen_kwargs["min_p"] = min_p

        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs["streamer"] = streamer

        thread = threading.Thread(target=model.generate, kwargs=gen_kwargs)
        thread.start()

        generated_text = ""
        pbar = tqdm(total=max_length, desc="raw_transformers generating", unit="tok",
                    bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{rate_fmt}]')
        for chunk in streamer:
            generated_text += chunk
            pbar.update(1)
            if stream_websocket and node_id:
                _send_stream_chunk(node_id, chunk, "raw_transformers")
        pbar.close()
        thread.join()

        return (generated_text, "ok")

    # ------------------------------------------------------------------
    # gguf backend (llama-cpp-python)
    # ------------------------------------------------------------------
    def _parse_tensor_split(self, spec_str, n_gpus):
        spec_str = (spec_str or "").strip()
        if not spec_str:
            return None
        try:
            ratios = [float(x.strip()) for x in spec_str.split(",") if x.strip() != ""]
        except ValueError:
            print(f"[LLM] Could not parse gguf_tensor_split='{spec_str}', ignoring.")
            return None
        if not ratios:
            return None
        return ratios

    def _run_gguf(self, gguf_model, instruction, prompt, max_length, temperature, top_k, top_p,
                  min_p, repetition_penalty, seed, gpu_layers_gguf, gguf_context_length,
                  n_batch, n_ubatch, flash_attn,
                  gguf_split_mode, gguf_tensor_split, gguf_main_gpu,
                  stream_websocket, node_id):

        if not LLAMA_CPP_AVAILABLE:
            return ("Error: llama-cpp-python is not installed. Run: pip install llama-cpp-python", "error")
        if gguf_model in (None, "none_found.gguf"):
            return (f"Error: no GGUF model found in {gguf_models_dir}", "error")

        model_path = os.path.join(gguf_models_dir, gguf_model)
        if not os.path.isfile(model_path):
            return (f"Error: GGUF file not found: {model_path}", "error")

        n_gpus = _gpu_count()
        if gpu_layers_gguf != 0 and n_gpus > 0 and not _llama_cpp_has_cuda():
            print("[LLM] Warning: llama-cpp-python does not appear to be built with CUDA/GPU support. "
                  "GPU layers will silently run on CPU.")

        tensor_split = self._parse_tensor_split(gguf_tensor_split, n_gpus)
        split_mode_map = {"single_gpu_only": 0, "layer": 1, "row": 2}
        split_mode_val = split_mode_map.get(gguf_split_mode, 1)

        gpu_signature = (
            f"ngl={gpu_layers_gguf}|ctx={gguf_context_length}"
            f"|split={gguf_split_mode}|ts={tensor_split}|main={gguf_main_gpu}"
            f"|batch={n_batch}|ubatch={n_ubatch}|fa={flash_attn}"
        )

        needs_reload = (
            _CACHE["gguf_path"] != model_path
            or _CACHE["gguf_ctx"] != gguf_context_length
            or _CACHE["gguf_ngl"] != gpu_layers_gguf
            or _CACHE["gguf_gpu_signature"] != gpu_signature
        )
        if needs_reload:
            print(f"[LLM] Loading GGUF model from {model_path} "
                  f"(n_ctx={gguf_context_length}, n_gpu_layers={gpu_layers_gguf}, "
                  f"split_mode={gguf_split_mode}, tensor_split={tensor_split}, main_gpu={gguf_main_gpu}) ...")
            try:
                self._free_gguf()
                llama_kwargs = dict(
                    model_path=model_path,
                    n_gpu_layers=gpu_layers_gguf,
                    n_ctx=gguf_context_length,
                    n_batch=n_batch,
                    n_ubatch=n_ubatch,
                    split_mode=split_mode_val,
                    main_gpu=gguf_main_gpu,
                    flash_attn=flash_attn,
                    verbose=False,
                )
                if tensor_split is not None:
                    llama_kwargs["tensor_split"] = tensor_split

                _CACHE["gguf_model"] = Llama(**llama_kwargs)
                _CACHE["gguf_path"] = model_path
                _CACHE["gguf_ctx"] = gguf_context_length
                _CACHE["gguf_ngl"] = gpu_layers_gguf
                _CACHE["gguf_gpu_signature"] = gpu_signature
            except Exception as e:
                _CACHE["gguf_path"] = None
                _CACHE["gguf_gpu_signature"] = None
                return (f"Error: failed to load GGUF model: {e}", "error")

        llm = _CACHE["gguf_model"]
        sys_prompt = f"System: {instruction}\n\n" if instruction.strip() else ""
        formatted_prompt = f"{sys_prompt}User: {prompt}\n\nAssistant:"

        try:
            stream = llm(
                formatted_prompt,
                max_tokens=max_length,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                repeat_penalty=repetition_penalty,
                seed=seed if seed != -1 else None,
                stop=["User:", "System:"],
                echo=False,
                stream=True,
            )
        except Exception as e:
            return (f"Error: generation failed: {e}", "error")

        generated_text = ""
        pbar = tqdm(total=max_length, desc="gguf generating", unit="tok",
                    bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{rate_fmt}]')
        for chunk in stream:
            piece = chunk["choices"][0]["text"]
            generated_text += piece
            pbar.update(1)
            if stream_websocket and node_id:
                _send_stream_chunk(node_id, piece, "gguf")
        pbar.close()

        return (generated_text, "ok")

    # ------------------------------------------------------------------
    # gguf_mtp backend (llama-server subprocess)
    # ------------------------------------------------------------------
    def _run_gguf_mtp(self, gguf_model, instruction, prompt, max_length, temperature, top_k, top_p,
                      min_p, repetition_penalty, seed, gpu_layers_gguf, gguf_context_length,
                      n_batch, n_ubatch, flash_attn,
                      gguf_split_mode, gguf_tensor_split, gguf_main_gpu,
                      mtp_enabled, mtp_draft_tokens, mtp_draft_min_p,
                      llama_server_path, stream_websocket, node_id):

        if gguf_model in (None, "none_found.gguf"):
            return (f"Error: no GGUF model found in {gguf_models_dir}", "error")

        model_path = os.path.join(gguf_models_dir, gguf_model)
        if not os.path.isfile(model_path):
            return (f"Error: GGUF file not found: {model_path}", "error")

        server_exe = llama_server_path.strip() or "llama-server"
        if not shutil.which(server_exe):
            return (
                f"Error: '{server_exe}' not found in PATH. "
                f"Download pre-built binaries from https://github.com/ggml-org/llama.cpp/releases "
                f"or https://github.com/ai-dock/llama.cpp-cuda/releases and add to PATH.",
                "error"
            )

        args = [
            "-c", str(gguf_context_length),
            "-ngl", str(gpu_layers_gguf),
            "-b", str(n_batch),
            "-ub", str(n_ubatch),
        ]
        if flash_attn:
            args.extend(["-fa", "on"])

        n_gpus = _gpu_count()
        if n_gpus > 1 and gguf_split_mode != "single_gpu_only":
            split_mode_val = {"layer": 1, "row": 2}.get(gguf_split_mode, 1)
            args.extend(["--split-mode", str(split_mode_val)])
            if gguf_tensor_split.strip():
                args.extend(["--tensor-split", gguf_tensor_split.strip()])
            args.extend(["--main-gpu", str(gguf_main_gpu)])
        elif n_gpus > 0 and gguf_split_mode == "single_gpu_only":
            args.extend(["--split-mode", "0"])

        if mtp_enabled:
            args.extend([
                "--spec-type", "draft-mtp",
                "--spec-draft-n-max", str(mtp_draft_tokens),
                "--spec-draft-p-min", str(mtp_draft_min_p),
            ])

        try:
            port = _LlamaServerManager.start(model_path, server_exe, args)
        except Exception as e:
            return (f"Error: failed to start llama-server: {e}", "error")

        sys_prompt = f"System: {instruction}\n\n" if instruction.strip() else ""
        formatted_prompt = f"{sys_prompt}User: {prompt}\n\nAssistant:"

        try:
            gen_kwargs = {
                "max_tokens": max_length,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "min_p": min_p,
                "repeat_penalty": repetition_penalty,
                "seed": seed,
            }
            generated_text = _LlamaServerManager.generate(port, formatted_prompt, gen_kwargs, node_id=node_id)
            status = "ok"
        except Exception as e:
            return (f"Error: llama-server generation failed: {e}", "error")

        return (generated_text, status)

    # ------------------------------------------------------------------
    # File saving
    # ------------------------------------------------------------------
    def _save_output(self, folder, prompt, generated_text, thinking_text, video_script):
        try:
            os.makedirs(folder, exist_ok=True)
            file_name = f"LLM_output_{int(time.time())}.txt"
            save_path = os.path.join(folder, file_name)
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(f"--- Prompt ---\n{prompt}\n\n")
                f.write(f"--- Generated Text ---\n{generated_text}\n\n")
                f.write(f"--- Thinking ---\n{thinking_text}\n\n")
                f.write(f"--- Video Script ---\n{video_script}\n")
            print(f"[LLM] Output saved to: {save_path}")
        except Exception as e:
            print(f"[LLM] Error saving output to '{folder}': {e}")


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------
NODE_CLASS_MAPPINGS = {
    "UnifiedLLMNode": UnifiedLLMNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "UnifiedLLMNode": "Unified LLM (Raw & GGUF + MTP + 4-Out)"
}