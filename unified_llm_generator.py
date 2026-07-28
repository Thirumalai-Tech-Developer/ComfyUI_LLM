import os
import re
import gc
import time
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

import threading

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
# 2. Global model cache (one raw + one gguf resident at a time)
# ---------------------------------------------------------------------------
_CACHE = {
    "raw_path": None,
    "raw_model": None,
    "raw_tokenizer": None,
    "gguf_path": None,
    "gguf_model": None,
    "gguf_ctx": None,
    "gguf_ngl": None,
}

_LOCK = threading.Lock()  # avoid two generations stepping on the cache at once

THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class UnifiedLLMNode:
    """
    Unified LLM node supporting two backends:
      - raw_transformers : any HF causal-LM folder placed in models/llm/raw/<name>/
      - gguf              : any .gguf file placed in models/llm/gguf/

    Improvements over the base version:
      - Live folder re-scan each time the node UI is refreshed (via INPUT_TYPES),
        so newly dropped-in models show up without a full ComfyUI restart in most
        front-ends that re-request node defs (drag a new node / refresh browser).
      - Defensive error handling: failures return a readable error string instead
        of throwing and killing the queue.
      - Token streaming with live tqdm token/sec counter for both backends.
      - Optional automatic stripping of <think>...</think> blocks from the
        final output (separate from whether thinking was requested).
      - Configurable context length for GGUF (n_ctx) instead of hard-coded 0.
      - Safer multimodal handling: tensors are summarized (shape/dtype), not
        dumped as raw repr() into the prompt text.
      - Automatic VRAM release for the backend you're NOT using.
      - Model unload option after generation to free VRAM immediately.
    """

    @classmethod
    def INPUT_TYPES(cls):
        raw_folders = _scan_raw_folders() or ["none_found"]
        gguf_files = _scan_gguf_files() or ["none_found.gguf"]

        return {
            "required": {
                "backend": (["raw_transformers", "gguf"], {"default": "gguf"}),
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
                "thinking": ("BOOLEAN", {"default": True}),
                "strip_think_tags_from_output": ("BOOLEAN", {"default": False}),
                "use_chat_template_raw": ("BOOLEAN", {"default": True}),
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

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("generated_text", "status")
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
            _CACHE["raw_model"] = None
            _CACHE["raw_tokenizer"] = None
            _CACHE["raw_path"] = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _free_gguf(self):
        if _CACHE["gguf_model"] is not None:
            print("[LLM] Freeing gguf model from VRAM...")
            del _CACHE["gguf_model"]
            _CACHE["gguf_model"] = None
            _CACHE["gguf_path"] = None
            _CACHE["gguf_ctx"] = None
            _CACHE["gguf_ngl"] = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def clear_alternate_backend(self, active_backend):
        if active_backend == "gguf":
            self._free_raw()
        elif active_backend == "raw_transformers":
            self._free_gguf()

    # ------------------------------------------------------------------
    # Multimodal context summarization (safe placeholders, not raw tensors)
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
    # Main entry point
    # ------------------------------------------------------------------
    def generate_unified_text(self, backend, raw_model, gguf_model, custom_instruction_template, prompt,
                               max_length, temperature, top_k, top_p, min_p, repetition_penalty, seed,
                               gpu_layers_gguf, gguf_context_length, thinking, strip_think_tags_from_output,
                               use_chat_template_raw, unload_after_generation,
                               save_to_file, user_specified_save_folder,
                               image=None, video=None, audio=None):

        with _LOCK:
            try:
                prefix = self._build_context_prefix(image, video, audio)
                full_prompt = prefix + prompt

                instruction = custom_instruction_template
                if thinking:
                    instruction += "\nThink step-by-step. Put your reasoning inside <think> and </think> tags."

                self.clear_alternate_backend(backend)

                if backend == "raw_transformers":
                    generated_text, status = self._run_raw(
                        raw_model, instruction, full_prompt, max_length, temperature, top_k, top_p,
                        min_p, repetition_penalty, seed, use_chat_template_raw
                    )
                elif backend == "gguf":
                    generated_text, status = self._run_gguf(
                        gguf_model, instruction, full_prompt, max_length, temperature, top_k, top_p,
                        min_p, repetition_penalty, seed, gpu_layers_gguf, gguf_context_length
                    )
                else:
                    return (f"Error: unknown backend '{backend}'", "error")

                if generated_text.startswith("Error:"):
                    return (generated_text, "error")

                if strip_think_tags_from_output:
                    generated_text = THINK_TAG_RE.sub("", generated_text).strip()

                if save_to_file and user_specified_save_folder.strip():
                    self._save_output(user_specified_save_folder, prompt, generated_text)

                if unload_after_generation:
                    self._free_raw()
                    self._free_gguf()

                return (generated_text, status)

            except Exception as e:
                err = f"Error: {type(e).__name__}: {e}"
                print(f"[LLM] Exception during generation:\n{traceback.format_exc()}")
                return (err, "error")

    # ------------------------------------------------------------------
    # Backend: raw_transformers
    # ------------------------------------------------------------------
    def _run_raw(self, raw_model, instruction, prompt, max_length, temperature, top_k, top_p,
                 min_p, repetition_penalty, seed, use_chat_template_raw):

        if not TRANSFORMERS_AVAILABLE:
            return ("Error: transformers is not installed. Run: pip install transformers accelerate", "error")
        if raw_model in (None, "none_found"):
            return (f"Error: no raw model found in {raw_models_dir}", "error")

        model_path = os.path.join(raw_models_dir, raw_model)
        if not os.path.isdir(model_path):
            return (f"Error: model folder not found: {model_path}", "error")

        if _CACHE["raw_path"] != model_path:
            print(f"[LLM] Loading raw_transformers model from {model_path} ...")
            try:
                _CACHE["raw_tokenizer"] = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
                _CACHE["raw_model"] = AutoModelForCausalLM.from_pretrained(
                    model_path, device_map="auto", torch_dtype="auto", trust_remote_code=True
                )
                _CACHE["raw_path"] = model_path
            except Exception as e:
                _CACHE["raw_path"] = None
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
        token_count = 0
        for chunk in streamer:
            generated_text += chunk
            token_count += 1
            pbar.update(1)
        pbar.close()
        thread.join()

        return (generated_text.strip(), "ok")

    # ------------------------------------------------------------------
    # Backend: gguf (llama-cpp-python)
    # ------------------------------------------------------------------
    def _run_gguf(self, gguf_model, instruction, prompt, max_length, temperature, top_k, top_p,
                  min_p, repetition_penalty, seed, gpu_layers_gguf, gguf_context_length):

        if not LLAMA_CPP_AVAILABLE:
            return ("Error: llama-cpp-python is not installed. Run: pip install llama-cpp-python", "error")
        if gguf_model in (None, "none_found.gguf"):
            return (f"Error: no GGUF model found in {gguf_models_dir}", "error")

        model_path = os.path.join(gguf_models_dir, gguf_model)
        if not os.path.isfile(model_path):
            return (f"Error: GGUF file not found: {model_path}", "error")

        needs_reload = (
            _CACHE["gguf_path"] != model_path
            or _CACHE["gguf_ctx"] != gguf_context_length
            or _CACHE["gguf_ngl"] != gpu_layers_gguf
        )
        if needs_reload:
            print(f"[LLM] Loading GGUF model from {model_path} (n_ctx={gguf_context_length}, n_gpu_layers={gpu_layers_gguf}) ...")
            try:
                self._free_gguf()
                _CACHE["gguf_model"] = Llama(
                    model_path=model_path,
                    n_gpu_layers=gpu_layers_gguf,
                    n_ctx=gguf_context_length,
                    verbose=False,
                )
                _CACHE["gguf_path"] = model_path
                _CACHE["gguf_ctx"] = gguf_context_length
                _CACHE["gguf_ngl"] = gpu_layers_gguf
            except Exception as e:
                _CACHE["gguf_path"] = None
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
        pbar.close()

        return (generated_text.strip(), "ok")

    # ------------------------------------------------------------------
    # File saving
    # ------------------------------------------------------------------
    def _save_output(self, folder, prompt, generated_text):
        try:
            os.makedirs(folder, exist_ok=True)
            file_name = f"LLM_output_{int(time.time())}.txt"
            save_path = os.path.join(folder, file_name)
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(f"--- Prompt ---\n{prompt}\n\n--- Generated Text ---\n{generated_text}\n")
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
    "UnifiedLLMNode": "Unified LLM (Raw & GGUF)"
}