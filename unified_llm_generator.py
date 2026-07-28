import os
import time
import torch
import folder_paths
from tqdm import tqdm

# --- Transformers Imports ---
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from packaging import version
    import transformers
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    print("⚠️ [LLM] Transformers library is missing.")
    TRANSFORMERS_AVAILABLE = False

# --- Llama.cpp Imports ---
try:
    from llama_cpp import Llama
    LLAMA_CPP_AVAILABLE = True
except ImportError:
    print("⚠️ [LLM] llama-cpp-python is missing.")
    LLAMA_CPP_AVAILABLE = False

# 1. Register paths
raw_models_dir = os.path.join(folder_paths.models_dir, "llm", "raw")
gguf_models_dir = os.path.join(folder_paths.models_dir, "llm", "gguf")
os.makedirs(raw_models_dir, exist_ok=True)
os.makedirs(gguf_models_dir, exist_ok=True)

folder_paths.add_model_folder_path("llm_raw", raw_models_dir)
folder_paths.add_model_folder_path("llm_gguf", gguf_models_dir)

# 2. Global Caches to manage VRAM switching
_CACHED_RAW_MODEL_PATH = None
_CACHED_RAW_MODEL = None
_CACHED_RAW_TOKENIZER = None

_CACHED_GGUF_MODEL_PATH = None
_CACHED_GGUF_MODEL = None

class UnifiedLLMNode:
    @classmethod
    def INPUT_TYPES(cls):
        # Scan directories
        raw_folders = [f for f in os.listdir(raw_models_dir) if os.path.isdir(os.path.join(raw_models_dir, f))] if os.path.exists(raw_models_dir) else []
        gguf_files = [f for f in os.listdir(gguf_models_dir) if f.endswith('.gguf')] if os.path.exists(gguf_models_dir) else []
        
        if not raw_folders: raw_folders = ["none_found"]
        if not gguf_files: gguf_files = ["none_found.gguf"]

        return {
            "required": {
                "backend": (["raw_transformers", "gguf"], {"default": "gguf"}),
                "raw_model": (raw_folders, ),
                "gguf_model": (gguf_files, ),
                "custom_instruction_template": ("STRING", {"multiline": True, "default": "You are a helpful AI assistant. Always follow user instructions precisely."}),
                "prompt": ("STRING", {"multiline": True, "default": "Goku and vegeta fighting and doing their iconic moves..."}),
                
                # Shared Generation Args
                "max_length": ("INT", {"default": 8192, "min": 1, "max": 131072}),
                "temperature": ("FLOAT", {"default": 0.70, "min": 0.0, "max": 2.0, "step": 0.01}),
                "top_k": ("INT", {"default": 64, "min": 0, "max": 1000}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_p": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01}),
                "repetition_penalty": ("FLOAT", {"default": 1.05, "min": 0.0, "max": 5.0, "step": 0.01}),
                "seed": ("INT", {"default": 987656789, "min": -1, "max": 0xffffffffffffffff}),
                
                # Backend-Specific Toggles
                "gpu_layers_gguf": ("INT", {"default": -1, "min": -1, "max": 256}),
                "thinking": ("BOOLEAN", {"default": True}),
                "use_chat_template_raw": ("BOOLEAN", {"default": True}),
                
                # File Saving Output (Saves to user-specified folder)
                "save_to_file": ("BOOLEAN", {"default": False}),
                "user_specified_save_folder": ("STRING", {"default": "C:/LLM_Outputs/"}), 
            },
            "optional": {
                # These expect STRING inputs (text/paths/base64 strings), not raw multidimensional tensors
                "image": ("STRING", {"forceInput": True}),
                "video": ("STRING", {"forceInput": True}),
                "audio": ("STRING", {"forceInput": True}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("generated_text",)
    FUNCTION = "generate_unified_text"
    CATEGORY = "LLM"

    def clear_alternate_backend(self, active_backend):
        """Frees up VRAM by wiping the inactive backend from cache sequentially."""
        global _CACHED_RAW_MODEL, _CACHED_RAW_TOKENIZER, _CACHED_RAW_MODEL_PATH
        global _CACHED_GGUF_MODEL, _CACHED_GGUF_MODEL_PATH

        if active_backend == "gguf":
            if _CACHED_RAW_MODEL is not None:
                print("🧹 [LLM] Freeing Raw Model VRAM...")
                del _CACHED_RAW_MODEL
                del _CACHED_RAW_TOKENIZER
                _CACHED_RAW_MODEL = None
                _CACHED_RAW_TOKENIZER = None
                _CACHED_RAW_MODEL_PATH = None
                torch.cuda.empty_cache()
                
        elif active_backend == "raw_transformers":
            if _CACHED_GGUF_MODEL is not None:
                print("🧹 [LLM] Freeing GGUF Model VRAM...")
                del _CACHED_GGUF_MODEL
                _CACHED_GGUF_MODEL = None
                _CACHED_GGUF_MODEL_PATH = None
                torch.cuda.empty_cache()

    def generate_unified_text(self, backend, raw_model, gguf_model, custom_instruction_template, prompt, 
                              max_length, temperature, top_k, top_p, min_p, repetition_penalty, seed, 
                              gpu_layers_gguf, thinking, use_chat_template_raw, 
                              save_to_file, user_specified_save_folder,
                              image=None, video=None, audio=None):
        
        # 1. Compile Multimodal Text Context
        context_parts = []
        if image: context_parts.append(f"[Image Data]: {image}")
        if video: context_parts.append(f"[Video Data]: {video}")
        if audio: context_parts.append(f"[Audio Data]: {audio}")
        
        if context_parts:
            prompt = "\n".join(context_parts) + "\n\n" + prompt

        # 2. Apply Thinking Tags & Templates
        if thinking:
            custom_instruction_template += "\nThink step-by-step. Put your reasoning inside <think> and </think> tags."

        self.clear_alternate_backend(backend)
        generated_text = ""

        # ==========================================
        # EXECUTION BLOCK (Strictly Sequential with tqdm)
        # ==========================================
        for _ in tqdm(range(1), desc=f"🚀 Processing {backend.upper()} generation", bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt}'):
            
            if backend == "raw_transformers":
                if not TRANSFORMERS_AVAILABLE or raw_model == "none_found":
                    return ("Error: Transformers missing or no raw model found.", )
                
                model_path = os.path.join(raw_models_dir, raw_model)
                global _CACHED_RAW_MODEL, _CACHED_RAW_TOKENIZER, _CACHED_RAW_MODEL_PATH
                
                if _CACHED_RAW_MODEL_PATH != model_path:
                    print(f"\n📦 Loading Raw Model from {model_path}...")
                    _CACHED_RAW_TOKENIZER = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
                    _CACHED_RAW_MODEL = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto", torch_dtype="auto", trust_remote_code=True)
                    _CACHED_RAW_MODEL_PATH = model_path
                    
                tokenizer = _CACHED_RAW_TOKENIZER
                model = _CACHED_RAW_MODEL

                if use_chat_template_raw and hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
                    messages = []
                    if custom_instruction_template.strip():
                        messages.append({"role": "system", "content": custom_instruction_template.strip()})
                    messages.append({"role": "user", "content": prompt})
                    formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                else:
                    sys_prompt = f"System: {custom_instruction_template}\n\n" if custom_instruction_template.strip() else ""
                    formatted_prompt = f"{sys_prompt}User: {prompt}\n\nAssistant:"

                inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
                torch.manual_seed(seed if seed != -1 else int(time.time()))
                
                gen_kwargs = {
                    "input_ids": inputs.input_ids,
                    "attention_mask": inputs.attention_mask,
                    "max_new_tokens": max_length,
                    "do_sample": True,
                    "temperature": temperature,
                    "top_k": top_k,
                    "top_p": top_p,
                    "repetition_penalty": repetition_penalty,
                }
                if version.parse(transformers.__version__) >= version.parse("4.43.0"):
                    gen_kwargs["min_p"] = min_p

                with torch.no_grad():
                    outputs = model.generate(**gen_kwargs)
                    
                input_length = inputs.input_ids.shape[1]
                generated_text = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)

            elif backend == "gguf":
                if not LLAMA_CPP_AVAILABLE or gguf_model == "none_found.gguf":
                    return ("Error: llama-cpp-python missing or no GGUF model found.", )
                    
                model_path = os.path.join(gguf_models_dir, gguf_model)
                global _CACHED_GGUF_MODEL, _CACHED_GGUF_MODEL_PATH

                if _CACHED_GGUF_MODEL_PATH != model_path:
                    print(f"\n🦙 Loading GGUF from {model_path}...")
                    _CACHED_GGUF_MODEL = Llama(model_path=model_path, n_gpu_layers=gpu_layers_gguf, n_ctx=0, verbose=False)
                    _CACHED_GGUF_MODEL_PATH = model_path
                    
                llm = _CACHED_GGUF_MODEL
                sys_prompt = f"System: {custom_instruction_template}\n\n" if custom_instruction_template.strip() else ""
                formatted_prompt = f"{sys_prompt}User: {prompt}\n\nAssistant:"

                response = llm(
                    formatted_prompt,
                    max_tokens=max_length,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    min_p=min_p,
                    repeat_penalty=repetition_penalty,
                    seed=seed if seed != -1 else None,
                    stop=["User:", "System:"],
                    echo=False
                )
                generated_text = response["choices"][0]["text"].strip()

        # ==========================================
        # FILE SAVING LOGIC (User-specified folder)
        # ==========================================
        if save_to_file and user_specified_save_folder.strip():
            try:
                os.makedirs(user_specified_save_folder, exist_ok=True)
                file_name = f"LLM_output_{int(time.time())}.txt"
                save_path = os.path.join(user_specified_save_folder, file_name)
                
                with open(save_path, "w", encoding="utf-8") as f:
                    f.write(f"--- Prompt ---\n{prompt}\n\n--- Generated Text ---\n{generated_text}\n")
                print(f"✅ [LLM] Output saved successfully to: {save_path}")
            except Exception as e:
                print(f"❌ [LLM] Error saving to custom folder: {e}")

        return (generated_text, )

# Register Node
NODE_CLASS_MAPPINGS = {
    "UnifiedLLMNode": UnifiedLLMNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "UnifiedLLMNode": "Unified LLM (Raw & GGUF)"
}