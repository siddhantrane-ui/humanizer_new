"""
Merge the saved LoRA adapter into the base model and export to GGUF.

Run this as a SEPARATE process after finetune.py completes.
Starting a new process clears GPU memory from training, which is required
for the base model to reload cleanly for merging.

Steps:
  1. Load LoRA adapter from humanizer_final/  (saved by finetune.py)
  2. Merge adapter into base weights
  3. Save merged model to humanizer_merged/
  4. Export GGUF to models_gguf/
"""

import gc
import os
import yaml
import torch
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template

# ── Windows compatibility ──────────────────────────────────────────────────────
os.environ["XFORMERS_DISABLED"] = "1"
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
# ──────────────────────────────────────────────────────────────────────────────

# ── Load params ────────────────────────────────────────────────────────────────
with open("params.yaml") as f:
    _p = yaml.safe_load(f)

ft = _p["finetune"]

ADAPTER_DIR  = "humanizer_final"
MERGED_DIR   = ft["merged_dir"]
GGUF_DIR     = ft["gguf_dir"]
QUANT_METHOD = ft["quantization_method"]
MAX_SEQ_LEN  = ft["max_seq_length"]

# Keep HuggingFace cache off the system drive
cache_dir = os.path.join(os.getcwd(), "model_cache")
os.makedirs(cache_dir, exist_ok=True)
os.environ["HF_HOME"]             = cache_dir
os.environ["TRANSFORMERS_CACHE"]  = cache_dir
os.environ["TORCH_HOME"]          = cache_dir
# ──────────────────────────────────────────────────────────────────────────────


# ── Step 1: Load adapter in fp16 (no 4-bit — needed for clean merge) ──────────
print(f"Loading adapter from {ADAPTER_DIR}/ ...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name          = ADAPTER_DIR,
    max_seq_length      = MAX_SEQ_LEN,
    load_in_4bit        = False,        # full precision for merging
    dtype               = torch.float16,
    attn_implementation = "eager",
)
tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")
print("Adapter loaded.")


# ── Step 2: Save merged model ──────────────────────────────────────────────────
os.makedirs(MERGED_DIR, exist_ok=True)
print(f"Merging and saving to {MERGED_DIR}/ ...")
model.save_pretrained_merged(MERGED_DIR, tokenizer, save_method="merged_16bit")
print("Merged model saved.")


# ── Step 3: Export to GGUF ────────────────────────────────────────────────────
gc.collect()
torch.cuda.empty_cache()

os.makedirs(GGUF_DIR, exist_ok=True)
print(f"Exporting GGUF ({QUANT_METHOD}) → {GGUF_DIR}/ ...")
model.save_pretrained_gguf(GGUF_DIR, tokenizer, quantization_method=QUANT_METHOD)
print(f"GGUF saved to {GGUF_DIR}/")
print("Done!")
