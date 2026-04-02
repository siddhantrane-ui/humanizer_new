"""
Humanize AI-generated text using the exported GGUF model.
Paste your text into eval.input_text in params.yaml, then run this script.
"""

import glob
import yaml
from llama_cpp import Llama

# ── Load params ────────────────────────────────────────────────────────────────
with open("params.yaml") as f:
    _p = yaml.safe_load(f)

ev = _p["eval"]

GGUF_DIR       = ft.get("gguf_dir", "models_gguf")
MAX_NEW_TOKENS = ev["max_new_tokens"]
TEMPERATURE    = ev["temperature"]
INPUT_TEXT     = (ev.get("input_text") or "").strip()

SYSTEM_PROMPT = (
    "Rewrite the text below to sound naturally human-written. "
    "Keep every fact, argument, and paragraph structure exactly the same. "
    "Do NOT add new information, opinions, or examples. "
    "Do NOT change the stance or meaning. "
    "Only change the phrasing to sound less robotic. "
    "Fix all grammar and punctuation errors. "
    "Output must not be more than 30% longer than the input."
)
# ──────────────────────────────────────────────────────────────────────────────

if not INPUT_TEXT:
    raise ValueError("eval.input_text is empty — paste your AI text into params.yaml first.")

# ── Find and load GGUF ────────────────────────────────────────────────────────
gguf_files = glob.glob(f"{GGUF_DIR}/*.gguf")
if not gguf_files:
    raise FileNotFoundError(f"No .gguf file found in {GGUF_DIR}/  — run finetune.py first.")

gguf_path = gguf_files[0]
print(f"Loading {gguf_path} ...")

llm = Llama(
    model_path = gguf_path,
    n_ctx      = _p["finetune"]["max_seq_length"],
    verbose    = False,
)
print("Model ready.\n")

# ── Run inference ──────────────────────────────────────────────────────────────
response = llm.create_chat_completion(
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": INPUT_TEXT},
    ],
    max_tokens  = MAX_NEW_TOKENS,
    temperature = TEMPERATURE,
)
result = response["choices"][0]["message"]["content"].strip()

# ── Print ──────────────────────────────────────────────────────────────────────
bar = "─" * 72
print("═" * 72)
print("[INPUT]")
print(bar)
print(INPUT_TEXT)
print("\n[HUMANIZED OUTPUT]")
print(bar)
print(result)
