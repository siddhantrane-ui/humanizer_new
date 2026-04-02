"""
Fine-tune Llama-3.2-3B-Instruct on humanizer training pairs using unsloth + LoRA.
Reads all hyperparameters from params.yaml under the `finetune` key.

After this script completes, run merge.py (as a separate process) to
merge the LoRA adapter and export to GGUF.
"""

import os
import yaml
import torch
from datasets import load_dataset
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
from trl import SFTTrainer, SFTConfig

# ── Windows compatibility ──────────────────────────────────────────────────────
# Required for Blackwell / newer NVIDIA GPUs on Windows where xformers
# kernels and flash attention are not yet fully supported.
os.environ["XFORMERS_DISABLED"] = "1"
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
# ──────────────────────────────────────────────────────────────────────────────

# ── Load params ────────────────────────────────────────────────────────────────
with open("params.yaml") as f:
    _p = yaml.safe_load(f)

ft = _p["finetune"]

DATA_PATH      = "data/JsonL_data_to_train/pairs.jsonl"
ADAPTER_DIR    = "humanizer_final"
MAX_SEQ_LENGTH = ft["max_seq_length"]
LOAD_IN_4BIT   = ft["load_in_4bit"]
BF16           = ft["bf16"]

LORA_R         = ft["lora_r"]
LORA_ALPHA     = ft["lora_alpha"]
LORA_DROPOUT   = ft["lora_dropout"]
USE_RSLORA     = ft["use_rslora"]

BATCH_SIZE     = ft["per_device_train_batch_size"]
GRAD_ACCUM     = ft["gradient_accumulation_steps"]
EPOCHS         = ft["num_train_epochs"]
LR             = ft["learning_rate"]
WARMUP_RATIO   = ft["warmup_ratio"]
LR_SCHEDULER   = ft["lr_scheduler_type"]
LOGGING_STEPS  = ft["logging_steps"]
SAVE_STEPS     = ft["save_steps"]
OUTPUT_DIR     = ft["output_dir"]
# ──────────────────────────────────────────────────────────────────────────────


# ── Load model ─────────────────────────────────────────────────────────────────
print(f"Loading model: unsloth/Llama-3.2-3B-Instruct ...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name          = "unsloth/Llama-3.2-3B-Instruct",
    max_seq_length      = MAX_SEQ_LENGTH,
    load_in_4bit        = LOAD_IN_4BIT,
    dtype               = torch.bfloat16 if BF16 else torch.float16,
    attn_implementation = "eager",   # safe on all GPUs / Windows
)
print("Model loaded.")


# ── Add LoRA ───────────────────────────────────────────────────────────────────
model = FastLanguageModel.get_peft_model(
    model,
    r              = LORA_R,
    lora_alpha     = LORA_ALPHA,
    lora_dropout   = LORA_DROPOUT,
    target_modules = ["q_proj", "k_proj", "v_proj",
                      "up_proj", "down_proj", "o_proj", "gate_proj"],
    use_rslora     = USE_RSLORA,
    use_gradient_checkpointing = "unsloth",
)
print("LoRA added.")


# ── Chat template ──────────────────────────────────────────────────────────────
tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")


def formatting_func(examples):
    texts = [
        tokenizer.apply_chat_template(
            convo,
            tokenize=False,
            add_generation_prompt=False,
        )
        for convo in examples["messages"]
    ]
    return {"text": texts}


# ── Load dataset ───────────────────────────────────────────────────────────────
print(f"Loading dataset from {DATA_PATH} ...")
dataset = load_dataset(
    "json",
    data_files={"train": DATA_PATH},
    split="train",
)
dataset = dataset.map(formatting_func, batched=True)
print(f"Dataset loaded: {len(dataset):,} pairs")


# ── Compute warmup steps (ratio of total steps) ────────────────────────────────
total_steps   = (len(dataset) // (BATCH_SIZE * GRAD_ACCUM)) * EPOCHS
warmup_steps  = int(total_steps * WARMUP_RATIO)
print(f"Total steps: {total_steps}  |  Warmup steps: {warmup_steps}")


# ── Train ──────────────────────────────────────────────────────────────────────
trainer = SFTTrainer(
    model         = model,
    tokenizer     = tokenizer,
    train_dataset = dataset,
    args = SFTConfig(
        dataset_text_field          = "text",
        max_seq_length              = MAX_SEQ_LENGTH,
        per_device_train_batch_size = BATCH_SIZE,
        gradient_accumulation_steps = GRAD_ACCUM,
        num_train_epochs            = EPOCHS,
        learning_rate               = LR,
        warmup_steps                = warmup_steps,
        lr_scheduler_type           = LR_SCHEDULER,
        fp16          = False,
        bf16          = BF16,
        logging_steps = LOGGING_STEPS,
        eval_strategy = "no",
        save_strategy = "steps",
        save_steps    = SAVE_STEPS,
        output_dir    = OUTPUT_DIR,
        dataloader_pin_memory = False,
    ),
)

print("Training started...")
trainer.train()
print("Training complete!")


# ── Save LoRA adapter ──────────────────────────────────────────────────────────
model.save_pretrained(ADAPTER_DIR)
tokenizer.save_pretrained(ADAPTER_DIR)
print(f"Adapter saved to {ADAPTER_DIR}/")
print("Run merge.py next to export the GGUF model.")
