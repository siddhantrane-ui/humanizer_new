# Humanizer LLMOps Pipeline

## Project Goal
Fine-tune a small LLM (Llama-3.2-3B) to rewrite AI-generated text into naturally human-sounding text.
Training pairs are built automatically from a CSV of human-written texts.

## Pipeline (DVC — run with `dvc repro`)
```
data/raw_csv_data/*.csv
        ↓  src/data_ingestion.py    — sample n_records human texts → human_texts.jsonl
data/raw_humanize_data/human_texts.jsonl
        ↓  src/correct_grammar.py   — fix grammar/spelling/punctuation only (Groq)
data/corrected_humanized_version/corrected.jsonl
        ↓  src/generate_pairs.py    — generate AI-style version of each text (Groq)
data/JsonL_data_to_train/pairs.jsonl
        ↓  src/finetune.py          — LoRA fine-tune with unsloth (needs GPU)
humanizer_final/                    — saved LoRA adapter
        ↓  src/merge.py             — merge adapter + export GGUF (run separately)
humanizer_merged/  +  model/        — merged model + GGUF file
```

## Key Files
| File | Purpose |
|------|---------|
| `params.yaml` | Single config file — all pipeline parameters live here |
| `dvc.yaml` | DVC pipeline stage definitions |
| `src/data_ingestion.py` | Ingest CSVs → human_texts.jsonl |
| `src/correct_grammar.py` | Fix grammar only, preserve style (Groq concurrent) |
| `src/generate_pairs.py` | Generate AI versions → training pairs in chat format |
| `src/finetune.py` | Unsloth LoRA fine-tuning (Windows GPU compatible) |
| `src/merge.py` | Merge LoRA + export GGUF — run as separate process after finetune |
| `src/eval.py` | Load GGUF and humanize text from params.yaml input_text |
| `requirements.txt` | Local/data pipeline deps (pip install -r requirements.txt) |
| `logs/` | One log file per script, written alongside tqdm bars |

## params.yaml Structure
- `n_records` — controls the ENTIRE pipeline depth (how many texts to ingest, correct, pair)
- `model` — Groq model for grammar correction and AI generation
- `max_workers` — concurrent Groq API workers (keep ≤ 8 to avoid 429 rate limits)
- `random_seed` — reproducibility seed
- `finetune.*` — all training hyperparameters (LoRA, SFTTrainer, GGUF export)
- `eval.input_text` — paste AI text here, run `src/eval.py` to get humanized output

## Data
- `data/raw_csv_data/` — drop CSV files here (single column: `text`, all human-written)
- `data/raw_humanize_data/human_texts.jsonl` — ingested records `{id, text}`
- `data/corrected_humanized_version/corrected.jsonl` — `{id, original, corrected}`
- `data/JsonL_data_to_train/pairs.jsonl` — chat-format training pairs `{messages:[system,user,assistant]}`
- All `data/` contents are git-ignored; versioned via DVC (Google Drive remote)

## Environment
- Platform: Windows 11, Python 3.13, venv at `venv/`
- GPU machine: NVIDIA RTX 5060 Ti (16 GB VRAM)
- Windows requires `XFORMERS_DISABLED=1` + `attn_implementation="eager"` for unsloth
- `finetune.py` runs locally on the GPU machine
- `merge.py` must run as a SEPARATE process after finetune (VRAM conflict if chained)
- `eval.py` loads GGUF via `llama-cpp-python` (install: `pip install llama-cpp-python`)
- API keys in `.env` — `GROQ_API_KEY` required for data pipeline scripts

## Conventions
- All scripts are run from the project root (`d:\New_Humanizer\`) not from `src/`
- `params.yaml` is always opened as `open("params.yaml")` — relative to project root
- Data paths are relative to project root (e.g. `data/raw_csv_data/`)
- Resume-safe: all data scripts skip already-processed IDs on restart
- IDs in `data_ingestion.py` are MD5 hashes of text content (handles dedup across CSVs)
- IDs in `correct_grammar.py` / `generate_pairs.py` are the same hash IDs from ingestion
- tqdm bars use `_TqdmHandler` so log output doesn't break progress bars
- `httpx`/`httpcore`/`groq` loggers are silenced to WARNING to suppress HTTP noise
