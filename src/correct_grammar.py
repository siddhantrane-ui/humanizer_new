"""
Select N human texts from raw_humanize_data/human_texts.jsonl,
fix grammar, spelling, and punctuation ONLY (no style changes),
and save to data/corrected_humanized_version/.

Safe to interrupt and resume — skips already-processed records.
"""

import json
import logging
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml
from dotenv import load_dotenv
import groq
from tqdm import tqdm

load_dotenv()

# ── Logging ───────────────────────────────────────────────────────────────────
class _TqdmHandler(logging.StreamHandler):
    """Routes console log output through tqdm.write() so the bar stays clean."""
    def emit(self, record):
        tqdm.write(self.format(record))

os.makedirs("logs", exist_ok=True)
_fmt = logging.Formatter("%(asctime)s  %(levelname)s  %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

_file_h = logging.FileHandler("logs/correct_grammar.log", encoding="utf-8")
_file_h.setFormatter(_fmt)
_cons_h = _TqdmHandler()
_cons_h.setFormatter(_fmt)

logging.basicConfig(level=logging.INFO, handlers=[_file_h, _cons_h])
log = logging.getLogger(__name__)

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("groq").setLevel(logging.WARNING)
# ─────────────────────────────────────────────────────────────────────────────

# ── Load params ───────────────────────────────────────────────────────────────
with open("params.yaml") as f:
    _p = yaml.safe_load(f)

INPUT_PATH  = "data/raw_humanize_data/human_texts.jsonl"
OUTPUT_DIR  = "data/corrected_humanized_version"
N_RECORDS   = _p["n_records"]
MODEL       = _p["model"]
MAX_WORKERS = _p["max_workers"]
RANDOM_SEED = _p["random_seed"]
RETRY_DELAY = 5
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "Fix ONLY grammar mistakes, spelling errors, and punctuation errors in the text below. "
    "Do NOT change the wording, vocabulary, sentence structure, or writing style. "
    "Do NOT rewrite or rephrase sentences. "
    "Do NOT add or remove any content or ideas. "
    "Keep the casual, conversational, and personal tone exactly as it is. "
    "Preserve all intentional stylistic choices (short sentences, informal words, etc.). "
    "Return only the corrected text with no explanation."
)

client = groq.Groq(api_key=os.getenv("GROQ_API_KEY"))


def clean_text(text: str) -> str:
    """Remove stray backslash artifacts while preserving real newlines."""
    text = text.replace("\\\\", " ")
    text = text.replace("\\", " ")
    return text


def fix_text(text: str) -> str:
    for attempt in range(5):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": text},
                ],
                temperature=0,
            )
            return clean_text(resp.choices[0].message.content.strip())
        except Exception as e:
            if "rate" in str(e).lower() or "429" in str(e):
                wait = RETRY_DELAY * (attempt + 1)
                log.warning(f"Rate limit hit — retrying in {wait}s (attempt {attempt + 1}/5)")
                time.sleep(wait)
            else:
                log.error(f"Groq error: {e}")
                return text
    log.warning("All retries exhausted — returning original text")
    return text


def load_already_done(output_path: str) -> set:
    done = set()
    p = Path(output_path)
    if not p.exists():
        return done
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    pass
    return done


def main():
    log.info("=" * 60)
    log.info("correct_grammar.py started")
    log.info("=" * 60)

    log.info(f"Loading records from {INPUT_PATH} ...")
    all_records = []
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                all_records.append(json.loads(line))

    total = len(all_records)
    n     = min(N_RECORDS, total)
    log.info(f"Total available  : {total:,}")
    log.info(f"From params.yaml : {n:,}")

    random.seed(RANDOM_SEED)
    selected = random.sample(all_records, n)
    log.info(f"Selected         : {len(selected):,} records (seed={RANDOM_SEED})")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, "corrected.jsonl")

    done_ids = load_already_done(output_path)
    todo     = [r for r in selected if r["id"] not in done_ids]

    log.info(f"Already done     : {len(done_ids):,}")
    log.info(f"To process       : {len(todo):,}")
    log.info(f"Model            : {MODEL}")
    log.info(f"Workers          : {MAX_WORKERS}")
    log.info(f"Output           : {output_path}")

    if not todo:
        log.info("Nothing to do — all records already processed!")
        return

    out_file  = open(output_path, "a", encoding="utf-8")
    completed = len(done_ids)

    def process(record):
        corrected = fix_text(clean_text(record["text"]))
        return {
            "id":        record["id"],
            "original":  record["text"],
            "corrected": corrected,
        }

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process, r): r for r in todo}
        with tqdm(total=len(todo), desc="Correcting grammar", unit="record") as pbar:
            for future in as_completed(futures):
                try:
                    result = future.result()
                    out_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                    out_file.flush()
                    completed += 1
                    pbar.update(1)
                    pbar.set_postfix(done=completed, total=n)
                except Exception as e:
                    log.error(f"Record failed: {e}")
                    pbar.update(1)

    out_file.close()
    log.info(f"Saved {completed:,} records to {output_path}")
    log.info("correct_grammar.py complete")


if __name__ == "__main__":
    main()
