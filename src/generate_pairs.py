"""
Reads corrected human texts from data/corrected_humanized_version/corrected.jsonl,
generates an AI-style version of each via Groq, then saves training pairs to
data/JsonL_data_to_train/pairs.jsonl in chat format:

  system    → humanizer instruction
  user      → AI-generated version  (model input)
  assistant → corrected human text  (model target)

Safe to interrupt and resume — skips already-processed IDs.
"""

import json
import logging
import os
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

_file_h = logging.FileHandler("logs/generate_pairs.log", encoding="utf-8")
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

INPUT_PATH  = "data/corrected_humanized_version/corrected.jsonl"
OUTPUT_DIR  = "data/JsonL_data_to_train"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "pairs.jsonl")
N_RECORDS   = _p["n_records"]
MODEL       = _p["model"]
MAX_WORKERS = _p["max_workers"]
RETRY_DELAY = 5
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "Rewrite the text below to sound naturally human-written. "
    "Keep every fact, argument, and paragraph structure exactly the same. "
    "Do NOT add new information, opinions, or examples. "
    "Do NOT change the stance or meaning. "
    "Only change the phrasing to sound less robotic. "
    "Fix all grammar and punctuation errors. "
    "Output must not be more than 30% longer than the input."
)

AI_GEN_SYSTEM = (
    "Rewrite the given text in a formal, structured, AI-generated style. "
    "Use clear and objective topic sentences. "
    "Avoid contractions, slang, and first-person casual phrasing. "
    "Use formal vocabulary and impersonal constructions. "
    "Keep every fact, argument, and paragraph structure exactly the same. "
    "Do NOT add or remove any content or ideas. "
    "Return ONLY the rewritten text with no explanation."
)

client = groq.Groq(api_key=os.getenv("GROQ_API_KEY"))


def clean_text(text: str) -> str:
    text = text.replace("\\\\", " ")
    text = text.replace("\\", " ")
    return text


def generate_ai_version(human_text: str) -> str:
    """Turn corrected human text into an AI-style version."""
    for attempt in range(5):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": AI_GEN_SYSTEM},
                    {"role": "user",   "content": human_text},
                ],
                temperature=0,
            )
            return clean_text(resp.choices[0].message.content.strip())
        except Exception as e:
            if "rate" in str(e).lower() or "429" in str(e):
                wait = RETRY_DELAY * (attempt + 1)
                log.warning(f"Rate limit — retrying in {wait}s (attempt {attempt + 1}/5)")
                time.sleep(wait)
            else:
                log.error(f"Groq error: {e}")
                return None
    log.warning("All retries exhausted — skipping record")
    return None


def load_already_done(path: str) -> set:
    done = set()
    p = Path(path)
    if not p.exists():
        return done
    with open(p, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Loading existing pairs", unit="record", leave=False):
            line = line.strip()
            if line:
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    pass
    return done


def main():
    log.info("=" * 60)
    log.info("generate_pairs.py started")
    log.info("=" * 60)

    # ── Load corrected records ────────────────────────────────────────────────
    log.info(f"Loading corrected records from {INPUT_PATH} ...")
    all_records = []
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Reading corrected.jsonl", unit="record", leave=False):
            line = line.strip()
            if line:
                all_records.append(json.loads(line))

    total = len(all_records)
    n     = min(N_RECORDS, total)
    log.info(f"Total available  : {total:,}")
    log.info(f"From params.yaml : {n:,}")

    selected = all_records[:n]

    # ── Resume support ────────────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    done_ids = load_already_done(OUTPUT_PATH)
    todo     = [r for r in selected if r["id"] not in done_ids]

    log.info(f"Already done     : {len(done_ids):,}")
    log.info(f"To generate      : {len(todo):,}")
    log.info(f"Model            : {MODEL}")
    log.info(f"Workers          : {MAX_WORKERS}")
    log.info(f"Output           : {OUTPUT_PATH}")

    if not todo:
        log.info("Nothing to do — all pairs already generated!")
        return

    # ── Generate pairs concurrently ───────────────────────────────────────────
    out_file  = open(OUTPUT_PATH, "a", encoding="utf-8")
    completed = len(done_ids)
    skipped   = 0

    def process(record):
        human_text = clean_text(record["corrected"])
        ai_version = generate_ai_version(human_text)
        if not ai_version or len(ai_version.split()) < 20:
            return None
        return {
            "_id": record["id"],
            "messages": [
                {"role": "system",    "content": SYSTEM_PROMPT},
                {"role": "user",      "content": ai_version},
                {"role": "assistant", "content": human_text},
            ],
        }

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process, r): r for r in todo}
        with tqdm(total=len(todo), desc="Generating pairs", unit="pair") as pbar:
            for future in as_completed(futures):
                try:
                    result = future.result()
                    if result is None:
                        skipped += 1
                    else:
                        to_save = {k: v for k, v in result.items() if k != "_id"}
                        out_file.write(json.dumps(to_save, ensure_ascii=False) + "\n")
                        out_file.flush()
                        completed += 1
                    pbar.update(1)
                    pbar.set_postfix(saved=completed, skipped=skipped)
                except Exception as e:
                    log.error(f"Pair failed: {e}")
                    skipped += 1
                    pbar.update(1)

    out_file.close()
    log.info(f"Saved    : {completed:,} pairs → {OUTPUT_PATH}")
    log.info(f"Skipped  : {skipped:,}")
    log.info("generate_pairs.py complete")


if __name__ == "__main__":
    main()
