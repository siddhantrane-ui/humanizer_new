"""
Select N human texts from raw_humanize_data/human_texts.jsonl,
fix grammar, spelling, and punctuation ONLY (no style changes),
and save to data/corrected_humanized_version/.

Safe to interrupt and resume — skips already-processed records.
"""

import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
import groq

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_PATH  = "data/raw_humanize_data/human_texts.jsonl"
OUTPUT_DIR  = "data/corrected_humanized_version"
MODEL       = "llama-3.1-8b-instant"
MAX_WORKERS = 20
RETRY_DELAY = 5
RANDOM_SEED = 42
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
    text = text.replace("\\\\", " ")  # literal \\ → space
    text = text.replace("\\", " ")    # remaining lone \ → space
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
                time.sleep(RETRY_DELAY * (attempt + 1))
            else:
                print(f"  Error: {e}")
                return text  # return original on non-rate errors
    return text  # return original if all retries fail


def load_already_done(output_path: str) -> set:
    """Returns set of record IDs already saved in the output file."""
    done = set()
    p = Path(output_path)
    if not p.exists():
        return done
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    record = json.loads(line)
                    done.add(record["id"])
                except Exception:
                    pass
    return done


def main():
    # ── Load input records first so user knows the total ──────────────────────
    print(f"Loading records from {INPUT_PATH} ...")
    all_records = []
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                all_records.append(json.loads(line))

    total = len(all_records)
    print(f"Total records available in raw_humanize_data: {total:,}\n")

    # ── Ask user how many to select ───────────────────────────────────────────
    while True:
        try:
            raw = input(f"How many records to select and correct? (1 – {total:,}): ").strip()
            n = int(raw)
            if 1 <= n <= total:
                break
            print(f"  Enter a number between 1 and {total:,}.")
        except ValueError:
            print("  Invalid input. Enter a whole number (e.g. 10000).")

    # ── Sample N records ──────────────────────────────────────────────────────
    random.seed(RANDOM_SEED)
    selected = random.sample(all_records, n)
    print(f"Selected : {len(selected):,} records (seed={RANDOM_SEED})")

    # ── Set up output path ────────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, "corrected.jsonl")

    # ── Skip already-done records (resume support) ────────────────────────────
    done_ids = load_already_done(output_path)
    todo = [r for r in selected if r["id"] not in done_ids]

    print(f"Already done : {len(done_ids):,}")
    print(f"To process   : {len(todo):,}")
    print(f"Model        : {MODEL}")
    print(f"Workers      : {MAX_WORKERS}")
    print(f"Output       : {output_path}\n")

    if not todo:
        print("Nothing to do — all records already processed!")
        return

    # ── Process concurrently ──────────────────────────────────────────────────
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
        for future in as_completed(futures):
            try:
                result = future.result()
                out_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                out_file.flush()
                completed += 1
                if completed % 100 == 0 or completed == n:
                    print(f"  [{completed:,}/{n:,}] done")
            except Exception as e:
                print(f"  Failed: {e}")

    out_file.close()
    print(f"\n✅ Saved {completed:,} records to {output_path}")


if __name__ == "__main__":
    main()
