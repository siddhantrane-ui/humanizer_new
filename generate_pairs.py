"""
Reads corrected human texts from data/corrected_humanized_version/corrected.jsonl,
generates an AI-style version of each via Groq, then saves training pairs to
data/JsonL_data_to_train/pairs.jsonl in chat format:

  system  → humanizer instruction
  user    → AI-generated version  (model input)
  assistant → corrected human text (model target)

Safe to interrupt and resume — skips already-processed IDs.
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
import groq

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_PATH  = "data/corrected_humanized_version/corrected.jsonl"
OUTPUT_DIR  = "data/JsonL_data_to_train"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "pairs.jsonl")
MODEL       = "llama-3.1-8b-instant"
MAX_WORKERS = 20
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
                time.sleep(RETRY_DELAY * (attempt + 1))
            else:
                print(f"  Error: {e}")
                return None
    return None


def load_already_done(path: str) -> set:
    done = set()
    p = Path(path)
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
    # ── Load corrected records ────────────────────────────────────────────────
    print(f"Loading corrected records from {INPUT_PATH} ...")
    all_records = []
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                all_records.append(json.loads(line))

    total = len(all_records)
    print(f"Total corrected records available: {total:,}\n")

    # ── Ask user how many to process ─────────────────────────────────────────
    while True:
        try:
            raw = input(f"How many pairs to generate? (1 – {total:,}): ").strip()
            n = int(raw)
            if 1 <= n <= total:
                break
            print(f"  Enter a number between 1 and {total:,}.")
        except ValueError:
            print("  Invalid input. Enter a whole number (e.g. 5000).")

    selected = all_records[:n]  # take first N (already randomly sampled upstream)

    # ── Resume support ────────────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    done_ids = load_already_done(OUTPUT_PATH)
    todo     = [r for r in selected if r["id"] not in done_ids]

    print(f"\nAlready done : {len(done_ids):,}")
    print(f"To generate  : {len(todo):,}")
    print(f"Model        : {MODEL}")
    print(f"Workers      : {MAX_WORKERS}")
    print(f"Output       : {OUTPUT_PATH}\n")

    if not todo:
        print("Nothing to do — all pairs already generated!")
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
            "id": record["id"],
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": ai_version
                },
                {
                    "role": "assistant",
                    "content": human_text
                }
            ]
        }

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process, r): r for r in todo}
        for future in as_completed(futures):
            try:
                result = future.result()
                if result is None:
                    skipped += 1
                    continue
                out_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                out_file.flush()
                completed += 1
                if completed % 100 == 0 or completed == n:
                    print(f"  [{completed:,}/{n:,}] done  (skipped: {skipped})")
            except Exception as e:
                print(f"  Failed: {e}")
                skipped += 1

    out_file.close()
    print(f"\n✅ Saved {completed:,} pairs to {OUTPUT_PATH}")
    print(f"   Skipped: {skipped}")


if __name__ == "__main__":
    main()
