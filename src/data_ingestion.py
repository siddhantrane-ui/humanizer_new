"""
Read CSV files from data/raw_csv_data/, sample n_records human texts,
and append new records to data/raw_humanize_data/human_texts.jsonl.

Expected CSV format: single column 'text' (all rows are human-written).
Drop more CSV files into raw_csv_data/ to expand the pool.

IDs are an MD5 hash of the text content — duplicates across files are
skipped automatically. Safe to re-run.
"""

import hashlib
import json
import logging
import os
import random
from pathlib import Path

import pandas as pd
import yaml
from tqdm import tqdm

# ── Logging ───────────────────────────────────────────────────────────────────
class _TqdmHandler(logging.StreamHandler):
    """Routes console log output through tqdm.write() so the bar stays clean."""
    def emit(self, record):
        tqdm.write(self.format(record))

os.makedirs("logs", exist_ok=True)
_fmt = logging.Formatter("%(asctime)s  %(levelname)s  %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

_file_h = logging.FileHandler("logs/data_ingestion.log", encoding="utf-8")
_file_h.setFormatter(_fmt)
_cons_h = _TqdmHandler()
_cons_h.setFormatter(_fmt)

logging.basicConfig(level=logging.INFO, handlers=[_file_h, _cons_h])
log = logging.getLogger(__name__)
# ─────────────────────────────────────────────────────────────────────────────

# ── Load params ───────────────────────────────────────────────────────────────
with open("params.yaml") as f:
    _p = yaml.safe_load(f)

N_RECORDS   = _p["n_records"]
RANDOM_SEED = _p["random_seed"]
CSV_DIR     = "data/raw_csv_data"
OUTPUT_DIR  = "data/raw_humanize_data"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "human_texts.jsonl")
# ─────────────────────────────────────────────────────────────────────────────


def text_id(text: str) -> str:
    return hashlib.md5(text.strip().encode("utf-8")).hexdigest()


def load_existing_ids(path: str) -> set:
    ids = set()
    p = Path(path)
    if not p.exists():
        return ids
    with open(p, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Loading existing IDs", unit="record", leave=False):
            line = line.strip()
            if line:
                try:
                    ids.add(json.loads(line)["id"])
                except Exception:
                    pass
    return ids


def main():
    log.info("=" * 60)
    log.info("data_ingestion.py started")
    log.info("=" * 60)

    # ── Collect CSV files ─────────────────────────────────────────────────────
    csv_files = sorted(Path(CSV_DIR).glob("*.csv"))
    if not csv_files:
        log.warning(f"No CSV files found in {CSV_DIR}/")
        return
    log.info(f"CSV files: {[f.name for f in csv_files]}")

    # ── Read and pool all texts ───────────────────────────────────────────────
    all_texts = []
    for csv_file in tqdm(csv_files, desc="Reading CSV files", unit="file"):
        df = pd.read_csv(csv_file)
        if "text" not in df.columns:
            log.warning(f"Skipping {csv_file.name} — no 'text' column")
            continue
        texts = df["text"].dropna().astype(str).str.strip()
        texts = texts[texts != ""]
        log.info(f"{csv_file.name}  →  {len(texts):,} texts")
        all_texts.extend(texts.tolist())

    log.info(f"Total pooled     : {len(all_texts):,}")

    # ── Deduplicate ───────────────────────────────────────────────────────────
    unique = {}
    for text in tqdm(all_texts, desc="Deduplicating", unit="text", leave=False):
        unique[text_id(text)] = text
    log.info(f"After dedup      : {len(unique):,}")

    # ── Skip already saved ────────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    existing_ids = load_existing_ids(OUTPUT_PATH)
    log.info(f"Already saved    : {len(existing_ids):,}")

    new_pool = {rid: txt for rid, txt in unique.items() if rid not in existing_ids}
    log.info(f"New available    : {len(new_pool):,}")

    # ── Sample n_records ──────────────────────────────────────────────────────
    random.seed(RANDOM_SEED)
    n = min(N_RECORDS, len(new_pool))
    if n == 0:
        log.info("Nothing new to ingest.")
        return

    sampled = random.sample(list(new_pool.keys()), n)
    log.info(f"Sampling         : {n:,}  (n_records={N_RECORDS}, seed={RANDOM_SEED})")

    # ── Write output ──────────────────────────────────────────────────────────
    with open(OUTPUT_PATH, "a", encoding="utf-8") as f:
        for rid in tqdm(sampled, desc="Writing records", unit="record"):
            f.write(json.dumps({"id": rid, "text": new_pool[rid]}, ensure_ascii=False) + "\n")

    log.info(f"Appended {n:,} records → {OUTPUT_PATH}")
    log.info("data_ingestion.py complete")


if __name__ == "__main__":
    main()
