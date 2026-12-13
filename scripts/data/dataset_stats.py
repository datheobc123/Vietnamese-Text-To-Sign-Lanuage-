#!/usr/bin/env python3
"""Compute VSL dictionary and parallel corpus statistics."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from vsl.config import DATA_DIR, DICTIONARY_CSV


def compute_dictionary_stats(csv_path: Path) -> None:
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=["ID_video", "Meaning"])

    total_rows = df["ID_video"].nunique()
    root_videos = df["ID_video"].astype(str).apply(lambda x: re.sub(r"[BNT]$", "", x)).nunique()
    unique_meanings = df["Meaning"].astype(str).str.strip().unique()

    word_counts = [len(m.replace("_", " ").split()) for m in unique_meanings]
    multi_word = sum(1 for c in word_counts if c > 1)
    multi_word_ratio = multi_word / len(unique_meanings) if len(unique_meanings) else 0.0
    avg_len = sum(word_counts) / len(word_counts) if word_counts else 0.0
    letters = [m for m in unique_meanings if len(m.strip()) == 1 and m.strip().isalpha()]
    numbers = [m for m in unique_meanings if m.strip().isdigit()]

    print("## VSL Dictionary Statistics")
    print(f"Source: `{csv_path}`\n")
    print("| Statistic | Value |")
    print("| :--- | ---: |")
    print(f"| Total sign video variants (B/N/T) | {total_rows} |")
    print(f"| Unique root sign IDs | {root_videos} |")
    print(f"| Unique Vietnamese meanings | {len(unique_meanings)} |")
    print(f"| Multi-word gloss count | {multi_word} |")
    print(f"| Multi-word gloss ratio | {multi_word_ratio:.2%} |")
    print(f"| Average gloss length (words) | {avg_len:.2f} |")
    print(f"| Single-letter signs | {len(letters)} |")
    print(f"| Standalone number signs | {len(numbers)} |")


def compute_corpus_stats(corpus_csv: Path) -> None:
    if not corpus_csv.is_file():
        return
    df = pd.read_csv(corpus_csv)
    src_lens = df["input"].astype(str).apply(lambda s: len(s.split()))
    trg_lens = df["output"].astype(str).apply(lambda s: len(s.split()))
    print("\n## Parallel Corpus Statistics (Corpus-Vie-VSL-10K)")
    print(f"Source: `{corpus_csv}`\n")
    print("| Statistic | Value |")
    print("| :--- | ---: |")
    print(f"| Sentence pairs | {len(df)} |")
    print(f"| Avg Vietnamese length (tokens) | {src_lens.mean():.2f} |")
    print(f"| Avg VSL Gloss length (tokens) | {trg_lens.mean():.2f} |")


def main() -> int:
    parser = argparse.ArgumentParser(description="Print VSL dictionary and corpus statistics")
    parser.add_argument("--dict-csv", type=Path, default=DICTIONARY_CSV)
    parser.add_argument(
        "--corpus-csv",
        type=Path,
        default=DATA_DIR / "Corpus-Vie-VSL-10k" / "Corpus-Vie-VSL-10K.csv",
    )
    args = parser.parse_args()

    compute_dictionary_stats(args.dict_csv)
    compute_corpus_stats(args.corpus_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
