#!/usr/bin/env python3
"""Deterministic train/test split for Corpus-Vie-VSL-10K.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from vsl.config import DATA_DIR


def main() -> int:
    parser = argparse.ArgumentParser(description="Split Corpus-Vie-VSL-10K into train/test CSVs")
    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_DIR / "Corpus-Vie-VSL-10k" / "Corpus-Vie-VSL-10K.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "splits")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    train_df, test_df = train_test_split(
        df, test_size=args.test_size, random_state=args.seed, shuffle=True
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.output_dir / "train.csv"
    test_path = args.output_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Total samples : {len(df)}")
    print(f"Train samples : {len(train_df)} -> {train_path}")
    print(f"Test samples  : {len(test_df)} -> {test_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
