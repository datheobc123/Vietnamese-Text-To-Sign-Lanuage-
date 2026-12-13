#!/usr/bin/env python3
"""Batch Text-to-Gloss inference script producing prediction CSVs for evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from vsl.config import GRAMMAR_PREFIX, MODEL_DIR, RESULTS_DIR
from vsl.grammar.converter import GrammarConverter


def main() -> int:
    parser = argparse.ArgumentParser(description="Run batch Text-to-Gloss inference on a test CSV")
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=RESULTS_DIR / "text2gloss_predictions.csv",
    )
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--prefix", type=str, default=GRAMMAR_PREFIX)
    parser.add_argument("--input-col", type=str, default="input")
    parser.add_argument("--ref-col", type=str, default="output")
    parser.add_argument("--num-beams", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    if args.limit:
        df = df.iloc[: args.limit].copy()

    inputs = df[args.input_col].astype(str).tolist()
    refs = df[args.ref_col].astype(str).tolist() if args.ref_col in df.columns else [""] * len(inputs)

    converter = GrammarConverter(
        model_dir=args.model_dir,
        prefix=args.prefix,
        num_beams=args.num_beams,
    )

    preds = []
    for start in tqdm(range(0, len(inputs), args.batch_size), desc="Inferring"):
        batch = inputs[start : start + args.batch_size]
        preds.extend(converter.convert_batch(batch, num_beams=args.num_beams, batch_size=args.batch_size))

    out_df = pd.DataFrame({"input": inputs, "output": refs, "prediction": preds})
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output_csv, index=False, encoding="utf-8")
    print(f"Saved {len(out_df)} predictions to {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
