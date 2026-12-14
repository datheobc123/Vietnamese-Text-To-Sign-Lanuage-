#!/usr/bin/env python3
"""Quantitative evaluation for Vietnamese Text-to-Gloss predictions (WER, BLEU, ROUGE-1/2/L)."""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from jiwer import wer
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu, sentence_bleu
from rouge_score import rouge_scorer


def normalize_vietnamese(text: object) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text).lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_stripped(text: object) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text).lower()
    s = re.sub(r"[.,!?;:]", "", s)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"\s+", " ", s).strip()
    return s


def detect_columns(
    df: pd.DataFrame, ref_col: Optional[str] = None, pred_col: Optional[str] = None
) -> Tuple[str, str]:
    cols = list(df.columns)
    if ref_col is None:
        for candidate in ("output", "reference", "target", "nnkh"):
            if candidate in cols:
                ref_col = candidate
                break
    if pred_col is None:
        for candidate in ("prediction", "predict", "pred", "15_prediction"):
            if candidate in cols:
                pred_col = candidate
                break

    if ref_col not in cols or pred_col not in cols:
        raise ValueError(
            f"Could not find reference/prediction columns in {cols}. "
            f"Resolved ref_col={ref_col!r}, pred_col={pred_col!r}. "
            "Pass --ref-col and --pred-col explicitly."
        )
    return ref_col, pred_col


def compute_metrics(
    references: List[str],
    predictions: List[str],
    mode: str = "vietnamese",
) -> Dict[str, float]:
    norm_fn = normalize_vietnamese if mode == "vietnamese" else normalize_stripped
    refs = [norm_fn(r) for r in references]
    preds = [norm_fn(p) for p in predictions]

    valid_pairs = [(r, p) for r, p in zip(refs, preds) if r]
    if not valid_pairs:
        raise ValueError("No non-empty reference sentences found for evaluation.")
    refs = [r for r, _ in valid_pairs]
    preds = [p for _, p in valid_pairs]

    wer_score = float(wer(refs, preds))

    if mode == "vietnamese":
        refs_tok = [[r.split()] for r in refs]
        preds_tok = [p.split() if p.split() else [""] for p in preds]
        bleu = float(corpus_bleu(refs_tok, preds_tok))
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    else:
        smoother = SmoothingFunction().method1
        bleu = float(
            np.mean(
                [
                    sentence_bleu([r.split()], p.split(), smoothing_function=smoother)
                    for r, p in zip(refs, preds)
                ]
            )
        )
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    r1, r2, rl = [], [], []
    for ref, pred in zip(refs, preds):
        scores = scorer.score(ref, pred)
        r1.append(scores["rouge1"].fmeasure)
        r2.append(scores["rouge2"].fmeasure)
        rl.append(scores["rougeL"].fmeasure)

    return {
        "n_samples": len(refs),
        "WER": wer_score,
        "BLEU": bleu,
        "ROUGE-1": float(np.mean(r1)),
        "ROUGE-2": float(np.mean(r2)),
        "ROUGE-L": float(np.mean(rl)),
    }


def evaluate_csv(
    csv_path: Path,
    ref_col: Optional[str] = None,
    pred_col: Optional[str] = None,
    mode: str = "vietnamese",
    space_norm: bool = False,
) -> Dict[str, float]:
    df = pd.read_csv(csv_path)
    r_col, p_col = detect_columns(df, ref_col=ref_col, pred_col=pred_col)
    sub = df[[r_col, p_col]].dropna()
    refs = sub[r_col].astype(str).tolist()
    preds = sub[p_col].astype(str).tolist()
    if space_norm:
        refs = [r.replace("_", " ") for r in refs]
        preds = [p.replace("_", " ") for p in preds]
    return compute_metrics(refs, preds, mode=mode)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Text-to-Gloss prediction CSV(s)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--csv", type=Path, help="Single prediction CSV file to evaluate")
    group.add_argument(
        "--benchmark-dir",
        type=Path,
        help="Directory of prediction CSV files to evaluate as a summary table",
    )
    parser.add_argument("--ref-col", type=str, default=None)
    parser.add_argument("--pred-col", type=str, default=None)
    parser.add_argument("--mode", type=str, default="vietnamese", choices=["vietnamese", "normalized"])
    parser.add_argument(
        "--space-norm",
        action="store_true",
        help="Replace underscores '_' with spaces before scoring (aligns VSL-1k3 compound tokens with VSL-10K).",
    )
    args = parser.parse_args()

    if args.csv:
        res = evaluate_csv(
            args.csv,
            ref_col=args.ref_col,
            pred_col=args.pred_col,
            mode=args.mode,
            space_norm=args.space_norm,
        )
        print(f"=== Evaluation ({args.mode}): {args.csv.name} (N={res['n_samples']}) ===")
        print(f"WER     : {res['WER'] * 100:.2f}%")
        print(f"BLEU    : {res['BLEU'] * 100:.2f}%")
        print(f"ROUGE-1 : {res['ROUGE-1'] * 100:.2f}%")
        print(f"ROUGE-2 : {res['ROUGE-2'] * 100:.2f}%")
        print(f"ROUGE-L : {res['ROUGE-L'] * 100:.2f}%")
        return 0

    csv_files = sorted(args.benchmark_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No .csv files found in {args.benchmark_dir}")

    print(f"## Text-to-Gloss Benchmark Summary (`{args.benchmark_dir}`, mode=`{args.mode}`, space_norm=`{args.space_norm}`)\n")
    print("| Experiment | Samples | WER (%) ↓ | BLEU (%) ↑ | ROUGE-1 (%) ↑ | ROUGE-2 (%) ↑ | ROUGE-L (%) ↑ |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for f in csv_files:
        res = evaluate_csv(
            f,
            ref_col=args.ref_col,
            pred_col=args.pred_col,
            mode=args.mode,
            space_norm=args.space_norm,
        )
        print(
            f"| {f.stem} | {res['n_samples']} | "
            f"{res['WER'] * 100:.2f} | {res['BLEU'] * 100:.2f} | "
            f"{res['ROUGE-1'] * 100:.2f} | {res['ROUGE-2'] * 100:.2f} | {res['ROUGE-L'] * 100:.2f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
