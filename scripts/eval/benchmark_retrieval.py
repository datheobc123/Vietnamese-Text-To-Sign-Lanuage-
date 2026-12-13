#!/usr/bin/env python3
"""Latency benchmark comparing Greedy Exact Match vs. Hybrid Semantic Search."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from vsl.config import (
    DATA_DIR,
    FAISS_INDEX_PATH,
    MAPPING_FILE,
    SEMANTIC_MODEL_PATH,
    SENTENCES_TXT_PATH,
)
from vsl.retrieval.retriever import SignRetriever


def load_benchmark_sentences(corpus_csv: Path, limit: int) -> List[str]:
    df = pd.read_csv(corpus_csv)
    col = "output" if "output" in df.columns else df.columns[0]
    return df[col].dropna().astype(str).tolist()[:limit]


def run_mode(retriever: SignRetriever, sentences: List[str], mode: str) -> np.ndarray:
    times_ms = []
    for sent in sentences:
        t0 = time.perf_counter()
        retriever.get_video_ids(sent, search_mode=mode)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return np.asarray(times_ms, dtype=np.float64)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark sign retrieval latency")
    parser.add_argument(
        "--corpus-csv",
        type=Path,
        default=DATA_DIR / "Corpus-Vie-VSL-10k" / "Corpus-Vie-VSL-10K.csv",
    )
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--mode", type=str, default="greedy", choices=["greedy", "hybrid", "both"])
    parser.add_argument("--mapping-file", type=Path, default=MAPPING_FILE)
    parser.add_argument("--semantic-model", type=str, default=SEMANTIC_MODEL_PATH)
    parser.add_argument("--faiss-index", type=Path, default=FAISS_INDEX_PATH)
    parser.add_argument("--sentences-txt", type=Path, default=SENTENCES_TXT_PATH)
    parser.add_argument("--output-csv", type=Path, default=None)
    args = parser.parse_args()

    sentences = load_benchmark_sentences(args.corpus_csv, args.limit)
    modes = ["greedy", "hybrid"] if args.mode == "both" else [args.mode]

    retriever = SignRetriever(
        mapping_file=args.mapping_file,
        semantic_model_path=args.semantic_model,
        faiss_index_path=args.faiss_index,
        sentences_txt_path=args.sentences_txt,
        load_semantic=("hybrid" in modes),
    )

    rows = []
    print(f"## Sign Retrieval Latency Benchmark (N={len(sentences)} sentences)\n")
    print("| Mode | Mean (ms) | Median (ms) | P95 (ms) | Total (s) |")
    print("| :--- | ---: | ---: | ---: | ---: |")
    for mode in modes:
        arr = run_mode(retriever, sentences, mode)
        print(
            f"| {mode} | {arr.mean():.3f} | {np.median(arr):.3f} | "
            f"{np.percentile(arr, 95):.3f} | {arr.sum() / 1000.0:.3f} |"
        )
        rows.append(
            {
                "mode": mode,
                "n_sentences": len(sentences),
                "mean_ms": float(arr.mean()),
                "median_ms": float(np.median(arr)),
                "p95_ms": float(np.percentile(arr, 95)),
                "total_sec": float(arr.sum() / 1000.0),
            }
        )

    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.output_csv, index=False)
        print(f"\nSaved latency summary to {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
