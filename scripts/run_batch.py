#!/usr/bin/env python3
"""Batch Vietnamese Text-to-Sign translation runner with per-token CSV diagnostics."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd

from vsl.config import MAPPING_FILE, MODEL_DIR, RESULTS_DIR, get_active_pose_dir, has_model_weights
from vsl.pipeline import Text2SignPipeline

DEFAULT_SENTENCES: List[str] = [
    "Chào bạn",
    "Muốn đi siêu thị",
    "Địa chỉ",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch VSL Text-to-Sign inference and logging")
    parser.add_argument(
        "--input-file",
        type=str,
        default=None,
        help="Optional UTF-8 text file (one sentence per line). Uses sample sentences if omitted.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(RESULTS_DIR / "batch_test"),
        help="Directory for rendered videos, poses, and translation_log.csv",
    )
    parser.add_argument(
        "--search-mode", type=str, default="greedy", choices=["greedy", "hybrid"]
    )
    parser.add_argument("--skip-grammar", action="store_true")
    parser.add_argument("--model-dir", type=str, default=str(MODEL_DIR))
    parser.add_argument("--pose-dir", type=str, default=str(get_active_pose_dir()))
    parser.add_argument("--mapping-file", type=str, default=str(MAPPING_FILE))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.input_file:
        sentences = [
            line.strip()
            for line in Path(args.input_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        sentences = DEFAULT_SENTENCES

    load_grammar = (not args.skip_grammar) and has_model_weights(args.model_dir)
    pipeline = Text2SignPipeline(
        mapping_file=args.mapping_file,
        pose_dir=args.pose_dir,
        model_dir=args.model_dir,
        load_grammar=load_grammar,
        load_semantic=(args.search_mode == "hybrid"),
    )

    rows = []
    for idx, sentence in enumerate(sentences, start=1):
        stem = f"video_{idx:02d}"
        res = pipeline.translate(
            text=sentence,
            output_pose=out_dir / f"{stem}.pose",
            output_video=out_dir / f"{stem}.mp4",
            search_mode=args.search_mode,
            skip_grammar=args.skip_grammar,
        )
        print(
            f"[{idx}/{len(sentences)}] '{sentence}' -> '{res.gloss_text}' "
            f"({len(res.video_ids)} signs, video={'OK' if res.video_path else 'SKIPPED'})"
        )
        for m in res.matches:
            rows.append(
                {
                    "sample_id": stem,
                    "original_sentence": res.original_text,
                    "gloss_text": res.gloss_text,
                    "source_span": m.source_span,
                    "matched_token": m.matched_token,
                    "video_id": m.video_id,
                    "match_type": m.match_type,
                    "score": round(m.score, 4),
                    "video_rendered": bool(res.video_path),
                }
            )

    log_path = out_dir / "translation_log.csv"
    pd.DataFrame(rows).to_csv(log_path, index=False, encoding="utf-8-sig")
    print(f"Saved batch diagnostics to {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
