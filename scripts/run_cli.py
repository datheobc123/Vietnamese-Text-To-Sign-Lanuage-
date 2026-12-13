#!/usr/bin/env python3
"""Command-line interface for end-to-end Vietnamese Text-to-Sign Language translation."""

from __future__ import annotations

import argparse
import sys

from vsl.config import (
    FAISS_INDEX_PATH,
    GRAMMAR_PREFIX,
    MAPPING_FILE,
    MODEL_DIR,
    RESULTS_DIR,
    SEMANTIC_MODEL_PATH,
    SEMANTIC_THRESHOLD,
    SENTENCES_TXT_PATH,
    get_active_pose_dir,
    has_model_weights,
)
from vsl.pipeline import Text2SignPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vietnamese Text-to-Sign (VSL) CLI Pipeline")
    parser.add_argument(
        "-t", "--text", type=str, default="Chào bạn", help="Input Vietnamese sentence or gloss"
    )
    parser.add_argument(
        "-v",
        "--video",
        type=str,
        default=str(RESULTS_DIR / "output.mp4"),
        help="Output MP4 video file path",
    )
    parser.add_argument(
        "-p",
        "--pose",
        type=str,
        default=str(RESULTS_DIR / "output.pose"),
        help="Output merged .pose file path",
    )
    parser.add_argument(
        "-s",
        "--search-mode",
        type=str,
        default="greedy",
        choices=["greedy", "hybrid"],
        help="Retrieval strategy: 'greedy' (exact + fingerspelling) or 'hybrid' (+ PhoBERT FAISS)",
    )
    parser.add_argument(
        "--skip-grammar",
        action="store_true",
        help="Skip ViT5 Text-to-Gloss stage and treat input directly as gloss text",
    )
    parser.add_argument("--model-dir", type=str, default=str(MODEL_DIR), help="ViT5 checkpoint dir")
    parser.add_argument(
        "--grammar-prefix",
        type=str,
        default=GRAMMAR_PREFIX,
        help="Prompt prefix prepended to ViT5 input (pass '' if trained without prefix)",
    )
    parser.add_argument(
        "--pose-dir", type=str, default=str(get_active_pose_dir()), help="Directory of .pose files"
    )
    parser.add_argument(
        "--mapping-file", type=str, default=str(MAPPING_FILE), help="Dictionary JSON file"
    )
    parser.add_argument(
        "--semantic-model",
        type=str,
        default=SEMANTIC_MODEL_PATH,
        help="SentenceTransformer model name or local directory",
    )
    parser.add_argument(
        "--faiss-index", type=str, default=str(FAISS_INDEX_PATH), help="FAISS index file path"
    )
    parser.add_argument(
        "--sentences-txt",
        type=str,
        default=str(SENTENCES_TXT_PATH),
        help="Canonical sentences list aligned with FAISS index",
    )
    parser.add_argument(
        "--semantic-threshold",
        type=float,
        default=SEMANTIC_THRESHOLD,
        help="Minimum cosine similarity for FAISS semantic match",
    )
    parser.add_argument("--width", type=int, default=640, help="Output video width")
    parser.add_argument("--height", type=int, default=360, help="Output video height")
    parser.add_argument("--no-normalize", action="store_true", help="Disable pose normalization")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    load_grammar = (not args.skip_grammar) and has_model_weights(args.model_dir)
    if not args.skip_grammar and not load_grammar:
        print(
            f"[WARN] ViT5 weights not found in '{args.model_dir}'. "
            "Proceeding without neural grammar conversion (use --skip-grammar to silence)."
        )

    pipeline = Text2SignPipeline(
        mapping_file=args.mapping_file,
        pose_dir=args.pose_dir,
        model_dir=args.model_dir,
        grammar_prefix=args.grammar_prefix,
        semantic_model_path=args.semantic_model,
        faiss_index_path=args.faiss_index,
        sentences_txt_path=args.sentences_txt,
        semantic_threshold=args.semantic_threshold,
        load_grammar=load_grammar,
        load_semantic=(args.search_mode == "hybrid"),
    )

    result = pipeline.translate(
        text=args.text,
        output_pose=args.pose,
        output_video=args.video,
        search_mode=args.search_mode,
        skip_grammar=args.skip_grammar,
        normalize=not args.no_normalize,
        out_w=args.width,
        out_h=args.height,
    )

    print("=" * 64)
    print(f"Input Text   : {result.original_text}")
    print(f"VSL Gloss    : {result.gloss_text}")
    print(f"Search Mode  : {result.search_mode}")
    print(f"Pose Dir     : {pipeline.pose_dir}")
    print("Matched Signs:")
    for rec in result.matches:
        print(
            f"  - [{rec.match_type:16s}] '{rec.source_span}' -> "
            f"'{rec.matched_token}' ({rec.video_id}, score={rec.score:.3f})"
        )
    print(f"Pose Output  : {result.pose_path}")
    print(f"Video Output : {result.video_path}")
    print("=" * 64)

    if result.video_path is None:
        print("[ERROR] Video could not be generated (no matching .pose files found).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
