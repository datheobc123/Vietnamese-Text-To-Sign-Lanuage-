#!/usr/bin/env python3
"""Build PhoBERT SentenceTransformer FAISS index and canonical sentences file."""

from __future__ import annotations

import argparse
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

from vsl.config import (
    DICTIONARY_CSV,
    FAISS_INDEX_PATH,
    SEMANTIC_MODEL_PATH,
    SENTENCES_TXT_PATH,
)


def build_index(
    csv_path: Path,
    model_name_or_path: str,
    index_output: Path,
    sentences_output: Path,
    embeddings_output: Path | None = None,
    batch_size: int = 32,
) -> int:
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    df = df[df["Meaning"].notna()]
    meanings = (
        df["Meaning"]
        .astype(str)
        .str.replace("_", " ", regex=False)
        .str.lower()
        .str.strip()
    )
    sentences = list(dict.fromkeys(m for m in meanings.tolist() if m))
    print(f"Loaded {len(sentences)} unique VSL dictionary phrases from {csv_path}")

    model = SentenceTransformer(model_name_or_path)
    all_embs = []
    for start in tqdm(range(0, len(sentences), batch_size), desc="Encoding phrases"):
        batch = sentences[start : start + batch_size]
        emb = model.encode(batch, convert_to_numpy=True, normalize_embeddings=True)
        all_embs.append(emb)

    embeddings = np.vstack(all_embs).astype("float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    index_output.parent.mkdir(parents=True, exist_ok=True)
    sentences_output.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_output))
    sentences_output.write_text("\n".join(sentences) + "\n", encoding="utf-8")

    if embeddings_output is not None:
        embeddings_output.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(embeddings_output), embeddings)

    print(f"Saved FAISS index ({index.ntotal} vectors, dim={embeddings.shape[1]}) -> {index_output}")
    print(f"Saved canonical phrase list -> {sentences_output}")
    return int(index.ntotal)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build FAISS index for VSL Hybrid Semantic Search")
    parser.add_argument("--csv", type=Path, default=DICTIONARY_CSV)
    parser.add_argument("--model", type=str, default=SEMANTIC_MODEL_PATH)
    parser.add_argument("--index-out", type=Path, default=FAISS_INDEX_PATH)
    parser.add_argument("--sentences-out", type=Path, default=SENTENCES_TXT_PATH)
    parser.add_argument("--embeddings-out", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    build_index(
        csv_path=args.csv,
        model_name_or_path=args.model,
        index_output=args.index_out,
        sentences_output=args.sentences_out,
        embeddings_output=args.embeddings_out,
        batch_size=args.batch_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
