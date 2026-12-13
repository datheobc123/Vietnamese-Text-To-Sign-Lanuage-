"""Hybrid VSL sign token retriever: Greedy Exact Match + PhoBERT FAISS + NFD Fingerspelling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from vsl.config import (
    FAISS_INDEX_PATH,
    MAPPING_FILE,
    SEMANTIC_MODEL_PATH,
    SEMANTIC_THRESHOLD,
    SENTENCES_TXT_PATH,
)
from vsl.retrieval.dictionary import SignDictionary
from vsl.retrieval.tokenizer import (
    decompose_vietnamese_word,
    is_punctuation,
    split_words_and_punctuation,
)


@dataclass(frozen=True)
class MatchRecord:
    """Diagnostic record describing how a gloss span mapped to a VSL video ID."""

    source_span: str
    matched_token: str
    video_id: str
    match_type: str  # "exact" | "semantic" | "fingerspell_char" | "fingerspell_tone"
    score: float = 1.0


class SignRetriever:
    """Retrieve a sequence of VSL sign video IDs from a Vietnamese gloss sentence."""

    def __init__(
        self,
        mapping_file: Optional[str | Path] = None,
        semantic_model_path: Optional[str | Path] = None,
        faiss_index_path: Optional[str | Path] = None,
        sentences_txt_path: Optional[str | Path] = None,
        semantic_threshold: float = SEMANTIC_THRESHOLD,
        load_semantic: bool = False,
    ) -> None:
        self.dictionary = SignDictionary(mapping_file or MAPPING_FILE)
        self.semantic_threshold = semantic_threshold

        self.semantic_model_path = (
            str(semantic_model_path) if semantic_model_path is not None else SEMANTIC_MODEL_PATH
        )
        self.faiss_index_path = Path(faiss_index_path) if faiss_index_path else FAISS_INDEX_PATH
        self.sentences_txt_path = (
            Path(sentences_txt_path) if sentences_txt_path else SENTENCES_TXT_PATH
        )

        self.semantic_model = None
        self.faiss_index = None
        self.sentences: List[str] = []
        self._search_cache: Dict[str, Tuple[Optional[str], float]] = {}

        if load_semantic:
            self.load_semantic_resources()

    @property
    def semantic_ready(self) -> bool:
        return (
            self.semantic_model is not None
            and self.faiss_index is not None
            and len(self.sentences) > 0
        )

    def load_semantic_resources(self) -> bool:
        """Lazily load PhoBERT SentenceTransformer and FAISS index for hybrid search."""
        if self.semantic_ready:
            return True
        if not (self.faiss_index_path.is_file() and self.sentences_txt_path.is_file()):
            return False

        import faiss
        from sentence_transformers import SentenceTransformer

        self.semantic_model = SentenceTransformer(self.semantic_model_path)
        self.faiss_index = faiss.read_index(str(self.faiss_index_path))
        self.sentences = [
            line.strip()
            for line in self.sentences_txt_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return True

    def semantic_search_phrase(self, sub_phrase: str) -> Tuple[Optional[str], float]:
        """Query FAISS index for the closest canonical phrase (cosine similarity)."""
        if not self.semantic_ready:
            return None, 0.0

        if sub_phrase in self._search_cache:
            return self._search_cache[sub_phrase]

        query_emb = self.semantic_model.encode(
            [sub_phrase], convert_to_numpy=True, normalize_embeddings=True
        )
        scores, indices = self.faiss_index.search(np.asarray(query_emb, dtype="float32"), 1)
        score = float(scores[0][0])
        matched_idx = int(indices[0][0])

        result: Tuple[Optional[str], float] = (None, 0.0)
        if 0 <= matched_idx < len(self.sentences):
            result = (self.sentences[matched_idx], score)

        self._search_cache[sub_phrase] = result
        return result

    def _greedy_submatch(self, phrase: str) -> Tuple[Optional[str], Optional[str]]:
        tokens = split_words_and_punctuation(phrase.lower())
        n = len(tokens)
        for length in range(n, 0, -1):
            for start in range(0, n - length + 1):
                candidate = " ".join(tokens[start : start + length])
                label = self.dictionary.lookup(candidate)
                if label:
                    return candidate, label
        return None, None

    def retrieve_with_trace(
        self,
        text: str,
        search_mode: str = "greedy",
        threshold: Optional[float] = None,
    ) -> List[MatchRecord]:
        """Map Vietnamese gloss text to VSL sign video IDs with per-token match diagnostics."""
        if search_mode not in {"greedy", "hybrid"}:
            raise ValueError(f"Unsupported search_mode '{search_mode}'. Use 'greedy' or 'hybrid'.")

        if search_mode == "hybrid" and not self.semantic_ready:
            try:
                self.load_semantic_resources()
            except Exception as exc:
                print(f"[WARN] Could not load semantic resources ({exc}); falling back to greedy.")

        active_threshold = self.semantic_threshold if threshold is None else threshold
        tokens = split_words_and_punctuation(text.lower().strip())
        n = len(tokens)
        records: List[MatchRecord] = []
        i = 0

        while i < n:
            exact_label: Optional[str] = None
            exact_span = ""
            exact_len = 0
            for length in range(n - i, 0, -1):
                candidate = " ".join(tokens[i : i + length])
                label = self.dictionary.lookup(candidate)
                if label:
                    exact_label = label
                    exact_span = candidate
                    exact_len = length
                    break

            if exact_label:
                records.append(
                    MatchRecord(
                        source_span=exact_span,
                        matched_token=exact_span,
                        video_id=exact_label,
                        match_type="exact",
                        score=1.0,
                    )
                )
                i += exact_len
                continue

            token = tokens[i]
            if is_punctuation(token):
                i += 1
                continue

            semantic_matched = False
            if search_mode == "hybrid" and self.semantic_ready:
                for length in range(n - i, 0, -1):
                    sub_phrase = " ".join(tokens[i : i + length])
                    matched_text, score = self.semantic_search_phrase(sub_phrase)
                    if matched_text and score >= active_threshold:
                        cand, label = self._greedy_submatch(matched_text)
                        if label and cand:
                            records.append(
                                MatchRecord(
                                    source_span=sub_phrase,
                                    matched_token=cand,
                                    video_id=label,
                                    match_type="semantic",
                                    score=score,
                                )
                            )
                            i += length
                            semantic_matched = True
                            break

            if semantic_matched:
                continue

            chars, tone = decompose_vietnamese_word(token)
            for ch in chars:
                label = self.dictionary.lookup(ch)
                if label:
                    records.append(
                        MatchRecord(
                            source_span=token,
                            matched_token=ch,
                            video_id=label,
                            match_type="fingerspell_char",
                            score=1.0,
                        )
                    )
            if tone:
                tone_label = self.dictionary.lookup(tone)
                if tone_label:
                    records.append(
                        MatchRecord(
                            source_span=token,
                            matched_token=tone,
                            video_id=tone_label,
                            match_type="fingerspell_tone",
                            score=1.0,
                        )
                    )
            i += 1

        return records

    def get_video_ids(
        self,
        text: str,
        search_mode: str = "greedy",
        threshold: Optional[float] = None,
    ) -> List[str]:
        return [
            rec.video_id
            for rec in self.retrieve_with_trace(text, search_mode=search_mode, threshold=threshold)
        ]
