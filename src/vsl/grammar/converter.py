"""Text-to-Gloss Seq2Seq inference wrapper supporting ViT5 and BARTpho checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from vsl.config import GRAMMAR_PREFIX, MODEL_DIR


class GrammarConverter:
    """Translate natural Vietnamese text into Vietnamese Sign Language (VSL) gloss grammar."""

    def __init__(
        self,
        model_dir: Optional[str | Path] = None,
        prefix: Optional[str] = None,
        device: Optional[str] = None,
        max_input_length: int = 128,
        max_output_length: int = 256,
        num_beams: int = 5,
    ) -> None:
        self.model_dir = str(model_dir) if model_dir is not None else str(MODEL_DIR)
        self.prefix = GRAMMAR_PREFIX if prefix is None else prefix
        self.max_input_length = max_input_length
        self.max_output_length = max_output_length
        self.num_beams = num_beams

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, use_fast=False)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, use_fast=True)

        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_dir)
        self.model.to(self.device)
        self.model.eval()

    def _prepare_input(self, text: str) -> str:
        cleaned = text.strip()
        if self.prefix and not cleaned.startswith(self.prefix):
            return f"{self.prefix}{cleaned}"
        return cleaned

    def convert(self, text: str, num_beams: Optional[int] = None) -> str:
        """Translate a single Vietnamese sentence to VSL gloss sequence."""
        results = self.convert_batch([text], num_beams=num_beams)
        return results[0] if results else ""

    def convert_batch(
        self,
        texts: List[str],
        num_beams: Optional[int] = None,
        batch_size: int = 16,
    ) -> List[str]:
        """Translate a list of Vietnamese sentences to VSL gloss sequences."""
        if not texts:
            return []

        beams = num_beams if num_beams is not None else self.num_beams
        predictions: List[str] = []

        for start in range(0, len(texts), batch_size):
            batch_texts = [self._prepare_input(t) for t in texts[start : start + batch_size]]
            encoding = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_input_length,
            )
            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_length=self.max_output_length,
                    num_beams=beams,
                    do_sample=False,
                    early_stopping=True,
                )

            decoded = self.tokenizer.batch_decode(
                outputs,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            predictions.extend(item.strip() for item in decoded)

        return predictions


GrammarConvert = GrammarConverter
