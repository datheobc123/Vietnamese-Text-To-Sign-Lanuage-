"""Rule-based Vietnamese tokenizer used by the Seq2Seq baseline."""

from __future__ import annotations

import re
from typing import List


class VietnameseTokenizer:
    """Lightweight Vietnamese word tokenizer handling punctuation, affixes, and fixed phrases."""

    def __init__(self) -> None:
        self.prefixes = ["bất", "vô", "phi", "siêu", "tái", "đa", "nguyên", "phó", "cố", "cựu"]
        self.suffixes = ["hoá", "hóa", "viên", "trưởng", "kiều"]
        self.fixed_phrases = [
            "anh hùng áo vải",
            "nói tóm lại",
            "đáng chú ý là",
            "mặt khác thì",
        ]

    def tokenize(self, text: str) -> List[str]:
        text = re.sub(r'([.,!?()""\-])', r" \1 ", str(text))
        for phrase in self.fixed_phrases:
            text = text.replace(phrase, phrase.replace(" ", "_"))

        words = text.split()
        result: List[str] = []
        i = 0
        while i < len(words):
            curr = words[i].lower()
            if curr in self.prefixes and i + 1 < len(words):
                result.append(f"{words[i]}_{words[i + 1]}")
                i += 2
            elif i + 1 < len(words) and words[i + 1].lower() in self.suffixes:
                result.append(f"{words[i]}_{words[i + 1]}")
                i += 2
            else:
                result.append(words[i])
                i += 1
        return result
