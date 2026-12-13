"""Vietnamese text tokenization and Unicode NFD fingerspelling decomposition."""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional, Tuple

TONE_MARKS: Dict[str, str] = {
    "\u0300": "dấu huyền",
    "\u0301": "dấu sắc",
    "\u0303": "dấu ngã",
    "\u0309": "dấu chấm hỏi",
    "\u0323": "dấu nặng",
}

_PUNCT_PATTERN = re.compile(r"^[^\w\s]+$", re.UNICODE)


def split_words_and_punctuation(text: str) -> List[str]:
    """Split input text into word tokens and punctuation marks."""
    normalized = unicodedata.normalize("NFC", text)
    return re.findall(r"\w+|[^\w\s]", normalized, re.UNICODE)


def is_punctuation(token: str) -> bool:
    """Return True if a token consists purely of punctuation symbols."""
    return bool(_PUNCT_PATTERN.match(token))


def decompose_vietnamese_word(word: str) -> Tuple[List[str], Optional[str]]:
    """Decompose a Vietnamese word into base letters (preserving vowel diacritics) and tone mark."""
    nfc_word = unicodedata.normalize("NFC", word.strip())
    chars: List[str] = []
    tone: Optional[str] = None

    for ch in nfc_word:
        decomposed = unicodedata.normalize("NFD", ch)
        base_parts: List[str] = []
        for codepoint in decomposed:
            if codepoint in TONE_MARKS:
                tone = TONE_MARKS[codepoint]
            else:
                base_parts.append(codepoint)
        recomposed = unicodedata.normalize("NFC", "".join(base_parts)).lower()
        if recomposed:
            chars.append(recomposed)

    return chars, tone
