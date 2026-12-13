"""VSL dictionary loader mapping Vietnamese gloss tokens to sign video IDs."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional


class SignDictionary:
    """In-memory lookup table from normalized Vietnamese tokens to VSL video IDs."""

    def __init__(self, mapping_file: str | Path, preferred_dialect: str = "N") -> None:
        self.mapping_file = Path(mapping_file)
        self.preferred_dialect = preferred_dialect

        if not self.mapping_file.is_file():
            raise FileNotFoundError(f"VSL dictionary mapping file not found: {self.mapping_file}")

        with self.mapping_file.open("r", encoding="utf-8") as f:
            raw_groups = json.load(f)

        self.token_to_labels: Dict[str, List[str]] = {}
        self.entry_count = 0

        for group in raw_groups:
            for item in group.get("mapping", []):
                label = item.get("video_id") or item.get("label")
                if not label:
                    continue
                self.entry_count += 1
                for token in item.get("token", {}).get("vi", []):
                    norm_token = unicodedata.normalize("NFC", token).lower().strip()
                    if norm_token:
                        self.token_to_labels.setdefault(norm_token, []).append(label)

    def __contains__(self, token: str) -> bool:
        return unicodedata.normalize("NFC", token).lower().strip() in self.token_to_labels

    def __len__(self) -> int:
        return len(self.token_to_labels)

    def lookup(self, token: str) -> Optional[str]:
        """Return preferred sign video ID for a token (prioritizing Southern dialect `*N`)."""
        norm_token = unicodedata.normalize("NFC", token).lower().strip()
        labels = self.token_to_labels.get(norm_token)
        if not labels:
            return None
        if self.preferred_dialect:
            preferred = next((lbl for lbl in labels if lbl.endswith(self.preferred_dialect)), None)
            if preferred:
                return preferred
        return labels[0]
