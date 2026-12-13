#!/usr/bin/env python3
"""Build VSL JSON dictionary mapping (`test.json`) from normalized dictionary CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from vsl.config import DICTIONARY_CSV, MAPPING_FILE


def build_dictionary_json(input_csv: Path, output_json: Path) -> int:
    df = pd.read_csv(input_csv, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=["ID_video", "Meaning"])

    mapping_entries = []
    for _, row in df.iterrows():
        vid = str(row["ID_video"]).strip()
        meaning = str(row["Meaning"]).replace("_", " ").strip()
        if not vid or not meaning:
            continue
        mapping_entries.append({"label": vid, "token": {"vi": [meaning]}})

    payload = [
        {
            "country": "vn",
            "description": "Normalized Vietnamese Sign Language (VSL) vocabulary mapping.",
            "mapping": mapping_entries,
        }
    ]
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(mapping_entries)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate VSL dictionary JSON from CSV")
    parser.add_argument("--input", type=Path, default=DICTIONARY_CSV, help="Normalized VSL CSV")
    parser.add_argument("--output", type=Path, default=MAPPING_FILE, help="Output JSON path")
    args = parser.parse_args()

    count = build_dictionary_json(args.input, args.output)
    print(f"Wrote {count} dictionary entries to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
