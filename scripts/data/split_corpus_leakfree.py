#!/usr/bin/env python3
"""Create leak-free, deduplicated, group-disjoint splits for VSL-10K and VSL-1k3.

Guarantees:
1. Drops rows with missing/empty inputs or targets.
2. Deduplicates exact and punctuation/case/underscore-normalized duplicates via canonical group keys.
3. Resolves conflicting labels for identical normalized inputs via deterministic majority vote.
4. Eliminates ALL cross-corpus overlap between VSL-10K and VSL-1k3 (0% shared group keys).
5. Produces strictly disjoint train / val / test splits for VSL-10K and VSL-1k3 (seed=42)
   and programmatically asserts 0% leakage across every split pair.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from vsl.config import DATA_DIR


def clean_text(text: object) -> str:
    if text is None:
        return ""
    s = str(text).strip()
    if s.lower() == "nan":
        return ""
    return re.sub(r"\s+", " ", s)


def norm_basic(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def group_key(text: str) -> str:
    """Aggressive normalization key to detect exact, case, underscore, and punctuation duplicates."""
    s = text.lower().replace("_", " ")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_csv_pairs(path: Path, in_col: str, out_col: str) -> Tuple[List[Tuple[str, str]], int]:
    pairs: List[Tuple[str, str]] = []
    dropped_empty = 0
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            inp = clean_text(row.get(in_col, ""))
            out = clean_text(row.get(out_col, ""))
            if not inp or not out:
                dropped_empty += 1
                continue
            pairs.append((inp, out))
    return pairs, dropped_empty


def deduplicate_by_group_key(
    pairs: List[Tuple[str, str]],
) -> Tuple[List[Tuple[str, str]], Dict[str, int]]:
    """Collapse rows sharing the same group_key using deterministic majority vote."""
    groups: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    order: List[str] = []
    for inp, out in pairs:
        gk = group_key(inp)
        if not gk:
            continue
        if gk not in groups:
            order.append(gk)
        groups[gk].append((inp, out))

    deduped: List[Tuple[str, str]] = []
    conflict_groups = 0
    for gk in order:
        items = groups[gk]
        distinct_outs = {norm_basic(o) for _, o in items}
        if len(distinct_outs) > 1:
            conflict_groups += 1
        # Deterministic majority vote on (norm_basic(inp), norm_basic(out))
        counts = Counter((norm_basic(i), norm_basic(o)) for i, o in items)
        best_norm_pair, _ = max(
            counts.items(),
            key=lambda kv: (kv[1], -next(idx for idx, (i, o) in enumerate(items) if (norm_basic(i), norm_basic(o)) == kv[0])),
        )
        # Pick the first original-cased pair matching best_norm_pair
        chosen = next(
            (i, o)
            for i, o in items
            if (norm_basic(i), norm_basic(o)) == best_norm_pair
        )
        deduped.append(chosen)

    stats = {
        "valid_rows": len(pairs),
        "unique_group_keys": len(deduped),
        "duplicates_removed": len(pairs) - len(deduped),
        "conflicting_input_groups_resolved": conflict_groups,
    }
    return deduped, stats


def split_three_way(
    items: List[Tuple[str, str]],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], List[Tuple[str, str]]]:
    idx = list(range(len(items)))
    rng = random.Random(seed)
    rng.shuffle(idx)
    n = len(items)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    train = [items[i] for i in idx[:n_train]]
    val = [items[i] for i in idx[n_train : n_train + n_val]]
    test = [items[i] for i in idx[n_train + n_val :]]
    return train, val, test


def write_pairs_csv(path: Path, pairs: List[Tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["input", "output"])
        writer.writerows(pairs)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create leak-free VSL-10K and VSL-1k3 splits")
    parser.add_argument(
        "--vsl10k-csv",
        type=Path,
        default=DATA_DIR / "Corpus-Vie-VSL-10k" / "Corpus-Vie-VSL-10K.csv",
    )
    parser.add_argument(
        "--vsl1k3-csv",
        type=Path,
        default=DATA_DIR / "Corpus-Vie-VSL-1k3" / "new_1k3_test_with_predict.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_DIR / "splits_leakfree",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_10k, dropped_10k = load_csv_pairs(args.vsl10k_csv, "input", "output")
    raw_1k3, dropped_1k3 = load_csv_pairs(args.vsl1k3_csv, "vn", "nnkh")

    dedup_10k, stats_10k = deduplicate_by_group_key(raw_10k)
    dedup_1k3, stats_1k3 = deduplicate_by_group_key(raw_1k3)

    keys_1k3 = {group_key(inp) for inp, _ in dedup_1k3}
    overlap_10k_items = [(i, o) for i, o in dedup_10k if group_key(i) in keys_1k3]
    overlap_keys = sorted({group_key(i) for i, _ in overlap_10k_items})

    # Remove cross-corpus overlapping items from VSL-10K so VSL-10K models NEVER see any VSL-1k3 input
    clean_10k = [(i, o) for i, o in dedup_10k if group_key(i) not in keys_1k3]

    # Split VSL-10K: 72% train / 8% val / 20% test (train+val = 80%, test = 20%)
    t10_train, t10_val, t10_test = split_three_way(clean_10k, 0.72, 0.08, seed=args.seed)

    # Split VSL-1k3 (deduplicated): 70% train / 10% val / 20% test
    t13_train, t13_val, t13_test = split_three_way(dedup_1k3, 0.70, 0.10, seed=args.seed)

    # Programmatic leak-free verification assertions
    def keys_of(xs: List[Tuple[str, str]]) -> set:
        return {group_key(i) for i, _ in xs}

    k10_tr, k10_va, k10_te = keys_of(t10_train), keys_of(t10_val), keys_of(t10_test)
    k13_tr, k13_va, k13_te = keys_of(t13_train), keys_of(t13_val), keys_of(t13_test)
    k10_all = k10_tr | k10_va | k10_te
    k13_all = k13_tr | k13_va | k13_te

    assert not (k10_tr & k10_va), "Leakage between vsl10k train and val!"
    assert not (k10_tr & k10_te), "Leakage between vsl10k train and test!"
    assert not (k10_va & k10_te), "Leakage between vsl10k val and test!"
    assert not (k13_tr & k13_va), "Leakage between vsl1k3 train and val!"
    assert not (k13_tr & k13_te), "Leakage between vsl1k3 train and test!"
    assert not (k13_va & k13_te), "Leakage between vsl1k3 val and test!"
    assert not (k10_all & k13_all), "Cross-corpus leakage between VSL-10K and VSL-1k3!"

    # Save all splits
    write_pairs_csv(args.output_dir / "vsl10k_train.csv", t10_train)
    write_pairs_csv(args.output_dir / "vsl10k_val.csv", t10_val)
    write_pairs_csv(args.output_dir / "vsl10k_test.csv", t10_test)

    write_pairs_csv(args.output_dir / "vsl1k3_eval_dedup_strict.csv", dedup_1k3)
    write_pairs_csv(args.output_dir / "vsl1k3_eval_raw_valid.csv", raw_1k3)
    write_pairs_csv(args.output_dir / "vsl1k3_train.csv", t13_train)
    write_pairs_csv(args.output_dir / "vsl1k3_val.csv", t13_val)
    write_pairs_csv(args.output_dir / "vsl1k3_test.csv", t13_test)

    # Also measure what naive 80/20 split leakage on raw VSL-10K would have been (for report!)
    raw_idx = list(range(len(raw_10k)))
    rng = random.Random(args.seed)
    rng.shuffle(raw_idx)
    naive_tr_keys = {group_key(raw_10k[i][0]) for i in raw_idx[:8000]}
    naive_te_items = [raw_10k[i] for i in raw_idx[8000:]]
    naive_leaked_test_rows = sum(1 for inp, _ in naive_te_items if group_key(inp) in naive_tr_keys)

    report = {
        "seed": args.seed,
        "vsl10k": {
            "raw_total_rows": len(raw_10k) + dropped_10k,
            "dropped_empty_rows": dropped_10k,
            **stats_10k,
            "cross_corpus_overlaps_removed": len(overlap_10k_items),
            "cross_corpus_overlap_keys": overlap_keys,
            "final_clean_unique_pairs": len(clean_10k),
            "splits": {
                "train": len(t10_train),
                "val": len(t10_val),
                "test": len(t10_test),
            },
            "naive_80_20_duplicate_leak_test_rows": naive_leaked_test_rows,
            "naive_80_20_duplicate_leak_pct": round(naive_leaked_test_rows / max(1, len(naive_te_items)) * 100, 2),
        },
        "vsl1k3": {
            "raw_total_rows": len(raw_1k3) + dropped_1k3,
            "dropped_empty_rows": dropped_1k3,
            **stats_1k3,
            "splits": {
                "eval_dedup_strict": len(dedup_1k3),
                "eval_raw_valid": len(raw_1k3),
                "train": len(t13_train),
                "val": len(t13_val),
                "test": len(t13_test),
            },
        },
        "leakage_checks": {
            "vsl10k_train_val_overlap": len(k10_tr & k10_va),
            "vsl10k_train_test_overlap": len(k10_tr & k10_te),
            "vsl10k_val_test_overlap": len(k10_va & k10_te),
            "vsl1k3_train_val_overlap": len(k13_tr & k13_va),
            "vsl1k3_train_test_overlap": len(k13_tr & k13_te),
            "vsl1k3_val_test_overlap": len(k13_va & k13_te),
            "cross_corpus_vsl10k_vsl1k3_overlap": len(k10_all & k13_all),
        },
    }

    report_path = args.output_dir / "audit_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nSaved all leak-free splits and audit report to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
