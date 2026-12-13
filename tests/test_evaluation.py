"""Unit tests for Text-to-Gloss evaluation metrics and benchmark CSV detection."""

import importlib.util

from vsl.config import DATA_DIR, REPO_ROOT


def _load_eval_module():
    script_path = REPO_ROOT / "scripts" / "eval" / "evaluate_text2gloss.py"
    spec = importlib.util.spec_from_file_location("evaluate_text2gloss", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_perfect_match_metrics():
    mod = _load_eval_module()
    refs = ["tôi muốn đi siêu thị", "hôm nay bạn đi đâu"]
    metrics = mod.compute_metrics(refs, refs, mode="vietnamese")
    assert metrics["WER"] == 0.0
    assert metrics["BLEU"] > 0.99
    assert metrics["ROUGE-1"] > 0.99
    assert metrics["ROUGE-L"] > 0.99


def test_benchmark_csv_auto_detection():
    mod = _load_eval_module()
    sample_csv = DATA_DIR / "benchmarks" / "eval_1k3" / "test_1k3_vit5_base_10e.csv"
    assert sample_csv.is_file()
    res = mod.evaluate_csv(sample_csv, mode="vietnamese")
    assert res["n_samples"] > 1000
    assert 0.0 <= res["WER"] <= 1.0
    assert 0.0 <= res["BLEU"] <= 1.0
