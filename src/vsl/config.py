"""Centralized configuration for the Vietnamese Text-to-Sign Language (VSL) package."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(REPO_ROOT / ".env")


def _resolve_path(env_key: str, default: Path) -> Path:
    val = os.getenv(env_key)
    if not val:
        return default
    p = Path(val).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p)


DATA_DIR: Path = _resolve_path("VSL_DATA_DIR", REPO_ROOT / "data")
MAPPING_FILE: Path = _resolve_path("VSL_MAPPING_FILE", DATA_DIR / "dictionary" / "test.json")
DICTIONARY_CSV: Path = _resolve_path(
    "VSL_DICTIONARY_CSV", DATA_DIR / "dictionary" / "vnDiSL_normalized.csv"
)

SAMPLE_POSE_DIR: Path = DATA_DIR / "sample_poses"
_DEFAULT_POSE_DIR: Path = _resolve_path("VSL_POSE_DIR", DATA_DIR / "poses")


def get_active_pose_dir(pose_dir: Path | str | None = None) -> Path:
    """Return configured pose directory, falling back to `data/sample_poses` if empty."""
    target = Path(pose_dir) if pose_dir else _DEFAULT_POSE_DIR
    if target.is_dir() and any(target.glob("*.pose")):
        return target
    if SAMPLE_POSE_DIR.is_dir() and any(SAMPLE_POSE_DIR.glob("*.pose")):
        return SAMPLE_POSE_DIR
    return target


POSE_DIR: Path = get_active_pose_dir()

MODEL_DIR: Path = _resolve_path("VSL_MODEL_DIR", REPO_ROOT / "models" / "vit5_sign_grammar")
GRAMMAR_PREFIX: str = os.getenv("VSL_GRAMMAR_PREFIX", "sign-grammar: ")

FAISS_INDEX_PATH: Path = _resolve_path(
    "VSL_FAISS_INDEX", DATA_DIR / "semantic" / "phrases.index"
)
SENTENCES_TXT_PATH: Path = _resolve_path(
    "VSL_SENTENCES_TXT", DATA_DIR / "semantic" / "sentences.txt"
)
SEMANTIC_MODEL_PATH: str = os.getenv(
    "VSL_SEMANTIC_MODEL", "VoVanPhuc/sup-SimCSE-VietNamese-phobert-base"
)
SEMANTIC_THRESHOLD: float = float(os.getenv("VSL_SEMANTIC_THRESHOLD", "0.90"))

STATIC_DIR: Path = REPO_ROOT / "app" / "static"
RESULTS_DIR: Path = _resolve_path("VSL_RESULTS_DIR", REPO_ROOT / "results")
HOST: str = os.getenv("VSL_HOST", "0.0.0.0")
PORT: int = int(os.getenv("VSL_PORT", "8000"))


def has_model_weights(model_dir: Path | str | None = None) -> bool:
    """Check whether a local Hugging Face checkpoint directory contains model weights."""
    target = Path(model_dir) if model_dir else MODEL_DIR
    if not target.is_dir():
        return False
    return (target / "config.json").is_file() and (
        (target / "model.safetensors").is_file() or (target / "pytorch_model.bin").is_file()
    )


def describe_environment() -> Dict[str, str]:
    """Return a summary dictionary of resolved asset paths and availability."""
    active_pose_dir = get_active_pose_dir()
    pose_count = len(list(active_pose_dir.glob("*.pose"))) if active_pose_dir.is_dir() else 0
    return {
        "repo_root": str(REPO_ROOT),
        "mapping_file": str(MAPPING_FILE),
        "mapping_exists": str(MAPPING_FILE.is_file()),
        "pose_dir": str(active_pose_dir),
        "pose_count": str(pose_count),
        "model_dir": str(MODEL_DIR),
        "model_ready": str(has_model_weights(MODEL_DIR)),
        "grammar_prefix": repr(GRAMMAR_PREFIX),
        "faiss_index": str(FAISS_INDEX_PATH),
        "faiss_exists": str(FAISS_INDEX_PATH.is_file()),
        "semantic_model": str(SEMANTIC_MODEL_PATH),
        "results_dir": str(RESULTS_DIR),
    }
