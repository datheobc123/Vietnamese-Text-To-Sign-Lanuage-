# Vietnamese Text-to-Sign Language (VSL) Translation & Synthesis Framework

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%20|%203.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Web%20Demo-009688.svg)](https://fastapi.tiangolo.com/)

A reproducible, modular end-to-end framework for translating natural Vietnamese text into **Vietnamese Sign Language (VSL)** skeletal pose sequences and MP4 sign language videos, together with the full **Text-to-Gloss benchmark suite** (ViT5-base, ViT5-large, BARTpho, and GRU+Attention Seq2Seq), **Hybrid Sign Retrieval** (Greedy Longest N-Gram + PhoBERT/FAISS Semantic Search + Unicode NFD Fingerspelling), and **latency/rendering evaluation tools**.

> **For Reviewers & Editors**: See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for a step-by-step verification checklist, exact hardware/software versions, random seeds, expected numerical outputs, and known implementation caveats.

---

## 1. System Architecture

```text
                       ┌──────────────────────────────────────┐
                       │      Input Vietnamese Sentence       │
                       └──────────────────┬───────────────────┘
                                          │
                                          ▼
          ┌──────────────────────────────────────────────────────────────┐
          │   Stage 1: Neural Text-to-Gloss Grammar Conversion           │
          │   Fine-tuned ViT5 / BARTpho (src/vsl/grammar/converter.py)   │
          │   Reorders natural Vietnamese syntax into VSL gloss grammar  │
          └───────────────────────────────┬──────────────────────────────┘
                                          │
                                          ▼
          ┌──────────────────────────────────────────────────────────────┐
          │   Stage 2: Hybrid Sign Retrieval Engine                      │
          │   (src/vsl/retrieval/retriever.py)                           │
          │   1. Greedy Exact Match   : Longest dictionary n-gram match  │
          │   2. Semantic Search      : PhoBERT + FAISS cosine match     │
          │   3. NFD Fingerspelling   : Vowel-preserving letter + tone   │
          └───────────────────────────────┬──────────────────────────────┘
                                          │
                                          ▼
          ┌──────────────────────────────────────────────────────────────┐
          │   Stage 3: Pose Stitching, Smoothing & Normalization         │
          │   (src/vsl/pose/stitching.py)                                │
          │   - Hold Frames (default: 5) between consecutive signs       │
          │   - Linear Transition Interpolation (default: 6 frames)      │
          │   - Body Scale & Center Normalization (pose-format)          │
          └───────────────────────────────┬──────────────────────────────┘
                                          │
                                          ▼
          ┌──────────────────────────────────────────────────────────────┐
          │   Stage 4: Skeleton Video Rendering                          │
          │   (src/vsl/pose/visualizer.py -> MP4 H.264 @ 640x360)        │
          └───────────────────────────────┬──────────────────────────────┘
                            ┌─────────────┴─────────────┐
                            ▼                           ▼
                 CLI (scripts/run_cli.py)     FastAPI App (app/server.py)
```

---

## 2. Repository Layout

```text
.
├── README.md                              # Project documentation (this file)
├── docs/
│   ├── REPRODUCIBILITY.md                 # Reviewer/Editor reproducibility guide & verified tables
│   ├── text2gloss_results_report.pdf      # Leak-free Text-to-Gloss experimental report (PDF)
│   └── text2gloss_results_report.tex      # LaTeX source for the experimental report
├── pyproject.toml                         # Editable package & pytest configuration
├── requirements.txt                       # Tested Python dependencies
├── environment.yml                        # Conda environment specification
├── .env.example                           # Environment variable template
├── src/vsl/                               # Core installable Python package (`vsl-text2sign`)
│   ├── config.py                          # Centralized relative paths & VSL_* env overrides
│   ├── pipeline.py                        # Unified Text2SignPipeline orchestrator
│   ├── grammar/converter.py               # ViT5 / BARTpho Text-to-Gloss inference wrapper
│   ├── retrieval/
│   │   ├── tokenizer.py                   # Vietnamese Unicode NFD decomposition (letters + tones)
│   │   ├── dictionary.py                  # VSL JSON dictionary loader (4,360 variants, *N priority)
│   │   └── retriever.py                   # Greedy + Hybrid PhoBERT/FAISS + Fingerspelling engine
│   ├── pose/
│   │   ├── stitching.py                   # Hold frames, linear transition smoothing, normalization
│   │   ├── visualizer.py                  # Aspect-ratio-preserving skeleton video renderer
│   │   └── interpolation.py               # Temporal FPS interpolation (pose-format 0.10–0.15+)
│   └── seq2seq/                           # BiGRU + Bahdanau Attention baseline (model/dataset/tokenizer)
├── app/
│   ├── server.py                          # FastAPI server (`/`, `/health`, `/translate`)
│   └── static/                            # Interactive Web UI (`index.html`, branding assets)
├── scripts/
│   ├── run_cli.py                         # Single-sentence CLI translator
│   ├── run_batch.py                       # Batch inference with per-token CSV diagnostics
│   ├── interpolate_pose.py                # CLI pose FPS interpolation utility
│   ├── data/
│   │   ├── dataset_stats.py               # Dictionary & Corpus-Vie-VSL-10K statistics
│   │   ├── prepare_dictionary.py          # Rebuild `test.json` from `vnDiSL_normalized.csv`
│   │   ├── split_corpus.py                # Deterministic 80/20 train/test split (seed=42)
│   │   ├── split_corpus_leakfree.py       # Deduplicated, 0%-overlap splits for VSL-10K & VSL-1k3
│   │   └── build_faiss_index.py           # Rebuild PhoBERT FAISS `phrases.index` & `sentences.txt`
│   ├── train/
│   │   ├── train_vit5.py                  # Fine-tune ViT5-base / ViT5-large (Seq2SeqTrainer)
│   │   ├── train_bartpho.py               # Fine-tune BARTpho-syllable / BARTpho-word
│   │   ├── train_seq2seq.py               # Train BiGRU + Attention Seq2Seq baseline
│   │   ├── train_text2gloss_hf.py         # Unified leak-free trainer/evaluator (ViT5/BARTpho/PhoBERT)
│   │   └── train_text2gloss_seq2seq.py    # Unified leak-free BiGRU+Attention trainer/evaluator
│   └── eval/
│       ├── infer_text2gloss.py            # Batch Text-to-Gloss inference (configurable beam width)
│       ├── evaluate_text2gloss.py         # Compute WER, BLEU, ROUGE-1/2/L (single CSV or table)
│       ├── benchmark_retrieval.py         # Latency benchmark: Greedy vs. Hybrid retrieval
│       └── benchmark_rendering.py         # Rendering speed benchmark: 640x360 vs. 1280x720
├── tests/                                 # Automated pytest unit & integration tests (15 tests)
├── data/
│   ├── Corpus-Vie-VSL-10k/                # 10,000-pair Vietnamese <-> VSL parallel corpus
│   ├── Corpus-Vie-VSL-1k3/                # 1.3K benchmark evaluation split
│   ├── splits_leakfree/                   # Audited 0%-overlap splits (`audit_report.json` + CSVs)
│   ├── benchmarks/                        # Legacy & leak-free prediction CSVs + summary JSON/CSV
│   ├── dictionary/                        # `test.json` (4,360 entries) & `vnDiSL_normalized.csv`
│   ├── semantic/                          # Prebuilt `phrases.index` & `sentences.txt`
│   ├── sample_poses/                      # 12 curated `.pose` clips for immediate smoke testing
│   └── poses/                             # Target directory for full `.pose` archive (external)
├── models/vit5_sign_grammar/              # Target directory for fine-tuned ViT5 weights (external)
└── results/                               # Default output directory for generated videos/poses
```

---

## 3. Environment Setup

### Prerequisites
- **OS**: Linux (Ubuntu 20.04/22.04/24.04 tested) or macOS / Windows WSL2
- **Python**: `3.10` or `3.11` (verified on Python `3.10.19`)
- **FFmpeg**: Required for H.264 MP4 encoding via `vidgear` / `opencv`
  ```bash
  sudo apt-get update && sudo apt-get install -y ffmpeg
  ```
- **GPU (Optional)**: NVIDIA GPU with CUDA recommended for ViT5/BARTpho training & inference (CPU execution is fully supported).

### Option A: Using `uv` (Recommended — Fast)
```bash
uv venv .venv --python 3.10
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install --no-build-isolation -e .
```

### Option B: Standard `venv` + `pip`
```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### Option C: Conda / Mamba
```bash
conda env create -f environment.yml
conda activate vsl-text2sign
```

> **GPU Architecture Compatibility Note**: Latest PyTorch `cu128`/`cu130` wheels target Turing (`sm_75`, e.g., RTX 20xx/RTX 8000) and newer GPUs. If you are running on older Pascal GPUs (`sm_61`, e.g., Tesla P40 / GTX 1080 Ti), install a compatible CUDA wheel first (e.g., `pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124`). On mixed-GPU servers, set `export CUDA_DEVICE_ORDER=PCI_BUS_ID` before `CUDA_VISIBLE_DEVICES`.

---

## 4. Quickstart

No external weight downloads are needed to verify the installation, tests, benchmark tables, and sample video rendering:

```bash
# 1. Run all 15 automated unit & integration tests (including FastAPI & non-blank video check)
pytest tests/ -v

# 2. Reproduce dictionary & parallel corpus statistics
python scripts/data/dataset_stats.py

# 3. Reproduce all quantitative Text-to-Gloss benchmark tables
python scripts/eval/evaluate_text2gloss.py --benchmark-dir data/benchmarks/eval_1k3 --mode vietnamese
python scripts/eval/evaluate_text2gloss.py --benchmark-dir data/benchmarks/beam_ablation --mode vietnamese

# 4. Run end-to-end pose stitching + skeleton MP4 rendering using bundled sample poses
python scripts/run_cli.py -t "Chào bạn" --skip-grammar -v results/demo_chao.mp4 -p results/demo_chao.pose
python scripts/run_cli.py -t "Muốn đi siêu thị" --skip-grammar -v results/demo_sieuthi.mp4 -p results/demo_sieuthi.pose
```

---

## 5. Pretrained Models & Full Dataset Setup

Large binary artifacts exceed GitHub's 100 MB file limit and are hosted externally:

| Asset | Size | Target Location (Default) | Environment Override | Download Link |
| :--- | ---: | :--- | :--- | :--- |
| Leak-free Text-to-Gloss Checkpoints (ViT5-base/large, BARTpho, PhoBERT2PhoBERT, Seq2Seq — VSL-10K & VSL-1k3) | ~16 GB (all) / ~868 MB (`vit5_base`) | `vsl10k/...` or `vsl1k3/...` | `VSL_MODEL_DIR` | [checkpoints](https://drive.google.com/drive/folders/1kAfLVzR7oKIXuoUt3ioofNMXyxDExnFm?usp=sharing) |
| Full VSL Pose Keypoint Library (4,374 `.pose` files, `pose-format`) | ~17 GB | `data/poses/` | `VSL_POSE_DIR` | [Google Drive (`pose_format.zip`)](https://drive.google.com/file/d/1--kB4G0R-iYWNw-WOa45FrboKPbWPvwE/view?usp=sharing) |
| PhoBERT Semantic Embedding Model | ~518 MB | Auto-downloaded from HF Hub | `VSL_SEMANTIC_MODEL` | [`VoVanPhuc/sup-SimCSE-VietNamese-phobert-base`](https://huggingface.co/VoVanPhuc/sup-SimCSE-VietNamese-phobert-base) |

### Downloading & Extracting the Pose Keypoint Library (`pose_format.zip`)

Download [`pose_format.zip`](https://drive.google.com/file/d/1--kB4G0R-iYWNw-WOa45FrboKPbWPvwE/view?usp=sharing) from Google Drive (via browser or `gdown`) and ensure `data/poses/` (or `VSL_POSE_DIR`) directly contains the extracted `*.pose` files:

```bash
pip install gdown
gdown --fuzzy "https://drive.google.com/file/d/1--kB4G0R-iYWNw-WOa45FrboKPbWPvwE/view?usp=sharing" -O pose_format.zip
unzip -q pose_format.zip -d data/
# If extracted into `data/pose_format/`, either move `*.pose` into `data/poses/`
# or point `VSL_POSE_DIR` directly to the extracted folder (relative paths resolve from repo root):
export VSL_POSE_DIR="data/pose_format"
```

You can configure custom locations via `.env` (copy `.env.example` to `.env`) or export environment variables directly (relative paths are resolved automatically from the repository root):

```bash
export VSL_MODEL_DIR="models/vit5_sign_grammar"
export VSL_POSE_DIR="data/poses"
export VSL_SEMANTIC_MODEL="VoVanPhuc/sup-SimCSE-VietNamese-phobert-base"
```

---

## 6. Usage

### 6.1 Command-Line Interface (CLI)
```bash
# Full neural Text-to-Gloss + Greedy Search + Skeleton Rendering
python scripts/run_cli.py -t "Tôi muốn đi siêu thị ." -s greedy -v results/out_greedy.mp4 -p results/out_greedy.pose

# Full neural Text-to-Gloss + Hybrid PhoBERT/FAISS Semantic Search
python scripts/run_cli.py -t "Tôi muốn đi siêu thị ." -s hybrid -v results/out_hybrid.mp4 -p results/out_hybrid.pose

# Batch processing with per-token diagnostic CSV (`results/batch_test/translation_log.csv`)
python scripts/run_batch.py --search-mode greedy --output-dir results/batch_test

# Temporal FPS interpolation of an existing .pose clip
python scripts/interpolate_pose.py --pose data/sample_poses/chao.pose --fps 24 --output results/chao_24fps.mp4
```

### 6.2 FastAPI Web Application
```bash
uvicorn app.server:app --host 0.0.0.0 --port 8000
```
- Open **`http://localhost:8000`** in a browser to translate Vietnamese text interactively and toggle between **Greedy** and **Hybrid** retrieval modes.
- Health check endpoint: `GET http://localhost:8000/health`
- Translation REST endpoint: `POST http://localhost:8000/translate` (`form-data`: `text`, `search_mode=greedy|hybrid`).

---

## 7. Experiments & Benchmarks

### 7.1 Text-to-Gloss Model Comparison
```bash
python scripts/eval/evaluate_text2gloss.py --benchmark-dir data/benchmarks/eval_1k3 --mode vietnamese
```
Verified output (`use_stemmer=False`, diacritics preserved, corpus-level BLEU):

| Model / Checkpoint | Samples | WER (%) ↓ | BLEU (%) ↑ | ROUGE-1 (%) ↑ | ROUGE-2 (%) ↑ | ROUGE-L (%) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bartpho_base-1k3-23e` | 1,241 | **57.70** | **32.57** | 87.87 | 65.59 | 76.00 |
| `test_1k3_vit5_large_10e` | 1,241 | 61.76 | 31.93 | **87.94** | 65.93 | **76.18** |
| `test_1k3_vit5_large_5e` | 1,241 | 65.23 | 30.62 | 87.88 | **65.94** | 76.17 |
| `test_1k3_vit5_base_15e` | 1,241 | 69.43 | 29.63 | 87.33 | 65.66 | 75.86 |
| `test_1k3_vit5_base_10e` | 1,241 | 77.71 | 27.53 | 86.91 | 65.39 | 75.39 |
| `test_1k3_vit5_base_5e` | 1,241 | 132.06 | 19.13 | 84.41 | 63.77 | 73.51 |
| `seq2seq_1k3-150e` | 249 | 108.68 | 4.38 | 41.34 | 18.82 | 35.77 |

*(Pass `--mode normalized` to reproduce the legacy diacritic-stripped sentence-BLEU numbers.)*

### 7.2 Beam-Width Ablation on Corpus-Vie-VSL-10K Test Split (2,000 Sentences)
```bash
python scripts/eval/evaluate_text2gloss.py --benchmark-dir data/benchmarks/beam_ablation --mode vietnamese
```

| Beam Width | Samples | WER (%) ↓ | BLEU (%) ↑ | ROUGE-1 (%) ↑ | ROUGE-2 (%) ↑ | ROUGE-L (%) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `b=1` (`result-b1`) | 2,000 | 1.11 | **98.19** | 99.52 | 99.12 | 99.39 |
| `b=3` (`result-b3`) | 2,000 | **1.10** | 98.15 | **99.53** | **99.13** | **99.41** |
| `b=5` (`result-b5`) | 2,000 | 1.12 | 98.14 | 99.50 | 99.09 | 99.38 |
| `b=7` (`result-b7`) | 2,000 | 1.11 | 98.10 | 99.52 | 99.09 | 99.39 |
| `b=10` (`result-b10`) | 2,000 | 1.11 | 98.08 | 99.52 | 99.07 | 99.38 |

### 7.3 Leak-Free Text-to-Gloss Re-Evaluation (VSL-10K & VSL-1k3, Zero Data Leakage)

> Full Vietnamese LaTeX/PDF report with detailed methodological notes: [`docs/text2gloss_results_report.pdf`](docs/text2gloss_results_report.pdf) | Machine-readable summary: [`data/benchmarks/leakfree_master_summary.json`](data/benchmarks/leakfree_master_summary.json)

Auditing both corpora via normalized punctuation-free `group_key` (`scripts/data/split_corpus_leakfree.py`, `data/splits_leakfree/audit_report.json`) uncovered **645** duplicates in `VSL-10K` (9.85% leakage under a naive 80/20 split), **25** empty rows + **524** duplicates (42.2%) in `VSL-1k3`, and **3** cross-corpus overlapping sentences (`"cha nào con nấy"`, `"có đau không"`, `"vâng tôi biết"`). After strict deduplication and cross-corpus filtering (`seed=42`, verified **0.00% overlap** across all 7 split pairs):
- **VSL-10K (9,352 unique pairs)**: `6,733` train / `748` val / `1,871` test (early stopping strictly on `val`).
- **VSL-1k3 (717 unique pairs)**: `502` train / `72` val / `143` test (0% overlap with VSL-10K and between splits).
- **PhoBERT2PhoBERT note**: Because `vinai/phobert-base(-v2)` are gated on HF Hub, `PhoBERT2PhoBERT` (`EncoderDecoderModel`) is initialized from the public PhoBERT backbone already used in this project (`VoVanPhuc/sup-SimCSE-VietNamese-phobert-base`).

Reproduce all leak-free tables directly from the bundled prediction CSVs:
```bash
python scripts/eval/evaluate_text2gloss.py --benchmark-dir data/benchmarks/leakfree_vsl10k --mode vietnamese
python scripts/eval/evaluate_text2gloss.py --benchmark-dir data/benchmarks/leakfree_vsl10k_to_1k3 --mode vietnamese --space-norm
python scripts/eval/evaluate_text2gloss.py --benchmark-dir data/benchmarks/leakfree_vsl1k3 --mode vietnamese
python scripts/eval/evaluate_text2gloss.py --benchmark-dir data/benchmarks/leakfree_vsl1k3 --mode vietnamese --space-norm
python scripts/eval/evaluate_text2gloss.py --benchmark-dir data/benchmarks/leakfree_beam_ablation --mode vietnamese
```

#### (a) In-Domain `VSL-10K` Leak-Free Test (`N = 1,871`, `--mode vietnamese`, `num_beams = 5`)

| Model | Params (M) | Best Epoch | WER (%) ↓ | BLEU (%) ↑ | ROUGE-1 (%) ↑ | ROUGE-2 (%) ↑ | ROUGE-L (%) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ViT5-large** (`VietAI/vit5-large`) | 791.3 | 3 | **1.84** | **96.98** | 99.13 | 98.31 | 99.01 |
| **ViT5-base** (`VietAI/vit5-base`) | 226.0 | 4 | 1.86 | 96.80 | **99.21** | **98.37** | **99.07** |
| **BARTpho-word** (`vinai/bartpho-word`) | 420.4 | 4 | 2.32 | 95.99 | 99.08 | 98.11 | 98.89 |
| **BARTpho-syllable** (`vinai/bartpho-syllable`) | 395.8 | 6 | 2.47 | 95.87 | 98.95 | 97.83 | 98.76 |
| **PhoBERT2PhoBERT** (`sup-SimCSE-phobert-base`) | 298.4 | 12 | 4.75 | 90.97 | 97.17 | 95.01 | 97.02 |
| **BiGRU + Attention Seq2Seq** (scratch) | 14.2 | 8 | 13.98 | 73.98 | 91.45 | 86.28 | 91.09 |

#### (b) Cross-Domain Zero-Shot `VSL-10K → VSL-1k3` (Strictly Deduplicated `N = 717`, `--space-norm`)

| Model (Trained on Clean VSL-10K) | Samples | WER (%) ↓ | BLEU (%) ↑ | ROUGE-1 (%) ↑ | ROUGE-2 (%) ↑ | ROUGE-L (%) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BARTpho-syllable** (`vinai/bartpho-syllable`) | 717 | **58.64** | **32.21** | 88.20 | 65.31 | 75.63 |
| **ViT5-large** (`VietAI/vit5-large`) | 717 | 59.31 | 31.75 | **88.42** | **65.67** | **75.99** |
| **BARTpho-word** (`vinai/bartpho-word`) | 717 | 62.38 | 30.28 | 87.38 | 64.62 | 75.05 |
| **ViT5-base** (`VietAI/vit5-base`) | 717 | 68.44 | 29.22 | 88.01 | 65.50 | 75.67 |
| **PhoBERT2PhoBERT** (`sup-SimCSE-phobert-base`) | 717 | 71.46 | 22.42 | 80.65 | 56.68 | 69.50 |
| **BiGRU + Attention Seq2Seq** (scratch) | 717 | 74.12 | 16.34 | 72.55 | 47.54 | 63.05 |

#### (c) In-Domain `VSL-1k3` Leak-Free Test (`N = 143`, Trained on `502` Unique Pairs)

| Model | Native `_` WER (%) ↓ | Native `_` BLEU (%) ↑ | Space-Norm WER (%) ↓ | Space-Norm BLEU (%) ↑ | ROUGE-1 (%) ↑ | ROUGE-2 (%) ↑ | ROUGE-L (%) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ViT5-base** (`VietAI/vit5-base`) | **51.95** | **32.11** | **45.87** | **42.57** | 86.12 | 71.46 | **79.35** |
| **ViT5-large** (`VietAI/vit5-large`) | 55.45 | 28.78 | 47.44 | 41.34 | **87.08** | **71.85** | 79.32 |
| **BARTpho-word** (`vinai/bartpho-word`) | 68.31 | 23.17 | 49.63 | 37.73 | 84.65 | 67.28 | 77.37 |
| **BARTpho-syllable** (`vinai/bartpho-syllable`) | 62.60 | 24.62 | 53.92 | 30.58 | 81.96 | 60.58 | 74.25 |
| **PhoBERT2PhoBERT** (`sup-SimCSE-phobert-base`) | 85.97 | 5.50 | 83.49 | 6.93 | 49.24 | 28.01 | 44.05 |
| **BiGRU + Attention Seq2Seq** (scratch) | 82.99 | 5.22 | 84.01 | 6.18 | 40.90 | 20.64 | 38.18 |

*(**Native `_` vs. Space-Norm**: Raw `VSL-1k3` targets join compound words with underscores such as `giáo_viên`, whereas `VSL-10K` and legacy `eval_1k3` use spaces `giáo viên`. `Space-Norm` replaces `_` with spaces before scoring WER/BLEU to isolate VSL grammar accuracy from compound-word segmentation conventions; ROUGE-1/2/L are unchanged because ROUGE tokenizes on `_` automatically.)*

#### (d) Leak-Free Beam-Width Ablation on `VSL-10K` Test (`N = 1,871`)

| Model | `b=1` WER / BLEU | `b=3` WER / BLEU | `b=5` WER / BLEU | `b=7` WER / BLEU | `b=10` WER / BLEU |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **ViT5-large** | 1.86 / 96.94 | 1.95 / 96.90 | 1.84 / 96.98 | **1.81 / 97.02** | 1.83 / 96.98 |
| **ViT5-base** | 1.88 / 96.78 | 1.89 / 96.76 | 1.86 / 96.80 | **1.83 / 96.83** | 1.85 / 96.82 |

### 7.4 Training Models from Scratch / Fine-Tuning
```bash
# Leak-free deduplicated 0%-overlap splits for both VSL-10K and VSL-1k3 (recommended)
python scripts/data/split_corpus_leakfree.py --output-dir data/splits_leakfree

# Unified leak-free training & evaluation (supports vit5, bartpho, phobert2phobert)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python scripts/train/train_text2gloss_hf.py \
  --run-name vit5_base_vsl10k --arch vit5 --base-model VietAI/vit5-base --prefix "sign-grammar: " \
  --train-csv data/splits_leakfree/vsl10k_train.csv \
  --val-csv data/splits_leakfree/vsl10k_val.csv \
  --eval-csv vsl10k_test=data/splits_leakfree/vsl10k_test.csv \
  --eval-csv vsl1k3_dedup=data/splits_leakfree/vsl1k3_eval_dedup_strict.csv \
  --output-dir models/vit5_sign_grammar --pred-dir results/preds --result-json results/vit5_base.json \
  --epochs 15 --patience 3 --batch-size 8 --grad-accum 2 --lr 5e-5 --num-beams 5 --seed 42

# Legacy single-model training scripts (also supported)
python scripts/data/split_corpus.py --output-dir data/splits
python scripts/train/train_vit5.py \
  --base-model VietAI/vit5-base \
  --train-csv data/splits/train.csv \
  --output-dir models/vit5_sign_grammar \
  --epochs 15 --batch-size 4 --grad-accum 4 --lr 5e-5 --seed 42
python scripts/train/train_bartpho.py \
  --base-model vinai/bartpho-syllable \
  --train-csv data/splits/train.csv \
  --output-dir models/bartpho_sign_grammar \
  --epochs 15 --batch-size 6 --lr 5e-5 --seed 42
python scripts/train/train_seq2seq.py \
  --csv data/Corpus-Vie-VSL-10k/Corpus-Vie-VSL-10K.csv \
  --output-dir models/seq2seq_baseline \
  --epochs 50 --batch-size 128 --seed 42
```

### 7.5 Rebuilding Dictionary & FAISS Semantic Index + Latency Benchmarks
```bash
# Rebuild dictionary JSON from normalized CSV (4,388 entries)
python scripts/data/prepare_dictionary.py

# Rebuild PhoBERT FAISS index (3,305 unique phrases, 768-D inner-product index)
python scripts/data/build_faiss_index.py

# Benchmark Greedy vs. Hybrid retrieval latency
python scripts/eval/benchmark_retrieval.py --mode both --limit 200

# Benchmark pose rendering throughput (640x360 vs. 1280x720)
python scripts/eval/benchmark_rendering.py --pose-dir data/sample_poses --resolutions 640x360 1280x720
```

---

## 8. Important Implementation Notes & Caveats

1. **Decoding Space Preservation (`clean_up_tokenization_spaces=False`)**: The `Corpus-Vie-VSL-10K` ground-truth separates punctuation with spaces (e.g., `"Tôi tuổi 19 ."`). Setting `clean_up_tokenization_spaces=True` merges punctuation onto the preceding word and artificially inflates WER by ~24 percentage points. `GrammarConverter` explicitly uses `clean_up_tokenization_spaces=False` to match corpus tokenization.
2. **SentencePiece Slow Tokenizer for ViT5**: `GrammarConverter` loads ViT5 with `use_fast=False` (falling back to `use_fast=True` only if needed) to avoid SentencePiece conversion issues across `transformers` releases.
3. **Vietnamese-Safe Evaluation**: Always use `--mode vietnamese` (default) for Vietnamese Text-to-Gloss metrics so diacritics are preserved and English Porter stemming is disabled (`use_stemmer=False`).
4. **Pose Normalization & Aspect Ratio**: `PoseVisualizerCustom` preserves aspect ratio when scaling normalized poses onto `(640, 360)` or `(1280, 720)` canvases, preventing skeleton stretching or clipping.
5. **Temporal Interpolation API (`pose-format`)**: `src/vsl/pose/interpolation.py` automatically handles both `pose.interpolate(...)` (`pose-format >= 0.11`) and legacy `pose.interpolate_fps(...)`.

---

## 9. Citation

