# Reproducibility Guide for Reviewers & Editors

This document provides a self-contained protocol to verify and reproduce all claims, quantitative tables, and end-to-end demonstrations of the **Vietnamese Text-to-Sign Language (VSL)** framework.

---

## 1. Verified Reference Environment

All experiments and automated tests were verified in a clean, freshly created virtual environment with zero pre-installed packages:

| Component | Verified Version / Hardware |
| :--- | :--- |
| Operating System | Linux (Ubuntu, x86_64) |
| Python | `3.10.19` |
| GPU (for neural inference/training) | NVIDIA Quadro RTX 8000 (48 GB VRAM, CUDA CC `7.5`) |
| PyTorch | `2.14.1+cu130` (CUDA enabled) |
| Transformers / Datasets | `transformers==4.57.6`, `datasets==4.8.4`, `sentence-transformers==5.7.0` |
| Pose & Video Stack | `pose-format==0.15.0`, `opencv-python-headless==4.11.0.86`, `vidgear==0.3.5`, `ffmpeg` |
| Evaluation Stack | `jiwer==4.0.0`, `rouge-score==0.1.2`, `nltk==3.10.4`, `sacrebleu==2.6.0` |
| Random Seed | `42` (train/test splits, PyTorch, NumPy, Hugging Face `set_seed`) |

---

## 2. Step-by-Step Verification Protocol

### Step A: Clean Environment Installation (~2–3 minutes)
```bash
uv venv .venv --python 3.10
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install --no-build-isolation -e .
```

### Step B: Automated Unit & Integration Test Suite (~1 minute)
```bash
pytest tests/ -v
```
**Expected result**: `15 passed` covering:
- Vietnamese Unicode NFD fingerspelling decomposition (`tests/test_tokenizer.py`)
- VSL dictionary lookup, Southern dialect priority (`*N`), greedy longest n-gram match, and OOV fingerspelling fallback (`tests/test_retrieval.py`)
- Pose stitching, hold frames, linear transition smoothing, normalization, FPS interpolation, and **non-blank skeleton pixel verification** on rendered MP4 frames (`tests/test_pose_pipeline.py`)
- Text-to-Gloss WER/BLEU/ROUGE metric correctness & CSV schema detection (`tests/test_evaluation.py`)
- BiGRU + Bahdanau Attention Seq2Seq forward pass (`tests/test_seq2seq.py`)
- FastAPI `/health`, `/`, and `/translate` endpoints via `TestClient` (`tests/test_api.py`)

### Step C: Data & Benchmark Reproduction (No External Downloads Required, ~15 seconds)

1. **Dictionary & Corpus Statistics**:
   ```bash
   python scripts/data/dataset_stats.py
   ```
   Expected key figures:
   - Total sign video variants (B/N/T): `4,360`
   - Unique root sign IDs: `3,320`
   - Unique Vietnamese meanings: `3,305` (Multi-word gloss ratio: `85.33%`, avg length: `2.06` words)
   - `Corpus-Vie-VSL-10K`: `10,000` sentence pairs (avg Vietnamese: `8.70` tokens, avg VSL gloss: `7.67` tokens)

2. **1.3K Model Comparison Table**:
   ```bash
   python scripts/eval/evaluate_text2gloss.py --benchmark-dir data/benchmarks/eval_1k3 --mode vietnamese
   python scripts/eval/evaluate_text2gloss.py --benchmark-dir data/benchmarks/eval_1k3 --mode normalized
   ```

3. **Beam-Width Ablation Table (2,000-Sentence 10K Test Split)**:
   ```bash
   python scripts/eval/evaluate_text2gloss.py --benchmark-dir data/benchmarks/beam_ablation --mode vietnamese
   ```
   Expected best WER: `1.10%` (`b=3`), best BLEU: `98.19%` (`b=1`), `b=5`: `WER 1.12% / BLEU 98.14% / ROUGE-L 99.38%`.

4. **Out-of-the-Box Video Rendering Smoke Test**:
   ```bash
   python scripts/run_cli.py -t "Muốn đi siêu thị" --skip-grammar \
     -v results/smoke_sieuthi.mp4 -p results/smoke_sieuthi.pose
   ffprobe -v error -select_streams v:0 \
     -show_entries stream=width,height,nb_frames,codec_name \
     -of default=noprint_wrappers=1 results/smoke_sieuthi.mp4
   ```
   Expected stream info: `codec_name=h264`, `width=640`, `height=360`, `nb_frames=373`.

### Step D: Full-Checkpoint & Training Verification (Requires External Checkpoints/Poses)

After downloading the fine-tuned ViT5 checkpoint and full `.pose` archive (or exporting `VSL_MODEL_DIR`, `VSL_POSE_DIR`, `VSL_SEMANTIC_MODEL`):

1. **End-to-End CLI (Greedy & Hybrid Modes)**:
   ```bash
   python scripts/run_cli.py -t "Tôi muốn đi siêu thị ." -s greedy -v results/full_greedy.mp4
   python scripts/run_cli.py -t "Tôi muốn đi siêu thị ." -s hybrid -v results/full_hybrid.mp4
   ```
   Expected stream info: `codec_name=h264`, `width=640`, `height=360`, `nb_frames=614` (combines NFD fingerspelling for `"tôi"` -> `t, ô, i` with exact matches for `"muốn"`, `"đi"`, `"siêu thị"`).

2. **Reproducing Live Test-Split Evaluation**:
   ```bash
   python scripts/data/split_corpus.py --output-dir data/splits
   python scripts/eval/infer_text2gloss.py \
     --input-csv data/splits/test.csv \
     --output-csv results/test_preds.csv \
     --num-beams 5 --batch-size 16
   python scripts/eval/evaluate_text2gloss.py --csv results/test_preds.csv --mode vietnamese
   ```
   Verified on 20-sample live smoke check with `vit5_sign_grammar_finetuned_best_epochs`: `WER 0.70%`, `BLEU 98.03%`, `ROUGE-1 99.71%`, `ROUGE-2 99.00%`, `ROUGE-L 99.71%`.

3. **Latency Benchmarks** (Reference measurements on Quadro RTX 8000 / CPU):
   - **Greedy retrieval** (500 sentences): Mean `0.098 ms`, Median `0.081 ms`, P95 `0.215 ms`
   - **Hybrid PhoBERT + FAISS retrieval** (30 sentences): Mean `181.67 ms`, Median `146.51 ms`, P95 `376.59 ms`
   - **Skeleton rendering** (6 clips, 769 frames):
     - `640x360`: `27.2 FPS` (mean `4.71 s/clip`)
     - `1280x720`: `21.8 FPS` (mean `5.89 s/clip`)

4. **Training Dry-Run Verification** (2 optimizer steps / 1 mini-epoch):
   ```bash
   python scripts/train/train_vit5.py --max-steps 2 --max-samples 16 --batch-size 2 --grad-accum 1 --output-dir results/dry_runs/vit5
   python scripts/train/train_bartpho.py --max-steps 2 --max-samples 16 --batch-size 2 --output-dir results/dry_runs/bartpho
   python scripts/train/train_seq2seq.py --epochs 1 --max-samples 40 --batch-size 16 --output-dir results/dry_runs/seq2seq
   ```

5. **Rebuilding FAISS Semantic Index**:
   ```bash
   python scripts/data/build_faiss_index.py --batch-size 64
   ```
   Expected output: `Saved FAISS index (3305 vectors, dim=768)`.

---

## 3. Troubleshooting & Known Pitfalls

| Symptom | Root Cause | Resolution |
| :--- | :--- | :--- |
| `torch.AcceleratorError: no kernel image is available` on Tesla P40 / GTX 1080 Ti | PyTorch `cu130` drops Pascal (`sm_61`) kernels | Use a Turing+ (`sm_75+`) GPU, install PyTorch `cu124`, or run on CPU (`CUDA_VISIBLE_DEVICES=""`). On mixed-GPU servers, export `CUDA_DEVICE_ORDER=PCI_BUS_ID`. |
| Artificially high WER (~24%) despite ~99% ROUGE-1 | Tokenizer `clean_up_tokenization_spaces=True` removes spaces before punctuation | Keep `clean_up_tokenization_spaces=False` (already enforced in `src/vsl/grammar/converter.py`). |
| `AttributeError: 'Pose' object has no attribute 'interpolate_fps'` | `pose-format>=0.11` renamed `interpolate_fps` to `interpolate` | Handled automatically in `src/vsl/pose/interpolation.py`. |
| `KeyError` when evaluating CSVs | Benchmark CSVs use different header pairs (`output/prediction`, `reference/prediction`, `reference/predict`) | Handled automatically via `detect_columns()` in `scripts/eval/evaluate_text2gloss.py` (or pass `--ref-col` and `--pred-col`). |
| Missing ViT5 weights on first clone | Large `.safetensors` files are excluded from Git | Run CLI with `--skip-grammar` for pose smoke tests, or download weights and set `VSL_MODEL_DIR`. |
