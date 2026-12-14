#!/usr/bin/env python3
"""Leak-free BiGRU + Bahdanau Attention Seq2Seq training and evaluation script."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from vsl.config import REPO_ROOT
sys.path.insert(0, str(REPO_ROOT / "scripts" / "eval"))

from evaluate_text2gloss import compute_metrics  # noqa: E402
from vsl.seq2seq import (  # noqa: E402
    Attention,
    Decoder,
    Encoder,
    Seq2Seq,
    TranslationDataset,
    VietnameseTokenizer,
    Vocab,
    collate_fn,
)


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_eval_specs(specs: List[str]) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for s in specs:
        if "=" not in s:
            raise ValueError(f"--eval-csv must be NAME=PATH, got: {s}")
        name, p = s.split("=", 1)
        out.append((name.strip(), Path(p.strip())))
    return out


def train_one_epoch(
    model: Seq2Seq,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for src, trg in loader:
        src, trg = src.to(device), trg.to(device)
        optimizer.zero_grad()
        output = model(src, trg, teacher_forcing_ratio=0.5)
        output_dim = output.shape[-1]
        loss = criterion(output[1:].reshape(-1, output_dim), trg[1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += float(loss.item())
    return total_loss / max(1, len(loader))


def evaluate_loss(
    model: Seq2Seq,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for src, trg in loader:
            src, trg = src.to(device), trg.to(device)
            output = model(src, trg, teacher_forcing_ratio=0.0)
            output_dim = output.shape[-1]
            loss = criterion(output[1:].reshape(-1, output_dim), trg[1:].reshape(-1))
            total_loss += float(loss.item())
    return total_loss / max(1, len(loader))


def greedy_decode_batch(
    model: Seq2Seq,
    inputs: List[str],
    src_vocab: Vocab,
    trg_vocab: Vocab,
    tokenizer: VietnameseTokenizer,
    device: torch.device,
    max_len: int = 64,
) -> List[str]:
    model.eval()
    sos_id = trg_vocab.word2idx["<sos>"]
    eos_id = trg_vocab.word2idx["<eos>"]
    pad_id = trg_vocab.word2idx["<pad>"]
    preds: List[str] = []

    with torch.no_grad():
        for text in tqdm(inputs, desc="Seq2Seq Infer", leave=False):
            src_tokens = tokenizer.tokenize(text)[: max_len - 2]
            src_ids = (
                [src_vocab.word2idx["<sos>"]]
                + src_vocab.encode(src_tokens)
                + [src_vocab.word2idx["<eos>"]]
            )
            src_tensor = torch.tensor(src_ids, dtype=torch.long, device=device).unsqueeze(1)
            encoder_outputs, hidden = model.encoder(src_tensor)

            input_token = torch.tensor([sos_id], dtype=torch.long, device=device)
            out_ids: List[int] = []
            for _ in range(max_len):
                logits, hidden = model.decoder(input_token, hidden, encoder_outputs)
                pred_id = int(logits.argmax(1).item())
                if pred_id == eos_id:
                    break
                if pred_id not in (pad_id, sos_id):
                    out_ids.append(pred_id)
                input_token = torch.tensor([pred_id], dtype=torch.long, device=device)

            words = [w for w in trg_vocab.decode(out_ids) if w not in ("<pad>", "<sos>", "<eos>")]
            preds.append(" ".join(words).strip())
    return preds


def main() -> int:
    parser = argparse.ArgumentParser(description="Leak-free BiGRU+Attention Seq2Seq trainer & evaluator")
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--val-csv", type=Path, required=True)
    parser.add_argument("--eval-csv", action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--result-json", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--emb-dim", type=int, default=256)
    parser.add_argument("--hid-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_deterministic_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.run_name}] device={device} | CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    train_df = pd.read_csv(args.train_csv).dropna(subset=["input", "output"])
    val_df = pd.read_csv(args.val_csv).dropna(subset=["input", "output"])

    # Build vocab STRICTLY on train split only (zero vocab leakage!)
    tokenizer = VietnameseTokenizer()
    src_vocab = Vocab("src", max_size=37705)
    trg_vocab = Vocab("trg", max_size=18343)
    src_vocab.build_vocab(tokenizer.tokenize(s) for s in train_df["input"].astype(str))
    trg_vocab.build_vocab(tokenizer.tokenize(s) for s in train_df["output"].astype(str))

    train_pairs = list(zip(train_df["input"].astype(str), train_df["output"].astype(str)))
    val_pairs = list(zip(val_df["input"].astype(str), val_df["output"].astype(str)))

    train_ds = TranslationDataset(train_pairs, src_vocab, trg_vocab, tokenizer)
    val_ds = TranslationDataset(val_pairs, src_vocab, trg_vocab, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    attn = Attention(args.hid_dim)
    enc = Encoder(src_vocab.n_words, args.emb_dim, args.hid_dim, args.dropout)
    dec = Decoder(trg_vocab.n_words, args.emb_dim, args.hid_dim, args.dropout, attn)
    model = Seq2Seq(enc, dec, device).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.output_dir / "best_seq2seq.pt"

    best_val = float("inf")
    best_epoch = 0
    no_improve = 0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = evaluate_loss(model, val_loader, criterion, device)
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "src_word2idx": src_vocab.word2idx,
                    "trg_word2idx": trg_vocab.word2idx,
                    "config": {
                        "emb_dim": args.emb_dim,
                        "hid_dim": args.hid_dim,
                        "dropout": args.dropout,
                    },
                },
                ckpt_path,
            )
        else:
            no_improve += 1

        if epoch % 10 == 0 or epoch == 1 or no_improve == 0:
            print(f"[{args.run_name}] Epoch {epoch:03d}/{args.epochs:03d} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f} | best={best_val:.4f}@{best_epoch}")
        if no_improve >= args.patience:
            print(f"[{args.run_name}] Early stopping at epoch {epoch} (best epoch {best_epoch})")
            break

    train_sec = time.time() - t0

    # Reload best checkpoint for evaluation
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    train_info: Dict[str, object] = {
        "run_name": args.run_name,
        "arch": "bigru_attention_seq2seq",
        "base_model": "scratch_BiGRU_Bahdanau",
        "seed": args.seed,
        "total_params": n_params,
        "trainable_params": n_params,
        "src_vocab_size": src_vocab.n_words,
        "trg_vocab_size": trg_vocab.n_words,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "epochs_configured": args.epochs,
        "epochs_completed": epoch,
        "best_epoch": best_epoch,
        "best_eval_loss": round(best_val, 6),
        "train_runtime_sec": round(train_sec, 2),
        "batch_size": args.batch_size,
        "lr": args.lr,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1)
        if torch.cuda.is_available()
        else 0.0,
    }

    eval_specs = parse_eval_specs(args.eval_csv)
    evaluations: Dict[str, Dict[str, object]] = {}
    args.pred_dir.mkdir(parents=True, exist_ok=True)

    for eval_name, eval_path in eval_specs:
        df = pd.read_csv(eval_path)
        inputs = df["input"].astype(str).tolist()
        refs = df["output"].astype(str).tolist()

        t_inf = time.time()
        preds = greedy_decode_batch(model, inputs, src_vocab, trg_vocab, tokenizer, device)
        inf_sec = time.time() - t_inf

        pred_csv = args.pred_dir / f"{args.run_name}__{eval_name}.csv"
        pd.DataFrame({"input": inputs, "output": refs, "prediction": preds}).to_csv(
            pred_csv, index=False, encoding="utf-8"
        )

        m_vi = compute_metrics(refs, preds, mode="vietnamese")
        m_norm = compute_metrics(refs, preds, mode="normalized")

        evaluations[eval_name] = {
            "eval_csv": str(eval_path),
            "pred_csv": str(pred_csv),
            "num_beams": 1,
            "infer_runtime_sec": round(inf_sec, 2),
            "vietnamese": {k: (round(v * 100, 2) if k != "n_samples" else v) for k, v in m_vi.items()},
            "normalized": {k: (round(v * 100, 2) if k != "n_samples" else v) for k, v in m_norm.items()},
        }
        print(
            f"[{args.run_name} | {eval_name}] (N={m_vi['n_samples']}) "
            f"VI: WER={m_vi['WER']*100:.2f}% BLEU={m_vi['BLEU']*100:.2f}% "
            f"R1={m_vi['ROUGE-1']*100:.2f}% R2={m_vi['ROUGE-2']*100:.2f}% RL={m_vi['ROUGE-L']*100:.2f}% | "
            f"NORM: WER={m_norm['WER']*100:.2f}% BLEU={m_norm['BLEU']*100:.2f}%"
        )

    summary = {"training": train_info, "evaluations": evaluations}
    args.result_json.parent.mkdir(parents=True, exist_ok=True)
    args.result_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved result summary to {args.result_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
