#!/usr/bin/env python3
"""Reproducible GRU + Bahdanau Attention Seq2Seq baseline training script."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from vsl.config import DATA_DIR, REPO_ROOT
from vsl.seq2seq import (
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GRU+Attention Seq2Seq Text-to-Gloss baseline")
    parser.add_argument(
        "--csv",
        type=Path,
        default=DATA_DIR / "Corpus-Vie-VSL-10k" / "Corpus-Vie-VSL-10K.csv",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=REPO_ROOT / "models" / "seq2seq_baseline"
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--emb-dim", type=int, default=256)
    parser.add_argument("--hid-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=None)
    return parser.parse_args()


def train_one_epoch(
    model: Seq2Seq,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for src, trg in tqdm(loader, desc="Training", leave=False):
        src, trg = src.to(device), trg.to(device)
        optimizer.zero_grad()
        output = model(src, trg)
        output_dim = output.shape[-1]
        loss = criterion(output[1:].reshape(-1, output_dim), trg[1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += float(loss.item())
    return total_loss / max(1, len(loader))


def evaluate_loss(
    model: Seq2Seq, loader: DataLoader, criterion: nn.Module, device: torch.device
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


def main() -> int:
    args = parse_args()
    set_deterministic_seed(args.seed)

    df = pd.read_csv(args.csv).dropna(subset=["input", "output"])
    if args.max_samples:
        df = df.iloc[: args.max_samples].copy()

    train_df, val_df = train_test_split(df, test_size=0.2, random_state=args.seed, shuffle=True)

    tokenizer = VietnameseTokenizer()
    src_vocab = Vocab("src", max_size=37705)
    trg_vocab = Vocab("trg", max_size=18343)
    src_vocab.build_vocab(tokenizer.tokenize(s) for s in train_df["input"])
    trg_vocab.build_vocab(tokenizer.tokenize(s) for s in train_df["output"])

    train_pairs = list(zip(train_df["input"].astype(str), train_df["output"].astype(str)))
    val_pairs = list(zip(val_df["input"].astype(str), val_df["output"].astype(str)))

    train_ds = TranslationDataset(train_pairs, src_vocab, trg_vocab, tokenizer)
    val_ds = TranslationDataset(val_pairs, src_vocab, trg_vocab, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    attn = Attention(args.hid_dim)
    enc = Encoder(src_vocab.n_words, args.emb_dim, args.hid_dim, args.dropout)
    dec = Decoder(trg_vocab.n_words, args.emb_dim, args.hid_dim, args.dropout, attn)
    model = Seq2Seq(enc, dec, device).to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = evaluate_loss(model, val_loader, criterion, device)
        print(f"Epoch {epoch:03d}/{args.epochs:03d} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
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
                args.output_dir / "best_seq2seq.pt",
            )

    print(f"Training complete. Best checkpoint saved to {args.output_dir / 'best_seq2seq.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
