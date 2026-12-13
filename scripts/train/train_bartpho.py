#!/usr/bin/env python3
"""Reproducible BARTpho fine-tuning script for Vietnamese Text-to-Gloss."""

from __future__ import annotations

import argparse
import inspect
import os
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

from vsl.config import DATA_DIR, REPO_ROOT

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune BARTpho for Vietnamese Text-to-Gloss")
    parser.add_argument("--base-model", type=str, default="vinai/bartpho-syllable")
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=DATA_DIR / "Corpus-Vie-VSL-10k" / "Corpus-Vie-VSL-10K.csv",
    )
    parser.add_argument("--val-csv", type=Path, default=None)
    parser.add_argument(
        "--output-dir", type=Path, default=REPO_ROOT / "models" / "bartpho_sign_grammar"
    )
    parser.add_argument("--prefix", type=str, default="sign-grammar: ")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-samples", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)

    if not args.train_csv.is_file():
        raise FileNotFoundError(f"Training CSV not found: {args.train_csv}")

    print(f"Loading BARTpho model and tokenizer from: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.base_model)

    if args.val_csv and args.val_csv.is_file():
        raw = load_dataset(
            "csv", data_files={"train": str(args.train_csv), "validation": str(args.val_csv)}
        )
        train_raw, val_raw = raw["train"], raw["validation"]
    else:
        raw = load_dataset("csv", data_files={"train": str(args.train_csv)})["train"]
        split = raw.train_test_split(test_size=0.1, seed=args.seed)
        train_raw, val_raw = split["train"], split["test"]

    if args.max_samples:
        train_raw = train_raw.select(range(min(args.max_samples, len(train_raw))))
        val_raw = val_raw.select(range(min(max(4, args.max_samples // 5), len(val_raw))))

    def preprocess(examples):
        inputs = [f"{args.prefix}{str(x).strip()}" for x in examples["input"]]
        model_inputs = tokenizer(inputs, max_length=args.max_length, truncation=True)
        labels = tokenizer(
            text_target=[str(y).strip() for y in examples["output"]],
            max_length=args.max_length,
            truncation=True,
        )
        pad_id = tokenizer.pad_token_id
        model_inputs["labels"] = [
            [(tok if tok != pad_id else -100) for tok in seq] for seq in labels["input_ids"]
        ]
        return model_inputs

    train_ds = train_raw.map(preprocess, batched=True, remove_columns=train_raw.column_names)
    val_ds = val_raw.map(preprocess, batched=True, remove_columns=val_raw.column_names)

    ta_params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"
    eval_mode = "steps" if args.max_steps > 0 else "epoch"

    ta_kwargs = {
        "output_dir": str(args.output_dir),
        eval_key: eval_mode,
        "save_strategy": eval_mode,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "learning_rate": args.lr,
        "num_train_epochs": args.epochs,
        "max_steps": args.max_steps,
        "fp16": torch.cuda.is_available(),
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "logging_steps": 1 if args.max_steps > 0 else 50,
        "seed": args.seed,
        "report_to": "none",
    }
    if args.max_steps > 0:
        ta_kwargs["eval_steps"] = args.max_steps
        ta_kwargs["save_steps"] = args.max_steps

    training_args = Seq2SeqTrainingArguments(**ta_kwargs)
    trainer_params = inspect.signature(Seq2SeqTrainer.__init__).parameters
    tok_key = "processing_class" if "processing_class" in trainer_params else "tokenizer"
    callbacks = [] if args.max_steps > 0 else [EarlyStoppingCallback(early_stopping_patience=args.patience)]

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        callbacks=callbacks,
        **{tok_key: tokenizer},
    )

    trainer.train()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Saved fine-tuned BARTpho checkpoint to: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
