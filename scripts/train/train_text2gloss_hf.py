#!/usr/bin/env python3
"""Unified leak-free training, inference, and evaluation for HuggingFace Text-to-Gloss models.

Supports:
- ViT5-base / ViT5-large (VietAI/vit5-base, VietAI/vit5-large)
- BARTpho-syllable / BARTpho-word (vinai/bartpho-syllable, vinai/bartpho-word)
- PhoBERT2PhoBERT (EncoderDecoderModel initialized from vinai/phobert-base-v2)
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import torch
from datasets import load_dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    EncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

from vsl.config import REPO_ROOT
sys.path.insert(0, str(REPO_ROOT / "scripts" / "eval"))
from evaluate_text2gloss import compute_metrics  # noqa: E402

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def parse_eval_specs(specs: List[str]) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for s in specs:
        if "=" not in s:
            raise ValueError(f"--eval-csv must be NAME=PATH, got: {s}")
        name, p = s.split("=", 1)
        out.append((name.strip(), Path(p.strip())))
    return out


def load_model_and_tokenizer(
    arch: str,
    model_name_or_path: str,
    is_checkpoint: bool = False,
):
    if arch == "phobert2phobert":
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False)
        if is_checkpoint:
            model = EncoderDecoderModel.from_pretrained(model_name_or_path)
        else:
            model = EncoderDecoderModel.from_encoder_decoder_pretrained(
                model_name_or_path,
                model_name_or_path,
                tie_encoder_decoder=False,
            )
        bos_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
        eos_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
        pad_id = tokenizer.pad_token_id
        model.config.decoder_start_token_id = bos_id
        model.config.bos_token_id = bos_id
        model.config.eos_token_id = eos_id
        model.config.pad_token_id = pad_id
        model.config.vocab_size = model.config.encoder.vocab_size
        model.generation_config.decoder_start_token_id = bos_id
        model.generation_config.bos_token_id = bos_id
        model.generation_config.eos_token_id = eos_id
        model.generation_config.pad_token_id = pad_id
        return model, tokenizer

    # ViT5 / BARTpho
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)
    return model, tokenizer


def run_inference(
    model,
    tokenizer,
    inputs: List[str],
    prefix: str,
    max_input_length: int,
    max_output_length: int,
    num_beams: int,
    batch_size: int,
    device: str,
) -> List[str]:
    model.eval()
    preds: List[str] = []
    for start in tqdm(range(0, len(inputs), batch_size), desc=f"Infer (b={num_beams})", leave=False):
        batch = inputs[start : start + batch_size]
        batch_texts = [f"{prefix}{t.strip()}" if prefix else t.strip() for t in batch]
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input_length,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        with torch.no_grad():
            gen = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_output_length,
                num_beams=num_beams,
                do_sample=False,
                early_stopping=True if num_beams > 1 else False,
            )
        decoded = tokenizer.batch_decode(
            gen,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        preds.extend(d.strip() for d in decoded)
    return preds


def main() -> int:
    parser = argparse.ArgumentParser(description="Leak-free HF Seq2Seq Text-to-Gloss trainer & evaluator")
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument(
        "--arch",
        type=str,
        required=True,
        choices=["vit5", "bartpho", "phobert2phobert"],
    )
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--train-csv", type=Path, default=None)
    parser.add_argument("--val-csv", type=Path, default=None)
    parser.add_argument(
        "--eval-csv",
        action="append",
        default=[],
        help="Evaluation dataset in NAME=PATH format (can be passed multiple times)",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--result-json", type=Path, required=True)
    parser.add_argument("--prefix", type=str, default="")
    parser.add_argument("--max-input-length", type=int, default=128)
    parser.add_argument("--max-output-length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--optim", type=str, default="adamw_torch")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--num-beams", type=int, default=5)
    parser.add_argument("--beam-widths", type=int, nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[{args.run_name}] device={device} | CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        print(f"[{args.run_name}] GPU={torch.cuda.get_device_name(0)} | bf16={torch.cuda.is_bf16_supported()}")

    model, tokenizer = load_model_and_tokenizer(
        arch=args.arch,
        model_name_or_path=str(args.output_dir if args.eval_only else args.base_model),
        is_checkpoint=args.eval_only,
    )

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    train_info: Dict[str, object] = {
        "run_name": args.run_name,
        "arch": args.arch,
        "base_model": args.base_model,
        "prefix": args.prefix,
        "seed": args.seed,
        "total_params": n_params,
        "trainable_params": n_trainable,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }

    if not args.eval_only:
        assert args.train_csv and args.train_csv.is_file(), f"Missing --train-csv: {args.train_csv}"
        assert args.val_csv and args.val_csv.is_file(), f"Missing --val-csv: {args.val_csv}"

        raw = load_dataset(
            "csv",
            data_files={"train": str(args.train_csv), "validation": str(args.val_csv)},
        )
        train_raw, val_raw = raw["train"], raw["validation"]
        train_info["n_train"] = len(train_raw)
        train_info["n_val"] = len(val_raw)

        pad_id = tokenizer.pad_token_id

        def preprocess(examples):
            inputs = [
                f"{args.prefix}{str(x).strip()}" if args.prefix else str(x).strip()
                for x in examples["input"]
            ]
            model_inputs = tokenizer(
                inputs,
                max_length=args.max_input_length,
                truncation=True,
            )
            labels = tokenizer(
                text_target=[str(y).strip() for y in examples["output"]],
                max_length=args.max_output_length,
                truncation=True,
            )
            if args.arch == "phobert2phobert":
                # Strip leading BOS/CLS if present or keep standard target ids with pad -> -100
                label_ids = []
                for seq in labels["input_ids"]:
                    # EncoderDecoderModel shifts labels right using decoder_start_token_id automatically
                    # Strip leading bos_token_id if tokenizer prepended it
                    if seq and seq[0] == model.config.decoder_start_token_id:
                        seq = seq[1:]
                    label_ids.append([(tok if tok != pad_id else -100) for tok in seq])
                model_inputs["labels"] = label_ids
            else:
                model_inputs["labels"] = [
                    [(tok if tok != pad_id else -100) for tok in seq]
                    for seq in labels["input_ids"]
                ]
            return model_inputs

        train_ds = train_raw.map(preprocess, batched=True, remove_columns=train_raw.column_names)
        val_ds = val_raw.map(preprocess, batched=True, remove_columns=val_raw.column_names)

        if args.gradient_checkpointing:
            model.gradient_checkpointing_enable()
            if hasattr(model.config, "use_cache"):
                model.config.use_cache = False

        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        use_fp16 = torch.cuda.is_available() and not use_bf16

        ta_params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
        eval_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"
        eval_mode = "steps" if args.max_steps > 0 else "epoch"

        args.output_dir.mkdir(parents=True, exist_ok=True)
        ta_kwargs = {
            "output_dir": str(args.output_dir),
            eval_key: eval_mode,
            "save_strategy": eval_mode,
            "learning_rate": args.lr,
            "per_device_train_batch_size": args.batch_size,
            "per_device_eval_batch_size": args.eval_batch_size,
            "gradient_accumulation_steps": args.grad_accum,
            "warmup_ratio": args.warmup_ratio,
            "weight_decay": args.weight_decay,
            "num_train_epochs": args.epochs,
            "max_steps": args.max_steps,
            "optim": args.optim,
            "gradient_checkpointing": args.gradient_checkpointing,
            "save_total_limit": 1,
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
            "bf16": use_bf16,
            "fp16": use_fp16,
            "logging_steps": 1 if args.max_steps > 0 else 50,
            "seed": args.seed,
            "data_seed": args.seed,
            "report_to": "none",
            "dataloader_num_workers": 2,
        }
        if args.max_steps > 0:
            ta_kwargs["eval_steps"] = args.max_steps
            ta_kwargs["save_steps"] = args.max_steps

        training_args = Seq2SeqTrainingArguments(**ta_kwargs)
        trainer_params = inspect.signature(Seq2SeqTrainer.__init__).parameters
        tok_key = "processing_class" if "processing_class" in trainer_params else "tokenizer"
        callbacks = (
            []
            if args.max_steps > 0
            else [EarlyStoppingCallback(early_stopping_patience=args.patience)]
        )

        trainer = Seq2SeqTrainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, pad_to_multiple_of=8 if use_bf16 else None),
            callbacks=callbacks,
            **{tok_key: tokenizer},
        )

        t0 = time.time()
        train_result = trainer.train()
        train_sec = time.time() - t0

        # Save clean best checkpoint to output_dir and remove intermediate checkpoint-* subdirs
        trainer.save_model(str(args.output_dir))
        tokenizer.save_pretrained(str(args.output_dir))
        for ckpt in args.output_dir.glob("checkpoint-*"):
            if ckpt.is_dir():
                import shutil
                shutil.rmtree(ckpt, ignore_errors=True)

        eval_logs = [e for e in trainer.state.log_history if "eval_loss" in e]
        best_eval = min(eval_logs, key=lambda e: e["eval_loss"]) if eval_logs else {}

        train_info.update(
            {
                "epochs_configured": args.epochs,
                "epochs_completed": round(float(trainer.state.epoch or 0.0), 2),
                "best_epoch": round(float(best_eval.get("epoch", 0.0)), 2),
                "best_eval_loss": round(float(best_eval.get("eval_loss", 0.0)), 6),
                "train_loss": round(float(train_result.training_loss), 6),
                "train_runtime_sec": round(train_sec, 2),
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "effective_batch_size": args.batch_size * args.grad_accum,
                "lr": args.lr,
                "optim": args.optim,
                "bf16": use_bf16,
                "fp16": use_fp16,
                "gradient_checkpointing": args.gradient_checkpointing,
                "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1)
                if torch.cuda.is_available()
                else 0.0,
            }
        )
        # Re-enable cache for faster inference
        model = trainer.model
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = True
        if args.gradient_checkpointing:
            model.gradient_checkpointing_disable()
    else:
        model.to(device)

    # Run evaluation on all specified eval CSVs
    eval_specs = parse_eval_specs(args.eval_csv)
    beams_list = args.beam_widths if args.beam_widths else [args.num_beams]
    evaluations: Dict[str, Dict[str, object]] = {}

    args.pred_dir.mkdir(parents=True, exist_ok=True)
    for eval_name, eval_path in eval_specs:
        df = pd.read_csv(eval_path)
        inputs = df["input"].astype(str).tolist()
        refs = df["output"].astype(str).tolist()

        for b in beams_list:
            key = f"{eval_name}_b{b}" if len(beams_list) > 1 else eval_name
            t_inf = time.time()
            preds = run_inference(
                model=model,
                tokenizer=tokenizer,
                inputs=inputs,
                prefix=args.prefix,
                max_input_length=args.max_input_length,
                max_output_length=args.max_output_length,
                num_beams=b,
                batch_size=args.eval_batch_size,
                device=device,
            )
            inf_sec = time.time() - t_inf

            pred_csv = args.pred_dir / f"{args.run_name}__{key}.csv"
            pd.DataFrame({"input": inputs, "output": refs, "prediction": preds}).to_csv(
                pred_csv, index=False, encoding="utf-8"
            )

            m_vi = compute_metrics(refs, preds, mode="vietnamese")
            m_norm = compute_metrics(refs, preds, mode="normalized")

            evaluations[key] = {
                "eval_csv": str(eval_path),
                "pred_csv": str(pred_csv),
                "num_beams": b,
                "infer_runtime_sec": round(inf_sec, 2),
                "vietnamese": {k: (round(v * 100, 2) if k != "n_samples" else v) for k, v in m_vi.items()},
                "normalized": {k: (round(v * 100, 2) if k != "n_samples" else v) for k, v in m_norm.items()},
            }
            print(
                f"[{args.run_name} | {key}] (N={m_vi['n_samples']}) "
                f"VI: WER={m_vi['WER']*100:.2f}% BLEU={m_vi['BLEU']*100:.2f}% "
                f"R1={m_vi['ROUGE-1']*100:.2f}% R2={m_vi['ROUGE-2']*100:.2f}% RL={m_vi['ROUGE-L']*100:.2f}% | "
                f"NORM: WER={m_norm['WER']*100:.2f}% BLEU={m_norm['BLEU']*100:.2f}%"
            )

    summary = {"training": train_info, "evaluations": evaluations}
    args.result_json.parent.mkdir(parents=True, exist_ok=True)
    args.result_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved result summary to {args.result_json}")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
