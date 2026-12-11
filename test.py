#!/usr/bin/env python3
"""CPU inference; keep train.py beside this file to share the exact model definition."""
import argparse
import csv
from pathlib import Path

import torch
from train import (GrammarCollator, GrammarDataset, build_optimizer, evaluate,
                   load_checkpoint, load_processors, make_loader, seed_everything)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--audio_root", default=None)
    parser.add_argument("--output", default="preds.csv")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0 or args.threads < 1:
        parser.error("batch_size and threads must be positive, num_workers nonnegative")
    torch.set_num_threads(args.threads)
    seed_everything(args.seed)
    model, checkpoint = load_checkpoint(args.checkpoint)
    saved_args = checkpoint["training_args"]
    # Same parameter accounting/LR/decay report; no optimizer steps in inference.
    build_optimizer(model, saved_args["sequence_lr"], saved_args["head_lr"])
    data_config = checkpoint["data_config"].copy()
    max_tokens = data_config.pop("max_text_tokens")
    dataset = GrammarDataset(args.csv, args.audio_root, training=False, **data_config)
    feature_extractor, tokenizer = load_processors(model.config)
    collator = GrammarCollator(feature_extractor, tokenizer, max_tokens)
    loader = make_loader(dataset, collator, args.batch_size, args.num_workers, args.seed)
    metrics, records = evaluate(model, loader)
    print(f"TEST Pearson={metrics['pearson']:.6f} RMSE={metrics['rmse']:.6f} n={metrics['n']}", flush=True)
    output = Path(args.output)
    if output.resolve() in {Path(args.csv).resolve(), Path(args.checkpoint).resolve()}:
        raise ValueError("Output must not overwrite the input CSV or checkpoint")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "true_score", "predicted_score"])
        writer.writeheader()
        writer.writerows({k: r[k] for k in writer.fieldnames} for r in records)
    print(f"WROTE {output}: {len(records)} valid rows in original CSV order", flush=True)


if __name__ == "__main__":
    main()
