"""Fine-tune FLAN-T5 / T5 on the parallel English -> ISL gloss dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isl_translator.config import Seq2SeqConfig
from isl_translator.seq2seq import train_seq2seq


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a T5/FLAN-T5 English-to-ISL gloss model.")
    parser.add_argument("--train-file", default="data/train.jsonl")
    parser.add_argument("--val-file", default="data/val.jsonl")
    parser.add_argument("--model-name", default="google/flan-t5-small")
    parser.add_argument("--output-dir", default="checkpoints/flan-t5-isl")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--max-train-samples", type=int, default=None)
    args = parser.parse_args()

    cfg = Seq2SeqConfig(
        model_name=args.model_name,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        device=args.device,
    )
    summary = train_seq2seq(
        train_path=args.train_file,
        val_path=args.val_file,
        config=cfg,
        max_train_samples=args.max_train_samples,
    )
    print(f"Training finished on {summary['device']}.")
    print(f"Best validation BLEU: {summary['best_val_bleu']}")
    print(f"Saved checkpoint: {summary['best_checkpoint']}")


if __name__ == "__main__":
    main()
