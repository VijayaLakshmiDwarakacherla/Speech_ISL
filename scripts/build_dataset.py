"""Build stratified train/val/test parallel English <-> ISL gloss datasets."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isl_translator.config import DatasetConfig
from isl_translator.dataset_gen import build_parallel_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate starter English -> ISL parallel dataset.")
    parser.add_argument("--size", type=int, default=2400, help="Target number of base examples before ASR augmentation.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output-dir", default="data", help="Output directory for JSONL splits.")
    parser.add_argument("--no-asr-variants", action="store_true", help="Disable ASR-style noisy training examples.")
    args = parser.parse_args()

    cfg = DatasetConfig(
        seed=args.seed,
        target_size=args.size,
        output_dir=args.output_dir,
        include_asr_variants=not args.no_asr_variants,
    )
    splits = build_parallel_dataset(cfg)
    print(f"Dataset written to: {Path(args.output_dir).resolve()}")
    for name, rows in splits.items():
        src_counts = Counter(r.source_type for r in rows)
        print(f"  {name:5s}: {len(rows):5d} examples {dict(src_counts)}")


if __name__ == "__main__":
    main()
