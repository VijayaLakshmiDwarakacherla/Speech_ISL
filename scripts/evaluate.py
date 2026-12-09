"""Evaluate rule, neural, or hybrid English -> ISL translator on a JSONL test set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isl_translator.metrics import evaluate_predictions
from isl_translator.seq2seq import load_jsonl_pairs
from isl_translator.translator import HybridISLTranslator


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate English -> ISL gloss translation.")
    parser.add_argument("--test-file", default="data/test.jsonl")
    parser.add_argument("--mode", choices=["rule", "neural", "hybrid"], default="rule")
    parser.add_argument("--checkpoint", default="checkpoints/flan-t5-isl/best")
    parser.add_argument("--show-errors", type=int, default=10, help="Print up to N mismatched predictions.")
    args = parser.parse_args()

    rows = load_jsonl_pairs(args.test_file)
    translator = HybridISLTranslator(mode=args.mode, checkpoint_dir=args.checkpoint)

    preds: list[str] = []
    refs: list[str] = []
    mismatches: list[tuple[str, str, str, str]] = []

    for row in rows:
        res = translator.translate(row["english"])
        preds.append(res.gloss_text)
        refs.append(row["isl_gloss"])
        if res.gloss_text.strip().upper() != row["isl_gloss"].strip().upper():
            mismatches.append((row.get("category", ""), row["english"], row["isl_gloss"], res.gloss_text))

    summary = evaluate_predictions(preds, refs)
    print(f"Evaluation ({args.mode} mode) on {args.test_file}:")
    print(json.dumps(summary, indent=2))

    if mismatches and args.show_errors > 0:
        print(f"\nSample mismatches (showing {min(args.show_errors, len(mismatches))} of {len(mismatches)}):")
        for cat, en, ref, hyp in mismatches[: args.show_errors]:
            print(f"  [{cat}] EN: {en}")
            print(f"           REF: {ref}")
            print(f"           HYP: {hyp}")


if __name__ == "__main__":
    main()
