"""Export raw English sentences into expert ISL annotation JSONL templates."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isl_translator.schema import export_annotation_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Export English sentences to ISL Annotation Schema v1.0 JSONL.")
    parser.add_argument(
        "--input-file",
        default="data/sample_sentences.txt",
        help="Text file with one English sentence per line (default: data/sample_sentences.txt).",
    )
    parser.add_argument("--output-file", default="data/expert_review_queue.jsonl", help="Output JSONL path.")
    parser.add_argument("--source", default="manual_collection", help="Provenance source label.")
    args = parser.parse_args()

    in_path = Path(args.input_file)
    if not in_path.exists():
        print(f"Input file not found: {in_path}", file=sys.stderr)
        print("Create a text file with one English sentence per line, or omit --input-file to use data/sample_sentences.txt.", file=sys.stderr)
        sys.exit(1)

    lines = in_path.read_text(encoding="utf-8").splitlines()
    count = export_annotation_jsonl(lines, args.output_file, source=args.source)
    print(f"Exported {count} annotation records (review_status=PENDING) to {args.output_file}")


if __name__ == "__main__":
    main()
