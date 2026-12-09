"""Prepare leak-free stratified train/val/test splits combining base data and isl_advanced_train.jsonl."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Split isl_advanced_train.jsonl and merge with base splits.")
    parser.add_argument("--advanced-file", default="data/isl_advanced_train.jsonl")
    parser.add_argument("--base-dir", default="data")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-merge-base", action="store_true", help="Split only isl_advanced_train.jsonl without merging base train/val/test.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    adv_rows = _read_jsonl(Path(args.advanced_file))
    if not adv_rows:
        raise FileNotFoundError(f"No records found in {args.advanced_file}")

    # Separate clean non-ASR rows from ASR variants so val/test have zero ASR-twin leakage
    clean_rows = [r for r in adv_rows if r.get("source_type") != "asr_variant"]
    asr_rows = [r for r in adv_rows if r.get("source_type") == "asr_variant"]

    # Group clean rows by (category, isl_gloss) so equivalent targets never straddle splits
    by_cat_groups: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in clean_rows:
        cat = str(r.get("category", "unknown"))
        gloss = str(r.get("isl_gloss", "")).strip()
        by_cat_groups[cat][gloss].append(r)

    adv_train: list[dict] = []
    adv_val: list[dict] = []
    adv_test: list[dict] = []

    for cat in sorted(by_cat_groups.keys()):
        gloss_groups = list(by_cat_groups[cat].values())
        rng.shuffle(gloss_groups)
        n = len(gloss_groups)
        n_val = max(1, int(round(n * args.val_ratio))) if n >= 5 else 0
        n_test = max(1, int(round(n * args.test_ratio))) if n >= 5 else 0
        n_train = max(1, n - n_val - n_test)

        for g in gloss_groups[:n_train]:
            adv_train.extend(g)
        for g in gloss_groups[n_train : n_train + n_val]:
            adv_val.extend(g)
        for g in gloss_groups[n_train + n_val :]:
            adv_test.extend(g)

    # Only include ASR variants whose (category, isl_gloss) is NOT held out in val/test
    heldout_keys = {
        (str(r.get("category", "")), str(r.get("isl_gloss", "")).strip())
        for r in (adv_val + adv_test)
    }
    for r in asr_rows:
        key = (str(r.get("category", "")), str(r.get("isl_gloss", "")).strip())
        if key not in heldout_keys:
            adv_train.append(r)

    if not args.no_merge_base:
        base_dir = Path(args.base_dir)
        adv_train = _read_jsonl(base_dir / "train.jsonl") + adv_train
        adv_val = _read_jsonl(base_dir / "val.jsonl") + adv_val
        adv_test = _read_jsonl(base_dir / "test.jsonl") + adv_test

    # Deduplicate across splits (priority: test -> val -> train) by normalized English
    seen: set[str] = set()
    final_test: list[dict] = []
    for r in adv_test:
        k = _norm_key(r["english"])
        if k not in seen:
            seen.add(k)
            final_test.append(r)

    final_val: list[dict] = []
    for r in adv_val:
        k = _norm_key(r["english"])
        if k not in seen:
            seen.add(k)
            final_val.append(r)

    final_train: list[dict] = []
    for r in adv_train:
        k = _norm_key(r["english"])
        if k not in seen:
            seen.add(k)
            final_train.append(r)

    rng.shuffle(final_train)
    rng.shuffle(final_val)
    rng.shuffle(final_test)

    out_dir = Path(args.output_dir)
    _write_jsonl(out_dir / "adv_train.jsonl", final_train)
    _write_jsonl(out_dir / "adv_val.jsonl", final_val)
    _write_jsonl(out_dir / "adv_test.jsonl", final_test)

    for name, rows in [("adv_train", final_train), ("adv_val", final_val), ("adv_test", final_test)]:
        print(f"{name:10s}: {len(rows):5d} rows | sources={dict(Counter(r.get('source_type') for r in rows))}")


if __name__ == "__main__":
    main()
