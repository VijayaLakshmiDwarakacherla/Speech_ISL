"""Tests for the synthetic + gold parallel dataset generator."""

from pathlib import Path

from isl_translator.config import DatasetConfig
from isl_translator.dataset_gen import build_parallel_dataset, generate_synthetic_pairs


def test_generate_synthetic_pairs_reproducible() -> None:
    a = generate_synthetic_pairs(target_count=200, seed=123)
    b = generate_synthetic_pairs(target_count=200, seed=123)
    assert len(a) == 200
    assert [x.english for x in a] == [x.english for x in b]
    assert [x.isl_gloss for x in a] == [x.isl_gloss for x in b]


def test_build_parallel_dataset_splits(tmp_path: Path) -> None:
    gold_src = Path(__file__).resolve().parents[1] / "data" / "seed_gold_pairs.json"
    cfg = DatasetConfig(
        seed=42,
        target_size=300,
        output_dir=str(tmp_path),
        include_asr_variants=True,
    )
    splits = build_parallel_dataset(cfg, gold_path=gold_src)
    assert (tmp_path / "train.jsonl").exists()
    assert (tmp_path / "val.jsonl").exists()
    assert (tmp_path / "test.jsonl").exists()
    assert len(splits["train"]) > len(splits["val"]) > 0
    assert len(splits["test"]) > 0

    # Ensure val/test have no ASR variants (preventing leakage)
    assert all(r.source_type != "asr_variant" for r in splits["val"])
    assert all(r.source_type != "asr_variant" for r in splits["test"])
