"""Tests for HybridISLTranslator and Seq2Seq dataset utilities."""

from isl_translator.config import GrammarConfig
from isl_translator.seq2seq import ISLParallelDataset
from isl_translator.translator import HybridISLTranslator


def test_hybrid_falls_back_to_rules_without_checkpoint(tmp_path) -> None:
    missing_ckpt = tmp_path / "does_not_exist"
    translator = HybridISLTranslator(mode="hybrid", checkpoint_dir=missing_ckpt)
    res = translator.translate("What is your name?")
    assert res.gloss_text == "YOUR NAME WHAT [WH]"
    assert res.backend in {"rule", "spacy"}

    pure_rule = HybridISLTranslator(
        mode="hybrid",
        checkpoint_dir=missing_ckpt,
        grammar_config=GrammarConfig(use_spacy_if_available=False),
    )
    assert pure_rule.translate("What is your name?").backend == "rule"


def test_asr_transcript_translation() -> None:
    translator = HybridISLTranslator(mode="rule")
    res = translator.translate_asr_transcript("um i dont know hindi")
    assert res.gloss_text == "I HINDI KNOW NOT [NEG]"


def test_hybrid_sanity_check_rejects_degenerate_output() -> None:
    assert HybridISLTranslator._is_valid_prediction("hello", "") is False
    assert HybridISLTranslator._is_valid_prediction("hi", " ".join(["A"] * 20)) is False
    assert HybridISLTranslator._is_valid_prediction("what is your name", "YOUR NAME WHAT [WH]") is True


def test_seq2seq_dataset_wrapper() -> None:
    ds = ISLParallelDataset(
        [{"english": "I eat rice.", "isl_gloss": "I RICE EAT"}],
        task_prefix="translate English to ISL gloss: ",
    )
    assert len(ds) == 1
    src, tgt = ds[0]
    assert src == "translate English to ISL gloss: I eat rice."
    assert tgt == "I RICE EAT"
