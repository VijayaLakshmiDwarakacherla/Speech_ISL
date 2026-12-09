"""Tests for ISL gloss evaluation metrics."""

from isl_translator.metrics import (
    corpus_bleu,
    evaluate_predictions,
    exact_match,
    gloss_error_rate,
    token_f1,
)


def test_perfect_predictions() -> None:
    refs = ["YOUR NAME WHAT [WH]", "I APPLE EAT"]
    preds = ["YOUR NAME WHAT [WH]", "I APPLE EAT"]
    assert exact_match(preds, refs) == 1.0
    assert token_f1(preds, refs) == 1.0
    assert gloss_error_rate(preds, refs) == 0.0
    assert corpus_bleu(preds, refs) == 100.0


def test_imperfect_predictions() -> None:
    refs = ["I COFFEE LIKE NOT [NEG]"]
    preds = ["I LIKE COFFEE NOT [NEG]"]
    summary = evaluate_predictions(preds, refs)
    assert summary["exact_match"] == 0.0
    assert summary["token_f1"] == 1.0
    assert 0.0 < summary["gloss_error_rate"] <= 0.5
    assert summary["bleu"] > 0.0
