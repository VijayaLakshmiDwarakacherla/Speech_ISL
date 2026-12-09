"""Tests for advanced English -> ISL lexical/semantic analysis, schema export, and avatar payload."""

from pathlib import Path

from isl_translator.config import GrammarConfig
from isl_translator.lexical_analysis import analyze_lexical
from isl_translator.rules import ISLGrammarEngine
from isl_translator.schema import build_annotation_record, export_annotation_jsonl


def _engine() -> ISLGrammarEngine:
    return ISLGrammarEngine(GrammarConfig(use_spacy_if_available=False))


def test_idioms_not_translated_literally() -> None:
    eng = _engine()
    res = eng.translate("The examination was a piece of cake.")
    assert "CAKE" not in res.gloss_tokens
    assert res.gloss_text == "EXAMINATION VERY EASY"
    assert res.semantic is not None and res.semantic.lexical is not None
    assert res.semantic.lexical.domain == "EDUCATION"
    assert len(res.semantic.lexical.idioms) == 1


def test_phrasal_verbs_contextual() -> None:
    eng = _engine()

    r_person = eng.translate("She looked after her brother.")
    assert "CARE-FOR" in r_person.gloss_tokens
    assert "AFTER" not in r_person.gloss_tokens

    r_obj = eng.translate("She looked after the missing document.")
    assert "SEARCH" in r_obj.gloss_tokens

    r_fig = eng.translate("She finally figured out the problem.")
    assert "UNDERSTAND" in r_fig.gloss_tokens


def test_polysemy_disambiguation() -> None:
    eng = _engine()

    r_money = eng.translate("I went to the bank to withdraw money.")
    assert "BANK-MONEY" in r_money.gloss_tokens

    r_river = eng.translate("They sat on the river bank.")
    assert "RIVER-BANK" in r_river.gloss_tokens

    r_dir = eng.translate("Turn right at the next street.")
    assert "RIGHT-DIRECTION" in r_dir.gloss_tokens

    r_corr = eng.translate("Your answer is right.")
    assert "RIGHT-CORRECT" in r_corr.gloss_tokens


def test_passive_voice_restores_agent_and_patient() -> None:
    eng = _engine()

    r_known = eng.translate("The student was praised by the teacher.")
    assert r_known.gloss_text == "TEACHER STUDENT PRAISE PAST"
    assert "voice=passive(agent_known=True)" in r_known.expected_features

    r_unknown = eng.translate("My phone was stolen.")
    assert r_unknown.gloss_text == "MY PHONE STEAL PAST"
    assert "voice=passive(agent_known=False)" in r_unknown.expected_features


def test_embedded_questions_not_direct_wh() -> None:
    eng = _engine()

    r_decl = eng.translate("I do not know where he lives.")
    assert "[WH]" not in r_decl.non_manual_markers
    assert "sentence_type=declarative" in r_decl.expected_features
    assert "LIVE" in r_decl.gloss_tokens
    assert "WHERE" in r_decl.gloss_tokens

    r_ynq = eng.translate("Do you know when the train arrives?")
    assert "[YNQ]" in r_ynq.non_manual_markers
    assert "[WH]" not in r_ynq.non_manual_markers
    assert "sentence_type=yn_question" in r_ynq.expected_features


def test_advanced_negation_and_numeric_normalization() -> None:
    eng = _engine()

    r_hardly = eng.translate("I can hardly hear you.")
    assert "ALMOST" in r_hardly.gloss_tokens
    assert "NOT" in r_hardly.gloss_tokens
    assert "[NEG]" in r_hardly.non_manual_markers

    r_nolonger = eng.translate("She no longer works here.")
    assert "NOT" in r_nolonger.gloss_tokens
    assert "[NEG]" in r_nolonger.non_manual_markers

    lex = analyze_lexical("He paid ₹25,000 at half past five twice a week.")
    assert "25000 INR" in lex.rewritten_text
    assert "5:30" in lex.rewritten_text
    assert "2 TIMES PER week" in lex.rewritten_text


def test_avatar_payload_and_schema_export(tmp_path: Path) -> None:
    eng = _engine()
    res = eng.translate("The cat is behind the table.")
    payload = res.to_avatar_payload()
    assert payload["gloss"] == ["CAT", "TABLE", "BEHIND"]
    assert payload["sentence_type"] == "DECLARATIVE"
    assert payload["spatial_references"] == [{"location_tokens": "TABLE BEHIND"}]

    rec = build_annotation_record(
        "ADV_000001",
        "Although she was exhausted, she completed the assignment before the deadline.",
        engine=eng,
    )
    assert rec["isl_annotation"]["isl_gloss"] is None
    assert rec["metadata"]["review_status"] == "PENDING"
    assert rec["lexical_analysis"]["domain"] == "EDUCATION"
    assert len(rec["semantics"]["events"]) == 2

    out_file = tmp_path / "export.jsonl"
    n = export_annotation_jsonl(["What is your name?", "My phone was stolen."], out_file)
    assert n == 2
    assert out_file.exists()
