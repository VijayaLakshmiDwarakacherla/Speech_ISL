"""Tests for intermediate semantic representation, temporal relations, spelling, and CLI output."""

from isl_translator.cli import format_cli_output
from isl_translator.config import GrammarConfig
from isl_translator.rules import ISLGrammarEngine
from isl_translator.semantic import SemanticAnalyzer


def _engine() -> ISLGrammarEngine:
    return ISLGrammarEngine(GrammarConfig(use_spacy_if_available=False))


def _analyzer() -> SemanticAnalyzer:
    return SemanticAnalyzer(GrammarConfig(use_spacy_if_available=False))


def test_five_review_cases() -> None:
    eng = _engine()

    r1 = eng.translate("I am going to school tomorrow.")
    assert r1.gloss_text == "TOMORROW I SCHOOL GO"
    assert "ongoing=True" in r1.expected_features

    r2 = eng.translate("I had already finished my work before she arrived.")
    assert r2.gloss_text == "I MY WORK FINISH ALREADY BEFORE SHE ARRIVE"
    assert r2.semantic is not None
    assert r2.semantic.temporal_relation == "main_event_before_secondary_event"
    assert r2.semantic.secondary_event is not None

    r3 = eng.translate("I have been waiting for you since morning.")
    assert r3.gloss_text == "SINCE MORNING I YOU WAIT CONTINUE"
    assert "FINISH" not in r3.gloss_tokens
    assert "ongoing=True" in r3.expected_features
    assert "completion=False" in r3.expected_features

    r4 = eng.translate("By next year, I will have completed my degree.")
    assert r4.gloss_text == "BY NEXT YEAR I MY DEGREE COMPLETE FINISH"
    assert "tense=future" in r4.expected_features
    assert "aspect=perfect" in r4.expected_features
    assert "completion=True" in r4.expected_features

    r5 = eng.translate("How was your weekenc?")
    assert r5.gloss_text == "YOUR WEEKEND HOW [WH]"
    assert "PAST" not in r5.gloss_tokens
    assert any("weekenc -> weekend" in item for item in r5.actual_issues)


def test_seven_tense_aspect_distinctions() -> None:
    az = _analyzer()

    s1 = az.analyze("I went to school.").main_event
    assert (s1.tense, s1.aspect, s1.completion, s1.ongoing) == ("past", "simple", True, False)

    s2 = az.analyze("I am going to school.").main_event
    assert (s2.tense, s2.aspect, s2.completion, s2.ongoing) == ("present", "progressive", False, True)

    s3 = az.analyze("I have gone to school.").main_event
    assert (s3.tense, s3.aspect, s3.completion, s3.ongoing) == ("present", "perfect", True, False)

    s4 = az.analyze("I have been going to school.").main_event
    assert (s4.tense, s4.aspect, s4.completion, s4.ongoing) == ("present", "perfect_progressive", False, True)

    s5 = az.analyze("I had gone to school.").main_event
    assert (s5.tense, s5.aspect, s5.completion, s5.ongoing) == ("past", "perfect", True, False)

    s6 = az.analyze("I will go to school.").main_event
    assert (s6.tense, s6.aspect, s6.completion, s6.ongoing) == ("future", "simple", False, False)

    s7 = az.analyze("I will have gone to school.").main_event
    assert (s7.tense, s7.aspect, s7.completion, s7.ongoing) == ("future", "perfect", True, False)


def test_temporal_and_conditional_clauses() -> None:
    eng = _engine()

    after_res = eng.translate("I will go home after I finish work.")
    assert after_res.gloss_text == "I WORK FINISH AFTER I HOME GO FUTURE"

    before_lead = eng.translate("Before she arrived, I had already finished my work.")
    assert before_lead.gloss_text == "I MY WORK FINISH ALREADY BEFORE SHE ARRIVE"

    cond_res = eng.translate("If it rains, I will stay home.")
    assert cond_res.gloss_text == "IF IT RAIN THEN I HOME STAY FUTURE [COND]"


def test_cli_output_format() -> None:
    eng = _engine()
    res = eng.translate("How was your weekenc?")
    formatted = format_cli_output(res, include_english_line=True)
    lines = formatted.splitlines()
    assert lines[0] == "English > How was your weekenc?"
    assert lines[1] == "ISL Gloss : YOUR WEEKEND HOW [WH]"
    assert lines[2] == "Backend : rule"
    assert lines[3] == "Markers : [WH]"
    assert lines[4].startswith("Expected features : ")
    assert lines[5].startswith("Actual issues : spelling_corrected: weekenc -> weekend")
