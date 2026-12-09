"""Tests for English normalization, parsing, and ISL grammar transformation rules."""

import pytest

from isl_translator.config import GrammarConfig
from isl_translator.normalization import normalize_text
from isl_translator.rules import ISLGrammarEngine


@pytest.fixture
def engine() -> ISLGrammarEngine:
    return ISLGrammarEngine(GrammarConfig(use_spacy_if_available=False))


def test_asr_normalization() -> None:
    assert normalize_text("Um, whats your name") == "what is your name"
    assert normalize_text("i dont like coffee") == "i do not like coffee"
    assert normalize_text("im going to school right now") == "i am going to school right_now"


@pytest.mark.parametrize(
    ("english", "expected"),
    [
        ("I eat an apple.", "I APPLE EAT"),
        ("She is drinking water.", "SHE WATER DRINK"),
        ("I am going to school tomorrow.", "TOMORROW I SCHOOL GO"),
        ("Yesterday I went to the market.", "YESTERDAY I MARKET GO"),
        ("What is your name?", "YOUR NAME WHAT [WH]"),
        ("Where do you live?", "YOU LIVE WHERE [WH]"),
        ("I do not like coffee.", "I COFFEE LIKE NOT [NEG]"),
        ("Do you speak English?", "YOU ENGLISH SPEAK [YNQ]"),
        ("I cannot hear you.", "I YOU HEAR CAN NOT [NEG]"),
        ("Please open the door.", "PLEASE DOOR OPEN [IMP]"),
        ("Please clean the house.", "PLEASE HOUSE CLEAN [IMP]"),
        ("You are not late.", "YOU LATE NOT [NEG]"),
        ("The cat is behind the table.", "CAT TABLE BEHIND"),
        ("My friend likes to buy clothes.", "MY FRIEND CLOTH BUY LIKE"),
        ("Does my mother like mangoes?", "MY MOTHER MANGO LIKE [YNQ]"),
        ("She is very happy today.", "TODAY SHE VERY HAPPY"),
        ("I want to learn Indian Sign Language.", "I ISL LEARN WANT"),
    ],
)
def test_core_isl_grammar_transformations(engine: ISLGrammarEngine, english: str, expected: str) -> None:
    result = engine.translate(english)
    assert result.gloss_text == expected


def test_asr_unpunctuated_inputs(engine: ISLGrammarEngine) -> None:
    assert engine.translate("uh whats your name").gloss_text == "YOUR NAME WHAT [WH]"
    assert engine.translate("i dont understand").gloss_text == "I UNDERSTAND NOT [NEG]"
    assert engine.translate("do you speak hindi").gloss_text == "YOU HINDI SPEAK [YNQ]"


def test_tense_markers_optional() -> None:
    no_tense = ISLGrammarEngine(GrammarConfig(include_tense_markers=False, use_spacy_if_available=False))
    res = no_tense.translate("I ate an apple.")
    assert res.gloss_text == "I APPLE EAT"

    with_tense = ISLGrammarEngine(GrammarConfig(include_tense_markers=True, use_spacy_if_available=False))
    res2 = with_tense.translate("I ate an apple.")
    assert res2.gloss_text == "I APPLE EAT PAST"


def test_compound_sentence_splitting(engine: ISLGrammarEngine) -> None:
    res = engine.translate("I like tea but she likes coffee.")
    assert res.gloss_text == "I TEA LIKE BUT SHE COFFEE LIKE"
