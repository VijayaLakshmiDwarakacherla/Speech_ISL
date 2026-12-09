"""Sentence parsing abstraction with pure-Python heuristic parser and optional spaCy backend."""

from __future__ import annotations

from dataclasses import dataclass
import re

from isl_translator.lexicon import (
    ARTICLES,
    AUXILIARIES,
    COMMON_ADJECTIVES,
    COMMON_ADVERBS,
    COMMON_VERBS,
    COPULAS,
    DROPPED_PREPOSITIONS,
    GREETINGS_AND_POLITE,
    IRREGULAR_NOUNS,
    IRREGULAR_VERBS,
    MODALS_GLOSS,
    NEGATION_WORDS,
    OBJECT_PRONOUNS,
    POSSESSIVE_PRONOUNS,
    SPATIAL_PREPOSITIONS,
    SUBJECT_PRONOUNS,
    TIME_WORDS,
    WH_GLOSS,
    lemmatize_word,
)

# Check spaCy lazily when requested
_SPACY_CACHE: dict[str, object] = {}


@dataclass
class ParsedToken:
    """Lightweight token representation shared across parser backends."""

    text: str
    lemma: str
    pos: str  # NOUN, PRON, VERB, AUX, ADJ, ADV, ADP, DET, NUM, INTJ, PART, PROPN, CCONJ
    dep: str  # nsubj, ROOT, dobj, pobj, prep, attr, acomp, advmod, neg, aux, det, amod, poss, tmod
    idx: int
    head_idx: int


@dataclass
class ParsedSentence:
    """Structured parse of a single English sentence/utterance."""

    raw_text: str
    tokens: list[ParsedToken]
    is_question: bool
    question_type: str | None  # "wh", "ynq", or None
    tense: str  # "past", "present", "future"
    aspect: str  # "simple", "continuous", "perfect"
    is_negative: bool
    is_imperative: bool
    backend: str


def _load_spacy(model_name: str):
    if model_name in _SPACY_CACHE:
        return _SPACY_CACHE[model_name]
    try:
        import spacy  # type: ignore

        nlp = spacy.load(model_name)
        _SPACY_CACHE[model_name] = nlp
        return nlp
    except Exception:
        _SPACY_CACHE[model_name] = None
        return None


def _tokenize_words(text: str) -> list[str]:
    """Split normalized sentence into word tokens while keeping punctuation separate."""
    return re.findall(r"[A-Za-z0-9_]+|[?!.,]", text)


def _guess_pos(word: str, prev_word: str | None, next_word: str | None, idx: int) -> str:
    lw = word.lower()
    if lw in {"?", "!", ".", ","}:
        return "PUNCT"
    if lw.isdigit():
        return "NUM"
    if lw in WH_GLOSS:
        return "ADV" if lw in {"where", "when", "why", "how", "how_long", "how_far"} else "PRON"
    if lw in ARTICLES or lw in {"this", "that", "these", "those", "some", "any", "every", "each", "no"}:
        if lw in {"this", "that", "these", "those"} and (next_word is None or next_word.lower() in COPULAS or next_word.lower() in COMMON_VERBS):
            return "PRON"
        return "DET"
    if lw in SUBJECT_PRONOUNS or lw in OBJECT_PRONOUNS or lw in POSSESSIVE_PRONOUNS:
        return "PRON"
    if lw in NEGATION_WORDS:
        return "PART" if lw == "not" else "ADV"
    if lw in MODALS_GLOSS or lw in AUXILIARIES or lw in COPULAS:
        return "AUX"
    if lw in DROPPED_PREPOSITIONS or lw in SPATIAL_PREPOSITIONS:
        # "like" or "to" handling: "to" before a known verb is PART (infinitive marker)
        if lw == "to" and next_word and lemmatize_word(next_word, "VERB") in COMMON_VERBS:
            return "PART"
        return "ADP"
    if lw in GREETINGS_AND_POLITE:
        return "INTJ"
    if lw in TIME_WORDS:
        if lw in {"early", "late"} and (
            (prev_word and prev_word.lower() in (COPULAS | NEGATION_WORDS | {"very", "too", "so", "really"}))
            or idx == 0
        ):
            return "ADJ" if prev_word else "ADV"
        return "ADV" if lw in {"today", "tomorrow", "yesterday", "now", "right_now", "soon", "later", "always", "often", "sometimes", "usually", "daily", "everyday", "already", "recently"} else "NOUN"
    if lw in COMMON_ADJECTIVES:
        # Words like "clean", "open", "close" act as verbs after "please", "not", auxiliaries,
        # at imperative start, or before articles ("clean the room").
        if lemmatize_word(lw, "VERB") in COMMON_VERBS and (
            idx == 0
            or (prev_word and prev_word.lower() in ({"please", "to", "will", "do", "does", "did", "not"} | set(MODALS_GLOSS) | SUBJECT_PRONOUNS))
            or (next_word and next_word.lower() in ARTICLES)
        ):
            return "VERB"
        return "ADJ"
    if lw in COMMON_ADVERBS:
        return "ADV"
    if lw in {"and", "or", "but", "because", "if", "so", "then"}:
        return "CCONJ"

    lemma_v = lemmatize_word(lw, "VERB")
    if lw in IRREGULAR_VERBS or lemma_v in COMMON_VERBS:
        # If preceded by "the/a/my/your" and not an -ing after aux, could be noun ("the work", "a drink")
        if prev_word and prev_word.lower() in (ARTICLES | POSSESSIVE_PRONOUNS) and lw not in IRREGULAR_VERBS:
            return "NOUN"
        return "VERB"

    if lw.endswith("ing") and len(lw) > 5 and prev_word and prev_word.lower() in {"am", "is", "are", "was", "were"}:
        return "VERB"
    if lw.endswith("ly") and len(lw) > 4:
        return "ADV"
    if (lw in IRREGULAR_NOUNS and not (prev_word and prev_word.lower() in SUBJECT_PRONOUNS)) or (word[:1].isupper() and idx > 0):
        return "PROPN" if word[:1].isupper() else "NOUN"

    # Default fallback: after auxiliary/pronoun subject -> likely VERB if not noun-like
    if prev_word and prev_word.lower() in (SUBJECT_PRONOUNS | set(MODALS_GLOSS) | {"will", "do", "does", "did"}):
        if lw not in COMMON_ADJECTIVES:
            return "VERB"

    return "NOUN"


class HeuristicClauseParser:
    """Zero-dependency rule/lexicon English parser tailored for SVO -> SOV conversion."""

    def parse(self, text: str) -> ParsedSentence:
        raw_tokens = _tokenize_words(text)
        has_qmark = "?" in raw_tokens
        word_tokens = [t for t in raw_tokens if t not in {"?", "!", ".", ","}]

        if not word_tokens:
            return ParsedSentence(
                raw_text=text,
                tokens=[],
                is_question=False,
                question_type=None,
                tense="present",
                aspect="simple",
                is_negative=False,
                is_imperative=False,
                backend="rule",
            )

        # Pass 1: POS & Lemma
        parsed: list[ParsedToken] = []
        for i, w in enumerate(word_tokens):
            prev_w = word_tokens[i - 1] if i > 0 else None
            next_w = word_tokens[i + 1] if i + 1 < len(word_tokens) else None
            pos = _guess_pos(w, prev_w, next_w, i)
            lemma = lemmatize_word(w, pos_hint=pos)
            parsed.append(ParsedToken(text=w, lemma=lemma, pos=pos, dep="", idx=i, head_idx=i))

        # Detect sentence-level properties
        lower_words = [t.text.lower() for t in parsed]
        lemmas = [t.lemma for t in parsed]

        has_wh = any(w in WH_GLOSS for w in lower_words)
        starts_with_aux_or_modal = lower_words[0] in (
            {"do", "does", "did", "am", "is", "are", "was", "were", "will", "shall", "have", "has", "had"}
            | set(MODALS_GLOSS)
        )
        is_question = has_qmark or has_wh or starts_with_aux_or_modal
        question_type = "wh" if has_wh else ("ynq" if is_question else None)
        is_negative = any(w in NEGATION_WORDS for w in lower_words)

        # Tense & Aspect detection
        tense = "present"
        aspect = "simple"
        has_pres_perf_aux = any(w in {"have", "has"} for w in lower_words)
        if any(w in {"will", "shall", "tomorrow", "next_week", "next_month", "next_year", "soon"} for w in lower_words):
            tense = "future"
        elif any(w in {"did", "was", "were", "had", "yesterday", "last_night", "last_week", "last_month", "last_year"} for w in lower_words) or (
            not has_pres_perf_aux
            and any(
                t.pos == "VERB" and t.text.lower() != t.lemma and (t.text.lower().endswith("ed") or t.text.lower() in IRREGULAR_VERBS) and not t.text.lower().endswith(("ing", "s"))
                for t in parsed
            )
        ):
            tense = "past"

        if (
            any(t.text.lower().endswith("ing") and t.pos == "VERB" for t in parsed)
            and "been" in lower_words
            and any(w in {"have", "has", "had"} for w in lower_words)
        ):
            aspect = "perfect_progressive"
        elif any(t.text.lower().endswith("ing") and t.pos == "VERB" for t in parsed) and any(w in {"am", "is", "are", "was", "were"} for w in lower_words):
            aspect = "continuous"
        elif any(w in {"have", "has", "had", "already"} for w in lower_words) and any(t.pos == "VERB" for t in parsed):
            aspect = "perfect"

        # Identify main verb (ROOT)
        root_idx = -1
        for i, tok in enumerate(parsed):
            if tok.pos == "VERB":
                root_idx = i
                has_to_inf = i + 1 < len(parsed) and parsed[i + 1].text.lower() == "to"
                if not has_to_inf or tok.lemma not in {"want", "need", "like", "try", "go"}:
                    break
        if root_idx == -1:
            # Copula sentence (e.g. "I am happy", "What is your name")
            for i, tok in enumerate(parsed):
                if tok.lemma == "be":
                    root_idx = i
                    break
        if root_idx == -1:
            root_idx = len(parsed) - 1

        # Imperative detection: starts directly with a lexical verb (or "please" + verb)
        first_non_polite = 1 if parsed[0].pos == "INTJ" and len(parsed) > 1 else 0
        is_imperative = (
            not is_question
            and first_non_polite == root_idx
            and parsed[root_idx].pos == "VERB"
            and parsed[root_idx].text.lower() not in SUBJECT_PRONOUNS
        )

        # Pass 2: Dependency roles (nsubj, dobj, attr, acomp, tmod, prep, pobj, amod, poss, det, aux, neg)
        seen_subject = False
        in_prep_phrase = False
        for i, tok in enumerate(parsed):
            lw = tok.text.lower()
            if i == root_idx:
                tok.dep = "ROOT"
                tok.head_idx = i
                in_prep_phrase = False
                continue

            if tok.pos == "INTJ":
                tok.dep = "intj"
                tok.head_idx = root_idx
                continue

            if lw in TIME_WORDS and tok.pos != "ADJ" and not (i > 0 and parsed[i - 1].text.lower() in POSSESSIVE_PRONOUNS):
                tok.dep = "tmod"
                tok.head_idx = root_idx
                in_prep_phrase = False
                continue

            if lw in NEGATION_WORDS:
                tok.dep = "neg"
                tok.head_idx = root_idx
                continue

            if tok.pos == "DET":
                tok.dep = "det"
                tok.head_idx = min(i + 1, len(parsed) - 1)
                continue

            if lw in POSSESSIVE_PRONOUNS:
                tok.dep = "poss"
                tok.head_idx = min(i + 1, len(parsed) - 1)
                continue

            if tok.pos == "AUX" or (tok.pos == "PART" and lw == "to"):
                tok.dep = "aux"
                tok.head_idx = root_idx
                continue

            if tok.pos == "ADP":
                tok.dep = "prep"
                tok.head_idx = root_idx
                in_prep_phrase = True
                continue

            if tok.pos == "ADJ":
                if i > root_idx and parsed[root_idx].lemma == "be" and not in_prep_phrase:
                    tok.dep = "acomp"
                    tok.head_idx = root_idx
                else:
                    tok.dep = "amod"
                    tok.head_idx = min(i + 1, len(parsed) - 1)
                continue

            if tok.pos == "ADV":
                tok.dep = "advmod"
                tok.head_idx = root_idx
                continue

            if lw in WH_GLOSS:
                tok.dep = "wh"
                tok.head_idx = root_idx
                continue

            # Nouns / Pronouns / Proper Nouns
            if in_prep_phrase:
                tok.dep = "pobj"
                tok.head_idx = i - 1
                # Stay in prep phrase if next is also noun (compound noun)
                if i + 1 < len(parsed) and parsed[i + 1].pos not in {"NOUN", "PROPN"}:
                    in_prep_phrase = False
                continue

            if i < root_idx and not seen_subject and tok.pos in {"PRON", "NOUN", "PROPN"}:
                # In YNQ ("Do you speak Hindi?"), "you" is after aux "Do" and before ROOT "speak"
                tok.dep = "nsubj"
                tok.head_idx = root_idx
                # If next word is also noun (e.g., "My friend Ram"), keep subject phrase together
                if i + 1 < root_idx and parsed[i + 1].pos in {"NOUN", "PROPN"}:
                    tok.dep = "compound"
                else:
                    seen_subject = True
                continue

            if i < root_idx and tok.pos in {"PRON", "NOUN", "PROPN"}:
                tok.dep = "nsubj"
                tok.head_idx = root_idx
                seen_subject = True
                continue

            if tok.pos == "VERB" and (i < root_idx or (i > 0 and parsed[i - 1].text.lower() == "to")):
                tok.dep = "xcomp"
                tok.head_idx = root_idx
                continue

            # Post-verb nominals
            if parsed[root_idx].lemma == "be":
                tok.dep = "attr"
            else:
                tok.dep = "dobj"
            tok.head_idx = root_idx

        return ParsedSentence(
            raw_text=text,
            tokens=parsed,
            is_question=is_question,
            question_type=question_type,
            tense=tense,
            aspect=aspect,
            is_negative=is_negative,
            is_imperative=is_imperative,
            backend="rule",
        )


class SpacyClauseParser:
    """Optional spaCy dependency parser wrapper when spaCy + model are installed."""

    def __init__(self, nlp) -> None:
        self._nlp = nlp

    def parse(self, text: str) -> ParsedSentence:
        doc = self._nlp(text)
        tokens: list[ParsedToken] = []
        raw_words = [t for t in doc if not t.is_punct]
        idx_map = {t.i: new_i for new_i, t in enumerate(raw_words)}

        for new_i, tok in enumerate(raw_words):
            dep = tok.dep_
            if tok.lower_ in WH_GLOSS:
                dep = "wh"
            elif tok.lower_ in TIME_WORDS and dep in {"npadvmod", "advmod", "pobj"} and tok.pos_ != "ADJ":
                dep = "tmod"
            lemma = tok.lemma_.lower() if tok.lemma_ != "-PRON-" else tok.lower_
            lemma = lemmatize_word(lemma, pos_hint=tok.pos_)
            tokens.append(
                ParsedToken(
                    text=tok.text,
                    lemma=lemma,
                    pos=tok.pos_,
                    dep=dep,
                    idx=new_i,
                    head_idx=idx_map.get(tok.head.i, new_i),
                )
            )

        lower_words = [t.text.lower() for t in tokens]
        has_qmark = "?" in text
        has_wh = any(w in WH_GLOSS for w in lower_words)
        starts_with_aux = bool(tokens) and tokens[0].pos in {"AUX"}
        is_question = has_qmark or has_wh or starts_with_aux
        question_type = "wh" if has_wh else ("ynq" if is_question else None)
        is_negative = any(t.dep == "neg" or t.text.lower() in NEGATION_WORDS for t in tokens)

        tense = "present"
        if any(t.text.lower() in {"will", "shall", "tomorrow", "next_week", "next_month", "next_year"} for t in tokens):
            tense = "future"
        elif any("Tense=Past" in str(doc[t.i].morph) for t in raw_words):
            tense = "past"

        aspect = "simple"
        if (
            any(t.text.lower().endswith("ing") and t.pos == "VERB" for t in tokens)
            and "been" in lower_words
            and any(w in {"have", "has", "had"} for w in lower_words)
        ):
            aspect = "perfect_progressive"
        elif any(t.text.lower().endswith("ing") and t.pos == "VERB" for t in tokens):
            aspect = "continuous"
        elif any(t.text.lower() in {"have", "has", "had"} and t.dep == "aux" for t in tokens):
            aspect = "perfect"

        first_non_intj = next((t for t in tokens if t.pos != "INTJ"), None)
        is_imperative = bool(first_non_intj) and not is_question and first_non_intj.pos == "VERB"

        return ParsedSentence(
            raw_text=text,
            tokens=tokens,
            is_question=is_question,
            question_type=question_type,
            tense=tense,
            aspect=aspect,
            is_negative=is_negative,
            is_imperative=is_imperative,
            backend="spacy",
        )


def get_parser(use_spacy_if_available: bool = True, spacy_model: str = "en_core_web_sm") -> HeuristicClauseParser | SpacyClauseParser:
    """Return a spaCy parser if available and enabled, else the pure-Python heuristic parser."""
    if use_spacy_if_available:
        nlp = _load_spacy(spacy_model)
        if nlp is not None:
            return SpacyClauseParser(nlp)
    return HeuristicClauseParser()
