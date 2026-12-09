"""Text normalization utilities tailored for both clean text and ASR transcripts."""

from __future__ import annotations

from difflib import get_close_matches
import re

from isl_translator.lexicon import (
    ARTICLES,
    AUXILIARIES,
    COMMON_ADJECTIVES,
    COMMON_ADVERBS,
    COMMON_NOUNS,
    COMMON_VERBS,
    COPULAS,
    DROPPED_PREPOSITIONS,
    GREETINGS_AND_POLITE,
    IRREGULAR_NOUNS,
    IRREGULAR_VERBS,
    MODALS_GLOSS,
    NEGATION_WORDS,
    NON_LEMMA_WORDS,
    PRONOUN_GLOSS,
    SPATIAL_PREPOSITIONS,
    TEMPORAL_RELATIONS,
    TIME_WORDS,
    WH_GLOSS,
    lemmatize_word,
)

# Expanded contraction map including punctuation-free ASR variants (dont, im, whats, etc.)
CONTRACTIONS: dict[str, str] = {
    "i'm": "i am",
    "im": "i am",
    "i've": "i have",
    "ive": "i have",
    "i'll": "i will",
    "i'd": "i would",
    "you're": "you are",
    "youre": "you are",
    "you've": "you have",
    "you'll": "you will",
    "you'd": "you would",
    "he's": "he is",
    "hes": "he is",
    "he'll": "he will",
    "she's": "she is",
    "shes": "she is",
    "she'll": "she will",
    "it's": "it is",
    "its'": "its",
    "we're": "we are",
    "we've": "we have",
    "we'll": "we will",
    "they're": "they are",
    "theyre": "they are",
    "they've": "they have",
    "they'll": "they will",
    "that's": "that is",
    "thats": "that is",
    "what's": "what is",
    "whats": "what is",
    "who's": "who is",
    "whos": "who is",
    "where's": "where is",
    "wheres": "where is",
    "when's": "when is",
    "why's": "why is",
    "how's": "how is",
    "hows": "how is",
    "isn't": "is not",
    "isnt": "is not",
    "aren't": "are not",
    "arent": "are not",
    "wasn't": "was not",
    "wasnt": "was not",
    "weren't": "were not",
    "werent": "were not",
    "don't": "do not",
    "dont": "do not",
    "doesn't": "does not",
    "doesnt": "does not",
    "didn't": "did not",
    "didnt": "did not",
    "won't": "will not",
    "wont": "will not",
    "wouldn't": "would not",
    "wouldnt": "would not",
    "can't": "can not",
    "cant": "can not",
    "cannot": "can not",
    "couldn't": "could not",
    "couldnt": "could not",
    "shouldn't": "should not",
    "shouldnt": "should not",
    "mustn't": "must not",
    "mustnt": "must not",
    "haven't": "have not",
    "havent": "have not",
    "hasn't": "has not",
    "hasnt": "has not",
    "hadn't": "had not",
    "hadnt": "had not",
    "let's": "let us",
    "lets": "let us",
    "there's": "there is",
    "theres": "there is",
    "here's": "here is",
    "heres": "here is",
    "gonna": "going to",
    "wanna": "want to",
    "gotta": "have to",
}

# Common ASR hesitation / discourse fillers that carry no ISL lexical meaning
ASR_FILLERS: set[str] = {
    "um",
    "uh",
    "umm",
    "uhh",
    "erm",
    "ah",
    "hmm",
    "actually",
    "basically",
    "literally",
}

MULTI_WORD_REPLACEMENTS: list[tuple[str, str]] = [
    (r"\bhow many\b", "how_many"),
    (r"\bhow much\b", "how_much"),
    (r"\bhow old\b", "how_old"),
    (r"\bhow long\b", "how_long"),
    (r"\bhow far\b", "how_far"),
    (r"\bwhat time\b", "what_time"),
    (r"\blast night\b", "last_night"),
    (r"\blast week\b", "last_week"),
    (r"\blast month\b", "last_month"),
    (r"\blast year\b", "last_year"),
    (r"\bnext week\b", "next_week"),
    (r"\bnext month\b", "next_month"),
    (r"\bnext year\b", "next_year"),
    (r"\bright now\b", "right_now"),
    (r"\bevery day\b", "everyday"),
    (r"\bin front of\b", "in_front_of"),
    (r"\bnext to\b", "next_to"),
    (r"\bthank you\b", "thank_you"),
    (r"\bice cream\b", "ice_cream"),
    (r"\btrain station\b", "train_station"),
    (r"\bbus stop\b", "bus_stop"),
    (r"\bmobile phone\b", "mobile_phone"),
    (r"\bindian sign language\b", "indian_sign_language"),
    (r"\bsign language\b", "sign_language"),
]


def expand_contractions(text: str) -> str:
    """Expand English and punctuation-free ASR contractions."""
    # Normalize curly apostrophes to straight apostrophes
    cleaned = text.replace("\u2019", "'").replace("\u2018", "'")
    tokens = cleaned.split()
    expanded: list[str] = []
    for tok in tokens:
        prefix = ""
        suffix = ""
        core = tok
        while core and core[0] in "\"'([{" :
            prefix += core[0]
            core = core[1:]
        while core and core[-1] in "\"')]}.,!?;:":
            suffix = core[-1] + suffix
            core = core[:-1]
        lower = core.lower()
        if lower in CONTRACTIONS:
            expanded.append(prefix + CONTRACTIONS[lower] + suffix)
        else:
            expanded.append(tok)
    return " ".join(expanded)


def strip_asr_fillers(text: str) -> str:
    """Remove hesitation sounds and common speech fillers."""
    words = text.split()
    kept = [w for w in words if w.strip(".,!?;:").lower() not in ASR_FILLERS]
    return " ".join(kept)


COMMON_TYPOS: dict[str, str] = {
    "weekenc": "weekend",
    "weeknd": "weekend",
    "tommorow": "tomorrow",
    "tomorow": "tomorrow",
    "tommorrow": "tomorrow",
    "yestarday": "yesterday",
    "yesterdy": "yesterday",
    "becuase": "because",
    "becoz": "because",
    "langauge": "language",
    "languge": "language",
    "recieve": "receive",
    "freind": "friend",
    "scool": "school",
    "shool": "school",
    "degre": "degree",
    "complet": "complete",
    "finsh": "finish",
    "finnish": "finish",
    "arive": "arrive",
    "arived": "arrived",
    "wating": "waiting",
    "goin": "going",
    "mornng": "morning",
    "morining": "morning",
    "evning": "evening",
    "coffe": "coffee",
    "cofee": "coffee",
    "watr": "water",
    "speling": "spelling",
    "translte": "translate",
    "understnd": "understand",
    "undestand": "understand",
    "alredy": "already",
    "befor": "before",
    "aftr": "after",
    "sinc": "since",
    "untill": "until",
}

_KNOWN_VOCAB: set[str] = (
    set(IRREGULAR_VERBS)
    | set(IRREGULAR_NOUNS)
    | NON_LEMMA_WORDS
    | set(PRONOUN_GLOSS)
    | set(WH_GLOSS)
    | TIME_WORDS
    | NEGATION_WORDS
    | ARTICLES
    | COPULAS
    | AUXILIARIES
    | set(MODALS_GLOSS)
    | DROPPED_PREPOSITIONS
    | set(SPATIAL_PREPOSITIONS)
    | set(GREETINGS_AND_POLITE)
    | COMMON_VERBS
    | COMMON_ADJECTIVES
    | COMMON_ADVERBS
    | TEMPORAL_RELATIONS
    | COMMON_NOUNS
    | {"and", "or", "but", "because", "if", "unless", "so", "then", "that", "there", "here", "all", "many", "some", "any"}
)


def correct_spelling(text: str) -> tuple[str, list[str]]:
    """Correct common English/ASR typos using explicit rules + conservative edit-distance matching."""
    tokens = text.split()
    corrected: list[str] = []
    notes: list[str] = []

    for idx, tok in enumerate(tokens):
        prefix = ""
        suffix = ""
        core = tok
        while core and core[0] in "\"'([{":
            prefix += core[0]
            core = core[1:]
        while core and core[-1] in "\"')]}.,!?;:":
            suffix = core[-1] + suffix
            core = core[:-1]

        low = core.lower()
        # Skip short words, numbers, underscores, and mid-sentence capitalized proper names
        if not core or len(low) < 4 or not core.isalpha() or (idx > 0 and core[0].isupper()):
            corrected.append(tok)
            continue

        if low in COMMON_TYPOS:
            rep = COMMON_TYPOS[low]
            if core[0].isupper():
                rep = rep.capitalize()
            notes.append(f"spelling_corrected: {core} -> {rep}")
            corrected.append(prefix + rep + suffix)
            continue

        if low in _KNOWN_VOCAB or lemmatize_word(low) in _KNOWN_VOCAB or lemmatize_word(low, "VERB") in _KNOWN_VOCAB:
            corrected.append(tok)
            continue

        # Conservative fuzzy match: same initial letter, high similarity
        same_initial = [w for w in _KNOWN_VOCAB if w.startswith(low[0]) and abs(len(w) - len(low)) <= 1]
        matches = get_close_matches(low, same_initial, n=1, cutoff=0.84)
        if matches:
            rep = matches[0]
            if core[0].isupper():
                rep = rep.capitalize()
            notes.append(f"spelling_corrected: {core} -> {rep}")
            corrected.append(prefix + rep + suffix)
        else:
            corrected.append(tok)

    return " ".join(corrected), notes


def normalize_with_report(text: str, collapse_multiword: bool = True) -> tuple[str, list[str]]:
    """Normalize text and return both cleaned text and normalization diagnostics."""
    if not text or not text.strip():
        return "", []

    s = " ".join(text.strip().split())
    s = expand_contractions(s)
    s = strip_asr_fillers(s)
    s, spelling_notes = correct_spelling(s)
    s = re.sub(r"\s+([?.!,;:])", r"\1", s)

    if collapse_multiword:
        for pattern, replacement in MULTI_WORD_REPLACEMENTS:
            s = re.sub(pattern, replacement, s, flags=re.IGNORECASE)

    return " ".join(s.split()), spelling_notes


def normalize_text(text: str, collapse_multiword: bool = True) -> str:
    """Normalize raw English text or ASR transcript for parsing and translation."""
    normalized, _ = normalize_with_report(text, collapse_multiword=collapse_multiword)
    return normalized


def split_sentences(text: str) -> list[str]:
    """Split input text into individual sentences/utterances."""
    s = " ".join(text.strip().split())
    if not s:
        return []
    parts = re.split(r"(?<=[.!?])\s+|\n+", s)
    return [p.strip() for p in parts if p.strip()]
