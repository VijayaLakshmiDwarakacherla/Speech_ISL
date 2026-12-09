"""Lexical semantic analysis: idioms, phrasal verbs, polysemy, synonyms, antonyms, and numeric normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
import re


@dataclass
class LexicalAnalysis:
    """Structured lexical understanding extracted before syntax/event analysis."""

    rewritten_text: str
    idioms: list[dict[str, str]] = field(default_factory=list)
    phrasal_verbs: list[dict[str, str]] = field(default_factory=list)
    ambiguous_words: list[dict[str, object]] = field(default_factory=list)
    synonyms: list[dict[str, str]] = field(default_factory=list)
    antonyms: list[dict[str, str]] = field(default_factory=list)
    numeric_normalizations: list[dict[str, str]] = field(default_factory=list)
    modal_intentions: list[dict[str, str]] = field(default_factory=list)
    domain: str = "GENERAL"


# Idioms mapped to literal meaning + intended semantic paraphrase (never translated word-for-word)
IDIOMS: list[tuple[str, str, str]] = [
    (r"\ba piece of cake\b", "a piece of cake", "very easy"),
    (r"\bonce in a blue moon\b", "once in a blue moon", "very rarely"),
    (r"\bunder the weather\b", "under the weather", "sick"),
    (r"\bcost an arm and a leg\b", "cost an arm and a leg", "very expensive"),
    (r"\bcosts an arm and a leg\b", "costs an arm and a leg", "very expensive"),
    (r"\bspill the beans\b", "spill the beans", "reveal secret"),
    (r"\bspilled the beans\b", "spilled the beans", "revealed secret"),
    (r"\blet the cat out of the bag\b", "let the cat out of the bag", "reveal secret"),
    (r"\bbreak the ice\b", "break the ice", "make people comfortable"),
    (r"\bhit the nail on the head\b", "hit the nail on the head", "exactly right"),
    (r"\bburn the midnight oil\b", "burn the midnight oil", "work late night"),
    (r"\bbite the bullet\b", "bite the bullet", "face difficult task"),
]

# Phrasal verbs mapped across inflections -> canonical meaning + context overrides
PHRASAL_VERBS: list[tuple[str, str, str]] = [
    (r"\bgive up\b", "give up", "quit"),
    (r"\bgave up\b", "gave up", "quit past"),
    (r"\bgiving up\b", "giving up", "quitting"),
    (r"\bfind out\b", "find out", "discover"),
    (r"\bfound out\b", "found out", "discovered"),
    (r"\bput off\b", "put off", "postpone"),
    (r"\bcarry on\b", "carry on", "continue"),
    (r"\bcarried on\b", "carried on", "continued"),
    (r"\brun into\b", "run into", "meet unexpectedly"),
    (r"\bran into\b", "ran into", "met unexpectedly"),
    (r"\bturn down\b", "turn down", "reject"),
    (r"\bturned down\b", "turned down", "rejected"),
    (r"\bfigure out\b", "figure out", "understand"),
    (r"\bfigured out\b", "figured out", "understood"),
    (r"\bget along\b", "get along", "have good relationship"),
    (r"\bgot along\b", "got along", "had good relationship"),
    (r"\blook forward to\b", "look forward to", "happily expect"),
    (r"\blooking forward to\b", "looking forward to", "happily expecting"),
    (r"\bcome across\b", "come across", "find"),
    (r"\bcame across\b", "came across", "found"),
]

# Context-sensitive phrasal verbs: look after (person -> care_for, object/missing -> search/monitor)
PERSON_CLUES = {"brother", "sister", "mother", "father", "child", "children", "baby", "parents", "friend", "me", "him", "her", "them", "us", "dog", "cat"}

# Polysemy rules: word -> [(meaning_label, gloss_override, clue_words)]
POLYSEMY_RULES: dict[str, list[tuple[str, str, set[str]]]] = {
    "bank": [
        ("RIVERBANK", "RIVER-BANK", {"river", "water", "stream", "sat", "sitting", "walk", "boat", "fishing"}),
        ("FINANCIAL_INSTITUTION", "BANK-MONEY", {"money", "withdraw", "deposit", "loan", "account", "cash", "cheque", "check", "atm"}),
    ],
    "right": [
        ("DIRECTION_RIGHT", "RIGHT-DIRECTION", {"turn", "left", "street", "road", "side", "corner", "straight", "hand"}),
        ("CORRECT", "RIGHT-CORRECT", {"answer", "correct", "true", "wrong", "question", "fact"}),
    ],
    "light": [
        ("WEIGHT_LIGHT", "LIGHT-WEIGHT", {"heavy", "bag", "box", "weight", "kg", "carry", "lift"}),
        ("ILLUMINATION", "LIGHT-LAMP", {"turn", "switch", "dark", "lamp", "room", "sun", "bright", "on", "off"}),
    ],
    "watch": [
        ("WRISTWATCH", "WRISTWATCH", {"wear", "wearing", "wrist", "time", "broken", "bought", "gift", "lost", "new"}),
        ("OBSERVE", "WATCH", {"movie", "television", "tv", "cricket", "match", "news", "video", "game"}),
    ],
    "fine": [
        ("MONETARY_PENALTY", "PENALTY-FINE", {"pay", "paid", "police", "traffic", "ticket", "rupees", "money", "penalty"}),
        ("GOOD_WELL", "FINE", {"am", "are", "is", "feeling", "feel", "today", "thank", "everything"}),
    ],
    "date": [
        ("ROMANTIC_MEETING", "ROMANTIC-MEET", {"dinner", "girlfriend", "boyfriend", "restaurant", "tonight", "went"}),
        ("CALENDAR_DATE", "DATE-CALENDAR", {"today", "exam", "birth", "calendar", "month", "year", "deadline"}),
    ],
}

# Synonym semantic categories + intensity
SYNONYM_GROUPS: dict[str, tuple[str, str, str]] = {
    # word -> (category, intensity, canonical_gloss)
    "happy": ("HAPPINESS", "MEDIUM", "HAPPY"),
    "glad": ("HAPPINESS", "MEDIUM", "HAPPY"),
    "joyful": ("HAPPINESS", "HIGH", "HAPPY"),
    "delighted": ("HAPPINESS", "HIGH", "HAPPY"),
    "sad": ("SADNESS", "MEDIUM", "SAD"),
    "unhappy": ("SADNESS", "MEDIUM", "SAD"),
    "miserable": ("SADNESS", "HIGH", "SAD"),
    "angry": ("ANGER", "MEDIUM", "ANGRY"),
    "annoyed": ("ANGER", "LOW", "ANGRY"),
    "furious": ("ANGER", "HIGH", "ANGRY"),
    "big": ("SIZE", "MEDIUM", "BIG"),
    "large": ("SIZE", "MEDIUM", "BIG"),
    "huge": ("SIZE", "HIGH", "BIG"),
    "enormous": ("SIZE", "HIGH", "BIG"),
    "begin": ("BEGINNING", "MEDIUM", "START"),
    "start": ("BEGINNING", "MEDIUM", "START"),
    "commence": ("BEGINNING", "FORMAL", "START"),
    "fast": ("SPEED", "MEDIUM", "FAST"),
    "quick": ("SPEED", "MEDIUM", "FAST"),
    "rapid": ("SPEED", "HIGH", "FAST"),
    "intelligent": ("INTELLIGENCE", "MEDIUM", "CLEVER"),
    "smart": ("INTELLIGENCE", "MEDIUM", "CLEVER"),
    "clever": ("INTELLIGENCE", "MEDIUM", "CLEVER"),
    "wise": ("WISDOM", "HIGH", "WISE"),
    "exhausted": ("FATIGUE", "HIGH", "TIRED"),
    "tired": ("FATIGUE", "MEDIUM", "TIRED"),
}

# Lexical antonyms (distinct from grammatical NOT)
LEXICAL_ANTONYMS: dict[str, tuple[str, str]] = {
    "reject": ("ACCEPT", "LEXICAL_OPPOSITE"),
    "decrease": ("INCREASE", "LEXICAL_OPPOSITE"),
    "depart": ("ARRIVE", "LEXICAL_OPPOSITE"),
    "forget": ("REMEMBER", "LEXICAL_OPPOSITE"),
    "lose": ("WIN", "LEXICAL_OPPOSITE"),
    "exclude": ("INCLUDE", "LEXICAL_OPPOSITE"),
    "prohibit": ("ALLOW", "LEXICAL_OPPOSITE"),
    "impossible": ("POSSIBLE", "LEXICAL_OPPOSITE"),
    "failure": ("SUCCESS", "LEXICAL_OPPOSITE"),
    "disagree": ("AGREE", "LEXICAL_OPPOSITE"),
}

MODAL_INTENTIONS: dict[str, str] = {
    "can": "ABILITY_OR_PERMISSION",
    "could": "PAST_ABILITY_OR_POLITE_REQUEST",
    "may": "PERMISSION_OR_POSSIBILITY",
    "might": "UNCERTAINTY_OR_POSSIBILITY",
    "must": "STRONG_OBLIGATION_OR_INFERENCE",
    "should": "ADVICE_OR_EXPECTATION",
    "would": "HYPOTHETICAL_OR_POLITE_REQUEST",
    "shall": "SUGGESTION_OR_FUTURE",
    "need": "NECESSITY",
}

DOMAIN_KEYWORDS: dict[str, set[str]] = {
    "EDUCATION": {"school", "college", "university", "exam", "examination", "assignment", "homework", "degree", "teacher", "student", "class", "study", "semester"},
    "HEALTHCARE": {"doctor", "hospital", "medicine", "sick", "ill", "headache", "treatment", "diagnosis", "symptoms", "fever"},
    "FINANCE": {"bank", "money", "loan", "interest", "salary", "inr", "rupees", "withdraw", "transaction", "investment"},
    "TECHNOLOGY": {"software", "database", "algorithm", "network", "computer", "internet", "phone", "app"},
    "TRAVEL": {"train", "station", "airport", "bus", "ticket", "reservation", "destination", "hotel", "delhi", "mumbai"},
    "EMPLOYMENT": {"office", "interview", "promotion", "resignation", "salary", "manager", "meeting", "work", "job"},
}

NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12",
}


def normalize_numeric_expressions(text: str) -> tuple[str, list[dict[str, str]]]:
    """Normalize currency, clock phrases, and frequency expressions."""
    notes: list[dict[str, str]] = []
    s = text

    # Currency: ₹25,000 or Rs. 500
    def _inr_repl(m: re.Match[str]) -> str:
        raw = m.group(0)
        amt = m.group(1).replace(",", "")
        notes.append({"original": raw, "normalized": f"{amt} INR"})
        return f"{amt} INR"

    s = re.sub(r"₹\s*([0-9][0-9,]*)", _inr_repl, s)
    s = re.sub(r"\bRs\.?\s*([0-9][0-9,]*)", _inr_repl, s, flags=re.IGNORECASE)

    # "half past five" -> "5:30"
    def _half_past(m: re.Match[str]) -> str:
        word = m.group(1).lower()
        hour = NUMBER_WORDS.get(word, word)
        norm = f"{hour}:30"
        notes.append({"original": m.group(0), "normalized": norm})
        return norm

    s = re.sub(r"\bhalf past ([a-z]+|\d{1,2})\b", _half_past, s, flags=re.IGNORECASE)

    # "twice a week" / "once a day"
    freq_map = {"once": "1 TIME PER", "twice": "2 TIMES PER"}
    for fw, rep in freq_map.items():
        pat = rf"\b{fw}\s+a\s+(day|week|month|year)\b"
        for m in re.finditer(pat, s, flags=re.IGNORECASE):
            norm = f"{rep} {m.group(1).upper()}"
            notes.append({"original": m.group(0), "normalized": norm})
        s = re.sub(pat, lambda m: f"{rep} {m.group(1).lower()}", s, flags=re.IGNORECASE)

    return s, notes


def analyze_lexical(text: str) -> LexicalAnalysis:
    """Perform meaning-level lexical analysis before syntactic/semantic parsing."""
    s, num_notes = normalize_numeric_expressions(text)
    idioms_found: list[dict[str, str]] = []
    phrasals_found: list[dict[str, str]] = []
    ambiguous_found: list[dict[str, object]] = []
    synonyms_found: list[dict[str, str]] = []
    antonyms_found: list[dict[str, str]] = []
    modals_found: list[dict[str, str]] = []

    # 1. Idioms (rewrite to intended meaning)
    for pattern, literal, intended in IDIOMS:
        if re.search(pattern, s, flags=re.IGNORECASE):
            idioms_found.append({"literal": literal, "intended_meaning": intended})
            s = re.sub(pattern, intended, s, flags=re.IGNORECASE)

    # 2. Context-aware phrasal verb: look/looked/looking after
    look_after = re.search(r"\b(look|looked|looking) after\b", s, flags=re.IGNORECASE)
    if look_after:
        words_set = set(re.findall(r"[a-z]+", s.lower()))
        verb = look_after.group(1).lower()
        if words_set & PERSON_CLUES:
            meaning = "care_for" if verb == "look" else ("cared_for" if verb == "looked" else "caring_for")
            intent = "TAKE_CARE_OF"
        else:
            meaning = "search" if verb == "look" else ("searched" if verb == "looked" else "searching")
            intent = "SEARCH_OR_MONITOR"
        phrasals_found.append({"phrase": look_after.group(0), "intended_meaning": intent})
        s = re.sub(r"\b(look|looked|looking) after\b", meaning, s, flags=re.IGNORECASE)

    # Standard phrasal verbs
    for pattern, phrase, replacement in PHRASAL_VERBS:
        if re.search(pattern, s, flags=re.IGNORECASE):
            phrasals_found.append({"phrase": phrase, "intended_meaning": replacement.upper()})
            s = re.sub(pattern, replacement, s, flags=re.IGNORECASE)

    # 3. Context-based polysemy, synonyms, antonyms, modals, and domain
    tokens = re.findall(r"[a-z_]+", s.lower())
    token_set = set(tokens)

    for word, senses in POLYSEMY_RULES.items():
        if word in token_set:
            other_words = token_set - {word}
            for meaning_label, gloss_override, clues in senses:
                matched = sorted(other_words & clues)
                if matched:
                    ambiguous_found.append(
                        {
                            "word": word,
                            "selected_meaning": meaning_label,
                            "gloss_override": gloss_override,
                            "context_clues": matched,
                        }
                    )
                    break

    for w in tokens:
        if w in SYNONYM_GROUPS:
            cat, intensity, gloss = SYNONYM_GROUPS[w]
            synonyms_found.append({"word": w, "category": cat, "intensity": intensity, "canonical_gloss": gloss})
        if w in LEXICAL_ANTONYMS:
            pos_concept, neg_type = LEXICAL_ANTONYMS[w]
            antonyms_found.append({"word": w, "positive_concept": pos_concept, "negation_type": neg_type})
        if w in MODAL_INTENTIONS:
            modals_found.append({"modal": w, "intention": MODAL_INTENTIONS[w]})

    domain = "GENERAL"
    best_overlap = 0
    for dom, kw in DOMAIN_KEYWORDS.items():
        overlap = len(token_set & kw)
        if overlap > best_overlap:
            best_overlap = overlap
            domain = dom

    return LexicalAnalysis(
        rewritten_text=" ".join(s.split()),
        idioms=idioms_found,
        phrasal_verbs=phrasals_found,
        ambiguous_words=ambiguous_found,
        synonyms=synonyms_found,
        antonyms=antonyms_found,
        numeric_normalizations=num_notes,
        modal_intentions=modals_found,
        domain=domain,
    )
