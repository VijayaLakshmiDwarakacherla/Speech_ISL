"""Parallel English <-> ISL gloss dataset generator with ASR-noise augmentation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import re

from isl_translator.config import DatasetConfig
from isl_translator.normalization import normalize_text
from isl_translator.rules import ISLGrammarEngine


@dataclass
class ParallelExample:
    """Single parallel translation record."""

    id: str
    english: str
    isl_gloss: str
    category: str
    source_type: str  # "gold" | "synthetic" | "asr_variant"
    non_manual_markers: list[str]
    review_status: str = "synthetic_unverified"  # "approved" | "synthetic_unverified"


# Controlled lexical pools for generating grammatically sound synthetic English sentences
SUBJECTS_SINGULAR = [
    ("I", "I"),
    ("You", "YOU"),
    ("He", "HE"),
    ("She", "SHE"),
    ("We", "WE"),
    ("They", "THEY"),
    ("My friend", "MY FRIEND"),
    ("My brother", "MY BROTHER"),
    ("My sister", "MY SISTER"),
    ("My mother", "MY MOTHER"),
    ("My father", "MY FATHER"),
    ("The teacher", "TEACHER"),
    ("The doctor", "DOCTOR"),
    ("The student", "STUDENT"),
]

TRANSITIVE_PAIRS = [
    # (verb_base, verb_3sg, verb_past, verb_ing, [(obj_en, obj_gloss), ...])
    ("eat", "eats", "ate", "eating", [("an apple", "APPLE"), ("rice", "RICE"), ("bread", "BREAD"), ("lunch", "LUNCH"), ("dinner", "DINNER"), ("breakfast", "BREAKFAST"), ("ice cream", "ICE-CREAM")]),
    ("drink", "drinks", "drank", "drinking", [("water", "WATER"), ("tea", "TEA"), ("coffee", "COFFEE"), ("milk", "MILK"), ("juice", "JUICE")]),
    ("read", "reads", "read", "reading", [("a book", "BOOK"), ("the newspaper", "NEWSPAPER"), ("a letter", "LETTER"), ("a message", "MESSAGE")]),
    ("write", "writes", "wrote", "writing", [("a letter", "LETTER"), ("a book", "BOOK"), ("an email", "EMAIL"), ("homework", "HOMEWORK")]),
    ("watch", "watches", "watched", "watching", [("a movie", "MOVIE"), ("television", "TELEVISION"), ("cricket", "CRICKET"), ("the news", "NEWS")]),
    ("buy", "buys", "bought", "buying", [("vegetables", "VEGETABLE"), ("clothes", "CLOTH"), ("a ticket", "TICKET"), ("medicine", "MEDICINE"), ("a phone", "PHONE")]),
    ("cook", "cooks", "cooked", "cooking", [("food", "FOOD"), ("dinner", "DINNER"), ("rice", "RICE"), ("lunch", "LUNCH")]),
    ("clean", "cleans", "cleaned", "cleaning", [("the room", "ROOM"), ("the house", "HOUSE"), ("the table", "TABLE"), ("the car", "CAR")]),
    ("open", "opens", "opened", "opening", [("the door", "DOOR"), ("the window", "WINDOW"), ("the bag", "BAG"), ("the book", "BOOK")]),
    ("close", "closes", "closed", "closing", [("the door", "DOOR"), ("the window", "WINDOW"), ("the shop", "SHOP")]),
    ("learn", "learns", "learned", "learning", [("sign language", "SIGN LANGUAGE"), ("English", "ENGLISH"), ("Hindi", "HINDI"), ("music", "MUSIC")]),
    ("like", "likes", "liked", "liking", [("tea", "TEA"), ("coffee", "COFFEE"), ("music", "MUSIC"), ("cricket", "CRICKET"), ("mangoes", "MANGO")]),
    ("need", "needs", "needed", "needing", [("help", "HELP"), ("water", "WATER"), ("medicine", "MEDICINE"), ("money", "MONEY"), ("rest", "REST")]),
    ("use", "uses", "used", "using", [("a computer", "COMPUTER"), ("a mobile phone", "MOBILE PHONE"), ("the internet", "INTERNET")]),
    ("help", "helps", "helped", "helping", [("my friend", "MY FRIEND"), ("the child", "CHILD"), ("people", "PERSON"), ("me", "I")]),
]

PLACES = [
    ("school", "SCHOOL"),
    ("the market", "MARKET"),
    ("hospital", "HOSPITAL"),
    ("the office", "OFFICE"),
    ("home", "HOME"),
    ("Delhi", "DELHI"),
    ("Mumbai", "MUMBAI"),
    ("Bengaluru", "BENGALURU"),
    ("the train station", "TRAIN STATION"),
    ("the airport", "AIRPORT"),
    ("college", "COLLEGE"),
    ("the bank", "BANK"),
]

TIME_EXPRESSIONS = [
    ("today", "TODAY", "present"),
    ("now", "NOW", "present"),
    ("every day", "EVERYDAY", "present"),
    ("tomorrow", "TOMORROW", "future"),
    ("next week", "NEXT WEEK", "future"),
    ("next month", "NEXT MONTH", "future"),
    ("yesterday", "YESTERDAY", "past"),
    ("last night", "YESTERDAY NIGHT", "past"),
    ("last week", "PAST WEEK", "past"),
]

ADJECTIVES = [
    ("happy", "HAPPY"),
    ("sad", "SAD"),
    ("hungry", "HUNGRY"),
    ("thirsty", "THIRSTY"),
    ("tired", "TIRED"),
    ("busy", "BUSY"),
    ("ready", "READY"),
    ("sick", "SICK"),
    ("fine", "FINE"),
    ("late", "LATE"),
    ("early", "EARLY"),
    ("angry", "ANGRY"),
]

MODALS = [
    ("can", "CAN"),
    ("should", "SHOULD"),
    ("must", "MUST"),
]

SPATIAL_PAIRS = [
    ("inside", "INSIDE"),
    ("on", "ON"),
    ("under", "UNDER"),
    ("near", "NEAR"),
    ("behind", "BEHIND"),
]

LOCATABLE_OBJECTS = [
    ("The book", "BOOK"),
    ("The phone", "PHONE"),
    ("The key", "KEY"),
    ("The bag", "BAG"),
    ("The cat", "CAT"),
    ("The bottle", "BOTTLE"),
]

CONTAINERS = [
    ("the table", "TABLE"),
    ("the bag", "BAG"),
    ("the room", "ROOM"),
    ("the box", "BOX"),
    ("the chair", "CHAIR"),
    ("the house", "HOUSE"),
]


def _conjugate_be(subj_en: str, tense: str) -> str:
    s = subj_en.lower()
    if tense == "past":
        return "were" if s in {"you", "we", "they"} else "was"
    if tense == "future":
        return "will be"
    if s == "i":
        return "am"
    if s in {"you", "we", "they"}:
        return "are"
    return "is"


def _conjugate_do(subj_en: str, tense: str) -> str:
    if tense == "past":
        return "did"
    return "do" if subj_en.lower() in {"i", "you", "we", "they"} else "does"


def _conjugate_present(subj_en: str, base: str, v3sg: str) -> str:
    return base if subj_en.lower() in {"i", "you", "we", "they"} else v3sg


def _to_asr_variant(english: str, rng: random.Random) -> str:
    """Create a realistic speech-to-text variant (lowercase, no punctuation, optional contractions)."""
    s = english.lower()
    s = re.sub(r"[?.!,;:]", "", s)
    replacements = [
        ("i am ", "im "),
        ("you are ", "youre "),
        ("he is ", "hes "),
        ("she is ", "shes "),
        ("they are ", "theyre "),
        ("what is ", "whats "),
        ("where is ", "wheres "),
        ("do not ", "dont "),
        ("does not ", "doesnt "),
        ("did not ", "didnt "),
        ("can not ", "cant "),
        ("cannot ", "cant "),
        ("will not ", "wont "),
    ]
    if rng.random() < 0.65:
        for src, dst in replacements:
            if src in s:
                s = s.replace(src, dst)
    if rng.random() < 0.25:
        filler = rng.choice(["um ", "uh ", "actually "])
        s = filler + s
    return " ".join(s.split())


def load_gold_pairs(gold_path: str | Path) -> list[ParallelExample]:
    """Load hand-curated gold pairs from JSON."""
    path = Path(gold_path)
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    examples: list[ParallelExample] = []
    for idx, item in enumerate(raw):
        gloss = item["isl_gloss"]
        markers = re.findall(r"\[[A-Z]+\]", gloss)
        examples.append(
            ParallelExample(
                id=f"gold_{idx:04d}",
                english=item["english"],
                isl_gloss=gloss,
                category=item.get("category", "gold"),
                source_type="gold",
                non_manual_markers=markers,
                review_status=item.get("review_status", "approved"),
            )
        )
    return examples


def generate_synthetic_pairs(
    target_count: int = 2400,
    seed: int = 42,
    include_non_manual: bool = True,
    include_tense_markers: bool = True,
) -> list[ParallelExample]:
    """Generate diverse compositional English <-> ISL gloss pairs across grammar templates."""
    rng = random.Random(seed)
    candidates: list[ParallelExample] = []
    seen_en: set[str] = set()

    def add_pair(en: str, gloss_tokens: list[str], category: str) -> None:
        key = normalize_text(en, collapse_multiword=False).lower()
        if key in seen_en:
            return
        seen_en.add(key)
        gloss = " ".join(gloss_tokens)
        markers = [t for t in gloss_tokens if t.startswith("[") and t.endswith("]")]
        candidates.append(
            ParallelExample(
                id="",
                english=en,
                isl_gloss=gloss,
                category=category,
                source_type="synthetic",
                non_manual_markers=markers,
            )
        )

    # 1. Present / Continuous / Past / Future SVO -> SOV
    for subj_en, subj_gl in SUBJECTS_SINGULAR:
        for v_base, v_3sg, v_past, v_ing, objs in TRANSITIVE_PAIRS:
            for obj_en, obj_gl in objs:
                v_gl = v_base.upper()
                # Simple present
                v_pres = _conjugate_present(subj_en, v_base, v_3sg)
                add_pair(f"{subj_en} {v_pres} {obj_en}.", [subj_gl, obj_gl, v_gl], "sov_present")
                # Continuous
                be_pres = _conjugate_be(subj_en, "present")
                add_pair(f"{subj_en} {be_pres} {v_ing} {obj_en}.", [subj_gl, obj_gl, v_gl], "sov_continuous")
                # Past
                past_tok = [subj_gl, obj_gl, v_gl] + (["PAST"] if include_tense_markers else [])
                add_pair(f"{subj_en} {v_past} {obj_en}.", past_tok, "sov_past")
                # Future
                fut_tok = [subj_gl, obj_gl, v_gl] + (["FUTURE"] if include_tense_markers else [])
                add_pair(f"{subj_en} will {v_base} {obj_en}.", fut_tok, "sov_future")
                # Negation
                do_aux = _conjugate_do(subj_en, "present")
                neg_tok = [subj_gl, obj_gl, v_gl, "NOT"] + (["[NEG]"] if include_non_manual else [])
                add_pair(f"{subj_en} {do_aux} not {v_base} {obj_en}.", neg_tok, "negation")
                # Yes/No Question
                ynq_tok = [subj_gl, obj_gl, v_gl] + (["[YNQ]"] if include_non_manual else [])
                add_pair(f"{do_aux.capitalize()} {subj_en[0].lower() + subj_en[1:] if subj_en != 'I' else 'I'} {v_base} {obj_en}?", ynq_tok, "ynq")

    # 2. Time-Topic Fronting + Locatives
    for time_en, time_gl, tense in TIME_EXPRESSIONS:
        for subj_en, subj_gl in SUBJECTS_SINGULAR[:10]:
            for place_en, place_gl in PLACES:
                if tense == "present":
                    be_pres = _conjugate_be(subj_en, "present")
                    en = f"{subj_en} {be_pres} going to {place_en} {time_en}." if time_en != "every day" else f"{subj_en} {'go' if subj_en.lower() in {'i','you','we','they'} else 'goes'} to {place_en} {time_en}."
                elif tense == "future":
                    en = f"{subj_en} will go to {place_en} {time_en}."
                else:
                    en = f"{subj_en} went to {place_en} {time_en}."
                add_pair(en, [time_gl, subj_gl, place_gl, "GO"], "time_sov")

    # 3. WH-Questions
    for subj_en, subj_gl in SUBJECTS_SINGULAR[:8]:
        subj_q = subj_en if subj_en == "I" else subj_en[0].lower() + subj_en[1:]
        do_pres = _conjugate_do(subj_en, "present")
        be_pres = _conjugate_be(subj_en, "present")
        wh_tag = ["[WH]"] if include_non_manual else []

        for v_base, _, _, v_ing, _ in TRANSITIVE_PAIRS[:10]:
            if v_base in {"eat", "drink", "read", "write", "watch", "buy", "cook", "learn", "like", "need"}:
                add_pair(f"What {do_pres} {subj_q} {v_base}?", [subj_gl, v_base.upper(), "WHAT"] + wh_tag, "wh_question")
                add_pair(f"What {be_pres} {subj_q} {v_ing}?", [subj_gl, v_base.upper(), "WHAT"] + wh_tag, "wh_question")

        for place_verb in ["live", "work", "study", "go", "stay"]:
            add_pair(f"Where {do_pres} {subj_q} {place_verb}?", [subj_gl, place_verb.upper(), "WHERE"] + wh_tag, "wh_question")

        for adj_en, adj_gl in ADJECTIVES[:6]:
            add_pair(f"Why {be_pres} {subj_q} {adj_en}?", [subj_gl, adj_gl, "WHY"] + wh_tag, "wh_question")

        add_pair(f"When will {subj_q} arrive?", [subj_gl, "ARRIVE"] + (["FUTURE"] if include_tense_markers else []) + ["WHEN"] + wh_tag, "wh_question")

    for place_en, place_gl in PLACES:
        clean_place = place_en.replace("the ", "")
        add_pair(f"Where is {place_en}?", [clean_place.upper().replace(" ", " "), "WHERE"] + (["[WH]"] if include_non_manual else []), "wh_question")

    # 4. Modals & Infinitive complements
    for subj_en, subj_gl in SUBJECTS_SINGULAR[:8]:
        for modal_en, modal_gl in MODALS:
            for v_base, _, _, _, objs in TRANSITIVE_PAIRS[:8]:
                for obj_en, obj_gl in objs[:3]:
                    add_pair(f"{subj_en} {modal_en} {v_base} {obj_en}.", [subj_gl, obj_gl, v_base.upper(), modal_gl], "modal")
                    if modal_en == "can":
                        add_pair(
                            f"{subj_en} cannot {v_base} {obj_en}.",
                            [subj_gl, obj_gl, v_base.upper(), "CAN", "NOT"] + (["[NEG]"] if include_non_manual else []),
                            "modal_neg",
                        )

        for matrix_v in ["want", "need", "like"]:
            mv_en = _conjugate_present(subj_en, matrix_v, matrix_v + "s")
            for v_base, _, _, _, objs in TRANSITIVE_PAIRS[:6]:
                for obj_en, obj_gl in objs[:3]:
                    add_pair(
                        f"{subj_en} {mv_en} to {v_base} {obj_en}.",
                        [subj_gl, obj_gl, v_base.upper(), matrix_v.upper()],
                        "infinitive",
                    )

    # 5. Copula & Spatial relations
    for subj_en, subj_gl in SUBJECTS_SINGULAR:
        be_pres = _conjugate_be(subj_en, "present")
        for adj_en, adj_gl in ADJECTIVES:
            add_pair(f"{subj_en} {be_pres} {adj_en}.", [subj_gl, adj_gl], "copula")
            add_pair(f"{subj_en} {be_pres} very {adj_en}.", [subj_gl, "VERY", adj_gl], "copula")
            add_pair(
                f"{subj_en} {be_pres} not {adj_en}.",
                [subj_gl, adj_gl, "NOT"] + (["[NEG]"] if include_non_manual else []),
                "copula_neg",
            )

    for obj_en, obj_gl in LOCATABLE_OBJECTS:
        for prep_en, prep_gl in SPATIAL_PAIRS:
            for cont_en, cont_gl in CONTAINERS:
                add_pair(f"{obj_en} is {prep_en} {cont_en}.", [obj_gl, cont_gl, prep_gl], "spatial")

    # 6. Imperatives
    imp_tag = ["[IMP]"] if include_non_manual else []
    for v_base, _, _, _, objs in TRANSITIVE_PAIRS[:10]:
        for obj_en, obj_gl in objs[:3]:
            add_pair(f"Please {v_base} {obj_en}.", ["PLEASE", obj_gl, v_base.upper()] + imp_tag, "imperative")

    # Shuffle deterministically and sample up to target_count while balancing categories
    rng.shuffle(candidates)
    by_cat: dict[str, list[ParallelExample]] = {}
    for ex in candidates:
        by_cat.setdefault(ex.category, []).append(ex)

    selected: list[ParallelExample] = []
    # Round-robin across categories for balanced distribution
    while len(selected) < target_count and any(by_cat.values()):
        for cat in sorted(by_cat.keys()):
            bucket = by_cat[cat]
            if bucket and len(selected) < target_count:
                selected.append(bucket.pop())

    for idx, ex in enumerate(selected):
        ex.id = f"syn_{idx:05d}"

    return selected


def build_parallel_dataset(config: DatasetConfig, gold_path: str | Path | None = None) -> dict[str, list[ParallelExample]]:
    """Create stratified train/val/test parallel datasets and write them to JSONL."""
    rng = random.Random(config.seed)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gold_file = Path(gold_path) if gold_path else out_dir / "seed_gold_pairs.json"
    gold_examples = load_gold_pairs(gold_file)

    synthetic_needed = max(0, config.target_size - len(gold_examples))
    synthetic_examples = generate_synthetic_pairs(
        target_count=synthetic_needed,
        seed=config.seed,
        include_non_manual=config.grammar.include_non_manual_markers,
        include_tense_markers=config.grammar.include_tense_markers,
    )

    all_examples = gold_examples + synthetic_examples

    # Deduplicate against gold pairs by normalized English
    seen: set[str] = set()
    deduped: list[ParallelExample] = []
    for ex in all_examples:
        k = normalize_text(ex.english, collapse_multiword=False).lower()
        if k not in seen:
            seen.add(k)
            deduped.append(ex)

    # Stratified split by category so every split contains all grammar types
    by_cat: dict[str, list[ParallelExample]] = {}
    for ex in deduped:
        by_cat.setdefault(ex.category, []).append(ex)

    train: list[ParallelExample] = []
    val: list[ParallelExample] = []
    test: list[ParallelExample] = []

    for cat, items in sorted(by_cat.items()):
        rng.shuffle(items)
        n = len(items)
        n_val = max(1, int(round(n * config.val_ratio))) if n >= 5 else 0
        n_test = max(1, int(round(n * config.test_ratio))) if n >= 5 else 0
        n_train = n - n_val - n_test
        if n_train < 1 and n >= 1:
            n_train = 1
            n_val = max(0, (n - 1) // 2)
            n_test = n - n_train - n_val

        train.extend(items[:n_train])
        val.extend(items[n_train : n_train + n_val])
        test.extend(items[n_train + n_val :])

    # Add ASR noisy variants to the training split only (prevents data leakage into val/test)
    if config.include_asr_variants:
        asr_extras: list[ParallelExample] = []
        for idx, ex in enumerate(train):
            if rng.random() < 0.35:
                noisy_en = _to_asr_variant(ex.english, rng)
                if noisy_en != ex.english.lower():
                    asr_extras.append(
                        ParallelExample(
                            id=f"asr_{idx:05d}",
                            english=noisy_en,
                            isl_gloss=ex.isl_gloss,
                            category=ex.category,
                            source_type="asr_variant",
                            non_manual_markers=ex.non_manual_markers,
                        )
                    )
        train.extend(asr_extras)

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)

    splits = {"train": train, "val": val, "test": test}
    for split_name, rows in splits.items():
        path = out_dir / f"{split_name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")

    return splits


def bootstrap_from_sentences(sentences: list[str], engine: ISLGrammarEngine | None = None) -> list[dict[str, object]]:
    """Bootstrap silver ISL gloss labels from raw English sentences using ISLGrammarEngine."""
    grammar = engine or ISLGrammarEngine()
    records: list[dict[str, object]] = []
    for idx, sent in enumerate(sentences):
        res = grammar.translate(sent)
        records.append(
            {
                "id": f"boot_{idx:05d}",
                "english": sent.strip(),
                "isl_gloss": res.gloss_text,
                "non_manual_markers": res.non_manual_markers,
                "rule_trace": res.rule_trace,
                "backend": res.backend,
            }
        )
    return records
