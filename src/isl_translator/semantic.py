"""Intermediate Semantic Representation (ISR) for English -> ISL translation.

Extracts lexical understanding (idioms, phrasal verbs, polysemy, synonyms, antonyms,
numeric normalization) and structured event frames (who did what, to whom, when,
voice, modality, aspect, completion, duration, repetition, embedded clauses, and
inter-clause relationships) before generating ISL grammar.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re

from isl_translator.config import GrammarConfig
from isl_translator.lexical_analysis import LexicalAnalysis, analyze_lexical
from isl_translator.lexicon import (
    ARTICLES,
    AUXILIARIES,
    COMPOUND_GLOSS_MAP,
    COPULAS,
    DROPPED_PREPOSITIONS,
    GREETINGS_AND_POLITE,
    IRREGULAR_VERBS,
    MODALS_GLOSS,
    NEGATION_WORDS,
    PRONOUN_GLOSS,
    SPATIAL_PREPOSITIONS,
    TIME_WORDS,
    WH_GLOSS,
    lemmatize_word,
)
from isl_translator.normalization import normalize_with_report
from isl_translator.parser import ParsedSentence, ParsedToken, get_parser

HABITUAL_WORDS = {"always", "often", "usually", "sometimes", "daily", "everyday", "repeatedly"}
PREPOSITIONAL_OBJECT_VERBS = {"wait", "look", "ask", "listen", "care", "search"}
MATRIX_COGNITION_VERBS = {"know", "tell", "ask", "wonder", "remember", "forget", "explain", "say", "realize"}
SOFT_NEGATIONS = {"hardly", "barely", "scarcely"}


@dataclass
class EventFrame:
    """Semantic representation of a single clause/event."""

    raw_clause: str
    subject: list[str] = field(default_factory=list)
    action: list[str] = field(default_factory=list)
    object: list[str] = field(default_factory=list)
    indirect_object: list[str] = field(default_factory=list)
    location: list[str] = field(default_factory=list)
    time: list[str] = field(default_factory=list)
    adverbs: list[str] = field(default_factory=list)
    greetings: list[str] = field(default_factory=list)
    modal: list[str] = field(default_factory=list)
    negation: list[str] = field(default_factory=list)
    wh_element: list[str] = field(default_factory=list)

    tense: str = "present"  # "past" | "present" | "future"
    aspect: str = "simple"  # "simple" | "progressive" | "perfect" | "perfect_progressive"
    voice: str = "active"  # "active" | "passive"
    agent_known: bool = True
    completion: bool = False
    ongoing: bool = False
    duration: str | None = None
    repetition: bool = False
    modal_intention: str | None = None
    is_copula: bool = False
    is_negative: bool = False
    is_imperative: bool = False
    has_already: bool = False
    question_type: str | None = None  # "wh" | "ynq" | None


@dataclass
class SemanticRepresentation:
    """Full sentence-level semantic representation across one or two linked events."""

    source_text: str
    normalized_text: str
    sentence_type: str  # "declarative" | "wh_question" | "yn_question" | "imperative" | "conditional"
    main_event: EventFrame
    secondary_event: EventFrame | None = None
    connector: str | None = None
    temporal_relation: str | None = None
    deadline_phrase: list[str] = field(default_factory=list)
    since_phrase: list[str] = field(default_factory=list)
    non_manual_markers: list[str] = field(default_factory=list)
    lexical: LexicalAnalysis | None = None
    backend: str = "rule"
    diagnostics: list[str] = field(default_factory=list)

    def to_feature_summary(self) -> str:
        """Return a compact, human-readable semantic feature summary string."""
        me = self.main_event
        parts = [
            f"sentence_type={self.sentence_type}",
            f"tense={me.tense}",
            f"aspect={me.aspect}",
            f"completion={me.completion}",
            f"ongoing={me.ongoing}",
        ]
        if me.voice == "passive":
            parts.append(f"voice=passive(agent_known={me.agent_known})")
        if me.modal_intention:
            parts.append(f"modality={me.modal_intention}")
        if me.duration:
            parts.append(f"duration={me.duration}")
        if me.repetition:
            parts.append("repetition=True")
        if self.temporal_relation:
            parts.append(f"relation={self.temporal_relation}")
        if self.secondary_event is not None:
            parts.append("events=2")
        if self.lexical and self.lexical.domain != "GENERAL":
            parts.append(f"domain={self.lexical.domain}")
        return ", ".join(parts)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def token_to_gloss(
    tok: ParsedToken,
    config: GrammarConfig,
    polysemy_overrides: dict[str, str] | None = None,
) -> list[str]:
    """Map a parsed English token to canonical ISL gloss token(s)."""
    lw = tok.text.lower()
    if polysemy_overrides and lw in polysemy_overrides:
        g = polysemy_overrides[lw]
        return [g if config.uppercase_gloss else g.lower()]

    if lw in COMPOUND_GLOSS_MAP:
        parts = COMPOUND_GLOSS_MAP[lw].split()
        return parts if config.uppercase_gloss else [p.lower() for p in parts]

    if lw in WH_GLOSS:
        parts = list(WH_GLOSS[lw])
        return parts if config.uppercase_gloss else [p.lower() for p in parts]

    if lw in PRONOUN_GLOSS:
        g = PRONOUN_GLOSS[lw]
        return [g if config.uppercase_gloss else g.lower()]

    if lw in GREETINGS_AND_POLITE:
        if lw == "please" and not config.keep_polite_markers:
            return []
        g = GREETINGS_AND_POLITE[lw]
        return [g if config.uppercase_gloss else g.lower()]

    if lw in MODALS_GLOSS:
        g = MODALS_GLOSS[lw]
        return [g if config.uppercase_gloss else g.lower()]

    if lw in SPATIAL_PREPOSITIONS:
        if not config.keep_spatial_prepositions:
            return []
        g = SPATIAL_PREPOSITIONS[lw]
        return [g if config.uppercase_gloss else g.lower()]

    if lw in NEGATION_WORDS:
        g = "NEVER" if lw == "never" else ("NOTHING" if lw == "nothing" else ("NOBODY" if lw == "nobody" else "NOT"))
        return [g if config.uppercase_gloss else g.lower()]

    if lw in SOFT_NEGATIONS:
        return ["ALMOST", "NOT"] if config.uppercase_gloss else ["almost", "not"]

    base = tok.lemma if tok.lemma else lw
    base = base.replace("_", "-")
    return [base.upper() if config.uppercase_gloss else base.lower()]


def should_drop_token(tok: ParsedToken, parsed: ParsedSentence, config: GrammarConfig) -> bool:
    """Return True if a syntactic function word is omitted in ISL."""
    lw = tok.text.lower()
    if lw in ARTICLES:
        return True
    if lw == "to" and tok.pos == "PART":
        return True
    if lw == "been" and tok.pos == "AUX":
        return True
    if lw in DROPPED_PREPOSITIONS and tok.dep in {"prep", "aux"}:
        return True
    if lw in AUXILIARIES or lw in COPULAS:
        if tok.lemma == "have" and tok.dep == "ROOT":
            return False
        if tok.lemma == "do" and tok.dep == "ROOT" and any(t.dep in {"dobj", "wh"} for t in parsed.tokens):
            return False
        return True
    if lw in {"in", "on", "at"} and tok.dep == "prep":
        if not config.keep_spatial_prepositions or lw == "at":
            return True
        next_idx = tok.idx + 1
        if next_idx < len(parsed.tokens):
            nxt = parsed.tokens[next_idx]
            if nxt.text.lower() in TIME_WORDS or nxt.pos == "PROPN":
                return True
    return False


class SemanticAnalyzer:
    """Extracts lexical analysis, EventFrames, and inter-clause SemanticRepresentation."""

    def __init__(self, config: GrammarConfig | None = None) -> None:
        self.config = config or GrammarConfig()
        self.parser = get_parser(
            use_spacy_if_available=self.config.use_spacy_if_available,
            spacy_model=self.config.spacy_model,
        )

    def analyze(self, sentence: str) -> SemanticRepresentation:
        # 1. Lexical analysis first (idioms, phrasal verbs, polysemy, numbers)
        lexical = analyze_lexical(sentence)
        normalized, norm_notes = normalize_with_report(lexical.rewritten_text, collapse_multiword=True)
        diagnostics = list(norm_notes)

        if lexical.idioms:
            diagnostics.append("idiom_detected: mapped to intended meaning")
        if lexical.phrasal_verbs:
            diagnostics.append("phrasal_verb_resolved: " + ", ".join(p["phrase"] for p in lexical.phrasal_verbs))
        if lexical.ambiguous_words:
            diagnostics.append(
                "polysemy_disambiguated: "
                + ", ".join(f"{a['word']}->{a['selected_meaning']}" for a in lexical.ambiguous_words)
            )

        polysemy_overrides = {
            str(item["word"]): str(item["gloss_override"]) for item in lexical.ambiguous_words
        }

        if not normalized:
            empty = EventFrame(raw_clause="")
            return SemanticRepresentation(
                source_text=sentence,
                normalized_text="",
                sentence_type="declarative",
                main_event=empty,
                lexical=lexical,
                diagnostics=diagnostics,
            )

        # 2. Preprocess advanced negation ("no longer", "fail/failed to") and comparatives
        working = normalized
        working, adv_neg_notes = self._rewrite_advanced_negation(working)
        diagnostics.extend(adv_neg_notes)

        # 3. Check for fronted deadline ("By next year, ...")
        deadline_phrase: list[str] = []
        since_phrase: list[str] = []

        by_match = re.match(
            r"^by\s+([^,]+?)(?:,\s*|\s+)(i|you|he|she|we|they|my|your|the|this|that)\b(.*)$",
            working,
            flags=re.IGNORECASE,
        )
        if by_match:
            raw_deadline = by_match.group(1).strip()
            deadline_phrase = self._phrase_to_gloss(raw_deadline, polysemy_overrides)
            working = f"{by_match.group(2)}{by_match.group(3)}".strip()

        # Check trailing "since <time_anchor>"
        since_match = re.search(r"\bsince\s+([A-Za-z0-9_]+(?:\s+[A-Za-z0-9_]+)?)[?.!]*$", working, flags=re.IGNORECASE)
        since_is_clause = False
        if since_match:
            anchor = since_match.group(1).strip()
            anchor_words = anchor.lower().split()
            if len(anchor_words) <= 2 and (anchor_words[0] in TIME_WORDS or anchor_words[-1] in TIME_WORDS or anchor_words[0].isdigit()):
                since_phrase = self._phrase_to_gloss(anchor, polysemy_overrides)
                punct = "?" if working.strip().endswith("?") else ""
                working = re.sub(
                    r"\bsince\s+[A-Za-z0-9_]+(?:\s+[A-Za-z0-9_]+)?[?.!]*$",
                    punct,
                    working,
                    flags=re.IGNORECASE,
                ).strip()
            else:
                since_is_clause = True

        # 4. Check embedded WH questions ("I do not know where he lives", "Do you know when ...")
        embedded = self._detect_embedded_question(working, polysemy_overrides)
        if embedded is not None:
            main_event, sec_event, sent_type, backend = embedded
            non_manual = self._collect_markers(sent_type, main_event, sec_event)
            return SemanticRepresentation(
                source_text=sentence,
                normalized_text=normalized,
                sentence_type=sent_type,
                main_event=main_event,
                secondary_event=sec_event,
                connector=None,
                temporal_relation="embedded_question",
                non_manual_markers=non_manual,
                lexical=lexical,
                backend=backend,
                diagnostics=diagnostics,
            )

        # 5. Segment temporal/logical clauses
        split = self._segment_clauses(working, allow_since_clause=since_is_clause)
        if split is not None:
            main_text, sec_text, connector, rel_name, sent_type_override = split
            main_event = self._extract_event(main_text, polysemy_overrides, lexical)
            sec_event = self._extract_event(sec_text, polysemy_overrides, lexical)
            backend = self.parser.parse(main_text).backend
        else:
            main_event = self._extract_event(working, polysemy_overrides, lexical)
            sec_event = None
            connector = None
            rel_name = None
            sent_type_override = None
            backend = self.parser.parse(working).backend

        if deadline_phrase:
            rel_name = rel_name or "future_completion_by_deadline"
            connector = connector or "by"
        if since_phrase:
            rel_name = rel_name or "ongoing_since_anchor"
            connector = connector or "since"
            main_event.duration = "since_" + "_".join(t.lower() for t in since_phrase)

        if sent_type_override:
            sentence_type = sent_type_override
        elif main_event.question_type == "wh":
            sentence_type = "wh_question"
        elif main_event.question_type == "ynq":
            sentence_type = "yn_question"
        elif main_event.is_imperative:
            sentence_type = "imperative"
        else:
            sentence_type = "declarative"

        non_manual = self._collect_markers(sentence_type, main_event, sec_event)

        return SemanticRepresentation(
            source_text=sentence,
            normalized_text=normalized,
            sentence_type=sentence_type,
            main_event=main_event,
            secondary_event=sec_event,
            connector=connector,
            temporal_relation=rel_name,
            deadline_phrase=deadline_phrase,
            since_phrase=since_phrase,
            non_manual_markers=non_manual,
            lexical=lexical,
            backend=backend,
            diagnostics=diagnostics,
        )

    @staticmethod
    def _collect_markers(sentence_type: str, main_event: EventFrame, sec_event: EventFrame | None) -> list[str]:
        non_manual: list[str] = []
        if sentence_type == "wh_question":
            non_manual.append("[WH]")
        elif sentence_type == "yn_question":
            non_manual.append("[YNQ]")
        if main_event.is_negative or (sec_event and sec_event.is_negative):
            non_manual.append("[NEG]")
        if sentence_type == "imperative":
            non_manual.append("[IMP]")
        if sentence_type == "conditional":
            non_manual.append("[COND]")
        return non_manual

    @staticmethod
    def _rewrite_advanced_negation(text: str) -> tuple[str, list[str]]:
        notes: list[str] = []
        s = text
        if re.search(r"\bno longer\b", s, flags=re.IGNORECASE):
            s = re.sub(r"\bno longer\b", "not anymore", s, flags=re.IGNORECASE)
            notes.append("advanced_negation: 'no longer' -> NOT ANYMORE")
        if re.search(r"\b(fail|fails|failed) to\b", s, flags=re.IGNORECASE):
            s = re.sub(r"\b(failed) to\b", "did not", s, flags=re.IGNORECASE)
            s = re.sub(r"\b(fail|fails) to\b", "do not", s, flags=re.IGNORECASE)
            notes.append("advanced_negation: 'fail to' -> negated action")
        return s, notes

    def _detect_embedded_question(
        self,
        text: str,
        polysemy_overrides: dict[str, str],
    ) -> tuple[EventFrame, EventFrame, str, str] | None:
        pat = r"^(.+?)\b(what|where|when|why|who|how)\b\s+(.+)$"
        m = re.match(pat, text, flags=re.IGNORECASE)
        if not m:
            return None
        matrix = m.group(1).strip(" ,")
        wh_word = m.group(2).lower()
        embedded_body = m.group(3).strip()

        matrix_words = [w.lower() for w in re.findall(r"[a-z]+", matrix)]
        if not matrix_words:
            return None
        if not any(lemmatize_word(w, "VERB") in MATRIX_COGNITION_VERBS for w in matrix_words):
            return None

        # Only treat as embedded when matrix has at least a subject+verb or imperative verb
        main_event = self._extract_event(matrix, polysemy_overrides)
        sec_event = self._extract_event(f"{embedded_body} {wh_word}".strip(), polysemy_overrides)
        sec_event.wh_element = [wh_word.upper() if self.config.uppercase_gloss else wh_word]

        if main_event.question_type == "ynq":
            sent_type = "yn_question"
        elif main_event.is_imperative:
            sent_type = "imperative"
        else:
            sent_type = "declarative"

        backend = self.parser.parse(matrix).backend
        return main_event, sec_event, sent_type, backend

    def _phrase_to_gloss(self, phrase: str, polysemy_overrides: dict[str, str] | None = None) -> list[str]:
        parsed = self.parser.parse(phrase)
        out: list[str] = []
        for tok in parsed.tokens:
            if tok.text.lower() in ARTICLES:
                continue
            out.extend(token_to_gloss(tok, self.config, polysemy_overrides))
        return out

    def _segment_clauses(self, text: str, allow_since_clause: bool = True) -> tuple[str, str, str, str, str | None] | None:
        """Detect two-clause temporal, causal, contrast, or conditional structures."""
        lead = re.match(
            r"^(before|after|when|while|if|unless|although|though|because)\s+([^,]+),\s*(.+)$",
            text,
            flags=re.IGNORECASE,
        )
        if lead:
            conn = lead.group(1).lower()
            sub_clause = lead.group(2).strip()
            main_clause = lead.group(3).strip()
            if len(sub_clause.split()) >= 2 and len(main_clause.split()) >= 2:
                rel_map = {
                    "before": ("main_event_before_secondary_event", None),
                    "after": ("main_event_after_secondary_event", None),
                    "when": ("concurrent_or_triggered", None),
                    "while": ("simultaneous", None),
                    "if": ("condition_result", "conditional"),
                    "unless": ("negative_condition_result", "conditional"),
                    "although": ("concession", None),
                    "though": ("concession", None),
                    "because": ("cause_effect", None),
                }
                rel_name, st_override = rel_map[conn]
                return main_clause, sub_clause, conn, rel_name, st_override

        pattern = r"\b(before|after|until|till|while|when|because|but|although" + (r"|since" if allow_since_clause else "") + r")\b"
        parts = re.split(pattern, text, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 3:
            left = parts[0].strip(" ,.")
            conn = parts[1].lower()
            right = parts[2].strip(" ,.")
            if len(left.split()) >= 2 and len(right.split()) >= 2:
                rel_map = {
                    "before": ("main_event_before_secondary_event", None),
                    "after": ("main_event_after_secondary_event", None),
                    "until": ("until_boundary", None),
                    "till": ("until_boundary", None),
                    "since": ("ongoing_since_event", None),
                    "while": ("simultaneous", None),
                    "when": ("concurrent_or_triggered", None),
                    "because": ("cause_effect", None),
                    "but": ("contrast", None),
                    "although": ("concession", None),
                }
                rel_name, st_override = rel_map[conn]
                return left, right, conn, rel_name, st_override
        return None

    def _try_extract_passive(
        self,
        clause_text: str,
        polysemy_overrides: dict[str, str] | None = None,
    ) -> EventFrame | None:
        """Detect English passive voice ('X was/were/is/are/been V-ed [by Y]') and extract Agent/Patient."""
        m = re.match(
            r"^(.+?)\s+\b(was|were|is|are|has been|have been|had been|will be)\s+([a-z_]+?)(?:\s+by\s+(.+?))?[?.!]*$",
            clause_text.strip(),
            flags=re.IGNORECASE,
        )
        if not m:
            return None

        patient_txt = m.group(1).strip()
        be_aux = m.group(2).lower()
        participle = m.group(3).lower()
        agent_txt = m.group(4).strip() if m.group(4) else None

        # Ensure the participle is actually a past-participle verb, not an adjective ("was happy")
        lemma = lemmatize_word(participle, "VERB")
        is_participle = participle in IRREGULAR_VERBS or participle.endswith(("ed", "en"))
        if not is_participle or participle in {"tired", "happy", "hungry", "bored", "excited", "married", "worried"}:
            return None

        tense = "future" if "will" in be_aux else ("present" if be_aux in {"is", "are", "has been", "have been"} else "past")
        aspect = "perfect" if "been" in be_aux else "simple"

        patient_gloss = self._phrase_to_gloss(patient_txt, polysemy_overrides)
        agent_gloss = self._phrase_to_gloss(agent_txt, polysemy_overrides) if agent_txt else []
        action_gloss = [lemma.upper() if self.config.uppercase_gloss else lemma]

        return EventFrame(
            raw_clause=clause_text,
            subject=agent_gloss,
            action=action_gloss,
            object=patient_gloss,
            tense=tense,
            aspect=aspect,
            voice="passive",
            agent_known=bool(agent_gloss),
            completion=(tense == "past" or aspect == "perfect"),
            ongoing=False,
        )

    def _extract_event(
        self,
        clause_text: str,
        polysemy_overrides: dict[str, str] | None = None,
        lexical: LexicalAnalysis | None = None,
    ) -> EventFrame:
        passive = self._try_extract_passive(clause_text, polysemy_overrides)
        if passive is not None:
            return passive

        parsed = self.parser.parse(clause_text)
        tokens = parsed.tokens
        lower_words = [t.text.lower() for t in tokens]

        root_idx = next((t.idx for t in tokens if t.dep == "ROOT"), -1)
        root_tok = tokens[root_idx] if root_idx >= 0 else None
        is_copula = bool(root_tok and root_tok.lemma == "be")

        raw_aspect = parsed.aspect
        if raw_aspect == "continuous":
            aspect = "progressive"
        elif raw_aspect in {"perfect", "perfect_progressive"}:
            aspect = raw_aspect
        else:
            aspect = "simple"

        has_already = "already" in lower_words
        has_soft_neg = any(w in SOFT_NEGATIONS for w in lower_words)
        repetition = any(w in HABITUAL_WORDS for w in lower_words)
        ongoing = aspect in {"progressive", "perfect_progressive"}
        completion = (aspect == "perfect") or has_already or (parsed.tense == "past" and aspect == "simple" and not is_copula)

        has_infinitive_comp = any(
            t.text.lower() == "to" and t.pos == "PART" and t.idx + 1 < len(tokens) and tokens[t.idx + 1].pos == "VERB"
            for t in tokens
        )

        modal_intention = None
        if lexical and lexical.modal_intentions:
            modal_intention = lexical.modal_intentions[0]["intention"]

        event = EventFrame(
            raw_clause=clause_text,
            tense=parsed.tense,
            aspect=aspect,
            completion=completion,
            ongoing=ongoing,
            repetition=repetition,
            modal_intention=modal_intention,
            is_copula=is_copula,
            is_negative=parsed.is_negative or has_soft_neg,
            is_imperative=parsed.is_imperative,
            has_already=has_already,
            question_type=parsed.question_type,
        )

        i = 0
        while i < len(tokens):
            tok = tokens[i]
            lw = tok.text.lower()

            if lw == "for" and tok.dep == "prep" and root_tok and root_tok.lemma in PREPOSITIONAL_OBJECT_VERBS:
                j = i + 1
                while j < len(tokens) and tokens[j].dep in {"det", "amod", "poss", "pobj"}:
                    if not should_drop_token(tokens[j], parsed, self.config):
                        event.object.extend(token_to_gloss(tokens[j], self.config, polysemy_overrides))
                    j += 1
                i = j
                continue

            if should_drop_token(tok, parsed, self.config):
                i += 1
                continue

            glosses = token_to_gloss(tok, self.config, polysemy_overrides)
            if not glosses:
                i += 1
                continue

            if lw == "already":
                i += 1
                continue

            if lw in SOFT_NEGATIONS:
                event.negation.extend(glosses)
                i += 1
                continue

            if tok.dep == "intj" or lw in GREETINGS_AND_POLITE:
                event.greetings.extend(glosses)
            elif tok.dep == "tmod":
                event.time.extend(glosses)
            elif tok.dep == "wh" or lw in WH_GLOSS:
                event.wh_element.extend(glosses)
            elif tok.dep == "neg" or lw in NEGATION_WORDS:
                event.negation.extend(glosses)
            elif lw in MODALS_GLOSS:
                event.modal.extend(glosses)
            elif tok.dep in {"nsubj", "nsubjpass", "compound"} and tok.idx < (root_idx if root_idx >= 0 else len(tokens)):
                event.subject.extend(glosses)
            elif tok.dep == "poss":
                if root_idx >= 0 and tok.idx < root_idx:
                    event.subject.extend(glosses)
                elif parsed.question_type == "wh" and is_copula:
                    event.subject.extend(glosses)
                else:
                    event.object.extend(glosses)
            elif tok.dep == "amod":
                target = event.object
                for j in range(i + 1, len(tokens)):
                    nxt = tokens[j]
                    if nxt.dep in {"nsubj", "compound"}:
                        target = event.subject
                        break
                    if nxt.dep == "pobj":
                        target = event.location
                        break
                    if nxt.dep in {"dobj", "attr"}:
                        target = event.object
                        break
                if self.config.adjectives_after_noun and i + 1 < len(tokens) and tokens[i + 1].pos in {"NOUN", "PROPN"}:
                    target.extend(token_to_gloss(tokens[i + 1], self.config, polysemy_overrides))
                    target.extend(glosses)
                    i += 2
                    continue
                target.extend(glosses)
            elif tok.dep == "prep" and lw in SPATIAL_PREPOSITIONS:
                pobj_tokens: list[str] = []
                j = i + 1
                while j < len(tokens) and tokens[j].dep in {"det", "amod", "poss", "pobj"}:
                    if not should_drop_token(tokens[j], parsed, self.config):
                        pobj_tokens.extend(token_to_gloss(tokens[j], self.config, polysemy_overrides))
                    j += 1
                if pobj_tokens:
                    event.location.extend(pobj_tokens)
                    event.location.extend(glosses)
                    i = j
                    continue
                event.location.extend(glosses)
            elif tok.dep in {"prep", "pobj"}:
                event.location.extend(glosses)
            elif tok.dep in {"dobj", "attr", "acomp", "oprd"}:
                event.object.extend(glosses)
            elif tok.dep == "iobj":
                event.indirect_object.extend(glosses)
            elif tok.dep == "advmod":
                if tok.pos == "ADJ":
                    event.object.extend(glosses)
                elif lw in {"very", "really", "too", "so", "quite"} and i + 1 < len(tokens) and tokens[i + 1].pos == "ADJ":
                    event.object.extend(glosses)
                else:
                    event.adverbs.extend(glosses)
            elif tok.dep in {"ROOT", "xcomp"} or tok.pos == "VERB":
                if has_infinitive_comp and tok.idx < root_idx:
                    event.action.extend(glosses)
                elif has_infinitive_comp:
                    event.action = glosses + event.action
                else:
                    event.action.extend(glosses)
            else:
                if root_idx >= 0 and tok.idx < root_idx:
                    event.subject.extend(glosses)
                else:
                    event.object.extend(glosses)

            i += 1

        return event
