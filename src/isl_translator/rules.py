"""Semantic-driven English to Indian Sign Language (ISL) grammar generator."""

from __future__ import annotations

from dataclasses import dataclass, field

from isl_translator.config import GrammarConfig
from isl_translator.normalization import split_sentences
from isl_translator.semantic import EventFrame, SemanticAnalyzer, SemanticRepresentation


@dataclass
class GlossResult:
    """Structured output of an English -> ISL grammar translation."""

    source_text: str
    normalized_text: str
    gloss_tokens: list[str]
    gloss_text: str
    non_manual_markers: list[str] = field(default_factory=list)
    rule_trace: list[str] = field(default_factory=list)
    expected_features: str = ""
    actual_issues: list[str] = field(default_factory=list)
    semantic: SemanticRepresentation | None = None
    backend: str = "rule"
    confidence: float = 1.0

    def to_avatar_payload(self) -> dict[str, object]:
        """Return structured avatar-ready output (Section 22 specification)."""
        sent_type = self.semantic.sentence_type.upper() if self.semantic else "DECLARATIVE"
        spatial_refs: list[dict[str, str]] = []
        if self.semantic and self.semantic.main_event.location:
            spatial_refs.append({"location_tokens": " ".join(self.semantic.main_event.location)})
        clean_gloss = [t for t in self.gloss_tokens if not (t.startswith("[") and t.endswith("]"))]
        return {
            "gloss": clean_gloss,
            "non_manual_features": list(self.non_manual_markers),
            "spatial_references": spatial_refs,
            "movement_annotations": [],
            "timing": [],
            "sentence_type": sent_type,
        }


class ISLGrammarEngine:
    """Generates ISL gloss sequences from intermediate SemanticRepresentation frames."""

    def __init__(self, config: GrammarConfig | None = None) -> None:
        self.config = config or GrammarConfig()
        self.analyzer = SemanticAnalyzer(self.config)
        # Expose parser attribute for inspection/compatibility
        self.parser = self.analyzer.parser

    def translate_sentence(self, sentence: str) -> GlossResult:
        sem = self.analyzer.analyze(sentence)
        if not sem.normalized_text:
            return GlossResult(
                source_text=sentence,
                normalized_text="",
                gloss_tokens=[],
                gloss_text="",
                expected_features="",
                actual_issues=[],
                semantic=sem,
                backend="rule",
            )

        tokens, trace = self._realize_semantics(sem)
        issues = list(sem.diagnostics)
        # Flag known English surface ambiguities (e.g., present vs past "read")
        if any(w.lower() == "read" for w in sem.normalized_text.split()) and sem.main_event.tense == "present":
            issues.append("ambiguous_tense: 'read' could be present or past without context")

        return GlossResult(
            source_text=sentence,
            normalized_text=sem.normalized_text,
            gloss_tokens=tokens,
            gloss_text=" ".join(tokens),
            non_manual_markers=list(sem.non_manual_markers),
            rule_trace=trace,
            expected_features=sem.to_feature_summary(),
            actual_issues=issues,
            semantic=sem,
            backend=sem.backend,
        )

    def translate(self, text: str) -> GlossResult:
        """Translate one or more English sentences into ISL gloss sequence."""
        sentences = split_sentences(text)
        if not sentences:
            return GlossResult(
                source_text=text,
                normalized_text="",
                gloss_tokens=[],
                gloss_text="",
            )
        if len(sentences) == 1:
            return self.translate_sentence(sentences[0])

        combined_tokens: list[str] = []
        combined_markers: list[str] = []
        combined_trace: list[str] = []
        combined_features: list[str] = []
        combined_issues: list[str] = []
        norm_parts: list[str] = []
        backend = "rule"
        last_sem: SemanticRepresentation | None = None

        for i, sent in enumerate(sentences):
            res = self.translate_sentence(sent)
            if i > 0 and combined_tokens:
                combined_tokens.append("|")
            combined_tokens.extend(res.gloss_tokens)
            norm_parts.append(res.normalized_text)
            backend = res.backend
            last_sem = res.semantic
            if res.expected_features:
                combined_features.append(f"[S{i + 1}: {res.expected_features}]")
            combined_issues.extend(res.actual_issues)
            for m in res.non_manual_markers:
                if m not in combined_markers:
                    combined_markers.append(m)
            combined_trace.extend(res.rule_trace)

        return GlossResult(
            source_text=text,
            normalized_text=" ".join(norm_parts),
            gloss_tokens=combined_tokens,
            gloss_text=" ".join(combined_tokens),
            non_manual_markers=combined_markers,
            rule_trace=combined_trace,
            expected_features=" ; ".join(combined_features),
            actual_issues=combined_issues,
            semantic=last_sem,
            backend=backend,
        )

    def _realize_semantics(self, sem: SemanticRepresentation) -> tuple[list[str], list[str]]:
        trace: list[str] = [f"semantic_type:{sem.sentence_type}"]
        ordered: list[str] = []
        upper = self.config.uppercase_gloss

        def tok(word: str) -> str:
            return word.upper() if upper else word.lower()

        if sem.deadline_phrase:
            ordered.append(tok("BY"))
            ordered.extend(sem.deadline_phrase)
            trace.append("front_deadline")

        if sem.since_phrase:
            ordered.append(tok("SINCE"))
            ordered.extend(sem.since_phrase)
            trace.append("front_since_anchor")

        if sem.secondary_event is None:
            ev_tokens, ev_trace = self._realize_event(
                sem.main_event,
                has_external_time=bool(sem.deadline_phrase or sem.since_phrase),
                suppress_past_marker=sem.main_event.is_copula,
            )
            ordered.extend(ev_tokens)
            trace.extend(ev_trace)
        else:
            rel = sem.temporal_relation
            conn = (sem.connector or "").upper()
            trace.append(f"temporal_relation:{rel}")

            if rel == "main_event_after_secondary_event":
                # Chronological ISL order: earlier event -> AFTER -> later event
                sec_toks, sec_tr = self._realize_event(sem.secondary_event, suppress_past_marker=True)
                main_toks, main_tr = self._realize_event(sem.main_event, suppress_past_marker=True)
                ordered.extend(sec_toks)
                ordered.append(tok("AFTER"))
                ordered.extend(main_toks)
                trace.extend(sec_tr + main_tr)
            elif rel == "main_event_before_secondary_event":
                # Chronological ISL order: earlier main event -> BEFORE -> secondary event
                main_toks, main_tr = self._realize_event(sem.main_event, suppress_past_marker=True)
                sec_toks, sec_tr = self._realize_event(sem.secondary_event, suppress_past_marker=True)
                ordered.extend(main_toks)
                ordered.append(tok("BEFORE"))
                ordered.extend(sec_toks)
                trace.extend(main_tr + sec_tr)
            elif rel in {"condition_result", "negative_condition_result"}:
                if sem.connector == "unless":
                    ordered.append(tok("IF"))
                    sec_toks, sec_tr = self._realize_event(sem.secondary_event, suppress_past_marker=True)
                    ordered.extend(sec_toks)
                    ordered.append(tok("NOT"))
                else:
                    ordered.append(tok("IF"))
                    sec_toks, sec_tr = self._realize_event(sem.secondary_event, suppress_past_marker=True)
                    ordered.extend(sec_toks)
                ordered.append(tok("THEN"))
                main_toks, main_tr = self._realize_event(sem.main_event, suppress_past_marker=True)
                ordered.extend(main_toks)
                trace.extend(sec_tr + main_tr)
            elif rel == "embedded_question":
                main_toks, main_tr = self._realize_event(sem.main_event)
                sec_toks, sec_tr = self._realize_event(sem.secondary_event, suppress_past_marker=True)
                ordered.extend(main_toks)
                ordered.extend(sec_toks)
                trace.extend(main_tr + sec_tr)
            elif rel == "concession":
                sec_toks, sec_tr = self._realize_event(sem.secondary_event, suppress_past_marker=True)
                main_toks, main_tr = self._realize_event(sem.main_event, suppress_past_marker=True)
                ordered.append(tok("ALTHOUGH"))
                ordered.extend(sec_toks)
                ordered.append(tok("STILL"))
                ordered.extend(main_toks)
                trace.extend(sec_tr + main_tr)
            else:
                main_toks, main_tr = self._realize_event(sem.main_event)
                sec_toks, sec_tr = self._realize_event(sem.secondary_event)
                ordered.extend(main_toks)
                if conn:
                    ordered.append(tok(conn))
                ordered.extend(sec_toks)
                trace.extend(main_tr + sec_tr)

        if self.config.include_non_manual_markers and sem.non_manual_markers:
            ordered.extend(sem.non_manual_markers)

        return ordered, trace

    def _realize_event(
        self,
        event: EventFrame,
        has_external_time: bool = False,
        suppress_past_marker: bool = False,
    ) -> tuple[list[str], list[str]]:
        trace: list[str] = []
        upper = self.config.uppercase_gloss

        def tok(word: str) -> str:
            return word.upper() if upper else word.lower()

        ordered: list[str] = []
        ordered.extend(event.greetings)
        if event.time:
            ordered.extend(event.time)
            trace.append("front_time")
        ordered.extend(event.subject)
        ordered.extend(event.indirect_object)
        ordered.extend(event.object)
        ordered.extend(event.location)
        ordered.extend(event.adverbs)
        ordered.extend(event.action)
        ordered.extend(event.modal)

        # Aspect & Tense realization from semantic features (never treat ongoing as FINISH)
        has_time_anchor = bool(event.time) or has_external_time
        last_action = event.action[-1].upper() if event.action else ""

        if event.aspect == "perfect_progressive":
            if self.config.include_aspect_markers:
                ordered.append(tok("CONTINUE"))
                trace.append("aspect:perfect_progressive->CONTINUE")
        elif event.aspect == "perfect":
            if event.has_already:
                ordered.append(tok("ALREADY"))
                trace.append("aspect:perfect->ALREADY")
            elif self.config.include_aspect_markers and last_action != "FINISH":
                ordered.append(tok("FINISH"))
                trace.append("aspect:perfect->FINISH")
        elif event.aspect == "progressive":
            # Ongoing present/future progressive doesn't add FINISH; future time word handles temporal frame
            if event.tense == "future" and self.config.include_tense_markers and not has_time_anchor and not event.modal:
                ordered.append(tok("FUTURE"))
                trace.append("tense:future_progressive")
        else:
            # Simple tense
            if self.config.include_tense_markers and not has_time_anchor and not event.modal:
                if event.tense == "future":
                    ordered.append(tok("FUTURE"))
                    trace.append("tense:FUTURE")
                elif event.tense == "past" and not suppress_past_marker and not event.is_copula:
                    ordered.append(tok("PAST"))
                    trace.append("tense:PAST")

        ordered.extend(event.negation)
        ordered.extend(event.wh_element)

        if event.subject and (event.object or event.location) and event.action:
            trace.append("structure:SOV")

        return ordered, trace
