"""Advanced ISL Dataset Annotation Schema v1.0 for expert-reviewed corpus creation."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from isl_translator.rules import ISLGrammarEngine


def build_annotation_record(
    record_id: str,
    english: str,
    engine: ISLGrammarEngine | None = None,
    context: str | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Create a Section-20 compliant annotation template pre-populated with semantic/lexical analysis.

    Note: Candidate glosses are stored only under `metadata.candidate_rule_gloss` while
    `isl_annotation.isl_text` and `isl_annotation.isl_gloss` remain `None` until supplied
    or validated by a fluent ISL signer / linguist (`review_status = "PENDING"`).
    """
    grammar = engine or ISLGrammarEngine()
    res = grammar.translate(english)
    sem = res.semantic
    lex = sem.lexical if sem else None
    me = sem.main_event if sem else None

    events: list[dict[str, Any]] = []
    if me is not None:
        events.append(
            {
                "subject": " ".join(me.subject) or None,
                "action": " ".join(me.action) or None,
                "object": " ".join(me.object) or None,
                "time": " ".join(me.time) or None,
                "location": " ".join(me.location) or None,
                "tense": me.tense.upper(),
                "aspect": me.aspect.upper(),
                "completion": me.completion,
                "ongoing": me.ongoing,
                "voice": me.voice.upper(),
                "agent_known": me.agent_known,
            }
        )
    if sem and sem.secondary_event is not None:
        se = sem.secondary_event
        events.append(
            {
                "subject": " ".join(se.subject) or None,
                "action": " ".join(se.action) or None,
                "object": " ".join(se.object) or None,
                "time": " ".join(se.time) or None,
                "location": " ".join(se.location) or None,
                "tense": se.tense.upper(),
                "aspect": se.aspect.upper(),
                "completion": se.completion,
                "ongoing": se.ongoing,
                "voice": se.voice.upper(),
                "agent_known": se.agent_known,
            }
        )

    relations: list[str] = []
    if sem and sem.temporal_relation:
        relations.append(sem.temporal_relation.upper())

    clause_types = ["MAIN"] if not (sem and sem.secondary_event) else ["MAIN", "SUBORDINATE"]
    polarity = "NEGATIVE" if (me and me.is_negative) else "POSITIVE"

    return {
        "id": record_id,
        "english": english,
        "context": context,
        "lexical_analysis": {
            "synonyms": lex.synonyms if lex else [],
            "idioms": lex.idioms if lex else [],
            "phrasal_verbs": lex.phrasal_verbs if lex else [],
            "ambiguous_words": lex.ambiguous_words if lex else [],
            "antonyms": lex.antonyms if lex else [],
            "numeric_normalizations": lex.numeric_normalizations if lex else [],
            "domain": lex.domain if lex else "GENERAL",
        },
        "semantics": {
            "events": events,
            "relations": relations,
            "polarity": polarity,
            "modality": me.modal_intention if me else None,
            "duration": me.duration if me else None,
            "repetition": me.repetition if me else False,
        },
        "grammar": {
            "sentence_type": sem.sentence_type.upper() if sem else "DECLARATIVE",
            "tense": me.tense.upper() if me else "PRESENT",
            "aspect": me.aspect.upper() if me else "SIMPLE",
            "voice": me.voice.upper() if me else "ACTIVE",
            "clause_types": clause_types,
            "focus": None,
            "topic": " ".join(me.time) if (me and me.time) else None,
        },
        "spatial_features": {
            "referents": [],
            "locations": [" ".join(me.location)] if (me and me.location) else [],
            "movement": [],
        },
        "isl_annotation": {
            "isl_text": None,
            "isl_gloss": None,
            "non_manual_features": [],
            "timing": [],
            "regional_variant": None,
        },
        "metadata": {
            "source": source,
            "signer_id": None,
            "reviewer_id": None,
            "review_status": "PENDING",
            "annotation_version": "1.0",
            "candidate_rule_gloss": res.gloss_text,
            "diagnostics": res.actual_issues,
        },
    }


def export_annotation_jsonl(
    sentences: list[str],
    output_path: str | Path,
    source: str = "custom",
) -> int:
    """Export English sentences into Section-20 JSONL annotation templates for expert review."""
    engine = ISLGrammarEngine()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out.open("w", encoding="utf-8") as f:
        for idx, sent in enumerate(sentences, start=1):
            clean = sent.strip()
            if not clean:
                continue
            rec = build_annotation_record(
                record_id=f"ADV_{idx:06d}",
                english=clean,
                engine=engine,
                source=source,
            )
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count
