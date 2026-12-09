"""Unified Hybrid Translator combining linguistic rules and optional Seq2Seq model."""

from __future__ import annotations

from pathlib import Path
import re

from isl_translator.config import GrammarConfig, Seq2SeqConfig
from isl_translator.normalization import normalize_text, split_sentences
from isl_translator.rules import GlossResult, ISLGrammarEngine


class HybridISLTranslator:
    """Translates English text or ASR transcripts into ISL grammar glosses.

    Modes:
    - "rule": Deterministic linguistic transformation (zero model download, instant).
    - "neural": Fine-tuned T5/FLAN-T5 checkpoint.
    - "hybrid": Uses neural prediction when a checkpoint is loaded and passes sanity
      checks, falling back to the linguistic rule engine otherwise.
    """

    def __init__(
        self,
        mode: str = "hybrid",
        checkpoint_dir: str | Path | None = None,
        grammar_config: GrammarConfig | None = None,
        seq2seq_config: Seq2SeqConfig | None = None,
    ) -> None:
        if mode not in {"rule", "neural", "hybrid"}:
            raise ValueError(f"Invalid mode '{mode}'. Choose from 'rule', 'neural', 'hybrid'.")
        self.mode = mode
        self.grammar_engine = ISLGrammarEngine(grammar_config)
        self.seq2seq_config = seq2seq_config or Seq2SeqConfig()
        self.predictor = None

        if mode in {"neural", "hybrid"} and checkpoint_dir is not None:
            ckpt = Path(checkpoint_dir)
            if ckpt.exists():
                from isl_translator.seq2seq import T5ISLPredictor

                self.predictor = T5ISLPredictor(ckpt, self.seq2seq_config)
            elif mode == "neural":
                raise FileNotFoundError(f"Neural checkpoint directory not found: {ckpt}")

    def translate(self, text: str) -> GlossResult:
        """Translate English text into ISL gloss."""
        if not text or not text.strip():
            return GlossResult(
                source_text=text,
                normalized_text="",
                gloss_tokens=[],
                gloss_text="",
                backend=self.mode,
            )

        if self.mode == "rule" or self.predictor is None:
            return self.grammar_engine.translate(text)

        # Neural or Hybrid sentence-by-sentence translation
        sentences = split_sentences(text)
        if not sentences:
            return self.grammar_engine.translate(text)

        norm_sentences = [normalize_text(s, collapse_multiword=False) for s in sentences]
        preds = self.predictor.predict_batch(norm_sentences)

        final_tokens: list[str] = []
        final_markers: list[str] = []
        traces: list[str] = []
        features_parts: list[str] = []
        issues: list[str] = []

        for idx, (orig_s, norm_s, pred) in enumerate(zip(sentences, norm_sentences, preds)):
            if idx > 0 and final_tokens:
                final_tokens.append("|")

            rule_res = self.grammar_engine.translate_sentence(orig_s)
            if rule_res.expected_features:
                features_parts.append(rule_res.expected_features)
            issues.extend(rule_res.actual_issues)

            use_neural = self._is_valid_prediction(norm_s, pred)
            if self.mode == "neural" or use_neural:
                tokens = pred.split()
                markers = re.findall(r"\[[A-Z]+\]", pred)
                final_tokens.extend(tokens)
                for m in markers:
                    if m not in final_markers:
                        final_markers.append(m)
                traces.append("neural_seq2seq")
            else:
                final_tokens.extend(rule_res.gloss_tokens)
                for m in rule_res.non_manual_markers:
                    if m not in final_markers:
                        final_markers.append(m)
                traces.append("hybrid_fallback_rule")
                issues.append("neural_output_rejected: fell back to rule engine")

        backend_used = "neural" if all(t == "neural_seq2seq" for t in traces) else ("hybrid" if any(t == "neural_seq2seq" for t in traces) else "rule")
        return GlossResult(
            source_text=text,
            normalized_text=" ".join(norm_sentences),
            gloss_tokens=final_tokens,
            gloss_text=" ".join(final_tokens),
            non_manual_markers=final_markers,
            rule_trace=traces,
            expected_features=" ; ".join(features_parts),
            actual_issues=issues,
            backend=backend_used,
        )

    def translate_asr_transcript(self, transcript: str) -> GlossResult:
        """Translate raw ASR (speech-to-text) output into ISL gloss.

        Normalizes spoken fillers/contractions and translates utterance cleanly.
        """
        cleaned = normalize_text(transcript, collapse_multiword=False)
        return self.translate(cleaned)

    @staticmethod
    def _is_valid_prediction(source: str, pred: str) -> bool:
        """Sanity check neural output to trigger rule fallback on degenerate predictions."""
        p = pred.strip()
        if not p:
            return False
        src_len = max(1, len(source.split()))
        pred_toks = p.split()
        # Reject extreme hallucinated repetition or empty content
        if len(pred_toks) > max(12, src_len * 3):
            return False
        return True
