"""Evaluation metrics for Natural Language -> ISL gloss translation."""

from __future__ import annotations

from collections import Counter
import math


def _normalize_gloss(text: str) -> list[str]:
    return [tok for tok in text.strip().upper().split() if tok]


def _levenshtein_tokens(ref: list[str], hyp: list[str]) -> int:
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[m]


def gloss_error_rate(predictions: list[str], references: list[str]) -> float:
    """Compute token-level Gloss Error Rate (GER, analogous to WER; lower is better)."""
    if not references:
        return 0.0
    total_edits = 0
    total_ref_tokens = 0
    for pred, ref in zip(predictions, references):
        r_toks = _normalize_gloss(ref)
        p_toks = _normalize_gloss(pred)
        total_edits += _levenshtein_tokens(r_toks, p_toks)
        total_ref_tokens += max(1, len(r_toks))
    return total_edits / max(1, total_ref_tokens)


def exact_match(predictions: list[str], references: list[str]) -> float:
    """Compute exact-sequence match ratio after whitespace/case normalization."""
    if not references:
        return 0.0
    matches = sum(
        1 for p, r in zip(predictions, references) if _normalize_gloss(p) == _normalize_gloss(r)
    )
    return matches / len(references)


def token_f1(predictions: list[str], references: list[str]) -> float:
    """Compute average unigram token F1 score across examples."""
    if not references:
        return 0.0
    scores: list[float] = []
    for pred, ref in zip(predictions, references):
        p_toks = _normalize_gloss(pred)
        r_toks = _normalize_gloss(ref)
        if not p_toks and not r_toks:
            scores.append(1.0)
            continue
        if not p_toks or not r_toks:
            scores.append(0.0)
            continue
        overlap = sum((Counter(p_toks) & Counter(r_toks)).values())
        if overlap == 0:
            scores.append(0.0)
            continue
        prec = overlap / len(p_toks)
        rec = overlap / len(r_toks)
        scores.append(2 * prec * rec / (prec + rec))
    return sum(scores) / len(scores)


def corpus_bleu(predictions: list[str], references: list[str], max_n: int = 4) -> float:
    """Compute smoothed corpus BLEU score (0 to 100)."""
    if not references:
        return 0.0

    clipped_counts = [0] * max_n
    total_counts = [0] * max_n
    pred_len = 0
    ref_len = 0

    for pred, ref in zip(predictions, references):
        p_toks = _normalize_gloss(pred)
        r_toks = _normalize_gloss(ref)
        pred_len += len(p_toks)
        ref_len += len(r_toks)

        for n in range(1, max_n + 1):
            p_ngrams = Counter(tuple(p_toks[i : i + n]) for i in range(max(0, len(p_toks) - n + 1)))
            r_ngrams = Counter(tuple(r_toks[i : i + n]) for i in range(max(0, len(r_toks) - n + 1)))
            total_counts[n - 1] += sum(p_ngrams.values())
            clipped_counts[n - 1] += sum((p_ngrams & r_ngrams).values())

    if pred_len == 0:
        return 0.0

    bp = 1.0 if pred_len > ref_len else math.exp(1.0 - (ref_len / max(1, pred_len)))
    precisions: list[float] = []
    for n in range(max_n):
        # Add-1 smoothing for higher n-grams on short ISL gloss sequences
        num = clipped_counts[n] + (0.0 if n == 0 else 1.0)
        den = total_counts[n] + (0.0 if n == 0 else 1.0)
        if den == 0 or num == 0:
            return 0.0
        precisions.append(num / den)

    log_avg = sum(math.log(p) for p in precisions) / max_n
    return 100.0 * bp * math.exp(log_avg)


def evaluate_predictions(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Return a full evaluation summary dictionary."""
    return {
        "count": float(len(references)),
        "exact_match": round(exact_match(predictions, references), 4),
        "token_f1": round(token_f1(predictions, references), 4),
        "gloss_error_rate": round(gloss_error_rate(predictions, references), 4),
        "bleu": round(corpus_bleu(predictions, references), 2),
    }
