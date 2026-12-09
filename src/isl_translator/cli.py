"""Interactive and single-shot CLI for the English-to-ISL translator."""

from __future__ import annotations

import argparse
import json

from isl_translator.rules import GlossResult
from isl_translator.translator import HybridISLTranslator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Translate English text or ASR output to ISL grammar gloss.")
    parser.add_argument("text", nargs="?", help="English text to translate. Omit for interactive mode.")
    parser.add_argument("--mode", choices=["rule", "neural", "hybrid"], default="hybrid", help="Translation backend mode.")
    parser.add_argument("--checkpoint", default="checkpoints/flan-t5-isl/best", help="Optional fine-tuned T5 checkpoint path.")
    parser.add_argument("--asr", action="store_true", help="Apply ASR transcript normalization.")
    parser.add_argument("--json", action="store_true", help="Print structured JSON output.")
    return parser


def format_cli_output(res: GlossResult, include_english_line: bool = True) -> str:
    """Format translation result using the standard diagnostic layout."""
    markers = " ".join(res.non_manual_markers) if res.non_manual_markers else "None"
    features = res.expected_features or "None"
    issues = "; ".join(res.actual_issues) if res.actual_issues else "None"

    lines: list[str] = []
    if include_english_line:
        lines.append(f"English > {res.source_text}")
    lines.extend(
        [
            f"ISL Gloss : {res.gloss_text}",
            f"Backend : {res.backend}",
            f"Markers : {markers}",
            f"Expected features : {features}",
            f"Actual issues : {issues}",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    translator = HybridISLTranslator(mode=args.mode, checkpoint_dir=args.checkpoint)

    def handle(text: str, include_english_line: bool) -> None:
        res = translator.translate_asr_transcript(text) if args.asr else translator.translate(text)
        if args.json:
            print(
                json.dumps(
                    {
                        "source_text": res.source_text,
                        "normalized_text": res.normalized_text,
                        "isl_gloss": res.gloss_text,
                        "gloss_tokens": res.gloss_tokens,
                        "backend": res.backend,
                        "non_manual_markers": res.non_manual_markers,
                        "expected_features": res.expected_features,
                        "actual_issues": res.actual_issues,
                        "avatar_payload": res.to_avatar_payload(),
                        "rule_trace": res.rule_trace,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(format_cli_output(res, include_english_line=include_english_line))

    if args.text:
        handle(args.text, include_english_line=True)
        return

    print("English -> ISL Grammar Translator (type 'quit' or Ctrl+C to exit)")
    while True:
        try:
            line = input("\nEnglish > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if line.lower() in {"quit", "exit", "q"}:
            break
        if line:
            handle(line, include_english_line=False)


if __name__ == "__main__":
    main()
