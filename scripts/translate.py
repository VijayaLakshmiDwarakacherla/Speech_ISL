"""CLI wrapper for translating English text or ASR transcripts into ISL gloss."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isl_translator.cli import main


if __name__ == "__main__":
    main()
