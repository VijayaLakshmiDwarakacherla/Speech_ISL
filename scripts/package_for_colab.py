"""Create a clean zip archive of the project for uploading to Google Colab."""

from __future__ import annotations

import argparse
from pathlib import Path
import zipfile

EXCLUDE_DIRS = {"__pycache__", ".pytest_cache", ".git", "checkpoints", "dist", "build", ".venv", "venv"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".zip"}


def create_colab_zip(project_root: Path, output_zip: Path) -> int:
    count = 0
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(project_root.rglob("*")):
            if path.is_dir():
                continue
            rel = path.relative_to(project_root)
            if any(part in EXCLUDE_DIRS or part.endswith(".egg-info") for part in rel.parts):
                continue
            if path.suffix in EXCLUDE_SUFFIXES or path.resolve() == output_zip.resolve():
                continue
            zf.write(path, arcname=str(Path("ISL_f") / rel))
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Package ISL_f into a clean zip for Google Colab.")
    parser.add_argument("--output", default="isl_f_colab.zip", help="Output zip filename.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    out_zip = (root / args.output).resolve() if not Path(args.output).is_absolute() else Path(args.output)
    n_files = create_colab_zip(root, out_zip)
    size_kb = out_zip.stat().st_size / 1024
    print(f"Created {out_zip} ({n_files} files, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
