"""Launch the local ISL Signer Cross-Verification Web UI."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import webbrowser

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isl_translator.ui_server import create_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ISL Signer Cross-Verification web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--checkpoint", default="checkpoints/flan-t5-isl/best")
    parser.add_argument("--reviews-file", default="data/signer_verified.jsonl")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically.")
    args = parser.parse_args()

    server, state = create_server(
        host=args.host,
        port=args.port,
        checkpoint_dir=args.checkpoint,
        reviews_path=args.reviews_file,
    )
    url = f"http://{args.host}:{args.port}"
    print(f"ISL Signer Cross-Verification UI running at {url}", flush=True)
    print(f"Checkpoint loaded: {state.has_checkpoint} ({state.checkpoint_dir})", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.server_close()


if __name__ == "__main__":
    main()
