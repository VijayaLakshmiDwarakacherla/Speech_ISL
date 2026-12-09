"""Lightweight local HTTP server and REST API for ISL Signer Cross-Verification UI."""

from __future__ import annotations

from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any
from urllib.parse import urlparse

from isl_translator.translator import HybridISLTranslator

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_CHECKPOINT = Path("checkpoints/flan-t5-isl/best")
DEFAULT_METRICS = Path("checkpoints/flan-t5-isl/training_metrics.json")
DEFAULT_REVIEWS_FILE = Path("data/signer_verified.jsonl")
DEFAULT_SAMPLES_FILE = Path("data/sample_sentences.txt")
DEFAULT_TEST_FILE = Path("data/adv_test.jsonl")


class VerificationAppState:
    """Thread-safe container holding loaded translators, sample queue, and verification log."""

    def __init__(
        self,
        checkpoint_dir: str | Path = DEFAULT_CHECKPOINT,
        reviews_path: str | Path = DEFAULT_REVIEWS_FILE,
        samples_path: str | Path = DEFAULT_SAMPLES_FILE,
        test_path: str | Path = DEFAULT_TEST_FILE,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.reviews_path = Path(reviews_path)
        self.samples_path = Path(samples_path)
        self.test_path = Path(test_path)
        self._lock = threading.Lock()
        self._translators: dict[str, HybridISLTranslator] = {}
        self.has_checkpoint = self.checkpoint_dir.exists()

    def get_translator(self, mode: str) -> HybridISLTranslator:
        resolved_mode = mode if mode in {"rule", "neural", "hybrid"} else "hybrid"
        if resolved_mode == "neural" and not self.has_checkpoint:
            resolved_mode = "rule"
        with self._lock:
            if resolved_mode not in self._translators:
                ckpt = self.checkpoint_dir if (resolved_mode in {"neural", "hybrid"} and self.has_checkpoint) else None
                self._translators[resolved_mode] = HybridISLTranslator(mode=resolved_mode, checkpoint_dir=ckpt)
            return self._translators[resolved_mode]

    def translate(self, text: str, mode: str = "hybrid", asr: bool = False) -> dict[str, Any]:
        primary = self.get_translator(mode)
        rule_engine = self.get_translator("rule")

        res = primary.translate_asr_transcript(text) if asr else primary.translate(text)
        rule_res = rule_engine.translate_asr_transcript(text) if asr else rule_engine.translate(text)

        return {
            "source_text": res.source_text,
            "normalized_text": res.normalized_text,
            "isl_gloss": res.gloss_text,
            "gloss_tokens": res.gloss_tokens,
            "non_manual_markers": res.non_manual_markers,
            "backend": res.backend,
            "requested_mode": mode,
            "expected_features": res.expected_features or rule_res.expected_features,
            "actual_issues": res.actual_issues or rule_res.actual_issues,
            "rule_gloss": rule_res.gloss_text,
            "matches_rule": res.gloss_text.strip().upper() == rule_res.gloss_text.strip().upper(),
            "avatar_payload": (res if res.semantic else rule_res).to_avatar_payload(),
        }

    def save_review(self, payload: dict[str, Any]) -> dict[str, Any]:
        english = str(payload.get("english", "")).strip()
        if not english:
            raise ValueError("'english' text is required.")

        status = str(payload.get("review_status", "APPROVED")).upper()
        if status not in {"APPROVED", "CORRECTED", "REJECTED"}:
            raise ValueError("review_status must be APPROVED, CORRECTED, or REJECTED.")

        model_gloss = str(payload.get("model_gloss", "")).strip()
        corrected_gloss = str(payload.get("corrected_gloss", "")).strip()
        final_gloss = corrected_gloss if status == "CORRECTED" and corrected_gloss else (model_gloss if status == "APPROVED" else None)

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "english": english,
            "model_gloss": model_gloss,
            "model_backend": str(payload.get("model_backend", "")),
            "isl_annotation": {
                "isl_gloss": final_gloss,
                "non_manual_features": payload.get("non_manual_features", []),
                "notes": str(payload.get("notes", "")).strip() or None,
            },
            "metadata": {
                "signer_id": str(payload.get("signer_id", "signer_1")).strip() or "signer_1",
                "review_status": status,
                "expected_features": str(payload.get("expected_features", "")),
            },
        }

        with self._lock:
            self.reviews_path.parent.mkdir(parents=True, exist_ok=True)
            with self.reviews_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def list_reviews(self, limit: int = 50) -> dict[str, Any]:
        with self._lock:
            if not self.reviews_path.exists():
                return {"counts": {"APPROVED": 0, "CORRECTED": 0, "REJECTED": 0, "TOTAL": 0}, "reviews": []}
            rows = [json.loads(line) for line in self.reviews_path.read_text(encoding="utf-8").splitlines() if line.strip()]

        counts = {"APPROVED": 0, "CORRECTED": 0, "REJECTED": 0}
        for r in rows:
            st = r.get("metadata", {}).get("review_status", "APPROVED")
            if st in counts:
                counts[st] += 1
        counts["TOTAL"] = len(rows)
        return {"counts": counts, "reviews": list(reversed(rows[-limit:]))}

    def list_samples(self, limit: int = 40) -> list[dict[str, str]]:
        samples: list[dict[str, str]] = []
        if self.samples_path.exists():
            for line in self.samples_path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s:
                    samples.append({"english": s, "category": "sample_queue"})
        if self.test_path.exists() and len(samples) < limit:
            for line in self.test_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                samples.append({"english": row["english"], "category": row.get("category", "test")})
                if len(samples) >= limit:
                    break
        return samples[:limit]

    def health(self) -> dict[str, Any]:
        metrics_summary: dict[str, Any] = {}
        metrics_file = self.checkpoint_dir.parent / "training_metrics.json"
        if metrics_file.exists():
            try:
                raw = json.loads(metrics_file.read_text(encoding="utf-8"))
                metrics_summary = {
                    "model_name": raw.get("model_name"),
                    "best_val_bleu": raw.get("best_val_bleu"),
                    "epochs": len(raw.get("history", [])),
                }
            except Exception:
                pass
        return {
            "status": "ok",
            "checkpoint_loaded": self.has_checkpoint,
            "checkpoint_dir": str(self.checkpoint_dir),
            "default_mode": "hybrid" if self.has_checkpoint else "rule",
            "training_metrics": metrics_summary,
        }


def make_handler(state: VerificationAppState):
    """Create a request handler bound to a VerificationAppState."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in {"/", "/index.html", "/verify"}:
                page = "verify_ui.html" if path == "/verify" else "terminal_ui.html"
                html_path = STATIC_DIR / page
                content = html_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return
            if path == "/api/health":
                self._send_json(state.health())
                return
            if path == "/api/reviews":
                self._send_json(state.list_reviews())
                return
            if path == "/api/samples":
                self._send_json({"samples": state.list_samples()})
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                payload = self._read_json()
            except Exception:
                self._send_json({"error": "Invalid JSON body"}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/translate":
                text = str(payload.get("text", "")).strip()
                if not text:
                    self._send_json({"error": "Please enter an English sentence."}, status=HTTPStatus.BAD_REQUEST)
                    return
                mode = str(payload.get("mode", "hybrid"))
                asr = bool(payload.get("asr", False))
                self._send_json(state.translate(text=text, mode=mode, asr=asr))
                return

            if path == "/api/verify":
                try:
                    record = state.save_review(payload)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self._send_json({"saved": True, "record": record, **state.list_reviews()})
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return Handler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    checkpoint_dir: str | Path = DEFAULT_CHECKPOINT,
    reviews_path: str | Path = DEFAULT_REVIEWS_FILE,
    preload_async: bool = True,
) -> tuple[ThreadingHTTPServer, VerificationAppState]:
    state = VerificationAppState(checkpoint_dir=checkpoint_dir, reviews_path=reviews_path)
    server = ThreadingHTTPServer((host, port), make_handler(state))
    if preload_async:
        target_mode = "hybrid" if state.has_checkpoint else "rule"
        threading.Thread(target=state.get_translator, args=(target_mode,), daemon=True).start()
    return server, state
