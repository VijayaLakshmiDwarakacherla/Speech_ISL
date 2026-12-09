"""Tests for the ISL Signer Cross-Verification UI backend state and HTTP handler."""

import io
import json
from pathlib import Path

from isl_translator.ui_server import STATIC_DIR, VerificationAppState, make_handler


class _FakeSocket:
    """Minimal socket shim to exercise BaseHTTPRequestHandler without opening a TCP port."""

    def __init__(self, raw_request: bytes) -> None:
        self._rfile = io.BytesIO(raw_request)
        self._wfile = io.BytesIO()

    def makefile(self, mode: str, *args, **kwargs):
        return self._rfile if "r" in mode else self._wfile

    def sendall(self, data: bytes) -> None:
        self._wfile.write(data)

    def close(self) -> None:
        return None


def _dispatch(handler_cls, method: str, path: str, body: dict | None = None) -> tuple[int, dict | str]:
    raw_body = b"" if body is None else json.dumps(body).encode("utf-8")
    req_lines = [
        f"{method} {path} HTTP/1.1",
        "Host: localhost",
        f"Content-Length: {len(raw_body)}",
        "Content-Type: application/json",
        "",
        "",
    ]
    raw_req = "\r\n".join(req_lines).encode("utf-8") + raw_body
    sock = _FakeSocket(raw_req)
    handler_cls(sock, ("127.0.0.1", 0), None)
    raw_resp = sock._wfile.getvalue().decode("utf-8")
    head, resp_body = raw_resp.split("\r\n\r\n", 1)
    status_code = int(head.splitlines()[0].split()[1])
    if "application/json" in head:
        return status_code, json.loads(resp_body)
    return status_code, resp_body


def test_static_ui_html_exists() -> None:
    html_path = STATIC_DIR / "terminal_ui.html"
    assert html_path.exists()
    content = html_path.read_text(encoding="utf-8")
    assert "English → ISL Translator" in content
    assert "/api/translate" in content
    assert "ISL Gloss :" in content
    assert "color-scheme: light" in content
    assert "ASR cleanup" not in content


def test_ui_handlers_translate_verify_and_reviews(tmp_path: Path) -> None:
    reviews_file = tmp_path / "signer_verified.jsonl"
    state = VerificationAppState(
        checkpoint_dir=tmp_path / "no_ckpt",
        reviews_path=reviews_file,
    )
    handler_cls = make_handler(state)

    code, html = _dispatch(handler_cls, "GET", "/")
    assert code == 200
    assert "English → ISL Translator" in html

    code, verification_html = _dispatch(handler_cls, "GET", "/verify")
    assert code == 200
    assert "ISL Signer Cross-Verification UI" in verification_html

    code, health = _dispatch(handler_cls, "GET", "/api/health")
    assert code == 200
    assert health["status"] == "ok"
    assert health["checkpoint_loaded"] is False

    code, trans = _dispatch(handler_cls, "POST", "/api/translate", {"text": "What is your name?", "mode": "rule"})
    assert code == 200
    assert trans["isl_gloss"] == "YOUR NAME WHAT [WH]"
    assert trans["gloss_tokens"] == ["YOUR", "NAME", "WHAT", "[WH]"]

    code, saved = _dispatch(
        handler_cls,
        "POST",
        "/api/verify",
        {
            "english": "What is your name?",
            "model_gloss": "YOUR NAME WHAT [WH]",
            "model_backend": "rule",
            "corrected_gloss": "YOUR NAME WHAT [WH]",
            "signer_id": "tester_1",
            "review_status": "APPROVED",
        },
    )
    assert code == 200
    assert saved["saved"] is True
    assert saved["counts"]["APPROVED"] == 1
    assert reviews_file.exists()

    code, rev = _dispatch(handler_cls, "GET", "/api/reviews")
    assert code == 200
    assert rev["counts"]["TOTAL"] == 1
    assert rev["reviews"][0]["metadata"]["signer_id"] == "tester_1"
