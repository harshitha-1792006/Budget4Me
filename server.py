"""Phase 7: Lightweight Python HTTP server for ARTHA-LLM (Render free-tier ready)."""

from __future__ import annotations

import io
import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.agent.budget_agent import run_budget_agent
from src.agent.multi_agent import run_multi_agent
from src.generation.llm_client import explain_jargon, generate_answer, generate_impact_card
from src.ingest.loader import BUDGET_YEAR_MAP

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

UI_INDEX_PATH = Path("ui/index.html")
UI_IMAGES_DIR = Path("ui/images")
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".svg": "image/svg+xml"}
DATA_DIR = Path("data")


def _safe_generate(fn, *args, **kwargs) -> dict[str, Any]:
    """Run generation helper and convert missing-key errors into clean JSON."""
    try:
        return fn(*args, **kwargs)
    except RuntimeError as exc:
        return {
            "status": "error",
            "summary": str(exc),
            "key_points": [],
            "missing_part": None,
            "what_this_means_for_you": None,
            "suggested_questions": [],
            "retrieved_hits": [],
        }


class ArthaHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving `ui/index.html` and ARTHA-LLM JSON APIs."""

    def log_message(self, format: str, *args: Any) -> None:
        logger.info("%s - %s", self.address_string(), format % args)

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html_bytes: bytes, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html_bytes)))
        self.end_headers()
        self.wfile.write(html_bytes)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw) if raw.strip() else {}

    def do_OPTIONS(self) -> None:
        self._send_json({}, status=204)

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path in {"/", "/index.html"}:
            if not UI_INDEX_PATH.exists():
                self._send_json({"error": "ui/index.html not found"}, status=404)
                return
            self._send_html(UI_INDEX_PATH.read_bytes())
            return

        if path.startswith("/images/"):
            image_path = UI_IMAGES_DIR / Path(path).name
            content_type = IMAGE_TYPES.get(image_path.suffix.lower())
            if content_type and image_path.is_file():
                data = image_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                self.wfile.write(data)
            else:
                self._send_json({"error": "Image not found"}, status=404)
            return

        if path == "/api/health":
            self._send_json({"status": "ok"})
            return

        if path == "/api/documents":
            docs = []
            for pdf in sorted(DATA_DIR.glob("*.pdf")):
                docs.append(
                    {
                        "file_name": pdf.name,
                        "budget_year": BUDGET_YEAR_MAP.get(pdf.name, "Unknown"),
                        "size_bytes": pdf.stat().st_size,
                    }
                )
            self._send_json({"documents": docs})
            return

        self._send_json({"error": f"Not found: {path}"}, status=404)

    def do_POST(self) -> None:
        path = self.path.split("?")[0]
        try:
            body = self._read_json_body()
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON body"}, status=400)
            return

        if path == "/api/ask":
            query = str(body.get("query", ""))
            persona = str(body.get("persona", "Farmer"))
            fiscal_year = str(body.get("fiscal_year", "all")).strip()
            compare_mode = bool(body.get("compare_mode", False))
            agent_mode = bool(body.get("agent_mode", False))
            language = str(body.get("language", "auto")).strip()

            effective_query = (
                f"{query} ({fiscal_year})"
                if fiscal_year and fiscal_year.lower() != "all" and fiscal_year not in query
                else query
            )

            if agent_mode:
                primary = _safe_generate(
                    run_budget_agent,
                    query=effective_query,
                    persona=persona,
                    language=language,
                )
            else:
                primary = _safe_generate(
                    generate_answer,
                    query=effective_query,
                    persona=persona,
                    mode="persona_aware",
                    language=language,
                )
            payload: dict[str, Any] = {"primary": primary, "conventional": None}

            if compare_mode and primary.get("status") not in {"blocked", "error"}:
                payload["conventional"] = _safe_generate(
                    generate_answer,
                    query=effective_query,
                    persona=persona,
                    mode="conventional",
                    language=language,
                )
            self._send_json(payload)
            return

        if path == "/api/agent":
            query = str(body.get("query", ""))
            persona = str(body.get("persona", "Farmer"))
            language = str(body.get("language", "auto")).strip()
            result = _safe_generate(run_budget_agent, query=query, persona=persona, language=language)
            self._send_json({"primary": result, "conventional": None})
            return

        if path == "/api/multi-agent":
            question = str(body.get("question", body.get("query", "")))
            persona = body.get("persona")
            session_id = body.get("session_id")
            selected_id = body.get("selected_id")
            language = str(body.get("language", "auto")).strip()
            if selected_id is not None:
                try:
                    selected_id = int(selected_id)
                except (TypeError, ValueError):
                    selected_id = None
            result = _safe_generate(
                run_multi_agent,
                question=question,
                persona=persona,
                session_id=str(session_id) if session_id else None,
                selected_id=selected_id,
                language=language,
            )
            self._send_json(result)
            return

        if path == "/api/jargon":
            term = str(body.get("term", "")).strip()
            language = str(body.get("language", "auto")).strip()
            if not term:
                self._send_json({"error": "Missing 'term'"}, status=400)
                return
            result = _safe_generate(explain_jargon, term=term, language=language)
            self._send_json(result)
            return

        if path in {"/api/impact", "/api/persona"}:
            persona = str(body.get("persona", "Farmer"))
            language = str(body.get("language", "en")).strip()
            result = _safe_generate(generate_impact_card, persona=persona, language=language)
            self._send_json(result)
            return

        if path == "/api/tts":
            text = str(body.get("text", "")).strip()
            language = str(body.get("language", "en")).strip()
            if not text:
                self._send_json({"error": "Missing 'text'"}, status=400)
                return
            try:
                from gtts import gTTS

                tts_lang = "kn" if language == "kn" else "en"
                buf = io.BytesIO()
                gTTS(text=text[:1500], lang=tts_lang).write_to_fp(buf)
                audio_bytes = buf.getvalue()
                self.send_response(200)
                self.send_header("Content-Type", "audio/mpeg")
                self.send_header("Content-Length", str(len(audio_bytes)))
                self.end_headers()
                self.wfile.write(audio_bytes)
            except Exception as exc:
                self._send_json({"error": f"TTS failed: {exc}"}, status=500)
            return

        self._send_json({"error": f"Not found: {path}"}, status=404)


def run_server() -> None:
    """Bind 0.0.0.0:$PORT immediately; load FastEmbed and ChromaDB lazily on first request."""
    port = int(os.getenv("PORT", "8000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), ArthaHandler)
    logger.info("ARTHA-LLM server listening immediately on http://0.0.0.0:%d", port)
    server.serve_forever()


if __name__ == "__main__":
    run_server()
