"""Local web interface over the focused reading pipeline.

    uv run python scripts/web_app.py   # then open http://127.0.0.1:8501

The page and its assets are static files in scripts/web/. One JSON endpoint answers
a question, optionally about an uploaded BodyGraph image. Validated charts are kept
in memory per browser session (an HttpOnly cookie) and are never written to disk.
"""

from __future__ import annotations

import argparse
import re
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import uvicorn
from fastapi import FastAPI, File, Form, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from markdown_it import MarkdownIt

from human_design.rag.hybrid_index import HybridIndexError
from human_design.reading import (
    ChartImageQuestionRequest,
    ChartQuestionRequest,
    KnowledgeQuestionRequest,
    ReadingPipeline,
)
from human_design.reading.models import AnswerResult, AnswerStatus
from human_design.reading.pipeline import ReadingPipelineError
from human_design.reading.query_builder import InvalidQuestionError, validate_query
from human_design.vision.models import BodyGraphExtractionResult

_WEB = Path(__file__).resolve().parent / "web"
_IMAGE_TYPES = ("png", "jpg", "jpeg", "webp", "gif")
_MAX_UPLOAD_BYTES = 20 * 1024 * 1024
# The image plus the question (2,000 characters, at most 4 UTF-8 bytes each) and form framing.
_MAX_REQUEST_BYTES = _MAX_UPLOAD_BYTES + 64 * 1024
_SESSION_COOKIE = "hd_session"
_SESSION_ID = re.compile(r"[A-Za-z0-9_-]{43}")
_FACT_LABELS = {
    "type": "Type",
    "authority": "Authority",
    "strategy": "Strategy",
    "profile": "Profile",
    "definition": "Definition",
    "definition_group": "Definition Group",
    "not_self_theme": "Not-Self Theme",
    "signature": "Signature",
    "active_gate": "Active Gate",
    "active_channel": "Active Channel",
    "defined_center": "Defined Center",
    "undefined_center": "Undefined Center",
    "personality_activation": "Personality Activation",
    "design_activation": "Design Activation",
}
_INVALID_QUESTION = "Enter a question of 1 to 2,000 characters that is not only whitespace."
_INVALID_IMAGE_TYPE = "Upload a PNG, JPEG, WebP or GIF image."
_INVALID_IMAGE_SIZE = "The image must not be empty and can be at most 20 MB."
_RESUBMIT = "Please submit the question again."
_UNEXPECTED = "The answer could not be completed. Check the local configuration and service status, then try again."
# The page loads nothing from other origins, so a rendered answer cannot fetch or
# send data elsewhere even if Markdown validation missed something. blob: allows
# the local preview of a selected image.
_SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob:; "
        "connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}
# CommonMark without raw HTML, links or images. Answer validation already rejects
# links and images; rendering them as plain text is a second guard.
_MARKDOWN = MarkdownIt("commonmark", {"html": False}).disable(
    ["link", "image", "autolink", "reference", "html_inline", "html_block"]
)


class InvalidUploadError(ValueError):
    """Safe upload validation message, without the original filename or bytes."""


@dataclass(frozen=True)
class ImageUpload:
    """An uploaded image whose bytes are read only after the question and metadata pass."""

    name: str
    size: int
    read: Callable[[], bytes] = field(repr=False)


@dataclass
class _Session:
    charts: OrderedDict[str, BodyGraphExtractionResult] = field(default_factory=OrderedDict)
    last_used: float = 0.0


class ChartSessions:
    """Validated charts per browser session, in memory only, with idle expiry and size limits.

    Only IDs issued here are accepted, so a cookie chosen by someone else cannot
    attach to another browser's charts.
    """

    def __init__(
        self,
        *,
        idle_seconds: float = 2 * 60 * 60,
        max_sessions: int = 100,
        max_charts: int = 10,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._sessions: OrderedDict[str, _Session] = OrderedDict()
        self._lock = threading.Lock()
        self._idle_seconds = idle_seconds
        self._max_sessions = max_sessions
        self._max_charts = max_charts
        self._clock = clock

    def resolve(self, session_id: str | None) -> tuple[str, bool]:
        """Return a live session ID and whether it was newly created."""
        with self._lock:
            now = self._clock()
            self._expire(now)
            if session_id is not None and session_id in self._sessions:
                self._touch(session_id, now)
                return session_id, False
            new_id = secrets.token_urlsafe(32)
            self._sessions[new_id] = _Session(last_used=now)
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)
            return new_id, True

    def get(self, session_id: str, digest: str) -> BodyGraphExtractionResult | None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None or digest not in session.charts:
                return None
            session.charts.move_to_end(digest)
            return session.charts[digest]

    def put(self, session_id: str, digest: str, chart: BodyGraphExtractionResult) -> None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return  # expired while the chart was being extracted
            session.charts[digest] = chart
            session.charts.move_to_end(digest)
            while len(session.charts) > self._max_charts:
                session.charts.popitem(last=False)

    def _touch(self, session_id: str, now: float) -> None:
        self._sessions[session_id].last_used = now
        self._sessions.move_to_end(session_id)

    def _expire(self, now: float) -> None:
        while self._sessions:
            oldest_id, oldest = next(iter(self._sessions.items()))
            if now - oldest.last_used <= self._idle_seconds:
                return
            del self._sessions[oldest_id]


@dataclass
class SessionCharts:
    """One browser session's charts; the session is created only when first needed."""

    store: ChartSessions
    cookie: str | None
    session_id: str | None = None
    created: bool = False

    def _id(self) -> str:
        if self.session_id is None:
            self.session_id, self.created = self.store.resolve(self.cookie)
        return self.session_id

    def get(self, digest: str) -> BodyGraphExtractionResult | None:
        return self.store.get(self._id(), digest)

    def put(self, digest: str, chart: BodyGraphExtractionResult) -> None:
        self.store.put(self._id(), digest, chart)


def answer_question(
    query: str,
    upload: ImageUpload | None,
    *,
    new_pipeline: Callable[[], ReadingPipeline],
    charts: SessionCharts,
) -> AnswerResult:
    """Validate the question, then the upload, before reading bytes or creating a pipeline."""
    query = validate_query(query)
    if upload is None:
        return new_pipeline().answer_knowledge_question(KnowledgeQuestionRequest(query))

    suffix = Path(upload.name).suffix.lower()
    if suffix.lstrip(".") not in _IMAGE_TYPES:
        raise InvalidUploadError(_INVALID_IMAGE_TYPE)
    if not 0 < upload.size <= _MAX_UPLOAD_BYTES:
        raise InvalidUploadError(_INVALID_IMAGE_SIZE)
    image_data = upload.read()
    if not 0 < len(image_data) <= _MAX_UPLOAD_BYTES:
        raise InvalidUploadError(_INVALID_IMAGE_SIZE)

    digest = sha256(image_data).hexdigest()
    cached = charts.get(digest)
    if cached is not None:
        return new_pipeline().answer_chart_question(ChartQuestionRequest(query, cached))

    def remember_chart(result: BodyGraphExtractionResult) -> None:
        # Saved before answering, so a later retrieval or generation failure keeps it.
        charts.put(digest, result)

    # Never use the uploaded name as a destination. The private temporary copy
    # exists only for the image facade call and is removed even on failure.
    with TemporaryDirectory(prefix="hd-bodygraph-") as directory:
        image_path = Path(directory) / ("bodygraph" + suffix)
        image_path.write_bytes(image_data)
        return new_pipeline().answer_chart_image_question(
            ChartImageQuestionRequest(query, image_path), on_validated_chart=remember_chart
        )


def public_answer(question: str, answer: AnswerResult) -> dict[str, object]:
    """Only display fields: no chunk IDs, scores, paths or raw chart data."""
    ok = answer.status is AnswerStatus.OK
    return {
        "question": question,
        "status": answer.status.value,
        "tone": "answer"
        if ok
        else "warning"
        if answer.status in (AnswerStatus.ERROR, AnswerStatus.REFUSED)
        else "info",
        "html": _MARKDOWN.render(answer.answer_markdown) if ok else None,
        "text": None if ok else answer.answer_markdown,
        "citations": [
            {
                "id": citation.citation_id,
                "source": citation.source_file,
                "page": None
                if (page := citation.page_label if citation.page_label is not None else citation.page_number) is None
                else str(page),
            }
            for citation in answer.citations
        ],
        "chart_facts": [
            {"label": _FACT_LABELS.get(fact.field, fact.field), "value": str(fact.value)}
            for fact in answer.chart_facts_used
        ],
        "warnings": list(answer.warnings),
    }


def _error(status_code: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status_code)


def create_app(pipeline_factory: Callable[[], ReadingPipeline] = ReadingPipeline) -> FastAPI:
    """Build the app; constructing it loads no config, index or provider."""
    app = FastAPI(title="Human Design Q&A", docs_url=None, redoc_url=None, openapi_url=None)
    charts = ChartSessions()

    @app.middleware("http")
    async def guard_and_secure(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        if request.method == "POST" and request.url.path == "/api/answer":
            length = request.headers.get("content-length")
            if length is None:
                response: Response = _error(411, _RESUBMIT)
            elif not length.isdigit() or int(length) > _MAX_REQUEST_BYTES:
                response = _error(413, _INVALID_IMAGE_SIZE)
            else:
                response = await call_next(request)
        else:
            response = await call_next(request)
        response.headers.update(_SECURITY_HEADERS)
        # Answers are private; the page and assets revalidate so updates load at once.
        response.headers["Cache-Control"] = "no-store" if request.url.path.startswith("/api/") else "no-cache"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default body echoes submitted values; never return them.
        return _error(400, _RESUBMIT)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(_WEB / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/healthz", include_in_schema=False)
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/answer")
    def answer(
        request: Request,
        question: Annotated[str, Form()] = "",
        image: Annotated[UploadFile | None, File()] = None,
    ) -> JSONResponse:
        upload = None
        if image is not None and image.filename:
            upload = ImageUpload(image.filename, image.size if image.size is not None else 0, image.file.read)
        cookie = request.cookies.get(_SESSION_COOKIE)
        session = SessionCharts(charts, cookie if cookie and _SESSION_ID.fullmatch(cookie) else None)
        try:
            result = answer_question(question, upload, new_pipeline=pipeline_factory, charts=session)
            response = JSONResponse({"answer": public_answer(question.strip(), result)})
        except InvalidQuestionError:
            response = _error(400, _INVALID_QUESTION)
        except InvalidUploadError as exc:
            response = _error(400, str(exc))
        except (HybridIndexError, ReadingPipelineError) as exc:
            # These boundaries own sanitized messages with actionable variable names.
            response = _error(500, str(exc))
        except Exception:
            # Provider exceptions and local paths never reach the page or the logs.
            response = _error(500, _UNEXPECTED)
        if session.created and session.session_id is not None:
            response.set_cookie(_SESSION_COOKIE, session.session_id, httponly=True, samesite="strict", path="/")
        return response

    app.mount("/static", StaticFiles(directory=_WEB / "static"), name="static")
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the local Human Design Q&A web app.")
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind (default: this computer only)")
    parser.add_argument("--port", type=int, default=8501, help="port to listen on (default: 8501)")
    args = parser.parse_args(argv)
    print(f"Human Design Q&A: http://{args.host}:{args.port}  (press Ctrl+C to stop)")
    # Access logs would record client addresses for every request; they add nothing here.
    uvicorn.run(create_app(), host=args.host, port=args.port, access_log=False, server_header=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
