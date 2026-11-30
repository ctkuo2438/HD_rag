"""Local chat interface over the focused reading pipeline.

    uv run python scripts/web_app.py   # then open http://127.0.0.1:8501

The page and its assets are static files in scripts/web/. Conversations, their
answers and validated charts are kept in a local SQLite file (--db), scoped to the
browser that created them by an HttpOnly cookie. Uploaded images are never stored.
Each answer request logs one line to stderr with its stage timings and token
counts, never the question, answer, chart or anything identifying the browser.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path, PurePath
from tempfile import TemporaryDirectory
from typing import Annotated, Any

import uvicorn
from fastapi import FastAPI, File, Form, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from markdown_it import MarkdownIt

from human_design.rag.hybrid_index import HybridIndexError
from human_design.reading.chart_context import build_chart_context, definition_groups
from human_design.reading import (
    ChartImageQuestionRequest,
    ChartQuestionRequest,
    KnowledgeQuestionRequest,
    ReadingPipeline,
)
from human_design.reading.conversations import (
    ChartRef,
    Conversation,
    ConversationStore,
    ConversationStoreError,
    Message,
    UnknownConversationError,
)
from human_design.reading.history import MAX_TURNS
from human_design.reading.models import AnswerResult, AnswerStatus, ConversationTurn
from human_design.reading.pipeline import ReadingPipelineError
from human_design.reading.query_builder import InvalidQuestionError, validate_query
from human_design.tracing import RequestTrace, request_trace
from human_design.vision.constants import PLANETARY_FIELDS
from human_design.vision.models import BodyGraphExtractionResult

_WEB = Path(__file__).resolve().parent / "web"
_LOG = logging.getLogger("human_design.web")
_DEFAULT_DB = Path("storage/web_app.sqlite3")
_IMAGE_TYPES = ("png", "jpg", "jpeg", "webp", "gif")
_MAX_UPLOAD_BYTES = 20 * 1024 * 1024
# The image plus the question (2,000 characters, at most 4 UTF-8 bytes each) and form framing.
_MAX_REQUEST_BYTES = _MAX_UPLOAD_BYTES + 64 * 1024
_OWNER_COOKIE = "hd_owner"
_OWNER_ID = re.compile(r"[A-Za-z0-9_-]{43}")
_OWNER_COOKIE_SECONDS = 365 * 24 * 60 * 60
_CONVERSATION_ID = re.compile(r"[A-Za-z0-9_-]{22}")
_BASIC_FIELDS = ("type", "authority", "profile", "strategy", "definition", "not_self_theme", "signature")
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
_UNKNOWN_CONVERSATION = "This conversation no longer exists. Start a new chat."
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
class Owner:
    """The browser asking; its owner ID is created only when something must be saved."""

    store: ConversationStore
    existing: str | None
    created: bool = False

    def id(self) -> str:
        if self.existing is None:
            self.existing = self.store.new_owner()
            self.created = True
        return self.existing


@dataclass(frozen=True)
class Reply:
    conversation: Conversation
    message: Message
    chart: dict[str, Any] | None = None


def _display_name(name: str, suffix: str) -> str:
    """The upload's base name for the conversation's own history, never used as a path."""
    base = re.sub(r"[\x00-\x1f\x7f]", "", PurePath(name.replace("\\", "/")).name).strip()
    return base[:100] or "chart" + suffix


def answer_question(
    query: str,
    upload: ImageUpload | None,
    conversation_id: str | None,
    *,
    owner: Owner,
    store: ConversationStore,
    new_pipeline: Callable[[], ReadingPipeline],
    trace: RequestTrace | None = None,
) -> Reply:
    """Validate the question, the conversation, then the upload, before any pipeline work.

    An upload becomes the conversation's chart once it validates; a later question
    without an upload reuses the conversation's saved chart. Recent turns of the
    conversation go with the question, so follow-ups can refer to earlier answers.
    With the request's trace, the saved answer also keeps its time and token count.
    """
    query = validate_query(query)
    conversation = None
    history: tuple[ConversationTurn, ...] = ()
    if conversation_id is not None:
        owner_id = owner.existing
        conversation = store.conversation(owner_id, conversation_id) if owner_id else None
        if owner_id is None or conversation is None:
            raise UnknownConversationError("Unknown conversation")
        recent = store.messages(owner_id, conversation.id)[-MAX_TURNS:]
        history = tuple(ConversationTurn(message.question, message.answer["markdown"]) for message in recent)

    chart_ref = None
    if upload is not None:
        suffix = PurePath(upload.name).suffix.lower()
        if suffix.lstrip(".") not in _IMAGE_TYPES:
            raise InvalidUploadError(_INVALID_IMAGE_TYPE)
        if not 0 < upload.size <= _MAX_UPLOAD_BYTES:
            raise InvalidUploadError(_INVALID_IMAGE_SIZE)
        image_data = upload.read()
        if not 0 < len(image_data) <= _MAX_UPLOAD_BYTES:
            raise InvalidUploadError(_INVALID_IMAGE_SIZE)
        digest = sha256(image_data).hexdigest()
        name = _display_name(upload.name, suffix)
        saved = store.chart(owner.existing, digest) if owner.existing else None
        if saved is not None:
            chart_ref = ChartRef(digest, name)
            result = new_pipeline().answer_chart_question(ChartQuestionRequest(query, saved, history))
        else:
            validated: list[ChartRef] = []

            def remember_chart(chart: BodyGraphExtractionResult) -> None:
                # Saved before answering, so a later retrieval or generation failure keeps it.
                store.save_chart(owner.id(), digest, chart)
                validated.append(ChartRef(digest, name))

            # Never use the uploaded name as a destination. The private temporary copy
            # exists only for the image facade call and is removed even on failure.
            with TemporaryDirectory(prefix="hd-bodygraph-") as directory:
                image_path = Path(directory) / ("bodygraph" + suffix)
                image_path.write_bytes(image_data)
                result = new_pipeline().answer_chart_image_question(
                    ChartImageQuestionRequest(query, image_path, history), on_validated_chart=remember_chart
                )
            chart_ref = validated[0] if validated else None
    elif conversation is not None and conversation.chart_digest is not None:
        saved = store.chart(owner.id(), conversation.chart_digest)
        if saved is None:
            raise ConversationStoreError("The saved chart is no longer available; upload the chart again")
        result = new_pipeline().answer_chart_question(ChartQuestionRequest(query, saved, history))
    else:
        result = new_pipeline().answer_knowledge_question(KnowledgeQuestionRequest(query, history))

    answer = stored_answer(result, None if trace is None else answer_usage(trace))
    saved_conversation = store.add_message(owner.id(), conversation_id, query, answer, chart=chart_ref)
    message = Message(query, None if chart_ref is None else chart_ref.name, answer, saved_conversation.updated_at)
    return Reply(saved_conversation, message, conversation_chart(store, owner.id(), saved_conversation))


def conversation_view(store: ConversationStore, owner_id: str, conversation: Conversation) -> dict[str, Any]:
    """A conversation with its messages and saved chart, for reopening it."""
    view: dict[str, Any] = {
        "conversation": public_conversation(conversation),
        "messages": [public_message(m) for m in store.messages(owner_id, conversation.id)],
        "chart": None,
        "chart_error": None,
    }
    try:
        view["chart"] = conversation_chart(store, owner_id, conversation)
    except ConversationStoreError as exc:
        # The history still opens, and the page says why the chart is missing.
        view["chart_error"] = str(exc)
    return view


def conversation_chart(store: ConversationStore, owner_id: str, conversation: Conversation) -> dict[str, Any] | None:
    """The saved chart of a conversation, summarized for the page, or None without one."""
    if conversation.chart_digest is None or conversation.chart_name is None:
        return None
    chart = store.chart(owner_id, conversation.chart_digest)
    return None if chart is None else chart_summary(conversation.chart_name, chart)


def chart_summary(name: str, chart: BodyGraphExtractionResult) -> dict[str, Any]:
    """The facts the model can use for this chart, grouped for display.

    Built from the same projection as the prompt, so values the rules could not
    derive, such as an unresolved Authority, are left out here too.
    """
    facts = build_chart_context(chart).facts

    def values(field: str) -> list[Any]:
        return [fact.value for fact in facts if fact.field == field]

    activations = {
        column: [
            {"planet": planet.replace("_", " ").title(), "value": f"{activation.gate}.{activation.line}"}
            for planet in PLANETARY_FIELDS
            if (activation := getattr(getattr(chart.raw_vision, column), planet)) is not None
        ]
        for column in ("personality", "design")
    }
    return {
        "name": name,
        "basics": [
            {"label": _FACT_LABELS[fact.field], "value": str(fact.value)}
            for field in _BASIC_FIELDS
            for fact in facts
            if fact.field == field
        ],
        "definition_groups": [
            {"centers": list(centers), "channels": list(channels)}
            for centers, channels in definition_groups(chart.derived_chart_data.active_channels)
        ],
        "channels": values("active_channel"),
        "defined_centers": values("defined_center"),
        "undefined_centers": values("undefined_center"),
        "gates": values("active_gate"),
        "activations": activations,
    }


def answer_usage(trace: RequestTrace) -> dict[str, Any] | None:
    """The answer's time so far and OpenAI tokens; None when no stage ran, as for needs_focus."""
    if not trace.stages:
        return None
    return {"seconds": round(trace.elapsed(), 3), "tokens": trace.total_tokens()}


def usage_text(usage: dict[str, Any] | None) -> str | None:
    """For example "12.3 s · 6,800 tokens"; the token part is left out when no reply reported counts."""
    if usage is None:
        return None
    text = f"{usage['seconds']:.1f} s"
    tokens = usage["tokens"]
    if tokens is not None:
        text += f" · {tokens:,} token{'' if tokens == 1 else 's'}"
    return text


def stored_answer(answer: AnswerResult, usage: dict[str, Any] | None = None) -> dict[str, Any]:
    """Only display fields: no chunk IDs, scores, paths or raw chart data."""
    return {
        "status": answer.status.value,
        "markdown": answer.answer_markdown,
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
        "chart_facts": [{"field": fact.field, "value": str(fact.value)} for fact in answer.chart_facts_used],
        "warnings": list(answer.warnings),
        "resolved_question": answer.resolved_question,
        "usage": usage,
    }


def display_answer(answer: dict[str, Any]) -> dict[str, Any]:
    """Render a stored answer for the page: Markdown as safe HTML for answers, plain text otherwise."""
    status = answer["status"]
    ok = status == AnswerStatus.OK.value
    warning = status in (AnswerStatus.ERROR.value, AnswerStatus.REFUSED.value)
    return {
        "status": status,
        "tone": "answer" if ok else "warning" if warning else "info",
        "html": _MARKDOWN.render(answer["markdown"]) if ok else None,
        "text": None if ok else answer["markdown"],
        "citations": answer["citations"],
        "chart_facts": [
            {"label": _FACT_LABELS.get(fact["field"], fact["field"]), "value": fact["value"]}
            for fact in answer["chart_facts"]
        ],
        "warnings": answer["warnings"],
        # Answers saved before follow-ups were restated have no resolved question,
        # and answers saved before timing was recorded have no usage.
        "resolved_question": answer.get("resolved_question"),
        "usage": usage_text(answer.get("usage")),
    }


def public_conversation(conversation: Conversation) -> dict[str, Any]:
    return {
        "id": conversation.id,
        "title": conversation.title,
        "chart_name": conversation.chart_name,
        "updated_at": conversation.updated_at,
    }


def public_message(message: Message) -> dict[str, Any]:
    return {"question": message.question, "chart_name": message.chart_name, "answer": display_answer(message.answer)}


def _error(status_code: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status_code)


def _size_error(request: Request) -> JSONResponse | None:
    """Reject an answer request whose size is missing or too large before its form is parsed."""
    if request.method != "POST" or request.url.path != "/api/answer":
        return None
    length = request.headers.get("content-length")
    if length is None:
        return _error(411, _RESUBMIT)
    if not length.isdigit() or int(length) > _MAX_REQUEST_BYTES:
        return _error(413, _INVALID_IMAGE_SIZE)
    return None


def _remember_owner(response: Response, owner: Owner) -> None:
    """Send a newly created owner ID as a long-lived cookie the page's scripts cannot read."""
    if owner.created and owner.existing is not None:
        response.set_cookie(
            _OWNER_COOKIE,
            owner.existing,
            max_age=_OWNER_COOKIE_SECONDS,
            httponly=True,
            samesite="strict",
            path="/",
        )


def _answer_response(
    question: str,
    upload: ImageUpload | None,
    conversation_id: str,
    *,
    owner: Owner,
    store: ConversationStore,
    new_pipeline: Callable[[], ReadingPipeline],
) -> JSONResponse:
    answer_status = None
    with request_trace() as trace:
        try:
            if conversation_id and _CONVERSATION_ID.fullmatch(conversation_id) is None:
                raise UnknownConversationError("Unknown conversation")
            reply = answer_question(
                question,
                upload,
                conversation_id or None,
                owner=owner,
                store=store,
                new_pipeline=new_pipeline,
                trace=trace,
            )
            answer_status = reply.message.answer["status"]
            response = JSONResponse(
                {
                    "conversation": public_conversation(reply.conversation),
                    "message": public_message(reply.message),
                    "chart": reply.chart,
                }
            )
        except InvalidQuestionError:
            response = _error(400, _INVALID_QUESTION)
        except InvalidUploadError as exc:
            response = _error(400, str(exc))
        except UnknownConversationError:
            response = _error(404, _UNKNOWN_CONVERSATION)
        except (HybridIndexError, ReadingPipelineError, ConversationStoreError) as exc:
            # These boundaries own sanitized messages with actionable variable names.
            response = _error(500, str(exc))
        except Exception:
            # Provider exceptions and local paths never reach the page or the logs.
            response = _error(500, _UNEXPECTED)
    _log_answer(response.status_code, answer_status, trace)
    return response


def _log_answer(http_status: int, answer_status: str | None, trace: RequestTrace) -> None:
    """One JSON line of statuses, stage timings and token counts; failed stages name only the error class."""
    record: dict[str, object] = {"http": http_status}
    if answer_status is not None:
        record["status"] = answer_status
    record.update(trace.summary())
    level = logging.WARNING if http_status >= 500 else logging.INFO
    _LOG.log(level, "answer %s", json.dumps(record, separators=(",", ":")))


def create_app(store: ConversationStore, pipeline_factory: Callable[[], ReadingPipeline] = ReadingPipeline) -> FastAPI:
    """Build the app; constructing it loads no config, index or provider."""
    app = FastAPI(title="Human Design Q&A", docs_url=None, redoc_url=None, openapi_url=None)

    def owner_of(request: Request) -> Owner:
        # Only IDs this store issued are accepted, so a cookie chosen by someone
        # else never attaches to another browser's history.
        cookie = request.cookies.get(_OWNER_COOKIE)
        valid = cookie is not None and _OWNER_ID.fullmatch(cookie) is not None and store.has_owner(cookie)
        return Owner(store, cookie if valid else None)

    def owned(request: Request, conversation_id: str) -> tuple[str, Conversation] | None:
        """The owner ID and conversation, when this browser owns that conversation."""
        owner_id = owner_of(request).existing
        if owner_id is None or _CONVERSATION_ID.fullmatch(conversation_id) is None:
            return None
        conversation = store.conversation(owner_id, conversation_id)
        return None if conversation is None else (owner_id, conversation)

    @app.middleware("http")
    async def guard_and_secure(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        response = _size_error(request) or await call_next(request)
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

    @app.get("/api/conversations")
    def list_conversations(request: Request) -> dict[str, Any]:
        owner = owner_of(request)
        conversations = store.conversations(owner.existing) if owner.existing else ()
        return {"conversations": [public_conversation(c) for c in conversations]}

    @app.get("/api/conversations/{conversation_id}")
    def read_conversation(request: Request, conversation_id: str) -> JSONResponse:
        found = owned(request, conversation_id)
        if found is None:
            return _error(404, _UNKNOWN_CONVERSATION)
        return JSONResponse(conversation_view(store, *found))

    @app.delete("/api/conversations/{conversation_id}")
    def delete_conversation(request: Request, conversation_id: str) -> Response:
        found = owned(request, conversation_id)
        if found is None:
            return _error(404, _UNKNOWN_CONVERSATION)
        owner_id, conversation = found
        store.delete_conversation(owner_id, conversation.id)
        return Response(status_code=204)

    @app.post("/api/answer")
    def answer(
        request: Request,
        question: Annotated[str, Form()] = "",
        image: Annotated[UploadFile | None, File()] = None,
        conversation_id: Annotated[str, Form()] = "",
    ) -> JSONResponse:
        upload = None
        if image is not None and image.filename:
            upload = ImageUpload(image.filename, image.size if image.size is not None else 0, image.file.read)
        owner = owner_of(request)
        response = _answer_response(
            question, upload, conversation_id, owner=owner, store=store, new_pipeline=pipeline_factory
        )
        _remember_owner(response, owner)
        return response

    app.mount("/static", StaticFiles(directory=_WEB / "static"), name="static")
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the local Human Design Q&A web app.")
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind (default: this computer only)")
    parser.add_argument("--port", type=int, default=8501, help="port to listen on (default: 8501)")
    parser.add_argument(
        "--db",
        type=Path,
        default=_DEFAULT_DB,
        help=f"SQLite file for conversations and parsed charts (default: {_DEFAULT_DB})",
    )
    args = parser.parse_args(argv)
    store = ConversationStore(args.db)
    handler = logging.StreamHandler()  # stderr, next to uvicorn's own messages
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    _LOG.addHandler(handler)
    _LOG.setLevel(logging.INFO)
    _LOG.propagate = False
    print(f"Human Design Q&A: http://{args.host}:{args.port}  (press Ctrl+C to stop)")
    # Access logs would record client addresses for every request; they add nothing here.
    uvicorn.run(create_app(store), host=args.host, port=args.port, access_log=False, server_header=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
