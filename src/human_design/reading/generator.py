"""One structured Responses request with locally validated evidence references."""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Sequence
from typing import Protocol, TypedDict, cast

from human_design.rag.config import AppConfig
from human_design.reading.models import (
    AnswerResult,
    AnswerStatus,
    ConversationTurn,
    PromptContext,
    UnsafeMarkdownError,
    _markdown_path_check_text,
    _reject_absolute_paths,
)
from human_design.reading.prompt import build_source_citations, render_reading_prompt, render_rewrite_prompt
from human_design.reading.query_builder import InvalidQuestionError, validate_query
from human_design.tracing import record_usage


class GenerationError(ValueError):
    """Project-owned message/code only; never include provider text or payloads."""

    def __init__(self, message: str, *, code: str = "generation_error") -> None:
        super().__init__(message)
        self.code = code


class GenerationValidationError(GenerationError):
    """The sole response failed local validation; no repair request is made."""


class _Response(Protocol):
    status: str
    output_text: str


class _Responses(Protocol):
    def create(self, **kwargs: object) -> _Response: ...


class _Client(Protocol):
    responses: _Responses

    def close(self) -> None: ...


class _AnswerPayload(TypedDict):
    answer_markdown: str
    used_source_ids: list[str]
    used_chart_fact_paths: list[str]
    limitations: list[str]


_SCHEMA = {
    "type": "object",
    "properties": {
        "answer_markdown": {"type": "string"},
        "used_source_ids": {"type": "array", "items": {"type": "string"}},
        "used_chart_fact_paths": {"type": "array", "items": {"type": "string"}},
        "limitations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answer_markdown", "used_source_ids", "used_chart_fact_paths", "limitations"],
    "additionalProperties": False,
}
_REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"standalone_question": {"type": "string"}},
    "required": ["standalone_question"],
    "additionalProperties": False,
}
# One bracket may group S-prefixed tokens with commas or semicolons, e.g. [S1, S2].
_CITATION_GROUP = re.compile(r"(?<!\\)\[(S[^\[\]\s,;]*(?:\s*[,;]\s*S[^\[\]\s,;]*)*)\]")
# Headings, page labels and short phrases repeated verbatim are not passage leaks,
# and the prompt allows short quotations; only longer final passages are checked.
_MIN_ECHOED_PASSAGE_CHARACTERS = 80


def _validate_config(config: AppConfig, client: _Client | None) -> None:
    # This marker is an internal Python test hook, never a config/request option.
    offline_fake = client is not None and getattr(client, "_test_only", False) is True
    if not offline_fake:
        if config.real_generation is not True:
            raise GenerationError("Enable HD_RAG_REAL_GENERATION=1 for real generation", code="configuration")
        if not isinstance(config.openai_api_key, str) or not config.openai_api_key.strip():
            raise GenerationError("Real generation requires OPENAI_API_KEY", code="configuration")
    if not isinstance(config.generation_model, str) or not config.generation_model.strip():
        raise GenerationError("Generation requires HD_RAG_GENERATION_MODEL", code="configuration")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate structured field")
        result[key] = value
    return result


def _invalid_constant(value: str) -> object:
    raise ValueError("Invalid JSON constant")


def _parse_response(response: _Response) -> _AnswerPayload:
    code = "structured_output"
    try:
        if response.status != "completed":
            code = "incomplete_response"
            raise ValueError("Incomplete response")
        if not isinstance(response.output_text, str):
            raise ValueError("Invalid output type")
        payload = json.loads(response.output_text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
        if not isinstance(payload, dict) or set(payload) != set(_SCHEMA["required"]):
            raise ValueError("Invalid fields")
        if not isinstance(payload["answer_markdown"], str) or not payload["answer_markdown"].strip():
            raise ValueError("Blank answer")
        for name in ("used_source_ids", "used_chart_fact_paths", "limitations"):
            if not isinstance(payload[name], list) or any(not isinstance(v, str) for v in payload[name]):
                raise ValueError("Invalid field type")
    except Exception:
        # JSON/SDK errors can retain the complete private response in their text.
        message = (
            "Generation response did not complete"
            if code == "incomplete_response"
            else "Generation returned invalid structured output"
        )
        raise GenerationValidationError(message, code=code) from None
    return cast(_AnswerPayload, payload)


def _cited_ids(answer: str) -> set[str]:
    """Return every bracket-cited token, splitting grouped citations such as [S1, S2]."""
    return {part.strip() for group in _CITATION_GROUP.findall(answer) for part in re.split(r"[,;]", group)}


def _private_echo(value: str, context: PromptContext, config: AppConfig, rendered: str) -> bool:
    private_values = [config.openai_api_key, config.cohere_api_key, rendered]
    passages = (source.chunk.text.strip() for source in context.sources)
    private_values.extend(text for text in passages if len(text) >= _MIN_ECHOED_PASSAGE_CHARACTERS)
    return any(private and private in value for private in private_values)


def _validated_answer(
    payload: _AnswerPayload,
    context: PromptContext,
    config: AppConfig,
    rendered: str,
) -> AnswerResult:
    supplied_ids = {source.citation_id for source in context.sources}
    used_ids = set(payload["used_source_ids"])
    if not used_ids <= supplied_ids:
        raise GenerationValidationError("Generation referenced an unknown source ID", code="unknown_source")
    used_paths = set(payload["used_chart_fact_paths"])
    if not used_paths <= {fact.source_path for fact in context.chart_facts}:
        raise GenerationValidationError("Generation referenced an unsupplied chart fact", code="unknown_chart_fact")
    answer = payload["answer_markdown"]
    cited_ids = _cited_ids(answer)
    if not cited_ids:
        raise GenerationValidationError(
            "Generation requires valid supplied bracket citations", code="missing_citations"
        )
    if not cited_ids <= supplied_ids:
        raise GenerationValidationError("Generation referenced an unknown bracket citation", code="unknown_citation")
    if not cited_ids <= used_ids:
        raise GenerationValidationError(
            "Every bracket citation must be listed in used_source_ids", code="unlisted_citation"
        )
    if _private_echo(answer, context, config, rendered):
        raise GenerationValidationError("Generation returned private evidence or credentials", code="private_output")

    warnings = []
    for limitation in payload["limitations"]:
        try:
            _reject_absolute_paths(_markdown_path_check_text(limitation))
            if _private_echo(limitation, context, config, rendered):
                raise ValueError("Private limitation")
        except ValueError:
            limitation = "A private provider limitation was omitted."
        if limitation.strip() and limitation not in warnings:
            warnings.append(limitation)
    if used_ids - cited_ids:
        warnings.append("Unused source IDs were omitted from public citations.")
    try:
        return AnswerResult(
            status=AnswerStatus.OK,
            answer_markdown=answer,
            citations=tuple(c for c in build_source_citations(context) if c.citation_id in cited_ids),
            chart_facts_used=tuple(f for f in context.chart_facts if f.source_path in used_paths),
            warnings=tuple(warnings),
        )
    except UnsafeMarkdownError:
        raise GenerationValidationError("Generation returned links, images, or URLs", code="unsafe_markdown") from None
    except (TypeError, ValueError):
        raise GenerationValidationError("Generation returned unsafe public output", code="private_output") from None


def _structured_request(
    config: AppConfig,
    client: _Client | None,
    rendered: str,
    *,
    name: str,
    schema: dict[str, object],
    label: str,
) -> _Response:
    """Send one strict-schema Responses request; injected clients stay caller-owned."""
    owned = client is None
    if owned:
        try:
            from openai import OpenAI

            # The SDK client provides the responses.create/close subset this module uses;
            # its overloaded create() signature is wider than the local protocol.
            client = cast(_Client, OpenAI(api_key=config.openai_api_key, max_retries=0))
        except Exception:
            raise GenerationError(
                f"Unable to initialize the {label.lower()} provider", code="provider_initialization"
            ) from None
    assert client is not None
    try:
        response = client.responses.create(
            model=config.generation_model,
            input=rendered,
            store=False,
            text={"format": {"type": "json_schema", "name": name, "strict": True, "schema": schema}},
        )
    except Exception as exc:
        # SDK status_code is useful; message/body/code/param can contain private data.
        status = getattr(exc, "status_code", None)
        detail = f" (HTTP {status})" if type(status) is int and 400 <= status <= 599 else ""
        raise GenerationError(f"{label} provider request failed{detail}", code="provider_request") from None
    finally:
        if owned:
            # Cleanup failures must not disclose provider state or cause retries.
            with contextlib.suppress(Exception):
                client.close()
    # Recorded before parsing: an incomplete or invalid response is billed too.
    record_usage(config.generation_model, getattr(response, "usage", None))
    return response


def _parse_rewrite(response: _Response, config: AppConfig) -> str:
    try:
        if response.status != "completed" or not isinstance(response.output_text, str):
            raise ValueError("Incomplete response")
        payload = json.loads(response.output_text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
        if not isinstance(payload, dict) or set(payload) != {"standalone_question"}:
            raise ValueError("Invalid fields")
        question = validate_query(payload["standalone_question"])
        if any(key and key in question for key in (config.openai_api_key, config.cohere_api_key)):
            raise ValueError("Private output")
    except (ValueError, TypeError, InvalidQuestionError):
        # Never echo the response: it can contain private conversation text.
        raise GenerationValidationError(
            "Follow-up rewrite returned an invalid question", code="rewrite_output"
        ) from None
    return question


def rewrite_question(
    question: str,
    history: Sequence[ConversationTurn],
    config: AppConfig,
    *,
    client: _Client | None = None,
) -> str:
    """Restate a follow-up as a standalone question, using one structured request.

    Without earlier turns the question is returned unchanged and nothing is sent.
    The same opt-in, model and key as answer generation apply.
    """
    question = validate_query(question)
    if not history:
        return question
    _validate_config(config, client)
    rendered = render_rewrite_prompt(question, history)
    response = _structured_request(
        config, client, rendered, name="standalone_question", schema=_REWRITE_SCHEMA, label="Follow-up rewrite"
    )
    return _parse_rewrite(response, config)


def generate_answer(
    prompt_context: PromptContext,
    config: AppConfig,
    *,
    client: _Client | None = None,
) -> AnswerResult:
    """Generate once, or return insufficient evidence before rendering/provider work.

    Injected clients are caller-owned. Only Python test doubles explicitly marked
    ``_test_only = True`` can run offline; no user request/config enables that hook.
    Real SDK retries are disabled so validation/failure never causes another call.
    """
    validate_query(prompt_context.user_question)
    if not prompt_context.sources:
        return AnswerResult(
            AnswerStatus.INSUFFICIENT_EVIDENCE, "There is insufficient retrieved evidence to answer this question."
        )
    _validate_config(config, client)
    rendered = render_reading_prompt(prompt_context)
    response = _structured_request(
        config, client, rendered, name="human_design_answer", schema=_SCHEMA, label="Generation"
    )
    return _validated_answer(_parse_response(response), prompt_context, config, rendered)
