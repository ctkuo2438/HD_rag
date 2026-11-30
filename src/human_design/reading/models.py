"""Frozen request, chart, prompt, and public output models for focused Q&A."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TypeVar

from human_design.rag.models import JsonScalar, RetrievedChunk
from human_design.vision.models import BodyGraphExtractionResult


_T = TypeVar("_T")
_ABSOLUTE_PATH_IN_TEXT = re.compile(
    r"\bfile://|(?<![\w:/\\])(?:[A-Za-z]:[\\/]|[\\/])[^\s<>\"']+",
    re.IGNORECASE,
)
_INLINE_PROSE_WORDS = re.compile(
    r"(?P<opening>\*{1,3}|_{1,3}|`+|[\"'“‘「『])"
    r"(?P<words>\w+(?:[ /.'’-]+\w+)*)"
    r"(?P<closing>\*{1,3}|_{1,3}|`+|[\"'”’」』])"
)
_PROSE_QUOTE_PAIRS = {"“": "”", "‘": "’", "「": "」", "『": "』"}
# Rendered Markdown fetches images and follows links outside the citation UI, so
# untrusted passages could steer an answer into leaking data through a URL. Answers
# cite only by bracket ID. Inline images use "](" and reference images need a
# definition, so these patterns cover images as well as links and URLs.
_UNSAFE_MARKDOWN = re.compile(
    r"\]\("  # inline link or image destination
    r"|^ {0,3}\[[^\]\n]+\]:\s*\S+[ \t]*(?:[\"'(].*)?$"  # link reference definition
    r"|<[A-Za-z][A-Za-z0-9+.-]{1,31}:[^\s<>]*>"  # autolink
    r"|\b(?:https?|ftp)://|\bwww\.",  # bare URLs that GitHub-flavored Markdown links
    re.IGNORECASE | re.MULTILINE,
)


class UnsafeMarkdownError(ValueError):
    """Public answer Markdown contains a link, image, or URL; the text is never echoed."""


@dataclass(frozen=True)
class ConversationTurn:
    """An earlier question and the answer shown for it: untrusted context, never evidence."""

    question: str
    answer: str

    def __post_init__(self) -> None:
        if not isinstance(self.question, str) or not isinstance(self.answer, str):
            raise TypeError("question and answer must be strings")


@dataclass(frozen=True)
class KnowledgeQuestionRequest:
    """A focused knowledge question without chart context."""

    query: str
    history: tuple[ConversationTurn, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.query, str):
            raise TypeError("query must be a string")
        object.__setattr__(self, "history", _typed_tuple(self.history, ConversationTurn, "history"))


@dataclass(frozen=True)
class ChartImageQuestionRequest:
    """Outer entry: run Phase 2 before constructing a ChartQuestionRequest."""

    query: str
    bodygraph_image: Path
    history: tuple[ConversationTurn, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.query, str):
            raise TypeError("query must be a string")
        if not isinstance(self.bodygraph_image, Path):
            raise TypeError("bodygraph_image must be a Path")
        object.__setattr__(self, "history", _typed_tuple(self.history, ConversationTurn, "history"))


@dataclass(frozen=True)
class ChartQuestionRequest:
    """Chart Q&A core entry using a parsed and validated Phase 2 result."""

    query: str
    bodygraph_result: BodyGraphExtractionResult
    history: tuple[ConversationTurn, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.query, str):
            raise TypeError("query must be a string")
        if not isinstance(self.bodygraph_result, BodyGraphExtractionResult):
            raise TypeError("bodygraph_result must be BodyGraphExtractionResult")
        object.__setattr__(self, "history", _typed_tuple(self.history, ConversationTurn, "history"))


@dataclass(frozen=True)
class ChartFact:
    """One scalar chart fact; source_path is a Phase 2 field path, never a file.

    List members use stable selectors, e.g. active_gates[gate=42], so each path
    continues to identify the same fact after selecting or ordering facts.
    """

    field: str
    value: JsonScalar
    source_path: str

    def __post_init__(self) -> None:
        if not isinstance(self.field, str):
            raise TypeError("field must be a string")
        if self.value is not None and type(self.value) not in (str, int, float, bool):
            raise TypeError("value must be a JSON scalar")
        if isinstance(self.value, float) and not math.isfinite(self.value):
            raise ValueError("value must be finite")
        if not isinstance(self.source_path, str) or not re.fullmatch(
            r"(?:derived_chart_data|raw_vision)\.[a-z_]+(?:\.[a-z_]+)*"
            r"(?:\[[a-z_]+=[A-Za-z0-9 _.-]+\])?",
            self.source_path,
        ):
            raise ValueError("source_path must be a non-empty Phase 2 model-field path")
        _reject_absolute_paths(asdict(self))


@dataclass(frozen=True)
class ChartContext:
    """Normalized chart facts and safe validation warnings only."""

    facts: tuple[ChartFact, ...] = field(default_factory=tuple)
    validation_warnings: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        facts = _typed_tuple(self.facts, ChartFact, "facts")
        if len({fact.source_path for fact in facts}) != len(facts):
            raise ValueError("facts must have unique source_path values")
        object.__setattr__(self, "facts", facts)
        object.__setattr__(
            self,
            "validation_warnings",
            _typed_tuple(
                self.validation_warnings,
                str,
                "validation_warnings",
            ),
        )
        _reject_absolute_paths(asdict(self))


@dataclass(frozen=True)
class PromptSource:
    """One final source; passage text is data, while provenance stays path-checked."""

    citation_id: str
    chunk: RetrievedChunk

    def __post_init__(self) -> None:
        if not isinstance(self.citation_id, str):
            raise TypeError("citation_id must be a string")
        if not isinstance(self.chunk, RetrievedChunk):
            raise TypeError("chunk must be RetrievedChunk")
        provenance = asdict(self)
        del provenance["chunk"]["text"]
        _reject_absolute_paths(provenance)


@dataclass(frozen=True)
class PromptContext:
    """Question, selected facts, final sources and recent turns; no image or provider state.

    resolved_question restates a follow-up with its references resolved, when that
    differs from the question; retrieval and fact selection used it.
    """

    user_question: str
    chart_facts: tuple[ChartFact, ...] = field(default_factory=tuple)
    sources: tuple[PromptSource, ...] = field(default_factory=tuple)
    history: tuple[ConversationTurn, ...] = field(default_factory=tuple)
    resolved_question: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.user_question, str):
            raise TypeError("user_question must be a string")
        if self.resolved_question is not None and not isinstance(self.resolved_question, str):
            raise TypeError("resolved_question must be a string or None")
        object.__setattr__(self, "history", _typed_tuple(self.history, ConversationTurn, "history"))
        object.__setattr__(
            self,
            "chart_facts",
            _typed_tuple(
                self.chart_facts,
                ChartFact,
                "chart_facts",
            ),
        )
        object.__setattr__(self, "sources", _typed_tuple(self.sources, PromptSource, "sources"))
        # Question/passage text is untrusted data, escaped by the renderer. The
        # typed ChartFact/PromptSource boundaries validate structured provenance.


@dataclass(frozen=True)
class SourceCitation:
    """Public display provenance only: no passage, relative path, metadata, or scores."""

    citation_id: str
    chunk_id: str
    source_file: str
    document_title: str | None = None
    page_label: str | None = None
    page_number: int | None = None

    def __post_init__(self) -> None:
        for name in ("citation_id", "chunk_id", "source_file"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be a string")
        for name in ("document_title", "page_label"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"{name} must be a string or None")
        if self.page_number is not None and type(self.page_number) is not int:
            raise TypeError("page_number must be an integer or None")
        if (
            not self.source_file.strip()
            or self.source_file in {".", ".."}
            or "/" in self.source_file
            or "\\" in self.source_file
        ):
            raise ValueError("source_file must be a safe basename")
        _reject_absolute_paths(asdict(self))


class AnswerStatus(StrEnum):
    """Focused Q&A outcomes; REFUSED is reserved for an explicit pipeline refusal."""

    OK = "ok"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    INVALID_CHART = "invalid_chart"
    NEEDS_FOCUS = "needs_focus"
    REFUSED = "refused"
    ERROR = "error"


@dataclass(frozen=True)
class AnswerResult:
    """Public answer with cited sources and used facts, without retrieval internals."""

    status: AnswerStatus
    answer_markdown: str
    citations: tuple[SourceCitation, ...] = field(default_factory=tuple)
    chart_facts_used: tuple[ChartFact, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)
    # The follow-up restated with its references resolved, shown so users see what was answered.
    resolved_question: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", AnswerStatus(self.status))
        if not isinstance(self.answer_markdown, str):
            raise TypeError("answer_markdown must be a string")
        if self.resolved_question is not None and not isinstance(self.resolved_question, str):
            raise TypeError("resolved_question must be a string or None")
        object.__setattr__(
            self,
            "citations",
            _typed_tuple(
                self.citations,
                SourceCitation,
                "citations",
            ),
        )
        object.__setattr__(
            self,
            "chart_facts_used",
            _typed_tuple(
                self.chart_facts_used,
                ChartFact,
                "chart_facts_used",
            ),
        )
        object.__setattr__(self, "warnings", _typed_tuple(self.warnings, str, "warnings"))
        path_check = asdict(self)
        # Like the question itself, the restated question is user text, not provenance.
        del path_check["resolved_question"]
        path_check["answer_markdown"] = _markdown_path_check_text(self.answer_markdown)
        path_check["warnings"] = [_markdown_path_check_text(warning) for warning in self.warnings]
        _reject_absolute_paths(path_check)
        if _UNSAFE_MARKDOWN.search(self.answer_markdown):
            raise UnsafeMarkdownError("answer_markdown must not contain links, images, or URLs")


def _typed_tuple(values: Iterable[_T], item_type: type[_T], name: str) -> tuple[_T, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be an iterable of {item_type.__name__}")
    result = tuple(values)
    if any(not isinstance(item, item_type) for item in result):
        raise TypeError(f"{name} must contain only {item_type.__name__} values")
    return result


def _markdown_path_check_text(text: str) -> str:
    """Unwrap quoted/formatted words only in the prose path-check copy.

    **yes**/**no** and “yes”/response are prose, not filesystem roots. Match
    paired delimiters and repeat for nested quotes/emphasis. Leading roots,
    drive colons and backslashes remain excluded from the word pattern.
    Public text is unchanged; structured provenance keeps the strict guard.
    """

    def unwrap(match: re.Match[str]) -> str:
        opening = match["opening"]
        if match["closing"] == _PROSE_QUOTE_PAIRS.get(opening, opening):
            return match["words"]
        return match[0]

    while True:
        unwrapped = _INLINE_PROSE_WORDS.sub(unwrap, text)
        if unwrapped == text:
            return text
        text = unwrapped


def _reject_absolute_paths(value: object, name: str = "context") -> None:
    """Reject filesystem provenance at prompt/public model boundaries on any OS."""
    if isinstance(value, str):
        normalized = value.strip()
        if (
            PurePosixPath(normalized).is_absolute()
            or PureWindowsPath(normalized).anchor
            or normalized.lower().startswith("file:")
            or _ABSOLUTE_PATH_IN_TEXT.search(normalized)
        ):
            raise ValueError(f"{name} must not contain an absolute filesystem path")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _reject_absolute_paths(key, "metadata key")
            _reject_absolute_paths(item, str(key))
    elif isinstance(value, (tuple, list)):
        for item in value:
            _reject_absolute_paths(item, name)
