"""Assemble final evidence and render escaped data using a packaged grounded prompt."""

from collections.abc import Sequence
from dataclasses import replace
from html import escape
from importlib.resources import files

from human_design.rag.models import RetrievedChunk
from human_design.reading.models import (
    ChartFact,
    ConversationTurn,
    PromptContext,
    PromptSource,
    SourceCitation,
    _reject_absolute_paths,
)
from human_design.reading.query_builder import validate_query


_PROMPT_RESOURCE = "human_design_answer.txt"
_REWRITE_RESOURCE = "standalone_question.txt"


def _load_prompt(name: str, label: str) -> str:
    resource = files("human_design.reading") / "prompts" / name
    if not resource.is_file():
        raise FileNotFoundError(f"{label} prompt not found: {name}")
    return resource.read_text(encoding="utf-8")


def load_reading_prompt() -> str:
    return _load_prompt(_PROMPT_RESOURCE, "Reading answer")


def load_rewrite_prompt() -> str:
    return _load_prompt(_REWRITE_RESOURCE, "Follow-up rewrite")


def _render_turns(turns: Sequence[ConversationTurn]) -> str:
    """Earlier turns as escaped data, oldest first."""
    return "\n".join(
        f"  <turn>\n    <question>{escape(turn.question, quote=True)}</question>\n"
        f"    <answer>{escape(turn.answer, quote=True)}</answer>\n  </turn>"
        for turn in turns
    )


def render_rewrite_prompt(question: str, history: Sequence[ConversationTurn]) -> str:
    """The prompt that restates a follow-up as a standalone question."""
    validate_query(question)
    return load_rewrite_prompt().format(conversation=_render_turns(history), question=escape(question, quote=True))


def _safe_chunk(chunk: RetrievedChunk) -> RetrievedChunk:
    public = {}
    for name in ("document_title", "page_label"):
        value = getattr(chunk, name)
        try:
            _reject_absolute_paths(value, name)
        except ValueError:
            value = None
        public[name] = value
    # Keep the canonical chunk/provenance, but no arbitrary local/provider metadata.
    return replace(chunk, **public, metadata={})


def _require_final_sources(context: PromptContext) -> None:
    if not context.sources:
        raise ValueError("A generation-bound prompt requires at least one final source")
    if [s.citation_id for s in context.sources] != [f"S{i}" for i in range(1, len(context.sources) + 1)]:
        raise ValueError("Prompt citation IDs must follow final source order: S1, S2, ...")


def build_prompt_context(
    user_question: str,
    selected_facts: Sequence[ChartFact],
    final_chunks: Sequence[RetrievedChunk],
    *,
    history: Sequence[ConversationTurn] = (),
    resolved_question: str | None = None,
) -> PromptContext:
    """Accept only Task 36 selected facts and sources already selected after fusion/reranking."""
    validate_query(user_question)
    if resolved_question is not None:
        validate_query(resolved_question)
    context = PromptContext(
        user_question,
        tuple(selected_facts),
        tuple(PromptSource(f"S{index}", _safe_chunk(chunk)) for index, chunk in enumerate(final_chunks, 1)),
        tuple(history),
        resolved_question,
    )
    _require_final_sources(context)
    return context


def build_source_citations(context: PromptContext) -> tuple[SourceCitation, ...]:
    """Project only public display fields, never paths, passages, diagnostics, or scores."""
    _require_final_sources(context)
    return tuple(
        SourceCitation(
            source.citation_id,
            source.chunk.chunk_id,
            source.chunk.source_file,
            source.chunk.document_title,
            source.chunk.page_label,
            source.chunk.page_number,
        )
        for source in context.sources
    )


def render_reading_prompt(context: PromptContext) -> str:
    validate_query(context.user_question)
    _require_final_sources(context)
    chart_facts = "\n".join(
        f'  <fact field="{escape(f.field, quote=True)}" source_path="{escape(f.source_path, quote=True)}">'
        f"{escape(str(f.value), quote=True)}</fact>"
        for f in context.chart_facts
    )
    sources = []
    for source in context.sources:
        chunk = source.chunk
        attributes = {
            "id": source.citation_id,
            "file": chunk.source_file,
            "title": chunk.document_title,
            "page": chunk.page_label,
            "page_number": chunk.page_number,
        }
        rendered_attributes = " ".join(
            f'{key}="{escape(str(value), quote=True)}"' for key, value in attributes.items() if value is not None
        )
        sources.append(f"  <source {rendered_attributes}>{escape(chunk.text, quote=True)}</source>")
    resolved = context.resolved_question
    return load_reading_prompt().format(
        conversation_history=_render_turns(context.history),
        user_question=escape(context.user_question, quote=True),
        resolved_question="" if resolved is None else escape(resolved, quote=True),
        chart_facts=chart_facts,
        reference_sources="\n".join(sources),
    )
