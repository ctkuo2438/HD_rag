"""Per-request stage timings and provider token counts, without any request content.

A caller (a CLI or the web app) opens a trace around one request. Core code marks
its stages and records provider usage; with no open trace both do nothing. A trace
holds only fixed stage names, durations, exception class names, configured model
names and token counts, so its summary is safe to log.
"""

from __future__ import annotations

import time
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field


@dataclass(frozen=True)
class TokenUsage:
    """Token counts from one provider response; a count the response lacks is None."""

    model: str | None
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None


@dataclass(frozen=True)
class StageTiming:
    name: str
    seconds: float
    # The exception class name only; messages can contain private data.
    error: str | None = None
    usage: TokenUsage | None = None


@dataclass
class RequestTrace:
    """The stages of one request, in the order they finished."""

    stages: list[StageTiming] = field(default_factory=list)
    seconds: float | None = None
    _started: float = field(default_factory=time.perf_counter, repr=False)

    def elapsed(self) -> float:
        """Seconds since the trace opened, or its total once it has closed."""
        return self.seconds if self.seconds is not None else time.perf_counter() - self._started

    def total_tokens(self) -> int | None:
        """Input plus output tokens over every stage; None when no reply reported a count.

        OpenAI counts cached input within input tokens and reasoning within output tokens.
        """
        counts = [
            count
            for timing in self.stages
            if timing.usage is not None
            for count in (timing.usage.input_tokens, timing.usage.output_tokens)
            if count is not None
        ]
        return sum(counts) if counts else None

    def summary(self) -> dict[str, object]:
        """A JSON-ready summary; durations in seconds, rounded to milliseconds."""
        total = self.elapsed()
        stages: list[dict[str, object]] = []
        for timing in self.stages:
            entry: dict[str, object] = {"name": timing.name, "seconds": round(timing.seconds, 3)}
            if timing.error is not None:
                entry["error"] = timing.error
            if timing.usage is not None:
                entry.update((key, value) for key, value in vars(timing.usage).items() if value is not None)
            stages.append(entry)
        return {"seconds": round(total, 3), "stages": stages}


@dataclass
class _OpenStage:
    usage: TokenUsage | None = None


_trace: ContextVar[RequestTrace | None] = ContextVar("human_design_trace", default=None)
_stage: ContextVar[_OpenStage | None] = ContextVar("human_design_trace_stage", default=None)


@contextmanager
def request_trace() -> Generator[RequestTrace, None, None]:
    """Collect the stages of the code run inside this block."""
    trace = RequestTrace()
    token = _trace.set(trace)
    try:
        yield trace
    finally:
        _trace.reset(token)
        trace.seconds = time.perf_counter() - trace._started


@contextmanager
def stage(name: str) -> Generator[None, None, None]:
    """Time the block as one stage of the open trace; exceptions still propagate."""
    trace = _trace.get()
    if trace is None:
        yield
        return
    current = _OpenStage()
    token = _stage.set(current)
    started = time.perf_counter()
    error = None
    try:
        yield
    except BaseException as exc:
        error = type(exc).__name__
        raise
    finally:
        _stage.reset(token)
        trace.stages.append(StageTiming(name, time.perf_counter() - started, error, current.usage))


def _count(source: object, name: str) -> int | None:
    value = getattr(source, name, None)
    return value if type(value) is int and value >= 0 else None


def record_usage(model: str | None, usage: object) -> None:
    """Attach an OpenAI Responses ``usage`` object to the open stage, if there is one.

    Missing or malformed counts become None. Usage is diagnostic only, so reading it
    never fails a request whose provider call already succeeded.
    """
    current = _stage.get()
    if current is None:
        return
    try:
        current.usage = TokenUsage(
            model=model,
            input_tokens=_count(usage, "input_tokens"),
            cached_input_tokens=_count(getattr(usage, "input_tokens_details", None), "cached_tokens"),
            output_tokens=_count(usage, "output_tokens"),
            reasoning_tokens=_count(getattr(usage, "output_tokens_details", None), "reasoning_tokens"),
        )
    except Exception:
        current.usage = TokenUsage(model=model)


__all__ = ["RequestTrace", "StageTiming", "TokenUsage", "record_usage", "request_trace", "stage"]
