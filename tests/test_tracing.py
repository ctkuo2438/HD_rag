"""Per-request stage timings and token counts: content-free, no-ops without a trace."""

import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from openai.types.responses import ResponseUsage

from human_design.tracing import StageTiming, TokenUsage, record_usage, request_trace, stage

PRIVATE = "fake-key complete-private-passage birth-date-1901 /private/chart.png"


def sdk_usage(input_tokens=1200, cached=200, output_tokens=300, reasoning=120):
    return ResponseUsage.model_validate(
        {
            "input_tokens": input_tokens,
            "input_tokens_details": {"cached_tokens": cached},
            "output_tokens": output_tokens,
            "output_tokens_details": {"reasoning_tokens": reasoning},
            "total_tokens": input_tokens + output_tokens,
        }
    )


def test_without_a_trace_stages_and_usage_do_nothing():
    with stage("generation"):
        record_usage("model", sdk_usage())
    with pytest.raises(KeyError), stage("generation"):
        raise KeyError("propagates unchanged")


def test_stages_keep_order_duration_and_only_the_error_class_name():
    with request_trace() as trace:
        with stage("rewrite"):
            pass
        with pytest.raises(RuntimeError, match="private") as caught, stage("generation"):
            raise RuntimeError(PRIVATE)
    assert [s.name for s in trace.stages] == ["rewrite", "generation"]
    assert [s.error for s in trace.stages] == [None, "RuntimeError"]
    assert all(s.seconds >= 0 for s in trace.stages)
    assert trace.seconds is not None and trace.seconds >= sum(s.seconds for s in trace.stages)
    assert str(caught.value) == PRIVATE  # the caller still sees its own exception
    assert all(value not in json.dumps(trace.summary()) for value in PRIVATE.split())


def test_usage_attaches_to_the_open_stage_with_the_sdk_field_names():
    with request_trace() as trace:
        with stage("generation"):
            record_usage("gpt-test", sdk_usage())
        record_usage("outside-any-stage", sdk_usage())
        with stage("rerank"):
            pass
    assert trace.stages[0].usage == TokenUsage("gpt-test", 1200, 200, 300, 120)
    assert trace.stages[1].usage is None
    assert trace.summary()["stages"] == [
        {
            "name": "generation",
            "seconds": trace.summary()["stages"][0]["seconds"],
            "model": "gpt-test",
            "input_tokens": 1200,
            "cached_input_tokens": 200,
            "output_tokens": 300,
            "reasoning_tokens": 120,
        },
        {"name": "rerank", "seconds": trace.summary()["stages"][1]["seconds"]},
    ]


class _Exploding:
    @property
    def input_tokens(self):
        raise RuntimeError(PRIVATE)


@pytest.mark.parametrize(
    "usage",
    [
        None,
        Mock(),  # every attribute is another Mock, never a count
        SimpleNamespace(input_tokens=True, output_tokens=-1, input_tokens_details=None),
        SimpleNamespace(input_tokens="12", output_tokens=1.5, output_tokens_details=SimpleNamespace()),
        _Exploding(),
    ],
)
def test_missing_or_malformed_usage_keeps_only_the_model(usage):
    with request_trace() as trace, stage("generation"):
        record_usage("gpt-test", usage)
    assert trace.stages[0].usage == TokenUsage("gpt-test")
    assert trace.summary()["stages"][0].keys() == {"name", "seconds", "model"}


def test_summary_is_json_with_rounded_seconds_and_no_unset_fields():
    with request_trace() as trace:
        pass
    trace.stages.append(StageTiming("generation", 1.23456, usage=TokenUsage(None, input_tokens=5)))
    summary = trace.summary()
    assert summary["stages"] == [{"name": "generation", "seconds": 1.235, "input_tokens": 5}]
    assert json.loads(json.dumps(summary)) == summary


def test_a_closed_trace_stops_collecting():
    with request_trace() as trace:
        pass
    with stage("generation"):
        record_usage("gpt-test", sdk_usage())
    assert trace.stages == []


def test_concurrent_requests_keep_separate_traces():
    barrier = threading.Barrier(2)
    traces = {}

    def run(name):
        with request_trace() as trace, stage(name):
            barrier.wait(timeout=5)
            record_usage(name, sdk_usage(input_tokens=len(name)))
        traces[name] = trace

    threads = [threading.Thread(target=run, args=(name,)) for name in ("first", "second-request")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for name, trace in traces.items():
        assert [(s.name, s.usage.model, s.usage.input_tokens) for s in trace.stages] == [(name, name, len(name))]


def test_total_tokens_adds_input_and_output_over_every_stage_that_reported_them():
    with request_trace() as trace:
        assert trace.total_tokens() is None
        with stage("chart_extraction"):
            record_usage("vision", sdk_usage(input_tokens=2400, output_tokens=5100))
        with stage("rerank"):
            pass
        with stage("generation"):
            record_usage("generation", SimpleNamespace(input_tokens=900))  # output count missing
        running = trace.elapsed()
    assert trace.total_tokens() == 2400 + 5100 + 900
    assert running <= trace.elapsed() == trace.seconds  # a closed trace keeps its total
