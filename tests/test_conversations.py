"""SQLite conversation history: owner scoping, chart round trips, deletion and file safety."""

import json
import sqlite3
import stat
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from human_design.reading.conversations import (
    TITLE_CHARACTERS,
    ChartRef,
    ConversationStore,
    ConversationStoreError,
    UnknownConversationError,
    conversation_title,
)
from human_design.vision.interpreter import interpret_bodygraph
from human_design.vision.models import BodyGraphExtractionResult, ParseResult, bodygraph_result_from_dict
from human_design.vision.parser import parse_bodygraph_raw_extraction_json
from human_design.vision.validation import validate_bodygraph_extraction

FIXTURE = Path(__file__).parent / "fixtures/bodygraph/test1_raw_response.json"
ANSWER = {"status": "ok", "markdown": "A reflective answer. [S1]", "citations": [{"id": "S1"}]}


@pytest.fixture
def chart():
    parsed = parse_bodygraph_raw_extraction_json(FIXTURE.read_text())
    interpreted = interpret_bodygraph(parsed.raw_vision)
    result = BodyGraphExtractionResult(
        parsed.raw_vision,
        interpreted.derived_chart_data,
        validate_bodygraph_extraction(parse_result=parsed, interpretation_result=interpreted),
    )
    assert result.validation_result.is_valid
    return result


@pytest.fixture
def invalid_chart(chart):
    raw = replace(chart.raw_vision, personality=replace(chart.raw_vision.personality, sun=None))
    interpreted = interpret_bodygraph(raw)
    result = BodyGraphExtractionResult(
        raw,
        interpreted.derived_chart_data,
        validate_bodygraph_extraction(parse_result=ParseResult(raw), interpretation_result=interpreted),
    )
    assert not result.validation_result.is_valid
    return result


@pytest.fixture
def store(tmp_path):
    clock = iter(float(n) for n in range(1, 1000))
    return ConversationStore(tmp_path / "nested/history.sqlite3", clock=lambda: next(clock))


def test_chart_results_survive_a_json_round_trip_exactly(chart, invalid_chart):
    assert bodygraph_result_from_dict(json.loads(json.dumps(asdict(chart)))) == chart
    restored = bodygraph_result_from_dict(json.loads(json.dumps(asdict(invalid_chart))))
    assert restored == invalid_chart and restored.validation_result.is_valid is False


def test_malformed_chart_data_raises_instead_of_building_a_partial_chart(chart):
    data = json.loads(json.dumps(asdict(chart)))
    data["raw_vision"]["personality"]["sun"] = {"gate": 65, "line": 1}
    with pytest.raises(ValueError):
        bodygraph_result_from_dict(data)
    with pytest.raises(TypeError):
        bodygraph_result_from_dict({**data, "derived_chart_data": []})


def test_database_file_is_private_and_reopens_with_its_data(tmp_path, store):
    path = tmp_path / "nested/history.sqlite3"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    owner = store.new_owner()
    conversation = store.add_message(owner, None, "What is Sacral Authority?", ANSWER)
    reopened = ConversationStore(path)
    assert reopened.has_owner(owner)
    assert [m.question for m in reopened.messages(owner, conversation.id)] == ["What is Sacral Authority?"]


def test_a_newer_schema_is_refused_rather_than_modified(tmp_path):
    path = tmp_path / "history.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA user_version = 99")
    with pytest.raises(ConversationStoreError, match="version 99"):
        ConversationStore(path)


def test_conversations_keep_their_answers_in_order_and_list_newest_first(store):
    owner = store.new_owner()
    first = store.add_message(owner, None, "  What is\nSacral   Authority?  ", ANSWER)
    second = store.add_message(owner, None, "Explain Generators", ANSWER)
    store.add_message(owner, first.id, "And my Strategy?", {**ANSWER, "markdown": "Second [S1]"})
    assert first.title == "What is Sacral Authority?" and first.chart_name is None
    assert [c.id for c in store.conversations(owner)] == [first.id, second.id]
    messages = store.messages(owner, first.id)
    assert [m.question for m in messages] == ["  What is\nSacral   Authority?  ", "And my Strategy?"]
    assert messages[1].answer == {**ANSWER, "markdown": "Second [S1]"}


def test_titles_are_shortened_on_one_line():
    long = "word " * 40
    title = conversation_title(long)
    assert len(title) == TITLE_CHARACTERS and title.endswith("…") and "\n" not in title


def test_owners_never_see_or_change_each_others_history(store, chart):
    owner, stranger = store.new_owner(), store.new_owner()
    conversation = store.add_message(owner, None, "Explain my Profile", ANSWER, chart=ChartRef("digest-a", "chart.png"))
    store.save_chart(owner, "digest-a", chart)
    assert store.conversations(stranger) == ()
    assert store.conversation(stranger, conversation.id) is None
    assert store.messages(stranger, conversation.id) == ()
    assert store.chart(stranger, "digest-a") is None
    with pytest.raises(UnknownConversationError):
        store.add_message(stranger, conversation.id, "Explain my Profile", ANSWER)
    assert store.delete_conversation(stranger, conversation.id) is False
    assert store.chart(owner, "digest-a") == chart and len(store.messages(owner, conversation.id)) == 1
    assert not store.has_owner("not-issued-by-the-store")


def test_attaching_a_chart_sets_it_for_the_conversation_and_marks_the_message(store, chart):
    owner = store.new_owner()
    store.save_chart(owner, "digest-a", chart)
    conversation = store.add_message(owner, None, "How do I decide?", ANSWER, chart=ChartRef("digest-a", "a.png"))
    later = store.add_message(owner, conversation.id, "Explain my Profile", ANSWER)
    assert later.chart_digest == "digest-a" and later.chart_name == "a.png"
    assert [m.chart_name for m in store.messages(owner, conversation.id)] == ["a.png", None]
    replaced = store.add_message(owner, conversation.id, "And this one?", ANSWER, chart=ChartRef("digest-b", "b.png"))
    assert replaced.chart_digest == "digest-b" and replaced.chart_name == "b.png"


def test_only_validated_charts_are_saved(store, invalid_chart):
    owner = store.new_owner()
    with pytest.raises(ValueError):
        store.save_chart(owner, "digest", invalid_chart)
    assert store.chart(owner, "digest") is None


def test_deleting_removes_messages_and_charts_no_other_conversation_uses(tmp_path, store, chart):
    owner = store.new_owner()
    for digest in ("shared", "only-first", "never-attached"):
        store.save_chart(owner, digest, chart)
    first = store.add_message(owner, None, "Question one", ANSWER, chart=ChartRef("only-first", "a.png"))
    store.add_message(owner, first.id, "Question two", ANSWER, chart=ChartRef("shared", "b.png"))
    store.add_message(owner, None, "Question three", ANSWER, chart=ChartRef("shared", "b.png"))
    assert store.delete_conversation(owner, first.id) is True
    assert store.messages(owner, first.id) == () and store.conversation(owner, first.id) is None
    assert store.chart(owner, "shared") == chart
    assert store.chart(owner, "only-first") is None and store.chart(owner, "never-attached") is None
    with sqlite3.connect(tmp_path / "nested/history.sqlite3") as db:
        assert db.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 1


def test_an_unreadable_saved_chart_is_a_safe_error(tmp_path, store, chart):
    owner = store.new_owner()
    store.save_chart(owner, "digest", chart)
    with sqlite3.connect(tmp_path / "nested/history.sqlite3") as db:
        db.execute("UPDATE charts SET chart_json = ?", (json.dumps({"raw_vision": "private-observed-value"}),))
    with pytest.raises(ConversationStoreError) as caught:
        store.chart(owner, "digest")
    assert "private-observed-value" not in str(caught.value)
