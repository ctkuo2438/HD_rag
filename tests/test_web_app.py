"""Offline contracts for the FastAPI chat app, using its real routes, a temporary history and injected pipelines."""

import importlib.util
import json
import logging
import re
import sqlite3
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from chart_fixtures import chart_from_payload, payload_with_gates
from fastapi.testclient import TestClient

from human_design.rag.config import load_config
from human_design.rag.models import RetrievedChunk
from human_design.rag.reranker import NoOpReranker
from human_design.reading.conversations import ConversationStore
from human_design.reading.history import MAX_TURNS
from human_design.reading.models import (
    AnswerResult,
    AnswerStatus,
    ChartFact,
    ChartImageQuestionRequest,
    ConversationTurn,
    KnowledgeQuestionRequest,
    SourceCitation,
)
from human_design.reading.pipeline import ReadingPipeline, ReadingPipelineError
from human_design.reading.prompt import build_source_citations
from human_design.reading.query_builder import InvalidQuestionError
from human_design.tracing import RequestTrace, record_usage

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/web_app.py"
OFFLINE = {
    "HD_RAG_REAL_EMBEDDINGS": "0",
    "HD_RAG_REAL_GENERATION": "0",
    "HD_RAG_RERANK_PROVIDER": "none",
    "HD_RAG_REAL_RERANK_API": "0",
    "HD_VISION_REAL_API": "0",
}
PRIVATE = "fake-key base64-private birth-date-1901 /private/chart.png full-private-passage"
IMAGE = ("chart.png", b"synthetic-image", "image/png")
HAN = re.compile("[㐀-鿿豈-﫿　-〿＀-￯]")


@pytest.fixture(scope="module")
def web():
    spec = importlib.util.spec_from_file_location("web_app_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve the module while it loads
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    for key, value in OFFLINE.items():
        monkeypatch.setenv(key, value)
    for key in ("OPENAI_API_KEY", "COHERE_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    forbidden = Mock(side_effect=AssertionError("No providers or production storage in web tests"))
    for name in (
        "load_dense_retriever",
        "load_bm25_retriever",
        "load_manifest",
        "load_nodes",
        "extract_bodygraph",
        "create_reranker",
        "generate_answer",
    ):
        monkeypatch.setattr("human_design.reading.pipeline." + name, forbidden)
    yield forbidden
    forbidden.assert_not_called()


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "history/web_app.sqlite3"


@pytest.fixture
def store(db_path):
    return ConversationStore(db_path)


def result(status=AnswerStatus.OK):
    if status is not AnswerStatus.OK:
        return AnswerResult(status, "Please choose a focused topic or check the available evidence.")
    return AnswerResult(
        status,
        "A **reflective** answer with a useful citation. [S1]",
        citations=(SourceCitation("S1", "canonical-test-id", "reference.pdf", page_number=7),),
        chart_facts_used=(ChartFact("authority", "Sacral", "derived_chart_data.basic_info.authority"),),
        warnings=("This is reflective information.",),
    )


@pytest.fixture
def fake():
    service = SimpleNamespace(
        answer_knowledge_question=Mock(return_value=result()),
        answer_chart_image_question=Mock(return_value=result()),
    )
    return service, Mock(return_value=service)


def client(web, store, factory=None):
    return TestClient(web.create_app(store) if factory is None else web.create_app(store, factory))


def ask(c, question="How should I make decisions?", image=None, conversation=None):
    data = {"question": question} | ({"conversation_id": conversation} if conversation else {})
    return c.post("/api/answer", data=data, files={"image": image} if image else None)


def test_page_assets_and_health_load_without_a_pipeline(web, store, fake):
    _, constructor = fake
    c = client(web, store, constructor)
    page = c.get("/")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert 'id="question"' in page.text and 'maxlength="2000"' in page.text and 'type="file"' in page.text
    for path, kind in (
        ("/static/app.css", "text/css"),
        ("/static/app.js", "javascript"),
        ("/static/favicon.svg", "svg"),
    ):
        asset = c.get(path)
        assert asset.status_code == 200 and kind in asset.headers["content-type"]
    assert c.get("/healthz").json() == {"status": "ok"}
    for hidden in ("/docs", "/redoc", "/openapi.json"):
        assert c.get(hidden).status_code == 404
    assert c.get("/api/conversations").json() == {"conversations": []}
    assert "set-cookie" not in c.get("/api/conversations").headers
    constructor.assert_not_called()


def test_page_loads_nothing_from_other_origins():
    web_dir = ROOT / "scripts/web"
    for path in web_dir.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8").replace("http://www.w3.org/2000/svg", "")
            assert "http://" not in text and "https://" not in text and "//" + "cdn" not in text, path


def test_interface_text_is_english(web):
    # Questions may still be asked in Chinese; only the interface itself is English.
    assert '<html lang="en">' in (ROOT / "scripts/web/index.html").read_text(encoding="utf-8")
    for path in (ROOT / "scripts/web").rglob("*"):
        if path.is_file():
            assert not HAN.search(path.read_text(encoding="utf-8")), path
    messages = [*web._FACT_LABELS.values(), web._INVALID_QUESTION, web._INVALID_IMAGE_TYPE]
    messages += [web._INVALID_IMAGE_SIZE, web._RESUBMIT, web._UNKNOWN_CONVERSATION, web._UNEXPECTED]
    assert not [message for message in messages if HAN.search(message)]


def test_responses_carry_security_headers_and_answers_are_not_cached(web, store, fake):
    _, constructor = fake
    c = client(web, store, constructor)
    page, answer = c.get("/"), ask(c)
    for response in (page, answer):
        policy = response.headers["content-security-policy"]
        assert "default-src 'none'" in policy and "img-src 'self' blob:" in policy
        assert "frame-ancestors 'none'" in policy
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["referrer-policy"] == "no-referrer"
    assert answer.headers["cache-control"] == "no-store"
    assert c.get("/api/conversations").headers["cache-control"] == "no-store"
    assert page.headers["cache-control"] == "no-cache"


def test_knowledge_answer_starts_a_saved_conversation_with_only_public_fields(web, store, fake, db_path):
    service, constructor = fake
    c = client(web, store, constructor)
    response = ask(c, "  What is Sacral Authority?  ")
    assert response.status_code == 200
    service.answer_knowledge_question.assert_called_once_with(KnowledgeQuestionRequest("What is Sacral Authority?"))
    service.answer_chart_image_question.assert_not_called()
    body = response.json()
    assert body["conversation"]["title"] == "What is Sacral Authority?" and body["conversation"]["chart_name"] is None
    message = body["message"]
    assert message["question"] == "What is Sacral Authority?" and message["chart_name"] is None
    answer = message["answer"]
    assert answer["status"] == "ok" and answer["tone"] == "answer" and answer["text"] is None
    assert "<strong>reflective</strong>" in answer["html"] and "[S1]" in answer["html"]
    assert answer["citations"] == [{"id": "S1", "source": "reference.pdf", "page": "7"}]
    assert answer["chart_facts"] == [{"label": "Authority", "value": "Sacral"}]
    assert answer["warnings"] == ["This is reflective information."]
    stored = db_path.read_bytes()
    for forbidden in ("canonical-test-id", "derived_chart_data", "dense_score", "rrf_score"):
        assert forbidden not in response.text and forbidden.encode() not in stored
    cookie = response.headers["set-cookie"]
    assert "hd_owner=" in cookie and "HttpOnly" in cookie and "SameSite=strict" in cookie and "Max-Age=" in cookie


def test_history_lists_reads_and_continues_conversations(web, store, fake):
    service, constructor = fake
    c = client(web, store, constructor)
    first = ask(c, "What is Sacral Authority?").json()["conversation"]
    second = ask(c, "What is a Projector?").json()["conversation"]
    follow_up = ask(c, "And its Strategy?", conversation=first["id"])
    assert follow_up.status_code == 200 and follow_up.json()["conversation"]["id"] == first["id"]
    listed = c.get("/api/conversations").json()["conversations"]
    assert [entry["id"] for entry in listed] == [first["id"], second["id"]]
    opened = c.get(f"/api/conversations/{first['id']}").json()
    assert opened["conversation"]["title"] == "What is Sacral Authority?"
    assert [m["question"] for m in opened["messages"]] == ["What is Sacral Authority?", "And its Strategy?"]
    assert "<strong>reflective</strong>" in opened["messages"][1]["answer"]["html"]
    assert service.answer_knowledge_question.call_count == 3


def test_follow_ups_carry_the_recent_turns_of_their_own_conversation(web, store, fake):
    service, constructor = fake
    c = client(web, store, constructor)
    first = ask(c, "What is Sacral Authority?").json()["conversation"]["id"]
    ask(c, "What is a Projector?")  # another conversation never leaks into the first
    ask(c, "And its Strategy?", conversation=first)
    calls = service.answer_knowledge_question.call_args_list
    assert calls[0].args[0].history == () and calls[1].args[0].history == ()
    shown = result().answer_markdown
    assert calls[2].args[0] == KnowledgeQuestionRequest(
        "And its Strategy?", (ConversationTurn("What is Sacral Authority?", shown),)
    )
    for number in range(MAX_TURNS + 2):
        ask(c, f"Follow-up {number}", conversation=first)
    sent = service.answer_knowledge_question.call_args.args[0].history
    assert len(sent) == MAX_TURNS and sent[-1].question == f"Follow-up {MAX_TURNS}"


def test_the_restated_follow_up_is_saved_and_shown(web, store, fake):
    service, constructor = fake
    c = client(web, store, constructor)
    conversation = ask(c, "Which centers are defined?").json()["conversation"]["id"]
    service.answer_knowledge_question.return_value = replace(
        result(), resolved_question="How many centers are defined in my chart?"
    )
    reply = ask(c, "How many?", conversation=conversation).json()
    assert reply["message"]["answer"]["resolved_question"] == "How many centers are defined in my chart?"
    saved = c.get(f"/api/conversations/{conversation}").json()["messages"]
    assert [m["answer"]["resolved_question"] for m in saved] == [None, "How many centers are defined in my chart?"]


def test_deleting_a_conversation_removes_it_for_good(web, store, fake):
    _, constructor = fake
    c = client(web, store, constructor)
    conversation = ask(c).json()["conversation"]["id"]
    assert c.delete(f"/api/conversations/{conversation}").status_code == 204
    assert c.get(f"/api/conversations/{conversation}").status_code == 404
    assert c.delete(f"/api/conversations/{conversation}").status_code == 404
    assert c.get("/api/conversations").json() == {"conversations": []}
    assert ask(c, conversation=conversation).status_code == 404


@pytest.mark.parametrize("conversation", ["A" * 22, "not-a-valid-id", "../" * 8])
def test_unknown_or_malformed_conversations_stop_before_the_pipeline(web, store, fake, conversation):
    _, constructor = fake
    c = client(web, store, constructor)
    ask(c)  # this browser now has an owner
    constructor.reset_mock()
    response = ask(c, conversation=conversation, image=IMAGE)
    assert response.status_code == 404 and "no longer exists" in response.json()["error"]
    constructor.assert_not_called()


def test_each_browser_sees_only_its_own_history(web, store, fake):
    _, constructor = fake
    app = web.create_app(store, constructor)
    owner, stranger = TestClient(app), TestClient(app)  # same server, separate cookie jars
    conversation = ask(owner).json()["conversation"]["id"]
    assert stranger.get("/api/conversations").json() == {"conversations": []}
    assert stranger.get(f"/api/conversations/{conversation}").status_code == 404
    assert stranger.delete(f"/api/conversations/{conversation}").status_code == 404
    assert ask(stranger, conversation=conversation).status_code == 404
    assert len(owner.get(f"/api/conversations/{conversation}").json()["messages"]) == 1


def test_an_owner_id_the_server_did_not_issue_is_never_adopted(web, store, fake):
    _, constructor = fake
    app = web.create_app(store, constructor)
    ask(TestClient(app))
    stranger = TestClient(app, cookies={"hd_owner": "A" * 43})
    response = ask(stranger)
    assert response.status_code == 200
    assert "A" * 43 not in response.headers["set-cookie"] and not store.has_owner("A" * 43)


def test_history_survives_a_server_restart(web, db_path, fake):
    _, constructor = fake
    first = TestClient(web.create_app(ConversationStore(db_path), constructor))
    conversation = ask(first).json()["conversation"]["id"]
    restarted = TestClient(web.create_app(ConversationStore(db_path), constructor), cookies=first.cookies)
    assert [entry["id"] for entry in restarted.get("/api/conversations").json()["conversations"]] == [conversation]
    assert ask(restarted, "And my Strategy?", conversation=conversation).status_code == 200


@pytest.mark.parametrize("failure", [False, True])
def test_chart_upload_uses_safe_temporary_path_and_always_cleans_it(web, store, fake, tmp_path, failure):
    service, constructor = fake
    paths = []

    def answer_image(request, *, on_validated_chart=None):
        assert isinstance(request, ChartImageQuestionRequest)
        path = request.bodygraph_image
        paths.append(path)
        assert path.parent.parent == tmp_path
        assert path.name == "bodygraph.png"
        assert path.read_bytes() == b"synthetic-image"
        if failure:
            raise RuntimeError(PRIVATE)
        return result()

    service.answer_chart_image_question.side_effect = answer_image
    response = ask(client(web, store, constructor), image=("../../private-name.png", b"synthetic-image", "image/png"))
    service.answer_chart_image_question.assert_called_once()
    service.answer_knowledge_question.assert_not_called()
    assert paths and not paths[0].exists() and not paths[0].parent.exists()
    assert (response.status_code == 500) is failure
    for value in (*PRIVATE.split(), str(paths[0]), "../"):
        assert value not in response.text
    if failure:
        assert "private-name" not in response.text
    else:
        # The fake pipeline never validated a chart, so nothing is attached.
        assert response.json()["message"]["chart_name"] is None


@pytest.mark.parametrize("query", ["", " \n "], ids=["empty", "blank"])
def test_invalid_query_stops_before_pipeline_or_upload_processing(web, store, fake, query, monkeypatch):
    service, constructor = fake
    monkeypatch.setattr("tempfile.TemporaryDirectory", Mock(side_effect=AssertionError("no image copy")))
    response = ask(client(web, store, constructor), query, IMAGE)
    assert response.status_code == 400 and "1 to 2,000" in response.json()["error"]
    assert "set-cookie" not in response.headers
    constructor.assert_not_called()
    service.answer_chart_image_question.assert_not_called()


def test_query_limit_is_enforced_before_reading_upload(web, store, fake):
    _, constructor = fake
    upload = web.ImageUpload("chart.png", 10, Mock(side_effect=AssertionError("must not read")))
    owner = web.Owner(store, None)
    with pytest.raises(InvalidQuestionError):
        web.answer_question("界" * 2001, upload, None, owner=owner, store=store, new_pipeline=constructor)
    upload.read.assert_not_called()
    constructor.assert_not_called()
    assert owner.existing is None


def test_exactly_2000_characters_can_be_submitted(web, store, fake):
    service, constructor = fake
    assert ask(client(web, store, constructor), "界" * 2000).status_code == 200
    service.answer_knowledge_question.assert_called_once_with(KnowledgeQuestionRequest("界" * 2000))


@pytest.mark.parametrize(
    "name,size",
    [("private.txt", 10), ("chart.png", 0), ("chart.png", 20 * 1024 * 1024 + 1)],
    ids=["unsupported-type", "empty-file", "over-limit"],
)
def test_invalid_upload_stops_before_reading_bytes_or_constructing_pipeline(web, store, fake, name, size):
    _, constructor = fake
    upload = web.ImageUpload(name, size, Mock(side_effect=AssertionError("must not read")))
    owner = web.Owner(store, None)
    with pytest.raises(web.InvalidUploadError) as caught:
        web.answer_question("What is Authority?", upload, None, owner=owner, store=store, new_pipeline=constructor)
    assert name not in str(caught.value)
    upload.read.assert_not_called()
    constructor.assert_not_called()
    assert owner.existing is None


def test_upload_type_and_empty_file_errors_reach_the_page_without_the_filename(web, store, fake):
    _, constructor = fake
    c = client(web, store, constructor)
    wrong = ask(c, image=("private-notes.txt", b"text", "text/plain"))
    empty = ask(c, image=("private-chart.png", b"", "image/png"))
    assert wrong.status_code == empty.status_code == 400
    assert "PNG" in wrong.json()["error"] and "20 MB" in empty.json()["error"]
    assert "private" not in wrong.text + empty.text
    constructor.assert_not_called()


def test_oversized_or_unsized_requests_are_rejected_before_parsing(web, store, fake):
    _, constructor = fake
    c = client(web, store, constructor)
    too_large = c.post("/api/answer", content=b"x", headers={"content-length": str(21 * 1024 * 1024)})
    assert too_large.status_code == 413 and "20 MB" in too_large.json()["error"]
    chunked = c.post(
        "/api/answer", content=iter([b"--x--"]), headers={"content-type": "multipart/form-data; boundary=x"}
    )
    assert chunked.status_code == 411
    constructor.assert_not_called()


def test_malformed_form_errors_never_echo_submitted_values(web, store, fake):
    _, constructor = fake
    response = client(web, store, constructor).post(
        "/api/answer", data={"question": "What is Authority?", "image": "private-not-a-file"}
    )
    assert response.status_code == 400
    assert "private-not-a-file" not in response.text
    constructor.assert_not_called()


@pytest.mark.parametrize("query", ["Give me a complete reading of my chart.", "完整解讀我的人類圖"])
@pytest.mark.parametrize("with_image", [False, True])
def test_broad_question_uses_existing_guard_without_providers(web, store, query, with_image):
    response = ask(client(web, store), query, IMAGE if with_image else None)
    assert response.status_code == 200
    answer = response.json()["message"]["answer"]
    assert answer["status"] == "needs_focus" and answer["tone"] == "info" and answer["html"] is None
    assert "specific topic" in answer["text"]


@pytest.mark.parametrize(
    "status", [AnswerStatus.INVALID_CHART, AnswerStatus.INSUFFICIENT_EVIDENCE, AnswerStatus.NEEDS_FOCUS]
)
def test_normal_non_answer_results_are_shown_as_plain_notices(web, store, fake, status):
    service, constructor = fake
    service.answer_knowledge_question.return_value = result(status)
    answer = ask(client(web, store, constructor)).json()["message"]["answer"]
    assert answer["status"] == status.value and answer["tone"] == "info"
    assert answer["html"] is None and "focused topic" in answer["text"]
    assert answer["citations"] == []


def test_unexpected_failure_hides_private_details_from_page_logs_and_history(web, store, fake, caplog):
    service, constructor = fake
    service.answer_knowledge_question.side_effect = RuntimeError(PRIVATE)
    c = client(web, store, constructor)
    response = ask(c, "What is Gate 42?")
    assert response.status_code == 500 and set(response.json()) == {"error"}
    assert all(value not in response.text + caplog.text for value in PRIVATE.split())
    assert c.get("/api/conversations").json() == {"conversations": []}  # failures are not saved


def test_safe_operational_error_keeps_actionable_configuration_hint(web, store, fake):
    service, constructor = fake
    service.answer_knowledge_question.side_effect = ReadingPipelineError(
        "Enable HD_RAG_REAL_GENERATION=1 for real generation"
    )
    response = ask(client(web, store, constructor))
    assert response.status_code == 500 and "HD_RAG_REAL_GENERATION" in response.json()["error"]


@pytest.mark.parametrize("with_image,variable", [(False, "HD_RAG_REAL_EMBEDDINGS"), (True, "HD_VISION_REAL_API")])
def test_process_offline_flags_override_dotenv_opt_ins(web, store, monkeypatch, tmp_path, with_image, variable):
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=fake-key\nCOHERE_API_KEY=fake-cohere-key\n"
        "HD_RAG_REAL_EMBEDDINGS=1\nHD_RAG_REAL_GENERATION=1\n"
        "HD_RAG_RERANK_PROVIDER=cohere\nHD_RAG_REAL_RERANK_API=1\nHD_VISION_REAL_API=1\n"
    )
    monkeypatch.chdir(tmp_path)
    response = ask(client(web, store), image=IMAGE if with_image else None)
    assert response.status_code == 500 and variable in response.json()["error"]
    assert "fake-key" not in response.text and "fake-cohere-key" not in response.text


def test_answer_markdown_never_renders_raw_html(web, store, fake):
    service, constructor = fake
    service.answer_knowledge_question.return_value = AnswerResult(
        AnswerStatus.OK, '<img src="x" onerror="alert(1)">Reflective answer [S1]', citations=result().citations
    )
    c = client(web, store, constructor)
    reply = ask(c).json()
    html = reply["message"]["answer"]["html"]
    assert "&lt;img" in html and "<img" not in html
    saved = c.get(f"/api/conversations/{reply['conversation']['id']}").json()["messages"][0]["answer"]["html"]
    assert saved == html


def test_renderer_shows_links_and_images_as_text(web):
    # AnswerResult already rejects these; the renderer is the second guard.
    html = web._MARKDOWN.render("See [the book](page), ![chart](leak), <https://example.test> and\n\n[ref]: leak")
    assert "<a " not in html and "<img" not in html
    assert "[the book](page)" in html and "![chart](leak)" in html and "[ref]: leak" in html


@pytest.fixture
def chart_flow(chart):
    extractor = Mock(return_value=chart)

    def retriever(backend):
        return SimpleNamespace(
            ingestion_id="same-test-ingestion",
            retrieve=Mock(
                return_value=[
                    RetrievedChunk(
                        "test-chunk",
                        "Synthetic reference passage.",
                        "reference.pdf",
                        **{f"{backend}_rank": 1, f"{backend}_score": 0.7},
                    )
                ]
            ),
        )

    def generate(prompt, config):
        return AnswerResult(
            AnswerStatus.OK,
            "A reflective answer. [S1]",
            citations=build_source_citations(prompt),
            chart_facts_used=prompt.chart_facts,
        )

    dense, sparse = retriever("dense"), retriever("sparse")
    generator = Mock(side_effect=generate)
    rewriter = Mock(side_effect=lambda question, turns, config: question)  # follow-ups are already standalone
    service = ReadingPipeline(
        config=load_config(env={}),
        extractor=extractor,
        dense_retriever=dense,
        sparse_retriever=sparse,
        reranker=NoOpReranker(),
        generator=generator,
        rewriter=rewriter,
    )
    return SimpleNamespace(
        chart=chart,
        extractor=extractor,
        generator=generator,
        rewriter=rewriter,
        dense=dense,
        sparse=sparse,
        factory=lambda: service,
    )


def test_a_conversation_keeps_its_chart_for_later_questions(web, store, chart_flow, monkeypatch, db_path):
    c = client(web, store, chart_flow.factory)
    first = ask(c, image=("Rina chart.png", b"synthetic-image", "image/png"))
    assert first.status_code == 200
    conversation = first.json()["conversation"]
    assert conversation["chart_name"] == "Rina chart.png"
    assert first.json()["message"]["chart_name"] == "Rina chart.png"
    first_prompt = chart_flow.generator.call_args.args[0]
    assert {fact.field for fact in first_prompt.chart_facts} == {"type", "authority", "strategy"}
    # A later question uses the saved typed chart without the image or another file.
    monkeypatch.setattr("tempfile.TemporaryDirectory", Mock(side_effect=AssertionError("no image copy")))
    second = ask(c, "How many channels do I have?", conversation=conversation["id"])
    assert second.status_code == 200 and second.json()["message"]["chart_name"] is None
    chart_flow.extractor.assert_called_once()
    assert chart_flow.generator.call_count == 2
    assert chart_flow.dense.retrieve.call_count == chart_flow.sparse.retrieve.call_count == 2
    assert {f.field for f in chart_flow.generator.call_args.args[0].chart_facts} == {"active_channel"}
    question, turns, _ = chart_flow.rewriter.call_args.args
    assert question == "How many channels do I have?" and [t.question for t in turns] == [
        "How should I make decisions?"
    ]
    assert chart_flow.generator.call_args.args[0].history == turns
    for private in ("Synthetic reference passage.", "raw_vision", "derived_chart_data"):
        assert private not in first.text + second.text
    assert b"synthetic-image" not in db_path.read_bytes()  # images are never stored


def test_saved_charts_are_found_by_content_across_conversations(web, store, chart_flow):
    c = client(web, store, chart_flow.factory)
    uploads = [
        ("chart.png", b"image-a", 1),
        ("renamed.png", b"image-a", 1),
        ("renamed.png", b"image-b", 2),
        ("chart.png", b"image-a", 2),
    ]
    for name, content, expected_extractions in uploads:
        reply = ask(c, image=(name, content, "image/png"))  # a new conversation each time
        assert reply.status_code == 200 and reply.json()["conversation"]["chart_name"] == name
        assert chart_flow.extractor.call_count == expected_extractions
    assert chart_flow.generator.call_count == 4


def test_a_new_image_replaces_the_conversation_chart(web, store, chart_flow):
    c = client(web, store, chart_flow.factory)
    conversation = ask(c, image=("a.png", b"image-a", "image/png")).json()["conversation"]["id"]
    replaced = ask(c, "Explain my Profile", ("b.png", b"image-b", "image/png"), conversation=conversation)
    assert replaced.json()["conversation"]["chart_name"] == "b.png"
    assert chart_flow.extractor.call_count == 2


def test_saved_charts_are_not_shared_between_browsers(web, store, chart_flow):
    app = web.create_app(store, chart_flow.factory)
    for _ in range(2):
        c = TestClient(app)  # a new browser: same server, empty cookie jar
        conversation = ask(c, image=("chart.png", b"same-image", "image/png")).json()["conversation"]["id"]
        assert ask(c, "Explain my Profile", conversation=conversation).status_code == 200
    assert chart_flow.extractor.call_count == 2
    assert chart_flow.generator.call_count == 4


@pytest.mark.parametrize("failure", ["invalid-chart", "extraction-error"])
def test_failed_or_invalid_extractions_are_not_saved(web, store, chart_flow, invalid_chart, failure, caplog, db_path):
    chart_flow.extractor.side_effect = [
        invalid_chart if failure == "invalid-chart" else RuntimeError(PRIVATE),
        chart_flow.chart,
    ]
    c = client(web, store, chart_flow.factory)
    first = ask(c, image=("chart.png", b"retry-image", "image/png"))
    chart_flow.generator.assert_not_called()
    chart_flow.dense.retrieve.assert_not_called()
    chart_flow.sparse.retrieve.assert_not_called()
    if failure == "invalid-chart":
        assert first.json()["message"]["answer"]["status"] == "invalid_chart"
        assert first.json()["conversation"]["chart_name"] is None
    else:
        assert first.status_code == 500
    retried = ask(c, image=("chart.png", b"retry-image", "image/png"))
    assert retried.status_code == 200
    follow_up = ask(c, "Explain my Profile", conversation=retried.json()["conversation"]["id"])
    assert follow_up.status_code == 200
    assert chart_flow.extractor.call_count == 2
    assert chart_flow.generator.call_count == 2
    assert all(value not in first.text + caplog.text for value in PRIVATE.split())
    assert all(value.encode() not in db_path.read_bytes() for value in PRIVATE.split())


def test_valid_extraction_is_kept_when_later_generation_fails(web, store, chart_flow, caplog):
    generate = chart_flow.generator.side_effect

    def fail_once(prompt, config):
        if chart_flow.generator.call_count == 1:
            raise RuntimeError(PRIVATE)
        return generate(prompt, config)

    chart_flow.generator.side_effect = fail_once
    c = client(web, store, chart_flow.factory)
    failed = ask(c, image=IMAGE)
    assert failed.status_code == 500 and "hd_owner=" in failed.headers["set-cookie"]
    assert ask(c, "Explain my Profile", IMAGE).status_code == 200
    chart_flow.extractor.assert_called_once()
    assert chart_flow.generator.call_count == 2
    assert all(value not in failed.text + caplog.text for value in PRIVATE.split())


@pytest.mark.parametrize("query", ["", "Give me a complete reading of my chart."])
def test_saved_chart_does_not_bypass_query_or_scope_guards(web, store, chart_flow, query, monkeypatch):
    c = client(web, store, chart_flow.factory)
    conversation = ask(c, image=IMAGE).json()["conversation"]["id"]
    forbidden = Mock(side_effect=AssertionError("input guards must run first"))
    monkeypatch.setattr("human_design.reading.pipeline.build_chart_context", forbidden)
    response = ask(c, query, conversation=conversation)
    forbidden.assert_not_called()
    chart_flow.extractor.assert_called_once()
    chart_flow.generator.assert_called_once()
    chart_flow.dense.retrieve.assert_called_once()
    chart_flow.sparse.retrieve.assert_called_once()
    if query:
        assert response.json()["message"]["answer"]["status"] == "needs_focus"
    else:
        assert response.status_code == 400


def test_a_new_chat_without_an_image_asks_without_chart_facts(web, store, chart_flow):
    c = client(web, store, chart_flow.factory)
    ask(c, image=IMAGE)
    assert ask(c, "What is Sacral Authority?").status_code == 200
    chart_flow.extractor.assert_called_once()
    assert chart_flow.generator.call_count == 2
    assert chart_flow.generator.call_args.args[0].chart_facts == ()


def test_deleting_a_conversation_also_deletes_its_saved_chart(web, store, chart_flow, db_path):
    c = client(web, store, chart_flow.factory)
    conversation = ask(c, image=IMAGE).json()["conversation"]["id"]
    assert c.delete(f"/api/conversations/{conversation}").status_code == 204
    with sqlite3.connect(db_path) as db:
        assert db.execute("SELECT COUNT(*) FROM charts").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0
    assert ask(c, image=IMAGE).status_code == 200
    assert chart_flow.extractor.call_count == 2


def test_the_saved_chart_is_summarized_with_the_answer_and_the_conversation(web, store, chart_flow):
    c = client(web, store, chart_flow.factory)
    reply = ask(c, image=("Rina.png", b"synthetic-image", "image/png")).json()
    summary = reply["chart"]
    derived = chart_flow.chart.derived_chart_data
    assert summary["name"] == "Rina.png"
    assert [fact["label"] for fact in summary["basics"]] == [
        "Type",
        "Authority",
        "Profile",
        "Strategy",
        "Definition",
        "Not-Self Theme",
        "Signature",
    ]
    assert {fact["label"]: fact["value"] for fact in summary["basics"]}["Authority"] == derived.basic_info.authority
    assert set(summary["channels"]) == set(derived.active_channels)
    assert set(summary["defined_centers"]) == set(derived.defined_centers)
    assert not set(summary["defined_centers"]) & set(summary["undefined_centers"])
    assert summary["gates"] == sorted(set(derived.active_gates))
    grouped = [center for group in summary["definition_groups"] for center in group["centers"]]
    assert sorted(grouped) == sorted(derived.defined_centers)
    assert len(summary["activations"]["personality"]) == len(summary["activations"]["design"]) == 13
    assert summary["activations"]["personality"][0]["planet"] == "Sun"
    reopened = c.get(f"/api/conversations/{reply['conversation']['id']}").json()
    assert reopened["chart"] == summary and reopened["chart_error"] is None


def test_a_conversation_without_a_chart_has_no_summary(web, store, fake):
    _, constructor = fake
    c = client(web, store, constructor)
    reply = ask(c).json()
    assert reply["chart"] is None
    reopened = c.get(f"/api/conversations/{reply['conversation']['id']}").json()
    assert reopened["chart"] is None and reopened["chart_error"] is None


def test_the_summary_leaves_out_values_the_rules_could_not_derive(web):
    # Gates 24 and 61 define only Head and Ajna: a Projector whose Authority the rules cannot derive.
    chart = chart_from_payload(payload_with_gates(24, 61))
    assert chart.validation_result.is_valid and chart.derived_chart_data.basic_info.authority == "Needs Review"
    summary = web.chart_summary("chart.png", chart)
    assert "Authority" not in [fact["label"] for fact in summary["basics"]]
    assert "Needs Review" not in str(summary)


def test_an_unreadable_saved_chart_still_opens_the_history_and_says_why(web, store, chart_flow, db_path):
    c = client(web, store, chart_flow.factory)
    conversation = ask(c, image=IMAGE).json()["conversation"]["id"]
    with sqlite3.connect(db_path) as db:
        db.execute("UPDATE charts SET chart_json = ?", ('{"raw_vision": "private-observed-value"}',))
    reopened = c.get(f"/api/conversations/{conversation}")
    assert reopened.status_code == 200 and len(reopened.json()["messages"]) == 1
    assert reopened.json()["chart"] is None and "upload the chart again" in reopened.json()["chart_error"]
    assert "private-observed-value" not in reopened.text


STAGE_KEYS = {
    "name",
    "seconds",
    "error",
    "model",
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "reasoning_tokens",
}


def answer_logs(caplog):
    records = [r for r in caplog.records if r.name == "human_design.web"]
    assert all(r.getMessage().startswith("answer {") for r in records)
    return [(r.levelno, json.loads(r.getMessage().removeprefix("answer "))) for r in records]


def test_each_answer_logs_one_line_of_stage_timings_and_nothing_private(web, store, chart_flow, caplog):
    caplog.set_level(logging.INFO, logger="human_design.web")
    c = client(web, store, chart_flow.factory)
    first = ask(c, image=("Rina chart.png", b"synthetic-image", "image/png"))
    conversation = first.json()["conversation"]["id"]
    assert ask(c, "And my channels?", conversation=conversation).status_code == 200
    logs = answer_logs(caplog)
    assert [(level, line["http"], line["status"]) for level, line in logs] == [(logging.INFO, 200, "ok")] * 2
    retrieval = ["dense_retrieval", "sparse_retrieval", "rerank", "generation"]
    assert [s["name"] for s in logs[0][1]["stages"]] == ["chart_extraction", *retrieval]
    assert [s["name"] for s in logs[1][1]["stages"]] == ["rewrite", *retrieval]  # the saved chart skips Vision
    for _, line in logs:
        assert set(line) == {"http", "status", "seconds", "stages"}
        assert all(set(s) <= STAGE_KEYS for s in line["stages"])
    private = ["How should I make decisions?", "And my channels?", "Rina chart.png", conversation]
    private += [c.cookies["hd_owner"], "Synthetic reference passage.", "A reflective answer", "127.0.0.1", "testclient"]
    assert all(value not in caplog.text for value in private)


def test_failed_and_rejected_answers_log_their_http_status_without_details(web, store, chart_flow, caplog):
    caplog.set_level(logging.INFO, logger="human_design.web")
    chart_flow.generator.side_effect = RuntimeError(PRIVATE)
    c = client(web, store, chart_flow.factory)
    assert ask(c, image=IMAGE).status_code == 500
    assert ask(c, "   ").status_code == 400
    (failed_level, failed), (rejected_level, rejected) = answer_logs(caplog)
    assert failed_level == logging.WARNING and failed["http"] == 500 and "status" not in failed
    assert failed["stages"][-1]["name"] == "generation" and failed["stages"][-1]["error"] == "RuntimeError"
    assert rejected_level == logging.INFO and rejected["http"] == 400 and rejected["stages"] == []
    assert all(value not in caplog.text for value in PRIVATE.split())


def test_main_writes_answer_lines_to_stderr_without_access_logs(web, tmp_path, monkeypatch, capsys):
    logger = logging.getLogger("human_design.web")
    saved = (list(logger.handlers), logger.propagate, logger.level)
    run = Mock()
    monkeypatch.setattr(web.uvicorn, "run", run)
    try:
        assert web.main(["--db", str(tmp_path / "web.sqlite3")]) == 0
        web._log_answer(200, "ok", RequestTrace(seconds=1.5))
    finally:
        logger.handlers[:] = saved[0]
        logger.propagate = saved[1]
        logger.setLevel(saved[2])
    assert run.call_args.kwargs["access_log"] is False
    *_, line = capsys.readouterr().err.splitlines()
    assert re.fullmatch(
        r"\S+ \S+ INFO answer \{\"http\":200,\"status\":\"ok\",\"seconds\":1\.5,\"stages\":\[\]\}", line
    )


def usage(input_tokens, output_tokens):
    return SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens)


def test_answers_show_their_time_and_tokens_and_keep_them_when_reopened(web, store, chart_flow):
    answer = chart_flow.generator.side_effect

    def extract(image_path):
        record_usage("vision-model", usage(2400, 5100))
        return chart_flow.chart

    def generate(prompt, config):
        record_usage("generation-model", usage(900, 150))
        return answer(prompt, config)

    chart_flow.extractor.side_effect, chart_flow.generator.side_effect = extract, generate
    c = client(web, store, chart_flow.factory)
    first = ask(c, image=IMAGE).json()
    second = ask(c, "And my channels?", conversation=first["conversation"]["id"]).json()
    shown = [first["message"]["answer"]["usage"], second["message"]["answer"]["usage"]]
    assert re.fullmatch(r"\d+\.\d s · 8,550 tokens", shown[0])  # Vision and the answer
    assert re.fullmatch(r"\d+\.\d s · 1,050 tokens", shown[1])  # the saved chart skips Vision
    reopened = c.get(f"/api/conversations/{first['conversation']['id']}").json()
    assert [m["answer"]["usage"] for m in reopened["messages"]] == shown
    saved = store.messages(c.cookies["hd_owner"], first["conversation"]["id"])
    assert [set(m.answer["usage"]) for m in saved] == [{"seconds", "tokens"}] * 2
    assert [m.answer["usage"]["tokens"] for m in saved] == [8550, 1050]


def test_answers_without_stages_or_token_counts_show_less(web, store, chart_flow):
    c = client(web, store, chart_flow.factory)
    focus = ask(c, "Give me a complete reading").json()["message"]["answer"]
    assert focus["status"] == "needs_focus" and focus["usage"] is None  # nothing ran
    plain = ask(c, "What is Authority?").json()["message"]["answer"]
    assert re.fullmatch(r"\d+\.\d s", plain["usage"])  # fake providers report no tokens


@pytest.mark.parametrize(
    ("saved", "shown"),
    [
        ({"seconds": 12.345, "tokens": 6800}, "12.3 s · 6,800 tokens"),
        ({"seconds": 95.0, "tokens": 1}, "95.0 s · 1 token"),
        ({"seconds": 0.04, "tokens": None}, "0.0 s"),
        (None, None),
    ],
)
def test_usage_text(web, saved, shown):
    assert web.usage_text(saved) == shown


def test_answers_saved_before_usage_was_recorded_still_display(web):
    saved = web.stored_answer(result())
    del saved["usage"]
    assert web.display_answer(saved)["usage"] is None
