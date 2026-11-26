"""Offline contracts for the FastAPI web app, using its real routes and injected pipelines."""

import importlib.util
import re
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from human_design.rag.config import load_config
from human_design.rag.models import RetrievedChunk
from human_design.rag.reranker import NoOpReranker
from human_design.reading.models import (
    AnswerResult,
    AnswerStatus,
    ChartFact,
    ChartImageQuestionRequest,
    KnowledgeQuestionRequest,
    SourceCitation,
)
from human_design.reading.pipeline import ReadingPipeline, ReadingPipelineError
from human_design.reading.prompt import build_source_citations
from human_design.reading.query_builder import InvalidQuestionError
from human_design.vision.interpreter import interpret_bodygraph
from human_design.vision.models import BodyGraphExtractionResult, ParseResult
from human_design.vision.parser import parse_bodygraph_raw_extraction_json
from human_design.vision.validation import validate_bodygraph_extraction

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


def client(web, factory=None):
    return TestClient(web.create_app() if factory is None else web.create_app(factory))


def ask(c, question="How should I make decisions?", image=None):
    return c.post("/api/answer", data={"question": question}, files={"image": image} if image else None)


def test_page_assets_and_health_load_without_a_pipeline(web, fake):
    _, constructor = fake
    c = client(web, constructor)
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
    constructor.assert_not_called()


def test_page_loads_nothing_from_other_origins():
    web_dir = ROOT / "scripts/web"
    for path in web_dir.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8").replace("http://www.w3.org/2000/svg", "")
            assert "http://" not in text and "https://" not in text and "//" + "cdn" not in text, path


def test_interface_text_is_english(web):
    # Questions may still be asked in Chinese; only the interface itself is English.
    han = re.compile(r"[㐀-鿿豈-﫿　-〿＀-￯]")
    assert '<html lang="en">' in (ROOT / "scripts/web/index.html").read_text(encoding="utf-8")
    for path in (ROOT / "scripts/web").rglob("*"):
        if path.is_file():
            assert not han.search(path.read_text(encoding="utf-8")), path
    messages = [*web._FACT_LABELS.values(), web._INVALID_QUESTION, web._INVALID_IMAGE_TYPE]
    messages += [web._INVALID_IMAGE_SIZE, web._RESUBMIT, web._UNEXPECTED]
    assert not [message for message in messages if han.search(message)]


def test_responses_carry_security_headers_and_answers_are_not_cached(web, fake):
    _, constructor = fake
    c = client(web, constructor)
    page, answer = c.get("/"), ask(c)
    for response in (page, answer):
        policy = response.headers["content-security-policy"]
        assert "default-src 'none'" in policy and "img-src 'self' blob:" in policy
        assert "frame-ancestors 'none'" in policy
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["referrer-policy"] == "no-referrer"
    assert answer.headers["cache-control"] == "no-store"
    assert page.headers["cache-control"] == "no-cache"


def test_knowledge_answer_returns_only_public_display_fields(web, fake):
    service, constructor = fake
    response = ask(client(web, constructor), "  What is Sacral Authority?  ")
    assert response.status_code == 200
    service.answer_knowledge_question.assert_called_once_with(KnowledgeQuestionRequest("What is Sacral Authority?"))
    service.answer_chart_image_question.assert_not_called()
    answer = response.json()["answer"]
    assert answer["question"] == "What is Sacral Authority?"
    assert answer["status"] == "ok" and answer["tone"] == "answer" and answer["text"] is None
    assert "<strong>reflective</strong>" in answer["html"] and "[S1]" in answer["html"]
    assert answer["citations"] == [{"id": "S1", "source": "reference.pdf", "page": "7"}]
    assert answer["chart_facts"] == [{"label": "Authority", "value": "Sacral"}]
    assert answer["warnings"] == ["This is reflective information."]
    for forbidden in ("canonical-test-id", "derived_chart_data", "dense_score", "rrf_score"):
        assert forbidden not in response.text
    assert "set-cookie" not in response.headers  # knowledge questions need no session


@pytest.mark.parametrize("failure", [False, True])
def test_chart_upload_uses_safe_temporary_path_and_always_cleans_it(web, fake, tmp_path, failure):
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
    response = ask(client(web, constructor), image=("../../private-name.png", b"synthetic-image", "image/png"))
    service.answer_chart_image_question.assert_called_once()
    service.answer_knowledge_question.assert_not_called()
    assert paths and not paths[0].exists() and not paths[0].parent.exists()
    assert (response.status_code == 500) is failure
    for value in (*PRIVATE.split(), str(paths[0]), "private-name"):
        assert value not in response.text


@pytest.mark.parametrize("query", ["", " \n "], ids=["empty", "blank"])
def test_invalid_query_stops_before_pipeline_or_upload_processing(web, fake, query, monkeypatch):
    service, constructor = fake
    monkeypatch.setattr("tempfile.TemporaryDirectory", Mock(side_effect=AssertionError("no image copy")))
    response = ask(client(web, constructor), query, IMAGE)
    assert response.status_code == 400 and "1 to 2,000" in response.json()["error"]
    assert "set-cookie" not in response.headers
    constructor.assert_not_called()
    service.answer_chart_image_question.assert_not_called()


def test_query_limit_is_enforced_before_reading_upload(web, fake):
    _, constructor = fake
    upload = web.ImageUpload("chart.png", 10, Mock(side_effect=AssertionError("must not read")))
    session = web.SessionCharts(web.ChartSessions(), None)
    with pytest.raises(InvalidQuestionError):
        web.answer_question("界" * 2001, upload, new_pipeline=constructor, charts=session)
    upload.read.assert_not_called()
    constructor.assert_not_called()
    assert session.session_id is None


def test_exactly_2000_characters_can_be_submitted(web, fake):
    service, constructor = fake
    assert ask(client(web, constructor), "界" * 2000).status_code == 200
    service.answer_knowledge_question.assert_called_once_with(KnowledgeQuestionRequest("界" * 2000))


@pytest.mark.parametrize(
    "name,size",
    [("private.txt", 10), ("chart.png", 0), ("chart.png", 20 * 1024 * 1024 + 1)],
    ids=["unsupported-type", "empty-file", "over-limit"],
)
def test_invalid_upload_stops_before_reading_bytes_or_constructing_pipeline(web, fake, name, size):
    _, constructor = fake
    upload = web.ImageUpload(name, size, Mock(side_effect=AssertionError("must not read")))
    session = web.SessionCharts(web.ChartSessions(), None)
    with pytest.raises(web.InvalidUploadError) as caught:
        web.answer_question("What is Authority?", upload, new_pipeline=constructor, charts=session)
    assert name not in str(caught.value)
    upload.read.assert_not_called()
    constructor.assert_not_called()


def test_upload_type_and_empty_file_errors_reach_the_page_without_the_filename(web, fake):
    _, constructor = fake
    c = client(web, constructor)
    wrong = ask(c, image=("private-notes.txt", b"text", "text/plain"))
    empty = ask(c, image=("private-chart.png", b"", "image/png"))
    assert wrong.status_code == empty.status_code == 400
    assert "PNG" in wrong.json()["error"] and "20 MB" in empty.json()["error"]
    assert "private" not in wrong.text + empty.text
    constructor.assert_not_called()


def test_oversized_or_unsized_requests_are_rejected_before_parsing(web, fake):
    _, constructor = fake
    c = client(web, constructor)
    too_large = c.post("/api/answer", content=b"x", headers={"content-length": str(21 * 1024 * 1024)})
    assert too_large.status_code == 413 and "20 MB" in too_large.json()["error"]
    chunked = c.post(
        "/api/answer", content=iter([b"--x--"]), headers={"content-type": "multipart/form-data; boundary=x"}
    )
    assert chunked.status_code == 411
    constructor.assert_not_called()


def test_malformed_form_errors_never_echo_submitted_values(web, fake):
    _, constructor = fake
    response = client(web, constructor).post(
        "/api/answer", data={"question": "What is Authority?", "image": "private-not-a-file"}
    )
    assert response.status_code == 400
    assert "private-not-a-file" not in response.text
    constructor.assert_not_called()


@pytest.mark.parametrize("query", ["Give me a complete reading of my chart.", "完整解讀我的人類圖"])
@pytest.mark.parametrize("with_image", [False, True])
def test_broad_question_uses_existing_guard_without_providers(web, query, with_image):
    response = ask(client(web), query, IMAGE if with_image else None)
    assert response.status_code == 200
    answer = response.json()["answer"]
    assert answer["status"] == "needs_focus" and answer["tone"] == "info" and answer["html"] is None
    assert "specific topic" in answer["text"]


@pytest.mark.parametrize(
    "status", [AnswerStatus.INVALID_CHART, AnswerStatus.INSUFFICIENT_EVIDENCE, AnswerStatus.NEEDS_FOCUS]
)
def test_normal_non_answer_results_are_shown_as_plain_notices(web, fake, status):
    service, constructor = fake
    service.answer_knowledge_question.return_value = result(status)
    answer = ask(client(web, constructor)).json()["answer"]
    assert answer["status"] == status.value and answer["tone"] == "info"
    assert answer["html"] is None and "focused topic" in answer["text"]
    assert answer["citations"] == []


def test_unexpected_failure_hides_private_details_from_page_and_logs(web, fake, caplog):
    service, constructor = fake
    service.answer_knowledge_question.side_effect = RuntimeError(PRIVATE)
    response = ask(client(web, constructor), "What is Gate 42?")
    assert response.status_code == 500 and "answer" not in response.json()
    assert all(value not in response.text + caplog.text for value in PRIVATE.split())


def test_safe_operational_error_keeps_actionable_configuration_hint(web, fake):
    service, constructor = fake
    service.answer_knowledge_question.side_effect = ReadingPipelineError(
        "Enable HD_RAG_REAL_GENERATION=1 for real generation"
    )
    response = ask(client(web, constructor))
    assert response.status_code == 500 and "HD_RAG_REAL_GENERATION" in response.json()["error"]


@pytest.mark.parametrize("with_image,variable", [(False, "HD_RAG_REAL_EMBEDDINGS"), (True, "HD_VISION_REAL_API")])
def test_process_offline_flags_override_dotenv_opt_ins(web, monkeypatch, tmp_path, with_image, variable):
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=fake-key\nCOHERE_API_KEY=fake-cohere-key\n"
        "HD_RAG_REAL_EMBEDDINGS=1\nHD_RAG_REAL_GENERATION=1\n"
        "HD_RAG_RERANK_PROVIDER=cohere\nHD_RAG_REAL_RERANK_API=1\nHD_VISION_REAL_API=1\n"
    )
    monkeypatch.chdir(tmp_path)
    response = ask(client(web), image=IMAGE if with_image else None)
    assert response.status_code == 500 and variable in response.json()["error"]
    assert "fake-key" not in response.text and "fake-cohere-key" not in response.text


def test_answer_markdown_never_renders_raw_html(web, fake):
    service, constructor = fake
    service.answer_knowledge_question.return_value = AnswerResult(
        AnswerStatus.OK, '<img src="x" onerror="alert(1)">Reflective answer [S1]', citations=result().citations
    )
    html = ask(client(web, constructor)).json()["answer"]["html"]
    assert "&lt;img" in html and "<img" not in html


def test_renderer_shows_links_and_images_as_text(web):
    # AnswerResult already rejects these; the renderer is the second guard.
    html = web._MARKDOWN.render("See [the book](page), ![chart](leak), <https://example.test> and\n\n[ref]: leak")
    assert "<a " not in html and "<img" not in html
    assert "[the book](page)" in html and "![chart](leak)" in html and "[ref]: leak" in html


@pytest.fixture
def chart_flow():
    raw = (ROOT / "tests/fixtures/bodygraph/test1_raw_response.json").read_text()
    parsed = parse_bodygraph_raw_extraction_json(raw)
    derived = interpret_bodygraph(parsed.raw_vision)
    chart = BodyGraphExtractionResult(
        parsed.raw_vision,
        derived.derived_chart_data,
        validate_bodygraph_extraction(parse_result=parsed, interpretation_result=derived),
    )
    assert chart.validation_result.is_valid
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
    service = ReadingPipeline(
        config=load_config(env={}),
        extractor=extractor,
        dense_retriever=dense,
        sparse_retriever=sparse,
        reranker=NoOpReranker(),
        generator=generator,
    )
    return SimpleNamespace(
        chart=chart, extractor=extractor, generator=generator, dense=dense, sparse=sparse, factory=lambda: service
    )


def test_same_image_reuses_validated_chart_but_reselects_facts_and_answers(web, chart_flow, monkeypatch):
    c = client(web, chart_flow.factory)
    first = ask(c, image=IMAGE)
    assert first.status_code == 200
    cookie = first.headers["set-cookie"]
    assert "hd_session=" in cookie and "HttpOnly" in cookie and "SameSite=strict" in cookie
    first_prompt = chart_flow.generator.call_args.args[0]
    assert {fact.field for fact in first_prompt.chart_facts} == {"type", "authority", "strategy"}
    # A cache hit must use the typed chart core without creating another image file.
    monkeypatch.setattr("tempfile.TemporaryDirectory", Mock(side_effect=AssertionError("no image copy")))
    second = ask(c, "Explain my Profile", IMAGE)
    assert second.status_code == 200 and "set-cookie" not in second.headers
    chart_flow.extractor.assert_called_once()
    assert chart_flow.generator.call_count == 2
    assert chart_flow.dense.retrieve.call_count == chart_flow.sparse.retrieve.call_count == 2
    assert [f.field for f in chart_flow.generator.call_args.args[0].chart_facts] == ["profile"]
    for private in ("Synthetic reference passage.", "raw_vision", "derived_chart_data"):
        assert private not in first.text + second.text


def test_image_cache_uses_content_not_filename_and_can_revisit_an_image(web, chart_flow):
    c = client(web, chart_flow.factory)
    uploads = [
        ("chart.png", b"image-a", 1),
        ("renamed.png", b"image-a", 1),
        ("renamed.png", b"image-b", 2),
        ("chart.png", b"image-a", 2),
    ]
    for name, content, expected_extractions in uploads:
        assert ask(c, image=(name, content, "image/png")).status_code == 200
        assert chart_flow.extractor.call_count == expected_extractions
    assert chart_flow.generator.call_count == 4


def test_chart_cache_is_not_shared_between_browser_sessions(web, chart_flow):
    app = web.create_app(chart_flow.factory)
    for _ in range(2):
        c = TestClient(app)  # a new browser: same server, empty cookie jar
        assert ask(c, image=("chart.png", b"same-image", "image/png")).status_code == 200
        assert ask(c, "Explain my Profile", ("chart.png", b"same-image", "image/png")).status_code == 200
    assert chart_flow.extractor.call_count == 2
    assert chart_flow.generator.call_count == 4


def test_a_session_id_the_server_did_not_issue_is_never_adopted(web, chart_flow):
    app = web.create_app(chart_flow.factory)
    owner = TestClient(app)
    ask(owner, image=IMAGE)
    stranger = TestClient(app, cookies={"hd_session": "A" * 43})
    response = ask(stranger, "Explain my Profile", IMAGE)
    assert response.status_code == 200
    assert "A" * 43 not in response.headers["set-cookie"]
    assert chart_flow.extractor.call_count == 2


@pytest.mark.parametrize("failure", ["invalid-chart", "extraction-error"])
def test_failed_or_invalid_extractions_are_not_cached(web, chart_flow, failure, caplog):
    raw = replace(chart_flow.chart.raw_vision, personality=replace(chart_flow.chart.raw_vision.personality, sun=None))
    derived = interpret_bodygraph(raw)
    invalid = BodyGraphExtractionResult(
        raw,
        derived.derived_chart_data,
        validate_bodygraph_extraction(parse_result=ParseResult(raw), interpretation_result=derived),
    )
    assert not invalid.validation_result.is_valid
    chart_flow.extractor.side_effect = [
        invalid if failure == "invalid-chart" else RuntimeError(PRIVATE),
        chart_flow.chart,
    ]
    c = client(web, chart_flow.factory)
    first = ask(c, image=("chart.png", b"retry-image", "image/png"))
    chart_flow.generator.assert_not_called()
    chart_flow.dense.retrieve.assert_not_called()
    chart_flow.sparse.retrieve.assert_not_called()
    if failure == "invalid-chart":
        assert first.json()["answer"]["status"] == "invalid_chart"
    else:
        assert first.status_code == 500
    assert ask(c, image=("chart.png", b"retry-image", "image/png")).status_code == 200
    assert ask(c, "Explain my Profile", ("chart.png", b"retry-image", "image/png")).status_code == 200
    assert chart_flow.extractor.call_count == 2
    assert chart_flow.generator.call_count == 2
    assert all(value not in first.text + caplog.text for value in PRIVATE.split())


def test_valid_extraction_remains_cached_when_later_generation_fails(web, chart_flow, caplog):
    generate = chart_flow.generator.side_effect

    def fail_once(prompt, config):
        if chart_flow.generator.call_count == 1:
            raise RuntimeError(PRIVATE)
        return generate(prompt, config)

    chart_flow.generator.side_effect = fail_once
    c = client(web, chart_flow.factory)
    failed = ask(c, image=IMAGE)
    assert failed.status_code == 500
    assert ask(c, "Explain my Profile", IMAGE).status_code == 200
    chart_flow.extractor.assert_called_once()
    assert chart_flow.generator.call_count == 2
    assert all(value not in failed.text + caplog.text for value in PRIVATE.split())


@pytest.mark.parametrize("query", ["", "Give me a complete reading of my chart."])
def test_cached_chart_does_not_bypass_query_or_scope_guards(web, chart_flow, query, monkeypatch):
    c = client(web, chart_flow.factory)
    ask(c, image=IMAGE)
    forbidden = Mock(side_effect=AssertionError("input guards must run first"))
    monkeypatch.setattr("human_design.reading.pipeline.build_chart_context", forbidden)
    response = ask(c, query, IMAGE)
    forbidden.assert_not_called()
    chart_flow.extractor.assert_called_once()
    chart_flow.generator.assert_called_once()
    chart_flow.dense.retrieve.assert_called_once()
    chart_flow.sparse.retrieve.assert_called_once()
    if query:
        assert response.json()["answer"]["status"] == "needs_focus"
    else:
        assert response.status_code == 400


def test_removing_upload_returns_to_knowledge_mode_without_cached_chart_facts(web, chart_flow):
    c = client(web, chart_flow.factory)
    ask(c, image=IMAGE)
    assert ask(c, "What is Sacral Authority?").status_code == 200
    chart_flow.extractor.assert_called_once()
    assert chart_flow.generator.call_count == 2
    assert chart_flow.generator.call_args.args[0].chart_facts == ()


def test_chart_sessions_expire_when_idle_and_stay_within_limits(web):
    now = [0.0]
    store = web.ChartSessions(idle_seconds=60, max_sessions=2, max_charts=2, clock=lambda: now[0])
    chart = object()
    first, created = store.resolve(None)
    assert created and re.fullmatch(r"[A-Za-z0-9_-]{43}", first)
    for digest in ("a", "b", "c"):
        store.put(first, digest, chart)
    assert store.get(first, "a") is None and store.get(first, "c") is chart  # oldest chart evicted
    assert store.resolve(first) == (first, False)
    second, _ = store.resolve(None)
    third, _ = store.resolve(None)
    assert store.resolve(first)[1] is True  # least recently used session evicted
    now[0] = 61.0
    assert store.resolve(third)[1] is True  # idle session expired
    assert store.get(second, "a") is None
