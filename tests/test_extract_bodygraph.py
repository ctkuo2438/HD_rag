import json
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from human_design.tracing import TokenUsage, request_trace, stage
from human_design.vision.client import VisionClientError, extract_bodygraph_raw_json
from human_design.vision.config import VisionConfig
from human_design.vision.models import BodyGraphExtractionResult
from human_design.vision.parser import BodyGraphParseError


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts/extract_bodygraph.py"
IMAGE_PATH = REPO_ROOT / "tests/fixtures/bodygraph/test1.png"
MOCK_RESPONSE_PATH = REPO_ROOT / "tests/fixtures/bodygraph/test1_raw_response.json"
ENV_EXAMPLE_PATH = REPO_ROOT / ".env.example"
FAKE_API_KEY = "fake-api-key-that-must-never-be-printed"
FAKE_BASE64 = "A" * 180
VISION_ENV_VARS = (
    "OPENAI_API_KEY",
    "HD_VISION_MODEL",
    "HD_VISION_REASONING_EFFORT",
    "HD_VISION_REAL_API",
)


def _config(*, real_api_enabled: bool, api_key: str | None = None) -> VisionConfig:
    return VisionConfig(
        model="gpt-5.5",
        reasoning_effort="high",
        real_api_enabled=real_api_enabled,
        openai_api_key=api_key,
    )


def _run_cli(
    *args: str,
    cwd: Path,
    env_updates: dict[str, str | None] | None = None,
):
    env = os.environ.copy()
    for name in VISION_ENV_VARS:
        env.pop(name, None)
    for key, value in (env_updates or {}).items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _load_cli_module():
    spec = importlib.util.spec_from_file_location("extract_bodygraph_cli", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mock_client_returns_json_without_api_key() -> None:
    raw_json = extract_bodygraph_raw_json(
        image_path=IMAGE_PATH,
        config=_config(real_api_enabled=False),
        mock_response_path=MOCK_RESPONSE_PATH,
    )

    assert json.loads(raw_json)["personality"]["sun"] == "61.4"


def test_client_requires_mock_or_explicit_real_api() -> None:
    with pytest.raises(VisionClientError, match=r"HD_VISION_REAL_API=1|mock response"):
        extract_bodygraph_raw_json(
            image_path=IMAGE_PATH,
            config=_config(real_api_enabled=False),
        )


def test_real_client_requires_api_key_before_api_call() -> None:
    with pytest.raises(VisionClientError, match="OPENAI_API_KEY"):
        extract_bodygraph_raw_json(
            image_path=IMAGE_PATH,
            config=_config(real_api_enabled=True),
        )


def test_real_client_passes_model_and_reasoning_effort_separately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_request: dict[str, object] = {}

    class FakeResponses:
        def create(self, **kwargs: object) -> SimpleNamespace:
            captured_request.update(kwargs)
            return SimpleNamespace(output_text='{"mock": "response"}')

    class FakeOpenAI:
        def __init__(self, *, api_key: str, timeout: float, max_retries: int) -> None:
            # Keyword-only, no defaults: the client must explicitly pass a
            # finite timeout and disable SDK retries, so one extraction makes
            # at most one paid request.
            assert api_key == "offline-fake-key"
            assert timeout > 0
            assert max_retries == 0
            self.responses = FakeResponses()

    monkeypatch.setattr("openai.OpenAI", FakeOpenAI)
    config = VisionConfig(
        model="gpt-5.5",
        reasoning_effort="xhigh",
        real_api_enabled=True,
        openai_api_key="offline-fake-key",
    )

    raw_json = extract_bodygraph_raw_json(
        image_path=IMAGE_PATH,
        config=config,
    )

    assert raw_json == '{"mock": "response"}'
    assert captured_request["model"] == "gpt-5.5"
    assert captured_request["reasoning"] == {"effort": "xhigh"}
    assert captured_request["store"] is False

    text_config = captured_request["text"]
    assert isinstance(text_config, dict)
    response_format = text_config["format"]
    assert isinstance(response_format, dict)
    assert response_format["type"] == "json_schema"
    assert response_format["name"] == "bodygraph_raw_extraction"
    assert response_format["strict"] is True

    schema = response_format["schema"]
    assert isinstance(schema, dict)
    expected_top_level = {
        "personality",
        "design",
        "visually_defined_centers",
        "visually_active_gates",
        "visible_colored_channels",
        "uncertain_items",
    }
    assert set(schema["required"]) == expected_top_level
    assert schema["additionalProperties"] is False
    properties = schema["properties"]
    assert isinstance(properties, dict)
    planetary_fields = {
        "sun",
        "earth",
        "north_node",
        "south_node",
        "moon",
        "mercury",
        "venus",
        "mars",
        "jupiter",
        "saturn",
        "uranus",
        "neptune",
        "pluto",
    }
    assert set(properties["personality"]["properties"]) == planetary_fields
    assert set(properties["design"]["properties"]) == planetary_fields
    assert properties["personality"]["additionalProperties"] is False
    assert properties["design"]["additionalProperties"] is False
    uncertain_item = properties["uncertain_items"]["items"]
    assert uncertain_item["additionalProperties"] is False
    assert set(uncertain_item["required"]) == {
        "field_path",
        "observed_value",
        "reason",
        "confidence",
    }
    observed_value_types = {option["type"] for option in uncertain_item["properties"]["observed_value"]["anyOf"]}
    assert observed_value_types == {"string", "integer", "number", "null"}
    final_human_design_fields = {
        "type",
        "authority",
        "profile",
        "definition",
        "strategy",
        "active_channels",
        "defined_centers",
    }
    assert not final_human_design_fields & set(properties)

    def assert_all_object_schemas_are_strict(node: object) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
            for child in node.values():
                assert_all_object_schemas_are_strict(child)
        elif isinstance(node, list):
            for child in node:
                assert_all_object_schemas_are_strict(child)

    assert_all_object_schemas_are_strict(schema)


def test_real_client_records_vision_token_usage_for_the_open_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    usage = SimpleNamespace(
        input_tokens=2400,
        input_tokens_details=SimpleNamespace(cached_tokens=0),
        output_tokens=5100,
        output_tokens_details=SimpleNamespace(reasoning_tokens=4300),
    )

    class FakeOpenAI:
        def __init__(self, **_kwargs: object) -> None:
            self.responses = SimpleNamespace(
                create=lambda **_request: SimpleNamespace(output_text='{"mock": "response"}', usage=usage)
            )

    monkeypatch.setattr("openai.OpenAI", FakeOpenAI)
    with request_trace() as trace, stage("chart_extraction"):
        extract_bodygraph_raw_json(image_path=IMAGE_PATH, config=_config(real_api_enabled=True, api_key=FAKE_API_KEY))

    assert trace.stages[0].usage == TokenUsage("gpt-5.5", 2400, 0, 5100, 4300)
    assert FAKE_API_KEY not in json.dumps(trace.summary())


def test_client_rejects_missing_image_in_mock_mode(tmp_path: Path) -> None:
    with pytest.raises(VisionClientError, match="Image file not found"):
        extract_bodygraph_raw_json(
            image_path=tmp_path / "missing.png",
            config=_config(real_api_enabled=False),
            mock_response_path=MOCK_RESPONSE_PATH,
        )


def _mock_provider_failure(
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> RuntimeError:
    provider_error = RuntimeError(
        f"private provider response; credential={FAKE_API_KEY}; request_payload=data:image/png;base64,{FAKE_BASE64}"
    )

    class FakeResponses:
        def create(self, **kwargs: object) -> None:
            raise provider_error

    class FakeOpenAI:
        def __init__(self, **kwargs: object) -> None:
            if failure_stage == "initialization":
                raise provider_error
            self.responses = FakeResponses()

    monkeypatch.setattr("openai.OpenAI", FakeOpenAI)
    return provider_error


@pytest.mark.parametrize("failure_stage", ["initialization", "request"])
def test_real_client_sanitizes_provider_errors(
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    provider_error = _mock_provider_failure(monkeypatch, failure_stage)

    with pytest.raises(VisionClientError) as exc_info:
        extract_bodygraph_raw_json(
            image_path=IMAGE_PATH,
            config=_config(real_api_enabled=True, api_key=FAKE_API_KEY),
        )

    assert exc_info.value.__cause__ is provider_error
    assert str(exc_info.value) == ("Vision API request failed. Check your API configuration and try again.")


@pytest.mark.parametrize("failure_stage", ["initialization", "request"])
@pytest.mark.parametrize("json_mode", [False, True])
def test_cli_sanitizes_provider_errors(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure_stage: str,
    json_mode: bool,
) -> None:
    _mock_provider_failure(monkeypatch, failure_stage)
    module = _load_cli_module()
    config = _config(real_api_enabled=True, api_key=FAKE_API_KEY)
    monkeypatch.setattr(module, "load_vision_config", lambda: config)

    status = module.main([str(IMAGE_PATH)] + (["--json"] if json_mode else []))
    captured = capsys.readouterr()

    assert status == 1
    assert captured.out == ""
    assert captured.err == (
        "BodyGraph extraction failed: Vision API request failed. Check your API configuration and try again.\n"
    )


@pytest.mark.parametrize("json_mode", [False, True])
def test_cli_does_not_print_unexpected_exception_details(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    json_mode: bool,
) -> None:
    module = _load_cli_module()
    monkeypatch.setattr(module, "load_vision_config", lambda: _config(real_api_enabled=False))

    def fail_extraction(**kwargs: object) -> None:
        try:
            raise RuntimeError(f"private provider response: {FAKE_API_KEY}")
        except RuntimeError as exc:
            raise RuntimeError(f"private request payload: {FAKE_BASE64}") from exc

    monkeypatch.setattr(module, "extract_bodygraph", fail_extraction)

    status = module.main([str(IMAGE_PATH)] + (["--json"] if json_mode else []))
    captured = capsys.readouterr()

    assert status == 1
    assert captured.out == ""
    assert captured.err == "BodyGraph extraction failed unexpectedly.\n"


def test_official_pipeline_returns_typed_extraction_result() -> None:
    from human_design.vision.pipeline import extract_bodygraph

    result = extract_bodygraph(
        image_path=IMAGE_PATH,
        config=_config(real_api_enabled=False),
        mock_response_path=MOCK_RESPONSE_PATH,
    )

    assert isinstance(result, BodyGraphExtractionResult)
    assert result.raw_vision.personality.sun is not None
    assert result.derived_chart_data.basic_info.profile == "4/6"
    assert result.validation_result.is_valid is True


def test_official_pipeline_preserves_existing_parser_error(tmp_path: Path) -> None:
    from human_design.vision.pipeline import extract_bodygraph

    invalid_response = tmp_path / "invalid.json"
    invalid_response.write_text("{}", encoding="utf-8")

    with pytest.raises(BodyGraphParseError, match="Missing required top-level field"):
        extract_bodygraph(
            image_path=IMAGE_PATH,
            config=_config(real_api_enabled=False),
            mock_response_path=invalid_response,
        )


def test_cli_delegates_to_official_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from human_design.vision.pipeline import extract_bodygraph

    expected_result = extract_bodygraph(
        image_path=IMAGE_PATH,
        config=_config(real_api_enabled=False),
        mock_response_path=MOCK_RESPONSE_PATH,
    )
    module = _load_cli_module()
    calls: list[tuple[Path, VisionConfig, Path | None]] = []
    config = _config(real_api_enabled=False)

    def fake_extract_bodygraph(
        *,
        image_path: Path,
        config: VisionConfig,
        mock_response_path: Path | None = None,
    ) -> BodyGraphExtractionResult:
        calls.append((image_path, config, mock_response_path))
        return expected_result

    monkeypatch.setattr(module, "load_vision_config", lambda: config)
    monkeypatch.setattr(module, "extract_bodygraph", fake_extract_bodygraph)

    status = module.main([str(IMAGE_PATH), "--mock-response", str(MOCK_RESPONSE_PATH), "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert status == 0
    assert calls == [(IMAGE_PATH, config, MOCK_RESPONSE_PATH)]
    assert set(payload) == {
        "raw_vision",
        "derived_chart_data",
        "validation_result",
    }


def test_human_readable_cli_mock_smoke_flow_is_safe(tmp_path: Path) -> None:
    result = _run_cli(
        str(IMAGE_PATH),
        "--mock-response",
        str(MOCK_RESPONSE_PATH),
        cwd=tmp_path,
        env_updates={"OPENAI_API_KEY": FAKE_API_KEY},
    )

    assert result.returncode == 0, result.stderr
    assert "Raw Vision extraction" in result.stdout
    assert "Derived chart data" in result.stdout
    assert "Validation warnings" in result.stdout
    assert "Validation is_valid" in result.stdout
    assert FAKE_API_KEY not in result.stdout + result.stderr
    assert "OPENAI_API_KEY" not in result.stdout
    assert "data:image" not in result.stdout
    assert FAKE_BASE64 not in result.stdout


def test_json_cli_mock_smoke_flow_is_serializable_and_safe(tmp_path: Path) -> None:
    result = _run_cli(
        str(IMAGE_PATH),
        "--mock-response",
        str(MOCK_RESPONSE_PATH),
        "--json",
        cwd=tmp_path,
        env_updates={"OPENAI_API_KEY": FAKE_API_KEY},
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert set(payload) == {
        "raw_vision",
        "derived_chart_data",
        "validation_result",
    }
    rendered = json.dumps(payload)
    assert FAKE_API_KEY not in rendered
    assert "data:image" not in rendered
    assert FAKE_BASE64 not in rendered


def test_cli_disabled_real_api_exits_clearly_without_openai_call(
    tmp_path: Path,
) -> None:
    result = _run_cli(str(IMAGE_PATH), cwd=tmp_path)

    assert result.returncode != 0
    assert "HD_VISION_REAL_API=1" in result.stderr
    assert "mock response" in result.stderr


def test_cli_real_api_without_key_exits_clearly(tmp_path: Path) -> None:
    result = _run_cli(
        str(IMAGE_PATH),
        cwd=tmp_path,
        env_updates={"HD_VISION_REAL_API": "1", "OPENAI_API_KEY": None},
    )

    assert result.returncode != 0
    assert "OPENAI_API_KEY" in result.stderr
    assert FAKE_API_KEY not in result.stderr


def test_cli_missing_image_exits_nonzero(tmp_path: Path) -> None:
    result = _run_cli(
        str(tmp_path / "missing.png"),
        "--mock-response",
        str(MOCK_RESPONSE_PATH),
        cwd=tmp_path,
    )

    assert result.returncode != 0
    assert "Image file not found" in result.stderr


def test_cli_loads_only_controlled_working_directory_dotenv(
    tmp_path: Path,
) -> None:
    (tmp_path / ".env").write_text(
        "HD_VISION_REAL_API=invalid-controlled-value\n",
        encoding="utf-8",
    )

    result = _run_cli(str(IMAGE_PATH), cwd=tmp_path)

    assert result.returncode != 0
    assert "HD_VISION_REAL_API must be one of" in result.stderr
    assert "OPENAI_API_KEY" not in result.stderr


def test_env_example_documents_safe_phase2_defaults() -> None:
    contents = ENV_EXAMPLE_PATH.read_text(encoding="utf-8")

    assert "HD_VISION_MODEL=gpt-6.2-astra" in contents
    assert "HD_VISION_REASONING_EFFORT=high" in contents
    assert "HD_VISION_REAL_API=0" in contents
    assert "sk-" not in contents
    assert "/Users/" not in contents
    assert "/home/" not in contents
