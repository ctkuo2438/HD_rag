import os
from dataclasses import fields
from pathlib import Path

import pytest

import human_design.vision.config as config_module
from human_design.vision.config import VisionConfig, load_vision_config


VISION_ENV_VARS = (
    "OPENAI_API_KEY",
    "HD_VISION_MODEL",
    "HD_VISION_REASONING_EFFORT",
    "HD_VISION_REAL_API",
)


def _clear_vision_process_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in VISION_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_default_config_values() -> None:
    config = load_vision_config({})

    assert config.model == "gpt-6.2-astra"
    assert config.reasoning_effort == "high"
    assert config.real_api_enabled is False
    assert config.openai_api_key is None
    assert {field.name for field in fields(VisionConfig)} == {
        "model",
        "reasoning_effort",
        "real_api_enabled",
        "openai_api_key",
    }


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on", " On "])
def test_truthy_real_api_values(value: str) -> None:
    assert load_vision_config({"HD_VISION_REAL_API": value}).real_api_enabled is True


@pytest.mark.parametrize(
    "value",
    [None, "", "0", "false", "FALSE", "no", "off", " Off "],
)
def test_falsey_real_api_values(value: str | None) -> None:
    env = {} if value is None else {"HD_VISION_REAL_API": value}

    assert load_vision_config(env).real_api_enabled is False


def test_invalid_real_api_value_raises() -> None:
    with pytest.raises(ValueError, match="HD_VISION_REAL_API"):
        load_vision_config({"HD_VISION_REAL_API": "sometimes"})


def test_empty_api_key_becomes_none() -> None:
    assert load_vision_config({"OPENAI_API_KEY": "  "}).openai_api_key is None


def test_custom_values_are_respected() -> None:
    config = load_vision_config(
        {
            "HD_VISION_MODEL": "custom-model",
            "HD_VISION_REASONING_EFFORT": "xhigh",
        }
    )

    assert config.model == "custom-model"
    assert config.reasoning_effort == "xhigh"


@pytest.mark.parametrize("value", ["none", "low", "medium", "high", "xhigh"])
def test_allowed_reasoning_efforts_are_respected(value: str) -> None:
    config = load_vision_config({"HD_VISION_REASONING_EFFORT": value})

    assert config.reasoning_effort == value


def test_reasoning_effort_is_stripped_and_normalized_to_lowercase() -> None:
    config = load_vision_config({"HD_VISION_REASONING_EFFORT": " HIGH "})

    assert config.reasoning_effort == "high"


def test_blank_reasoning_effort_uses_default() -> None:
    config = load_vision_config({"HD_VISION_REASONING_EFFORT": "  "})

    assert config.reasoning_effort == "high"


def test_invalid_reasoning_effort_raises() -> None:
    with pytest.raises(ValueError, match="HD_VISION_REASONING_EFFORT"):
        load_vision_config({"HD_VISION_REASONING_EFFORT": "fast"})


def test_config_repr_redacts_api_key() -> None:
    secret = "fake-secret-for-repr"
    config = VisionConfig(
        model="model",
        reasoning_effort="high",
        real_api_enabled=True,
        openai_api_key=secret,
    )

    assert secret not in repr(config)


def test_runtime_loads_values_from_explicit_dotenv_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "\n".join(
            (
                "HD_VISION_MODEL=dotenv-model",
                "HD_VISION_REASONING_EFFORT=xhigh",
                "HD_VISION_REAL_API=1",
                "OPENAI_API_KEY=fake-dotenv-key",
            )
        ),
        encoding="utf-8",
    )
    _clear_vision_process_env(monkeypatch)

    config = load_vision_config(dotenv_path=dotenv_path)

    assert config.model == "dotenv-model"
    assert config.reasoning_effort == "xhigh"
    assert config.real_api_enabled is True
    assert config.openai_api_key == "fake-dotenv-key"


def test_dotenv_values_do_not_leak_into_the_process_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("HD_VISION_MODEL=dotenv-model\nOPENAI_API_KEY=fake-dotenv-key\n", encoding="utf-8")
    for name in VISION_ENV_VARS:
        # setenv first so teardown restores "absent" even if the loader leaks a value.
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)

    config = load_vision_config(dotenv_path=dotenv_path)

    assert config.model == "dotenv-model"
    assert config.openai_api_key == "fake-dotenv-key"
    # Loading config must not publish .env values, including the key, to other libraries.
    assert "HD_VISION_MODEL" not in os.environ
    assert "OPENAI_API_KEY" not in os.environ


def test_process_environment_takes_precedence_over_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "HD_VISION_MODEL=dotenv-model\nHD_VISION_REAL_API=0\n",
        encoding="utf-8",
    )
    _clear_vision_process_env(monkeypatch)
    monkeypatch.setenv("HD_VISION_MODEL", "shell-model")
    monkeypatch.setenv("HD_VISION_REAL_API", "1")

    config = load_vision_config(dotenv_path=dotenv_path)

    assert config.model == "shell-model"
    assert config.real_api_enabled is True


def test_explicit_mapping_bypasses_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "HD_VISION_MODEL=dotenv-model\nHD_VISION_REAL_API=1\n",
        encoding="utf-8",
    )

    def fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError(".env must not be read for explicit mappings")

    monkeypatch.setattr(config_module, "dotenv_values", fail_if_called)

    config = load_vision_config(
        {"HD_VISION_MODEL": "mapping-model", "HD_VISION_REAL_API": "0"},
        dotenv_path=dotenv_path,
    )

    assert config.model == "mapping-model"
    assert config.real_api_enabled is False
    assert config.reasoning_effort == "high"


def test_missing_dotenv_uses_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_vision_process_env(monkeypatch)

    config = load_vision_config(dotenv_path=tmp_path / "missing.env")

    assert config.model == "gpt-6.2-astra"
    assert config.reasoning_effort == "high"
    assert config.real_api_enabled is False
    assert config.openai_api_key is None
