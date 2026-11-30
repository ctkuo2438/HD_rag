"""Fixtures shared across test modules; helpers live in chart_fixtures.py."""

import pytest
from chart_fixtures import chart_from_payload, chart_payload, without_personality_sun


@pytest.fixture
def chart():
    """The sanitized fixture chart: a valid Manifesting Generator with Single Definition."""
    result = chart_from_payload(chart_payload())
    assert result.validation_result.is_valid
    return result


@pytest.fixture
def invalid_chart(chart):
    """The fixture chart without its Personality Sun, so validation fails."""
    result = without_personality_sun(chart)
    assert not result.validation_result.is_valid
    return result
