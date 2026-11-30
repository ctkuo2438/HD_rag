"""Charts for tests, built from one sanitized BodyGraph response through the real parser,
interpreter and validator, so no test hand-writes derived chart data.
"""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from human_design.vision.constants import PLANETARY_FIELDS
from human_design.vision.interpreter import interpret_bodygraph
from human_design.vision.models import BodyGraphExtractionResult, ParseResult
from human_design.vision.parser import parse_bodygraph_raw_extraction_json
from human_design.vision.validation import validate_bodygraph_extraction

CHART_RESPONSE = Path(__file__).parent / "fixtures/bodygraph/test1_raw_response.json"


def chart_payload() -> dict[str, Any]:
    """A fresh copy of the sanitized raw Vision response, safe to edit."""
    return json.loads(CHART_RESPONSE.read_text(encoding="utf-8"))


def chart_from_payload(payload: dict[str, Any]) -> BodyGraphExtractionResult:
    """Parse, interpret and validate a raw Vision payload like the extraction flow does."""
    parsed = parse_bodygraph_raw_extraction_json(json.dumps(payload))
    interpreted = interpret_bodygraph(parsed.raw_vision)
    return BodyGraphExtractionResult(
        parsed.raw_vision,
        interpreted.derived_chart_data,
        validate_bodygraph_extraction(parse_result=parsed, interpretation_result=interpreted),
    )


def payload_with_gates(*gates: int) -> dict[str, Any]:
    """A payload whose 26 activations cycle through these gates, with matching visual evidence."""
    payload = chart_payload()
    for column in ("personality", "design"):
        for index, planet in enumerate(PLANETARY_FIELDS):
            payload[column][planet] = f"{gates[index % len(gates)]}.{index % 6 + 1}"
    derived = chart_from_payload(payload).derived_chart_data
    payload.update(
        visually_defined_centers=list(derived.defined_centers),
        visually_active_gates=list(derived.active_gates),
        visible_colored_channels=list(derived.active_channels),
        uncertain_items=[],
    )
    return payload


def without_personality_sun(chart: BodyGraphExtractionResult) -> BodyGraphExtractionResult:
    """The same chart with an unreadable Personality Sun, which fails validation."""
    raw = replace(chart.raw_vision, personality=replace(chart.raw_vision.personality, sun=None))
    interpreted = interpret_bodygraph(raw)
    return BodyGraphExtractionResult(
        raw,
        interpreted.derived_chart_data,
        validate_bodygraph_extraction(parse_result=ParseResult(raw), interpretation_result=interpreted),
    )
