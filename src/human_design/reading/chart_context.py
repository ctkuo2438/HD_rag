"""Project validated Phase 2 facts without raw visual evidence or private metadata."""

from collections.abc import Iterable

from human_design.reading.models import ChartContext, ChartFact
from human_design.vision.constants import (
    ALL_CHANNELS,
    CANONICAL_CENTERS,
    CHANNEL_TO_CENTERS,
    PLANETARY_FIELDS,
    UNRESOLVED_BASIC_INFO_VALUES,
)
from human_design.vision.interpreter import derive_definition_groups
from human_design.vision.models import BodyGraphExtractionResult


class InvalidChartError(ValueError):
    """Phase 2 validation prevents use of this chart for personalized retrieval."""


def definition_groups(active_channels: Iterable[str]) -> tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]:
    """Each connected group of defined Centers with the active Channels inside it.

    Uses the same rule that counts the groups for the Definition label.
    """
    channels = set(active_channels)
    return tuple(
        (group, tuple(c for c in ALL_CHANNELS if c in channels and set(CHANNEL_TO_CENTERS[c]) <= set(group)))
        for group in derive_definition_groups(c for c in ALL_CHANNELS if c in channels)
    )


def build_chart_context(bodygraph_result: BodyGraphExtractionResult) -> ChartContext:
    if not isinstance(bodygraph_result, BodyGraphExtractionResult):
        raise TypeError("bodygraph_result must be BodyGraphExtractionResult")
    if not bodygraph_result.validation_result.is_valid:
        raise InvalidChartError("Chart failed Phase 2 validation; personalized context is unavailable")
    derived = bodygraph_result.derived_chart_data
    # A placeholder such as "Needs Review" is not a chart fact. Projecting it would let
    # retrieval and the model treat it as a real Authority; its warning code remains.
    facts = [
        ChartFact(name, value, f"derived_chart_data.basic_info.{name}")
        for name in ("type", "authority", "profile", "strategy", "definition", "not_self_theme", "signature")
        if (value := getattr(derived.basic_info, name)) not in UNRESOLVED_BASIC_INFO_VALUES
    ]
    # The groups behind the Definition label, from the same rule that counts them,
    # so an answer can name them without inferring how channels join centers.
    for number, (group, channels) in enumerate(definition_groups(derived.active_channels), 1):
        facts.append(
            ChartFact(
                "definition_group",
                f"{', '.join(group)} (Channels {', '.join(channels)})",
                f"derived_chart_data.defined_centers[definition_group={number}]",
            )
        )
    facts.extend(
        ChartFact("active_gate", gate, f"derived_chart_data.active_gates[gate={gate}]")
        for gate in sorted(set(derived.active_gates))
    )
    facts.extend(
        ChartFact("active_channel", channel, f"derived_chart_data.active_channels[channel={channel}]")
        for channel in ALL_CHANNELS
        if channel in derived.active_channels
    )
    for defined in (True, False):
        for center in CANONICAL_CENTERS:
            if (center in derived.defined_centers) == defined:
                selector = "center" if defined else "complement_center"
                facts.append(
                    ChartFact(
                        "defined_center" if defined else "undefined_center",
                        center,
                        f"derived_chart_data.defined_centers[{selector}={center}]",
                    )
                )
    for column in ("personality", "design"):
        for planet in PLANETARY_FIELDS:
            activation = getattr(getattr(bodygraph_result.raw_vision, column), planet)
            if activation is not None:
                value = f"{column.title()} {planet.replace('_', ' ').title()} {activation.gate}.{activation.line}"
                facts.append(ChartFact(f"{column}_activation", value, f"raw_vision.{column}.{planet}"))
    # Provider/parser messages may contain observed private data; codes suffice here.
    warnings = tuple(sorted({warning.code.value for warning in bodygraph_result.validation_result.warnings}))
    return ChartContext(tuple(facts), warnings)
