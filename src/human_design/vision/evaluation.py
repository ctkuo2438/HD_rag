"""Offline metrics for BodyGraph extraction predictions.

Inputs are plain JSON-shaped dicts:

- prediction: the ``--json`` output of scripts/extract_bodygraph.py
  (keys: raw_vision, derived_chart_data, validation_result).
- golden: a hand-labeled case::

    {
      "case_id": "test1",
      "evaluation_scope": {
        "include_raw_visual_metrics": true, "include_derived_metrics": true
      },
      "expected_raw_labels": {...same shape as raw Vision JSON...},
      "expected_derived_labels": {"basic_info": {...}, "active_gates": [...], ...},
      "expected_validation_result": {"is_valid": true, "warnings": []}
    }

Scoring conventions:

- Explicit boolean scope flags control all raw extraction metrics and all
  derived-chart metrics independently. Disabled metrics are omitted.
- Derived evaluation requires all 26 valid, non-null source activations,
  even when raw metrics are disabled. Raw-only labels may use JSON null for
  unreadable activations, scored via the existing null-respect metric.
- Validity and warning-code metrics are independent of these scope flags.
- Missing predictions remain failures in applicable metric denominators.
  Only explicit null activations and explicit empty collections can earn
  null-match or empty-set credit. Malformed supplied fields raise ValueError
  even when their metric family is disabled.
- Golden labels get the same value checks as predictions: activations,
  Gates, Channels and Centers must be canonical. Golden basic_info values
  must be null (unlabeled) or a value the interpreter can derive, so a typo
  in a label raises instead of counting as a model miss.
- Gates are compared as ints ("34" == 34) and channels in canonical
  direction ("60-3" == "3-60"), so label formatting cannot silently zero
  a score.
- Warning comparison is by code set only. Golden warnings may be written as
  bare code strings ("MISSING_ACTIVATION") or as objects with a "code"
  field; unknown codes, other shapes, or noncanonical metadata raise
  ValueError instead of silently scoring zero. Severity / affects_validity
  are a deterministic function of the code (models.warning_defaults), so
  matching codes implies matching metadata.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from human_design.vision.constants import (
    ALL_CHANNELS,
    CANONICAL_CENTERS,
    DEFINITION_LABELS,
    DERIVABLE_AUTHORITIES,
    PLANETARY_FIELDS,
    TYPE_LIFE_FIELDS,
)
from human_design.vision.models import ValidationCode, warning_defaults

BASIC_INFO_FIELDS: tuple[str, ...] = (
    "profile",
    "type",
    "authority",
    "definition",
    "strategy",
    "not_self_theme",
    "signature",
)

_REVERSED_TO_CANONICAL = {"-".join(reversed(channel.split("-"))): channel for channel in ALL_CHANNELS}

_KNOWN_WARNING_CODES = frozenset(code.value for code in ValidationCode)

# Values the interpreter can derive for each golden basic_info field except profile.
_BASIC_INFO_VALUES: dict[str, frozenset[str]] = {
    "type": frozenset(TYPE_LIFE_FIELDS),
    "strategy": frozenset(fields[0] for fields in TYPE_LIFE_FIELDS.values()),
    "not_self_theme": frozenset(fields[1] for fields in TYPE_LIFE_FIELDS.values()),
    "signature": frozenset(fields[2] for fields in TYPE_LIFE_FIELDS.values()),
    "definition": frozenset(DEFINITION_LABELS),
    # A perfect extraction of a chart whose Authority the rules cannot derive reads "Needs Review".
    "authority": frozenset({*DERIVABLE_AUTHORITIES, "Needs Review"}),
}
_PROFILE = re.compile(r"[1-6]/[1-6]")


@dataclass(frozen=True)
class EvaluationCaseResult:
    """Metrics for one golden-label case."""

    case_id: str
    metrics: Mapping[str, float]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvaluationSummary:
    """Per-case and aggregate evaluation metrics."""

    per_case: tuple[EvaluationCaseResult, ...]
    aggregate_metrics: Mapping[str, float]
    passed_thresholds: bool


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def validate_evaluation_scope(golden: Mapping[str, object]) -> tuple[bool, bool]:
    """Validate a golden case and return its raw and derived scope flags.

    Shared by the file loader and evaluator. Every supplied label value is
    checked, whether or not its metric family is enabled; whether the values
    match the image remains the label author's duty.
    """
    scope = _require_label_fields(
        golden.get("evaluation_scope"),
        {"include_raw_visual_metrics", "include_derived_metrics"},
        "evaluation_scope",
    )
    for flag in ("include_raw_visual_metrics", "include_derived_metrics"):
        if type(scope[flag]) is not bool:
            raise ValueError(f"evaluation_scope.{flag} must be a bool")
    include_raw = scope["include_raw_visual_metrics"] is True
    include_derived = scope["include_derived_metrics"] is True

    _validate_raw_labels(golden.get("expected_raw_labels"), include_derived=include_derived)
    if "expected_derived_labels" not in golden:
        raise ValueError("expected_derived_labels is required")
    derived = golden["expected_derived_labels"]
    if include_derived:
        _validate_derived_labels(derived)
    elif derived is not None:
        raise ValueError("expected_derived_labels must be null when include_derived_metrics is false")
    _validate_expected_validation(golden.get("expected_validation_result"))
    return include_raw, include_derived


def _validate_raw_labels(value: object, *, include_derived: bool) -> None:
    raw_collections = (*(field for _, field, _ in _VISUAL_SET_SPECS), "uncertain_items")
    raw = _require_label_fields(value, {"personality", "design", *raw_collections}, "expected_raw_labels")
    for column_name in ("personality", "design"):
        column = _require_label_fields(raw[column_name], PLANETARY_FIELDS, f"expected_raw_labels.{column_name}")
        for field_name, activation in column.items():
            if activation is None and not include_derived:
                continue  # raw-only labels mark unreadable activations as null
            if not _valid_activation(activation):
                requirement = (
                    "a valid non-null activation when include_derived_metrics is true"
                    if include_derived
                    else "null or a valid activation"
                )
                raise ValueError(
                    f"expected_raw_labels.{column_name}.{field_name} must be {requirement} "
                    "(a Gate.Line string or gate/line object, gate 1-64, line 1-6)"
                )
    for field in raw_collections:
        if not isinstance(raw[field], list):
            raise ValueError(f"expected_raw_labels.{field} must be a list")
    _validate_sets(raw, _VISUAL_SET_SPECS, "expected_raw_labels")


def _validate_derived_labels(value: object) -> None:
    if not isinstance(value, Mapping):
        raise ValueError("expected_derived_labels must be an object when include_derived_metrics is true")
    derived_collections = tuple(field for _, field, _ in _DERIVED_SET_SPECS)
    _require_label_fields(value, {"basic_info", *derived_collections}, "expected_derived_labels")
    basic_info = _require_label_fields(value["basic_info"], BASIC_INFO_FIELDS, "expected_derived_labels.basic_info")
    for field in derived_collections:
        if not isinstance(value[field], list):
            raise ValueError(f"expected_derived_labels.{field} must be a list")
    _validate_sets(value, _DERIVED_SET_SPECS, "expected_derived_labels")
    for field_name, label in basic_info.items():
        if label is None:
            continue  # unlabeled: not scored
        if field_name == "profile":
            if isinstance(label, str) and _PROFILE.fullmatch(label):
                continue
            requirement = "a Profile such as 4/6 (lines 1-6)"
        else:
            allowed = _BASIC_INFO_VALUES[field_name]
            if isinstance(label, str) and label in allowed:
                continue
            requirement = "one of: " + ", ".join(sorted(allowed))
        raise ValueError(f"expected_derived_labels.basic_info.{field_name} must be null or {requirement}")


def _validate_expected_validation(value: object) -> None:
    expected = _require_label_fields(value, {"is_valid", "warnings"}, "expected_validation_result")
    if type(expected["is_valid"]) is not bool:
        raise ValueError("expected_validation_result.is_valid must be a bool")
    if not isinstance(expected["warnings"], list):
        raise ValueError("expected_validation_result.warnings must be a list")
    try:
        warning_codes(expected["warnings"])
    except ValueError as exc:
        raise ValueError(f"expected_validation_result.{exc}") from exc


def validate_prediction(prediction: Mapping[str, object]) -> None:
    """Check supplied prediction fields without filling omissions or applying scope."""
    if not isinstance(prediction, Mapping):
        raise ValueError("prediction must be an object")
    raw = _prediction_mapping(prediction, "raw_vision", "prediction")
    for column_name in ("personality", "design"):
        column = _prediction_mapping(raw, column_name, "raw_vision")
        for field_name in PLANETARY_FIELDS:
            if field_name not in column or column[field_name] is None:
                continue
            if not _valid_activation(column[field_name]):
                raise ValueError(
                    f"raw_vision.{column_name}.{field_name} must be null or a valid "
                    "Gate.Line string or gate/line object (gate 1-64, line 1-6)"
                )
    _validate_sets(raw, _VISUAL_SET_SPECS, "raw_vision")

    derived = _prediction_mapping(prediction, "derived_chart_data", "prediction")
    _validate_sets(derived, _DERIVED_SET_SPECS, "derived_chart_data")
    basic_info = _prediction_mapping(derived, "basic_info", "derived_chart_data")
    for field_name in BASIC_INFO_FIELDS:
        if field_name in basic_info and not isinstance(basic_info[field_name], str):
            raise ValueError(f"derived_chart_data.basic_info.{field_name} must be a string")

    validation = _prediction_mapping(prediction, "validation_result", "prediction")
    if "is_valid" in validation and type(validation["is_valid"]) is not bool:
        raise ValueError("validation_result.is_valid must be a bool")
    if "warnings" in validation:
        warnings = validation["warnings"]
        if not isinstance(warnings, (list, tuple)):
            raise ValueError("validation_result.warnings must be a list or tuple")
        warning_codes(warnings)


def evaluate_bodygraph_prediction(
    *,
    case_id: str,
    golden: Mapping[str, object],
    prediction: Mapping[str, object],
) -> EvaluationCaseResult:
    """Compare one saved prediction against one golden label mapping."""
    validate_prediction(prediction)
    include_raw, include_derived = validate_evaluation_scope(golden)
    metrics: dict[str, float] = {}
    case_warnings: list[str] = []

    if include_raw:
        expected_raw = _mapping(golden.get("expected_raw_labels"))
        predicted_raw = _prediction_mapping(prediction, "raw_vision", "prediction")
        metrics.update(_activation_metrics(expected_raw, predicted_raw))
        metrics.update(_labeled_set_metrics(expected_raw, predicted_raw, _VISUAL_SET_SPECS))

    if include_derived:
        expected_derived = _mapping(golden.get("expected_derived_labels"))
        predicted_derived = _prediction_mapping(prediction, "derived_chart_data", "prediction")
        if not predicted_derived:
            case_warnings.append("Prediction is missing derived_chart_data.")
        metrics.update(_labeled_set_metrics(expected_derived, predicted_derived, _DERIVED_SET_SPECS))
        metrics.update(_basic_info_metrics(expected_derived, predicted_derived))

    # validate_evaluation_scope requires a bool is_valid and a list of known warning codes.
    expected_validation = _mapping(golden["expected_validation_result"])
    predicted_validation = _prediction_mapping(prediction, "validation_result", "prediction")
    metrics["validation_is_valid_exact_match"] = (
        1.0
        if "is_valid" in predicted_validation and predicted_validation["is_valid"] is expected_validation["is_valid"]
        else 0.0
    )
    if "warnings" not in predicted_validation:
        metrics.update(dict.fromkeys(("warning_code_precision", "warning_code_recall", "warning_code_f1"), 0.0))
    else:
        metrics.update(
            warning_code_metrics(
                _tuple(expected_validation["warnings"]),
                # validate_prediction already requires a list or tuple here.
                _tuple(predicted_validation["warnings"]),
            )
        )

    return EvaluationCaseResult(
        case_id=case_id,
        metrics=metrics,
        warnings=tuple(case_warnings),
    )


def evaluate_bodygraph_predictions(
    *,
    golden_cases: Sequence[Mapping[str, object]],
    predictions: Mapping[str, Mapping[str, object]],
    thresholds: Mapping[str, float] | None = None,
) -> EvaluationSummary:
    """Evaluate saved predictions and macro-average metrics across cases."""
    if not isinstance(predictions, Mapping):
        raise ValueError("predictions must be a case-id mapping")
    for prediction in predictions.values():
        validate_prediction(prediction)
    per_case: list[EvaluationCaseResult] = []
    for golden in golden_cases:
        case_id = _case_id(golden)
        case_result = evaluate_bodygraph_prediction(
            case_id=case_id,
            golden=golden,
            prediction=predictions.get(case_id, {}),
        )
        if case_id not in predictions:
            case_result = EvaluationCaseResult(
                case_id=case_id,
                metrics=case_result.metrics,
                warnings=(*case_result.warnings, "Prediction missing for this case."),
            )
        per_case.append(case_result)

    aggregate_metrics = _aggregate_case_metrics(per_case)
    return EvaluationSummary(
        per_case=tuple(per_case),
        aggregate_metrics=aggregate_metrics,
        passed_thresholds=check_thresholds(aggregate_metrics, thresholds or {}),
    )


def check_thresholds(
    metrics: Mapping[str, float],
    thresholds: Mapping[str, float],
) -> bool:
    """Return true when every configured metric meets its minimum threshold.

    A threshold on a metric name that never appears counts as 0.0 and fails,
    so a typo in a threshold name fails loudly instead of silently passing.
    """
    return all(metrics.get(metric_name, 0.0) >= threshold for metric_name, threshold in thresholds.items())


# ---------------------------------------------------------------------------
# Activation metrics
# ---------------------------------------------------------------------------


def activation_exact_match(expected: object, predicted: object) -> bool:
    """Return true only when gate and line both match."""
    expected_activation = _activation(expected)
    predicted_activation = _activation(predicted)
    return expected_activation is not None and expected_activation == predicted_activation


def activation_match_rate(
    expected_column: Mapping[str, object],
    predicted_column: Mapping[str, object] | None,
) -> float:
    """Return exact activation matches divided by expected activation labels."""
    matches, eligible, _, _ = _activation_counts(expected_column, predicted_column or {})
    return matches / eligible if eligible else 1.0


def _activation_metrics(
    expected_raw: Mapping[str, object],
    predicted_raw: Mapping[str, object],
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    total_matches = total_eligible = total_respected = total_nulls = 0

    for column_name in ("personality", "design"):
        expected_column = _mapping(expected_raw.get(column_name))
        if not expected_column:
            continue
        predicted_column = _prediction_mapping(predicted_raw, column_name, "raw_vision")
        matches, eligible, respected, nulls = _activation_counts(expected_column, predicted_column)
        total_matches += matches
        total_eligible += eligible
        total_respected += respected
        total_nulls += nulls
        if eligible:
            metrics[f"{column_name}_activation_exact_match_rate"] = matches / eligible

    if total_eligible:
        metrics["activation_exact_match_rate"] = total_matches / total_eligible
    if total_nulls:
        # Share of expected-null (unreadable) activations that the prediction
        # also left null. Below 1.0 means the model hallucinated values for
        # fields the golden label says cannot be read from the image.
        metrics["activation_null_respect_rate"] = total_respected / total_nulls
    return metrics


def _activation_counts(
    expected_column: Mapping[str, object],
    predicted_column: Mapping[str, object],
) -> tuple[int, int, int, int]:
    """Return (matches, eligible, nulls_respected, nulls_labeled)."""
    matches = eligible = respected = nulls = 0
    for field_name in PLANETARY_FIELDS:
        if field_name not in expected_column:
            continue  # unlabeled: not scored
        if expected_column[field_name] is None:
            nulls += 1
            if field_name in predicted_column and predicted_column[field_name] is None:
                respected += 1
            continue
        eligible += 1
        if field_name in predicted_column and activation_exact_match(
            expected_column[field_name], predicted_column[field_name]
        ):
            matches += 1
    return matches, eligible, respected, nulls


def _valid_activation(value: object) -> bool:
    activation = _activation(value)
    return activation is not None and 1 <= activation[0] <= 64 and 1 <= activation[1] <= 6


def _activation(value: object) -> tuple[int, int] | None:
    """Coerce '61.4' or {'gate': 61, 'line': 4} to (61, 4); else None."""
    if isinstance(value, str):
        gate, sep, line = value.strip().partition(".")
        if sep and gate.isdecimal() and line.isdecimal():
            return int(gate), int(line)
        return None
    if isinstance(value, Mapping):
        gate = value.get("gate")
        line = value.get("line")
        if (
            isinstance(gate, int)
            and isinstance(line, int)
            and not isinstance(gate, bool)
            and not isinstance(line, bool)
        ):
            return gate, line
    return None


# ---------------------------------------------------------------------------
# Set-valued metrics (gates / channels / centers), with normalization so
# label formatting ("34" vs 34, "60-3" vs "3-60") cannot silently zero scores
# ---------------------------------------------------------------------------


def precision_recall_f1(
    expected_set: Iterable[object],
    predicted_set: Iterable[object],
) -> tuple[float, float, float]:
    """Return set-valued precision, recall, and F1 using project conventions."""
    expected = set(expected_set)
    predicted = set(predicted_set)
    if not expected and not predicted:
        return 1.0, 1.0, 1.0

    true_positive_count = len(expected & predicted)
    precision = true_positive_count / len(predicted) if predicted else 0.0
    recall = true_positive_count / len(expected) if expected else 1.0
    if precision + recall == 0:
        return precision, recall, 0.0
    return precision, recall, 2 * precision * recall / (precision + recall)


def _normalize_gate(value: object) -> object:
    if isinstance(value, str) and value.strip().isdecimal():
        return int(value.strip())
    return value


def _normalize_channel(value: object) -> object:
    if not isinstance(value, str):
        return value
    channel = value.strip()
    return _REVERSED_TO_CANONICAL.get(channel, channel)


def _normalize_center(value: object) -> object:
    return value.strip() if isinstance(value, str) else value


# (metric prefix, field name, normalizer)
_VISUAL_SET_SPECS = (
    ("visually_defined_center", "visually_defined_centers", _normalize_center),
    ("visually_active_gate", "visually_active_gates", _normalize_gate),
    ("visible_channel", "visible_colored_channels", _normalize_channel),
)
_DERIVED_SET_SPECS = (
    ("derived_center", "defined_centers", _normalize_center),
    ("active_gate", "active_gates", _normalize_gate),
    ("active_channel", "active_channels", _normalize_channel),
)


def _validate_sets(source: Mapping[str, object], specs: tuple, label: str) -> None:
    """Require canonical Gates, Channels or Centers in each supplied collection."""
    for _, field_name, normalize in specs:
        if field_name not in source:
            continue
        values = source[field_name]
        if not isinstance(values, (list, tuple, set, frozenset)):
            raise ValueError(f"{label}.{field_name} must be a collection")
        for index, value in enumerate(values):
            normalized = normalize(value)
            if normalize is _normalize_gate:
                valid = isinstance(normalized, int) and not isinstance(normalized, bool) and 1 <= normalized <= 64
                requirement = "an integer gate from 1-64 or its numeric string"
            elif normalize is _normalize_channel:
                valid = isinstance(normalized, str) and normalized in ALL_CHANNELS
                requirement = "a canonical channel or its reversed form"
            else:
                valid = isinstance(normalized, str) and normalized in CANONICAL_CENTERS
                requirement = "a canonical center string"
            if not valid:
                raise ValueError(f"{label}.{field_name}[{index}] must be {requirement}")


def _labeled_set_metrics(
    expected: Mapping[str, object],
    predicted: Mapping[str, object],
    specs: tuple,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for prefix, field_name, normalize in specs:
        expected_values = _collection(expected, field_name)
        if expected_values is None:
            continue  # unlabeled: not scored
        # validate_prediction already requires a collection for each supplied field.
        predicted_values = _collection(predicted, field_name)
        if predicted_values is None:
            precision, recall, f1 = 0.0, 0.0, 0.0
        else:
            precision, recall, f1 = precision_recall_f1(
                (normalize(value) for value in expected_values),
                (normalize(value) for value in predicted_values),
            )
        metrics[f"{prefix}_precision"] = precision
        metrics[f"{prefix}_recall"] = recall
        metrics[f"{prefix}_f1"] = f1
    return metrics


# ---------------------------------------------------------------------------
# Basic info and warnings
# ---------------------------------------------------------------------------


def _basic_info_metrics(
    expected_derived: Mapping[str, object],
    predicted_derived: Mapping[str, object],
) -> dict[str, float]:
    expected_info = _mapping(expected_derived.get("basic_info"))
    if not expected_info:
        return {}
    predicted_info = _prediction_mapping(predicted_derived, "basic_info", "derived_chart_data")

    metrics: dict[str, float] = {}
    scores: list[float] = []
    for field_name in BASIC_INFO_FIELDS:
        expected_value = expected_info.get(field_name)
        if expected_value is None:
            continue  # unlabeled: not scored
        score = float(field_name in predicted_info and predicted_info[field_name] == expected_value)
        metrics[f"{field_name}_exact_match"] = score
        scores.append(score)

    if scores:
        metrics["overall_basic_info_accuracy"] = macro_average(scores)
    return metrics


def warning_code_metrics(
    expected_warnings: Iterable[object],
    predicted_warnings: Iterable[object],
) -> dict[str, float]:
    """Compare warning codes as sets, without requiring message text matches.

    Raises ValueError for entries that are neither a code string nor a
    mapping with a string "code" field, or whose code is not a known
    ValidationCode, or whose metadata contradicts the canonical contract.
    """
    precision, recall, f1 = precision_recall_f1(
        warning_codes(expected_warnings),
        warning_codes(predicted_warnings),
    )
    return {
        "warning_code_precision": precision,
        "warning_code_recall": recall,
        "warning_code_f1": f1,
    }


def warning_codes(warnings: Iterable[object]) -> set[str]:
    """Return known warning codes, rejecting supplied noncanonical metadata.

    Bare codes and omitted metadata use the canonical warning defaults.
    This check is shared by file loaders and warning-code metrics.
    """
    codes: set[str] = set()
    for index, warning in enumerate(warnings):
        code = _warning_code(warning)
        if code is None:
            raise ValueError(f"warnings[{index}] must be a warning code string or a mapping with a string 'code' field")
        if code not in _KNOWN_WARNING_CODES:
            raise ValueError(f"warnings[{index}] has unknown warning code")
        if isinstance(warning, Mapping):
            severity, affects_validity = warning_defaults(ValidationCode(code))
            if warning.get("severity", severity) != severity:
                raise ValueError(f"warnings[{index}].severity must match canonical severity for {code}")
            if warning.get("affects_validity", affects_validity) is not affects_validity:
                raise ValueError(f"warnings[{index}].affects_validity must match canonical value for {code}")
        codes.add(code)
    return codes


def _warning_code(value: object) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        code = value.get("code")
        return code if isinstance(code, str) else None
    return None


# ---------------------------------------------------------------------------
# Aggregation and shared coercion helpers
# ---------------------------------------------------------------------------


def macro_average(values: Iterable[float]) -> float:
    """Return the arithmetic mean of per-case metric values."""
    value_tuple = tuple(values)
    return sum(value_tuple) / len(value_tuple) if value_tuple else 0.0


def _aggregate_case_metrics(
    per_case: Sequence[EvaluationCaseResult],
) -> dict[str, float]:
    """Macro-average each metric over the cases that actually report it.

    Metrics only labeled on a subset of cases are averaged over that subset,
    so their support differs; keep golden labels consistent per metric if you
    want the aggregate to reflect the whole set.
    """
    metric_names = sorted({name for case_result in per_case for name in case_result.metrics})
    return {
        name: macro_average(case_result.metrics[name] for case_result in per_case if name in case_result.metrics)
        for name in metric_names
    }


def _case_id(golden: Mapping[str, object]) -> str:
    value = golden.get("case_id")
    if not isinstance(value, str) or not value:
        raise ValueError("golden case case_id must be a non-empty string")
    return value


def _mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def _prediction_mapping(
    source: Mapping[str, object],
    field_name: str,
    label: str,
) -> Mapping[str, object]:
    if field_name not in source:
        return {}  # No descendant fields were supplied; never synthesize their values.
    value = source[field_name]
    if not isinstance(value, Mapping):
        raise ValueError(f"{label}.{field_name} must be an object")
    return value


def _require_label_fields(
    value: object,
    fields: Iterable[str],
    label: str,
) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    expected = set(fields)
    if set(value) != expected:
        raise ValueError(f"{label} must contain exactly: {', '.join(sorted(expected))}")
    return value


def _tuple(value: object) -> tuple[object, ...]:
    return tuple(value) if isinstance(value, (list, tuple)) else ()


def _collection(
    source: Mapping[str, object],
    field_name: str,
) -> tuple[object, ...] | None:
    value = source.get(field_name)
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(value)
    return None


__all__ = [
    "EvaluationCaseResult",
    "EvaluationSummary",
    "activation_exact_match",
    "activation_match_rate",
    "check_thresholds",
    "evaluate_bodygraph_prediction",
    "evaluate_bodygraph_predictions",
    "macro_average",
    "precision_recall_f1",
    "validate_evaluation_scope",
    "validate_prediction",
    "warning_code_metrics",
    "warning_codes",
]
