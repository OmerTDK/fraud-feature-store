"""Tests for the typed feature registry."""

from datetime import timedelta

import pytest
from pydantic import ValidationError

from fraud_feature_store.features import (
    FEATURE_REGISTRY,
    WINDOW_PREDICATE_PLACEHOLDER,
    FeatureDefinition,
)


def build_definition(**overrides: object) -> FeatureDefinition:
    parameters: dict[str, object] = {
        "name": "txn_count_1h",
        "window": timedelta(hours=1),
        "dtype": "BIGINT",
        "aggregation_sql": "count(events.transaction_id) FILTER (WHERE {in_window})",
        "as_of_semantics": (
            "Number of transactions the account originated with event_time in "
            "(as_of - 1 hour, as_of], using only events knowable at as_of."
        ),
    }
    parameters.update(overrides)
    return FeatureDefinition(**parameters)


class TestInjectionGuard:
    """Aggregation SQL containing subquery keywords must be rejected at definition time."""

    @pytest.mark.parametrize(
        "bad_sql",
        [
            "(SELECT count(*) FROM events WHERE {in_window})",
            "count(events.transaction_id) FILTER (WHERE {in_window} AND amount > (select 0))",
            "count(events.transaction_id) FILTER (WHERE {in_window}) from dual",
            "count(events.t) FILTER (WHERE {in_window}) union all select 0",
            "JOIN subq ON true",
        ],
    )
    def test_rejects_aggregation_sql_with_subquery_keywords(self, bad_sql: str) -> None:
        """A subquery keyword in aggregation_sql bypasses the visibility JOIN."""
        with pytest.raises(ValidationError, match="subquery"):
            build_definition(aggregation_sql=bad_sql, window=timedelta(hours=1))

    def test_accepts_legitimate_count_distinct_expression(self) -> None:
        """count(DISTINCT ...) is a plain aggregate expression, not a subquery."""
        definition = build_definition(
            name="distinct_targets",
            aggregation_sql=(
                "count(DISTINCT events.destination_account_id) FILTER (WHERE {in_window})"
            ),
        )
        assert definition.name == "distinct_targets"

    def test_kill_verify_guard_catches_select_keyword(self) -> None:
        """Confirm the guard raises for an expression containing SELECT (case-insensitive)."""
        with pytest.raises(ValidationError, match="subquery"):
            build_definition(
                name="bad_feature",
                aggregation_sql="(select max(events.amount) from events where {in_window})",
                window=timedelta(hours=1),
            )

    def test_all_existing_registry_features_pass_guard(self) -> None:
        """The guard must not reject any feature already in the registry."""
        # Construction of FEATURE_REGISTRY at module import already ran the validator;
        # this test makes the non-regression contract explicit.
        for feature in FEATURE_REGISTRY:
            assert feature.name  # validator ran without raising


def test_accepts_a_complete_windowed_definition() -> None:
    definition = build_definition()

    assert definition.name == "txn_count_1h"
    assert definition.window == timedelta(hours=1)
    assert definition.dtype == "BIGINT"


def test_accepts_a_windowless_definition() -> None:
    definition = build_definition(
        name="seconds_since_last_transaction",
        window=None,
        dtype="DOUBLE",
        aggregation_sql="date_diff('microsecond', max(events.event_time), {as_of})",
    )

    assert definition.window is None


@pytest.mark.parametrize("bad_window", [timedelta(0), timedelta(seconds=-1)])
def test_rejects_non_positive_window(bad_window: timedelta) -> None:
    with pytest.raises(ValidationError, match="window must be positive"):
        build_definition(window=bad_window)


@pytest.mark.parametrize(
    "fractional_window", [timedelta(milliseconds=500), timedelta(seconds=1, microseconds=1)]
)
def test_rejects_window_with_sub_second_precision(fractional_window: timedelta) -> None:
    with pytest.raises(ValidationError, match="whole number of seconds"):
        build_definition(window=fractional_window)


def test_rejects_windowed_definition_without_window_placeholder() -> None:
    with pytest.raises(ValidationError, match=r"must reference \{in_window\}"):
        build_definition(aggregation_sql="count(events.transaction_id)")


def test_rejects_windowless_definition_with_window_placeholder() -> None:
    with pytest.raises(ValidationError, match=r"must not reference \{in_window\}"):
        build_definition(window=None)


def test_rejects_unknown_dtype() -> None:
    with pytest.raises(ValidationError, match="dtype"):
        build_definition(dtype="VARCHAR")


@pytest.mark.parametrize("bad_name", ["", "TxnCount", "1h_count", "txn count"])
def test_rejects_non_snake_case_name(bad_name: str) -> None:
    with pytest.raises(ValidationError):
        build_definition(name=bad_name)


def test_definition_is_immutable() -> None:
    definition = build_definition()

    with pytest.raises(ValidationError):
        definition.name = "renamed"  # type: ignore[misc]


def test_registry_names_are_unique() -> None:
    names = [feature.name for feature in FEATURE_REGISTRY]

    assert len(names) == len(set(names))


def test_registry_semantics_state_the_as_of_contract() -> None:
    for feature in FEATURE_REGISTRY:
        assert "as_of" in feature.as_of_semantics, feature.name
        assert "knowable" in feature.as_of_semantics, feature.name


def test_registry_contains_transaction_count_features() -> None:
    windows_by_name = {feature.name: feature.window for feature in FEATURE_REGISTRY}

    assert windows_by_name["txn_count_1h"] == timedelta(hours=1)
    assert windows_by_name["txn_count_24h"] == timedelta(hours=24)
    assert windows_by_name["txn_count_7d"] == timedelta(days=7)


def test_windowed_registry_features_reference_the_window_placeholder() -> None:
    for feature in FEATURE_REGISTRY:
        if feature.window is not None:
            assert WINDOW_PREDICATE_PLACEHOLDER in feature.aggregation_sql, feature.name


def test_registry_pins_the_full_feature_set() -> None:
    names = [feature.name for feature in FEATURE_REGISTRY]

    assert names == [
        "txn_count_1h",
        "txn_count_24h",
        "txn_count_7d",
        "total_amount_1h",
        "total_amount_24h",
        "total_amount_7d",
        "cash_out_share_24h",
        "seconds_since_last_transaction",
        "balance_volatility_24h",
        "distinct_destinations_24h",
        "is_first_transaction",
    ]
