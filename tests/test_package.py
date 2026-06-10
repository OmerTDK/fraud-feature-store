"""The package root exposes the Phase 1 public API."""

import fraud_feature_store


def test_package_exports_public_api() -> None:
    for public_name in [
        "TransactionEvent",
        "TransactionType",
        "FraudLabel",
        "GeneratorConfig",
        "GeneratedStream",
        "generate_stream",
        "write_stream_to_landing",
    ]:
        assert hasattr(fraud_feature_store, public_name)
        assert public_name in fraud_feature_store.__all__
