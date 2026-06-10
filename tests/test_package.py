"""The package root exposes the public API of every shipped phase."""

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
        "AsOfAxis",
        "FeatureDefinition",
        "FeatureRequest",
        "FEATURE_REGISTRY",
        "compute_features_as_of",
        "build_training_set",
        "build_leaky_training_set",
    ]:
        assert hasattr(fraud_feature_store, public_name)
        assert public_name in fraud_feature_store.__all__
