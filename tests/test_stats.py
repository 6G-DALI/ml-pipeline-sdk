import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from dali_mlops import feature_schema_hash, schema_hash_of, training_stats
from dali_mlops.publication import BUCKET, publish
from dali_mlops.stats import validate_stats
from dali_mlops import ExportedModel

VERSION = "2fe3980d-eac4-4f38-a0a6-8d4baa44c508"


def icom_hash(frame, definition):
    """ICOM's extract_feature_schema_hash (steps/data_steps.py), step wrapper removed."""
    schema = {col: str(frame[col].dtype) for col in frame.columns}
    return hashlib.sha256(json.dumps({"feature_definition": definition, "columns": schema}).encode()).hexdigest()


def frame():
    return pd.DataFrame({"lag1": [1.0, 2.0, 4.0, 8.0], "n": np.array([1, 2, 3, 5], dtype="int64")})


def test_the_schema_hash_is_icoms():
    data = frame()
    assert schema_hash_of(data, "past_cpu_v2") == icom_hash(data, "past_cpu_v2")
    assert feature_schema_hash(["lag1", "n"], ["float64", "int64"], "past_cpu_v2") == icom_hash(data, "past_cpu_v2")
    assert feature_schema_hash(["lag1", "n"], {"n": "int64", "lag1": "float64"}, "past_cpu_v2") == icom_hash(data, "past_cpu_v2")
    # pinned: a change here breaks the comparison with every model trained before it
    assert schema_hash_of(data, "past_cpu_v2") == "f4f83e3860175619675c34c515b5977755a024085696eabb353a91337fbcc82a"


def test_the_hash_depends_on_definition_names_dtypes_and_order():
    base = feature_schema_hash(["a", "b"], ["float32", "float32"], "d1")
    assert base != feature_schema_hash(["a", "b"], ["float32", "float32"], "d2")
    assert base != feature_schema_hash(["b", "a"], ["float32", "float32"], "d1")
    assert base != feature_schema_hash(["a", "b"], ["float32", "float64"], "d1")
    assert base == feature_schema_hash(("a", "b"), ("float32", "float32"), "d1")


@pytest.mark.parametrize("args", [
    ([], [], "d"), (["a", "a"], ["f", "f"], "d"), (["a"], ["f", "f"], "d"), (["a"], ["f"], ""),
])
def test_invalid_schema(args):
    with pytest.raises(ValueError):
        feature_schema_hash(*args)


def test_training_stats_follow_pandas_semantics_and_the_43_shape():
    data = frame()
    stats = training_stats(
        data, schema_hash_of(data, "d"), target="y", hyperparameters={"n_estimators": 5, "max_depth": 3},
        validation_split={"test_size": 0.2, "random_state": 42},
    )
    assert list(stats) == [
        "feature_schema_hash", "feature_names", "target", "hyperparameters", "feature_mean", "feature_std",
        "validation_split",
    ]
    assert stats["feature_mean"] == data.mean().to_dict()
    assert stats["feature_std"] == data.std().to_dict()  # ddof=1 like ICOM's X_train.std()
    assert stats["feature_names"] == ["lag1", "n"]
    json.dumps(stats, allow_nan=False)


def test_training_stats_of_an_array_need_names():
    array = np.arange(12, dtype=np.float32).reshape(6, 2)
    with pytest.raises(ValueError, match="feature_names"):
        training_stats(array, "h", target="y", hyperparameters={}, validation_split={})
    stats = training_stats(
        array, "h", target="y", hyperparameters={}, validation_split={}, feature_names=["a", "b"],
    )
    assert stats["feature_mean"] == {"a": 5.0, "b": 6.0}


def test_validation_rejects_non_finite_and_incomplete_stats():
    good = training_stats(frame(), "h", target="y", hyperparameters={}, validation_split={})
    with pytest.raises(TypeError):
        validate_stats([])
    with pytest.raises(ValueError, match="lack"):
        validate_stats({k: v for k, v in good.items() if k != "target"})
    with pytest.raises(ValueError, match="finite"):
        validate_stats({**good, "feature_std": {"lag1": float("nan"), "n": 1.0}})
    with pytest.raises(ValueError, match="at least two rows"):
        training_stats(frame().iloc[:1], "h", target="y", hyperparameters={}, validation_split={})


def test_publish_adds_training_stats_only_when_given():
    import boto3
    from moto import mock_aws

    model = ExportedModel.from_bytes(b"m", "model.bin", "application/octet-stream")
    stats = training_stats(frame(), "h", target="y", hyperparameters={"n_estimators": 2}, validation_split={})
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket=BUCKET)
        assert "training_stats" not in publish(s3, model, {}, VERSION, "r")
        assert publish(s3, model, {}, VERSION, "r", stats=stats)["training_stats"] == stats
        with pytest.raises(ValueError):
            publish(s3, model, {}, VERSION, "r", stats={"x": 1})
