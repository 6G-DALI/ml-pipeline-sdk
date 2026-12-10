"""CoTL end to end on the telemetry fixture with an in-memory Data Lake (moto)."""

from hashlib import sha256
from io import BytesIO
import json

import joblib
import numpy as np
import onnx
import pytest

from dali_mlops.publication import BUCKET
from examples.cotl_rf import join as cotl_rf_pipeline
from examples.random_forest import random_forest_pipeline
from test_example import FIXTURE as PAYLOAD_FILE, VERSION, offline_zenml  # noqa: F401

TARGET = VERSION
DONOR_A = "0b6a2f7e-5c1d-4e8a-9f3b-7d2e4a6c8b10"
DONOR_B = "1c7b3a8f-6d2e-4f9b-8a4c-8e3f5b7d9c21"
NEW = "2d8c4b9a-7e3f-4a0c-9b5d-9f4a6c8e0d32"
BUNDLE_A = "3e9d5cab-8f40-4b1d-8c6e-a05b7d9f1e43"
BUNDLE_B = "4fa06dbc-9051-4c2e-9d7f-b16c8ea02f54"


def checkpoint_uri(version):
    return f"s3://{BUCKET}/{version}/checkpoint.joblib"


def train(version, **params):
    run = random_forest_pipeline(dataset_id="telemetry", dataspace_model_id=version, run_name=f"train-{version[:4]}", **params)
    return run.steps["save_model"].output.load()


TRAINED = {}


@pytest.fixture
def forests(offline_zenml):
    """A weak target and two stronger donors trained by the example pipeline, so the checkpoints are real.

    Training is slow: it runs once and later tests restore the same objects into their own Data Lake.
    """
    plan = {
        "target": (TARGET, dict(n_estimators=6, extra_trees=1, max_depth=1, random_state=3)),
        "a": (DONOR_A, dict(n_estimators=12, extra_trees=1, max_depth=8, random_state=1)),
        "b": (DONOR_B, dict(n_estimators=12, extra_trees=1, max_depth=8, random_state=2)),
    }
    if not TRAINED:
        for name, (version, params) in plan.items():
            result = train(version, **params)
            TRAINED[name] = (result, {
                file: offline_zenml.get_object(Bucket=BUCKET, Key=f"{version}/{file}")["Body"].read()
                for file in ("checkpoint.joblib", "model.onnx")
            })
    else:
        for name, (version, _) in plan.items():
            for file, data in TRAINED[name][1].items():
                offline_zenml.put_object(
                    Bucket=BUCKET, Key=f"{version}/{file}", Body=data, Metadata={"sha256": sha256(data).hexdigest()},
                )
    return {name: result for name, (result, _) in TRAINED.items()}


def cotl(**kwargs):
    kwargs.setdefault("run_name", "cotl-test")
    return cotl_rf_pipeline(**kwargs).steps["save_cotl_result"].output.load()


def keys(s3, prefix=""):
    return sorted(o["Key"] for o in s3.list_objects_v2(Bucket=BUCKET, Prefix=prefix).get("Contents", []))


def stored_forest(s3, version):
    return joblib.load(BytesIO(s3.get_object(Bucket=BUCKET, Key=f"{version}/checkpoint.joblib")["Body"].read()))


def test_extract_publishes_one_bundle_per_donor(forests, offline_zenml):
    result = cotl(
        stage="extract", source_model_uris=[checkpoint_uri(DONOR_A), checkpoint_uri(DONOR_B)],
        bundle_ids=[BUNDLE_A, BUNDLE_B],
    )
    assert set(result) == {"run_name", "experiment_name", "status", "stage", "outcome", "bundles"}
    assert (result["stage"], result["outcome"], result["status"]) == ("extract", "extracted", "SUCCESS")
    assert [b["bundle_id"] for b in result["bundles"]] == [BUNDLE_A, BUNDLE_B]
    first = result["bundles"][0]
    assert first["source_model_uri"] == checkpoint_uri(DONOR_A) and first["unit_count"] == 12
    assert set(first["units"]) == set(first["manifest"]) == {"filename", "datalake_uri", "datalake_size_bytes", "media_type", "sha256"}
    assert first["units"]["datalake_uri"] == f"s3://{BUCKET}/{BUNDLE_A}/units.joblib"
    assert first["manifest"]["media_type"] == "application/json"
    assert keys(offline_zenml, BUNDLE_A) == [f"{BUNDLE_A}/manifest.json", f"{BUNDLE_A}/units.joblib"]
    manifest_bytes = offline_zenml.get_object(Bucket=BUCKET, Key=f"{BUNDLE_A}/manifest.json")["Body"].read()
    assert first["manifest"]["sha256"] == sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)
    assert list(manifest) == [
        "format_version", "model_type", "bundle_id", "source_model_uri", "feature_schema_hash", "feature_names", "units",
    ]
    assert manifest["model_type"] == "rf_regressor" and manifest["bundle_id"] == BUNDLE_A
    assert manifest["feature_names"] == ["cpu_percent", "memory_used_mib", "pids"]
    assert manifest["feature_schema_hash"] == forests["a"]["training_stats"]["feature_schema_hash"]
    assert len(manifest["units"]) == 12
    assert set(manifest["units"][0]) == {"index", "kind", "max_depth", "node_count"} and manifest["units"][0]["kind"] == "tree"
    units = joblib.load(BytesIO(offline_zenml.get_object(Bucket=BUCKET, Key=f"{BUNDLE_A}/units.joblib")["Body"].read()))
    assert len(units) == 12
    assert keys(offline_zenml, NEW) == []


def test_full_run_registers_a_better_model(forests, offline_zenml):
    result = cotl(
        stage="full", target_model_uri=checkpoint_uri(TARGET), source_model_uris=[checkpoint_uri(DONOR_A), checkpoint_uri(DONOR_B)],
        bundle_ids=[BUNDLE_A, BUNDLE_B], dataset_id="telemetry", dataspace_model_id=NEW, N_replace=3,
    )
    assert result["outcome"] == "registered" and result["stage"] == "full"
    assert set(result) == {
        "run_name", "experiment_name", "status", "stage", "outcome", "baseline_metrics", "metrics", "model",
        "checkpoint", "bundles", "selection", "provenance",
    }
    assert result["baseline_metrics"]["model-rmse"] == pytest.approx(forests["target"]["metrics"]["model-rmse"])
    assert result["metrics"]["model-rmse"] < result["baseline_metrics"]["model-rmse"]
    assert result["model"]["datalake_uri"] == f"s3://{BUCKET}/{NEW}/model.onnx"
    assert result["checkpoint"]["datalake_uri"] == checkpoint_uri(NEW)
    selection = result["selection"]
    assert len(selection["replaced"]) == 3 and selection["retained"] == 3
    assert {"index", "from_bundle_id", "unit_index", "target_rmse", "donor_rmse"} == set(selection["replaced"][0])
    assert all(r["donor_rmse"] <= r["target_rmse"] for r in selection["replaced"])
    assert len(result["provenance"]) == 6
    origins = {p["index"]: p for p in result["provenance"]}
    for entry in selection["replaced"]:
        assert origins[entry["index"]] == {
            "index": entry["index"], "origin": "bundle", "bundle_id": entry["from_bundle_id"], "unit_index": entry["unit_index"],
        }
    assert [p["origin"] for p in result["provenance"]].count("target") == 3
    assert sorted(keys(offline_zenml)) == sorted([
        f"{TARGET}/checkpoint.joblib", f"{TARGET}/model.onnx", f"{DONOR_A}/checkpoint.joblib", f"{DONOR_A}/model.onnx",
        f"{DONOR_B}/checkpoint.joblib", f"{DONOR_B}/model.onnx", f"{NEW}/checkpoint.joblib", f"{NEW}/model.onnx",
        f"{BUNDLE_A}/manifest.json", f"{BUNDLE_A}/units.joblib", f"{BUNDLE_B}/manifest.json", f"{BUNDLE_B}/units.joblib",
    ])
    merged, original = stored_forest(offline_zenml, NEW), stored_forest(offline_zenml, TARGET)
    assert len(merged.estimators_) == len(original.estimators_) == 6
    changed = {e["index"] for e in selection["replaced"]}
    for index, (new, old) in enumerate(zip(merged.estimators_, original.estimators_)):
        if index not in changed:
            assert new.tree_.node_count == old.tree_.node_count and new.get_depth() == old.get_depth() == 1
        else:
            assert new.get_depth() > 1
    graph = onnx.load_model_from_string(offline_zenml.get_object(Bucket=BUCKET, Key=f"{NEW}/model.onnx")["Body"].read())
    onnx.checker.check_model(graph)
    assert graph.graph.input[0].name == "telemetry"


def test_join_reuses_stored_bundles(forests, offline_zenml):
    extracted = cotl(stage="extract", source_model_uris=[checkpoint_uri(DONOR_A)], bundle_ids=[BUNDLE_A])
    reuse = [extracted["bundles"][0]["manifest"]["datalake_uri"]]
    result = cotl(
        stage="join", target_model_uri=checkpoint_uri(TARGET), bundle_uris=reuse, dataset_id="telemetry",
        dataspace_model_id=NEW, N_replace=2,
    )
    assert result["outcome"] == "registered" and result["stage"] == "join"
    assert "bundles" not in result
    assert {r["from_bundle_id"] for r in result["selection"]["replaced"]} == {BUNDLE_A}
    assert result["selection"]["retained"] == 4


def test_a_run_that_cannot_improve_publishes_no_model(forests, offline_zenml):
    # the strong forest as target, the weak one as the only donor: replacing trees makes it worse
    result = cotl(
        stage="full", target_model_uri=checkpoint_uri(DONOR_A), source_model_uris=[checkpoint_uri(TARGET)],
        bundle_ids=[BUNDLE_A], dataset_id="telemetry", dataspace_model_id=NEW,
    )
    assert result["outcome"] == "not_improved" and result["stage"] == "full"
    assert set(result) == {"run_name", "experiment_name", "status", "stage", "outcome", "baseline_metrics", "metrics", "bundles"}
    assert result["metrics"]["model-rmse"] >= result["baseline_metrics"]["model-rmse"]
    assert keys(offline_zenml, NEW) == []
    assert keys(offline_zenml, BUNDLE_A) == [f"{BUNDLE_A}/manifest.json", f"{BUNDLE_A}/units.joblib"]


def test_a_tampered_checkpoint_stops_the_run_before_any_upload(forests, offline_zenml):
    before = keys(offline_zenml)
    offline_zenml.put_object(
        Bucket=BUCKET, Key=f"{DONOR_B}/checkpoint.joblib", Body=b"other bytes", Metadata={"sha256": "0" * 64},
    )
    with pytest.raises(Exception):
        cotl(stage="extract", source_model_uris=[checkpoint_uri(DONOR_A), checkpoint_uri(DONOR_B)], bundle_ids=[BUNDLE_A, BUNDLE_B])
    assert [k for k in keys(offline_zenml) if k not in before] == []
    assert keys(offline_zenml, BUNDLE_A) == []


def test_the_validation_split_equals_the_training_pipelines(offline_zenml):
    """R2: cotl_rf repeats the preprocessing of random_forest.py, so they must not drift apart."""
    import pandas as pd

    from examples.cotl_rf import split
    from examples.random_forest import preprocess

    frame = pd.read_csv(PAYLOAD_FILE)
    for test_size in (0.2, 0.4):
        for ours, theirs in zip(split(frame, test_size), preprocess.entrypoint(frame, test_size)):
            np.testing.assert_array_equal(ours, theirs)


def test_a_wrong_uri_or_a_missing_donor_stops_the_run(forests, offline_zenml):
    before = keys(offline_zenml)
    for uri in (f"s3://{BUCKET}/{DONOR_A}/other.joblib", f"s3://elsewhere/{DONOR_A}/checkpoint.joblib", "http://x/y"):
        with pytest.raises(Exception):
            cotl(stage="extract", source_model_uris=[uri], bundle_ids=[BUNDLE_A])
    assert keys(offline_zenml) == before


def test_a_target_trained_on_other_features_is_refused(forests, offline_zenml):
    from sklearn.ensemble import RandomForestRegressor

    from dali_mlops import dump_joblib

    wrong = dump_joblib(RandomForestRegressor(n_estimators=2).fit(np.random.rand(10, 2), np.random.rand(10)))
    offline_zenml.put_object(
        Bucket=BUCKET, Key=f"{DONOR_B}/checkpoint.joblib", Body=wrong.data, Metadata={"sha256": sha256(wrong.data).hexdigest()},
    )
    before = keys(offline_zenml)
    with pytest.raises(Exception):
        cotl(stage="extract", source_model_uris=[checkpoint_uri(DONOR_B)], bundle_ids=[BUNDLE_B])
    assert keys(offline_zenml) == before
