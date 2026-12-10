"""Run contract v5: signature, spec parity, validation per stage, publication order and the result shape."""

from io import BytesIO
import inspect
from pathlib import Path

import boto3
from botocore.exceptions import ClientError
from moto import mock_aws
import pytest
from zenml import step
from zenml.client import Client

from dali_mlops import (
    Checkpoint, ExportedModel, JoinOutput, KnowledgeUnit, NotImproved, Replacement, SDKError, TrainingOutput,
    dali_cotl, dali_pipeline,
)
from dali_mlops.bundles import build_bundle
from dali_mlops.cotl import cotl_signature, plan, publish_cotl, selection_of
from dali_mlops.publication import BUCKET, publish
from dali_mlops.spec import COTL_RESERVED_NAMES, RESERVED, RESERVED_NAMES, parse_pipeline_source
from dali_mlops.types import CotlOutcome

ROOT = Path(__file__).parents[1]
NEW = "2d8c4b9a-7e3f-4a0c-9b5d-9f4a6c8e0d32"
BUNDLE_A = "3e9d5cab-8f40-4b1d-8c6e-a05b7d9f1e43"
BUNDLE_B = "4fa06dbc-9051-4c2e-9d7f-b16c8ea02f54"
SOURCE = f"s3://{BUCKET}/0b6a2f7e-5c1d-4e8a-9f3b-7d2e4a6c8b10/checkpoint.joblib"
SOURCE_B = f"s3://{BUCKET}/1c7b3a8f-6d2e-4f9b-8a4c-8e3f5b7d9c21/checkpoint.joblib"
TARGET_URI = f"s3://{BUCKET}/96e968f1-f414-40d0-b4dd-8a37897edf74/checkpoint.joblib"
V5_ORDER = [
    "run_name", "stage", "target_model_uri", "source_model_uris", "bundle_ids", "bundle_uris", "dataset_id", "asset_id",
    "dataspace_model_id", "experiment_name",
]


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("ZENML_CONFIG_PATH", str(tmp_path / "zenml"))
    monkeypatch.setenv("ZENML_ANALYTICS_OPT_IN", "false")
    Client._reset_instance()
    yield
    Client._reset_instance()


def declare(dataset="csv", **kwargs):
    cotl = dali_cotl(name="demo", model_type="demo_type", dataset=dataset, **kwargs)

    @cotl.extract
    def extract(model: Checkpoint):
        return [KnowledgeUnit("tree", 1)]

    return cotl


def make(dataset="csv"):
    cotl = declare(dataset)
    if dataset is None:
        @cotl.join
        def join_nodata(target: Checkpoint, units: list, N_replace: int = 2, label: str = "y"):
            return NotImproved({}, {})
        return join_nodata

    @cotl.join
    def join_data(target: Checkpoint, units: list, df, required_one: int, N_replace: int = 2, label: str = "y"):
        return NotImproved({}, {})
    return join_data


def parameters(pipe):
    return list(inspect.signature(pipe.entrypoint).parameters.values())


def test_signature_lists_the_v5_parameters_then_the_authors():
    params = parameters(make())
    assert [p.name for p in params] == ["run_name", "required_one"] + [n for n in V5_ORDER[1:]] + ["N_replace", "label"]
    by_name = {p.name: p for p in params}
    assert by_name["run_name"].default is inspect.Parameter.empty and by_name["required_one"].default is inspect.Parameter.empty
    assert by_name["stage"].default == "full" and by_name["stage"].annotation is str
    assert by_name["source_model_uris"].annotation == list[str] and by_name["source_model_uris"].default == []
    assert by_name["dataset_id"].annotation == str | None and by_name["dataset_id"].default is None
    assert by_name["dataspace_model_id"].annotation == str | None
    assert by_name["experiment_name"].default == ""


def test_without_a_dataset_there_is_no_dataset_id_or_asset_id():
    names = [p.name for p in parameters(make(None))]
    assert "dataset_id" not in names and "asset_id" not in names and names[-2:] == ["N_replace", "label"]


@pytest.mark.parametrize("dataset", ["csv", None])
def test_signature_matches_the_static_spec(dataset):
    data = "df, " if dataset else ""
    source = f"""
from dali_mlops import dali_cotl
cotl = dali_cotl(name="demo", model_type="demo_type", dataset={dataset!r})

@cotl.extract
def extract(model): ...

@cotl.join
def join(target, units, {data}required_one: int, N_replace: int = 2, label: str = "y"): ...
"""
    spec = parse_pipeline_source(source)["pipelines"][0]
    cotl = dali_cotl(name="demo", model_type="demo_type", dataset=dataset)
    if dataset:
        def join(target, units, df, required_one: int, N_replace: int = 2, label: str = "y"): ...
    else:
        def join(target, units, required_one: int, N_replace: int = 2, label: str = "y"): ...
    signature = cotl_signature(join, dataset is not None)
    assert [p.name for p in signature.parameters.values()] == [p["name"] for p in spec["params"]]
    assert [p.default is inspect.Parameter.empty for p in signature.parameters.values()] == [p["required"] for p in spec["params"]]
    assert [p.default for p in signature.parameters.values() if p.default is not inspect.Parameter.empty] == [
        p["default"] for p in spec["params"] if not p["required"]
    ]
    assert spec["dataset_format"] == dataset and "kind" in spec
    del cotl


def test_the_example_spec_matches_the_pipeline():
    source = (ROOT / "examples" / "cotl_rf.py").read_text()
    spec = parse_pipeline_source(source)["pipelines"][0]
    from examples.cotl_rf import join as imported

    assert spec["kind"] == "cotl" and spec["model_type"] == "rf_regressor" and spec["name"] == "cotl_rf"
    assert spec["function"] == "join" and spec["stages"] == ["join", "extract"] and spec["sdk"] is True
    assert spec["dataset_format"] == "csv" and spec["resumable"] is False
    assert spec["requirements"][0] == "6g-dali-mlops==0.4.1"
    assert [p["name"] for p in spec["params"]] == [p.name for p in parameters(imported)]
    assert [p["required"] for p in spec["params"]] == [p.default is inspect.Parameter.empty for p in parameters(imported)]
    assert [p["name"] for p in spec["params"] if not p["reserved"]] == ["N_replace", "test_size"]
    assert {p["name"]: p["default"] for p in spec["params"] if not p["reserved"]} == {"N_replace": 2, "test_size": 0.2}
    assert imported.name == "cotl_rf" and imported.cotl.model_type == "rf_regressor"


def test_the_pipeline_compiles_for_every_stage():
    pipe = make()
    pipe.prepare(run_name="r", required_one=1)
    pipe._compile()
    pipe.prepare(
        run_name="r", required_one=1, stage="full", target_model_uri=TARGET_URI, source_model_uris=[SOURCE],
        bundle_ids=[BUNDLE_A], dataset_id="d", dataspace_model_id=NEW,
    )
    pipe._compile()


def test_the_module_attribute_is_the_pipeline_named_by_the_spec_function():
    from examples import cotl_rf

    assert cotl_rf.join.name == "cotl_rf" and cotl_rf.join.entrypoint.__name__ == "join"
    assert cotl_rf.join.entrypoint.__module__ == "examples.cotl_rf"


@pytest.mark.parametrize("bad", [
    lambda c: c.join(lambda target: 1),
    lambda c: c.join(lambda target, units, df, *args: 1),
    lambda c: c.join(lambda target, units, df, stage="x": 1),
    lambda c: c.join(lambda target, units, df, **kw: 1),
    lambda c: c.extract(lambda: 1),
    lambda c: c.extract(lambda a, b: 1),
])
def test_invalid_author_functions(bad):
    with pytest.raises(TypeError):
        bad(dali_cotl(model_type="m"))


def test_each_function_is_registered_once():
    cotl = declare()
    with pytest.raises(TypeError, match="already has an extract"):
        cotl.extract(lambda model: 1)
    cotl.join(lambda target, units, df: 1)
    with pytest.raises(TypeError, match="already has a join"):
        cotl.join(lambda target, units, df: 1)


@pytest.mark.parametrize("kwargs", [{"model_type": 1}, {"model_type": "bad type"}, {"model_type": "m", "dataset": "xml"}])
def test_invalid_declarations(kwargs):
    with pytest.raises((TypeError, ValueError)):
        dali_cotl(**kwargs)


def test_extract_returns_the_function_unchanged():
    cotl = dali_cotl(model_type="m")

    def extract(model):
        return 1

    assert cotl.extract(extract) is extract


# ---- the v5 names stay out of the v4 contract ----

def test_v5_names_are_not_reserved_for_training_pipelines():
    assert not COTL_RESERVED_NAMES & {"stage", "bundle_ids", "bundle_uris", "source_model_uris", "target_model_uri"} & RESERVED_NAMES
    assert "stage" not in RESERVED_NAMES and "stage" not in [item["name"] for item in RESERVED]


def test_a_v4_pipeline_may_use_a_v5_name_as_a_hyperparameter():
    @step
    def make_model() -> int:
        return 1

    @dali_pipeline(dataset=None)
    def trainer(stage: int = 3, bundle_ids: str = "x"):
        return TrainingOutput(make_model(), {"mae": 1.0})

    assert [p.name for p in parameters(trainer)] == ["dataspace_model_id", "run_name", "experiment_name", "stage", "bundle_ids"]
    source = "from dali_mlops import dali_pipeline\n@dali_pipeline(dataset=None)\ndef trainer(stage: int = 3): ...\n"
    spec = parse_pipeline_source(source)["pipelines"][0]
    assert [p["name"] for p in spec["params"]] == ["dataspace_model_id", "run_name", "experiment_name", "stage"]
    assert not any(p["reserved"] for p in spec["params"] if p["name"] == "stage")
    assert "kind" not in spec and "model_type" not in spec and "stages" not in spec


def test_the_v4_result_shape_is_unchanged():
    model = ExportedModel.from_bytes(b"m", "model.bin", "application/octet-stream")
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket=BUCKET)
        assert set(publish(s3, model, {"rmse": 1}, NEW, "r")) == {"run_name", "experiment_name", "status", "metrics", "model"}


# ---- what a stage needs ----

def run_plan(**kwargs):
    base = dict(
        stage="full", target_model_uri=TARGET_URI, source_model_uris=[SOURCE], bundle_ids=[BUNDLE_A], bundle_uris=[],
        dataset_id="d", dataspace_model_id=NEW, has_dataset=True,
    )
    return plan(**{**base, **kwargs})


def test_plan_accepts_each_stage():
    assert run_plan() == ([SOURCE], [BUNDLE_A], [])
    assert run_plan(stage="extract", target_model_uri=None, dataset_id=None, dataspace_model_id=None) == ([SOURCE], [BUNDLE_A], [])
    uri = f"s3://{BUCKET}/{BUNDLE_A}/manifest.json"
    assert run_plan(stage="join", source_model_uris=[], bundle_ids=[], bundle_uris=[uri]) == ([], [], [uri])
    assert run_plan(bundle_uris=[uri])[2] == [uri]


@pytest.mark.parametrize(("change", "message"), [
    ({"stage": "train"}, "stage must be one of"),
    ({"target_model_uri": None}, "needs target_model_uri"),
    ({"source_model_uris": []}, "needs source_model_uris"),
    ({"bundle_ids": []}, "one bundle id per source"),
    ({"bundle_ids": ["x"]}, "must be a UUID"),
    ({"source_model_uris": [SOURCE, SOURCE_B], "bundle_ids": [BUNDLE_A, BUNDLE_A]}, "must be different"),
    ({"dataspace_model_id": None}, "trained model version UUID"),
    ({"dataset_id": None}, "needs dataset_id"),
    ({"stage": "join", "bundle_uris": []}, "needs bundle_uris"),
    ({"bundle_uris": ["u", "u"]}, "must be different"),
])
def test_plan_refuses_a_run_the_stage_cannot_do(change, message):
    with pytest.raises(ValueError, match=message):
        run_plan(**change)


def test_extract_needs_neither_target_nor_dataset_nor_model_id():
    run_plan(stage="extract", target_model_uri=None, dataset_id=None, dataspace_model_id=None)
    run_plan(stage="extract", target_model_uri=None, dataset_id=None, dataspace_model_id=None, has_dataset=False)


def test_no_dataset_pipeline_does_not_ask_for_dataset_id():
    run_plan(dataset_id=None, has_dataset=False)


# ---- publication ----

def outcome_for(join, stage="full", bundles=None):
    files = [build_bundle(b, s, "demo_type", [KnowledgeUnit("tree", i) for i in range(4)])[0]
             for b, s in (bundles or [(BUNDLE_A, SOURCE)])]
    return CotlOutcome(stage, files, join, {f.bundle_id: f.unit_count for f in files})


def registered(**kwargs):
    values = dict(
        model=ExportedModel.from_bytes(b"onnx", "model.onnx"), checkpoint=Checkpoint.from_bytes(b"ckpt", "checkpoint.joblib"),
        metrics={"rmse": 5.0, "mae": 4.0, "r2": 0.3}, baseline_metrics={"rmse": 6.0, "mae": 4.5, "r2": 0.2},
        replaced=[Replacement(1, BUNDLE_A, 2, 8.0, 5.0)], unit_count=3,
    )
    return JoinOutput(**{**values, **kwargs})


@pytest.fixture
def lake():
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket=BUCKET)
        yield s3


def keys(s3):
    return sorted(o["Key"] for o in s3.list_objects_v2(Bucket=BUCKET).get("Contents", []))


def test_registered_result_has_the_42_shape(lake):
    result = publish_cotl(lake, outcome_for(registered()), NEW, "run", "exp", BUCKET)
    assert set(result) == {
        "run_name", "experiment_name", "status", "stage", "outcome", "baseline_metrics", "metrics", "bundles", "checkpoint",
        "model", "selection", "provenance",
    }
    assert (result["status"], result["stage"], result["outcome"]) == ("SUCCESS", "full", "registered")
    assert result["baseline_metrics"] == {"model-rmse": 6.0, "model-mae": 4.5, "model-r2": 0.2}
    assert result["metrics"] == {"model-rmse": 5.0, "model-mae": 4.0, "model-r2": 0.3}
    assert result["selection"] == {
        "replaced": [{"index": 1, "from_bundle_id": BUNDLE_A, "unit_index": 2, "target_rmse": 8.0, "donor_rmse": 5.0}],
        "retained": 2,
    }
    assert result["provenance"] == [
        {"index": 0, "origin": "target"},
        {"index": 1, "origin": "bundle", "bundle_id": BUNDLE_A, "unit_index": 2},
        {"index": 2, "origin": "target"},
    ]
    assert set(result["model"]) == set(result["checkpoint"]) == {
        "dataspace_model_id", "filename", "datalake_uri", "datalake_size_bytes", "media_type", "sha256",
    }
    bundle = result["bundles"][0]
    assert set(bundle) == {"bundle_id", "source_model_uri", "unit_count", "units", "manifest"} and bundle["unit_count"] == 4
    assert "dataspace_model_id" not in bundle["units"]
    assert keys(lake) == sorted([
        f"{BUNDLE_A}/manifest.json", f"{BUNDLE_A}/units.joblib", f"{NEW}/checkpoint.joblib", f"{NEW}/model.onnx",
    ])


def test_publication_order_is_bundles_checkpoint_model():
    calls = []

    class Recorder:
        def put_object(self, **kwargs):
            calls.append(kwargs["Key"])
            self.last = kwargs

        def get_object(self, **kwargs):
            body = self.last["Body"]
            return {"Body": BytesIO(body), "ContentLength": len(body)}

    outcome = outcome_for(registered(replaced=[Replacement(0, BUNDLE_A, 0), Replacement(1, BUNDLE_B, 1)]),
                          bundles=[(BUNDLE_A, SOURCE), (BUNDLE_B, SOURCE_B)])
    publish_cotl(Recorder(), outcome, NEW, "run", bucket=BUCKET)
    assert calls == [
        f"{BUNDLE_A}/units.joblib", f"{BUNDLE_A}/manifest.json", f"{BUNDLE_B}/units.joblib", f"{BUNDLE_B}/manifest.json",
        f"{NEW}/checkpoint.joblib", f"{NEW}/model.onnx",
    ]


def test_a_failed_step_leaves_no_later_one_behind(lake):
    class Failing:
        def __getattr__(self, name):
            return getattr(lake, name)

        def put_object(self, **kwargs):
            if kwargs["Key"].endswith("checkpoint.joblib"):
                raise ClientError({"Error": {"Code": "InternalError"}}, "PutObject")
            return lake.put_object(**kwargs)

    with pytest.raises(SDKError, match="upload the checkpoint"):
        publish_cotl(Failing(), outcome_for(registered()), NEW, "run", bucket=BUCKET)
    assert keys(lake) == [f"{BUNDLE_A}/manifest.json", f"{BUNDLE_A}/units.joblib"]


def test_not_improved_publishes_bundles_and_no_model(lake):
    result = publish_cotl(
        lake, outcome_for(NotImproved({"rmse": 5.0}, {"rmse": 5.5})), NEW, "run", bucket=BUCKET,
    )
    assert result["outcome"] == "not_improved"
    assert result["baseline_metrics"] == {"model-rmse": 5.0} and result["metrics"] == {"model-rmse": 5.5}
    assert not {"model", "checkpoint", "selection", "provenance"} & set(result) and len(result["bundles"]) == 1
    assert keys(lake) == [f"{BUNDLE_A}/manifest.json", f"{BUNDLE_A}/units.joblib"]
    # no model id is needed when nothing is registered
    publish_cotl(lake, outcome_for(NotImproved({}, {})), None, "run", bucket=BUCKET)


def test_extract_stage_publishes_only_bundles(lake):
    outcome = CotlOutcome("extract", outcome_for(None).bundles, None, {})
    result = publish_cotl(lake, outcome, None, "run", bucket=BUCKET)
    assert set(result) == {"run_name", "experiment_name", "status", "stage", "outcome", "bundles"} and result["outcome"] == "extracted"


def test_join_with_reused_bundles_has_no_bundles_key(lake):
    outcome = CotlOutcome("join", [], registered(), {BUNDLE_A: 4})
    result = publish_cotl(lake, outcome, NEW, "run", bucket=BUCKET)
    assert "bundles" not in result and keys(lake) == [f"{NEW}/checkpoint.joblib", f"{NEW}/model.onnx"]


def test_a_retry_with_the_same_bytes_succeeds_and_other_bytes_conflict(lake):
    outcome = outcome_for(registered())
    first = publish_cotl(lake, outcome, NEW, "run", bucket=BUCKET)
    assert publish_cotl(lake, outcome, NEW, "run", bucket=BUCKET) == first
    other = outcome_for(registered(model=ExportedModel.from_bytes(b"other", "model.onnx")))
    with pytest.raises(SDKError, match="conflict"):
        publish_cotl(lake, other, NEW, "run", bucket=BUCKET)


@pytest.mark.parametrize("change", [
    {"checkpoint": Checkpoint.from_bytes(b"c", "model.joblib")},
    {"unit_count": 0}, {"unit_count": 1},
    {"replaced": [Replacement(1, BUNDLE_B, 0)]}, {"replaced": [Replacement(1, BUNDLE_A, 4)]},
    {"replaced": [Replacement(1, BUNDLE_A, 0), Replacement(1, BUNDLE_A, 1)]}, {"replaced": [Replacement(-1, BUNDLE_A, 0)]},
    {"replaced": ["x"]}, {"metrics": {"rmse": float("nan")}}, {"model": b"x"},
])
def test_invalid_join_output_publishes_nothing(lake, change):
    with pytest.raises((ValueError, TypeError)):
        publish_cotl(lake, outcome_for(registered(**change)), NEW, "run", bucket=BUCKET)
    assert keys(lake) == []


def test_selection_derives_from_the_replacements():
    selection, provenance = selection_of(registered(replaced=[], unit_count=2), {})
    assert selection == {"replaced": [], "retained": 2} and [p["origin"] for p in provenance] == ["target", "target"]
