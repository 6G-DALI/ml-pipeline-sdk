from hashlib import sha256
import json

import boto3
from moto import mock_aws
import pytest

from dali_mlops import BundleUnits, ExtractOutput, KnowledgeUnit, SDKError
from dali_mlops import bundles
from dali_mlops.bundles import build_bundle, load_bundle, read_bundle
from dali_mlops.publication import BUCKET

BUNDLE = "3e9d5cab-8f40-4b1d-8c6e-a05b7d9f1e43"
SOURCE = f"s3://{BUCKET}/0b6a2f7e-5c1d-4e8a-9f3b-7d2e4a6c8b10/checkpoint.joblib"
MANIFEST_URI = f"s3://{BUCKET}/{BUNDLE}/manifest.json"


def units(count=3):
    return [KnowledgeUnit("tree", {"leaf": index}, {"max_depth": index + 1, "node_count": 2 * index + 1}) for index in range(count)]


@pytest.fixture
def lake():
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket=BUCKET)
        yield s3


def put(s3, key, data, digest=None):
    s3.put_object(Bucket=BUCKET, Key=key, Body=data, Metadata={"sha256": digest or sha256(data).hexdigest()})


def stored(s3, result=None):
    files, loaded = build_bundle(BUNDLE, SOURCE, "rf_regressor", result or ExtractOutput(units(), ("a", "b"), "h" * 64))
    put(s3, f"{BUNDLE}/units.joblib", files.units.data)
    put(s3, f"{BUNDLE}/manifest.json", files.manifest.data)
    return files, loaded


def test_build_follows_the_manifest_contract():
    files, loaded = build_bundle(BUNDLE, SOURCE, "rf_regressor", ExtractOutput(units(), ("a", "b"), "h" * 64))
    manifest = json.loads(files.manifest.data)
    assert manifest == {
        "format_version": 1, "model_type": "rf_regressor", "bundle_id": BUNDLE, "source_model_uri": SOURCE,
        "feature_schema_hash": "h" * 64, "feature_names": ["a", "b"],
        "units": [{"index": i, "kind": "tree", "max_depth": i + 1, "node_count": 2 * i + 1} for i in range(3)],
    }
    assert list(manifest) == ["format_version", "model_type", "bundle_id", "source_model_uri", "feature_schema_hash", "feature_names", "units"]
    assert (files.units.filename, files.manifest.filename, files.manifest.media_type) == ("units.joblib", "manifest.json", "application/json")
    assert files.unit_count == 3 and len(loaded) == 3 and loaded.feature_names == ["a", "b"]
    # a retry publishes the same bytes, or the conditional put would conflict
    again, _ = build_bundle(BUNDLE, SOURCE, "rf_regressor", ExtractOutput(units(), ("a", "b"), "h" * 64))
    assert (again.manifest.data, again.units.data) == (files.manifest.data, files.units.data)


def test_a_plain_list_records_no_features():
    files, _ = build_bundle(BUNDLE, SOURCE, "rf_regressor", units(1))
    manifest = json.loads(files.manifest.data)
    assert manifest["feature_names"] == [] and manifest["feature_schema_hash"] is None


@pytest.mark.parametrize("result", [[], "x", [1], ExtractOutput([])])
def test_extract_must_return_units(result):
    with pytest.raises(TypeError):
        build_bundle(BUNDLE, SOURCE, "rf_regressor", result)


def test_unit_and_meta_validation():
    with pytest.raises(ValueError):
        KnowledgeUnit("tree", 1, {"index": 1})
    with pytest.raises(ValueError):
        KnowledgeUnit("not a kind!", 1)
    with pytest.raises(ValueError, match="plain JSON"):
        build_bundle(BUNDLE, SOURCE, "rf_regressor", [KnowledgeUnit("tree", 1, {"x": float("nan")})])
    with pytest.raises(ValueError, match="UUID"):
        build_bundle("not-a-uuid", SOURCE, "rf_regressor", units())


def test_unserializable_units_and_the_size_cap(monkeypatch):
    with pytest.raises(SDKError, match="could not be serialized"):
        build_bundle(BUNDLE, SOURCE, "rf_regressor", [KnowledgeUnit("tree", lambda: 1)])
    monkeypatch.setattr(bundles, "MAX_BUNDLE_BYTES", 10)
    with pytest.raises(SDKError, match="above the limit"):
        build_bundle(BUNDLE, SOURCE, "rf_regressor", units())


def test_warning_above_100_mib(monkeypatch, caplog):
    monkeypatch.setattr(bundles, "WARN_BUNDLE_BYTES", 10)
    with caplog.at_level("WARNING"):
        build_bundle(BUNDLE, SOURCE, "rf_regressor", units())
    assert "Large bundles" in caplog.text


def test_load_roundtrip(lake):
    _, built = stored(lake)
    loaded = load_bundle(MANIFEST_URI, "rf_regressor", lake)
    assert isinstance(loaded, BundleUnits) and loaded.bundle_id == BUNDLE and loaded.source_model_uri == SOURCE
    assert [u.data for u in loaded.units] == [u.data for u in built.units]
    assert loaded.units[2].meta == {"max_depth": 3, "node_count": 5} and loaded.units[2].kind == "tree"
    assert loaded.feature_schema_hash == "h" * 64


@pytest.mark.parametrize("uri", [
    f"s3://other/{BUNDLE}/manifest.json", f"https://{BUCKET}/{BUNDLE}/manifest.json", f"s3://{BUCKET}/{BUNDLE}",
    f"s3://{BUCKET}/not-a-uuid/manifest.json", f"s3://{BUCKET}/{BUNDLE}/a/manifest.json", f"s3://{BUCKET}/{BUNDLE}/manifest.json?x=1",
    None, "",
])
def test_wrong_uris(lake, uri):
    with pytest.raises(SDKError, match="bundle URI must look like"):
        load_bundle(uri, "rf_regressor", lake)


def test_a_uri_to_another_file_is_refused(lake):
    stored(lake)
    with pytest.raises(SDKError, match="must end with manifest.json"):
        load_bundle(f"s3://{BUCKET}/{BUNDLE}/units.joblib", "rf_regressor", lake)


def test_missing_objects(lake):
    with pytest.raises(SDKError, match="Could not read the bundle manifest"):
        load_bundle(MANIFEST_URI, "rf_regressor", lake)
    files, _ = build_bundle(BUNDLE, SOURCE, "rf_regressor", units())
    put(lake, f"{BUNDLE}/manifest.json", files.manifest.data)
    with pytest.raises(SDKError, match="Could not read the bundle units"):
        load_bundle(MANIFEST_URI, "rf_regressor", lake)


@pytest.mark.parametrize("name", ["manifest.json", "units.joblib"])
def test_sha256_mismatch_and_missing(lake, name):
    files, _ = stored(lake)
    data = files.manifest.data if name == "manifest.json" else files.units.data
    put(lake, f"{BUNDLE}/{name}", data, digest="0" * 64)
    with pytest.raises(SDKError, match="does not match the sha256"):
        load_bundle(MANIFEST_URI, "rf_regressor", lake)
    lake.put_object(Bucket=BUCKET, Key=f"{BUNDLE}/{name}", Body=data)
    with pytest.raises(SDKError, match="no sha256 recorded"):
        load_bundle(MANIFEST_URI, "rf_regressor", lake)


def test_model_type_mismatch(lake):
    stored(lake)
    with pytest.raises(SDKError, match="model type 'rf_regressor', not 'mlp'"):
        load_bundle(MANIFEST_URI, "mlp", lake)


def test_oversize_object_is_refused_before_download(lake, monkeypatch):
    stored(lake)
    monkeypatch.setattr(bundles, "MAX_BUNDLE_BYTES", 10)
    with pytest.raises(SDKError, match="larger than the limit"):
        load_bundle(MANIFEST_URI, "rf_regressor", lake)


@pytest.mark.parametrize("tamper", [
    lambda m: {**m, "format_version": 2}, lambda m: {k: v for k, v in m.items() if k != "units"},
    lambda m: {**m, "units": m["units"][:2]}, lambda m: {**m, "units": [m["units"][1], m["units"][0], m["units"][2]]},
    lambda m: {**m, "bundle_id": "x"},
])
def test_inconsistent_manifests(tamper):
    files, _ = build_bundle(BUNDLE, SOURCE, "rf_regressor", units())
    manifest = tamper(json.loads(files.manifest.data))
    with pytest.raises(SDKError):
        read_bundle(json.dumps(manifest).encode(), files.units.data, "rf_regressor")
    with pytest.raises(SDKError):
        read_bundle(b"not json", files.units.data, "rf_regressor")
    with pytest.raises(SDKError, match="could not be loaded"):
        read_bundle(files.manifest.data, b"not joblib", "rf_regressor")


def test_a_manifest_filed_under_another_bundle_is_refused(lake):
    files, _ = build_bundle(BUNDLE, SOURCE, "rf_regressor", units())
    other = "4fa06dbc-9051-4c2e-9d7f-b16c8ea02f54"
    put(lake, f"{other}/manifest.json", files.manifest.data)
    put(lake, f"{other}/units.joblib", files.units.data)
    with pytest.raises(SDKError, match="another bundle id"):
        load_bundle(f"s3://{BUCKET}/{other}/manifest.json", "rf_regressor", lake)
