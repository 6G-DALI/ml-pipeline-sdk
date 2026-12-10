"""Risk R7: a forest whose estimators_ were replaced by trees of other forests still exports to ONNX."""

from copy import copy
import io

import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor

from dali_mlops.onnx import export_sklearn_onnx

ort = pytest.importorskip("onnxruntime")


def roundtrip(obj):
    buffer = io.BytesIO()
    joblib.dump(obj, buffer)
    buffer.seek(0)
    return joblib.load(buffer)


def data(seed=0, rows=300):
    rng = np.random.default_rng(seed)
    x = (rng.random((rows, 3)) * 50).astype(np.float32)
    return x, (x[:, 0] * 0.5 + rng.normal(0, 3, rows)).astype(np.float32)


@pytest.mark.parametrize("set_count", [False, True])
def test_a_forest_with_replaced_trees_exports_with_the_same_predictions(set_count):
    x, y = data()
    target = RandomForestRegressor(n_estimators=10, max_depth=4, random_state=1).fit(x, y)
    donor_a = RandomForestRegressor(n_estimators=6, max_depth=10, random_state=2).fit(x, y)
    donor_b = RandomForestRegressor(n_estimators=6, max_depth=6, random_state=3).fit(*data(1, 150))
    merged = copy(roundtrip(target))
    trees = list(merged.estimators_)
    trees[2], trees[7], trees[0] = (
        roundtrip(donor_a.estimators_[0]), roundtrip(donor_b.estimators_[3]), roundtrip(donor_a.estimators_[5]),
    )
    merged.estimators_ = trees
    if set_count:
        merged.n_estimators = len(trees)
    assert np.abs(merged.predict(x) - target.predict(x)).max() > 0.1  # it really changed
    exported = export_sklearn_onnx(merged, input_name="telemetry", feature_count=3)
    session = ort.InferenceSession(exported.data)
    onnx_predictions = session.run(None, {"telemetry": x})[0].ravel()
    np.testing.assert_allclose(onnx_predictions, merged.predict(x), atol=1e-4)
