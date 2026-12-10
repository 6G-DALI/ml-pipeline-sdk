"""Cooperative transfer learning for the telemetry random forest regressor.

A port of ICOM's cooperative transfer learning. ``extract`` turns a trained forest into one knowledge unit
per tree. ``join`` scores every donor tree on the target's validation data, replaces the ``N_replace`` worst
trees of the target by the best donor trees and keeps the result only if its RMSE is strictly lower.

The validation data are rebuilt from the dataset with the preprocessing and the chronological split of
``random_forest.py``, repeated in ``split`` because a pipeline is one file. Keep both in step: change
``FEATURE_DEFINITION`` whenever the features change. ``test_size`` must equal the one the target was trained
with (its ``training_stats["validation_split"]``).
"""

from copy import copy
import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from dali_mlops import (
    BundleUnits, Checkpoint, ExtractOutput, JoinOutput, KnowledgeUnit, NotImproved, Replacement, SDKError, dali_cotl,
    dump_joblib, feature_schema_hash, load_joblib,
)
from dali_mlops.onnx import export_sklearn_onnx

logger = logging.getLogger(__name__)
FEATURE_NAMES = ["cpu_percent", "memory_used_mib", "pids"]
FEATURE_DEFINITION = "telemetry_next_cpu_v1"
FEATURE_SCHEMA_HASH = feature_schema_hash(FEATURE_NAMES, ["float32"] * len(FEATURE_NAMES), FEATURE_DEFINITION)
MEMORY_FACTORS = {
    "B": 1, "kB": 1000, "KB": 1000, "MB": 1000**2, "GB": 1000**3, "TB": 1000**4,
    "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3, "TiB": 1024**4,
}


def split(df: pd.DataFrame, test_size: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The preprocessing and chronological split of random_forest.py, repeated here (a pipeline is one file)."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between zero and one.")
    required = ["timestamp", "container_name", "cpu_percent", "memory_usage", "pids"]
    missing = set(required).difference(df.columns)
    if missing:
        raise ValueError(f"Missing telemetry columns: {sorted(missing)}")
    data = df[required].copy()
    if data.isna().any().any():
        raise ValueError("Required telemetry columns contain missing values.")
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    if data["timestamp"].isna().any() or data["container_name"].astype(str).str.strip().eq("").any():
        raise ValueError("Each observation needs a timestamp and a container name.")
    if data.duplicated(["container_name", "timestamp"]).any():
        raise ValueError("Expected one observation per container and timestamp.")
    data["cpu_percent"] = pd.to_numeric(data["cpu_percent"].astype(str).str.strip().str.removesuffix("%"))
    memory = data["memory_usage"].astype(str).str.split("/", n=1).str[0].str.extract(
        r"^\s*(\d+(?:\.\d+)?)\s*(B|kB|KB|MB|GB|TB|KiB|MiB|GiB|TiB)\s*$"
    )
    data["memory_used_mib"] = pd.to_numeric(memory[0]) * memory[1].map(MEMORY_FACTORS) / 1024**2
    data["pids"] = pd.to_numeric(data["pids"])
    features = data[FEATURE_NAMES].to_numpy(dtype=np.float32)
    if not np.isfinite(features).all() or (features < 0).any() or (data["pids"] % 1 != 0).any():
        raise ValueError("Telemetry must have finite nonnegative features, supported memory units and integer pids.")
    # Multi-core containers can exceed 100 percent CPU.
    data = data.sort_values(["container_name", "timestamp"])
    groups = data.groupby("container_name", sort=False)
    data["next_cpu_percent"] = groups["cpu_percent"].shift(-1)
    data["target_timestamp"] = groups["timestamp"].shift(-1)
    times = data["timestamp"].drop_duplicates().sort_values().tolist()
    split = int(len(times) * (1 - test_size))
    if not 0 < split < len(times):
        raise ValueError("Not enough distinct timestamps for the requested split.")
    cutoff = times[split]
    pairs = data.dropna(subset=["target_timestamp"])
    train_data = pairs.loc[pairs["target_timestamp"] < cutoff]
    test_data = pairs.loc[pairs["timestamp"] >= cutoff]
    if train_data.empty or len(test_data) < 2:
        raise ValueError("The chronological split needs training pairs and at least two test pairs for R².")
    return (
        train_data[FEATURE_NAMES].to_numpy(dtype=np.float32),
        train_data["next_cpu_percent"].to_numpy(dtype=np.float32),
        test_data[FEATURE_NAMES].to_numpy(dtype=np.float32),
        test_data["next_cpu_percent"].to_numpy(dtype=np.float32),
    )


def rmse(forest_or_tree, x, y) -> float:
    return float(np.sqrt(((forest_or_tree.predict(x) - y) ** 2).mean()))


def evaluate(model: RandomForestRegressor, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    predicted = model.predict(x)
    return {
        "mae": float(mean_absolute_error(y, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(y, predicted))),
        "r2": float(r2_score(y, predicted)),
    }


def load_forest(checkpoint: Checkpoint, role: str) -> RandomForestRegressor:
    forest = load_joblib(checkpoint)
    if not isinstance(forest, RandomForestRegressor) or not forest.estimators_:
        raise SDKError(f"The {role} checkpoint is not a random forest regressor.")
    if forest.n_features_in_ != len(FEATURE_NAMES):
        raise SDKError(f"The {role} forest was trained on {forest.n_features_in_} features, not {len(FEATURE_NAMES)}.")
    return forest


cotl = dali_cotl(
    name="cotl_rf", model_type="rf_regressor", dataset="csv",
    requirements=["6g-dali-mlops==0.4.0", "scikit-learn>=1.5,<1.10", "skl2onnx>=1.19,<2", "onnx>=1.17,<2"],
)


@cotl.extract
def extract(model: Checkpoint) -> ExtractOutput:
    """One knowledge unit per tree of the forest."""
    forest = load_forest(model, "source")
    units = [
        KnowledgeUnit("tree", tree, {"max_depth": int(tree.get_depth()), "node_count": int(tree.tree_.node_count)})
        for tree in forest.estimators_
    ]
    return ExtractOutput(units, FEATURE_NAMES, FEATURE_SCHEMA_HASH)


@cotl.join
def join(
    target: Checkpoint, units: list[BundleUnits], df: pd.DataFrame, N_replace: int = 2, test_size: float = 0.2,
) -> JoinOutput | NotImproved:
    """Replace the worst trees of the target by the best donor trees, judged on the target's validation data."""
    forest = load_forest(target, "target")
    count = len(forest.estimators_)
    if N_replace <= 0:
        raise ValueError("N_replace must be positive.")
    if N_replace > count:
        logger.warning("Requested %d replacements but the target has %d trees: replacing up to %d.", N_replace, count, count)
    for bundle in units:
        if bundle.feature_schema_hash not in (None, FEATURE_SCHEMA_HASH) or (
            bundle.feature_names and bundle.feature_names != FEATURE_NAMES
        ):
            raise SDKError(f"The knowledge of {bundle.source_model_uri} was derived with other features than this pipeline's.")
        if any(unit.kind != "tree" for unit in bundle.units):
            raise SDKError(f"The bundle {bundle.bundle_id} holds units that are not trees.")
    _, _, x_val, y_val = split(df, test_size)

    baseline = evaluate(forest, x_val, y_val)
    scores = sorted(((index, rmse(tree, x_val, y_val)) for index, tree in enumerate(forest.estimators_)), key=lambda s: s[1], reverse=True)
    worst = scores[: min(N_replace, count)]
    pool = sorted(
        (rmse(unit.data, x_val, y_val), order, index)
        for order, bundle in enumerate(units) for index, unit in enumerate(bundle.units)
    )
    best = pool[: len(worst)]

    candidate = copy(forest)
    trees = list(forest.estimators_)
    replaced = []
    for (target_index, target_score), (donor_score, order, unit_index) in zip(worst, best):
        trees[target_index] = units[order].units[unit_index].data
        replaced.append(Replacement(target_index, units[order].bundle_id, unit_index, target_score, donor_score))
    candidate.estimators_ = trees
    metrics = evaluate(candidate, x_val, y_val)
    if not metrics["rmse"] < baseline["rmse"]:
        return NotImproved(baseline, metrics)
    return JoinOutput(
        model=export_sklearn_onnx(candidate, input_name="telemetry", feature_count=len(FEATURE_NAMES)),
        checkpoint=dump_joblib(candidate), metrics=metrics, baseline_metrics=baseline,
        replaced=replaced, unit_count=len(trees),
    )
