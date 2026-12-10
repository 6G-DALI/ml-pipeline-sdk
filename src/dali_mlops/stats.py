"""Training statistics for similarity ranking (CoTL donors), published as ``api_result["training_stats"]``."""

from collections.abc import Mapping, Sequence
import hashlib
import json
import math

STATS_KEYS = (
    "feature_schema_hash", "feature_names", "target", "hyperparameters", "feature_mean", "feature_std",
    "validation_split",
)


def _columns(frame, feature_names):
    """``(names, dtypes, matrix)`` of a DataFrame or a 2-D array of the feature columns."""
    columns = getattr(frame, "columns", None)
    if columns is not None:
        names = [str(name) for name in (feature_names if feature_names is not None else columns)]
        selected = frame[list(names)]
        return names, [str(dtype) for dtype in selected.dtypes], selected.to_numpy(dtype="float64")
    import numpy as np

    matrix = np.asarray(frame)
    if matrix.ndim != 2 or feature_names is None or matrix.shape[1] != len(feature_names):
        raise ValueError("Pass feature_names with one name per column of the training array.")
    return [str(name) for name in feature_names], [str(matrix.dtype)] * matrix.shape[1], matrix.astype("float64")


def feature_schema_hash(feature_names: Sequence[str], dtypes: Sequence[str] | Mapping[str, str], definition: str) -> str:
    """SHA-256 of the feature definition: its name, then each feature name and dtype in order.

    ``definition`` names the preprocessing that produced the features (``"telemetry_next_cpu_v1"``). Two models
    are comparable only when this hash is equal. Order matters. Same canonical string as ICOM's
    ``extract_feature_schema_hash``.
    """
    names = [str(name) for name in feature_names]
    if not names or len(set(names)) != len(names):
        raise ValueError("Provide at least one feature name and no duplicates.")
    if not isinstance(definition, str) or not definition:
        raise ValueError("Name the feature definition (the preprocessing), for example 'telemetry_next_cpu_v1'.")
    values = [dtypes[name] for name in names] if isinstance(dtypes, Mapping) else list(dtypes)
    if len(values) != len(names):
        raise ValueError("Provide one dtype per feature name.")
    schema = {"feature_definition": definition, "columns": {name: str(dtype) for name, dtype in zip(names, values)}}
    return hashlib.sha256(json.dumps(schema).encode()).hexdigest()


def schema_hash_of(frame, definition: str, feature_names: Sequence[str] | None = None) -> str:
    """``feature_schema_hash`` of the columns of a DataFrame (or of an array with ``feature_names``)."""
    names, dtypes, _ = _columns(frame, feature_names)
    return feature_schema_hash(names, dtypes, definition)


def training_stats(
    frame, schema_hash: str, *, target: str, hyperparameters: Mapping, validation_split: Mapping,
    feature_names: Sequence[str] | None = None,
) -> dict:
    """The statistics of the training features, as the Service Manager stores and ranks them.

    ``frame`` is the training feature DataFrame (or an array, with ``feature_names``). Mean and standard
    deviation use the sample estimator (ddof=1), as pandas does. ``hyperparameters`` is a flat dict of the
    values the model was really built with (for a forest ``n_estimators`` and ``max_depth``).
    ``validation_split`` holds what is needed to rebuild the validation data, for example ``test_size``.
    """
    names, _, matrix = _columns(frame, feature_names)
    if len(matrix) < 2:
        raise ValueError("Training statistics need at least two rows.")
    mean, std = matrix.mean(axis=0), matrix.std(axis=0, ddof=1)
    stats = {
        "feature_schema_hash": schema_hash, "feature_names": names, "target": target,
        "hyperparameters": dict(hyperparameters),
        "feature_mean": {name: float(value) for name, value in zip(names, mean)},
        "feature_std": {name: float(value) for name, value in zip(names, std)},
        "validation_split": dict(validation_split),
    }
    return validate_stats(stats)


def validate_stats(stats) -> dict:
    """Check the 4.3 shape and that the dict is plain finite JSON. Returns it unchanged."""
    if not isinstance(stats, dict):
        raise TypeError("TrainingOutput.stats must be a dict, for example from training_stats().")
    missing = [key for key in STATS_KEYS if key not in stats]
    if missing:
        raise ValueError(f"The training statistics lack {missing}.")
    names = stats["feature_names"]
    if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
        raise ValueError("feature_names must be a nonempty list of strings.")
    for key in ("feature_mean", "feature_std"):
        values = stats[key]
        if not isinstance(values, dict) or set(values) != set(names):
            raise ValueError(f"{key} must hold exactly one value per feature name.")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values.values()):
            raise ValueError(f"{key} must hold finite numbers.")
    if any(v < 0 for v in stats["feature_std"].values()):
        raise ValueError("feature_std must not be negative.")
    try:
        json.dumps(stats, allow_nan=False)
    except (TypeError, ValueError):
        raise ValueError("The training statistics must be plain JSON with finite numbers.") from None
    return stats
